"""ONE: class-aligned scoring with classifier-informed references (Section 4 of the paper).

    scorer = ONE().fit(train_features, train_logits, train_labels, W, b)
    scores = scorer.score(features, logits)            # larger = more in-distribution

The classifier stays frozen. From labeled ID calibration data we estimate unit class centers (sample means shrunk toward
priors built from the classifier rows), a shared covariance regularized by the number of available samples, and one
evidence scale for each of the two evidence terms. The score pools the two terms class by class:

    S(z) = logsumexp_c( kappa_l * l_c(z) - kappa_m * (x - mu_c)^T P (x - mu_c) ),   x = z / ||z||.
"""
import torch
import torch.nn.functional as F

CHUNK = 65536          # rows per step when accumulating statistics
KAPPA_ROWS = 100_000   # evidence scales are fitted on at most this many calibration samples


def fit_evidence_scale(E, y, steps=300, lr=0.1):
    """Scale kappa maximizing the likelihood of the ID labels under softmax(kappa * E) (Appendix B)."""
    sd = float(E.std())
    if not sd > 0:
        return 1.0
    E = E / sd                                  # start away from a saturated softmax; undone on return
    log_k = torch.zeros(1, device=E.device, requires_grad=True)
    opt = torch.optim.Adam([log_k], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        F.cross_entropy(log_k.exp() * E, y).backward()
        opt.step()
    return float(log_k.exp()) / sd


def pinv_sym(S, rtol=1e-15):
    ev, V = torch.linalg.eigh(S.double())
    inv = torch.where(ev > ev.max() * rtol, 1.0 / ev, torch.zeros_like(ev))
    return ((V * inv) @ V.T).float()


class ClassAlignedScorer:
    def __init__(self, device=None, seed=0):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = seed

    def fit(self, z, logits, y, W, b):
        """z: (N, D) features, logits: (N, C), y: (N,) labels, (W, b): the classifier head, logits = z W^T + b.
        Only W is used (for the class-center priors); b is accepted so the head can be passed as is."""
        dev = self.device
        W = W.to(dev).float()
        N, D = z.shape
        C = W.shape[0]

        # Class sums over correctly classified samples; the prior offset uses every sample.
        S = torch.zeros(C, D, device=dev)
        n_c = torch.zeros(C, device=dev)
        x_sum = torch.zeros(D, device=dev)
        for s in range(0, N, CHUNK):
            x, yy, ok = self._batch(z, logits, y, s)
            x_sum += x.sum(0)
            S.index_add_(0, yy[ok], x[ok])
            n_c.index_add_(0, yy[ok], torch.ones(int(ok.sum()), device=dev))
        observed = n_c > 0
        xbar = S / n_c.clamp(min=1)[:, None]
        x0 = S.sum(0) / n_c.clamp(min=1).sum()      # center of the fallback scatter (empty classes count once)

        # Pooled within-class covariance with nu = n - |C+| degrees of freedom. With one correct sample per
        # class nothing is left to estimate spread within classes, so we fall back to the total scatter.
        within = torch.zeros(D, D, device=dev, dtype=torch.float64)
        total = torch.zeros_like(within)
        for s in range(0, N, CHUNK):
            x, yy, ok = self._batch(z, logits, y, s)
            x, yy = x[ok], yy[ok]
            r = x - xbar[yy]
            within += (r.T @ r).double()
            r = x - x0
            total += (r.T @ r).double()
        n = float(n_c.sum())
        nu = n - float(observed.sum())
        Sigma = within / nu if nu >= 1 else total / max(n - 1, 1.0)

        # Classifier prior m_c = mu_G + alpha * unit(w_c - mean_w); alpha by least squares on observed classes.
        mu_G = x_sum / N
        w_dir = F.normalize(W - W.mean(0, keepdim=True), dim=1)
        alpha = float(((xbar - mu_G)[observed] * w_dir[observed]).sum() / (w_dir[observed] ** 2).sum())
        prior = mu_G + alpha * w_dir

        # Shrink each class mean toward its prior with weight n_c / (n_c + n0), n0 = tr(Sigma) / tau^2.
        # Classes without correct samples keep the prior.
        tr = float(torch.trace(Sigma))
        tau2 = float(((xbar - prior)[observed].norm(dim=1) ** 2 - tr / n_c[observed]).mean())
        n0 = max(tr / max(tau2, 1e-6), 1e-6)
        mu = F.normalize((n_c[:, None] * xbar + n0 * prior) / (n_c[:, None] + n0), dim=1)

        # The distance uses the scatter around the centers mu_c: the scatter around the class means plus
        # n_c (xbar_c - mu_c)(xbar_c - mu_c)^T per class, over the same nu. The trace in n0 above uses the scatter
        # around the class means, which does not depend on the centers. The fallback scatter is used unchanged.
        if nu >= 1:
            delta = (xbar - mu)[observed].double()
            Sigma = Sigma + (delta.T * n_c[observed].double()) @ delta / nu
        tr = float(torch.trace(Sigma))

        # Covariance shrinkage toward tr(Sigma)/D * I with lambda = D / (D + n_eff).
        n_eff = max(nu, 1.0)
        lam = D / (D + n_eff)
        self.P = pinv_sym((1 - lam) * Sigma + lam * (tr / D) * torch.eye(D, device=dev, dtype=Sigma.dtype))
        self.mu = mu
        self.muP = mu @ self.P
        self.muPmu = (self.muP * mu).sum(1)

        # One evidence scale per evidence term, fitted separately on all (or a random 100k of) calibration samples.
        rows = torch.arange(N)
        if N > KAPPA_ROWS:
            rows = torch.randperm(N, generator=torch.Generator().manual_seed(self.seed))[:KAPPA_ROWS]
        l_ev, f_ev = self._evidence(z[rows], logits[rows])
        yk = y[rows].to(dev)
        with torch.enable_grad():
            self.kappa_l = fit_evidence_scale(l_ev, yk)
            self.kappa_m = fit_evidence_scale(f_ev, yk)

        self.info = dict(n_train=N, n_correct=n, observed_classes=float(observed.sum()), alpha=alpha,
                         n0=n0, n_eff=n_eff, lam=lam, kappa_l=self.kappa_l, kappa_m=self.kappa_m)
        return self

    def _batch(self, z, logits, y, s):
        x = F.normalize(z[s:s + CHUNK].to(self.device), dim=1)
        yy = y[s:s + CHUNK].to(self.device)
        ok = logits[s:s + CHUNK].to(self.device).argmax(1) == yy
        return x, yy, ok

    @torch.no_grad()
    def _evidence(self, z, logits):
        """Per-class classifier evidence l_c and feature fit -(x - mu_c)^T P (x - mu_c), before scaling."""
        x = F.normalize(z.to(self.device), dim=1)
        d2 = (x @ self.P * x).sum(1, keepdim=True) - 2 * x @ self.muP.T + self.muPmu[None]
        return logits.to(self.device).float(), -d2

    @torch.no_grad()
    def score(self, z, logits, batch=4096):
        out = []
        for s in range(0, len(z), batch):
            l_ev, f_ev = self._evidence(z[s:s + batch], logits[s:s + batch])
            out.append(torch.logsumexp(self.kappa_l * l_ev + self.kappa_m * f_ev, dim=1).cpu())
        return torch.cat(out)


ONE = ClassAlignedScorer   # name used in the paper
