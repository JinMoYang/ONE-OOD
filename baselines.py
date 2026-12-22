"""Reference scores, implemented as in the original papers (post-hoc, penultimate features and logits only).

MSP (Hendrycks & Gimpel, 2017), MaxLogit (Hendrycks et al., 2022), Energy (Liu et al., 2020), GEN (Liu et al., 2023),
KNN (Sun et al., 2022), Mahalanobis (Lee et al., 2018) and Mahalanobis++ (Mueller & Hein, 2025).
All scores are oriented so that larger means more in-distribution.
"""
import torch
import torch.nn.functional as F

CHUNK = 65536


def logit_scores(logits, gen_gamma=0.1, gen_top=100):
    p = logits.softmax(1)
    top = p.topk(min(gen_top, p.shape[1]), dim=1).values.clamp(min=1e-12)
    return {
        "MSP": p.max(1).values,
        "MaxLogit": logits.max(1).values,
        "Energy": torch.logsumexp(logits, 1),
        "GEN": -(top.pow(gen_gamma) * (1 - top).pow(gen_gamma)).sum(1),
    }


class KNN:
    """Distance to the k-th nearest training feature on the unit sphere (reported as its cosine similarity,
    which orders inputs the same way). Large training sets are subsampled to a bank of max_bank features."""

    def __init__(self, k=50, max_bank=200_000, seed=0):
        self.k, self.max_bank, self.seed = k, max_bank, seed

    def fit(self, z, device):
        rows = torch.arange(len(z))
        if len(z) > self.max_bank:
            rows = torch.randperm(len(z), generator=torch.Generator().manual_seed(self.seed))[:self.max_bank]
        self.bank = F.normalize(z[rows].to(device), dim=1).half()   # half precision keeps a 200k x 2048 bank on one GPU
        return self

    def score(self, z):
        sim = F.normalize(z, dim=1).half() @ self.bank.T
        return sim.float().topk(min(self.k, len(self.bank)), dim=1).values[:, -1]


class Mahalanobis:
    """Class means and one shared covariance estimated from all training features, precision by pseudoinverse
    (Lee et al., 2018). normalize=True applies the same estimator to L2-normalized features (Mahalanobis++)."""

    def __init__(self, normalize=False):
        self.normalize = normalize

    def _feat(self, z):
        return F.normalize(z, dim=1) if self.normalize else z

    def fit(self, z, y, num_classes, device):
        D = z.shape[1]
        sums = torch.zeros(num_classes, D, device=device)
        counts = torch.zeros(num_classes, device=device)
        for s in range(0, len(z), CHUNK):
            x, yy = self._feat(z[s:s + CHUNK].to(device)), y[s:s + CHUNK].to(device)
            sums.index_add_(0, yy, x)
            counts.index_add_(0, yy, torch.ones(len(yy), device=device))
        means = sums / counts.clamp(min=1)[:, None]
        cov = torch.zeros(D, D, device=device, dtype=torch.float64)
        for s in range(0, len(z), CHUNK):
            x, yy = self._feat(z[s:s + CHUNK].to(device)), y[s:s + CHUNK].to(device)
            r = (x - means[yy]).double()
            cov += r.T @ r
        cov /= len(z)
        self.means = means
        self.P = torch.linalg.pinv(cov, hermitian=True).float()
        self.mP = means @ self.P
        self.mPm = (self.mP * means).sum(1)
        return self

    def score(self, z):
        x = self._feat(z)
        d2 = (x @ self.P * x).sum(1, keepdim=True) - 2 * x @ self.mP.T + self.mPm[None]
        return -d2.min(1).values


class Baselines:
    NAMES = ["MSP", "MaxLogit", "Energy", "GEN", "KNN", "MDS", "MDS++"]

    def __init__(self, device=None, seed=0):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.seed = seed

    def fit(self, z, logits, y):
        C = logits.shape[1]
        self.knn = KNN(seed=self.seed).fit(z, self.device)
        self.mds = Mahalanobis(normalize=False).fit(z, y, C, self.device)
        self.mdspp = Mahalanobis(normalize=True).fit(z, y, C, self.device)
        return self

    @torch.no_grad()
    def score(self, z, logits, batch=4096):
        out = {name: [] for name in self.NAMES}
        for s in range(0, len(z), batch):
            zz, ll = z[s:s + batch].to(self.device), logits[s:s + batch].to(self.device).float()
            res = logit_scores(ll)
            res.update(KNN=self.knn.score(zz), MDS=self.mds.score(zz), **{"MDS++": self.mdspp.score(zz)})
            for name in self.NAMES:
                out[name].append(res[name].float().cpu())
        return {name: torch.cat(v) for name, v in out.items()}
