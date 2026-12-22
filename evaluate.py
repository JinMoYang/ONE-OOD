"""Evaluate ONE and the reference scores on features written by extract_features.py.

    python evaluate.py --features features/imagenet_resnet50

All scores are fitted on the ID training split (train.pt) and evaluated on the ID test split against every OOD set.
"""
import argparse, json, os
import numpy as np
import torch

from baselines import Baselines
from checkpoints import OOD_SETS
from method import ClassAlignedScorer
from metrics import auroc, fpr95


def load(path):
    d = torch.load(path, map_location="cpu", weights_only=True)
    return d["features"].float(), d["logits"].float(), d["labels"].long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="directory with train.pt, test.pt, head.pt and <ood>.pt files")
    ap.add_argument("--id", default=None, choices=sorted(OOD_SETS), help="ID dataset (default: from the number of classes)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="write the results to this JSON file")
    args = ap.parse_args()

    z, logits, y = load(os.path.join(args.features, "train.pt"))
    head = torch.load(os.path.join(args.features, "head.pt"), map_location="cpu", weights_only=True)
    W, b = head["weight"].float(), head["bias"].float()
    ood = OOD_SETS[args.id or {10: "cifar10", 100: "cifar100", 1000: "imagenet"}[W.shape[0]]]
    print(f"calibration samples: {len(y)}, classes: {W.shape[0]}, feature dim: {W.shape[1]}")

    ours = ClassAlignedScorer(args.device).fit(z, logits, y, W, b)
    refs = Baselines(args.device).fit(z, logits, y)

    def all_scores(split):
        f, l, _ = load(os.path.join(args.features, f"{split}.pt"))
        return {"ONE": ours.score(f, l), **refs.score(f, l)}

    id_scores = all_scores("test")
    per_ood = {}
    for name in ood["near"] + ood["far"]:
        s = all_scores(name)
        per_ood[name] = {m: {"auroc": auroc(id_scores[m], s[m]), "fpr95": fpr95(id_scores[m], s[m])} for m in id_scores}

    groups = {"near": ood["near"], "far": ood["far"], "all": ood["near"] + ood["far"]}
    summary = {g: {m: {k: float(np.mean([per_ood[o][m][k] for o in sets])) for k in ("auroc", "fpr95")} for m in id_scores}
               for g, sets in groups.items()}
    print(f"\n{'':10s}" + "".join(f"{g + ' AUROC':>12s}{g + ' FPR95':>12s}" for g in groups))
    for m in id_scores:
        print(f"{m:10s}" + "".join(f"{summary[g][m]['auroc']:12.2f}{summary[g][m]['fpr95']:12.2f}" for g in groups))
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"summary": summary, "per_ood": per_ood, "fit": ours.info}, f, indent=1)


if __name__ == "__main__":
    main()
