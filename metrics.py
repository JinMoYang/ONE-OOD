"""AUROC and FPR at 95% TPR in percent; ID is the positive class and larger scores mean more ID-like."""
import numpy as np
from sklearn.metrics import roc_auc_score


def auroc(score_id, score_ood):
    score_id, score_ood = np.asarray(score_id), np.asarray(score_ood)
    labels = np.r_[np.ones(len(score_id)), np.zeros(len(score_ood))]
    return 100.0 * roc_auc_score(labels, np.r_[score_id, score_ood])


def fpr95(score_id, score_ood):
    threshold = np.percentile(np.asarray(score_id), 5)       # keeps 95% of ID inputs
    return 100.0 * float(np.mean(np.asarray(score_ood) >= threshold))
