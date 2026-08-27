import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _combine(id_scores: np.ndarray, ood_scores: np.ndarray):
    """OOD detection: OOD = positive class. Higher score = more OOD-like,
    so callers must pass an "OOD-ness" score (e.g. 1 - confidence)."""
    scores = np.concatenate([id_scores, ood_scores])
    labels = np.concatenate([np.zeros_like(id_scores), np.ones_like(ood_scores)])
    return scores, labels


def ood_auroc(id_confidences: np.ndarray, ood_confidences: np.ndarray) -> float:
    id_score = 1.0 - id_confidences
    ood_score = 1.0 - ood_confidences
    scores, labels = _combine(id_score, ood_score)
    return float(roc_auc_score(labels, scores))


def ood_auprc(id_confidences: np.ndarray, ood_confidences: np.ndarray) -> float:
    id_score = 1.0 - id_confidences
    ood_score = 1.0 - ood_confidences
    scores, labels = _combine(id_score, ood_score)
    return float(average_precision_score(labels, scores))


def fpr_at_95_tpr(id_confidences: np.ndarray, ood_confidences: np.ndarray) -> float:
    """TPR is over the OOD (positive) class detected via score = 1 - confidence."""
    id_score = 1.0 - id_confidences
    ood_score = 1.0 - ood_confidences
    thresholds = np.sort(np.unique(ood_score))[::-1]
    for t in thresholds:
        tpr = (ood_score >= t).mean()
        if tpr >= 0.95:
            fpr = (id_score >= t).mean()
            return float(fpr)
    return float("nan")
