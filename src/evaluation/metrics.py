import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def accuracy(correct: np.ndarray) -> float:
    return float(np.mean(correct))


def brier_score(confidences: np.ndarray, correct: np.ndarray) -> float:
    """Confidences and correctness both in [0,1]; correct is the binary
    outcome (1 = classifier prediction correct)."""
    return float(np.mean((confidences - correct) ** 2))


def expected_calibration_error(confidences: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        if mask.sum() == 0:
            continue
        bin_conf = confidences[mask].mean()
        bin_acc = correct[mask].mean()
        ece += (mask.sum() / n) * abs(bin_acc - bin_conf)
    return float(ece)


def error_auroc(confidences: np.ndarray, correct: np.ndarray) -> float:
    """Error detection: incorrect prediction = positive class. Use
    (1 - confidence) as the score for the positive (incorrect) class."""
    incorrect = 1 - correct
    if incorrect.min() == incorrect.max():
        return float("nan")
    score = 1.0 - confidences
    return float(roc_auc_score(incorrect, score))


def error_auprc(confidences: np.ndarray, correct: np.ndarray) -> float:
    incorrect = 1 - correct
    if incorrect.min() == incorrect.max():
        return float("nan")
    score = 1.0 - confidences
    return float(average_precision_score(incorrect, score))
