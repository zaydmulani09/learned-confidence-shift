import numpy as np


def risk_coverage_curve(confidences: np.ndarray, correct: np.ndarray):
    """Sort by descending confidence; at each coverage level, risk = error
    rate among the retained (highest-confidence) fraction of examples."""
    order = np.argsort(-confidences)
    sorted_correct = correct[order]
    n = len(sorted_correct)
    cum_errors = np.cumsum(1 - sorted_correct)
    coverage = np.arange(1, n + 1) / n
    risk = cum_errors / np.arange(1, n + 1)
    return coverage, risk


def aurc(confidences: np.ndarray, correct: np.ndarray) -> float:
    coverage, risk = risk_coverage_curve(confidences, correct)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    return float(trapezoid(risk, coverage))


def eaurc(confidences: np.ndarray, correct: np.ndarray) -> float:
    """AURC minus the AURC of the oracle (optimal) ordering, where the
    oracle sorts all correct predictions before all incorrect ones."""
    observed = aurc(confidences, correct)
    n_correct = int(correct.sum())
    oracle_correct = np.zeros_like(correct)
    oracle_correct[:n_correct] = 1  # already in "confidence-sorted" oracle order
    oracle_conf = np.linspace(1.0, 0.0, len(correct))
    optimal = aurc(oracle_conf, oracle_correct)
    return float(observed - optimal)
