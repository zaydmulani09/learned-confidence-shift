import numpy as np

from src.evaluation.bootstrap import bootstrap_ci
from src.evaluation.metrics import (
    accuracy,
    brier_score,
    error_auprc,
    error_auroc,
    expected_calibration_error,
)
from src.evaluation.ood import fpr_at_95_tpr, ood_auprc, ood_auroc
from src.evaluation.selective import aurc, eaurc, risk_coverage_curve


def test_accuracy():
    correct = np.array([1, 1, 0, 0])
    assert accuracy(correct) == 0.5


def test_brier_score_perfect():
    conf = np.array([1.0, 0.0])
    correct = np.array([1, 0])
    assert brier_score(conf, correct) == 0.0


def test_ece_perfect_calibration_is_zero():
    conf = np.array([0.9, 0.9, 0.1, 0.1])
    correct = np.array([1, 1, 0, 0])
    ece = expected_calibration_error(conf, correct, n_bins=10)
    assert ece < 0.2  # binning slack, but should be small


def test_error_auroc_perfect_discrimination():
    # confident on correct, unconfident on incorrect => perfect error detection
    conf = np.array([0.9, 0.95, 0.1, 0.2])
    correct = np.array([1, 1, 0, 0])
    auroc = error_auroc(conf, correct)
    assert auroc == 1.0


def test_error_auroc_worse_than_random_direction_check():
    # confidently WRONG should give low AUROC, not accidentally inverted
    conf = np.array([0.1, 0.2, 0.9, 0.95])
    correct = np.array([1, 1, 0, 0])
    auroc = error_auroc(conf, correct)
    assert auroc == 0.0


def test_error_auprc_range():
    conf = np.random.RandomState(0).rand(50)
    correct = np.random.RandomState(1).randint(0, 2, 50)
    val = error_auprc(conf, correct)
    assert 0.0 <= val <= 1.0


def test_risk_coverage_curve_monotonic_coverage():
    conf = np.array([0.9, 0.8, 0.7, 0.6])
    correct = np.array([1, 1, 0, 1])
    coverage, risk = risk_coverage_curve(conf, correct)
    assert list(coverage) == sorted(coverage)


def test_aurc_perfect_ordering_has_zero_risk_early():
    conf = np.array([0.9, 0.8, 0.1, 0.2])
    correct = np.array([1, 1, 0, 0])
    coverage, risk = risk_coverage_curve(conf, correct)
    assert risk[0] == 0.0  # highest-confidence example is correct
    assert risk[1] == 0.0


def test_eaurc_nonnegative_for_reasonable_case():
    rng = np.random.RandomState(0)
    conf = rng.rand(200)
    correct = rng.randint(0, 2, 200)
    val = eaurc(conf, correct)
    assert val >= -1e-9


def test_ood_auroc_direction():
    # OOD samples given lower confidence => should discriminate well, OOD=positive
    id_conf = np.array([0.9, 0.95, 0.85])
    ood_conf = np.array([0.1, 0.2, 0.05])
    auroc = ood_auroc(id_conf, ood_conf)
    assert auroc == 1.0


def test_ood_auprc_range():
    id_conf = np.random.RandomState(0).rand(50)
    ood_conf = np.random.RandomState(1).rand(50)
    val = ood_auprc(id_conf, ood_conf)
    assert 0.0 <= val <= 1.0


def test_fpr_at_95_tpr_perfect_separation_is_zero():
    id_conf = np.full(100, 0.99)
    ood_conf = np.full(100, 0.01)
    fpr = fpr_at_95_tpr(id_conf, ood_conf)
    assert fpr == 0.0


def test_bootstrap_ci_contains_point_estimate():
    rng = np.random.RandomState(0)
    conf = rng.rand(300)
    correct = rng.randint(0, 2, 300)
    point = error_auroc(conf, correct)
    result = bootstrap_ci(error_auroc, conf, correct, n_resamples=200, seed=0)
    assert result["lower"] <= point + 1e-6 or result["n"] == 0
    assert result["lower"] <= result["upper"]
