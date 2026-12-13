import math

from complaint_intel.evaluation.metrics import (classification_metrics, coverage_at_precision,
                                                expected_calibration_error, population_stability_index,
                                                rare_class_f1)


def test_classification_metrics_perfect():
    m = classification_metrics(["a", "b", "b"], ["a", "b", "b"])
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0


def test_rare_class_f1_uses_rarest_classes():
    y_true = ["common"] * 8 + ["rare"] * 2
    y_pred = ["common"] * 8 + ["common"] * 2          # rare class always missed
    counts = {"common": 1000, "rare": 10}
    assert rare_class_f1(y_true, y_pred, counts, bottom_frac=0.5) == 0.0


def test_ece_zero_when_calibrated():
    conf = [1.0, 1.0, 0.0, 0.0]
    correct = [1, 1, 0, 0]
    assert expected_calibration_error(conf, correct) < 1e-9


def test_ece_large_when_overconfident():
    assert expected_calibration_error([0.99] * 10, [0] * 10) > 0.9


def test_coverage_at_precision():
    conf = [0.9, 0.8, 0.7, 0.6]
    correct = [1, 1, 1, 0]
    r = coverage_at_precision(conf, correct, target=0.95)
    assert r["coverage"] == 0.75 and math.isclose(r["threshold"], 0.7)


def test_psi_zero_for_same_distribution():
    assert population_stability_index(list("aabbc"), list("aabbc")) < 1e-6
    assert population_stability_index(list("aaaaab"), list("bbbbba")) > 0.25
