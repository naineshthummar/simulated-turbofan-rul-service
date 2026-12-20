import numpy as np
import pytest

from predictive_intelligence.monitoring import DriftDetector, alert_metrics


def test_alert_precision_and_first_alert_lead_denominators():
    report = alert_metrics(
        predictions=[5, 5, 50, 5], truth=[10, 40, 5, 5],
        unit_ids=[1, 2, 3, 4], cycles=[90, 60, 95, 95], horizon=30,
    )
    assert report['alert_precision'] == pytest.approx(2 / 3)
    assert report['true_positive_rows'] == 2
    assert report['positive_alert_rows'] == 3
    assert report['alerted_units'] == 3
    assert report['total_units'] == 4
    # Includes the early false alert at RUL 40; misses stay visible in counts.
    assert report['median_first_alert_lead_cycles'] == 10


def test_first_alert_is_earliest_cycle_not_input_position():
    report = alert_metrics([5, 5], [5, 20], [1, 1], [95, 80])
    assert report['median_first_alert_lead_cycles'] == 20


def test_no_alert_precision_and_lead_are_undefined_not_perfect():
    report = alert_metrics([100, 100], [10, 5], [1, 2], [90, 95])
    assert report['alert_precision'] is None
    assert report['median_first_alert_lead_cycles'] is None
    assert report['alerted_units'] == 0
    assert report['total_units'] == 2


def test_drift_warmup_and_obvious_shift():
    rng = np.random.default_rng(42)
    reference = rng.normal(0, 1, (1000, 21))
    detector = DriftDetector(reference, window=8, threshold=2.5)
    for _ in range(7):
        result = detector.update(np.zeros(21))
        assert result['ready'] is False
        assert result['drift'] is False
    assert detector.update(np.zeros(21))['drift'] is False
    for _ in range(8):
        result = detector.update(np.full(21, 10.0))
    assert result['ready'] is True and result['drift'] is True
    assert result['score'] > result['threshold']


def test_drift_is_finite_for_constant_training_sensors():
    detector = DriftDetector(np.ones((10, 21)), window=2)
    detector.update(np.ones(21))
    result = detector.update(np.ones(21))
    assert np.isfinite(result['score'])
    assert result['drift'] is False
    with pytest.raises(ValueError):
        detector.update(np.full(21, np.nan))
