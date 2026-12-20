import math

import numpy as np
import pytest
import torch

from predictive_intelligence.data import dataset_id
from predictive_intelligence.model import Normalizer, endpoint_metrics, predict


def test_endpoint_score_sign_and_sum():
    metrics = endpoint_metrics([-13, 10, 0])
    assert metrics['nasa_score'] == pytest.approx(2 * math.expm1(1))
    assert metrics['endpoint_rmse'] == pytest.approx(math.sqrt(269 / 3))
    assert metrics['endpoint_mae'] == pytest.approx(23 / 3)


def test_service_bounds():
    norm = Normalizer(np.zeros(63), np.ones(63))
    values = predict(lambda x: torch.tensor([-1., .5, 2.]), norm, np.zeros((3, 63)))
    np.testing.assert_array_equal(values, [0, 50, 125])


def test_fd002_selection_rejects_mixed_directory(tmp_path):
    (tmp_path / 'train_FD002.txt').touch()
    assert dataset_id(tmp_path) == 'FD002'
    (tmp_path / 'train_FD001.txt').touch()
    with pytest.raises(ValueError):
        dataset_id(tmp_path)


def test_trajectory_errors_cap_without_shortening_lead():
    from predictive_intelligence.data import Event
    from predictive_intelligence.model import evaluate

    events = [Event(1, i, (0.,) * 3, (0.,) * 21) for i in (1, 101, 301)]
    norm = Normalizer(np.zeros(63), np.ones(63))
    metrics, _ = evaluate(lambda x: torch.tensor([1.25, 0., 0.]), norm, events,
                          np.array([300., 200., 0.]))
    assert metrics['unit_held_out_mae'] == pytest.approx(125 / 3)
    assert metrics['row_mae'] == pytest.approx(125 / 3)
    assert metrics['uncapped_row_mae'] == pytest.approx(375 / 3)
    assert metrics['alerts']['median_first_alert_lead_cycles'] == 200


def test_condition_scaling_precedes_window_and_survives_reload():
    import json
    from predictive_intelligence.data import Event
    from predictive_intelligence.features import WindowFeatures, fit_conditions, offline_features

    def event(i, regime, value):
        return Event(1, i, (regime, 0., 100.), (value,) * 21)

    train = [event(1, .01, 1), event(2, 10., 100), event(3, 0., 3), event(4, 10., 104)]
    stats = fit_conditions(train)
    online = WindowFeatures(30, json.loads(json.dumps(stats)))
    rows = [event(1, 0., 3), event(2, 10.01, 100)]
    with pytest.raises(ValueError):
        online.update(event(1, 42., 0))
    features = np.stack([online.update(row) for row in rows])
    np.testing.assert_allclose(features, offline_features(rows, 30, stats))
    np.testing.assert_allclose(features[-1].reshape(3, 21)[:, 0], [-1, 0, -2])


def test_baseline_and_official_label_policies(tmp_path):
    from predictive_intelligence.model import train

    data = tmp_path / 'data'
    data.mkdir()
    rows = ''.join(f'{unit} {cycle}' + ' 0' * 24 + '\n'
                   for unit in range(1, 11) for cycle in (1, 301))
    (data / 'train_FD002.txt').write_text(rows)
    (data / 'test_FD002.txt').write_text('1 1' + ' 0' * 24 + '\n')
    (data / 'RUL_FD002.txt').write_text('200\n')
    meta = train(data, tmp_path / 'artifacts', epochs=1)
    assert meta['training_baseline_mean_rul'] == 62.5
    assert meta['validation_baseline_mae'] == 62.5
    assert set(meta['conditions']) == {'0'}
    metrics = meta['metrics']
    assert metrics['official_test']['endpoint_mae'] - metrics['official_test_capped']['endpoint_mae'] == pytest.approx(75)
