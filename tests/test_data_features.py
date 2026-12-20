"""Leakage and online/offline parity tests with independently specified expectations."""
from pathlib import Path

import numpy as np
import pytest

from predictive_intelligence.data import Event, labels_from_run_to_failure, read_cmapss, split_units
from predictive_intelligence.features import WindowFeatures, offline_features


def event(unit, cycle, value=1.0):
    return Event(unit_id=unit, cycle=cycle, settings=(0.0, 0.0, 0.0), sensors=tuple([float(value)] * 21))


def row(unit, cycle, value=1.0):
    return ' '.join(map(str, [unit, cycle, 0, 0, 0] + [value] * 21))


def test_parse_exact_schema_and_reject_malformed_input(tmp_path):
    path = tmp_path / 'train_FD001.txt'
    path.write_text(row(1, 1) + '\n' + row(1, 2, 2.0) + '\n')
    events = read_cmapss(path)
    assert len(events) == 2
    assert events[0].unit_id == 1 and events[1].cycle == 2
    assert len(events[0].sensors) == 21
    assert len(events[0].settings) == 3
    for bad in (row(1, 1) + ' 4', '1 1 0', row(1, 1, 'nan'), row(1, 1, 'inf')):
        path.write_text(bad + '\n')
        with pytest.raises((ValueError, TypeError)):
            read_cmapss(path)


def test_run_to_failure_labels_do_not_mix_units():
    events = [event(1, 1), event(2, 1), event(1, 2), event(2, 2), event(2, 3)]
    np.testing.assert_array_equal(labels_from_run_to_failure(events), [1, 2, 0, 1, 0])


def test_split_is_deterministic_and_unit_disjoint():
    events = [event(unit, cycle) for unit in range(1, 31) for cycle in range(1, 5)]
    a = split_units(events, seed=7)
    b = split_units(events, seed=7)
    assert set(a) == {'train', 'validation', 'test'}
    units = {name: {e.unit_id for e in part} for name, part in a.items()}
    assert all(units.values())
    assert not (units['train'] & units['validation'])
    assert not (units['train'] & units['test'])
    assert not (units['validation'] & units['test'])
    assert set.union(*units.values()) == set(range(1, 31))
    assert {k: [(e.unit_id, e.cycle) for e in v] for k, v in a.items()} == {k: [(e.unit_id, e.cycle) for e in v] for k, v in b.items()}


def test_features_are_causal_not_affected_by_future_data():
    prefix = [event(1, 1, 2), event(1, 2, 4), event(1, 3, 6)]
    future = [event(1, 4, 1000000), event(1, 5, -1000000)]
    np.testing.assert_allclose(offline_features(prefix, window=3), offline_features(prefix + future, window=3)[:3])


def test_online_offline_parity_and_unit_isolation():
    events = [event(1, 1, 2), event(2, 1, 100), event(1, 2, 4), event(2, 2, 200), event(1, 3, 6)]
    online = WindowFeatures(window=2)
    actual = np.stack([online.update(e) for e in events])
    np.testing.assert_allclose(actual, offline_features(events, window=2))
    assert actual.shape == (5, 63)
    # Last sensor vector and each unit's mean are independently observable.
    np.testing.assert_allclose(actual[-1, :21], 6)
    np.testing.assert_allclose(actual[-1, 21:42], 5)
    np.testing.assert_allclose(actual[3, 21:42], 150)
    assert np.isfinite(actual).all()


def test_duplicate_and_out_of_order_do_not_corrupt_prefix():
    features = WindowFeatures(window=3)
    features.update(event(1, 1, 1))
    features.update(event(1, 2, 2))
    for invalid in (event(1, 2, 999), event(1, 1, 999)):
        with pytest.raises(ValueError):
            features.update(invalid)
    after_rejection = features.update(event(1, 3, 3))
    reference = offline_features([event(1, 1, 1), event(1, 2, 2), event(1, 3, 3)], window=3)[-1]
    np.testing.assert_allclose(after_rejection, reference)


def test_parse_rejects_duplicate_out_of_order_or_invalid_identifiers(tmp_path):
    path = tmp_path / 'bad.txt'
    for content in (
        row(1, 1) + '\n' + row(1, 1),
        row(1, 2) + '\n' + row(1, 1),
        row(0, 1),
        row(1, 0),
        row(1.5, 1),
    ):
        path.write_text(content + '\n')
        with pytest.raises(ValueError):
            read_cmapss(path)


def test_official_endpoint_labels_have_one_value_per_unit(tmp_path):
    from predictive_intelligence.data import test_endpoint_labels as endpoint_labels
    events = [event(1, 1), event(1, 2), event(2, 1)]
    path = tmp_path / 'RUL_FD001.txt'
    path.write_text('15\n20\n')
    assert endpoint_labels(path, events) == {1: 15.0, 2: 20.0}
    for bad in ('15\n', '15\n-1\n', 'nan\n20\n'):
        path.write_text(bad)
        with pytest.raises(ValueError):
            endpoint_labels(path, events)


def test_synthetic_test_trajectories_are_independent(tmp_path):
    from predictive_intelligence.data import generate_demo
    generate_demo(tmp_path, units=10, seed=7)
    train = read_cmapss(tmp_path / 'train_FD001.txt')
    test = read_cmapss(tmp_path / 'test_FD001.txt')
    train_initial = {e.unit_id: e.sensors for e in train if e.cycle == 1}
    test_initial = {e.unit_id: e.sensors for e in test if e.cycle == 1}
    assert any(train_initial.get(unit) != sensors for unit, sensors in test_initial.items())
    assert 'SYNTHETIC' in (tmp_path / 'manifest.json').read_text()
