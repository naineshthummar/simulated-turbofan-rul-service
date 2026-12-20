from types import SimpleNamespace

import pytest

from predictive_intelligence.data import split_units
from scripts.compare_windows import SEEDS, summary, validation_split


@pytest.mark.parametrize('size', [100, 260])
def test_folds_cover_development_engines_once_and_isolate_test(size):
    events = [SimpleNamespace(unit_id=i) for i in range(size) for _ in range(2)]
    groups = split_units(events, seed=42)
    test = {e.unit_id for e in groups['test']}
    seen = set()
    for fold in range(5):
        train, validation = validation_split(groups, fold)
        fit = {e.unit_id for e in train}
        held = {e.unit_id for e in validation}
        assert not fit & held
        assert not held & seen
        assert (fit | held) == set(range(size)) - test
        seen.update(held)
    assert seen == set(range(size)) - test
    assert validation_split(groups, None) == (groups['train'], groups['validation'])


def test_summary_uses_sample_deviation():
    result = summary(list(SEEDS))
    assert result['mean'] == 44
    assert result['sample_sd'] == pytest.approx(2.5 ** .5)


def test_reports_match_individual_runs():
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / 'reports'
    windows = json.loads((root / 'windows.json').read_text())
    benchmarks = json.loads((root / 'seeds.json').read_text())
    for subset in ('FD001', 'FD002'):
        fixed = windows[subset]['fixed_split']
        folds = windows[subset]['five_fold']
        final = benchmarks[subset]
        assert [r['seed'] for r in final['runs']] == list(SEEDS)
        assert [r['seed'] for r in fixed['runs']] == list(SEEDS)
        assert [r['fold'] for r in folds['runs']] == list(range(5))
        assert len({r['split_fingerprint'] for r in final['runs']}) == 1
        for group in (fixed, folds, final):
            for key, stats in group['summary'].items():
                assert stats == pytest.approx(summary([r['scores'][key] for r in group['runs']]))
        for a, b in zip(fixed['runs'], final['runs']):
            key = ('global_' if subset == 'FD001' else 'condition_') + str(b['window'])
            assert a['scores'][key] == pytest.approx(b['scores']['validation_mae'], abs=1e-4)
