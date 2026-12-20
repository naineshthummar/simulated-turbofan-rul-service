"""Estimate variability from training randomness on a fixed engine split."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from compare_windows import DATA, SEEDS, summary
from predictive_intelligence.model import train


def run(task):
    name, seed = task
    with TemporaryDirectory() as registry:
        meta = train(DATA[name], registry, seed=seed, split_seed=42, epochs=25)
    metrics = meta['metrics']
    values = {}
    for split in ('validation', 'test'):
        values[split + '_mae'] = metrics[split]['unit_held_out_mae']
        for key in ('alert_precision', 'alert_recall', 'median_first_alert_lead_cycles'):
            values[split + '_' + key] = metrics[split]['alerts'][key]
    for split in ('official_test', 'official_test_capped'):
        for key in ('endpoint_mae', 'endpoint_rmse', 'nasa_score'):
            values[split + '_' + key] = metrics[split][key]
    return dict(subset=name, seed=seed, split_seed=meta['split_seed'], window=meta['window'],
                split_fingerprint=meta['split_fingerprint'], gate_passed=meta['gate']['passed'],
                scores=values)


def aggregate(rows):
    if sorted(row['seed'] for row in rows) != list(SEEDS):
        raise ValueError('All five training seeds are required')
    if len({(r['subset'], r['window'], r['split_fingerprint']) for r in rows}) != 1:
        raise ValueError('Cannot pool different fleets, windows or engine splits')
    return {key: summary([row['scores'][key] for row in rows]) for key in rows[0]['scores']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, [(name, seed) for seed in SEEDS for name in DATA]))
    report = {'epochs': 25, 'rul_cap': 125}
    for subset in DATA:
        runs = [r for r in rows if r['subset'] == subset]
        report[subset] = {'summary': aggregate(runs), 'runs': runs}
    Path('reports/seeds.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
