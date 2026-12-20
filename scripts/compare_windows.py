"""Paired validation comparisons. Only the run-to-failure training files are read."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from predictive_intelligence.data import dataset_source, labels_from_run_to_failure, read_cmapss, split_units
from predictive_intelligence.model import evaluate, fit_model

SEEDS = (42, 43, 44, 45, 46)
FOLD_SEED = 42
DATA = {'FD001': Path('data/cmapss'), 'FD002': Path('data/fd002')}


def summary(values):
    return {'mean': mean(values), 'sample_sd': stdev(values)}


def validation_split(groups, fold):
    if fold is None:
        return groups['train'], groups['validation']
    pool = groups['train'] + groups['validation']
    units = np.array(sorted({e.unit_id for e in pool}))
    np.random.default_rng(FOLD_SEED).shuffle(units)
    held = set(np.array_split(units, 5)[fold])
    return ([e for e in pool if e.unit_id not in held],
            [e for e in pool if e.unit_id in held])


def compare(task):
    subset, fold, seed = task
    directory = DATA[subset]
    events = read_cmapss(directory / f'train_{subset}.txt', dataset_source(directory))
    train, validation = validation_split(split_units(events, seed=42), fold)
    truth = labels_from_run_to_failure(validation)
    scores = {}
    for by_condition in ([False, True] if subset == 'FD002' else [False]):
        for window in (10, 30, 60):
            model, norm, stats, _ = fit_model(train, 25, seed, window, by_condition)
            metrics, _ = evaluate(model, norm, validation, truth, window, stats)
            key = ('condition' if by_condition else 'global') + f'_{window}'
            scores[key] = metrics['unit_held_out_mae']
    return dict(subset=subset, fold=fold, seed=seed, validation_units=len({e.unit_id for e in validation}),
                scores=scores)


def aggregate(rows):
    if len(rows) != 5:
        raise ValueError('Expected five paired comparisons')
    return {key: summary([row['scores'][key] for row in rows]) for key in rows[0]['scores']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    tasks = [(name, fold, seed) for fold, seed in
             ([(None, s) for s in SEEDS] + [(i, 42) for i in range(5)])
             for name in ('FD002', 'FD001')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(compare, tasks):
            rows.append(row)
            print(row, flush=True)
    report = {'split_seed': 42, 'fold_seed': FOLD_SEED, 'epochs': 25}
    for subset in DATA:
        report[subset] = {}
        for mode in ('fixed_split', 'five_fold'):
            runs = [r for r in rows if r['subset'] == subset and (r['fold'] is None) == (mode == 'fixed_split')]
            report[subset][mode] = {'summary': aggregate(runs), 'runs': runs}
    Path('reports/windows.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
