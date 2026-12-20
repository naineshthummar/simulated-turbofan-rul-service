"""Compare preprocessing and history lengths on validation engines only."""
from pathlib import Path
import json

from predictive_intelligence.data import dataset_source, labels_from_run_to_failure, read_cmapss, split_units
from predictive_intelligence.model import evaluate, fit_model


def compare(subset, directory):
    groups = split_units(read_cmapss(directory / f'train_{subset}.txt', dataset_source(directory)), seed=42)
    validation = groups['validation']
    truth = labels_from_run_to_failure(validation)
    for window, by_condition in [(10, False), (30, False), (60, False)] + (
            [(10, True), (30, True), (60, True)] if subset == 'FD002' else []):
        model, norm, stats, _ = fit_model(groups['train'], 25, 42, window, by_condition)
        metrics, _ = evaluate(model, norm, validation, truth, window, stats)
        yield dict(subset=subset, window=window, conditions=len(stats),
                   validation_mae=metrics['unit_held_out_mae'])


if __name__ == '__main__':
    for name, folder in [('FD001', 'data/cmapss'), ('FD002', 'data/fd002')]:
        for result in compare(name, Path(folder)):
            print(json.dumps(result), flush=True)
