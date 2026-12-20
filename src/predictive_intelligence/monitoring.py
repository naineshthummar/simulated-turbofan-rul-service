"""Defined, auditable evaluation and lightweight standardized mean-shift monitoring."""
from collections import deque
import numpy as np


def alert_metrics(predictions, truth, unit_ids, cycles, horizon=30):
    predictions, truth = np.asarray(predictions), np.asarray(truth)
    units, cycles = np.asarray(unit_ids), np.asarray(cycles)
    flagged = predictions <= horizon
    true_positive = flagged & (truth <= horizon)
    leads = []
    for unit in np.unique(units):
        mask = units == unit
        positions = np.flatnonzero(mask & flagged)
        if len(positions):
            first = positions[np.argmin(cycles[positions])]
            # Run-to-failure evaluation only: true RUL at first alarm is lead time.
            leads.append(float(truth[first]))
    positives = int(flagged.sum())
    return {'alert_precision': float(true_positive.sum() / positives) if positives else None,
            'alert_recall': float(true_positive.sum() / (truth <= horizon).sum()) if (truth <= horizon).any() else None,
            'false_positive_rows': int((flagged & (truth > horizon)).sum()),
            'false_negative_rows': int(((~flagged) & (truth <= horizon)).sum()),
            'positive_alert_rows': positives, 'true_positive_rows': int(true_positive.sum()),
            'alerted_units': len(leads), 'total_units': int(len(np.unique(units))),
            'median_first_alert_lead_cycles': float(np.median(leads)) if leads else None,
            'horizon_cycles': horizon, 'precision_definition': 'row-level P(actual RUL <= horizon | predicted RUL <= horizon)',
            'lead_time_definition': 'true RUL at first alarm per alerted run-to-failure unit; missed units excluded and reported'}


class DriftDetector:
    def __init__(self, reference, window=64, threshold=2.5):
        reference = np.asarray(reference, dtype=float)
        if reference.ndim != 2 or reference.shape[1] != 21 or not np.isfinite(reference).all() or len(reference) < 2:
            raise ValueError('Expected finite training reference rows with 21 sensors')
        self.mean = reference.mean(0)
        self.std = np.maximum(reference.std(0), 1e-3)
        self.window = window
        self.threshold = threshold
        self.recent = deque(maxlen=window)

    def update(self, sensors):
        values = np.asarray(sensors, dtype=float)
        if values.shape != (21,) or not np.isfinite(values).all():
            raise ValueError('Invalid drift sample')
        self.recent.append(values)
        ready = len(self.recent) == self.window
        score = float(np.max(np.abs(np.asarray(self.recent).mean(0) - self.mean) / self.std)) if ready else 0.
        return {'ready': ready, 'drift': bool(ready and score > self.threshold), 'score': score,
                'threshold': self.threshold, 'window': self.window,
                'method': 'maximum per-sensor standardized window mean shift; not a calibrated probability'}
