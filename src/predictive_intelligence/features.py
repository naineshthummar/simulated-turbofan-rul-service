"""One causal feature implementation shared by training and online ingestion."""
from collections import deque
import numpy as np


def condition_key(event):
    # In FD002 the first setting alone separates the six regimes.
    return str(round(event.settings[0]))


def fit_conditions(training_events):
    groups = {}
    for event in training_events:
        groups.setdefault(condition_key(event), []).append(event.sensors)
    stats = {}
    for key, rows in groups.items():
        values = np.asarray(rows, dtype=np.float64)
        scale = values.std(axis=0)
        stats[key] = {'mean': values.mean(axis=0).tolist(),
                      'scale': np.where(scale < 1e-6, 1., scale).tolist()}
    return stats


class WindowFeatures:
    def __init__(self, window=10, conditions=None):
        if window < 2:
            raise ValueError('window must be at least two')
        self.window = window
        self.conditions = {key: (np.asarray(stats['mean']), np.asarray(stats['scale']))
                           for key, stats in (conditions or {}).items()}
        self.history = {}
        self.last = {}

    def update(self, event):
        if event.cycle <= self.last.get(event.unit_id, 0):
            raise ValueError('Duplicate or out-of-order cycle')
        sensors = event.sensors
        if self.conditions:
            key = condition_key(event)
            if key not in self.conditions:
                raise ValueError('Operating condition absent from training data')
            mean, scale = self.conditions[key]
            sensors = (np.asarray(sensors) - mean) / scale
        history = self.history.setdefault(event.unit_id, deque(maxlen=self.window))
        history.append((event.cycle, sensors))
        self.last[event.unit_id] = event.cycle
        matrix = np.asarray([s for _, s in history], dtype=np.float32)
        # Slope uses actual observed cycles, allowing gaps without inventing samples.
        cycles = np.asarray([c for c, _ in history], dtype=np.float32)
        centered = cycles - cycles.mean()
        denominator = float((centered * centered).sum())
        slope = (centered[:, None] * matrix).sum(0) / denominator if denominator > 0 else np.zeros(21)
        return np.concatenate([matrix[-1], matrix.mean(0), slope]).astype(np.float32)


def offline_features(events, window=10, conditions=None):
    builder = WindowFeatures(window, conditions)
    return np.stack([builder.update(event) for event in events])
