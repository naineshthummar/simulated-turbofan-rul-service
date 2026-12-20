"""One causal feature implementation shared by training and online ingestion."""
from collections import deque
import numpy as np


class WindowFeatures:
    def __init__(self, window=10):
        if window < 2:
            raise ValueError('window must be at least two')
        self.window = window
        self.history = {}
        self.last = {}

    def update(self, event):
        if event.cycle <= self.last.get(event.unit_id, 0):
            raise ValueError('Duplicate or out-of-order cycle')
        history = self.history.setdefault(event.unit_id, deque(maxlen=self.window))
        history.append((event.cycle, event.sensors))
        self.last[event.unit_id] = event.cycle
        matrix = np.asarray([s for _, s in history], dtype=np.float32)
        # Slope uses actual observed cycles, allowing gaps without inventing samples.
        cycles = np.asarray([c for c, _ in history], dtype=np.float32)
        centered = cycles - cycles.mean()
        denominator = float((centered * centered).sum())
        slope = (centered[:, None] * matrix).sum(0) / denominator if denominator > 0 else np.zeros(21)
        return np.concatenate([matrix[-1], matrix.mean(0), slope]).astype(np.float32)


def offline_features(events, window=10):
    builder = WindowFeatures(window)
    return np.stack([builder.update(event) for event in events])
