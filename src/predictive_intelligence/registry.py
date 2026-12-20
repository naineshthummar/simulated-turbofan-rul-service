"""Local artifact registry with approval-bound promotion and atomic pointers."""
from pathlib import Path
import json
import math
import re
import os
import tempfile
import threading
import torch
from .model import RULModel, Normalizer
import numpy as np

_LOCK = threading.RLock()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.write-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class Registry:
    def __init__(self, root):
        self.root = Path(root)

    def state(self):
        path = self.root / 'registry.json'
        return json.loads(path.read_text()) if path.exists() else {'champion': None, 'previous': None, 'history': []}

    def metadata(self, version):
        if not isinstance(version, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', version):
            raise ValueError('Invalid model version')
        return json.loads((self.root / 'versions' / version / 'metadata.json').read_text())

    def versions(self):
        folder = self.root / 'versions'
        if not folder.exists():
            return []
        return [self.metadata(path.name) for path in sorted(folder.iterdir()) if path.is_dir() and (path / 'metadata.json').exists()]

    def _alias(self, metadata, alias):
        if 'mlflow' not in metadata:
            return
        from mlflow import MlflowClient
        config = metadata['mlflow']
        MlflowClient(tracking_uri=config['tracking_uri']).set_registered_model_alias(config['name'], alias, config['version'])

    def promote(self, version, approve):
        if approve != version:
            raise ValueError('Explicit approval must exactly match candidate version')
        with _LOCK:
            metadata = self.metadata(version)
            if not metadata.get('gate', {}).get('passed'):
                raise ValueError('Candidate failed its validation gate')
            value = metadata['metrics']['validation']['unit_held_out_mae']
            if not math.isfinite(value) or value > metadata['gate']['policy']['max_validation_mae'] or value > metadata['validation_baseline_mae']:
                raise ValueError('Validation evidence does not satisfy promotion policy')
            # Verify model can load before modifying any deployment pointer.
            self.load_version(version)
            state = self.state()
            if state['champion'] == version:
                return state
            if state['champion']:
                champion = self.metadata(state['champion'])
                if metadata['split_fingerprint'] != champion['split_fingerprint'] or value > champion['metrics']['validation']['unit_held_out_mae']:
                    raise ValueError('Candidate must match experimental split and not regress validation')
            # External MLflow alias must succeed before the local atomic pointer changes.
            self._alias(metadata, 'champion')
            previous = state['champion']
            state.update(champion=version, previous=previous)
            state['history'].append({'action': 'promote', 'from': previous, 'to': version})
            atomic_json(self.root / 'registry.json', state)
            return state

    def rollback(self, approve):
        with _LOCK:
            state = self.state()
            previous = state.get('previous')
            if not previous or approve != previous:
                raise ValueError('Explicit approval must match previous model version')
            metadata = self.metadata(previous)
            self.load_version(previous)
            self._alias(metadata, 'champion')
            current = state['champion']
            state.update(champion=previous, previous=current)
            state['history'].append({'action': 'rollback', 'from': current, 'to': previous})
            atomic_json(self.root / 'registry.json', state)
            return state

    def load_version(self, version):
        metadata = self.metadata(version)
        model = RULModel()
        model.load_state_dict(torch.load(self.root / 'versions' / version / 'model.pt', map_location='cpu', weights_only=True))
        model.eval()
        stats = metadata['normalizer']
        normalizer = Normalizer(np.asarray(stats['mean']), np.asarray(stats['scale']))
        return model, normalizer, metadata

    def load_champion(self):
        version = self.state().get('champion')
        if not version:
            raise ValueError('No champion model; train and explicitly promote a passing candidate')
        model, normalizer, metadata = self.load_version(version)
        return model, metadata
