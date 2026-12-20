"""CPU-sized PyTorch RUL regression with leakage-resistant unit-level evaluation."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import time
import uuid
import numpy as np
import torch
from torch import nn
from .data import dataset_id, read_cmapss, split_units, labels_from_run_to_failure, test_endpoint_labels, dataset_source
from .features import fit_conditions, offline_features
from .monitoring import alert_metrics


@dataclass
class Normalizer:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, train_x):
        x = np.asarray(train_x, dtype=np.float64)
        if x.ndim != 2 or not np.isfinite(x).all() or len(x) < 2:
            raise ValueError('Normalizer needs finite training feature rows')
        return cls(x.mean(0), np.maximum(x.std(0), 1e-6))

    def transform(self, x):
        values = (np.asarray(x) - self.mean) / self.scale
        if not np.isfinite(values).all():
            raise ValueError('Nonfinite normalized features')
        return values.astype(np.float32)


class RULModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(63, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.network(x).squeeze(-1)


RUL_CAP = 125


def endpoint_metrics(errors):
    """Signed errors are predicted minus observed cycles, one per engine."""
    d = np.asarray(errors, dtype=np.float64)
    return {'endpoint_mae': float(np.abs(d).mean()),
            'endpoint_rmse': float(np.sqrt(np.mean(d ** 2))),
            'nasa_score': float(np.expm1(np.where(d < 0, -d / 13, d / 10)).sum())}


def predict(model, normalizer, features):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim == 1:
        values = values[None, :]
    if values.shape[1] != 63:
        raise ValueError('Expected 63 feature columns')
    with torch.inference_mode():
        results = model(torch.from_numpy(normalizer.transform(values))).numpy() * 100.
    return np.clip(results, 0., RUL_CAP)


def evaluate(model, normalizer, events, truth, window=10, conditions=None):
    prediction = predict(model, normalizer, offline_features(events, window, conditions))
    units = np.array([e.unit_id for e in events])
    cycles = np.array([e.cycle for e in events])
    error = np.abs(prediction - np.minimum(truth, RUL_CAP))
    unit_mae = [float(error[units == unit].mean()) for unit in np.unique(units)]
    return {'uncapped_row_mae': float(np.abs(prediction - truth).mean()),
            'unit_held_out_mae': float(np.mean(unit_mae)), 'row_mae': float(error.mean()),
            'units': len(unit_mae), 'rows': len(events),
            'alerts': alert_metrics(prediction, truth, units, cycles)}, prediction


def fit_model(train_events, epochs, seed, window, by_condition):
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)
    conditions = fit_conditions(train_events) if by_condition else {}
    features = offline_features(train_events, window, conditions)
    normalizer = Normalizer.fit(features)
    targets = np.minimum(labels_from_run_to_failure(train_events), RUL_CAP)
    x, y = torch.from_numpy(normalizer.transform(features)), torch.from_numpy(targets / 100.)
    model = RULModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    generator = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(epochs):
        permutation = torch.randperm(len(x), generator=generator)
        for start in range(0, len(x), 256):
            indexes = permutation[start:start+256]
            optimizer.zero_grad()
            loss = nn.functional.mse_loss(model(x[indexes]), y[indexes])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
    model.eval()
    return model, normalizer, conditions, float(targets.mean())


def train(data_dir, artifacts, epochs=25, seed=42, window=None, mlflow_uri=None, max_validation_mae=45.,
          split_seed=None):
    if epochs < 1 or epochs > 500:
        raise ValueError('epochs must be in [1,500]')
    from .registry import Registry, atomic_json
    data_dir, artifacts = Path(data_dir), Path(artifacts)
    subset = dataset_id(data_dir)
    if window is None:
        window = 60
    source = dataset_source(data_dir)
    all_events = read_cmapss(data_dir / f'train_{subset}.txt', source)
    if split_seed is None:
        split_seed = seed
    groups = split_units(all_events, split_seed)
    train_events = groups['train']
    started = time.monotonic()
    model, normalizer, conditions, constant = fit_model(
        train_events, epochs, seed, window, subset == 'FD002')
    results = {}
    for split in ('validation', 'test'):
        events = groups[split]
        results[split], _ = evaluate(model, normalizer, events, labels_from_run_to_failure(events), window, conditions)
    validation_events = groups['validation']
    val_truth = np.minimum(labels_from_run_to_failure(validation_events), RUL_CAP)
    val_units = np.array([e.unit_id for e in validation_events])
    baseline = float(np.mean([np.abs(val_truth[val_units == u] - constant).mean() for u in np.unique(val_units)]))
    official = read_cmapss(data_dir / f'test_{subset}.txt', source)
    labels = test_endpoint_labels(data_dir / f'RUL_{subset}.txt', official)
    official_predictions = predict(model, normalizer, offline_features(official, window, conditions))
    last_positions = {}
    for i, event in enumerate(official):
        last_positions[event.unit_id] = i
    endpoint_error = [float(official_predictions[i]) - labels[unit] for unit, i in last_positions.items()]
    capped_errors = [float(official_predictions[i]) - min(labels[unit], RUL_CAP)
                     for unit, i in last_positions.items()]
    results['official_test_capped'] = {**endpoint_metrics(capped_errors), 'units': len(labels)}
    results['official_test'] = {**endpoint_metrics(endpoint_error), 'units': len(labels),
                                'namespace': 'official test fleet (independent of development train-file split)',
                                'alerts_evaluated': False, 'reason': 'truncated sequences are censored; failures are not observed'}
    version = time.strftime('%Y%m%dT%H%M%SZ', time.gmtime()) + '-' + uuid.uuid4().hex[:8]
    split_ids = {name: sorted({e.unit_id for e in events}) for name, events in groups.items()}
    policy = 'capped-validation-v2'
    split_spec = json.dumps([split_ids, RUL_CAP, policy], sort_keys=True).encode()
    fingerprint = hashlib.sha256((data_dir / f'train_{subset}.txt').read_bytes() + split_spec).hexdigest()
    val_mae = results['validation']['unit_held_out_mae']
    reasons = []
    if not np.isfinite(val_mae) or val_mae > max_validation_mae:
        reasons.append('Validation MAE exceeds the configured absolute ceiling')
    if val_mae > baseline:
        reasons.append('Candidate does not beat the training-only constant baseline')
    registry = Registry(artifacts)
    current = registry.state().get('champion')
    if current:
        champion = registry.metadata(current)
        if champion.get('split_fingerprint') != fingerprint:
            reasons.append('Champion and candidate split fingerprints differ; manual experimental redesign required')
        elif val_mae > champion['metrics']['validation']['unit_held_out_mae']:
            reasons.append('Candidate validation MAE regresses relative to champion')
    metadata = {'subset': subset, 'rul_cap': RUL_CAP, 'version': version, 'source': source, 'simulated_stream': True, 'seed': seed,
                'split_seed': split_seed, 'epochs': epochs, 'window': window, 'feature_size': 63, 'train_units': split_ids['train'],
                'split_unit_ids': split_ids, 'split_fingerprint': fingerprint,
                'normalizer': {'mean': normalizer.mean.tolist(), 'scale': normalizer.scale.tolist()},
                'conditions': conditions, 'evaluation_policy': policy,
                'training_baseline_mean_rul': constant, 'validation_baseline_mae': baseline,
                'metrics': results, 'training_seconds': time.monotonic() - started,
                'gate': {'passed': not reasons, 'reasons': reasons,
                         'policy': {'max_validation_mae': max_validation_mae, 'min_improvement_fraction': 0.,
                                    'test_metrics_used': False}},
                'reference_sensors': np.array([e.sensors for e in train_events[::max(1, len(train_events)//2000)]]).tolist()}
    target = artifacts / 'versions' / version
    target.mkdir(parents=True, exist_ok=False)
    torch.save(model.state_dict(), target / 'model.pt')
    if mlflow_uri:
        import mlflow
        import mlflow.pytorch
        mlflow.set_tracking_uri(mlflow_uri)
        mlflow.set_experiment('predictive-intelligence')
        with mlflow.start_run() as run:
            mlflow.log_params({'split_seed': split_seed, 'evaluation_policy': policy, 'condition_count': len(conditions), 'seed': seed, 'epochs': epochs, 'window': window, 'source': source, 'split_fingerprint': fingerprint})
            mlflow.log_metrics({'validation_unit_mae': val_mae, 'internal_test_unit_mae': results['test']['unit_held_out_mae'],
                                'capped_endpoint_rmse': results['official_test_capped']['endpoint_rmse'],
                                'capped_nasa_score': results['official_test_capped']['nasa_score'],
                                'official_endpoint_rmse': results['official_test']['endpoint_rmse'],
                                'official_nasa_score': results['official_test']['nasa_score'],
                                'official_endpoint_mae': results['official_test']['endpoint_mae']})
            logged = mlflow.pytorch.log_model(model, name='rul-model', input_example=x[:2].numpy(),
                                             pip_requirements=[f'torch=={torch.__version__}', f'numpy=={np.__version__}'])
            registered = mlflow.register_model(logged.model_uri, 'predictive-rul')
            mlflow.MlflowClient().set_registered_model_alias('predictive-rul', 'candidate', registered.version)
            metadata['mlflow'] = {'tracking_uri': mlflow_uri, 'name': 'predictive-rul', 'version': registered.version, 'run_id': run.info.run_id}
    atomic_json(target / 'metadata.json', metadata)
    atomic_json(artifacts / 'candidate.json', metadata)
    return metadata
