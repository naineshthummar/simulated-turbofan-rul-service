"""C-MAPSS parsing and reproducible unit-disjoint experimental splits."""
from dataclasses import dataclass
from pathlib import Path
import json
import math
import numpy as np


@dataclass(frozen=True)
class Event:
    unit_id: int
    cycle: int
    settings: tuple[float, ...]
    sensors: tuple[float, ...]
    simulated: bool = True
    source: str = 'NASA C-MAPSS FD001 (simulated replay)'

    def __post_init__(self):
        if type(self.unit_id) is not int or type(self.cycle) is not int or self.unit_id < 1 or self.cycle < 1:
            raise ValueError('unit_id and cycle must be positive integers')
        if len(self.settings) != 3 or len(self.sensors) != 21:
            raise ValueError('Expected three settings and 21 sensors')
        if not all(math.isfinite(x) for x in (*self.settings, *self.sensors)):
            raise ValueError('Telemetry must be finite')
        if self.simulated is not True:
            raise ValueError('This platform only accepts explicitly simulated telemetry')

    def payload(self):
        return {'unit_id': self.unit_id, 'cycle': self.cycle, 'settings': list(self.settings),
                'sensors': list(self.sensors), 'simulated': True, 'source': self.source}


def read_cmapss(path, source='NASA C-MAPSS FD001 (simulated replay)'):
    events, last = [], {}
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 26:
            raise ValueError(f'Line {number}: expected 26 columns, got {len(values)}')
        try:
            raw = [float(x) for x in values]
            if not all(math.isfinite(x) for x in raw) or raw[0] != int(raw[0]) or raw[1] != int(raw[1]):
                raise ValueError('Nonfinite telemetry or noninteger identifiers')
            event = Event(int(raw[0]), int(raw[1]), tuple(raw[2:5]), tuple(raw[5:]), source=source)
        except (ValueError, OverflowError) as exc:
            raise ValueError(f'Line {number}: invalid telemetry') from exc
        if event.cycle <= last.get(event.unit_id, 0):
            raise ValueError(f'Line {number}: duplicate/out-of-order unit cycle')
        last[event.unit_id] = event.cycle
        events.append(event)
    if not events:
        raise ValueError('Dataset is empty')
    return events


def split_units(events, seed=42):
    ids = np.array(sorted({e.unit_id for e in events}))
    if len(ids) < 6:
        raise ValueError('At least six independent units are required')
    np.random.default_rng(seed).shuffle(ids)
    n_train, n_val = max(1, int(len(ids) * .7)), max(1, int(len(ids) * .15))
    groups = {'train': set(ids[:n_train]), 'validation': set(ids[n_train:n_train+n_val]), 'test': set(ids[n_train+n_val:])}
    return {key: [e for e in events if e.unit_id in group] for key, group in groups.items()}


def labels_from_run_to_failure(events):
    ends = {}
    for event in events:
        ends[event.unit_id] = max(ends.get(event.unit_id, 0), event.cycle)
    return np.array([ends[e.unit_id] - e.cycle for e in events], dtype=np.float32)


def test_endpoint_labels(path, events):
    values = np.loadtxt(path, ndmin=1)
    ids = sorted({e.unit_id for e in events})
    if ids != list(range(1, len(ids) + 1)) or len(values) != len(ids) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('RUL file must contain one nonnegative endpoint label per consecutive test unit')
    return {unit: float(value) for unit, value in zip(ids, values)}


def dataset_id(directory):
    subsets = [s for s in ('FD001', 'FD002') if (Path(directory) / f'train_{s}.txt').is_file()]
    if len(subsets) != 1:
        raise ValueError('Use one FD001 or FD002 training set per directory')
    return subsets[0]


def dataset_source(directory):
    manifest = Path(directory) / 'manifest.json'
    if manifest.exists():
        info = json.loads(manifest.read_text())
        return info.get('source') or (info.get('dataset', 'User-supplied C-MAPSS-format data') + ' (simulated replay)')
    provenance = Path(directory) / 'provenance.json'
    if provenance.exists():
        info = json.loads(provenance.read_text())
        return info.get('dataset', 'C-MAPSS-format data') + ' (simulated replay)'
    return 'User-supplied C-MAPSS-format data (simulated replay; unverified provenance)'


def generate_demo(output, units=30, seed=42):
    if units < 6:
        raise ValueError('At least six demo units are required')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any((output / name).exists() for name in ('train_FD001.txt', 'test_FD001.txt', 'RUL_FD001.txt')):
        raise ValueError('Refusing to overwrite an existing dataset')
    rng = np.random.default_rng(seed)
    rows, test_rows, ruls = [], [], []
    direction = np.linspace(.6, 1.4, 21)
    # Independent random trajectories for development and external test fleets.
    for fleet in ('development', 'external_test'):
        for unit in range(1, units + 1):
            life = int(rng.integers(100, 161))
            offset = rng.normal(0, .025, 21)
            cutoff = life - int(rng.integers(15, 55))
            for cycle in range(1, life + 1):
                sensors = (cycle / life) * direction + offset + rng.normal(0, .012, 21)
                line = ' '.join(map(str, [unit, cycle, 0., 0., 0., *sensors]))
                if fleet == 'development':
                    rows.append(line)
                elif cycle <= cutoff:
                    test_rows.append(line)
            if fleet == 'external_test':
                ruls.append(str(life - cutoff))
    for filename, lines in [('train_FD001.txt', rows), ('test_FD001.txt', test_rows), ('RUL_FD001.txt', ruls)]:
        (output / filename).write_text('\n'.join(lines) + '\n')
    (output / 'manifest.json').write_text(json.dumps({'source': 'SYNTHETIC DEMO — not NASA C-MAPSS', 'seed': seed, 'units': units}, indent=2))
    return str(output)
