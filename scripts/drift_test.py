"""Measure false alarms and injected mean-shift sensitivity on matched fleet windows."""
import argparse
import json
from pathlib import Path
import numpy as np
from predictive_intelligence.data import dataset_id, read_cmapss, dataset_source
from predictive_intelligence.monitoring import DriftDetector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data/cmapss'))
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    parser.add_argument('--output', type=Path, default=Path('reports/drift.json'))
    args = parser.parse_args()
    meta = json.loads((args.artifacts / 'candidate.json').read_text())
    source = dataset_source(args.data)
    if meta['source'] != source:
        raise ValueError('Candidate source and evaluation source differ')
    events = read_cmapss(args.data / f'test_{dataset_id(args.data)}.txt', source)
    rows = np.array([e.sensors for e in sorted(events, key=lambda e: (e.cycle, e.unit_id))])
    reference = meta['reference_sensors']
    width = DriftDetector(reference).window
    pairs = len(rows) // (2 * width)
    if not pairs:
        raise ValueError('Need two complete windows')
    delays = []
    controls = 0
    for block in rows[:pairs * 2 * width].reshape(pairs, 2 * width, 21):
        control, shifted = DriftDetector(reference), DriftDetector(reference)
        for row in block[:width]:
            control.update(row)
            shifted.update(row)
        alarm = False
        delay = None
        for offset, row in enumerate(block[width:], 1):
            alarm |= control.update(row)['drift']
            altered = row.copy()
            altered[1] += 4 * shifted.std[1]
            if shifted.update(altered)['drift'] and delay is None:
                delay = offset
        controls += int(alarm)
        if delay is not None:
            delays.append(delay)
    report = dict(source=source, version=meta['version'], windows=pairs,
                  protocol='Non-overlapping paired blocks in cycle/unit order from truncated test fleet. '
                           'Warm up 64 rows, then monitor 64 rows with or without +4 training SD on sensor 2. '
                           'Count any alarm in the monitoring interval. Unmodified controls include natural degradation.',
                  window_rows=width, injected_detections=len(delays), detection_rate=len(delays)/pairs,
                  control_alarms=controls, control_alarm_rate=controls/pairs,
                  median_delay_rows_detected_only=float(np.median(delays)) if delays else None)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
