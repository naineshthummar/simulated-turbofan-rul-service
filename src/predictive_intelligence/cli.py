"""Local training, controlled deployment and bounded simulated replay."""
import argparse
import json
from pathlib import Path
import time

from .data import dataset_id, dataset_source, generate_demo, read_cmapss


def replay(args):
    import httpx
    if not 1 <= args.limit <= 100000 or not 0 <= args.interval <= 60:
        raise ValueError('Specify 1–100000 events and 0–60 seconds between events')
    events = read_cmapss(args.data / f'test_{dataset_id(args.data)}.txt', dataset_source(args.data))
    ordered = sorted(events, key=lambda e: (e.cycle, e.unit_id))[:args.limit]
    if args.transport == 'kafka':
        from kafka import KafkaProducer
        producer = KafkaProducer(bootstrap_servers=args.bootstrap, acks='all')
        try:
            for event in ordered:
                producer.send('telemetry', key=str(event.unit_id).encode(),
                                   value=json.dumps(event.payload()).encode()).get(timeout=30)
                time.sleep(args.interval)
        finally:
            producer.close(timeout=10)
    else:
        with httpx.Client(base_url=args.api, timeout=15) as client:
            for event in ordered:
                client.post('/api/telemetry', json=event.payload()).raise_for_status()
                time.sleep(args.interval)
    return {'events': len(ordered), 'transport': args.transport, 'simulated': True}


def consume(args):
    import httpx
    from kafka import KafkaConsumer
    consumer = KafkaConsumer('telemetry', bootstrap_servers=args.bootstrap,
                             group_id='pi-local', auto_offset_reset='earliest',
                             enable_auto_commit=False, max_poll_records=1)
    try:
        with httpx.Client(base_url=args.api, timeout=15) as client:
            for record in consumer:
                response = client.post('/api/telemetry', json=json.loads(record.value))
                if response.status_code == 409 and response.json().get('detail') == 'Duplicate or out-of-order cycle':
                    print(f'Skipped stale telemetry at partition {record.partition}, offset {record.offset}', flush=True)
                else:
                    response.raise_for_status()
                consumer.commit()
    finally:
        consumer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    demo = commands.add_parser('demo')
    demo.add_argument('--output', type=Path, default=Path('data/demo'))
    demo.add_argument('--units', type=int, default=30)
    training = commands.add_parser('train')
    training.add_argument('--epochs', type=int, default=25)
    training.add_argument('--window', type=int, help='Default 60 cycles for both fleets')
    training.add_argument('--split-seed', type=int, help='Engine split seed (defaults to --seed)')
    training.add_argument('--mlflow-uri')
    for command in (demo, training):
        command.add_argument('--seed', type=int, default=42)
    promotion = commands.add_parser('promote')
    promotion.add_argument('--version', required=True)
    rollback = commands.add_parser('rollback')
    for command in (promotion, rollback):
        command.add_argument('--approve', required=True)
    for command in (training, promotion, rollback, commands.add_parser('status')):
        command.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    stream = commands.add_parser('replay')
    stream.add_argument('--transport', choices=['http', 'kafka'], default='http')
    stream.add_argument('--limit', type=int, default=5000)
    stream.add_argument('--interval', type=float, default=.1)
    for command in (training, stream):
        command.add_argument('--data', type=Path, default=Path('data/cmapss'))
    for command in (stream, commands.add_parser('consume')):
        command.add_argument('--bootstrap', default='localhost:19092')
        command.add_argument('--api', default='http://127.0.0.1:8000')
    args = parser.parse_args()
    if args.command == 'demo':
        result = generate_demo(args.output, args.units, args.seed)
    elif args.command == 'train':
        from .model import train
        metadata = train(args.data, args.artifacts, epochs=args.epochs, seed=args.seed,
                         window=args.window, mlflow_uri=args.mlflow_uri, split_seed=args.split_seed)
        result = {k: metadata[k] for k in ('version', 'source', 'metrics', 'gate')}
    elif args.command == 'consume':
        return consume(args)
    elif args.command == 'replay':
        result = replay(args)
    else:
        from .registry import Registry
        registry = Registry(args.artifacts)
        if args.command == 'promote':
            result = registry.promote(args.version, args.approve)
        elif args.command == 'rollback':
            result = registry.rollback(args.approve)
        else:
            result = registry.state()
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
