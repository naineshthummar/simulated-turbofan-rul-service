#!/usr/bin/env python3
"""Bounded HTTP load test; measures client-observed endpoint latency, not model-only time."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import statistics
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def percentile(values: list[float], percentile_value: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile_value
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def request_once(url: str, payload: bytes | None, timeout: float, method: str) -> dict:
    started = time.perf_counter()
    status = 0
    message = None
    try:
        headers = {'Content-Type': 'application/json'} if payload is not None else {}
        request = Request(url, data=payload, headers=headers, method=method)
        with urlopen(request, timeout=timeout) as response:
            response.read()
            status = response.status
    except HTTPError as exc:
        status = exc.code
        message = f'HTTP {status}'
    except (URLError, TimeoutError, OSError) as exc:
        message = type(exc).__name__
    return {'latency_ms': (time.perf_counter() - started) * 1000,
            'status': status, 'success': 200 <= status < 300, 'error': message}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000/api/infer')
    parser.add_argument('--payload', type=Path, help='JSON request body; required for POST')
    parser.add_argument('--method', choices=['GET', 'POST'], default='POST')
    parser.add_argument('--requests', type=int, default=300)
    parser.add_argument('--concurrency', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--timeout', type=float, default=10)
    parser.add_argument('--output', type=Path, default=Path('reports/local-load-test.json'))
    args = parser.parse_args()
    if not (1 <= args.requests <= 100000 and 1 <= args.concurrency <= 128 and 0 <= args.warmup <= 1000 and args.timeout > 0):
        parser.error('Use 1..100000 requests, 1..128 concurrency, 0..1000 warmup, positive timeout')
    if args.method == 'POST' and args.payload is None:
        parser.error('--payload is required for POST; use a valid stateless prediction request')
    payload = json.dumps(json.loads(args.payload.read_text())).encode() if args.payload else None
    for _ in range(args.warmup):
        result = request_once(args.url, payload, args.timeout, args.method)
        if not result['success']:
            raise SystemExit(f'Warmup failed: {result["status"]} {result["error"]}; no benchmark reported')
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        results = list(executor.map(lambda _: request_once(args.url, payload, args.timeout, args.method), range(args.requests)))
    elapsed = time.perf_counter() - started
    successes = [r['latency_ms'] for r in results if r['success']]
    all_latencies = [r['latency_ms'] for r in results]
    errors = [r for r in results if not r['success']]
    report = {
        'generated_at': datetime.now(timezone.utc).isoformat(),
        'benchmark': 'HTTP endpoint, client-observed wall time; includes serialization/network/queueing',
        'url': args.url,
        'method': args.method,
        'requests': args.requests,
        'warmup_requests_excluded': args.warmup,
        'concurrency': args.concurrency,
        'elapsed_seconds': elapsed,
        'completed_requests_per_second': args.requests / elapsed,
        'successes': len(successes),
        'errors': len(errors),
        'error_rate': len(errors) / args.requests,
        'successful_latency_ms': {'p50': percentile(successes, 0.50), 'p95': percentile(successes, 0.95),
                                  'p99': percentile(successes, 0.99), 'mean': statistics.mean(successes) if successes else None},
        'all_request_latency_ms': {'p50': percentile(all_latencies, 0.50), 'p95': percentile(all_latencies, 0.95), 'p99': percentile(all_latencies, 0.99)},
        'status_counts': {str(code): sum(r['status'] == code for r in results) for code in sorted(set(r['status'] for r in results))},
        'first_errors': errors[:5],
        'environment': {'platform': platform.platform(), 'machine': platform.machine(), 'python': platform.python_version()},
        'limitations': ['Single-client closed-loop test; not an open-loop capacity estimate.',
                        'HTTP connection is opened per request; this is not isolated model inference latency.',
                        'Record API model version, data provenance, and server settings alongside this file.'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0 if not errors else 1


if __name__ == '__main__':
    raise SystemExit(main())
