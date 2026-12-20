"""One local worker owns the simulated fleet, replay cursor and causal windows."""
import asyncio
from collections import deque
from contextlib import asynccontextmanager
import math
import os
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, Field

from .data import dataset_id, Event, read_cmapss, dataset_source
from .features import WindowFeatures
from .model import predict
from .monitoring import DriftDetector
from .registry import Registry

Number = Annotated[float, Field(ge=-1e9, le=1e9, allow_inf_nan=False)]


class Sample(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    unit_id: int = Field(gt=0, le=2**31-1)
    cycle: int = Field(gt=0, le=10_000_000)
    settings: list[Number] = Field(min_length=3, max_length=3)
    sensors: list[Number] = Field(min_length=21, max_length=21)
    simulated: Literal[True]
    source: str = Field(min_length=1, max_length=160)

    def event(self):
        return Event(**self.model_dump())


class Batch(BaseModel):
    model_config = ConfigDict(extra='forbid')
    events: list[Sample] = Field(min_length=1, max_length=512)


class Fleet:
    def __init__(self):
        self.lock = RLock()
        self.registry = Registry(os.getenv('PI_ARTIFACTS', 'artifacts'))
        self.data = Path(os.getenv('PI_DATA', 'data/demo'))
        self.task = None
        self.error = None
        self.metrics = CollectorRegistry()
        self.count = Counter('pi_events', 'Accepted simulated cycles', registry=self.metrics)
        self.alarm = Counter('pi_alerts', 'Transitions into the maintenance horizon', registry=self.metrics)
        self.latency = Histogram('pi_inference_seconds', 'Feature-ready model call', registry=self.metrics,
                                 buckets=(.0001, .0005, .001, .005, .01, .05, .1, 1))
        self.shift = Gauge('pi_drift_score', 'Maximum standardized mean shift', registry=self.metrics)
        self.meta = None
        self.latest = {}
        self.alerts = deque(maxlen=50)
        self.times = deque(maxlen=500)
        self.drift = {'ready': False, 'score': 0, 'drift': False}
        self.total = 0
        self.stream = None
        self.cursor = 0
        self.history = {}
        version = self.registry.state()['champion']
        if version:
            self.model, self.norm, self.meta = self.registry.load_version(version)
            self.features = WindowFeatures(self.meta['window'], self.meta.get('conditions'))
            self.detector = DriftDetector(self.meta['reference_sensors'])

    def ready(self):
        if not self.meta:
            raise HTTPException(503, 'Promote a candidate and restart the API')
        return self.meta['version']

    def score(self, features):
        started = perf_counter()
        rul = float(predict(self.model, self.norm, features)[0])
        elapsed = perf_counter() - started
        if not math.isfinite(rul):
            raise HTTPException(422, 'Nonfinite prediction')
        self.latency.observe(elapsed)
        self.times.append(elapsed * 1000)
        return {'rul': rul, 'alert': rul <= 30, 'model_version': self.meta['version'],
                'inference_ms': elapsed * 1000, 'simulated': True}

    def ingest(self, event, stream):
        with self.lock:
            self.ready()
            if self.stream and self.stream != stream:
                raise HTTPException(409, 'Separate external ingestion and native replay into distinct sessions')
            unit = event.unit_id
            previous = self.latest.get(unit)
            if previous and previous['source'] != event.source:
                raise HTTPException(409, 'Source changed for active unit')
            if not previous and len(self.latest) >= 1024:
                raise HTTPException(429, 'Fleet capacity reached')
            try:
                vector = self.features.update(event)
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            result = self.score(vector)
            self.stream = stream
            self.drift = self.detector.update(event.sensors)
            self.shift.set(self.drift['score'])
            result.update(unit_id=unit, cycle=event.cycle, source=event.source, drift=self.drift)
            self.latest[unit] = result
            self.history.setdefault(unit, deque(maxlen=120)).append([event.cycle, result['rul']])
            if result['alert'] and not (previous and previous['alert']):
                self.alerts.appendleft(result)
                self.alarm.inc()
            self.total += 1
            self.count.inc()
            return result

    async def replay(self, interval, limit):
        try:
            def load():
                source = dataset_source(self.data)
                if source != self.meta['source']:
                    raise ValueError('Replay data and model sources differ')
                events = read_cmapss(self.data / f'train_{dataset_id(self.data)}.txt', source)
                units = set(self.meta['split_unit_ids']['test'])
                return sorted((e for e in events if e.unit_id in units), key=lambda e: (e.cycle, e.unit_id))
            rows = await asyncio.to_thread(load)
            if not rows:
                raise ValueError('No matching held-out units')
            if self.cursor >= len(rows):
                with self.lock:
                    self.cursor = self.total = 0
                    self.latest.clear()
                    self.alerts.clear()
                    self.history.clear()
                    self.features = WindowFeatures(self.meta['window'], self.meta.get('conditions'))
                    self.detector = DriftDetector(self.meta['reference_sensors'])
            for event in rows[self.cursor:self.cursor + limit]:
                self.ingest(event, 'native')
                self.cursor += 1
                await asyncio.sleep(interval)
        except Exception as exc:
            self.error = str(exc)

    def start(self, interval, limit):
        self.ready()
        with self.lock:
            if self.stream == 'external' or (self.task and not self.task.done()):
                raise HTTPException(409, 'An input stream is already active')
            self.stream = 'native'
            self.error = None
            self.task = asyncio.create_task(self.replay(interval, limit))
        return {'running': True}


@asynccontextmanager
async def lifespan(app):
    app.state.fleet = fleet = Fleet()
    if os.getenv('PI_AUTOREPLAY') == '1' and fleet.meta:
        fleet.start(.03, 50000)
    yield
    await stop()


app = FastAPI(title='Simulated turbofan RUL service', lifespan=lifespan)


@app.get('/', response_class=HTMLResponse)
def dashboard():
    return Path(__file__).with_name('dashboard.html').read_text()


@app.get('/health')
def health():
    return {'status': 'ok', 'simulated': True}


@app.get('/ready')
def ready():
    return {'model_version': app.state.fleet.ready()}


@app.get('/metrics')
def metrics():
    return Response(generate_latest(app.state.fleet.metrics), media_type=CONTENT_TYPE_LATEST)


@app.post('/api/infer')
def infer(body: Sample | Batch):
    fleet = app.state.fleet
    fleet.ready()
    rows = body.events if isinstance(body, Batch) else [body]
    if len({(e.unit_id, e.source) for e in rows}) != 1:
        raise HTTPException(422, 'A prediction window requires a single unit and source')
    window = WindowFeatures(fleet.meta['window'], fleet.meta.get('conditions'))
    try:
        for row in rows:
            vector = window.update(row.event())
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    with fleet.lock:
        return fleet.score(vector)


@app.post('/api/predict')
@app.post('/api/telemetry')
def telemetry(body: Sample):
    return app.state.fleet.ingest(body.event(), 'external')


@app.post('/api/replay/start')
async def start(interval: float = Query(.03, ge=.001, le=10), limit: int = Query(50000, ge=1, le=100000)):
    return app.state.fleet.start(interval, limit)


@app.post('/api/replay/stop')
async def stop():
    task = app.state.fleet.task
    if task and not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return {'running': False}


@app.get('/api/state')
def state():
    f = app.state.fleet
    with f.lock:
        times = sorted(f.times)
        return dict(simulated=True, events=f.total, running=bool(f.task and not f.task.done()),
                    stream=f.stream, error=f.error, drift=f.drift, alerts=list(f.alerts),
                    units=list(f.latest.values()), history={u: list(v) for u, v in f.history.items()},
                    p95_ms=times[math.ceil(.95 * len(times))-1] if times else None,
                    model_version=f.meta and f.meta['version'], source=f.meta and f.meta['source'])
