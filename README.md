# Simulated turbofan RUL service

Estimate remaining useful life (RUL) in engine cycles, inspect alerts, and monitor distribution shifts during **simulated telemetry replay**. The source is NASA’s C-MAPSS FD001 and FD002 turbofan simulations. There is no live machinery connection.

## Official test results

Each model uses seed 42, 25 epochs and one final prediction per engine. Training targets and predictions are bounded to 0–125 cycles. Both rows per fleet use identical predictions. Only the reference label changes.

| Subset | Engines | Reference | MAE (cycles) | RMSE (cycles) | NASA score |
|---|---:|---|---:|---:|---:|
| [FD001](reports/fd001-125.json) | 100 | Original | 10.48 | 13.89 | 307.63 |
| FD001 | 100 | Capped at 125 | 9.41 | 12.83 | 282.53 |
| [FD002](reports/fd002-125.json) | 259 | Original | 18.32 | 27.10 | 8,232.81 |
| FD002 | 259 | Capped at 125 | 10.82 | 15.39 | 1,554.55 |

On FD002, 57 of 259 labels exceed 125. Even perfect predictions up to the cap would give RMSE 18.32 against the original labels, computed as the root mean square of max(label − 125, 0). Compare results only under matching label policies and fleet sizes.

For error d = prediction − truth, sum exp(−d/13) − 1 for early predictions and exp(d/10) − 1 otherwise. Lower is better. The score penalizes late warnings more heavily and scales with fleet size. Reports without the -125 suffix describe the earlier uncapped release.

## Validation and model selection

The table shows engine-balanced validation MAE in cycles. Run `python scripts/compare_windows.py` after importing both datasets. It reads only the training files and selects no examples from the official test fleets. Each column uses the same split and network.

| Preprocessing | 10 cycles | 30 cycles | 60 cycles |
|---|---:|---:|---:|
| FD001 global | 11.61 | 8.02 | **6.92** |
| FD002 global | 13.06 | 13.70 | 13.88 |
| FD002 per condition | 13.14 | **9.74** | 10.30 |

The lowest validation MAE sets each default window. Internal held-out test MAE was 7.03 for FD001 and 11.88 for FD002. The training-mean baseline scored 36.95 and 36.94 on validation. The gate compares engine-balanced MAE with capped labels for both the candidate and baseline. The split fingerprint includes the scoring policy. Use a fresh artifact directory when moving from an uncapped validation registry.

## Run locally

Use Python 3.13, a fresh virtual environment and one API worker. Run from this directory. The download checks the archive against the recorded NASA checksum.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest -q
python scripts/download_data.py --output data/cmapss
pi train --data data/cmapss --epochs 25
```

If the files already exist, skip the download. Read the printed validation gate and version. For a passing candidate, replace VERSION with the identifier you reviewed in both places.

```sh
pi promote --version VERSION --approve VERSION
pi status
PI_DATA=data/cmapss PI_AUTOREPLAY=1 uvicorn predictive_intelligence.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [the dashboard](http://127.0.0.1:8000), [API docs](http://127.0.0.1:8000/docs) or [Prometheus metrics](http://127.0.0.1:8000/metrics). Native replay interleaves complete held-out development trajectories by cycle and unit. To send the independent truncated test fleet instead, start a fresh API with PI_AUTOREPLAY=0, then run `pi replay --transport http --limit 5000`. Keep streams in separate sessions because unit numbers overlap.

For an offline smoke test after package installation, run `pi demo --output data/demo`, then `pi train --data data/demo --artifacts artifacts/demo`. Add `--artifacts artifacts/demo` to promotion and set PI_DATA=data/demo and PI_ARTIFACTS=artifacts/demo when serving. Generated fixtures have independent fleets and should only be used for testing.

## Run FD002 separately

Keep each subset in its own directory and use a fresh registry for capped models. For an existing archive, add `--archive data/raw/cmapss-source.zip` to the download command.

```sh
python scripts/download_data.py --subset FD002 --output data/fd002
pi train --data data/fd002 --artifacts artifacts/fd002 --epochs 25
# After reviewing a passing candidate, substitute its version below.
pi promote --artifacts artifacts/fd002 --version VERSION --approve VERSION
PI_DATA=data/fd002 PI_ARTIFACTS=artifacts/fd002 PI_AUTOREPLAY=1 uvicorn predictive_intelligence.api:app --host 127.0.0.1 --port 8002 --workers 1
```

## Experiment and deployment policy

The 70/15/15 development split assigns each engine to one group. The PyTorch network receives each sensor’s current value, trailing mean and slope over up to 60 observations for FD001 and 30 for FD002. For FD002, rounding the first operating setting separates six groups (0, 10, 20, 25, 35, 42). Each row is standardized with its group's training sensor means and scales before rolling features are computed. Unknown groups are rejected. The registry stores these statistics for batch and streaming inference. Drift monitoring tracks raw sensor distributions, so changes in the operating mix can still trigger drift warnings. Normalization and drift reference samples use training units only. Evaluate trajectory MAE by averaging each engine’s mean absolute error equally. Separately, evaluate the last prediction for each of the truncated NASA test units against its supplied remaining-life label.

A positive alert means predicted RUL at most 30 cycles. Precision is the fraction of positive rows with true RUL at most 30. Median lead measures cycles remaining at each alerted engine’s first alarm, including premature alarms. Report coverage alongside it because missed units have no first alarm. Use complete trajectories for these metrics.

Inspect drift before retraining. Confirm a sustained change, check sensor quality and acquire failure labels before training a candidate. For a controlled retraining and rollback demonstration, run the following against the same dataset and split.

```sh
pi train --epochs 30 --seed 42
pi status
pi promote --version NEW_VERSION --approve NEW_VERSION
pi status
pi rollback --approve PREVIOUS_VERSION
```

Only promote when the candidate passes the validation ceiling of 45 cycles, training-mean baseline and non-regression check against the current champion. A failed gate leaves the serving pointer intact. For a deterministic lifecycle exercise, repeat the original training configuration to produce another version with matching validation quality. Restart the API after each pointer change and check /ready. The approval string binds the command to a version. Local file permissions govern access. Run registry mutations serially.

For optional MLflow tracking install `python -m pip install -e '.[mlflow]'`, start `docker compose --profile tracking up -d mlflow` and add `--mlflow-uri http://127.0.0.1:5000` to each training command. Keep the tracking service available during promotion and rollback. Serving reads the local registry including its fitted normalizer.

## Kafka and Prometheus

Train and promote on the host first. Start a fresh session with port 8000 free. Use the host identity so the read-only container can read private local model metadata.

```sh
export PI_UID="$(id -u)" PI_GID="$(id -g)"
docker compose config --quiet
docker compose up -d --build kafka kafka-init api consumer prometheus
docker compose --profile replay run --rm replay
docker compose logs consumer
docker compose down
```

The producer publishes up to 5,000 simulated test events to one partition. The consumer commits after successful ingestion or an explicitly identified stale cycle, which it logs. Other errors stop consumption. API windows disappear on restart while Kafka offsets persist. For a fresh replay, restart the API before sending the same trajectories again. Inspect [Prometheus](http://127.0.0.1:9090) for scrape health. This single-broker, unauthenticated loopback configuration is for local evaluation.

## Measure

Run the drift experiment against the latest candidate. For a reproducible HTTP test, generate a ten-cycle payload locally and run the benchmark against a serving champion.

```sh
python scripts/drift_test.py
python - <<'PY'
import json
from pathlib import Path
from predictive_intelligence.data import read_cmapss
rows = read_cmapss('data/cmapss/test_FD001.txt')
Path('data/payload.json').write_text(json.dumps({'events': [e.payload() for e in rows[:10]]}))
PY
python scripts/load_test.py --payload data/payload.json --requests 300 --concurrency 8 --warmup 20
```

HTTP latency includes feature computation, queueing and transport. Model-only timing is instrumented separately. Drift uses 64-row windows against the training reference. The paired experiment injects a four-standard-deviation shift on sensor 2 and measures alarm frequency on unmodified controls. Natural degradation can also affect the controls. Results apply only to this experiment.

See [data and citation](docs/data.md), [architecture](docs/architecture.md), [acceptance criteria](docs/acceptance.md) and [measurement reports](reports/). CI runs tests on generated fixtures and checks Compose syntax. Native tests do not establish end-to-end Docker or Kafka behavior.
