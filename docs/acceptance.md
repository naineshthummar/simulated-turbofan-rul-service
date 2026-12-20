# Acceptance criteria and review gates

This portfolio system predicts remaining useful life (RUL) from **simulated streaming telemetry**. C-MAPSS itself contains simulator-generated engine cycles; replay does not make it live aircraft telemetry. A synthetic schema-compatible demonstration is a separate dataset, never evidence of NASA benchmark performance.

## Data and leakage controls

- Parse FD001 or FD002 rows as unit, cycle, three operating settings, and 21 sensor values; reject malformed/non-finite rows and duplicate or non-increasing cycles within a unit.
- Training and validation units are disjoint. Official FD001 and FD002 test units are a separate split, even where numeric IDs overlap training IDs; dataset/split namespaces prevent overlap mistakes.
- Training labels are each training unit's last cycle minus current cycle, capped at 125. Official test RUL labels are remaining life at the last observed cycle, so an earlier row's label additionally includes the remaining observed cycles.
- Fit normalization only on training units. Every rolling feature uses the current and previous cycles of its unit, never future rows, final lifetime, or a target-derived value.
- Online and offline features for an identical prefix agree. Held-out unit-level reporting declares whether MAE is macro-averaged over units, endpoint-only, or event-weighted; those quantities are not interchangeable.

## Streaming, serving, and product

- Replay preserves time order per unit, declares the simulation clock/rate, and has bounded input/history. Duplicate or out-of-order telemetry is rejected without corrupting model state.
- Inference has explicit readiness and model/version metadata. The dashboard identifies simulated data, updates from actual application state, shows units, alerts, drift, model version, and service health.
- Alerts declare their horizon and threshold. Precision, recall, and first-alert lead time have explicit denominators, including false alerts and units without detected failures. Truncated test trajectories are not treated as observed failures.
- Prometheus metrics expose request/inference counts and latency plus meaningful stream/alert/drift state. Failed requests cannot masquerade as successful inference.
- Native demo runs without Kafka/Docker. Broker-backed mode uses Kafka-compatible transport with health/dependency checks, durable consumer state or clearly documented at-least-once/idempotency boundaries, and recoverable errors.

## Models, drift, and registry

- Seeded training and dataset provenance are recorded. No benchmark or load-test number is invented; reports include commands, dataset, sample size, model, and environment.
- Drift baseline is derived from training features only. Drift evaluation reports a defined shift detection rate and baseline false-positive rate; synthetic shift results are labelled synthetic and do not claim real-world detection accuracy.
- Registering a candidate cannot silently activate it. Promotion is gated by independently measured validation performance and an explicit approval record/command. Test metrics are not a promotion gate or tuning target.
- Active model changes are atomic; rollback selects the previously approved version and survives process restart. A failed or rejected candidate leaves the active model unchanged.
- MLflow tracking/registry integration is demonstrated with actual tracked runs or explicitly marked unverified; a local registry is not described as an MLflow registry.

## Delivery and release

- CI runs meaningful unit/integration tests. Load tests report failures, successful request count, duration/concurrency, and observed p95; a latency goal is separate from achieved results.
- Local deployment is reproducible with pinned dependency boundaries, configuration examples, source provenance, and documented commands. Docker files are not called verified unless built/run successfully.
- Reviewer returns PASS or FAIL with evidence. Publication uses a feature branch after PASS and human approval bound to the reviewed commit. No automatic merge, force push, repository/branch deletion, secrets, or credential files.

## Scope of verification

A complete code review is distinct from execution evidence. Native tests, actual NASA-data evaluation, live broker integration, container startup, browser dashboard checks, and remote CI each receive their own status. Unsupported environments or missing datasets remain explicit limitations rather than manufactured successes.
