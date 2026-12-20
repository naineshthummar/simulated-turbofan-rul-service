# Architecture

This is a local portfolio system for predictive maintenance experimentation. Streaming is explicitly simulated. The native HTTP path supports development without Docker; the Kafka path demonstrates a broker-backed replay.

```mermaid
flowchart LR
    A[NASA C-MAPSS FD001 or FD002 files] --> B[Ordered simulated replay]
    B --> C[Kafka telemetry topic, one partition]
    C --> D[Consumer: acknowledge after API success]
    B -. native demo HTTP .-> E[FastAPI ingestion]
    D --> E
    E --> F[Causal per-engine rolling features]
    F --> G[PyTorch RUL model]
    G --> H[Predictions and alert decisions]
    F --> I[Drift monitor against training reference]
    H --> J[Live dashboard]
    I --> J
    E --> K[Prometheus scrape endpoint]
    L[Offline train: unit-disjoint splits] --> M[Candidate artifacts and validation report]
    M --> N[Validation gate and explicit approval]
    N --> O[Champion and previous model pointers]
    O --> G
    M -. optional tracking .-> P[MLflow SQLite registry]
```

The API runs as a single worker because feature windows/replay state live in process. Scaling workers without partition-aware external state would silently split engine histories; this configuration deliberately does not do that. The receiver rejects duplicate/out-of-order cycles rather than recomputing history. Kafka's single partition keeps the demonstration's replay globally ordered; per-engine keying is the extension point for a larger partitioned design.

The local artifact registry records immutable version directories plus atomic champion/previous references. A candidate is not automatically deployed. Promotion requires a passed validation gate and an explicit matching approval value; rollback points to a recorded previous version. The serving process must reload its champion according to the implemented lifecycle; see the commands in README. MLflow is an optional additional tracking/registry integration, not a mandatory remote service.

## Scope and limitations

- This is not a production aviation or machinery control system.
- The API has no public authentication layer. Published container ports bind to loopback; do not expose them to the Internet.
- In-memory telemetry state is not a durable event store. Restart/recovery is a demonstration boundary; Kafka offset handling alone does not make API state exactly-once or durable.
- A single-broker Kafka cluster is for reproducible local use, not fault tolerance.
- The simple drift monitor is interpretable and testable but is not a general proof of concept drift.
- Offline labels are available for the benchmark; in a real deployment, ground-truth failure labels arrive later and must be curated before retraining.
- Promotion is gated; drift detection does not grant training labels or automatic deployment permission.

## Technology choices

Python 3.13, PyTorch, FastAPI, Kafka, Prometheus, and optional MLflow. The dashboard is served by FastAPI using local static assets, without a separate Node build. This keeps the portfolio reproducible on a laptop. Docker Compose describes the full local topology; native execution is the fallback when Docker is unavailable.

Images are pinned to release tags for reproducibility: Kafka 4.4.0, Prometheus 3.17.0, MLflow 3.18.2. Tags are not cryptographic digest locks. Verify platform support and image provenance before a production deployment.
