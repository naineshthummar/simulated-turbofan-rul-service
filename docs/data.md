# Data provenance and evaluation policy

The telemetry stream is a **simulated replay**, never a live equipment connection. NASA C-MAPSS itself consists of simulated turbofan degradation trajectories. A separate generated demo fixture is available only for local smoke tests; fixture results must never be reported as NASA benchmark results.

## NASA FD001 and FD002 import

The NASA dataset catalog entry `cmapss-jet-engine-simulated-data` lists the official legacy archive at:

https://data.nasa.gov/docs/legacy/CMAPSSData.zip

Source metadata: https://data.nasa.gov/api/3/action/package_show?id=cmapss-jet-engine-simulated-data

Archive SHA-256 verified during this project setup:

`74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f`

The NASA PCoE page's S3 link returned HTTP 403 at setup time; the catalog's NASA-hosted legacy archive succeeded. The import script defaults to that official URL and known checksum, extracts only `train_FD00*.txt`, `test_FD00*.txt`, and `RUL_FD00*.txt` into fixed basenames, and records source, timestamp, archive hash, and file hashes in `manifest.json`. It never executes archive content or extracts archive paths.

```sh
python scripts/download_data.py --output data/cmapss
# Or explicitly import an existing verified archive:
python scripts/download_data.py --archive /absolute/path/CMAPSSData.zip \
  --sha256 74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f \
  --output data/cmapss
```

Output must be an empty/new directory. A changed upstream archive fails the default checksum check; inspect the new source before supplying a new expected checksum. Raw datasets and archives are ignored by Git and are not redistributed. Retain the NASA citation and review source usage terms before redistributing data.

Citation: A. Saxena and K. Goebel (2008), *Turbofan Engine Degradation Simulation Data Set*, NASA Ames Prognostics Data Repository, NASA Ames, Moffett Field, CA.

## Evaluation boundaries

- Split complete engine units, never randomly split overlapping windows.
- Fit normalization only on training units; the held-out validation and official test units must not influence preprocessing or training.
- Features must use only the current and previous sensor cycles of the same engine.
- Official FD001 and FD002 test sequences stop before failure. The supplied `RUL_FD00*.txt` values are the true remaining life at each unit's last observed cycle; do not assume the final observed cycle is failure.
- Keep validation metrics for model selection/promotion separate from final test reporting.
- Report engine-balanced window MAE and official test endpoint MAE with units and sample counts. They answer different questions and are not directly interchangeable.
- Alert precision must state its event definition and denominator. Lead time is measured in observed engine cycles, not real wall-clock hours. An absence of alerts produces an undefined precision, not a perfect score.
- Drift evaluation uses a defined injected shift experiment and stable control windows. Detection rate, false-positive rate, and delay require their own labels and counts; a live drift flag alone is not a measured detection performance result.
- Never infer operational safety or maintenance readiness from this portfolio benchmark.

## Scoring policy v2

Training, validation, internal test regression errors and the validation baseline use min(actual RUL, 125). The promotion gate uses the mean of per-engine MAEs. The diagnostic `uncapped_row_mae` weights each row equally and uses original labels. Alert lead times always use actual cycles to failure. Official endpoint metrics use original labels in `official_test` and capped labels in `official_test_capped`. Neither determines promotion.
