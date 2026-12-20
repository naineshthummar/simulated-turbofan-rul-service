# How the history window was chosen

We compared 10, 30 and 60 cycles using mean absolute error in cycles. Each engine has equal weight. Each fit used 25 epochs, a 125-cycle cap and training-only preprocessing. FD001 has three candidate settings. FD002 has six because each window was tested with global and condition-specific scaling.

## Vary training randomness

The engine split stays fixed at seed 42. Each setting uses the same five training seeds (42–46), which vary network initialization and batch order. Entries show mean ± sample standard deviation over five fits. The validation sets contain 15 FD001 and 39 FD002 engines.

| Preprocessing | 10 cycles | 30 cycles | 60 cycles |
|---|---:|---:|---:|
| FD001 global | 12.28 ± 0.59 | 8.00 ± 0.55 | **6.88 ± 0.25** |
| FD002 global | 13.55 ± 0.36 | 13.99 ± 0.40 | 13.83 ± 0.54 |
| FD002 per condition | 13.26 ± 0.46 | 10.78 ± 0.82 | **9.78 ± 0.49** |

## Vary validation engines

We reserved the original internal test engines (15 FD001 and 39 FD002) and kept both official fleets out of selection. We divided the remaining 85 FD001 and 221 FD002 engines into five folds. Each engine serves as validation exactly once. Each model trains on the other four folds with training seed 42. Entries show the unweighted mean ± sample standard deviation of five fold scores.

| Preprocessing | 10 cycles | 30 cycles | 60 cycles |
|---|---:|---:|---:|
| FD001 global | 13.01 ± 1.22 | 8.52 ± 0.88 | **7.23 ± 0.46** |
| FD002 global | 14.30 ± 0.83 | 15.20 ± 0.67 | 14.91 ± 0.95 |
| FD002 per condition | 13.75 ± 0.36 | 11.11 ± 0.37 | **10.07 ± 0.39** |

Both comparisons favored 60 cycles on average. For FD002 with condition scaling, 60 beat 30 in four of five paired seed runs and every fold. Seed 42 on the original split was the exception. These experiments isolate different sources of variation. They do not measure interactions between seeds and folds or establish statistical significance.

## Reproduce the results

After importing both datasets as described in the [README](../README.md), run from the project root with the virtual environment active.

```sh
python scripts/compare_windows.py --workers 2
python scripts/benchmark_seeds.py --workers 2
```

The [window comparison](../reports/windows.json) covers 90 fits on the training files. The [final benchmark](../reports/seeds.json) trains ten models in temporary registries on the original 70/15/15 split. It uses every seed, including any failed gates, and never promotes models. To retain an individual candidate, run e.g. `pi train --data data/cmapss --seed 43 --split-seed 42 --artifacts artifacts/seed43`. Without an explicit split seed, the CLI uses the training seed for both.

The headline averages five separate model scores. It does not evaluate an ensemble. The original official fleets were also evaluated in earlier releases. Earlier JSON reports outside windows.json and seeds.json are historical single runs.

For signed endpoint error d = prediction − label, the NASA score sums exp(−d/13) − 1 for d below zero and exp(d/10) − 1 otherwise. Lower is better. On FD002, even perfect capped predictions have a minimum RMSE of 18.32 against the original labels.
