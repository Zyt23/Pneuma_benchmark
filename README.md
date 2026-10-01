# Pneuma Benchmark

Pneuma is a time-series benchmark for aircraft pneumatic systems. It includes
forecasting, flight-level fault classification, and one-class anomaly detection.

## Quick start

Install the core dependencies and Apache TsFile reader using the
[setup guide](docs/QUICKSTART.md). The Python packages are listed in
`requirements.txt`. Install JDK 21 and the TsFile 2.1.0 JAR separately.
Place the deidentified archive at
`data/tsfile_datasets_deidentified.zip`, or set `ZIP_PATH` to the supplied ZIP.
From the repository root, run:

```bash
bash scripts/reproduce/run_quickstart_smoke.sh
```

The smoke test builds caches from dataset5 and runs a one-epoch forecasting,
classification, and anomaly-detection job. The
[synthetic examples](examples/qar_context60/README.md) demonstrate the loaders
and result tables with small generated arrays.

## Benchmark tasks

| Task | Setting | Main metric |
| --- | --- | --- |
| Full-shot forecasting | Current flight, 60 input points and 20 target points | Error |
| Foundation forecasting | Five prior 80-point segments plus 60 current points, with a 20-point target | Error |
| Classification | One flight-level sequence and binary label | P@R10 |
| One-class anomaly detection | Train on normal flights and rank test flights by reconstruction error | P@R10 |

Forecast Error is the average of MAE and RMSE. The
[experiment protocol](docs/DATASETS.md#experiment-protocol) defines the
splits, history, and aggregation used for each task.

## Documentation

| Guide | Contents |
| --- | --- |
| [Quick start](docs/QUICKSTART.md) | Installation, data placement, smoke tests, and optional models |
| [Datasets](docs/DATASETS.md) | Scenarios, experiment protocol, and deidentification |
| [Experiment launchers](scripts/reproduce/README.md) | Commands for the main experiments |
| [Synthetic examples](examples/qar_context60/README.md) | Example caches, smoke runs, and output files |

`run.py` is the training and evaluation entry point. Preprocessing helpers are
under `tools/prepare/` and `tools/tsfile/`. Result collectors are under
`tools/collect/`.

The code is distributed under the [MIT License](LICENSE). Dataset access and
external pretrained weights follow their respective terms.
