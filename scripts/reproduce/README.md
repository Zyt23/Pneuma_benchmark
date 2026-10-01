# Experiment Launchers

Run these commands from the repository root after following the
[quick start](../../docs/QUICKSTART.md). Use `DATA_ROOT` to select the generated
cache directory, `DATASETS` for dataset IDs, and `MODELS` for model names.

| Script | Experiment |
| --- | --- |
| `run_quickstart_smoke.sh` | Build small caches and run one epoch of forecasting, classification, and anomaly detection |
| `prepare_current_caches.sh` | Build classification, four-anchor forecasting, and history caches from `ZIP_PATH` |
| `run_current_fullshot_forecast.sh` | Full-shot 60-to-20 forecasting at the four anchors |
| `run_current_main_forecast.sh` | Foundation 460-to-20 forecasting with history 5 |
| `run_current_hist_analysis.sh` | Foundation forecasting with 2, 3, 5, 8, and 12 history segments |
| `run_current_unimulti.sh` | Multivariate forecasting and separate one-channel runs selected by `TARGETS` |
| `run_current_classification.sh` | Neural classification on flight-level caches |
| `run_current_anomaly.sh` | One-class reconstruction detection on the same flight-level caches |

For example, run DLinear forecasting on dataset5 using the caches under
`data/full/compact/`:

```bash
DATA_ROOT="$PWD/data/full" DATASETS=dataset5 MODELS=DLinear \
  bash scripts/reproduce/run_current_fullshot_forecast.sh
```

For a foundation model, choose the matching environment and weights from
the [optional models guide](../../docs/QUICKSTART.md#optional-models). In the
univariate comparison, run each feature index and assemble the predicted
channels in index order before computing the multivariate metric.

MiniROCKET and MultiROCKET use the
[ROCKET classifier runner](../classification/run_qar_rocket_classifiers.py).
The [experiment protocol](../../docs/DATASETS.md#experiment-protocol) lists
split, seed, and normal-only settings. Set a distinct `RUN_TAG` or
`RUN_TAG_PREFIX` for each experiment.
