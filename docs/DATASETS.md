# Pneuma Datasets

Each archive groups flights by dataset and binary label. Directory `0`
contains normal flights and directory `1` contains fault-labeled flights.

```text
tsfile_datasets/<dataset>_tsfile/<label>/<sample>.tsfile
```

| Dataset | Scenario | Aircraft family | Fault |
| --- | --- | --- | --- |
| dataset5 | 320-DIFF | A320 | Pressure-sensing line fault |
| dataset6 | 320-HPV | A320 | High-pressure valve fault |
| dataset7 | 320-PRV | A320 | Pressure-regulating valve fault |
| dataset8 | 320-WEAV | A320 | Bleed-air duct leakage |
| dataset8-1 | 320-LOW | A320 | PRV leakage with low transfer pressure |
| dataset10 | 321-DIFF | A321 | Pressure-sensing line fault |
| dataset11 | 321-WEAV | A321 | Bleed-air duct leakage |
| dataset13 | 787-CAC | B787 | Cabin air compressor fault |
| dataset14 | 777-PRSOV | B777 | Pressure-regulating and shutoff valve fault |

## Experiment protocol

| Task | Input | Output | Metric |
| --- | --- | --- | --- |
| Full-shot forecasting | 60 current-flight points | Next 20 points | Error |
| Foundation forecasting, history 5 | Five 80-point history segments and 60 current-flight points | Next 20 points | Error |
| Foundation history sweep | 220, 300, 460, 700, or 1020 points for history 2, 3, 5, 8, or 12 | Next 20 points | Error |
| Classification | One flight sequence, typically 2235 × 16 | Binary flight label | P@R10 |
| One-class anomaly detection | Flight sequences from the classification cache, with normal flights for training | Flight anomaly score | P@R10 |

Classification caches use 80 time points for dataset11, 2920 time points and
20 channels for dataset13, and 8 channels for dataset14. The anomaly launcher
resamples each flight to `SEQ_LEN` evenly spaced points and averages its
reconstruction errors to score the flight. It defaults to 200 points and
uses 80 in the smoke test.

### Windows and history

The builders select flights with the required channels, transitions, and
window lengths. The forecasting anchors are `predict_2_3`, `predict_4_5`,
`predict_5_6`, and `predict_8_9`. Standard forecasting caches use per-channel
mean and scale computed over the full 80-point segment, including the
20-point target.

Foundation history draws the preceding segments in chronological order
within each dataset. Both labels are included by default. For normal-only
forecasts, set `NORMAL_ONLY=1` when building history caches and launching the
forecast.

### Splits and seeds

Neural QAR experiments use chronological 70/10/20 splits within each class
and shuffle training batches. Explicit `split_flags` take precedence in
loaders that support them. The default `legacy_float` boundary uses
`int(n * (0.7 + 0.1))`. Set `SPLIT_BOUNDARY=integer` in the launchers to use
the integer boundary. The ROCKET and aeon runners also support
`rocket_float` and `floor_sum`.

`run.py --seed` seeds Python, NumPy, and PyTorch. Iteration `i` uses
`seed + i` and records its settings in `run_config.json`. Use a distinct
run tag for each configuration.

### Metrics

Forecasting Error is `(MAE + RMSE) / 2`, averaged across anchors for each
dataset. Forecasting Score averages `100 / (1 + dataset_Error)` across
datasets. The univariate comparison stacks the predicted channels in
feature order before computing Error for each dataset and anchor.

P@R10 is the precision at the highest score threshold where achieved fault
recall reaches 0.10 or higher. Tied scores enter together.
`ranking_metrics.json` records achieved recall, true positives, false
positives, and the precision envelope. Classification and anomaly-detection
Score is 100 times the mean dataset P@R10.

See the [machine-readable forecasting settings](../examples/qar_context60/protocol_context60.json).

## TsFile deidentification

Filenames and TsFile device paths use neutral sample identifiers in place of
aircraft registrations, flight numbers, routes, and original dates.
Artificial dates and sample ordinals preserve the flight order within each
dataset. The transformation regenerates TsFile metadata indices and bloom
filters, sets ZIP entry dates to 1980-01-01, and removes original ZIP
comments and auxiliary metadata. ZIP64 records store the sizes and offsets
needed for large archives.

Dataset membership, binary labels, measurement schemas, flight phases,
relative time ticks, and compressed signal values are retained. The writer
compares schemas and hashes of time and value chunks, reads back the neutral
device paths, and verifies ZIP member CRCs.

The release includes a checksum, verification summary, and a public manifest
with dataset IDs, labels, ordinals, and archive member names. The original
archive and the mapping and audit files are stored separately in the private
directory.

To produce a deidentified ZIP with the JDK and reader from the
[quick start](QUICKSTART.md), run:

```bash
python tools/prepare/deidentify_tsfile_archive.py \
  --input-zip /path/to/private/tsfile_datasets.zip \
  --output-dir /path/to/release/deidentified \
  --private-dir /path/to/private/deidentification_audit \
  --iotdb-lib data/iotdb-2.0.2-lib \
  --threads 4
```

Use two new, separate output directories. The default processes the full
input. Set `--limit-per-group` to select a pilot by dataset and label. Pass
the resulting ZIP as `ZIP_PATH` to the
[cache preparation script](../scripts/reproduce/prepare_current_caches.sh).
