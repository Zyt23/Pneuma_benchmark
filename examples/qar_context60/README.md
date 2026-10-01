# Context60 Examples

The `dataset_demo` arrays are generated examples for cache construction,
training, and result aggregation. Their shapes follow the
[Context60 protocol](protocol_context60.json).

## Generate example tables

From the repository root with NumPy installed:

```bash
bash examples/qar_context60/run_smoke.sh
```

On Windows, use PowerShell:

```powershell
powershell -File examples/qar_context60/run_smoke.ps1
```

The example writes its artifacts to `examples/qar_context60/outputs/smoke/`.

| Output | Contents |
| --- | --- |
| `main_table_example.csv` | Per-model forecast Error and Score |
| `main_anchor_detail_example.csv` | Forecast Error by phase anchor |
| `hist_analysis_example.csv` | Results for different history lengths |
| `uni_multi_example.csv` | Stitched univariate and direct multivariate metrics |
| `classification_example.csv` | Example classification metrics |
| `smoke_summary.json` | Output index for the example run |

## Run the repository models

After installing [core dependencies](../../docs/QUICKSTART.md), run:

```bash
python examples/qar_context60/run_tslib_smoke.py --tasks forecast classification anomaly
```

This command runs one-epoch DLinear examples with `run.py` and writes logs
under `examples/qar_context60/outputs/tslib_smoke/`. Its forecast example
uses the 460-point history cache.

## Run with the supplied TsFile archive

The [real-data quick start](../../docs/QUICKSTART.md) reads the deidentified ZIP
and builds the actual flight caches. For a one-dataset preparation and training
check, use:

```bash
ZIP_PATH=data/tsfile_datasets_deidentified.zip DATASETS=dataset5 \
  bash scripts/reproduce/run_quickstart_smoke.sh
```

The [experiment launchers](../../scripts/reproduce/README.md) select the
traditional 60-to-20 and foundation 460-to-20 benchmark settings.
