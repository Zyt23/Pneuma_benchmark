# Quick Start

Run these commands from a fresh checkout of Pneuma on Linux or WSL with Bash,
Python 3.10, and JDK 21. Put `java` and `javac` on `PATH`.

## Install the Python packages

The commands install CPU PyTorch and the remaining packages from
[`requirements.txt`](../requirements.txt). For additional packages and
checkpoints, see [optional models](#optional-models).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.4.1+cpu'
python -m pip install -r requirements.txt
```

## Install the Apache TsFile reader

Download the 2.1.0 JAR into the directory used by the launchers:

```bash
mkdir -p data/iotdb-2.0.2-lib
curl -fL \
  https://repo.maven.apache.org/maven2/org/apache/tsfile/tsfile/2.1.0/tsfile-2.1.0-jar-with-dependencies.jar \
  -o data/iotdb-2.0.2-lib/tsfile-2.1.0-jar-with-dependencies.jar
```

The repository's Java helpers read the archive directly using this JAR.
Set `IOTDB_LIB` to use a different directory for the reader.

## Run the real-data smoke test

Place the supplied ZIP at `data/tsfile_datasets_deidentified.zip` and leave it
compressed. To use another location or the original archive, set
`ZIP_PATH=/path/to/archive.zip` when invoking a script.

```bash
bash scripts/reproduce/run_quickstart_smoke.sh
```

The default run reads up to 12 normal and 12 fault records from dataset5 before
window filtering. It builds the classification, four-anchor forecasting, and
history-5 caches. It then runs one training epoch each for DLinear forecasting,
DLinear classification, and AnomalyTransformer detection.

For B787-CAC, select a larger pilot so the classification cache includes
normal flights with complete windows:

```bash
DATASETS=dataset13 MAX_PER_CLASS=192 bash scripts/reproduce/run_quickstart_smoke.sh
```

Use a fresh `DATA_ROOT` for the full preparation so that its caches have a
separate path:

```bash
ZIP_PATH="$PWD/data/tsfile_datasets_deidentified.zip" \
IOTDB_LIB="$PWD/data/iotdb-2.0.2-lib" DATA_ROOT="$PWD/data/full" \
  bash scripts/reproduce/prepare_current_caches.sh
```

Full preparation processes all selected flights with `MAX_PER_CLASS=0`. Pass the
same `DATA_ROOT` to the [experiment launchers](../scripts/reproduce/README.md).
Set `DATASETS` and `MODELS` to select runs and use a distinct `RUN_TAG` or
`RUN_TAG_PREFIX` for each seed or configuration.

Caches are written under `DATA_ROOT/compact/`. The launchers write logs,
checkpoints, and results under `logs/`, `checkpoints/`, and `results/`.

For a check using only the synthetic example arrays, see
[the examples](../examples/qar_context60/README.md).

## Optional models

Foundation model runs use a model-specific package and pretrained weights.
Use `MODELS` to select the model, `PYTHON` to select its Python environment,
and the corresponding variable to select its checkpoint.

| Model | Package | Checkpoint variable |
| --- | --- | --- |
| Chronos2 | Chronos with `Chronos2Pipeline` | `CHRONOS2_MODEL_PATH` |
| TiRex2 | `tirex-2` with `tirex2` | `TIREX2_MODEL_PATH` |
| TimesFM | TimesFM 2.5 with `TimesFM_2p5_200M_torch` and `ForecastConfig` | `TIMESFM_MODEL_PATH` |
| Toto | `toto-models` with `toto2` | `TOTO2_MODEL_PATH` |
| Moirai | Uni2TS with the matching Moirai model support | `MOIRAI_MODEL_PATH` |

MambaSL uses `mamba_ssm` with a compatible CUDA and PyTorch environment.
MiniROCKET, MultiROCKET, and HIVE-COTE2 use `aeon`. The InceptionTime runner
also uses TensorFlow/Keras. CSDI and DCdetector use source checkouts selected
with `--csdi-root` and `--source-root`, respectively. MOMENT uses `momentfm`
and its pretrained weights. Moirai LoRA uses matching 1.0 or 1.1 base weights.

To verify the checkout, run `python -m unittest discover -s tests -v` for the
protocol tests and `python tools/audit/release_audit.py` for the source checks.
