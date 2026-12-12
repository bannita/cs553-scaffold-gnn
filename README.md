# Scaffold Generalization in Molecular Bioactivity Prediction

This project studies how well molecular machine-learning models generalize to
**chemically different molecules**. Instead of relying only on random train/test
splits, it evaluates models on **scaffold splits**, where molecules with related
core structures are separated across the splits.

The repository contains a shared evaluation harness, fingerprint baselines,
contrastive GIN pretraining and transfer experiments, calibration analysis, and
integrity checks. The complete study compares four representation families—fixed
fingerprints, D-MPNN, GIN, and ChemBERTa—across three molecular datasets. All
official model results are computed and logged through the same evaluation
interface so that models can be compared consistently.

## Research goals

The study addresses four research questions:

1. **Model families and unfamiliar molecules:** Which model family—fingerprint
   baselines, D-MPNN, GIN, or ChemBERTa—performs best on structurally unfamiliar
   molecules?
2. **Representation and familiarity:** How do fixed fingerprints, graph-based
   representations, and SMILES-based representations differ in their ability to
   generalize across scaffold splits and familiarity levels, and does this
   ranking agree with the ranking based on overall scaffold-split ROC-AUC?
3. **Interpreting scaffold-split performance:** To what extent is scaffold-split
   performance a property of the model itself, rather than a result of the
   dataset or the particular scaffold-splitting procedure?
4. **Uncertainty and calibration:** Do deep ensembles and MC dropout improve
   probability calibration, and do they reduce the performance degradation
   observed as test molecules become less familiar?

## Supported datasets and tasks

The project uses binary molecular bioactivity classification on:

- **MolHIV** (`ogbg-molhiv`)
- **BACE** (`bace`)
- **BBBP** (`bbbp`)

The full comparison includes fingerprint baselines, D-MPNN, GIN with and
without self-supervised pretraining, and ChemBERTa, together with uncertainty
variants such as deep ensembles and MC dropout where applicable.

Each dataset is evaluated with the shared `random` and `scaffold` splits, using
seeds `0`, `1`, and `2`. The fixed OGB scaffold split is also supported for
exploratory comparison through the `scaffold_official` split.

## Evaluation protocol

Every model is evaluated with the same protocol:

- train only on the training partition;
- use the validation partition for model selection or early stopping;
- evaluate once on the untouched test partition;
- report **ROC-AUC**, **PR-AUC**, and **Expected Calibration Error (ECE)**;
- save the original molecule indices with the predictions;
- repeat the experiment for all required split seeds.

The official interface is [`harness.py`](harness.py). It validates inputs,
computes the metrics, writes result tables, and saves per-molecule predictions.
This prevents model-specific metric implementations from producing
incomparable results.

## Repository structure

```text
.
├── harness.py                 # Shared metrics, validation, and result logging
├── fp_baselines.py            # RF, FFN, MC-dropout, and ensemble baselines
├── gin_transfer.py            # Contrastive GIN pretraining and development runs
├── gin_harness_runner.py      # Official GIN fine-tuning and evaluation
├── calibration.py             # Reliability plots, ECE, and coverage summaries
├── scaffoldgen/
│   ├── data.py                # Shared data and split-file conventions
│   └── familiarity.py         # Molecular familiarity analysis
├── scripts/
│   ├── verify_setup.sh        # Environment and shared-data checks
│   ├── refresh_analysis.py    # Rebuild report-only analysis outputs
│   ├── audit_integrity.py     # Check result and prediction integrity
│   └── verify_splits.py       # Validate split files
├── notebooks/                 # Reproducible Colab workflows and utilities
└── tests/                     # Smoke tests and molecule-loading checks
```

Generated datasets, checkpoints, predictions, results, and analysis tables are
not committed to the repository. They should be stored in the project data
directory or shared storage specified by `CS553_PROJECT`.

## Installation

Python 3.9 or newer is recommended. Create and activate a virtual environment,
then install the required packages:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install numpy pandas scikit-learn matplotlib rdkit ogb
python -m pip install torch torch-geometric
```

For the optional ChemBERTa workflow, install the additional transformer
dependencies used by the corresponding notebook or script.

## Data and project directory

Set `CS553_PROJECT` to the directory containing the shared data and generated
outputs. The harness uses this variable for all result and prediction paths.

```bash
export CS553_PROJECT=/path/to/CS553_Project
```

The expected project directory has this layout:

```text
CS553_Project/
├── data/          # datasets, fingerprints, mappings, and fixed splits
├── results/       # one result CSV per model
├── predictions/   # per-molecule prediction files
├── analysis/      # derived tables and plots
└── checkpoints/   # optional model checkpoints
```

The repository does not include the datasets or generated experiment outputs.
Make sure the shared data and split files are available before starting a full
run.

## Quick setup check

Run the setup checker before importing project modules or launching a model:

```bash
CS553_PROJECT=/path/to/CS553_Project bash scripts/verify_setup.sh
```

The script checks the Python environment, PyTorch/CUDA availability, required
libraries, shared data files, split files, output directories, and available
disk space. It does not download or modify the shared dataset.

## Running fingerprint baselines

The fingerprint baseline module provides Random Forest, feed-forward neural
network, MC-dropout, and ensemble experiments:

```python
import fp_baselines

fp_baselines.check_all()
fp_baselines.run_all()
```

The complete workflow is also available in
[`notebooks/ani_run_baselines.ipynb`](notebooks/ani_run_baselines.ipynb).
Completed runs are skipped, and outputs are written through `harness.py`.

## GIN pretraining and transfer

GIN experiments use two stages:

1. `gin_transfer.py` pretrains a categorical-feature GIN encoder on the training
   molecules for a particular dataset split and seed. For MolHIV, this is done
   separately for each random/scaffold split and seed; BACE and BBBP use a
   MolHIV-pretrained encoder for cross-dataset transfer.
2. `gin_harness_runner.py` fine-tunes either the pretrained encoder or a
   randomly initialized encoder and logs the official evaluation results.

Pretraining must be performed separately for each split and seed because the
training molecules differ:

```bash
for SPLIT in random scaffold; do
  for SEED in 0 1 2; do
    python gin_transfer.py \
      --dataset molhiv \
      --split "$SPLIT" \
      --seed "$SEED" \
      --data-root "$CS553_PROJECT/data" \
      --splits-dir "$CS553_PROJECT/data/splits" \
      --save-pretrained "checkpoints/gin_encoder_${SPLIT}_seed${SEED}.pt"
  done
done
```

Run an official pretrained or scratch evaluation with:

```bash
python gin_harness_runner.py \
  --dataset bace \
  --split scaffold \
  --seed 0 \
  --mode pretrained \
  --pretrained-checkpoint checkpoints/gin_encoder_scaffold_seed0.pt \
  --data-root "$CS553_PROJECT/data" \
  --splits-dir "$CS553_PROJECT/data/splits"
```

For a scratch comparison, replace `--mode pretrained` with `--mode scratch` and
omit `--pretrained-checkpoint`. Every official number must come from
`gin_harness_runner.py`, not from the development CSV produced by
`gin_transfer.py`.

To run a small API smoke test instead of a meaningful experiment:

```bash
python gin_transfer.py --pretrain-limit 32 --pretrain-epochs 1 --finetune-epochs 1
```

## Refreshing analysis outputs

After model runs finish, regenerate all report-only tables and plots from the
saved results:

```bash
python scripts/refresh_analysis.py
```

To run only selected steps:

```bash
python scripts/refresh_analysis.py --only coverage
```

The analysis includes missing-run coverage, familiarity-bin metrics,
familiarity degradation, calibration summaries, scaffold gaps, and aggregated
reliability plots. Integrity checks can be run with:

```bash
python scripts/audit_integrity.py
python scripts/verify_splits.py
```

## Using the evaluation harness

New models should return test labels, positive-class probabilities, and the
original test-row indices, then pass the training function to the harness:

```python
import harness

def train_and_predict(seed):
    # Train on TRAIN, tune on VALID, and predict on TEST.
    return {
        "y_true": y_test,
        "y_prob": p_test,       # probability of the active class, in [0, 1]
        "test_idx": test_idx,   # original shared-data row numbers
    }

harness.run_seeds(
    "my_model",
    train_and_predict,
    dataset="bace",
    split="scaffold",
)
```

The harness writes results to `results/my_model.csv` and predictions to the
corresponding file in `predictions/`. Do not edit these generated files by
hand, create model-specific metric implementations, or regenerate the shared
split files.

## Reproducibility and data-integrity rules

- Use the fixed shared split files and original molecule row indices.
- Match the model seed to the split seed for standard runs.
- Evaluate every official model on all three seeds for `random` and `scaffold`.
- Keep pretraining restricted to the training molecules for the relevant split.
- Treat `scaffold_official` as exploratory unless it is explicitly added to the
  official evaluation protocol.
- Keep results, predictions, private data, credentials, and checkpoints out of
  version control.
- Run the integrity and split checks after completing a batch of experiments.

## License and attribution

This repository was developed as a CS 553 final project. Dataset licenses and
the licenses of third-party libraries remain applicable. When using this code
or its results, cite the original dataset and model papers in addition to this
project.
