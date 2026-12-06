# CS 553 Final Project: Scaffold Generalization in Molecular Bioactivity

## One official evaluation system

`harness.py` is the team's only evaluation and logging interface. Every model—RF, FFN, D-MPNN, GIN, ChemBERTa, ensembles, and MC dropout—must use it.

Do not create or use another `results.csv`, `results/preds/`, or model-specific metrics implementation. The harness writes:

```text
CS553_Project/
  results/            one CSV per model: rf.csv, ffn.csv, dmpnn.csv, ...
  predictions/        per-molecule .npz files written by the harness
  analysis/           familiarity tables and other report-only outputs
  data/               datasets, split files, fingerprints (Ana B.)
  checkpoints/        optional model checkpoints
```

Results and predictions belong in the shared Drive folder, not GitHub. Never edit them by hand.

## Colab setup

Run this before importing `harness`:

```python
import os, sys
from google.colab import drive
drive.mount('/content/drive')

os.environ['CS553_PROJECT'] = '/content/drive/MyDrive/CS553_Project'

REPO = '/content/repo'
if not os.path.exists(REPO):
    !git clone https://github.com/bannita/cs553-scaffold-gnn.git {REPO}
else:
    !git -C {REPO} pull
sys.path.insert(0, REPO)

!pip -q install rdkit ogb scikit-learn pandas matplotlib
import harness
```

The repository is public. Never commit passwords, tokens, personal information, results, predictions, or checkpoints.

## Shared data conventions

- Harness dataset names: `ogbg-molhiv`, `bace`, `bbbp`.
- Ana B.'s files use `molhiv`, `bace`, `bbbp`; only the MolHIV spelling differs.
- Splits: `random` and `scaffold`.
- Seeds: `0`, `1`, `2`.
- Never create a local split or change the shared split files.
- For a normal model, seed `k` uses split file seed `k` and model seed `k`.
- Every model, including ensembles and MC-dropout variants, must be evaluated for all three split seeds: `0`, `1`, and `2`.
- For ensemble seed `k`, every ensemble member must use split file seed `k`, so all members are evaluated on the same test molecules. Members should still use different model seeds.
- Ensemble results are logged separately for seeds `0`, `1`, and `2`, then summarized using their three-seed mean and standard deviation. Do not report an ensemble from seed 0 alone as the overall result.
- `scaffold_official` files exist as an exploratory comparison, but are not part of the official results until the team agrees to add that split to `harness.py`.

## Running Ani's fingerprint baselines

These are the official fingerprint baselines:

```python
import fp_baselines
fp_baselines.check_all()
fp_baselines.run_all()
```

`run_all()` runs RF, FFN, MC Dropout, and FFN ensemble experiments on all three datasets and both official splits. It writes results and predictions to Drive automatically and safely skips completed runs.

Use `notebooks/ani_run_baselines.ipynb` for the complete workflow. Run it in Colab; a GPU is useful for the FFN on MolHIV but is not required for the RF.

After model runs finish, use `calibration.py` for reliability plots and the ECE table:

```python
import calibration
calibration.plot_reliability("ffn_mcd", "ogbg-molhiv", "scaffold", 0)
calibration.ece_table()
calibration.coverage_report(["rf", "ffn", "ffn_mcd", "ffn_ens"])
calibration.plot_all_reliability()
calibration.plot_all_comparisons()
```

`plot_all_comparisons()` creates one seed-aggregated reliability plot for
each dataset and split. These comparison plots are easier to read than
looking at many individual MolHIV seed plots.

## Refreshing analysis/ (do this instead of the calls above)

Calling those functions by hand is how `analysis/` drifted out of date:
`missing_runs.csv` reported nothing missing while `dmpnn_ens` was short four
MolHIV runs, because `coverage_report` had been given the four-model example
list above instead of the full roster; `familiarity.csv` covered 11 of 15
models; and `plot_all_comparisons()` had never been run at all.

One command regenerates every report-only output from the saved runs. It
retrains nothing and needs no GPU:

```bash
export CS553_PROJECT=/path/to/CS553_Project
python scripts/refresh_analysis.py              # all four steps
python scripts/refresh_analysis.py --only coverage
```

It writes, under `analysis/`:

| file | what it is |
|---|---|
| `missing_runs.csv` | gaps over the full 15-model roster, `random` and `scaffold` only |
| `familiarity.csv` | per-familiarity-bin metrics, quantile bins, every model and seed |
| `familiarity_degradation.csv` | least- vs most-familiar ROC-AUC per model — the headline table |
| `ece_table.csv`, `scaffold_gaps.csv`, `scaffold_gaps_pr_auc.csv` | summary tables |
| `comparison_plots/`, `comparison_plots/headline/` | seed-aggregated reliability, full roster and a readable 7-model subset |

The roster lives in `OFFICIAL_MODELS` in that script. Add a model there when
one is added to the project, so a model that produces no rows at all is still
reported as missing rather than silently skipped.

Run it after every batch of model runs.

## How every model must use the harness

```python
import harness

def train_and_predict(seed):
    # train only on TRAIN; tune only on VALID; evaluate only on TEST
    return {
        "y_true": y_test,
        "y_prob": p_test,       # P(active), in [0, 1]
        "test_idx": test_idx,   # original shared-data row numbers
        # optional: "y_std": uncertainty
    }

harness.run_seeds("dmpnn", train_and_predict,
                  dataset="bace", split="scaffold")
```

The harness computes ROC-AUC, PR-AUC, and ECE, writes `results/<model>.csv`, and writes the matching prediction file under `predictions/`.

Useful summaries:

```python
harness.load_results()
harness.summarize()
harness.scaffold_gap("roc_auc")
```

## Team rules

1. Use the shared `harness.py`; do not patch a private copy.
2. Use the shared split files and original molecule row indices.
3. Save predictions through the harness, including `test_idx`.
4. Do not edit result CSVs manually.
5. Put model code or notebooks in GitHub; put outputs in Drive.
6. Before changing the harness constants or evaluation protocol, tell Ani and the team.

The old `scaffoldgen/baselines.py`, `scaffoldgen/metrics.py`, and `scaffoldgen/runner.py` implementation was retired because it created a second incompatible results system. Use the root harness instead.
