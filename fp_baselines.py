"""

Author: Ani Bidzinashvili

fp_baselines.py - fingerprint baselines (random forest + feed-forward network) for the CS 553 final project.

Reads the data exactly as Ana B. saved it in the shared Drive folder:

    <project>/data/mapping/<ds>/mol.csv.gz               labels (+ SMILES), in OGB row order
    <project>/data/fingerprints/<ds>_r2_b2048.npy        Morgan fingerprints, same row order
    <project>/data/splits/<ds>_<split>_seed<k>.json      train / valid / test row numbers

with <ds> in {molhiv, bace, bbbp}. The harness names the first dataset "ogbg-molhiv"; this file
translates between the two.

IMPORTANT convention (from Ana B.'s split files): split file seed k is a DIFFERENT split from seed k-1.
So "seed k" means "use split file k AND model seed k". Mean +/- std over the 3 seeds therefore includes
split-to-split variation. For an ensemble, all members within ensemble seed k use split file k, but the
ensemble itself is evaluated for every official split seed.

Everything is logged through harness.py, so the numbers are computed exactly like every other model's.

Quick use (Colab, after the setup cell):

    import fp_baselines
    fp_baselines.check_all()                  # validates the data and prints split sizes
    fp_baselines.run_rf("bace")               # both splits, 3 seeds -> results/rf.csv
    fp_baselines.run_rf("ogbg-molhiv")
    fp_baselines.run_ffn("bace")              # needs torch (Colab has it); logs ffn, ffn_mcd, ffn_ens
    fp_baselines.run_all()                    # EVERYTHING: both models x all 3 datasets x both splits x 3 seeds
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import harness

SHORT = {"ogbg-molhiv": "molhiv", "bace": "bace", "bbbp": "bbbp"}  # harness name -> Ana B.'s file prefix
FP_TAG = "r2_b2048"  # Morgan radius 2, 2048 bits


# --------------------------------------------------------------------------
# Loading Ana B.'s data
# --------------------------------------------------------------------------
def _data_dir(data_dir) -> Path:
    return Path(data_dir) if data_dir else harness.ROOT / "data"


def _short(dataset: str) -> str:
    if dataset not in SHORT:
        raise ValueError(f"Unknown dataset {dataset!r}. Use one of {tuple(SHORT)}")
    return SHORT[dataset]


def load_dataset(dataset: str, data_dir=None):
    """Return (X, y): fingerprints (n, 2048) uint8 and 0/1 labels (n,), in the shared row order."""
    d, short = _data_dir(data_dir), _short(dataset)
    df = pd.read_csv(d / "mapping" / short / "mol.csv.gz")
    label_cols = [c for c in df.columns if c not in ("smiles", "mol_id")]
    if len(label_cols) != 1:
        raise ValueError(f"{short}: expected one label column, found {label_cols}")
    y = df[label_cols[0]].to_numpy()
    if np.isnan(y.astype(float)).any() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError(f"{short}: labels must be 0/1 with no missing values")
    y = y.astype(int)
    X = np.load(d / "fingerprints" / f"{short}_{FP_TAG}.npy")
    if X.shape[0] != len(y):
        raise ValueError(f"{short}: {X.shape[0]} fingerprint rows but {len(y)} labels")
    return X, y


def load_split(dataset: str, split: str, seed: int, data_dir=None, n: int | None = None) -> dict:
    """
    Read split file <ds>_<split>_seed<seed>.json -> {"train": idx, "valid": idx, "test": idx} (numpy arrays).
    If `n` (number of molecules) is given, also checks that the indices are valid and do not overlap.
    """
    path = _data_dir(data_dir) / "splits" / f"{_short(dataset)}_{split}_seed{seed}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    rec = json.loads(path.read_text())
    out = {part: np.asarray(rec[part], dtype=np.int64) for part in ("train", "valid", "test")}
    if n is not None:
        for part, idx in out.items():
            if idx.size == 0:
                raise ValueError(f"{path.name}: {part} is empty")
            if idx.min() < 0 or idx.max() >= n:
                raise ValueError(f"{path.name}: {part} has indices outside 0..{n - 1}")
        for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
            shared = np.intersect1d(out[a], out[b]).size
            if shared:
                raise ValueError(f"{path.name}: {a} and {b} share {shared} molecules (leak!)")
    return out


def check_all(data_dir=None, datasets=tuple(SHORT), splits=("random", "scaffold"), seeds=harness.SEEDS) -> pd.DataFrame:
    """Validate every dataset and split file we use. Returns a table of sizes and percent active."""
    rows = []
    for ds in datasets:
        X, y = load_dataset(ds, data_dir)
        for split in splits:
            for seed in seeds:
                sp = load_split(ds, split, seed, data_dir, n=len(y))
                rows.append(
                    {
                        "dataset": ds,
                        "split": split,
                        "seed": seed,
                        "n_train": len(sp["train"]),
                        "n_valid": len(sp["valid"]),
                        "n_test": len(sp["test"]),
                        "pct_active_train": round(100 * y[sp["train"]].mean(), 2),
                        "pct_active_test": round(100 * y[sp["test"]].mean(), 2),
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Random forest
# --------------------------------------------------------------------------
# 5 configs = the same small tuning budget for every model, as in the plan.
# No class weighting on purpose: class_weight="balanced" inflates the predicted probability of the rare
# active class, which would make ECE (calibration) look bad for a reason unrelated to the research question.
# ROC-AUC and PR-AUC only rank molecules, so they do not need the reweighting.
RF_CONFIGS = [
    dict(n_estimators=200, min_samples_leaf=1),
