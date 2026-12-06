"""Regenerate every report-only output in analysis/ from the saved runs.

This retrains nothing. It reads results/ and predictions/ and rewrites
analysis/, so it is safe to run on CPU any time a model finishes.

    export CS553_PROJECT=/path/to/CS553_Project
    python scripts/refresh_analysis.py              # everything
    python scripts/refresh_analysis.py --only coverage familiarity

Why this script exists
----------------------
analysis/ was being refreshed by hand, one function call at a time, and the
pieces drifted apart:

* missing_runs.csv said nothing was missing while dmpnn_ens was short four
  MolHIV runs, because coverage_report() had been called with the README's
  four-model example list instead of the full roster. OFFICIAL_MODELS below
  is now the single place the roster is written down, so a model that has
  produced no rows at all still shows up as missing.
* familiarity.csv covered 11 of 15 models and, for several of those, only
  scaffold seed 0 -- it had been generated before the GIN and D-MPNN
  ensemble/dropout runs landed.
* plot_all_comparisons() had never been run, so the only plots on disk were
  the 266 per-model-per-seed ones.

Running this after every batch of model runs keeps all four outputs in step.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import pandas as pd

import calibration
import harness
from scaffoldgen import familiarity as F

# The official roster. Every model the team reports, spelled as it is logged.
# coverage_report() defaults to "whatever is already in results/", which can
# never notice a model that produced nothing, so it is written out here.
OFFICIAL_MODELS = (
    "rf",
    "ffn",
    "ffn_mcd",
    "ffn_ens",
    "dmpnn",
    "dmpnn_mcd",
    "dmpnn_ens",
    "gin_scratch",
    "gin_pretrained",
    "chemberta",
    "chemberta_mcd",
    "chemberta_ens",
    "chemberta_scratch",
    "chemberta_scratch_mcd",
    "chemberta_scratch_ens",
)

# harness.SPLITS also contains "scaffold_official", which the team agreed is
# exploratory and not part of the official results. Including it here would
# report 45 phantom missing runs.
OFFICIAL_SPLITS = ("random", "scaffold")

# Quantile bins, per data/README.md step 6: the fixed 0.3/0.5 cutoffs leave
# too few actives in the low bin on MolHIV and BACE to score an AUC.
BINNING = "quantile"
N_BINS = 3

ANALYSIS_DIR = harness.ROOT / "analysis"


def _write(df: pd.DataFrame, name: str) -> Path:
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    path = ANALYSIS_DIR / name
    harness._atomic_write_csv(df, path)
    return path


# --------------------------------------------------------------------------
def coverage() -> pd.DataFrame:
    """analysis/missing_runs.csv over the full roster, official splits only."""
    missing = calibration.coverage_report(OFFICIAL_MODELS)
    missing = missing[missing["split"].isin(OFFICIAL_SPLITS)].reset_index(drop=True)
    path = _write(missing, "missing_runs.csv")
    if len(missing):
        print(f"[coverage] {len(missing)} missing run(s) -> {path}")
        print(missing.to_string(index=False))
    else:
        print(f"[coverage] complete: all {len(OFFICIAL_MODELS)} models x "
              f"{len(harness.DATASETS)} datasets x {len(OFFICIAL_SPLITS)} "
              f"splits x 3 seeds are logged -> {path}")
    return missing


def familiarity() -> pd.DataFrame:
    """Per-familiarity-bin metrics for every saved prediction file.

    Loops (dataset, split, seed) on the outside and models on the inside,
    which is what F.analyze_all does, so the expensive |test| x |train|
    Tanimoto matrix is computed once per split rather than once per model.
    """
    frames = []
    for dataset in harness.DATASETS:
        for split in OFFICIAL_SPLITS:
            for seed in harness.seeds_for_split(split):
                print(f"\n[familiarity] === {dataset} / {split} / seed{seed} ===")
                df = F.analyze_all(dataset, split, seed,
                                   binning=BINNING, n_bins=N_BINS)
                if len(df):
                    df.insert(0, "seed", seed)
                    df.insert(0, "split", split)
                    df.insert(0, "dataset", dataset)
                    frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    print(f"\n[familiarity] wrote {ANALYSIS_DIR / F.ANALYSIS_FILE}")
    return out


# One representative per model family, for a plot that can actually be read.
# All fifteen on one axis is legible only as "the lines overlap"; the full
# version is still written next to it for the appendix.
HEADLINE_MODELS = (
    "rf",
    "ffn",
    "dmpnn",
    "gin_scratch",
    "gin_pretrained",
    "chemberta_scratch",
    "chemberta",
)


def comparison_plots() -> list[Path]:
    """Seed-aggregated reliability comparison, per dataset and split.

    Two versions of each: `__comparison.png` over the full roster, and
    `__headline.png` over HEADLINE_MODELS. Fifteen curves on one pair of axes
    is unreadable, which is the thing these plots exist to fix.
    """
    out_dir = ANALYSIS_DIR / "comparison_plots"
    headline_dir = ANALYSIS_DIR / "comparison_plots" / "headline"
    out_dir.mkdir(parents=True, exist_ok=True)
    headline_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for dataset in harness.DATASETS:
        for split in OFFICIAL_SPLITS:
            full = calibration.plot_model_comparison(dataset=dataset,
                                                     split=split,
                                                     output_dir=out_dir)
            head = calibration.plot_model_comparison(models=list(HEADLINE_MODELS),
                                                     dataset=dataset,
                                                     split=split,
                                                     output_dir=headline_dir)
            paths += [full, head]
            print(f"[plots] {full}")
            print(f"[plots] {head}")
    return paths


def degradation_table() -> pd.DataFrame:
    """Seed-averaged least- vs most-familiar ROC-AUC, per model and split.

    This is the headline table. The aggregate scaffold gap in
    scaffold_gaps.csv is ~0.01 ROC-AUC and often negative, which reads as
    "there is no generalization problem". Averaging over the whole test set
    hides it: the scaffold split's test molecules are only *on average* less
    familiar, and the easy majority carries the mean. Splitting the same
    predictions by nearest-neighbour familiarity shows drops of 0.08 to 0.32
    ROC-AUC between the least- and most-familiar third.

    Read `low` before `drop`. A model with a low ceiling has little room to
    fall, so a flat curve is not automatically a robust one -- on MolHIV,
    chemberta_scratch has the smallest drop (0.084) only because its
    most-familiar bin is the worst of any model.
    """
    f = F.load_analysis()
    f = f[(f["binning"] == BINNING) & (f["metric"] == "roc_auc")
          & (f["bin"].isin(["q_low", "q_high"]))]
    if f.empty:
        print("[tables] no quantile familiarity rows yet; run --only familiarity")
        return pd.DataFrame()
    wide = f.pivot_table(index=["dataset", "model", "split"], columns="bin",
                         values="value", aggfunc="mean").reset_index()
    wide["drop"] = wide["q_high"] - wide["q_low"]
    wide = wide.rename(columns={"q_low": "low_familiarity_auc",
                                "q_high": "high_familiarity_auc"})
    wide = wide[["dataset", "model", "split", "low_familiarity_auc",
                 "high_familiarity_auc", "drop"]]
    wide = wide.sort_values(["dataset", "split", "drop"],
                            ascending=[True, True, False]).reset_index(drop=True)
    _write(wide, "familiarity_degradation.csv")
    print(f"[tables] {ANALYSIS_DIR / 'familiarity_degradation.csv'}")
    return wide


def tables() -> None:
    """The summary tables the write-up pulls from."""
    # calibration.ece_table() returns every split harness knows about, including
    # scaffold_official. Every other output here is filtered to OFFICIAL_SPLITS,
    # so an unfiltered table put exploratory rows in the one place the write-up
    # reads ECE from, where they look like official results.
    ece = calibration.ece_table()
    if not ece.empty:
        ece = ece[ece["split"].isin(OFFICIAL_SPLITS)].reset_index(drop=True)
    _write(ece, "ece_table.csv")
    print(f"[tables] {ANALYSIS_DIR / 'ece_table.csv'}")
    for metric in ("roc_auc", "pr_auc"):
        gaps = harness.scaffold_gap(metric)
        name = "scaffold_gaps.csv" if metric == "roc_auc" else f"scaffold_gaps_{metric}.csv"
        _write(gaps, name)
        print(f"[tables] {ANALYSIS_DIR / name}")
    degradation_table()


STEPS = {
    "coverage": coverage,
    "familiarity": familiarity,
    "plots": comparison_plots,
    "tables": tables,
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="+", choices=sorted(STEPS),
                    help="run just these steps (default: all)")
    args = ap.parse_args()

    if "CS553_PROJECT" not in os.environ:
        print("[warn] CS553_PROJECT is not set; writing next to harness.py at "
              f"{harness.ROOT}", file=sys.stderr)
    print(f"[refresh] project root: {harness.ROOT}")

    for name in (args.only or list(STEPS)):
        print(f"\n{'=' * 70}\n{name}\n{'=' * 70}")
        STEPS[name]()


if __name__ == "__main__":
    main()
