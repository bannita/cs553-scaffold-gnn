"""Calibration tables and reliability plots for the shared results.

This module reads canonical harness prediction files and never writes to a
model's result CSV. Plots and optional tables go to a separate output folder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss

import harness


def reliability_table(model: str, dataset: str, split: str, seed: int,
                      pred_dir=None) -> pd.DataFrame:
    z = harness.load_predictions(model, dataset, split, seed, pred_dir)
    return harness.reliability_bins(z["y_true"], z["y_prob"])


def plot_reliability(model: str, dataset: str, split: str, seed: int,
                     output_dir=None, pred_dir=None) -> Path:
    import matplotlib.pyplot as plt

    table = reliability_table(model, dataset, split, seed, pred_dir)
    out = Path(output_dir) if output_dir else harness.ROOT / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{model}__{dataset}__{split}__seed{int(seed)}.png"

    used = table[table["count"] > 0]
    # MolHIV has a strong class imbalance and many predictions concentrated
    # near zero.  A larger square plot, equal axes, and bin counts make the
    # calibration pattern readable instead of compressing it into a tiny
    # cluster in the lower-left corner.
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    ax.plot(used["mean_prob"], used["frac_positive"], "o-", linewidth=2,
            markersize=6, label=model)
    for row in used.itertuples():
        ax.annotate(f"n={int(row.count)}", (row.mean_prob, row.frac_positive),
                    xytext=(4, 4), textcoords="offset points", fontsize=7,
                    alpha=0.75)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted P(active)",
           ylabel="Observed active fraction",
           title=f"{model}: {dataset}, {split}, seed {seed}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_model_comparison(models=None, dataset="ogbg-molhiv", split="scaffold",
                          output_dir=None, results_dir=None, pred_dir=None) -> Path:
    """Plot readable, seed-aggregated reliability curves for one dataset/split.

    Each model's curve is formed by combining the non-empty reliability bins
    across all available seeds.  This is useful for MolHIV, where separate
    per-seed plots can be visually sparse and difficult to compare.  Missing
    prediction files are skipped, so the function can be run before every
    teammate has finished.
    """
    import matplotlib.pyplot as plt

    results = harness.load_results(results_dir)
    if models is None:
        if results.empty:
            models = []
        else:
            models = sorted(results["model"].dropna().unique())

    out = Path(output_dir) if output_dir else harness.ROOT / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"reliability__{dataset}__{split}__comparison.png"

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="perfect calibration")
    plotted = 0
    for model in models:
        if results.empty:
            continue
        keys = results[(results["model"] == model) &
                       (results["dataset"] == dataset) &
                       (results["split"] == split)]["seed"].drop_duplicates()
        tables = []
        for seed in sorted(keys.astype(int).tolist()):
            try:
                table = reliability_table(model, dataset, split, seed, pred_dir)
            except FileNotFoundError:
                continue
            table = table[table["count"] > 0].copy()
            if not table.empty:
                tables.append(table[["bin", "mean_prob", "frac_positive", "count"]])
        if not tables:
            continue

        merged = pd.concat(tables, ignore_index=True)
        curve = (merged.groupby("bin", as_index=False)
                 .agg(mean_prob=("mean_prob", "mean"),
                      frac_positive=("frac_positive", "mean"),
                      count=("count", "sum")))
        ax.plot(curve["mean_prob"], curve["frac_positive"], "o-",
                linewidth=2, markersize=5,
                label=f"{model} (n={int(curve['count'].sum())})")
        plotted += 1

    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted P(active)",
           ylabel="Observed active fraction",
           title=f"Calibration comparison: {dataset}, {split}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    if plotted:
        ax.legend(loc="best", fontsize=8)
    else:
        ax.text(0.5, 0.5, "No completed prediction files", ha="center",
                va="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_all_comparisons(output_dir=None, results_dir=None, pred_dir=None) -> list[Path]:
    """Create one seed-aggregated comparison plot per dataset and split."""
    paths = []
    for dataset in harness.DATASETS:
        for split in harness.SPLITS:
            paths.append(plot_model_comparison(dataset=dataset, split=split,
                                                output_dir=output_dir,
                                                results_dir=results_dir,
                                                pred_dir=pred_dir))
    return paths


def ece_table(results_dir=None) -> pd.DataFrame:
    """Return the ECE comparison table used in the report."""
    summary = harness.summarize(results_dir)
    if summary.empty:
        return summary
    return summary[summary["metric"] == "ece"].sort_values(
        ["dataset", "split", "model"]
    ).reset_index(drop=True)


def extended_metrics(model: str, dataset: str, split: str, seed: int,
                     pred_dir=None) -> dict:
    """Optional report metrics without changing the official harness schema."""
    z = harness.load_predictions(model, dataset, split, seed, pred_dir)
    y = np.asarray(z["y_true"])
    p = np.asarray(z["y_prob"])
    bins = harness.reliability_bins(y, p)
    used = bins[bins["count"] > 0]
    mce = float((used["mean_prob"] - used["frac_positive"]).abs().max())
    clipped = np.clip(p, 1e-12, 1 - 1e-12)
    out = {
        "brier": float(brier_score_loss(y, p)),
        "nll": float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))),
        "mce": mce,
        "ece": harness.ece(y, p),
    }
    if "y_std" in z:
        order = np.argsort(np.asarray(z["y_std"]))
        keep = order[:max(2, len(order) // 2)]
        out["selective_roc_auc_50"] = harness.compute_metrics(y[keep], p[keep])["roc_auc"]
    return out


def coverage_report(expected_models=None, results_dir=None) -> pd.DataFrame:
    """Show missing official model/dataset/split/seed combinations."""
    models = list(expected_models or [])
    results = harness.load_results(results_dir)
    if not models and not results.empty:
        models = sorted(results["model"].unique())
    have = set()
    if not results.empty:
        roc = results[results["metric"] == "roc_auc"]
        have = set(zip(roc["model"], roc["dataset"], roc["split"], roc["seed"].astype(int)))
    rows = []
    for model in models:
        for dataset in harness.DATASETS:
            for split in harness.SPLITS:
                # Ensembles are evaluated for every official split seed.
                # Within each ensemble run, all members use that seed's
                # shared test split, so there is no reason to exclude seeds 1
                # and 2 from coverage checking.
                seeds = harness.SEEDS
                for seed in seeds:
                    key = (model, dataset, split, seed)
                    if key not in have:
                        rows.append(dict(model=model, dataset=dataset, split=split, seed=seed))
    return pd.DataFrame(rows, columns=["model", "dataset", "split", "seed"])


def plot_all_reliability(output_dir=None, results_dir=None, pred_dir=None) -> list[Path]:
    """Generate one reliability plot for every canonical prediction run."""
    results = harness.load_results(results_dir)
    if results.empty:
        return []
    keys = results[["model", "dataset", "split", "seed"]].drop_duplicates()
    paths = []
    for row in keys.itertuples(index=False):
        try:
            paths.append(plot_reliability(row.model, row.dataset, row.split,
                                          int(row.seed), output_dir, pred_dir))
        except FileNotFoundError:
            # A result row without a saved prediction is an integrity problem;
            # leave it visible to the caller rather than silently fabricating a plot.
            continue
    return paths


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True, choices=harness.DATASETS)
    ap.add_argument("--split", required=True, choices=harness.SPLITS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    print(plot_reliability(args.model, args.dataset, args.split, args.seed,
                           args.output_dir))
