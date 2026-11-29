"""Calibration tables and reliability plots for the shared results.

This module reads canonical harness prediction files and never writes to a
model's result CSV. Plots and optional tables go to a separate output folder.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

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
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="perfect calibration")
    ax.plot(used["mean_prob"], used["frac_positive"], "o-", label=model)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted P(active)",
           ylabel="Observed active fraction",
           title=f"{model}: {dataset}, {split}, seed {seed}")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def ece_table(results_dir=None) -> pd.DataFrame:
    """Return the ECE comparison table used in the report."""
    summary = harness.summarize(results_dir)
    if summary.empty:
        return summary
    return summary[summary["metric"] == "ece"].sort_values(
        ["dataset", "split", "model"]
    ).reset_index(drop=True)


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
