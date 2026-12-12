#!/usr/bin/env python
#Author: Nino Ghonghadze
"""Re-log already-computed D-MPNN predictions into the current harness.

Author: Nino Ghonghadze

Why this exists: the results were produced when logging lived in
scaffoldgen.runner. That module has since been removed and logging moved
back to harness.py, which uses different dataset names, different model
names and a different predictions folder. Nothing needs retraining -- the
saved .npz files already contain test_idx, y_true and y_prob, so this just
replays them through the current harness.

Reads : <old_results>/preds/dmpnn_<dataset>_<split>_seed<k>_<kind>.npz
Writes: <CS553_PROJECT>/results/<model>.csv
        <CS553_PROJECT>/predictions/<model>__<dataset>__<split>__seed<k>.npz

    python migrate_results.py --old_preds /content/drive/MyDrive/CS553_Project/results/preds
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

# scaffoldgen called it molhiv; harness calls it ogbg-molhiv
DATASET_NAME = {"molhiv": "ogbg-molhiv", "bace": "bace", "bbbp": "bbbp"}
# the variant used to be a column; it is part of the model name again
MODEL_NAME = {"none": "dmpnn", "ensemble": "dmpnn_ens", "mcdropout": "dmpnn_mcd"}

PATTERN = re.compile(
    r"^dmpnn_(?P<dataset>molhiv|bace|bbbp)_(?P<split>random|scaffold)"
    r"_seed(?P<seed>\d+)_(?P<kind>none|ensemble|mcdropout)\.npz$"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old_preds", required=True,
                    help="folder holding the dmpnn_*.npz files")
    ap.add_argument("--harness_dir", default="/content/repo",
                    help="folder containing harness.py")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    sys.path.insert(0, a.harness_dir)
    import harness

    print(f"harness results dir:     {harness.RESULTS_DIR}")
    print(f"harness predictions dir: {harness.PRED_DIR}\n")

    files = sorted(glob.glob(os.path.join(a.old_preds, "dmpnn_*.npz")))
    if not files:
        raise SystemExit(f"no dmpnn_*.npz files in {a.old_preds}")

    moved, skipped = 0, 0
    for path in files:
        m = PATTERN.match(os.path.basename(path))
        if not m:
            print(f"[skip] unrecognised name: {os.path.basename(path)}")
            skipped += 1
            continue

        dataset = DATASET_NAME[m["dataset"]]
        model = MODEL_NAME[m["kind"]]
        split, seed = m["split"], int(m["seed"])

        z = np.load(path)
        y_true, y_prob = z["y_true"], z["y_prob"]
        test_idx = z["test_idx"] if "test_idx" in z.files else None
        extra = {}
        if "uncertainty" in z.files and not np.isnan(z["uncertainty"]).all():
            extra["y_std"] = z["uncertainty"]

        label = f"{model}/{dataset}/{split}/seed{seed}"
        if a.dry_run:
            print(f"[dry] {label}  n={len(y_true)}  extra={list(extra)}")
            continue

        metrics = harness.evaluate_and_log(
            model, dataset, split, seed, y_true, y_prob, test_idx, **extra)
        print(f"[ok]  {label}  roc_auc={metrics['roc_auc']:.4f} "
              f"pr_auc={metrics['pr_auc']:.4f} ece={metrics['ece']:.4f}")
        moved += 1

    print(f"\n{moved} run(s) re-logged, {skipped} skipped")
    if not a.dry_run and moved:
        print("\n--- scaffold gap, as the current harness computes it ---")
        print(harness.scaffold_gap("roc_auc").to_string(index=False))


if __name__ == "__main__":
    main()
