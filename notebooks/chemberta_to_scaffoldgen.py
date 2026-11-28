#!/usr/bin/env python
"""
Log my ChemBERTa runs through the team's shared code (the `scaffoldgen` package:
metrics.py, runner.py), exactly like the other models.

For every (dataset, split, seed) it writes
    uncertainty = none        the single model (member 0)
    uncertainty = mcdropout   the same model with dropout left on (20 samples averaged)
    uncertainty = ensemble    the average of all members trained on that split (std = uncertainty)
rows into results.csv, and saves the matching prediction files that the familiarity analysis and
calibration plots read.  Model names: `chemberta` (pretrained) or `chemberta_scratch`.

Usage (on VERNE):
    python chemberta_to_scaffoldgen.py --scaffoldgen_dir /home/jovyan/cs553-scaffold-gnn
    python chemberta_to_scaffoldgen.py --scaffoldgen_dir /home/jovyan/cs553-scaffold-gnn \
           --tag chemberta_scratch --prefix chemberta_scratch

runner.py only ever APPENDS to results.csv, so this script skips anything already logged
(use --force only if you accept duplicate rows).
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np

DIR_RE = re.compile(r"^(bace|bbbp|hiv)_(random|scaffold)_seed(\d+)_m(\d+)$")
SG_NAME = {"bace": "bace", "bbbp": "bbbp", "hiv": "molhiv"}  # my dataset names -> scaffoldgen names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaffoldgen_dir", required=True, help="folder that contains the scaffoldgen package")
    ap.add_argument("--runs_dir", default="/home/jovyan/runs")
    ap.add_argument("--tag", default="chemberta_pretrained", help="run folder name (the _sg suffix is added)")
    ap.add_argument("--prefix", default="chemberta", help="model name written to results.csv")
    ap.add_argument("--results_dir", default="/home/jovyan/scaffoldgen/results")
    ap.add_argument("--data_dir", default="/home/jovyan/data")
    ap.add_argument("--splits_dir", default="/home/jovyan/scaffoldgen/splits")
    ap.add_argument("--min_members", type=int, default=2, help="members needed to log an ensemble")
    ap.add_argument("--mc_samples", type=int, default=20, help="only used for the notes column")
    ap.add_argument("--force", action="store_true", help="log even if already in results.csv (duplicates!)")
    args = ap.parse_args()

    # the package reads these when it is imported, so set them first
    os.environ["SCAFFOLDGEN_DATA"] = args.data_dir
    os.environ["SCAFFOLDGEN_SPLITS"] = args.splits_dir
    os.environ["SCAFFOLDGEN_RESULTS"] = args.results_dir
    sys.path.insert(0, args.scaffoldgen_dir)
    import pandas as pd
    from scaffoldgen import data as D
    from scaffoldgen import metrics as M
    from scaffoldgen import runner as R

    logged = set()
    if os.path.exists(R.RESULTS_CSV):
        old = pd.read_csv(R.RESULTS_CSV, keep_default_na=False)
        logged = set(zip(old["model"], old["dataset"], old["split"], old["seed"].astype(int), old["uncertainty"]))

    root = Path(args.runs_dir) / (args.tag + "_sg")
    groups = {}
    for d in sorted(root.glob("*")):
        m = DIR_RE.match(d.name)
        if m and (d / "preds.npz").exists() and (d / "done.json").exists():
            ds, sp, seed, mem = m.group(1), m.group(2), int(m.group(3)), int(m.group(4))
            groups.setdefault((ds, sp, seed), {})[mem] = d
    if not groups:
        raise SystemExit(f"No finished team-pipeline runs under {root}")

    n_logged = 0
    for (ds, split, seed), members in sorted(groups.items()):
        name = SG_NAME[ds]
        want = np.array(D.load_split(name, split, seed).test)
        mids = sorted(members)
        P = {k: np.load(members[k] / "preds.npz", allow_pickle=True) for k in mids}
        bad = [k for k in mids if not np.array_equal(P[k]["test_orig_idx"], want)]
        if bad:
            print(f"[skip] {name} {split} seed {seed}: members {bad} were not run on the shared split file "
                  f"(test indices differ). Rerun them with --scaffoldgen_dir.")
            continue
        y = P[mids[0]]["y"].astype(int)
        test_idx = want

        def log(kind, p, u, notes):
            nonlocal n_logged
            if (args.prefix, name, split, seed, kind) in logged and not args.force:
                print(f"[already logged] {args.prefix} {name} {split} seed {seed} ({kind})")
                return
            R.log_metrics(args.prefix, name, split, seed, M.summarize(y, p, u), kind, notes)
            R.save_predictions(args.prefix, name, split, seed, test_idx, y, p, u, kind=kind)
            n_logged += 1

        first = P[mids[0]]
        log("none", first["p"], None, f"member={mids[0]}")
        log("mcdropout", first["mc_mean"], first["mc_std"], f"samples={args.mc_samples}")
        if len(mids) >= args.min_members:
            stack = np.stack([P[k]["p"] for k in mids])
            log("ensemble", stack.mean(0), stack.std(0), f"members={len(mids)}")
        else:
            print(f"[no ensemble yet] {name} {split} seed {seed}: {len(mids)} member(s)")

    print(f"\nLogged {n_logged} new result sets to {R.RESULTS_CSV}")
    print(f"Prediction files are in {R.PREDS_DIR}")


if __name__ == "__main__":
    main()
