#!/usr/bin/env python
# Ana Mkervalishvili
"""
Log my ChemBERTa runs through the team's OFFICIAL evaluation code: the root `harness.py`
(see README.md: "One official evaluation system").

It does NOT use the retired scaffoldgen runner/metrics. It only reads my finished run folders
(runs/<tag>_sg/<dataset>_<split>_seed<k>_m<member>/preds.npz), checks that every run was scored on
exactly the molecules of the shared split file, and calls harness.evaluate_and_log().

What gets logged (model names follow the README):
    chemberta        member 0 of each split seed k  (seeds 0, 1, 2)
    chemberta_mcd    the SAME model with dropout on, 20 samples averaged; spread saved as y_std (seeds 0, 1, 2)
    chemberta_ens    deep ensemble: the members trained on one split seed, averaged; spread saved as y_std.
                     Default: logged as seed 0 ONLY, as the README requires. With --ens_seeds all: one per seed.
For the random-init comparison use --tag chemberta_scratch --prefix chemberta_scratch.

Usage (VERNE):
    python chemberta_to_harness.py
    python chemberta_to_harness.py --tag chemberta_scratch --prefix chemberta_scratch

Outputs go to --project_dir (default /home/jovyan/CS553_Project): results/<model>.csv and
predictions/*.npz. Upload those to the shared Drive folder; do not commit them to GitHub.
Re-running is safe: harness.log_results REPLACES rows of the same (model, dataset, split, seed).
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

DIR_RE = re.compile(r"^(bace|bbbp|hiv)_(random|scaffold|scaffold_official)_seed(\d+)_m(\d+)$")
H_NAME = {"bace": "bace", "bbbp": "bbbp", "hiv": "ogbg-molhiv"}   # harness dataset names
F_NAME = {"bace": "bace", "bbbp": "bbbp", "hiv": "molhiv"}        # Ana B.'s split-file prefixes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/home/jovyan/cs553-scaffold-gnn", help="folder containing harness.py")
    ap.add_argument("--project_dir", default="/home/jovyan/CS553_Project",
                    help="where results/ and predictions/ are written (mirror of the shared Drive folder)")
    ap.add_argument("--runs_dir", default="/home/jovyan/runs")
    ap.add_argument("--tag", default="chemberta_pretrained", help="run folder name (the _sg suffix is added)")
    ap.add_argument("--prefix", default="chemberta", help="model name written to results/")
    ap.add_argument("--splits_dir", default="/home/jovyan/scaffoldgen/splits",
                    help="the shared split files (<dataset>_<split>_seed<k>.json) the runs must match")
    ap.add_argument("--ens_members", type=int, default=3, help="members needed to log the ensemble")
    ap.add_argument("--mc_samples", type=int, default=20)
    ap.add_argument("--ens_seeds", choices=("0", "all"), default="all",
                    help="'0' (README rule): log the ensemble once, as seed 0. 'all': log one ensemble per split "
                         "seed (0, 1, 2), each from its own 3 members. Use 'all' only if the team agrees to it.")
    args = ap.parse_args()

    os.environ["CS553_PROJECT"] = args.project_dir       # read by harness at import time
    sys.path.insert(0, args.repo)
    import harness

    root = Path(args.runs_dir) / (args.tag + "_sg")
    groups = {}
    for d in sorted(root.glob("*")):
        m = DIR_RE.match(d.name)
        if m and (d / "preds.npz").exists() and (d / "done.json").exists():
            groups.setdefault((m.group(1), m.group(2), int(m.group(3))), {})[int(m.group(4))] = d
    if not groups:
        raise SystemExit(f"No finished runs under {root}")

    n_ok = n_skip = 0
    for (ds, split, seed), members in sorted(groups.items()):
        hds = H_NAME[ds]
        path = Path(args.splits_dir) / f"{F_NAME[ds]}_{split}_seed{seed}.json"
        if not path.exists():
            raise SystemExit(f"Shared split file missing: {path}")
        want = np.asarray(json.loads(path.read_text())["test"], dtype=np.int64)
        mids = sorted(members)
        P = {}
        for k in mids:  # load into plain dicts and close each file right away
            with np.load(members[k] / "preds.npz", allow_pickle=True) as z:
                P[k] = {name: z[name] for name in z.files if name != "test_smiles"}
        bad = [k for k in mids if not np.array_equal(np.asarray(P[k]["test_orig_idx"], dtype=np.int64), want)]
        if bad:
            print(f"[skip] {hds} {split} seed {seed}: members {bad} were NOT scored on the shared split file")
            n_skip += 1
            continue
        y = P[mids[0]]["y"].astype(int)
        clip = lambda a: np.clip(np.asarray(a, dtype=np.float64), 0.0, 1.0)

        first = P[mids[0]]
        harness.evaluate_and_log(args.prefix, hds, split, seed, y, clip(first["p"]), test_idx=want)
        harness.evaluate_and_log(args.prefix + "_mcd", hds, split, seed, y, clip(first["mc_mean"]),
                                 test_idx=want, y_std=np.asarray(first["mc_std"], dtype=np.float64))
        n_ok += 1
        # README: an ensemble uses split file seed 0 and is logged as seed 0
        # (--ens_seeds all: one ensemble per split seed, members share that seed's test set)
        if seed == 0 or args.ens_seeds == "all":
            if len(mids) >= args.ens_members:
                stack = np.stack([clip(P[k]["p"]) for k in mids])
                m = harness.evaluate_and_log(args.prefix + "_ens", hds, split, seed, y, stack.mean(0), test_idx=want,
                                             y_std=stack.std(0), n_members=np.array(len(mids)))
                print(f"[ens] {hds} {split} seed {seed}: {len(mids)} members  ROC-AUC {m['roc_auc']:.4f}  ECE {m['ece']:.4f}")
            else:
                print(f"[no ensemble] {hds} {split} seed {seed}: only {len(mids)} member(s), need {args.ens_members}")

    print(f"\nLogged {n_ok} (dataset, split, seed) groups, skipped {n_skip}.")
    print(f"Results:     {harness.RESULTS_DIR}")
    print(f"Predictions: {harness.PRED_DIR}")
    s = harness.summarize()
    s = s[s["model"].str.startswith(args.prefix)]
    if not s.empty:
        print(s.pivot_table(index=["model", "dataset", "split"], columns="metric", values="mean").round(3).to_string())


if __name__ == "__main__":
    main()
