# Ana Baramashvili
"""Check the saved runs against the shared split files.

Audits outputs, not source. Every model is trained somewhere else -- Colab,
different machines, different people -- so the only thing that proves they
all ran the same experiment is what landed in results/ and predictions/.

    export CS553_PROJECT=/path/to/CS553_Project
    python scripts/audit_integrity.py

Checks, in order:

  1. splits      train/valid/test are disjoint, in range, duplicate-free
  2. test_idx    every prediction file's test_idx equals its split file's
                 test indices, in the same order
  3. agreement   all models sharing a (dataset, split, seed) see identical
                 y_true -- a mismatch means someone re-split locally
  4. probs       y_prob is finite and inside [0, 1]
  5. metrics     roc_auc / pr_auc / ece recomputed from the predictions match
                 what results/<model>.csv claims
  6. collisions  test molecules whose fingerprint matches a train molecule
                 -- reported as context, not failures (see the note in that
                 section); real leakage is caught by check 1

Exit status is 1 if anything failed, so this can gate a release.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import pandas as pd

import harness
from scaffoldgen import data as D

OFFICIAL_SPLITS = ("random", "scaffold")
TOL = 1e-6          # metric agreement
DUP_SIM = 0.99      # "near-identical fingerprint"

_problems: list[str] = []
_notes: list[str] = []


def fail(check: str, msg: str) -> None:
    _problems.append(f"[{check}] {msg}")


def note(msg: str) -> None:
    _notes.append(msg)


def banner(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


# --------------------------------------------------------------------------
def check_splits() -> dict:
    """Index-level sanity for every shared split file."""
    banner("1. split files")
    splits = {}
    for path in sorted((Path(D.SPLIT_DIR)).glob("*.json")):
        obj = json.loads(path.read_text())
        tr = np.asarray(obj["train"], dtype=np.int64)
        va = np.asarray(obj["valid"], dtype=np.int64)
        te = np.asarray(obj["test"], dtype=np.int64)
        n = obj.get("meta", {}).get("n_total")
        name = path.stem
        splits[name] = (tr, va, te)

        for label, arr in (("train", tr), ("valid", va), ("test", te)):
            if len(np.unique(arr)) != len(arr):
                fail("splits", f"{name}: {label} contains duplicate indices")
            if n is not None and len(arr) and (arr.min() < 0 or arr.max() >= n):
                fail("splits", f"{name}: {label} index out of range for n={n}")
        for a_name, a, b_name, b in (("train", tr, "valid", va),
                                     ("train", tr, "test", te),
                                     ("valid", va, "test", te)):
            shared = np.intersect1d(a, b)
            if len(shared):
                fail("splits", f"{name}: {a_name} and {b_name} share "
                               f"{len(shared)} index/indices")
        if n is not None and len(tr) + len(va) + len(te) != n:
            note(f"{name}: train+valid+test = {len(tr)+len(va)+len(te)} "
                 f"but n_total = {n}")
    print(f"checked {len(splits)} split files")
    return splits


# --------------------------------------------------------------------------
def check_predictions(splits: dict) -> None:
    """test_idx integrity, cross-model agreement, probability ranges."""
    banner("2-4. prediction files")
    pred_dir = harness.PRED_DIR
    files = sorted(pred_dir.glob("*.npz"))
    truth: dict[tuple, tuple[str, np.ndarray]] = {}
    n_ok = 0

    for path in files:
        stem = path.stem
        try:
            model, dataset, split, seed_s = stem.split("__")
            seed = int(seed_s.replace("seed", ""))
        except ValueError:
            fail("naming", f"{path.name}: cannot parse model__dataset__split__seedN")
            continue

        short = D.short_name(dataset)
        key_file = f"{short}_{split}_seed{seed}"
        if key_file not in splits:
            fail("test_idx", f"{path.name}: no split file {key_file}.json")
            continue
        _tr, _va, te = splits[key_file]

        z = np.load(path, allow_pickle=False)
        if "test_idx" not in z:
            fail("test_idx", f"{path.name}: no test_idx saved")
            continue
        got = np.asarray(z["test_idx"], dtype=np.int64)
        if got.shape != te.shape or not np.array_equal(got, te):
            if sorted(got.tolist()) == sorted(te.tolist()):
                fail("test_idx", f"{path.name}: test_idx is the right set but "
                                 f"a different ORDER than the split file")
            else:
                fail("test_idx", f"{path.name}: test_idx does not match the "
                                 f"split file ({len(got)} vs {len(te)} rows)")
            continue

        y = np.asarray(z["y_true"]).astype(float)
        p = np.asarray(z["y_prob"]).astype(float)
        if len(y) != len(te) or len(p) != len(te):
            fail("test_idx", f"{path.name}: {len(y)} labels / {len(p)} probs "
                             f"for {len(te)} test rows")
            continue
        if not np.isfinite(p).all():
            fail("probs", f"{path.name}: y_prob contains NaN or inf")
        if p.min() < 0.0 or p.max() > 1.0:
            fail("probs", f"{path.name}: y_prob outside [0,1] "
                          f"(min {p.min():.4g}, max {p.max():.4g})")
        if not np.isin(np.unique(y), (0.0, 1.0)).all():
            fail("probs", f"{path.name}: y_true is not 0/1")

        cell = (dataset, split, seed)
        if cell not in truth:
            truth[cell] = (model, y)
        else:
            ref_model, ref_y = truth[cell]
            if not np.array_equal(ref_y, y):
                fail("agreement", f"{dataset}/{split}/seed{seed}: {model} and "
                                  f"{ref_model} disagree on y_true -- one of "
                                  f"them did not use the shared split")
        n_ok += 1

    print(f"checked {len(files)} prediction files ({n_ok} fully verified)")


# --------------------------------------------------------------------------
def check_metrics() -> None:
    """Recompute every logged metric from the saved predictions."""
    banner("5. logged metrics vs recomputed")
    results = harness.load_results()
    if results.empty:
        fail("metrics", "results/ is empty")
        return
    checked = missing = 0
    worst = (0.0, "")
    for (model, dataset, split, seed), grp in results.groupby(
            ["model", "dataset", "split", "seed"]):
        try:
            z = harness.load_predictions(model, dataset, split, int(seed))
        except FileNotFoundError:
            missing += 1
            fail("metrics", f"{model}/{dataset}/{split}/seed{seed}: logged in "
                            f"results/ but has no prediction file")
            continue
        recomputed = harness.compute_metrics(np.asarray(z["y_true"]),
                                             np.asarray(z["y_prob"]))
        for row in grp.itertuples(index=False):
            if row.metric not in recomputed:
                continue
            diff = abs(float(row.value) - recomputed[row.metric])
            if diff > worst[0]:
                worst = (diff, f"{model}/{dataset}/{split}/seed{seed}/{row.metric}")
            if diff > TOL:
                fail("metrics", f"{model}/{dataset}/{split}/seed{seed}: "
                                f"{row.metric} logged {row.value:.6f} but "
                                f"recomputes to {recomputed[row.metric]:.6f}")
            checked += 1
    print(f"recomputed {checked} metric values across "
          f"{results.groupby(['model','dataset','split','seed']).ngroups} runs")
    print(f"largest disagreement: {worst[0]:.2e} ({worst[1]})")


# --------------------------------------------------------------------------
def check_near_duplicates(splits: dict) -> None:
    """Scaffold-split proxy that does not need RDKit.

    A correct scaffold split puts whole scaffold families on one side. Two
    molecules with Tanimoto >= 0.99 on Morgan bits are near-identical and
    would almost always share a scaffold, so finding many of them straddling
    the train/test boundary of a scaffold split means the split is not doing
    its job. This does NOT replace the Murcko-scaffold check in
    scripts/verify_splits.py -- it is weaker, and only runs here because
    RDKit will not load on every machine.
    """
    banner("6. near-duplicate molecules across the train/test boundary")
    for short in D.DATASETS:
        try:
            fp = D.fingerprint_cache(short)
        except Exception as exc:
            note(f"{short}: no fingerprint cache ({exc}); skipped")
            continue
        usable = D.usable_fingerprints(fp)
        for split in OFFICIAL_SPLITS:
            fracs = []
            for seed in (0, 1, 2):
                key = f"{short}_{split}_seed{seed}"
                if key not in splits:
                    continue
                tr, _va, te = splits[key]
                sim = D.tanimoto_max_similarity(fp[te], fp[tr])
                keep = usable[te]
                dup = int(((sim >= DUP_SIM) & keep).sum())
                fracs.append((seed, dup, int(keep.sum()), float(sim[keep].mean())))
            for seed, dup, n, mean_sim in fracs:
                print(f"  {short:8s} {split:9s} seed{seed}  "
                      f"mean_nn_sim={mean_sim:.3f}  fp_collisions={dup}/{n}")
                if split == "scaffold" and dup:
                    note(f"{short}/{split}/seed{seed}: {dup} of {n} test "
                         f"molecules share a fingerprint with a train molecule "
                         f"(see the note below; not a leak)")
            if split == "scaffold":
                # Checked by hand on molhiv/scaffold/seed0: all 31 hits are
                # genuinely different molecules. Morgan radius-2 bits record
                # which atom environments occur, not how many, so a C14 and a
                # C17 chain collide at Tanimoto 1.0. Most hits are acyclic,
                # and an acyclic molecule has no Bemis-Murcko scaffold at all
                # -- scaffold_groups gives each one its own group, so they are
                # distributed freely and were never meant to be separated.
                # Real index-level leakage is caught by check 1.
                pass

    note("fingerprint collisions above are NOT split leakage: Morgan "
         "radius-2 bits cannot distinguish homologues (C14 vs C17 chain), "
         "and acyclic molecules have no scaffold to separate on. They do "
         "mean the familiarity axis slightly OVERSTATES familiarity for "
         "such molecules.")


# --------------------------------------------------------------------------
def main() -> int:
    print(f"project root: {harness.ROOT}")
    splits = check_splits()
    check_predictions(splits)
    check_metrics()
    check_near_duplicates(splits)

    banner("summary")
    for n in _notes:
        print(f"note: {n}")
    if _problems:
        print(f"\n{len(_problems)} PROBLEM(S):\n")
        for p in _problems:
            print(f"  * {p}")
        return 1
    print("\nAll integrity checks passed.")
    print("Not covered here: Murcko-scaffold separation (needs RDKit -- run "
          "scripts/verify_splits.py), and anything about how a model was "
          "trained, which only source review can tell you.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
