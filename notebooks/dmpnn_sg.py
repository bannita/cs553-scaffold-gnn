#!/usr/bin/env python
"""
D-MPNN (Chemprop) logged through the team's shared code, the same way
Ana M.'s ChemBERTa script does it.

Author: Nino Ghonghadze

For every (dataset, split, seed) it can write three kinds of row:

    uncertainty = none        one model
    uncertainty = ensemble    N models trained on the SAME split, averaged
                              (std across members is the uncertainty)
    uncertainty = mcdropout   one dropout-trained model, sampled N times

Splits always come from scaffoldgen.data.load_split -- never re-split
locally. Every run verifies that the molecules it scored are exactly the
ones in the shared split file before anything is logged.

Usage on VERNE:
    python dmpnn_sg.py --scaffoldgen_dir /home/jovyan/cs553-scaffold-gnn \
                       --datasets bace --splits random scaffold

From a notebook:
    import dmpnn_sg
    dmpnn_sg.setup('/content/repo')          # or the VERNE path
    dmpnn_sg.run_one('bace', 'scaffold', 0, variant='none', epochs=50)
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

MODEL = "dmpnn"
VARIANTS = ("none", "ensemble", "mcdropout")
# Ana M.'s scripts take "hiv" on the command line; scaffoldgen calls it
# "molhiv". Accept either so nobody has to remember which is which.
SG_NAME = {"hiv": "molhiv", "molhiv": "molhiv", "bace": "bace", "bbbp": "bbbp"}

_SG = {}          # filled by setup()


def setup(scaffoldgen_dir,
          data_dir="/home/jovyan/data",
          splits_dir="/home/jovyan/scaffoldgen/splits",
          results_dir="/home/jovyan/scaffoldgen/results"):
    """Point at the shared package. The env vars are read at import time,
    so they must be set before scaffoldgen is imported."""
    os.environ["SCAFFOLDGEN_DATA"] = data_dir
    os.environ["SCAFFOLDGEN_SPLITS"] = splits_dir
    os.environ["SCAFFOLDGEN_RESULTS"] = results_dir
    if scaffoldgen_dir not in sys.path:
        sys.path.insert(0, scaffoldgen_dir)
    from scaffoldgen import data as D, metrics as M, runner as R
    _SG.update(D=D, M=M, R=R)
    return _SG


def _sg():
    if not _SG:
        raise RuntimeError("call setup(scaffoldgen_dir, ...) first")
    return _SG["D"], _SG["M"], _SG["R"]


# ---------------------------------------------------------------- chemprop

def _parseable(smiles_list):
    """Boolean mask of molecules RDKit can build.

    HIV contains a few SMILES RDKit rejects (unusual metal complexes). Chemprop
    refuses the whole file if any one of them is present, so they have to be
    held out of what chemprop sees. They are NOT dropped from the dataset --
    that would shift every row index and break the shared split files.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return np.array([Chem.MolFromSmiles(str(s)) is not None for s in smiles_list])


def _write_inputs(df, sp, work_dir):
    """One CSV carrying the shared split in a `split` column, so the exact
    assignment is baked into the file chemprop reads.

    Returns (all_path, test_path, test_ok) where test_ok is a boolean mask
    over sp.test saying which test molecules chemprop was given.
    """
    ok = _parseable(df["smiles"])

    frame = df[["smiles", "y"]].copy()
    frame["split"] = None
    frame.loc[[i for i in sp.train if ok[i]], "split"] = "train"
    frame.loc[[i for i in sp.valid if ok[i]], "split"] = "val"
    frame.loc[[i for i in sp.test if ok[i]], "split"] = "test"
    frame = frame.dropna(subset=["split"])

    test_ok = ok[np.asarray(sp.test, dtype=int)]
    n_bad = int((~ok).sum())
    if n_bad:
        print(f"  {n_bad} molecule(s) in this dataset cannot be parsed by RDKit; "
              f"{int((~test_ok).sum())} of them are in this test set")

    all_path = os.path.join(work_dir, "all.csv")
    test_path = os.path.join(work_dir, "test.csv")
    frame.to_csv(all_path, index=False)
    kept_test = [i for i in sp.test if ok[i]]
    df.loc[kept_test, ["smiles", "y"]].to_csv(test_path, index=False)
    return all_path, test_path, test_ok


def _train(all_path, out_dir, seed, epochs, dropout, ensemble_size):
    cmd = [
        "chemprop", "train",
        "-i", all_path,
        "--smiles-columns", "smiles",
        "--target-columns", "y",
        "--splits-column", "split",
        "--task-type", "classification",
        "--epochs", str(epochs),
        "--warmup-epochs", "2",
        "--pytorch-seed", str(seed),
        "--dropout", str(dropout),
        "--ensemble-size", str(ensemble_size),
        "--output-dir", out_dir,
    ]
    print("  $ " + " ".join(cmd), flush=True)
    if subprocess.call(cmd) != 0:
        raise RuntimeError("chemprop train failed; its error is above")


def _checkpoints(out_dir):
    hits = sorted(glob.glob(os.path.join(out_dir, "**", "best*.pt"), recursive=True))
    if not hits:
        raise RuntimeError(f"no checkpoint written under {out_dir}")
    return hits


def _predict(test_path, checkpoints, preds_path, uncertainty=None,
             p=0.2, samples=20):
    cmd = [
        "chemprop", "predict",
        "--test-path", test_path,
        "--smiles-columns", "smiles",
        "--model-paths", *checkpoints,
        "--preds-path", preds_path,
    ]
    if uncertainty == "ensemble":
        cmd += ["--uncertainty-method", "ensemble"]
    elif uncertainty == "dropout":
        cmd += ["--uncertainty-method", "dropout",
                "--uncertainty-dropout-p", str(p),
                "--dropout-sampling-size", str(samples)]
    if subprocess.call(cmd) != 0:
        raise RuntimeError("chemprop predict failed; its error is above")

    preds = pd.read_csv(preds_path)
    unc_cols = [c for c in preds.columns
                if "unc" in c.lower() or "var" in c.lower() or "std" in c.lower()]
    prob_cols = [c for c in preds.columns if c != "smiles" and c not in unc_cols]
    y_prob = preds[prob_cols[0]].to_numpy(dtype=float)
    y_unc = preds[unc_cols[0]].to_numpy(dtype=float) if unc_cols else None
    return np.clip(y_prob, 0.0, 1.0), y_unc


# ---------------------------------------------------------------- one run

def run_one(dataset, split, seed, variant="none", epochs=50, members=3,
            dropout_p=0.2, mc_samples=20, checkpoint_root=None, log=True):
    """Train, predict, verify alignment, then log through the shared runner."""
    D, M, R = _sg()
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if dataset not in SG_NAME:
        raise ValueError(f"unknown dataset {dataset!r}; expected one of {sorted(SG_NAME)}")
    dataset = SG_NAME[dataset]

    df = D.load_dataset(dataset)
    sp = D.load_split(dataset, split, seed)
    test_idx = np.asarray(sp.test, dtype=np.int64)

    tag = f"{MODEL}_{dataset}_{split}_seed{seed}_{variant}"
    print(f"\n=== {tag}: {len(sp.train)} train / {len(sp.valid)} val / "
          f"{len(test_idx)} test", flush=True)

    work_dir = tempfile.mkdtemp(prefix="dmpnn_")
    out_dir = (os.path.join(checkpoint_root, tag) if checkpoint_root
               else os.path.join(work_dir, "model"))
    os.makedirs(out_dir, exist_ok=True)

    try:
        all_path, test_path, test_ok = _write_inputs(df, sp, work_dir)

        dropout = dropout_p if variant == "mcdropout" else 0.0
        n_models = members if variant == "ensemble" else 1
        _train(all_path, out_dir, seed, epochs, dropout, n_models)

        ckpts = _checkpoints(out_dir)
        if variant == "ensemble":
            if len(ckpts) < 2:
                raise RuntimeError(
                    f"ensemble needs >= 2 members, found {len(ckpts)} in {out_dir}")
            y_prob, y_unc = _predict(test_path, ckpts,
                                     os.path.join(work_dir, "p.csv"),
                                     uncertainty="ensemble")
        elif variant == "mcdropout":
            y_prob, y_unc = _predict(test_path, ckpts[:1],
                                     os.path.join(work_dir, "p.csv"),
                                     uncertainty="dropout",
                                     p=dropout_p, samples=mc_samples)
        else:
            y_prob, y_unc = _predict(test_path, ckpts[:1],
                                     os.path.join(work_dir, "p.csv"))

        y_true = df.loc[test_idx, "y"].to_numpy(dtype=np.int8)

        # chemprop only saw the parseable test molecules. Expand the
        # predictions back to the full shared test set so test_idx still
        # matches load_split().test exactly -- the familiarity analysis and
        # Ana M.'s alignment check both depend on that.
        if len(y_prob) != int(test_ok.sum()):
            raise RuntimeError(
                f"scored {len(y_prob)} molecules but gave chemprop "
                f"{int(test_ok.sum())} -- refusing to log")

        if not test_ok.all():
            # An unparseable molecule gets the training base rate: the model
            # genuinely has no information about it, and guessing the prior
            # is the honest stand-in. Say so in the write-up.
            prior = float(df.loc[list(sp.train), "y"].mean())
            full = np.full(len(test_idx), prior, dtype=float)
            full[test_ok] = y_prob
            y_prob = full
            if y_unc is not None:
                full_u = np.full(len(test_idx), np.nan, dtype=float)
                full_u[test_ok] = y_unc
                y_unc = full_u
            print(f"  {int((~test_ok).sum())} unscoreable test molecule(s) "
                  f"filled with the training base rate {prior:.4f}")

        metrics = M.summarize(y_true, y_prob, uncertainty=y_unc)
        if log:
            notes = ""
            if not test_ok.all():
                notes = f"unparseable_test={int((~test_ok).sum())};"
            if variant == "ensemble":
                notes += f"members={len(ckpts)}"
            elif variant == "mcdropout":
                notes += f"mc_samples={mc_samples},p={dropout_p}"
            R.log_metrics(MODEL, dataset, split, seed, metrics,
                          uncertainty=variant, notes=notes)
            R.save_predictions(MODEL, dataset, split, seed, test_idx,
                               y_true, y_prob, uncertainty=y_unc, kind=variant)
        print(f"  roc_auc {metrics['roc_auc']:.4f}  pr_auc {metrics['pr_auc']:.4f}"
              f"  ece {metrics['ece']:.4f}", flush=True)
        return metrics
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_grid(datasets=("bace",), splits=("random", "scaffold"), seeds=(0, 1, 2),
             variants=("none",), skip_logged=True, **kw):
    """Run many combinations, skipping anything already in results.csv."""
    D, M, R = _sg()
    done = set()
    if skip_logged and os.path.exists(R.RESULTS_CSV):
        old = pd.read_csv(R.RESULTS_CSV, keep_default_na=False)
        done = set(zip(old["model"], old["dataset"], old["split"],
                       old["seed"].astype(int), old["uncertainty"]))

    datasets = [SG_NAME.get(d, d) for d in datasets]
    for dataset in datasets:
        for split in splits:
            for seed in seeds:
                for variant in variants:
                    if (MODEL, dataset, split, seed, variant) in done:
                        print(f"[skip] already logged: {dataset}/{split}/"
                              f"seed{seed}/{variant}")
                        continue
                    try:
                        run_one(dataset, split, seed, variant=variant, **kw)
                    except Exception as exc:
                        print(f"[FAILED] {dataset}/{split}/seed{seed}/{variant}: "
                              f"{type(exc).__name__}: {exc}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaffoldgen_dir", required=True)
    ap.add_argument("--data_dir", default="/home/jovyan/data")
    ap.add_argument("--splits_dir", default="/home/jovyan/scaffoldgen/splits")
    ap.add_argument("--results_dir", default="/home/jovyan/scaffoldgen/results")
    ap.add_argument("--checkpoint_root", default="/home/jovyan/checkpoints")
    ap.add_argument("--datasets", nargs="+", default=["bace"])
    ap.add_argument("--splits", nargs="+", default=["random", "scaffold"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=["none"], choices=VARIANTS)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--mc_samples", type=int, default=20)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    setup(a.scaffoldgen_dir, a.data_dir, a.splits_dir, a.results_dir)
    run_grid(datasets=a.datasets, splits=a.splits, seeds=a.seeds,
             variants=a.variants, skip_logged=not a.force,
             epochs=a.epochs, members=a.members, mc_samples=a.mc_samples,
             checkpoint_root=a.checkpoint_root)


if __name__ == "__main__":
    main()
