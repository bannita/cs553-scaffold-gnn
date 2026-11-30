#!/usr/bin/env python
"""
D-MPNN (Chemprop) for the CS 553 project.

Author: Nino Ghonghadze

Datasets and split files come from scaffoldgen.data. Metrics, logging and
prediction files all go through the root harness.py. Nothing is written to
results.csv or results/preds/ -- those belonged to the old
scaffoldgen.runner, which no longer exists.

Model names follow the team convention:

    dmpnn       one model
    dmpnn_mcd   one dropout-trained model, sampled N times (MC dropout)
    dmpnn_ens   N models on the SAME split, averaged (deep ensemble)

Ensembles use split seed 0 only. The members differ by model seed and are
tested on exactly the same molecules; the ensemble is logged as seed 0.

Usage on VERNE:
    python dmpnn_sg.py --scaffoldgen_dir /home/jovyan/cs553-scaffold-gnn \
                       --results_dir /home/jovyan/CS553_Project/results \
                       --datasets bace --splits random scaffold

From a notebook:
    import dmpnn_sg
    dmpnn_sg.setup('/content/repo',
                   project_dir='/content/drive/MyDrive/CS553_Project')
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

VARIANTS = ("none", "mcdropout", "ensemble")

# what the user may type -> what scaffoldgen.data calls it
SG_NAME = {"hiv": "molhiv", "molhiv": "molhiv", "bace": "bace", "bbbp": "bbbp"}
# scaffoldgen name -> what harness.py calls it
HARNESS_NAME = {"molhiv": "ogbg-molhiv", "bace": "bace", "bbbp": "bbbp"}
# variant -> model name logged by harness
MODEL_NAME = {"none": "dmpnn", "mcdropout": "dmpnn_mcd", "ensemble": "dmpnn_ens"}

ENSEMBLE_SPLIT_SEED = 0   # every ensemble member shares this split file

_ENV = {}


def setup(scaffoldgen_dir, project_dir=None, data_dir=None, splits_dir=None,
          results_dir=None):
    """Point at the shared code and folders.

    harness.py reads CS553_PROJECT at import time, so it is set first.
    Pass either project_dir, or results_dir (its parent is used).
    """
    if project_dir is None:
        if results_dir is None:
            raise ValueError("give project_dir or results_dir")
        project_dir = os.path.dirname(os.path.abspath(results_dir))

    os.environ["CS553_PROJECT"] = project_dir
    # Only override what was asked for. scaffoldgen.data derives its own
    # defaults from CS553_PROJECT (<project>/data and <project>/data/splits),
    # which is where the shared Drive folder actually keeps them -- this used
    # to default SCAFFOLDGEN_SPLITS to <project>/splits, a directory that does
    # not exist, so load_split() raised FileNotFoundError unless the caller
    # passed splits_dir by hand.
    if data_dir:
        os.environ["SCAFFOLDGEN_DATA"] = data_dir
    if splits_dir:
        os.environ["SCAFFOLDGEN_SPLITS"] = splits_dir

    for path in (scaffoldgen_dir, project_dir):
        if path and path not in sys.path:
            sys.path.insert(0, path)

    from scaffoldgen import data as D
    import harness

    # scaffoldgen.data caches these at import time, so if it was already
    # imported in this session the environment set above would be ignored.
    D.configure(verbose=True)

    _ENV.update(D=D, H=harness, project=project_dir)
    return _ENV


def _env():
    if not _ENV:
        raise RuntimeError("call setup(...) first")
    return _ENV["D"], _ENV["H"]


# ---------------------------------------------------------------- chemprop

def _parseable(smiles_list):
    """Boolean mask of molecules RDKit can build.

    HIV holds a few SMILES RDKit rejects (metal complexes). Chemprop refuses
    the whole file if one is present, so they are kept out of what chemprop
    sees. They are NOT dropped from the dataset -- that would shift every row
    index and break the shared split files.
    """
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    return np.array([Chem.MolFromSmiles(str(s)) is not None for s in smiles_list])


def _write_inputs(df, sp, work_dir):
    """One CSV carrying the shared split in a `split` column.

    Returns (all_path, test_path, test_ok); test_ok is a mask over sp.test
    saying which test molecules chemprop was actually given.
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
        print(f"  {n_bad} molecule(s) unparseable by RDKit; "
              f"{int((~test_ok).sum())} of them in this test set")

    all_path = os.path.join(work_dir, "all.csv")
    test_path = os.path.join(work_dir, "test.csv")
    frame.to_csv(all_path, index=False)
    df.loc[[i for i in sp.test if ok[i]], ["smiles", "y"]].to_csv(test_path, index=False)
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
                if any(k in c.lower() for k in ("unc", "var", "std"))]
    prob_cols = [c for c in preds.columns if c != "smiles" and c not in unc_cols]
    y_prob = preds[prob_cols[0]].to_numpy(dtype=float)
    y_unc = preds[unc_cols[0]].to_numpy(dtype=float) if unc_cols else None
    return np.clip(y_prob, 0.0, 1.0), y_unc


# ---------------------------------------------------------------- one run

def run_one(dataset, split, seed=0, variant="none", epochs=50, members=3,
            dropout_p=0.2, mc_samples=20, checkpoint_root=None, log=True):
    """Train, predict, then log through harness.evaluate_and_log."""
    D, H = _env()
    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {VARIANTS}")
    if dataset not in SG_NAME:
        raise ValueError(f"unknown dataset {dataset!r}; use one of {sorted(SG_NAME)}")

    sg_dataset = SG_NAME[dataset]
    h_dataset = HARNESS_NAME[sg_dataset]
    model_name = MODEL_NAME[variant]

    if variant == "ensemble":
        # Every member must be tested on exactly the same molecules, so the
        # ensemble always uses one split file and is logged as that seed.
        if seed != ENSEMBLE_SPLIT_SEED:
            print(f"  [ensemble] forcing split seed {ENSEMBLE_SPLIT_SEED} "
                  f"(asked for {seed}); members differ by model seed only")
        seed = ENSEMBLE_SPLIT_SEED

    # never fall back to the MoleculeNet csv: it drops unparseable SMILES, so
    # its row order would not match the shared split files and every index
    # below would select the wrong molecule.
    df = D.load_dataset(sg_dataset, allow_csv_fallback=False)
    sp = D.load_split(sg_dataset, split, seed, n=len(df))
    test_idx = np.asarray(sp.test, dtype=np.int64)

    tag = f"{model_name}_{h_dataset}_{split}_seed{seed}"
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
                    f"ensemble needs >= 2 members, found {len(ckpts)}")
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

        if len(y_prob) != int(test_ok.sum()):
            raise RuntimeError(
                f"scored {len(y_prob)} molecules but gave chemprop "
                f"{int(test_ok.sum())} -- refusing to log")

        if not test_ok.all():
            # The model cannot featurize these at all, so the training base
            # rate is the honest stand-in. Keeps test_idx aligned with the
            # shared split, which the familiarity analysis requires.
            prior = float(df.loc[list(sp.train), "y"].mean())
            full = np.full(len(test_idx), prior, dtype=float)
            full[test_ok] = y_prob
            y_prob = full
            if y_unc is not None:
                full_u = np.zeros(len(test_idx), dtype=float)
                full_u[test_ok] = y_unc
                y_unc = full_u
            print(f"  {int((~test_ok).sum())} unscoreable test molecule(s) "
                  f"scored at the training base rate {prior:.4f}")

        if not log:
            return H.compute_metrics(y_true, y_prob)

        extra = {}
        if y_unc is not None:
            extra["y_std"] = y_unc
        metrics = H.evaluate_and_log(model_name, h_dataset, split, seed,
                                     y_true, y_prob, test_idx=test_idx, **extra)
        print(f"  [{model_name}] roc_auc {metrics['roc_auc']:.4f}  "
              f"pr_auc {metrics['pr_auc']:.4f}  ece {metrics['ece']:.4f}",
              flush=True)
        return metrics
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def _already_done(H):
    """(model, dataset, split, seed) already present in the harness results."""
    try:
        res = H.load_results()
    except Exception:
        return set()
    if res is None or len(res) == 0:
        return set()
    # Other models log aggregate rows whose seed is a label such as "all"
    # rather than a number. Those are not per-seed runs, so drop them instead
    # of letting astype(int) raise and take the whole grid down with it.
    res = res.copy()
    res["seed"] = pd.to_numeric(res["seed"], errors="coerce")
    res = res[res["seed"].notna()]
    return set(zip(res["model"], res["dataset"], res["split"],
                   res["seed"].astype(int)))


def run_grid(datasets=("bace",), splits=("random", "scaffold"), seeds=(0, 1, 2),
             variants=("none",), skip_done=True, **kw):
    """Run many combinations, skipping anything the harness has already logged."""
    D, H = _env()
    done = _already_done(H) if skip_done else set()

    for dataset in datasets:
        sg = SG_NAME.get(dataset, dataset)
        h_dataset = HARNESS_NAME[sg]
        for split in splits:
            for variant in variants:
                # ensembles only ever run at the shared split seed
                use_seeds = (ENSEMBLE_SPLIT_SEED,) if variant == "ensemble" else seeds
                for seed in use_seeds:
                    key = (MODEL_NAME[variant], h_dataset, split, int(seed))
                    if key in done:
                        print(f"[skip] already logged: {'/'.join(map(str, key))}")
                        continue
                    try:
                        run_one(dataset, split, seed, variant=variant, **kw)
                        done.add(key)
                    except Exception as exc:
                        print(f"[FAILED] {'/'.join(map(str, key))}: "
                              f"{type(exc).__name__}: {exc}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaffoldgen_dir", required=True,
                    help="the cloned repo (holds scaffoldgen/ and harness.py)")
    ap.add_argument("--project_dir", default=None,
                    help="shared CS553_Project folder")
    ap.add_argument("--results_dir", default=None,
                    help="shared results folder; its parent is used as the project folder")
    ap.add_argument("--data_dir", default=None)
    ap.add_argument("--splits_dir", default=None)
    ap.add_argument("--checkpoint_root", default=None)
    ap.add_argument("--datasets", nargs="+", default=["bace"])
    ap.add_argument("--splits", nargs="+", default=["random", "scaffold"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=["none"], choices=VARIANTS)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--members", type=int, default=3)
    ap.add_argument("--mc_samples", type=int, default=20)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    setup(a.scaffoldgen_dir, project_dir=a.project_dir, data_dir=a.data_dir,
          splits_dir=a.splits_dir, results_dir=a.results_dir)
    run_grid(datasets=a.datasets, splits=a.splits, seeds=a.seeds,
             variants=a.variants, skip_done=not a.force,
             epochs=a.epochs, members=a.members, mc_samples=a.mc_samples,
             checkpoint_root=a.checkpoint_root)


if __name__ == "__main__":
    main()
