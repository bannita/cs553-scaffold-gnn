# Ana Baramashvili
"""
Familiarity analysis: does performance degrade as test molecules get less
similar to the training set?
Owner: Ana B.

This reads the prediction files the harness writes -- it does NOT retrain
anything, so it runs on CPU after everyone else is done.

    predictions/<model>__<dataset>__<split>__seed<k>.npz     (input)
    analysis/familiarity.csv                                 (output)

Metrics come from `harness.compute_metrics`, so a per-bin ROC-AUC means
exactly the same thing as the overall ROC-AUC in results/<model>.csv. The
output goes to analysis/, never to results/, because these are report-only
numbers and not part of the canonical model-results table.

    python -m scaffoldgen.familiarity --dataset ogbg-molhiv --split scaffold --seed 0
    python -m scaffoldgen.familiarity --dataset bace --summary

Which binning to report
-----------------------
Use --binning quantile for BACE and MolHIV. Measured on the real scaffold
splits (scripts/verify_splits.py), the fixed 0.3/0.5 cutoffs do not partition
either one:

    BACE    low 2, medium 3, high 147 molecules -- 97% of the test set is
            "high", because BACE molecules are all close relatives (mean
            nearest-neighbour similarity 0.74 even on the scaffold split).
            Quantile gives 51/49/52.
    MolHIV  low holds 179 molecules but only 3 actives, so its ROC-AUC is
            not meaningful. Quantile gives 1371/1370/1374.
    BBBP    fixed cutoffs work: 27/74/99 with 17/66/71 actives.

Quantile edges are dataset-specific, so they must appear in the write-up.
They are printed per run and the per-bin sim_min / sim_max land in
analysis/familiarity.csv.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as D

try:  # harness.py sits at the repo root, one level above this package
    import harness
except ImportError:  # pragma: no cover - only when the root is not on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import harness


ANALYSIS_DIR = harness.ROOT / "analysis"
ANALYSIS_FILE = "familiarity.csv"
COLUMNS = ["model", "dataset", "split", "seed", "binning", "bin", "metric", "value"]

# Similarity is the expensive part (a |test| x |train| Tanimoto matrix), and it
# depends only on the split, not on the model. Computing it once per
# (dataset, split, seed) makes analyze_all() over six models six times cheaper.
_SIM_CACHE: dict[tuple[str, str, int], tuple[np.ndarray, object]] = {}


# --------------------------------------------------------------------------
# bins
# --------------------------------------------------------------------------
def bin_labels(binning: str, n_bins: int) -> tuple[str, ...]:
    """Names for the bins, however many there are.

    The old code sliced FAMILIARITY_LABELS, which silently dropped every bin
    past the third when n_bins > 3.
    """
    if binning == "fixed":
        return D.FAMILIARITY_LABELS
    if n_bins == len(D.FAMILIARITY_LABELS):
        return tuple(f"q_{lab}" for lab in D.FAMILIARITY_LABELS)
    return tuple(f"q{i}" for i in range(n_bins))


def summarize_by_bin(y_true, y_prob, bin_idx, labels, sim=None) -> dict:
    """{'low': {'n': .., 'pos_rate': .., 'roc_auc': .., ...}, ...}.

    Bins on a scaffold split can be small and sometimes all-negative, in which
    case the AUCs are nan -- always report `n` next to a binned number, and
    never average over the nans.

    Pass `sim` to record each bin's observed similarity range as sim_min /
    sim_max. Quantile bin edges are dataset-specific, so the write-up has to
    state them; logging them here means they end up in the analysis CSV
    instead of only in a print statement that scrolls away.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bin_idx = np.asarray(bin_idx)
    sim = None if sim is None else np.asarray(sim)
    out: dict[str, dict] = {}
    for b, name in enumerate(labels):
        m = bin_idx == b
        n = int(m.sum())
        if n == 0:
            out[name] = {"n": 0.0}
            continue
        row = {"n": float(n), "pos_rate": float(y_true[m].mean())}
        row.update(harness.compute_metrics(y_true[m], y_prob[m]))
        if sim is not None:
            row["sim_min"] = float(sim[m].min())
            row["sim_max"] = float(sim[m].max())
        out[name] = row
    return out


# --------------------------------------------------------------------------
# similarity
# --------------------------------------------------------------------------
def _read_predictions(model: str, dataset: str, split: str, seed: int,
                      pred_dir=None) -> dict:
    """One prediction file as a plain dict of arrays.

    harness.load_predictions returns different things depending on which
    version of harness.py is installed:

      older   an NpzFile -- lazy, and it keeps the .npz open until closed.
              Leaving it open leaks a handle per file, and on Windows an open
              file cannot be deleted, which broke the harness's own tests.
      newer   a dict of already-copied arrays, which fixes that.

    Both are handled here so this module works against either, and so a
    teammate pulling one version does not break the other's analysis.
    """
    z = harness.load_predictions(
        model, D.harness_name(dataset), split, seed, pred_dir)
    if isinstance(z, dict):
        return z
    try:                                   # NpzFile: copy out, then close
        return {k: np.asarray(z[k]) for k in z.files}
    finally:
        close = getattr(z, "close", None)
        if close is not None:
            close()


def test_similarity(dataset: str, split: str, seed: int):
    """(similarity, split, keep) for one split, computed once and cached.

    `keep` is a mask over the test molecules, False for any whose fingerprint
    is all zeros -- a SMILES RDKit could not parse. Their similarity is
    exactly 0.0 for lack of anything to compare, not because the molecule is
    unusual, so scoring them as "least familiar" would be an artefact. They
    stay in the split and in every model's predictions; only this analysis
    drops them. See D.usable_fingerprints.
    """
    short = D.short_name(dataset)
    key = (short, split, int(seed))
    if key not in _SIM_CACHE:
        fp = D.fingerprint_cache(short)
        sp = D.load_split(short, split, seed, n=len(fp))
        test = np.asarray(sp.test)
        sim = D.tanimoto_max_similarity(fp[test], fp[sp.train])
        keep = D.usable_fingerprints(fp)[test]
        # The reference side matters too: an all-zero train row can never be
        # anyone's nearest neighbour, so it only ever lowers a similarity.
        n_ref_bad = int((~D.usable_fingerprints(fp)[np.asarray(sp.train)]).sum())
        if not keep.all() or n_ref_bad:
            print(f"[familiarity] {short}/{split}/seed{seed}: excluding "
                  f"{int((~keep).sum())} test molecule(s) with unparseable "
                  f"SMILES (all-zero fingerprint); {n_ref_bad} such "
                  f"molecule(s) in train are ignored as neighbours.")
        _SIM_CACHE[key] = (sim, sp, keep)
    return _SIM_CACHE[key]


# --------------------------------------------------------------------------
# logging
# --------------------------------------------------------------------------
def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = getattr(harness, "_atomic_write_csv", None)
    if writer is not None:
        writer(df, path)
    else:  # pragma: no cover
        df.to_csv(path, index=False)


def log_binned(model, dataset, split, seed, binned: dict, binning: str,
               analysis_dir=None, n_excluded: int = 0) -> Path:
    """Append one row per (bin, metric) to analysis/familiarity.csv.

    Re-running the same (model, dataset, split, seed, binning) REPLACES its
    rows rather than duplicating them, the same way harness.log_results does.

    n_excluded is written as its own row (bin "_all", metric "n_excluded") so
    the per-bin counts can be reconciled against the model's test-set size in
    results/<model>.csv. It is not a bin, so it stays out of `binned` and out
    of table().
    """
    directory = Path(analysis_dir) if analysis_dir else ANALYSIS_DIR
    path = directory / ANALYSIS_FILE
    hds = D.harness_name(dataset)
    records = [
        {"model": model, "dataset": hds, "split": split, "seed": int(seed),
         "binning": binning, "bin": bin_name, "metric": k, "value": float(v)}
        for bin_name, metrics in binned.items()
        for k, v in metrics.items()
    ]
    records.append(
        {"model": model, "dataset": hds, "split": split, "seed": int(seed),
         "binning": binning, "bin": "_all", "metric": "n_excluded",
         "value": float(n_excluded)})
    new = pd.DataFrame(records, columns=COLUMNS)
    if path.exists():
        old = pd.read_csv(path)
        same = ((old["model"] == model) & (old["dataset"] == hds)
                & (old["split"] == split) & (old["seed"] == int(seed))
                & (old["binning"] == binning))
        new = pd.concat([old[~same], new], ignore_index=True)
    _write_csv(new, path)
    return path


def load_analysis(analysis_dir=None) -> pd.DataFrame:
    """Read analysis/familiarity.csv back (empty frame if it does not exist)."""
    directory = Path(analysis_dir) if analysis_dir else ANALYSIS_DIR
    path = directory / ANALYSIS_FILE
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path)


def table(metric: str = "roc_auc", binning: str = "fixed", analysis_dir=None) -> pd.DataFrame:
    """The report table: one row per model/dataset/split, one column per bin."""
    df = load_analysis(analysis_dir)
    if df.empty:
        return df
    df = df[(df["binning"] == binning) & (df["metric"].isin([metric, "n"]))]
    wide = df.pivot_table(index=["model", "dataset", "split", "seed"],
                          columns=["bin", "metric"], values="value")
    return wide.reset_index()


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------
def analyze(model: str, dataset: str, split: str, seed: int, log: bool = True,
            binning: str = "fixed", n_bins: int = 3, pred_dir=None,
            analysis_dir=None):
    """Per-familiarity-bin metrics for one saved prediction file.

    binning='fixed'    -> FAMILIARITY_EDGES cutoffs (0.3 / 0.5). Comparable
                          across datasets and splits, but a bin can end up with
                          too few actives to score: on BACE the low and medium
                          bins hold a handful of molecules.
    binning='quantile' -> equal-count bins, which guarantees usable bin sizes.
                          The edges are dataset-specific, so they are printed
                          and returned -- report them in the write-up.

    Returns (binned, sim, bins, edges). edges is None for fixed binning.
    """
    z = _read_predictions(model, dataset, split, seed, pred_dir)
    if "test_idx" not in z:
        raise ValueError(
            f"{model}: prediction file has no test_idx, so its rows cannot "
            "be matched to molecules. Re-save it passing test_idx=... to "
            "the harness."
        )
    y_true, y_prob, test_idx = z["y_true"], z["y_prob"], z["test_idx"]

    sim, sp, keep = test_similarity(dataset, split, seed)
    if [int(i) for i in test_idx] != [int(i) for i in sp.test]:
        raise ValueError(
            f"{model}: saved test indices do not match the split file. "
            "Someone re-split locally -- rerun that model using load_split()."
        )

    # Drop the unfingerprintable molecules now, before binning, so quantile
    # edges are computed over real similarities only. Everything stays aligned
    # because y_true, y_prob and sim are all in split-file test order.
    n_dropped = int((~keep).sum())
    if n_dropped:
        y_true, y_prob, sim = y_true[keep], y_prob[keep], sim[keep]

    if binning == "quantile":
        bins, edges = D.familiarity_bins_quantile(sim, n_bins)
        labels = bin_labels("quantile", len(edges) - 1)
        # Dataset-specific, so the write-up must state them. sim_min/sim_max
        # per bin go into the analysis CSV via summarize_by_bin below; this
        # line is for whoever is watching the run.
        print(f"[familiarity] {model}: quantile bin edges "
              f"{[round(float(e), 3) for e in edges[1:-1]]}")
    elif binning == "fixed":
        bins, edges = D.familiarity_bins(sim), None
        labels = bin_labels("fixed", n_bins)
    else:
        raise ValueError(f"binning must be 'fixed' or 'quantile', got {binning!r}")

    binned = summarize_by_bin(y_true, y_prob, bins, labels, sim)
    if log:
        log_binned(model, dataset, split, seed, binned, binning, analysis_dir,
                   n_excluded=n_dropped)
    return binned, sim, bins, edges


def analyze_all(dataset: str = "ogbg-molhiv", split: str = "scaffold",
                seed: int = 0, binning: str = "fixed", n_bins: int = 3,
                pred_dir=None, analysis_dir=None) -> pd.DataFrame:
    """Every model that has predictions for this (dataset, split, seed)."""
    hds = D.harness_name(dataset)
    directory = Path(pred_dir) if pred_dir else harness.PRED_DIR
    rows = []
    for path in sorted(directory.glob(f"*__{hds}__{split}__seed{int(seed)}.npz")):
        model = path.name.split("__")[0]
        try:
            binned, _sim, _bins, _edges = analyze(
                model, dataset, split, seed, binning=binning, n_bins=n_bins,
                pred_dir=pred_dir, analysis_dir=analysis_dir)
        except Exception as exc:
            print(f"[familiarity] {model}: {exc}")
            continue
        for bin_name, m in binned.items():
            rows.append({"model": model, "bin": bin_name, **m})
        print(f"[familiarity] {model}: " + "  ".join(
            f"{b}(n={int(m['n'])}) auc={m.get('roc_auc', float('nan')):.3f}"
            for b, m in binned.items() if m["n"] > 0))
    if not rows:
        print(f"[familiarity] no prediction files matched "
              f"{directory}/*__{hds}__{split}__seed{seed}.npz")
    return pd.DataFrame(rows)


def similarity_summary(dataset: str, seed: int = 0,
                       splits: Sequence[str] = ("random", "scaffold")) -> dict:
    """Sanity check that the scaffold split really is harder: mean
    nearest-neighbour similarity should be clearly lower than on random.

    `splits` defaults to the two splits the project reports, which keeps the
    original call signature working. Pass a longer list -- including
    "scaffold_official" -- to compare a published partition against ours; that
    is what scripts/refresh_analysis.py's `official` step does. Note that
    scaffold_official exists for seed 0 only, so a comparison including it must
    use seed 0 on every split or it is not like for like.

    The "drop" key is only present when both "random" and "scaffold" were
    measured, since it is defined as the difference between those two.
    """
    out = {}
    for split in splits:
        sim, _sp, keep = test_similarity(dataset, split, seed)
        sim = sim[keep]   # unparseable SMILES score 0.0 for lack of chemistry
        bins = D.familiarity_bins(sim)
        out[split] = {
            "mean_nn_sim": float(sim.mean()),
            "median_nn_sim": float(np.median(sim)),
            # The 10th percentile and the share below 0.4 describe the tail,
            # which is the part the familiarity analysis is actually about; a
            # mean can stay respectable while half the test set is unfamiliar.
            "p10_nn_sim": float(np.percentile(sim, 10)),
            "frac_below_0.4": float((sim < 0.4).mean()),
            "n_scored": int(keep.sum()),
            "n_excluded": int((~keep).sum()),
            **{f"frac_{lab}": float((bins == i).mean())
               for i, lab in enumerate(D.FAMILIARITY_LABELS)},
        }
    if "random" in out and "scaffold" in out:
        r, s = out["random"]["mean_nn_sim"], out["scaffold"]["mean_nn_sim"]
        out["drop"] = round(r - s, 4)
    return out


if __name__ == "__main__":
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--dataset", default="ogbg-molhiv",
                    help="either spelling: ogbg-molhiv / molhiv / bace / bbbp")
    ap.add_argument("--split", default="scaffold", choices=harness.SPLITS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--summary", action="store_true",
                    help="only print the random-vs-scaffold similarity check")
    ap.add_argument("--binning", default="fixed", choices=("fixed", "quantile"),
                    help="'quantile' gives equal-count bins; use it when a "
                         "fixed-cutoff bin has too few actives to score")
    ap.add_argument("--n-bins", type=int, default=3)
    a = ap.parse_args()

    if a.summary:
        # Only the similarity check -- it needs no predictions, so it works
        # before anyone has trained anything.
        print(json.dumps(similarity_summary(a.dataset, a.seed), indent=2))
        raise SystemExit(0)

    df = analyze_all(a.dataset, a.split, a.seed,
                     binning=a.binning, n_bins=a.n_bins)
    if len(df):
        print(df.to_string(index=False))
