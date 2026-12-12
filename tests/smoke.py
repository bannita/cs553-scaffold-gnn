# Ana Baramashvili
"""Offline smoke test for the data layer: synthetic SMILES, no OGB, no
network, no GPU. Needs RDKit (scaffolds and fingerprints are the point).

    python tests/smoke.py

Ported from the retired scaffoldgen.{metrics,runner,baselines} to the root
harness. Two notes on how that changed the test:

  * Metrics now come from harness.compute_metrics, so this no longer checks a
    second metrics implementation -- there isn't one. It checks that the data
    layer's output feeds the harness cleanly.
  * The dataset is called "bace" even though the molecules are synthetic,
    because harness._check_names only accepts the three real dataset names.
    The old test used "fake", which the harness rejects. Nothing here touches
    real BACE data: everything lives in a temp directory and D.load_dataset
    is monkeypatched.
"""
import json
import os
import random
import sys
import tempfile
import threading

tmp = tempfile.mkdtemp()
# One variable drives the rest: scaffoldgen derives <root>/data and
# <root>/data/splits from it, and the harness puts results/ and predictions/
# beside them. Set it BEFORE importing either module.
os.environ["CS553_PROJECT"] = tmp
os.environ.pop("SCAFFOLDGEN_DATA", None)
os.environ.pop("SCAFFOLDGEN_SPLITS", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

import harness
from scaffoldgen import data as D
from scaffoldgen import familiarity as F

DS = "bace"          # a name the harness accepts; the molecules are synthetic
failures = []


def check(label, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + label + (f"   {detail}" if detail and not cond else ""))
    if not cond:
        failures.append(label)


def section(title):
    print(f"\n--- {title} ---")


print(f"project root: {tmp}")
D.configure(verbose=True)

# --------------------------------------------------------------------------
section("synthetic dataset")
# Pairs of ring systems joined by a short linker, each with several side
# chains. That gives many molecules per scaffold family, which is what makes a
# scaffold split behave differently from a random one.
rings = ["c1ccccc1", "c1ccncc1", "C1CCCCC1", "c1ccc2ccccc2c1", "c1cc[nH]c1",
         "C1CCNCC1", "c1ccsc1", "c1ccoc1", "C1CCOCC1", "c1cnc2ccccc2n1"]
linkers = ["", "-", "C"]
cores = []
for i, a in enumerate(rings):
    for j, b in enumerate(rings):
        if j <= i:
            continue
        for lk in linkers:
            cores.append(f"{a}-{b}" if lk == "-" else f"{a}{lk}{b}")
cores = cores[:60]
tails = ["C", "CC", "CCC", "CO", "CN", "CCO", "CF", "CCl"]
rows = []
rng = random.Random(0)
for ci, c in enumerate(cores):
    for ti, t in enumerate(tails):
        # The label depends on the side chain as well as the core, so actives
        # are spread across scaffold families. Keying it to the core alone
        # (as this test used to) lets a scaffold split put every active on one
        # side: the test set then has no positives, ROC-AUC is nan, and the
        # end-to-end assertions below pass while measuring nothing.
        active = (ci + 2 * ti) % 5 == 0 and rng.random() < 0.75
        rows.append((c + t, 1 if active else 0))

df_fake = (pd.DataFrame(rows, columns=["smiles", "y"])
           .drop_duplicates("smiles").reset_index(drop=True))
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
df_fake = df_fake[[Chem.MolFromSmiles(s) is not None for s in df_fake.smiles]]
df_fake = df_fake.reset_index(drop=True)

# build_splits() and fingerprint_cache() now pass keyword arguments
# (allow_download, allow_csv_fallback), so the stub has to accept them.
D.load_dataset = lambda name, **kwargs: df_fake.copy()


def _no_official(name, **kwargs):
    """build_splits() also writes scaffold_official from OGB's published split.
    That needs the real download, and these molecules are synthetic, so the
    indices would not apply anyway. build_splits catches this and prints
    'skipped', which keeps the test offline as the docstring promises."""
    raise RuntimeError("offline smoke test: no OGB official split")


D.official_split = _no_official

N = len(df_fake)
smiles = df_fake.smiles.tolist()
check(f"{N} molecules survive RDKit parsing", N > 200, f"only {N}")
check("both classes present", set(df_fake.y) == {0, 1})
print(f"      pos_rate={df_fake.y.mean():.3f}")

# --------------------------------------------------------------------------
section("dataset name helpers")
check("short_name accepts the harness spelling", D.short_name("ogbg-molhiv") == "molhiv")
check("harness_name round-trips", D.harness_name("molhiv") == "ogbg-molhiv")
check("bace is spelled the same either way",
      D.short_name("bace") == D.harness_name("bace") == "bace")
try:
    D.short_name("nope")
    check("an unknown name raises", False)
except ValueError:
    check("an unknown name raises", True)

# --------------------------------------------------------------------------
section("scaffolds")
groups = D.scaffold_groups(smiles)
check("several scaffold families found", len(groups) >= 4, f"{len(groups)}")
check("every molecule is in exactly one group",
      sum(len(v) for v in groups.values()) == N)
print(f"      {len(groups)} groups, largest holds {max(len(v) for v in groups.values())}")

# Acyclic and unparseable molecules must not share a group: they have nothing
# in common, and lumping them together builds one huge false family.
mixed = ["CCO", "CCCC", "c1ccccc1C", "c1ccccc1CC", "not_a_molecule(("]
g2 = D.scaffold_groups(mixed)
acyclic_keys = [k for k in g2 if k.startswith("__acyclic_")]
bad_keys = [k for k in g2 if k.startswith("__unparseable_")]
check("each acyclic molecule gets its own group", len(acyclic_keys) == 2)
check("the unparseable molecule is kept apart", len(bad_keys) == 1)
check("the two benzenes still share one scaffold group",
      any(len(v) == 2 for k, v in g2.items() if not k.startswith("__")))
check("count_acyclic ignores unparseable SMILES", D.count_acyclic(mixed) == 2)

# --------------------------------------------------------------------------
section("splits")
D.build_splits(DS, seeds=(0, 1), overwrite=True)
for split in ("random", "scaffold"):
    for seed in (0, 1):
        # n=N makes load_split validate range, overlap and n_total.
        sp = D.load_split(DS, split, seed, n=N)
        total = len(sp.train) + len(sp.valid) + len(sp.test)
        check(f"{split} seed{seed}: covers all {N} molecules", total == N, f"{total}")
        check(f"{split} seed{seed}: no train/test overlap",
              not (set(sp.train) & set(sp.test)))
        check(f"{split} seed{seed}: validation set is non-empty", len(sp.valid) > 0)

sp_s = D.load_split(DS, "scaffold", 0, n=N)
sp_r = D.load_split(DS, "random", 0, n=N)
# Acyclic molecules share the empty scaffold string and are deliberately on
# both sides, so exclude "" before calling anything a leak.
tr_sc = {D.murcko_scaffold(smiles[i]) for i in sp_s.train} - {""}
te_sc = {D.murcko_scaffold(smiles[i]) for i in sp_s.test} - {""}
check("scaffold split shares no scaffold train/test", not (tr_sc & te_sc),
      f"shared: {sorted(tr_sc & te_sc)[:3]}")
tr_r = {D.murcko_scaffold(smiles[i]) for i in sp_r.train} - {""}
te_r = {D.murcko_scaffold(smiles[i]) for i in sp_r.test} - {""}
check("random split DOES share scaffolds (the contrast under test)",
      len(tr_r & te_r) > 0)
print(f"      random split shares {len(tr_r & te_r)} scaffolds, scaffold split {len(tr_sc & te_sc)}")

check("different seeds give different scaffold splits",
      D.load_split(DS, "scaffold", 1, n=N).test != sp_s.test)

# a hand-broken split file must be rejected, not silently used
bad = {"train": list(range(N - 2)), "valid": [N - 2], "test": [N - 1],
       "meta": {"dataset": DS, "split": "scaffold", "seed": 0, "n_total": N + 5}}
with open(os.path.join(D.SPLIT_DIR, f"{DS}_scaffold_seed9.json"), "w") as fh:
    json.dump(bad, fh)
try:
    D.load_split(DS, "scaffold", 9, n=N)
    check("a split file with the wrong n_total is rejected", False)
except ValueError:
    check("a split file with the wrong n_total is rejected", True)

# --------------------------------------------------------------------------
section("fingerprints and similarity")
fp = D.fingerprint_cache(DS)
check("fingerprint cache has the right shape", fp.shape == (N, 2048), str(fp.shape))
check("the cache landed in the shared layout",
      "fingerprints" in D.fingerprint_path(DS))
mtime = os.path.getmtime(D.fingerprint_path(DS))
fp2 = D.fingerprint_cache(DS)
check("a second call reuses the cache instead of recomputing",
      os.path.getmtime(D.fingerprint_path(DS)) == mtime and np.array_equal(fp, fp2))

sim_s, bins_s = D.test_familiarity(DS, "scaffold", 0)
sim_r, bins_r = D.test_familiarity(DS, "random", 0)
check("similarity stays in [0, 1]",
      float(sim_s.min()) >= 0 and float(sim_r.max()) <= 1.0)
check("the random split looks MORE familiar than the scaffold split",
      sim_r.mean() > sim_s.mean(),
      f"random={sim_r.mean():.3f} scaffold={sim_s.mean():.3f}")
print(f"      mean NN similarity: random={sim_r.mean():.3f} scaffold={sim_s.mean():.3f} "
      f"(drop {sim_r.mean() - sim_s.mean():.3f})")
check("one bin index per test molecule", len(bins_s) == len(sp_s.test))

q_idx, q_edges = D.familiarity_bins_quantile(sim_s, 3)
check("quantile binning returns edges to report", len(q_edges) >= 2)

# --------------------------------------------------------------------------
section("metrics come from the harness")
y = np.array([0, 0, 0, 1, 1, 0, 1, 0, 0, 1])
p = np.array([.1, .2, .05, .9, .8, .3, .6, .15, .1, .7])
m = harness.compute_metrics(y, p)
check("harness reports exactly its declared metrics", set(m) == set(harness.METRICS),
      str(set(m)))
check("a good ranking scores high", 0.9 < m["roc_auc"] <= 1.0, f"{m['roc_auc']}")
check("ece is a probability", 0 <= m["ece"] <= 1)
perfect = harness.ece(np.array([0, 0, 1, 1]), np.array([0., 0., 1., 1.]))
check("perfect confidence gives ece 0", perfect < 1e-9, f"{perfect}")
one_class = harness.compute_metrics(np.zeros(5, int), np.random.default_rng(0).random(5))
check("a single-class set gives nan AUC, not a crash",
      np.isnan(one_class["roc_auc"]))
print(f"      roc_auc={m['roc_auc']:.3f} pr_auc={m['pr_auc']:.3f} ece={m['ece']:.3f}")

# --------------------------------------------------------------------------
section("random forest end to end through the harness")
from sklearn.ensemble import RandomForestClassifier

y_all = df_fake.y.to_numpy()


def make_rf(split):
    def train_predict(seed):
        sp = D.load_split(DS, split, seed, n=N)
        clf = RandomForestClassifier(n_estimators=60, random_state=seed, n_jobs=1)
        clf.fit(fp[sp.train], y_all[sp.train])
        prob = clf.predict_proba(fp[sp.test])[:, 1]
        # test_idx is what ties a prediction row back to a molecule, and the
        # familiarity analysis refuses a file without it.
        return {"y_true": y_all[sp.test], "y_prob": prob, "test_idx": np.array(sp.test)}
    return train_predict


for split in ("random", "scaffold"):
    harness.run_seeds("rf", make_rf(split), dataset=DS, split=split,
                      seeds=(0, 1), verbose=False)

res = harness.load_results()
check("results logged for both splits", set(res["split"]) == {"random", "scaffold"})
check("two seeds per split",
      res[res["metric"] == "roc_auc"].groupby("split")["seed"].nunique().eq(2).all())
check("one results file per model, named for the model",
      (harness.RESULTS_DIR / "rf.csv").exists())
for split in ("random", "scaffold"):
    # F._read_predictions normalises the two shapes harness.load_predictions
    # can return (an open NpzFile on older harness.py, a dict of copied arrays
    # on newer) and closes the handle either way.
    z = F._read_predictions("rf", DS, split, 0)
    check(f"{split}: prediction file carries test_idx", "test_idx" in z)
    check(f"{split}: test_idx matches the split file",
          list(z["test_idx"]) == list(D.load_split(DS, split, 0).test))

gap = harness.scaffold_gap("roc_auc")
check("scaffold_gap builds a gap column", "gap" in gap.columns)
# Guards against a degenerate fixture: if the scaffold test set has no actives
# its AUC is nan, and every assertion above would pass while measuring nothing.
auc = res[(res["metric"] == "roc_auc") & (res["split"] == "scaffold")]["value"]
check("the scaffold split produced a real AUC, not nan",
      len(auc) > 0 and not auc.isna().any(),
      "scaffold test set probably has no actives")
check("both splits have actives in the test set",
      all(df_fake.y.to_numpy()[D.load_split(DS, s, 0).test].sum() > 0
          for s in ("random", "scaffold")))
print(gap.to_string(index=False))

# --------------------------------------------------------------------------
section("familiarity analysis")
binned, sim, bins, edges = F.analyze("rf", DS, "scaffold", 0)
check("every familiarity bin is reported", set(binned) == set(D.FAMILIARITY_LABELS))
check("bin counts sum to the test set",
      sum(v["n"] for v in binned.values()) == len(sp_s.test))
check("edges is None for fixed binning", edges is None)

df_all = F.analyze_all(DS, "scaffold", 0)
check("analyze_all finds the logged model", "rf" in set(df_all["model"]))

ana = F.load_analysis()
check("familiarity rows go to analysis/, not results/", len(ana) > 0)
check("harness.load_results ignores the familiarity table",
      "familiarity" not in set(harness.load_results()["model"]))
check("the familiarity file sits in analysis/",
      (harness.ROOT / "analysis" / "familiarity.csv").exists())
check("report table pivots per bin", len(F.table("roc_auc", "fixed")) > 0)

summary = F.similarity_summary(DS, 0)
check("similarity_summary reports the random-vs-scaffold drop", "drop" in summary)
check("the drop is positive, i.e. the scaffold split is harder",
      summary["drop"] > 0, f"drop={summary.get('drop')}")
print(f"      drop={summary['drop']}  "
      f"random={summary['random']['mean_nn_sim']:.3f}  "
      f"scaffold={summary['scaffold']['mean_nn_sim']:.3f}")

# --------------------------------------------------------------------------
section("concurrent logging")
# KNOWN ISSUE in harness.log_results, not in the data layer: it does an
# unguarded read-modify-write of results/<model>.csv with no lock, so parallel
# writes to the SAME model file lose rows. The retired runner.log_metrics held
# a lock, which is why the old version of this test asserted a row count.
# Asserted here only that nothing is CORRUPTED; row loss is reported so that
# it shows up if anyone starts running seeds in parallel.
def hammer(i):
    harness.log_results("concurrent", DS, "random", i, {"roc_auc": 0.5 + i / 100})


threads = [threading.Thread(target=hammer, args=(i,)) for i in range(3)]
[t.start() for t in threads]
[t.join() for t in threads]
csv = pd.read_csv(harness.RESULTS_DIR / "concurrent.csv")
check("no malformed rows under concurrent writes",
      int(csv.isnull().all(axis=1).sum()) == 0)
check("the file is still valid CSV with the expected columns",
      {"model", "dataset", "split", "seed", "metric", "value"}.issubset(csv.columns))
if len(csv) < 3:
    print(f"      NOTE: {len(csv)} of 3 rows survived -- harness.log_results has "
          f"no lock. Harmless while seeds run sequentially; tell Ani before "
          f"anyone parallelises run_seeds.")
else:
    print(f"      {len(csv)}/3 rows survived (a lock may have been added since)")

# --------------------------------------------------------------------------
section("readers never download into the shared folder")
try:
    # _load_ogb directly, since load_dataset is stubbed out above.
    D._load_ogb("bbbp", allow_download=False)
    check("a missing mapping file raises instead of downloading", False)
except FileNotFoundError as exc:
    check("a missing mapping file raises instead of downloading",
          "Not downloading" in str(exc))

# --------------------------------------------------------------------------
print()
if failures:
    print(f"{len(failures)} CHECK(S) FAILED:")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("ALL SMOKE TESTS PASSED")
