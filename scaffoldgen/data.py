# Ana Baramashvili
"""
Data layer: loading, scaffolds, splits, fingerprints, similarity bins.
Owner: Ana B.

Everything downstream (RF, FFN, D-MPNN, GIN, ChemBERTa) consumes
split index files written by this module, so every model sees
exactly the same train/valid/test molecules.

Key invariant
-------------
For ogbg-molhiv, the row order of the dataframe returned by
load_dataset() is IDENTICAL to the order of the PyG dataset from
    PygGraphPropPredDataset('ogbg-molhiv')
because we read SMILES from OGB's own mapping file. So an index in a
split file can be used directly to index the PyG dataset (graph
models) or the dataframe (fingerprint / SMILES models).
"""

from __future__ import annotations

import gzip
import json
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Where the shared data lives. The defaults follow CS553_PROJECT, the same
# environment variable harness.py uses, so on Colab the Drive folder is picked
# up with no extra configuration:
#
#     <CS553_PROJECT>/data/           SCAFFOLDGEN_DATA
#     <CS553_PROJECT>/data/splits/    SCAFFOLDGEN_SPLITS
#
# The old hard-coded /home/jovyan paths were from the JupyterHub this module
# was first written on; they exist nowhere the team actually runs.
PROJECT_ROOT = os.environ.get(
    "CS553_PROJECT",
    os.path.join(os.path.expanduser("~"), "CS553_Project"),
)
DATA_ROOT = os.environ.get("SCAFFOLDGEN_DATA", os.path.join(PROJECT_ROOT, "data"))
SPLIT_DIR = os.environ.get("SCAFFOLDGEN_SPLITS", os.path.join(DATA_ROOT, "splits"))


def configure(verbose: bool = False) -> dict[str, str]:
    """Re-read the environment and return the paths now in effect.

    These are module constants, read once at import. In a notebook that is a
    trap: if anything imports scaffoldgen.data before CS553_PROJECT is set --
    another cell, or a module that imports it at the top -- the constants keep
    the old values no matter what you set afterwards, and every later path is
    silently wrong. Call this after changing the environment.
    """
    global PROJECT_ROOT, DATA_ROOT, SPLIT_DIR
    PROJECT_ROOT = os.environ.get(
        "CS553_PROJECT", os.path.join(os.path.expanduser("~"), "CS553_Project"))
    DATA_ROOT = os.environ.get("SCAFFOLDGEN_DATA",
                               os.path.join(PROJECT_ROOT, "data"))
    SPLIT_DIR = os.environ.get("SCAFFOLDGEN_SPLITS",
                               os.path.join(DATA_ROOT, "splits"))
    paths = {"project": PROJECT_ROOT, "data": DATA_ROOT, "splits": SPLIT_DIR}
    if verbose:
        for k, v in paths.items():
            mark = "ok     " if os.path.isdir(v) else "MISSING"
            print(f"[data] {mark} {k:8s} {v}")
    return paths

# All three datasets come through OGB. OGB adopts the MoleculeNet datasets and
# republishes them with unified splits and graph features, so these ARE the
# MoleculeNet datasets the proposal cites -- just packaged consistently.
#
# Why not the raw MoleculeNet CSVs: going through OGB gives us (a) molecule
# counts that match the published figures exactly (1,513 / 2,039), (b) the PyG
# graph version of all three datasets, not just MolHIV, so Nino and Nata can
# run BACE and BBBP too, and (c) row order that matches those graphs, which is
# what lets one split file serve every model. A CSV read with unparseable rows
# dropped would silently break that alignment.
OGB_NAMES = {
    "molhiv": "ogbg-molhiv",
    "bace": "ogbg-molbace",
    "bbbp": "ogbg-molbbbp",
}

# Fallback only, if the cluster cannot reach the OGB servers. These give
# slightly different molecule counts, and the row order will NOT match the PyG
# graphs -- see load_dataset().
MOLNET_URLS = {
    "bace": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/bace.csv",
    "bbbp": "https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/BBBP.csv",
}
# (smiles column, label column) per MoleculeNet dataset
MOLNET_COLS = {
    "bace": ("mol", "Class"),
    "bbbp": ("smiles", "p_np"),
}

DATASETS = ("molhiv", "bace", "bbbp")

# The harness spells MolHIV differently from this package ("ogbg-molhiv" vs
# "molhiv"); the other two names agree. Several modules were each keeping a
# private copy of this mapping, which is how the two spellings drift apart.
# This is the one copy -- import it instead of writing another dict.
HARNESS_NAMES = {"molhiv": "ogbg-molhiv", "bace": "bace", "bbbp": "bbbp"}
_SHORT_NAMES = {v: k for k, v in HARNESS_NAMES.items()}


def short_name(name: str) -> str:
    """Accept either spelling, return this package's ('molhiv', 'bace', 'bbbp')."""
    if name in DATASETS:
        return name
    if name in _SHORT_NAMES:
        return _SHORT_NAMES[name]
    raise ValueError(
        f"unknown dataset {name!r}; expected one of {DATASETS} "
        f"or {tuple(HARNESS_NAMES.values())}")


def harness_name(name: str) -> str:
    """Accept either spelling, return the harness's ('ogbg-molhiv', ...)."""
    return HARNESS_NAMES[short_name(name)]


# --------------------------------------------------------------------------
# where the files are
# --------------------------------------------------------------------------
# Two layouts exist and both have to keep working.
#
#   shared  <data>/mapping/<ds>/mol.csv.gz         what is actually in Drive,
#           <data>/fingerprints/<ds>_r2_b2048.npy  and what fp_baselines.py,
#           <data>/splits/...                      dmpnn_sg.py and ChemBERTa read
#
#   ogb     <data>/ogbg_mol<ds>/mapping/mol.csv.gz  what the OGB downloader
#           <data>/fp/<ds>_r2_b2048.npy             creates, and what this
#                                                   module used to assume
#
# The shared layout is preferred on read; the OGB one is the fallback and is
# still where a fresh download lands. Reading only the OGB layout was a real
# bug, not a cosmetic one: against Drive the mapping file looked missing, so
# _download_ogb() ran and re-downloaded OGB into the shared folder.
def mapping_path(dataset: str) -> str:
    """The labels/SMILES CSV for one dataset, in whichever layout exists."""
    short = short_name(dataset)
    shared = os.path.join(DATA_ROOT, "mapping", short, "mol.csv.gz")
    if os.path.exists(shared):
        return shared
    return os.path.join(DATA_ROOT, OGB_NAMES[short].replace("-", "_"),
                        "mapping", "mol.csv.gz")


def file_stem(dataset: str) -> str:
    """The name this dataset's files are written under.

    Normalises the two spellings of MolHIV, but passes anything else through
    unchanged instead of raising. split_path() has always been permissive like
    this, and tests and bootstrapping work use names such as 'nci' or 'fake';
    a strict short_name() here would reject them while splits still worked.
    """
    if dataset in DATASETS:
        return dataset
    return _SHORT_NAMES.get(dataset, dataset)


def fingerprint_path(dataset: str, radius: int = 2, n_bits: int = 2048) -> str:
    """The fingerprint cache for one dataset, in whichever layout exists."""
    short = file_stem(dataset)
    fname = f"{short}_r{radius}_b{n_bits}.npy"
    shared = os.path.join(DATA_ROOT, "fingerprints", fname)
    if os.path.exists(shared):
        return shared
    legacy = os.path.join(DATA_ROOT, "fp", fname)
    if os.path.exists(legacy):
        return legacy
    return shared   # nothing cached yet: write into the shared layout


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------
def load_dataset(name: str, allow_csv_fallback: bool = False,
                 allow_download: bool = False) -> pd.DataFrame:
    """Return a dataframe with columns: smiles, y (int 0/1).

    name in {"molhiv", "bace", "bbbp"} (the harness spellings work too). Row
    order matches the PyG graph dataset of the same name, so one split file
    serves every model.

    allow_csv_fallback defaults to False, and should stay that way.
    ---------------------------------------------------------------
    It used to default to True. With it on, an unreachable OGB makes BACE and
    BBBP fall back to the MoleculeNet CSVs, which drop unparseable SMILES --
    a different row count in a different order. The shared split files are
    keyed to OGB row order, so every index would then select the wrong
    molecule, and the only sign of it is a printed warning in the middle of a
    training log. Plausible numbers that mean nothing are worse than a
    traceback, so this now fails loudly instead.

    The fallback was written before the split files existed, when getting any
    data at all was the point. It is kept for that case only -- bootstrapping
    a new dataset that has no split file yet -- and has to be asked for by
    name.

    allow_download defaults to False for the same reason.
    ----------------------------------------------------
    A missing mapping file used to mean "download OGB into DATA_ROOT". But
    DATA_ROOT is now the shared Drive folder, so a reader whose path was
    slightly wrong would silently write a fresh copy of OGB into everyone's
    Drive and then read from it -- which is how two people end up with
    different molecule orders. Only setup code downloads: build_splits()
    passes allow_download=True. Readers get an error telling them to fix the
    path.
    """
    # Accept the harness spelling too, so a caller holding "ogbg-molhiv" does
    # not have to translate before calling in.
    name = short_name(name.lower())
    try:
        return _load_ogb(name, allow_download=allow_download)
    except Exception as exc:
        # Only a missing/unreachable file is a "fix your path" problem, and
        # only that is worth re-wrapping. A ValueError means the file WAS
        # found and its contents are wrong (a multi-task label column, say);
        # burying that under a path message sends the reader looking in the
        # wrong place entirely.
        if not isinstance(exc, (FileNotFoundError, OSError, ImportError)):
            raise

        if name == "molhiv" or not allow_csv_fallback:
            raise RuntimeError(
                f"could not load {name} in OGB row order "
                f"({type(exc).__name__}: {exc}).\n"
                f"Expected the shared mapping file at {mapping_path(name)}. "
                f"On Colab, check that CS553_PROJECT points at the Drive "
                f"folder and that Drive is mounted.\n"
                f"The MoleculeNet CSV is NOT a substitute: it has a different "
                f"row order, so the shared split files would select the wrong "
                f"molecules. Pass allow_csv_fallback=True only when "
                f"bootstrapping a dataset that has no split file yet."
            ) from exc

        # Asked for explicitly. Still refuse if split files exist for this
        # dataset, because those were built in OGB row order and the CSV order
        # would silently disagree with them.
        existing = [s for s in ("random", "scaffold", "scaffold_official")
                    if os.path.exists(split_path(name, s, 0))]
        if existing:
            raise RuntimeError(
                f"refusing the MoleculeNet fallback for {name}: split files "
                f"already exist ({', '.join(existing)}), and they were built "
                f"in OGB row order. Loading the CSV instead would misalign "
                f"every index in them. Fix the OGB/Drive path instead -- the "
                f"underlying error was {type(exc).__name__}: {exc}"
            ) from exc

        print(f"[data] warning: OGB load of {name} failed ({type(exc).__name__}: "
              f"{exc}). Falling back to the MoleculeNet CSV. Row order will NOT "
              f"match the PyG graphs for this dataset -- tell the team.")
        return _load_molnet(name)


def _download_ogb(ogb_name: str) -> None:
    """Fetch an OGB dataset, preferring the PyG loader.

    The PyG loader also builds the graph tensors the GNNs need, so when it is
    available this one call sets up everyone's data. But it needs
    torch_geometric, and data prep blocks the whole team -- so if that import
    fails we fall back to OGB's library-agnostic loader, which needs only
    numpy and pandas and downloads the same archive. The split files can then
    be built on a machine with no deep-learning stack at all.

    Note on a confusing error: ogb/graphproppred/__init__.py wraps its PyG
    import in `try: ... except ImportError: pass`. So a broken or missing
    torch_geometric shows up as "cannot import name PygGraphPropPredDataset",
    which looks like the class does not exist. It does. Check torch_geometric.
    """
    try:
        from ogb.graphproppred import PygGraphPropPredDataset

        PygGraphPropPredDataset(ogb_name, root=DATA_ROOT)
        return
    except ImportError as exc:
        print(f"[data] PyG loader unavailable ({exc}). This usually means "
              f"torch_geometric is missing or broken, NOT that OGB changed. "
              f"Downloading with the library-agnostic loader instead; the "
              f"graph models will need torch_geometric before they can run.")

    from ogb.graphproppred import GraphPropPredDataset

    GraphPropPredDataset(ogb_name, root=DATA_ROOT)


def _load_ogb(name: str, allow_download: bool = False) -> pd.DataFrame:
    """SMILES + labels straight from the OGB download, in OGB row order."""
    ogb_name = OGB_NAMES[name]
    base = mapping_path(name)
    if not os.path.exists(base):
        if not allow_download:
            raise FileNotFoundError(
                f"no mapping file for {name} at {base}. Not downloading one: "
                f"that would write a second copy of OGB into the shared data "
                f"folder. Point SCAFFOLDGEN_DATA (or CS553_PROJECT) at the "
                f"Drive folder that already has mapping/{name}/mol.csv.gz, or "
                f"pass allow_download=True if you really are setting the data "
                f"up for the first time.")
        _download_ogb(ogb_name)
        base = mapping_path(name)
    with gzip.open(base, "rt") as fh:
        df = pd.read_csv(fh)

    # The label column is named differently per dataset (HIV_active, Class,
    # p_np), so identify it by elimination rather than hard-coding each one.
    label_cols = [c for c in df.columns if c not in ("smiles", "mol_id")]
    if len(label_cols) != 1:
        raise ValueError(
            f"{ogb_name}: expected one label column, found {label_cols}. "
            f"These loaders assume a single-task dataset.")
    out = pd.DataFrame({
        "smiles": df["smiles"].astype(str),
        "y": df[label_cols[0]].astype(int),
    })
    return out.reset_index(drop=True)


def _load_molnet(name: str) -> pd.DataFrame:
    path = os.path.join(DATA_ROOT, f"{name}.csv")
    if not os.path.exists(path):
        os.makedirs(DATA_ROOT, exist_ok=True)
        import urllib.request

        urllib.request.urlretrieve(MOLNET_URLS[name], path)
    df = pd.read_csv(path)
    smi_col, y_col = MOLNET_COLS[name]
    out = pd.DataFrame({"smiles": df[smi_col].astype(str), "y": df[y_col].astype(int)})
    # Drop molecules RDKit cannot parse; graph models would fail on them too.
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    keep = [i for i, s in enumerate(out["smiles"]) if Chem.MolFromSmiles(s) is not None]
    dropped = len(out) - len(keep)
    if dropped:
        print(f"[data] {name}: dropped {dropped} unparseable SMILES")
    return out.iloc[keep].reset_index(drop=True)


# --------------------------------------------------------------------------
# scaffolds
# --------------------------------------------------------------------------
def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Bemis-Murcko scaffold as a SMILES string.

    Returns '' both for an acyclic molecule (no ring system, so no scaffold)
    and for one RDKit cannot parse. Callers that need to tell those apart --
    grouping, counting -- should use _scaffolds() instead.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=include_chirality)
    except Exception:
        return ""


def _scaffolds(smiles_list, include_chirality: bool = False) -> list[str | None]:
    """Scaffold per molecule: a SMILES string, '' if acyclic, None if RDKit
    cannot parse it. murcko_scaffold() returns '' for the last two cases
    alike, which is fine for counting but not for grouping -- an unparseable
    molecule is not an acyclic one, and it must not join that group.

    One parse per molecule, rather than murcko_scaffold()'s two when a caller
    needs to tell the cases apart.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.Scaffolds import MurckoScaffold

    RDLogger.DisableLog("rdApp.*")
    out: list[str | None] = []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            out.append(None)
            continue
        try:
            out.append(MurckoScaffold.MurckoScaffoldSmiles(
                mol=mol, includeChirality=include_chirality))
        except Exception:
            out.append(None)
    return out


def scaffold_groups(smiles_list, acyclic_as_own_group: bool = True,
                    include_chirality: bool = False) -> dict[str, list[int]]:
    """scaffold SMILES -> list of row indices sharing it.

    A molecule with no ring system has no Bemis-Murcko scaffold, and
    MurckoScaffoldSmiles returns "" for it. Those molecules are NOT chemical
    relatives of each other -- they have nothing in common but the absence of
    a ring. Lumping them under one key makes a single enormous pseudo-family:
    on 5,000 real NCI compounds that family held 1,149 molecules, 23% of the
    set, and the splitter handed the whole thing to the validation set, which
    then contained zero actives and broke early stopping.

    So by default each acyclic molecule becomes its own group. Set
    acyclic_as_own_group=False to reproduce the DeepChem / Chemprop behaviour
    of treating them as one family.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    n_bad = 0
    for i, scaf in enumerate(_scaffolds(smiles_list, include_chirality)):
        if scaf is None:
            # Unparseable. Its own group, always: it has no scaffold to share,
            # and putting it with the acyclic molecules would claim a chemical
            # relationship that is not there.
            n_bad += 1
            groups[f"__unparseable_{i}"].append(i)
        elif scaf == "" and acyclic_as_own_group:
            groups[f"__acyclic_{i}"].append(i)
        else:
            groups[scaf].append(i)
    if n_bad:
        print(f"[data] warning: {n_bad} SMILES could not be parsed; each is "
              f"its own scaffold group. Their fingerprints are all-zero, so "
              f"they also read as maximally unfamiliar -- check them.")
    return dict(groups)


def count_acyclic(smiles_list) -> int:
    """How many molecules have no ring system. Report this alongside splits.

    Unparseable SMILES are excluded -- they used to be counted here, because
    murcko_scaffold() returns '' for them too.
    """
    return sum(1 for s in _scaffolds(smiles_list) if s == "")


# --------------------------------------------------------------------------
# splits
# --------------------------------------------------------------------------
@dataclass
class Split:
    train: list[int]
    valid: list[int]
    test: list[int]

    def as_dict(self):
        return {"train": self.train, "valid": self.valid, "test": self.test}


def random_split(n: int, seed: int, frac=(0.8, 0.1, 0.1)) -> Split:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_tr = int(frac[0] * n)
    n_va = int(frac[1] * n)
    return Split(
        train=sorted(int(i) for i in idx[:n_tr]),
        valid=sorted(int(i) for i in idx[n_tr : n_tr + n_va]),
        test=sorted(int(i) for i in idx[n_tr + n_va :]),
    )


def scaffold_split(smiles_list, seed: int | None = None, frac=(0.8, 0.1, 0.1),
                   balanced: bool = True, acyclic_as_own_group: bool = True,
                   include_chirality: bool = False) -> Split:
    """Split so that no scaffold family appears in two sets.

    balanced=True  : shuffle scaffold groups, large ones first, so different
                     seeds give different scaffold splits.
    balanced=False : deterministic -- groups sorted by size, largest first.
                     Same split for every seed.

    NOT identical to Chemprop's 'scaffold_balanced', although the group
    ordering is the same. Chemprop fills train to capacity before it starts
    valid, so the largest families all land in train. This fills whichever
    set is furthest below its target, so a large family can go to valid or
    test instead. That makes the sizes hit the target fractions much more
    closely, and it makes the test set easier -- a big familiar family on the
    test side raises the measured scaffold similarity. The measured effect is
    in scripts/verify_splits.py; `scaffold_official` (OGB's own split) is
    written alongside as the published reference point.
    """
    groups = scaffold_groups(smiles_list, acyclic_as_own_group, include_chirality)
    sets = list(groups.values())
    n = len(smiles_list)
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)

    if balanced:
        rng = np.random.default_rng(seed)
        big = [s for s in sets if len(s) > n_va / 2]
        small = [s for s in sets if len(s) <= n_va / 2]
        rng.shuffle(big)
        rng.shuffle(small)
        sets = big + small
    else:
        sets = sorted(sets, key=lambda s: (-len(s), s[0]))

    n_te = n - n_tr - n_va
    buckets = {"train": [], "valid": [], "test": []}
    targets = {"train": n_tr, "valid": n_va, "test": n_te}

    # Greedy fill-the-emptiest: assign each scaffold family to whichever set
    # is furthest below its target. A plain "train, else valid, else test"
    # cascade can leave valid empty when a dataset has few large families,
    # and an empty valid set silently disables early stopping.
    for grp in sets:
        # relative deficit, so the small valid/test targets are not starved
        # by train's much larger one
        rel = {k: (targets[k] - len(buckets[k])) / max(1, targets[k]) for k in buckets}
        pick = max(rel, key=lambda k: (rel[k], k == "train"))
        buckets[pick] += grp

    for part in ("valid", "test"):
        if not buckets[part]:
            raise RuntimeError(
                f"scaffold split produced an empty {part} set -- too few "
                f"scaffold families for these fractions. Lower the {part} "
                f"fraction or check the SMILES column.")
    return Split(sorted(buckets["train"]), sorted(buckets["valid"]),
                 sorted(buckets["test"]))


def official_split(name: str, allow_download: bool = False) -> Split:
    """OGB's own scaffold split for this dataset.

    All three datasets have one, so each gets a published reference point to
    check our own splitting code against. OGB uses the most challenging
    version of the scaffold split, where test molecules are maximally diverse,
    so expect it to be at least as hard as ours.

    Setup only. This reads OGB's raw split CSVs, which exist in the OGB
    download layout and not in the shared Drive one, so like load_dataset it
    refuses to download unless asked. Nothing downstream needs this function:
    build_splits() calls it once and writes the result as an ordinary
    <ds>_scaffold_official_seed0.json, which readers then load through
    load_split() like any other split.
    """
    # Read OGB's split files directly instead of building the dataset object.
    # Building it torch.load()s OGB's processed graph file, which fails on
    # PyTorch >= 2.6 ("Weights only load failed"). The split itself is three
    # plain CSVs of row indices -- exactly what ds.get_idx_split() reads -- so
    # no torch.load and no weights_only=False is needed.
    ogb_name = OGB_NAMES[name]
    split_dir = os.path.join(DATA_ROOT, ogb_name.replace("-", "_"), "split", "scaffold")
    if not os.path.exists(os.path.join(split_dir, "train.csv.gz")):
        if not allow_download:
            raise FileNotFoundError(
                f"no OGB split files for {name} at {split_dir}. Not "
                f"downloading them into the shared data folder. If you want "
                f"the official split, load it from the split file "
                f"build_splits() already wrote: "
                f"load_split({name!r}, 'scaffold_official', 0).")
        _download_ogb(ogb_name)
    s = {
        part: pd.read_csv(os.path.join(split_dir, f"{part}.csv.gz"),
                          compression="gzip", header=None).values.T[0]
        for part in ("train", "valid", "test")
    }
    return Split(
        train=[int(i) for i in s["train"]],
        valid=[int(i) for i in s["valid"]],
        test=[int(i) for i in s["test"]],
    )


def split_path(dataset: str, split: str, seed: int) -> str:
    return os.path.join(SPLIT_DIR, f"{dataset}_{split}_seed{seed}.json")


def build_splits(dataset: str, seeds=(0, 1, 2), overwrite: bool = False) -> None:
    """Write split files for one dataset: random + scaffold, one per seed.

    Each dataset also gets 'scaffold_official' (seed 0 only), which is OGB's
    own published split -- a fixed reference to check our splitter against.
    """
    os.makedirs(SPLIT_DIR, exist_ok=True)
    # This is the setup path, so it is the one place allowed to download.
    df = load_dataset(dataset, allow_download=True)
    n = len(df)
    smiles = df["smiles"].tolist()

    for seed in seeds:
        for split_name, fn in (
            ("random", lambda: random_split(n, seed)),
            ("scaffold", lambda: scaffold_split(smiles, seed=seed, balanced=True)),
        ):
            p = split_path(dataset, split_name, seed)
            if os.path.exists(p) and not overwrite:
                continue
            sp = fn()
            _write_split(p, sp, dataset, split_name, seed, df)

    p = split_path(dataset, "scaffold_official", 0)
    if overwrite or not os.path.exists(p):
        try:
            _write_split(p, official_split(dataset, allow_download=True),
                         dataset, "scaffold_official", 0, df)
        except Exception as exc:  # OGB not installed / download failed
            print(f"[data] skipped official split for {dataset}: {exc}")


def _write_split(path, sp: Split, dataset, split_name, seed, df):
    rec = sp.as_dict()
    n = len(df)
    sizes = {k: len(v) for k, v in sp.as_dict().items()}
    rec["meta"] = {
        "dataset": dataset,
        "split": split_name,
        "seed": seed,
        "n_total": int(n),
        "sizes": sizes,
        "pos_rate": {
            k: round(float(df["y"].iloc[v].mean()), 5) if len(v) else None
            for k, v in sp.as_dict().items()
        },
    }
    with open(path, "w") as fh:
        json.dump(rec, fh)
    m = rec["meta"]
    print(f"[data] wrote {os.path.basename(path)}  sizes={sizes}  pos_rate={m['pos_rate']}")

    # A scaffold split cannot hit the target fractions exactly -- families are
    # indivisible. But a big miss means one family dominated, which is worth
    # knowing before anyone trains on it.
    for name, target in (("valid", 0.1 * n), ("test", 0.1 * n)):
        got = sizes[name]
        if target > 0 and abs(got - target) / target > 0.5:
            print(f"[data]   warning: {name} set is {got}, target was about "
                  f"{int(target)} -- one scaffold family may dominate")
    for part in ("valid", "test"):
        rate = m["pos_rate"][part]
        if rate is None:
            print(f"[data]   warning: {part} set is EMPTY")
        elif rate == 0:
            print(f"[data]   warning: {part} set has no actives, so ROC-AUC "
                  f"and PR-AUC are undefined on it")


def load_split(dataset: str, split: str, seed: int, n: int | None = None) -> Split:
    """Read a split file. Everyone must use this -- never re-split locally.

    Pass n=len(dataframe) to have the indices checked against the data you are
    about to index: in range, no overlap between the three sets, and the same
    n_total the split was built from. Those are the failures that do not
    announce themselves -- an off-by-one dataset gives slightly wrong numbers
    for every model rather than an error. Ani and Ana M. each wrote this check
    into their own loader; this is the shared one.
    """
    p = split_path(dataset, split, seed)
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"{p} missing. Run: python -m scaffoldgen.data --dataset {dataset}"
        )
    with open(p) as fh:
        rec = json.load(fh)
    sp = Split(rec["train"], rec["valid"], rec["test"])

    parts = sp.as_dict()
    seen = sum(len(v) for v in parts.values())
    n_total = rec.get("meta", {}).get("n_total")

    # A repeated index is worth its own check, because counting cannot find it.
    # train=[0,1,1,2] inflates the total and gets caught below, but
    # train=[0,1,1] with test=[3] on a 4-molecule dataset adds up correctly:
    # molecule 1 is evaluated twice and molecule 2 never. No count, and no
    # pairwise overlap test, notices that.
    everything = parts["train"] + parts["valid"] + parts["test"]
    if len(set(everything)) != len(everything):
        from collections import Counter

        repeats = [i for i, c in Counter(everything).items() if c > 1]
        raise ValueError(
            f"{os.path.basename(p)}: {len(repeats)} index/indices appear more "
            f"than once across train/valid/test (e.g. {sorted(repeats)[:5]}). "
            f"Those molecules would be evaluated twice and others not at all.")

    if n_total is not None and seen != int(n_total):
        raise ValueError(
            f"{os.path.basename(p)}: the three sets hold {seen} molecules but "
            f"meta says the dataset has {n_total}. The file is incomplete or "
            f"was hand-edited -- rebuild it.")
    if n is None:
        return sp

    if n_total is not None and int(n_total) != int(n):
        raise ValueError(
            f"{os.path.basename(p)}: built for {n_total} molecules, but you "
            f"loaded {n}. The split file and the dataset are different "
            f"versions -- every index would point at the wrong molecule.")
    if seen != int(n):
        raise ValueError(
            f"{os.path.basename(p)}: covers {seen} of {n} molecules.")
    for name, idx in parts.items():
        if not idx:
            continue
        if min(idx) < 0 or max(idx) >= n:
            raise ValueError(
                f"{os.path.basename(p)}: {name} has indices outside 0..{n - 1}.")
    # Every molecule exactly once: the counts can match while the membership
    # does not, so check the set itself rather than its size.
    missing = set(range(int(n))) - set(everything)
    if missing:
        raise ValueError(
            f"{os.path.basename(p)}: {len(missing)} molecule(s) appear in no "
            f"set (e.g. {sorted(missing)[:5]}), so they would never be "
            f"trained on or evaluated.")
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        shared = set(parts[a]) & set(parts[b])
        if shared:
            raise ValueError(
                f"{os.path.basename(p)}: {a} and {b} share {len(shared)} "
                f"molecules -- that is a train/test leak.")
    return sp


# --------------------------------------------------------------------------
# fingerprints + similarity
# --------------------------------------------------------------------------
def morgan_fingerprints(smiles_list, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """(n_molecules, n_bits) uint8 array. Unparseable SMILES -> all zeros."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    out = np.zeros((len(smiles_list), n_bits), dtype=np.uint8)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fp = gen.GetFingerprintAsNumPy(mol)
        out[i] = fp.astype(np.uint8)
    return out


def fingerprint_cache(dataset: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Fingerprints for a whole dataset, cached to disk.

    The cache is keyed by (dataset, radius, n_bits) only, so a stale file from
    a dataset that has since changed length would silently misalign every
    index in a split file. Check the row count instead of trusting the name.
    """
    path = fingerprint_path(dataset, radius, n_bits)
    if os.path.exists(path):
        fp = np.load(path)
        if fp.ndim != 2 or fp.shape[1] != n_bits:
            raise ValueError(
                f"{path}: cached fingerprints have shape {fp.shape}, expected "
                f"(n_molecules, {n_bits}). Delete the file and rebuild it.")
        # Width alone is not enough: a cache built from an older copy of the
        # dataset has the right shape and the wrong length, and then every
        # index in a split file points at a different molecule. Nothing else
        # would notice unless a split file happened to be loaded too.
        n_rows = len(load_dataset(dataset))
        if fp.shape[0] != n_rows:
            raise ValueError(
                f"{path}: cache has {fp.shape[0]} rows but {dataset} has "
                f"{n_rows} molecules. The cache is stale -- delete it and let "
                f"it rebuild, or you will score the wrong molecules.")
        return fp
    fp = morgan_fingerprints(load_dataset(dataset)["smiles"].tolist(), radius, n_bits)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, fp)
    return fp


def usable_fingerprints(fp: np.ndarray) -> np.ndarray:
    """Boolean mask: True where a molecule has a real fingerprint.

    morgan_fingerprints() leaves an all-zero row for any SMILES RDKit cannot
    parse. Tanimoto against an all-zero vector is exactly 0.0, so those rows
    come out as the LEAST familiar molecules in the set -- not because they are
    unusual chemistry, but because there is no chemistry to compare. MolHIV
    has seven of them, and on two of the three seeds they land in the test set
    and sit in the low-familiarity bin, which holds only three actives.

    They must stay in the dataset and in the splits, because every split file
    and every saved test_idx is a row number into the full table. Drop them
    from the familiarity analysis only, and say how many you dropped.
    """
    fp = np.asarray(fp)
    return fp.sum(axis=1) > 0


def tanimoto_max_similarity(query_fp: np.ndarray, ref_fp: np.ndarray,
                            block: int = 512) -> np.ndarray:
    """For each query molecule, its Tanimoto similarity to the NEAREST
    reference molecule. Used to measure how familiar a test molecule is.

    Returns array of shape (n_query,) in [0, 1].
    """
    q = np.atleast_2d(query_fp).astype(np.float32)
    r = np.atleast_2d(ref_fp).astype(np.float32)
    if len(r) == 0:
        raise ValueError(
            "no reference molecules: the train side of this split is empty, "
            "so there is nothing to measure familiarity against.")
    if r.shape[1] != q.shape[1]:
        raise ValueError(
            f"fingerprint widths differ: query has {q.shape[1]} bits, "
            f"reference has {r.shape[1]}.")
    if len(q) == 0:
        return np.zeros(0, dtype=np.float32)
    r_sum = r.sum(axis=1)
    out = np.zeros(len(q), dtype=np.float32)
    for start in range(0, len(q), block):
        qb = q[start : start + block]
        inter = qb @ r.T                                  # |A & B|
        union = qb.sum(axis=1)[:, None] + r_sum[None, :] - inter
        with np.errstate(divide="ignore", invalid="ignore"):
            sim = np.where(union > 0, inter / union, 0.0)
        out[start : start + block] = sim.max(axis=1)
    return out


FAMILIARITY_EDGES = (0.0, 0.3, 0.5, 1.01)   # low / medium / high
FAMILIARITY_LABELS = ("low", "medium", "high")


def familiarity_bins(sim: np.ndarray, edges=FAMILIARITY_EDGES) -> np.ndarray:
    """Bin index (0..len(edges)-2) for each similarity value."""
    return np.clip(np.digitize(sim, np.asarray(edges[1:-1]), right=False), 0, len(edges) - 2)


def familiarity_bins_quantile(sim: np.ndarray, n_bins: int = 3):
    """Equal-COUNT bins instead of fixed similarity cutoffs.

    Prefer this on MolHIV: with 3.5% positives, a fixed-cutoff bin can end up
    with too few actives to compute an AUC at all. Returns (bin_idx, edges) --
    report the edges in the write-up, since they are dataset-specific.
    """
    edges = np.quantile(sim, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    idx = np.clip(np.digitize(sim, edges[1:-1], right=False), 0, len(edges) - 2)
    return idx, edges


def test_familiarity(dataset: str, split: str, seed: int,
                     radius: int = 2, n_bits: int = 2048,
                     binning: str = "fixed", n_bins: int = 3):
    """Nearest-neighbour similarity of every TEST molecule to the TRAIN set.

    binning='fixed'    -> FAMILIARITY_EDGES cutoffs (comparable across splits)
    binning='quantile' -> equal-count bins (guarantees usable bin sizes)

    Returns (sim, bin_idx) aligned with load_split(...).test.
    """
    fp = fingerprint_cache(dataset, radius, n_bits)
    # The fingerprint row count is the dataset length, so the split file can be
    # checked against it for free -- an index past the end would otherwise
    # raise here as a bare IndexError, or worse, silently wrap.
    sp = load_split(dataset, split, seed, n=len(fp))
    sim = tanimoto_max_similarity(fp[sp.test], fp[sp.train])
    if binning == "quantile":
        return sim, familiarity_bins_quantile(sim, n_bins)[0]
    return sim, familiarity_bins(sim)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def _main():
    import argparse

    ap = argparse.ArgumentParser(description="Build shared split files.")
    ap.add_argument("--dataset", default="all", choices=("all",) + DATASETS)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--report", action="store_true",
                    help="print scaffold overlap + familiarity summary")
    args = ap.parse_args()

    seeds = tuple(int(s) for s in args.seeds.split(","))
    names = DATASETS if args.dataset == "all" else (args.dataset,)
    for name in names:
        print(f"\n=== {name} ===")
        build_splits(name, seeds=seeds, overwrite=args.overwrite)
        if args.report:
            _report(name, seeds[0])


def _report(dataset: str, seed: int):
    df = load_dataset(dataset)
    smiles = df["smiles"].tolist()
    groups = scaffold_groups(smiles)
    print(f"[report] {len(df)} molecules, {len(groups)} scaffolds, "
          f"pos_rate={df['y'].mean():.4f}")
    for split in ("random", "scaffold"):
        sp = load_split(dataset, split, seed)
        # Count ring-bearing scaffolds only. Acyclic molecules share the
        # empty scaffold string and are deliberately on both sides of a
        # scaffold split, so counting "" here would report a leak of 1 on a
        # split that is actually clean. verify_splits.py excludes it the
        # same way.
        tr = {murcko_scaffold(smiles[i]) for i in sp.train} - {""}
        te = {murcko_scaffold(smiles[i]) for i in sp.test} - {""}
        shared = len(tr & te)
        sim, bins = test_familiarity(dataset, split, seed)
        counts = {FAMILIARITY_LABELS[b]: int((bins == b).sum()) for b in range(3)}
        print(f"[report] {split:9s} shared scaffolds train/test = {shared:5d} | "
              f"mean NN sim = {sim.mean():.3f} | bins {counts}")


if __name__ == "__main__":
    _main()
