"""Regression tests for the GIN leakage and loss fixes.

These guard two bugs that were found in the saved runs:

  1. gin_transfer.pretrain() was called on the FULL dataset, so the
     contrastive encoder saw the valid and test molecules of every split.
     No labels leaked, but the structures did, which is exactly what the
     scaffold split exists to prevent.
  2. finetune() applied per-batch class balancing that no other model in the
     project uses, so GIN's probabilities were calibrated to a 50/50 prior
     and its ECE could not be compared with anyone else's.

torch_geometric and ogb are stubbed: nothing here needs a real graph, and
these tests should run on any machine, including one with no GPU and no
chemistry stack.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _stub(name: str, **attrs) -> None:
    """Register a module that only has to exist for `import gin_transfer`."""
    if name in sys.modules:
        return
    mod = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod


class _Unused:
    def __init__(self, *a, **k):
        raise RuntimeError("stub: these tests never build a real graph model")


for _name in ("ogb", "ogb.graphproppred", "torch_geometric",
              "torch_geometric.data", "torch_geometric.loader",
              "torch_geometric.nn"):
    _stub(_name)
sys.modules["ogb.graphproppred"].PygGraphPropPredDataset = _Unused
sys.modules["ogb.graphproppred"].Evaluator = _Unused
sys.modules["torch_geometric.data"].Data = _Unused
sys.modules["torch_geometric.loader"].DataLoader = _Unused
sys.modules["torch_geometric.nn"].GINEConv = _Unused
sys.modules["torch_geometric.nn"].global_mean_pool = _Unused

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gin_transfer as gt  # noqa: E402


class _Encoder:
    """Stands in for CategoricalGraphEncoder: just needs a state_dict."""

    def __init__(self):
        self._sd = {"w": torch.zeros(3)}

    def state_dict(self):
        return self._sd


# --------------------------------------------------------------------------
# 1. pretraining must be told which rows it may see
# --------------------------------------------------------------------------
def test_pretrain_refuses_without_indices():
    """The old signature defaulted to the whole dataset. It must not again."""
    with pytest.raises(ValueError, match="rows to pretrain on"):
        gt.pretrain(_Encoder(), [object()] * 4, None, torch.device("cpu"),
                    epochs=1, batch_size=2, lr=1e-3)


def test_pretrain_signature_requires_indices():
    """`indices` is positional and has no default, so it cannot be omitted."""
    import inspect

    params = inspect.signature(gt.pretrain).parameters
    assert "indices" in params, "pretrain() lost its indices parameter"
    assert params["indices"].default is inspect.Parameter.empty, (
        "indices must not have a default -- a default is how the full "
        "dataset got pretrained on in the first place")


# --------------------------------------------------------------------------
# 2. checkpoints must record what they saw
# --------------------------------------------------------------------------
def test_checkpoint_roundtrip_records_rows(tmp_path):
    rows = np.array([0, 1, 2, 5, 8], dtype=np.int64)
    path = tmp_path / "enc.pt"
    gt.save_pretrained(path, _Encoder(), "molhiv", "scaffold", 1, rows)

    state, meta = gt.load_pretrained(path, torch.device("cpu"))
    assert "w" in state
    assert meta is not None
    assert meta["dataset"] == "molhiv"
    assert meta["split"] == "scaffold"
    assert meta["seed"] == 1
    np.testing.assert_array_equal(meta["indices"], rows)


def test_legacy_checkpoint_reports_no_metadata(tmp_path):
    """A bare state_dict is a pre-fix checkpoint and must be recognisable."""
    path = tmp_path / "old.pt"
    torch.save({"w": torch.zeros(3)}, path)
    state, meta = gt.load_pretrained(path, torch.device("cpu"))
    assert meta is None, "a pre-v2 checkpoint must not look verified"
    assert "w" in state


# --------------------------------------------------------------------------
# 3. the guard itself
# --------------------------------------------------------------------------
def _idx(train, valid, test):
    return {"train": np.array(train, dtype=np.int64),
            "valid": np.array(valid, dtype=np.int64),
            "test": np.array(test, dtype=np.int64)}


def test_guard_accepts_a_train_only_checkpoint():
    meta = {"dataset": "molhiv", "split": "scaffold", "seed": 0,
            "indices": np.array([0, 1, 2, 3], dtype=np.int64)}
    gt.check_pretrain_disjoint(meta, _idx([0, 1, 2, 3], [4], [5]),
                               "molhiv", "scaffold", 0)


def test_guard_rejects_a_checkpoint_that_saw_test_rows():
    """This is the exact bug: pretrained on everything, tested on a subset."""
    meta = {"dataset": "molhiv", "split": "scaffold", "seed": 0,
            "indices": np.arange(6, dtype=np.int64)}
    with pytest.raises(SystemExit, match="TEST"):
        gt.check_pretrain_disjoint(meta, _idx([0, 1, 2, 3], [4], [5]),
                                   "molhiv", "scaffold", 0)


def test_guard_rejects_a_checkpoint_that_saw_valid_rows():
    """Valid rows leak into early stopping, which picks the reported model."""
    meta = {"dataset": "molhiv", "split": "scaffold", "seed": 0,
            "indices": np.array([0, 1, 2, 3, 4], dtype=np.int64)}
    with pytest.raises(SystemExit, match="VALID"):
        gt.check_pretrain_disjoint(meta, _idx([0, 1, 2, 3], [4], [5]),
                                   "molhiv", "scaffold", 0)


def test_guard_allows_cross_dataset_transfer():
    """A MolHIV encoder is clean for BACE: the row numbers mean other
    molecules entirely, so overlap is meaningless. This is the one case
    where reusing a checkpoint is still correct."""
    meta = {"dataset": "molhiv", "split": "scaffold", "seed": 0,
            "indices": np.arange(1000, dtype=np.int64)}
    gt.check_pretrain_disjoint(meta, _idx([0, 1], [2], [3]),
                               "bace", "scaffold", 0)


def test_guard_can_warn_instead_of_dying():
    meta = {"dataset": "molhiv", "split": "scaffold", "seed": 0,
            "indices": np.arange(6, dtype=np.int64)}
    gt.check_pretrain_disjoint(meta, _idx([0, 1, 2, 3], [4], [5]),
                               "molhiv", "scaffold", 0, strict=False)


# --------------------------------------------------------------------------
# 4. the loss matches every other model by default
# --------------------------------------------------------------------------
def test_finetune_defaults_to_unweighted_loss():
    import inspect

    params = inspect.signature(gt.finetune).parameters
    assert "balanced_loss" in params, "finetune() lost the balanced_loss switch"
    assert params["balanced_loss"].default is False, (
        "class balancing must be OFF by default: RF, FFN, D-MPNN and "
        "ChemBERTa are all unweighted, and weighting makes GIN's ECE "
        "incomparable with theirs")
