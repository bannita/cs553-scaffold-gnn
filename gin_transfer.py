"""GIN graph pretraining + downstream fine-tuning for the CS553 project.

The pretraining objective is graph-level contrastive learning (GraphCL-style):
two stochastic graph views are encoded by the same GIN and trained to agree.
Downstream runs compare this pretrained encoder with an identically configured
randomly initialized encoder, which is the project's negative-transfer test.

Example:
  python gin_transfer.py --dataset ogbg-molhiv --split scaffold --seed 0 \
      --data-root data --pretrain-epochs 20 --finetune-epochs 50
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from ogb.graphproppred import PygGraphPropPredDataset, Evaluator
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import Tensor, nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_mean_pool


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class CategoricalGraphEncoder(nn.Module):
    """GIN encoder for OGB molecular categorical node/edge attributes."""

    def __init__(self, hidden: int = 128, layers: int = 5, dropout: float = 0.1):
        super().__init__()
        self.hidden = hidden
        self.dropout = dropout
        self.node_emb = nn.ModuleList([nn.Embedding(128, hidden) for _ in range(9)])
        self.edge_emb = nn.ModuleList([nn.Embedding(128, hidden) for _ in range(3)])
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            mlp = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            self.convs.append(GINEConv(mlp, edge_dim=hidden))
            self.norms.append(nn.BatchNorm1d(hidden))

    def _embed(self, x: Tensor, tables: nn.ModuleList) -> Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        x = x.long().clamp_min(0).clamp_max(127)
        result = torch.zeros(x.size(0), self.hidden, device=x.device)
        for i in range(min(x.size(1), len(tables))):
            result = result + tables[i](x[:, i])
        return result

    def forward(self, data: Data) -> Tensor:
        x = self._embed(data.x, self.node_emb)
        edge_attr = self._embed(data.edge_attr, self.edge_emb)
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, data.edge_index, edge_attr)
            x = norm(x).relu()
            x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return global_mean_pool(x, data.batch)


class GINTransfer(nn.Module):
    def __init__(self, hidden: int = 128, layers: int = 5, dropout: float = 0.1):
        super().__init__()
        self.encoder = CategoricalGraphEncoder(hidden, layers, dropout)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, data: Data) -> Tensor:
        return self.head(self.encoder(data)).view(-1)


def graph_view(data: Data, edge_drop: float = 0.15, node_mask: float = 0.10) -> Data:
    """Create a cheap stochastic view without changing the dataset on disk."""
    out = data.clone()
    if out.edge_index.size(1) > 2:
        keep = torch.rand(out.edge_index.size(1), device=out.edge_index.device) > edge_drop
        out.edge_index = out.edge_index[:, keep]
        out.edge_attr = out.edge_attr[keep]
    if node_mask > 0:
        mask = torch.rand(out.x.size(0), device=out.x.device) < node_mask
        out.x = out.x.clone()
        out.x[mask] = 0
    return out


def nt_xent(z1: Tensor, z2: Tensor, temperature: float = 0.2) -> Tensor:
    z1, z2 = nn.functional.normalize(z1, dim=-1), nn.functional.normalize(z2, dim=-1)
    logits = z1 @ z2.t() / temperature
    labels = torch.arange(z1.size(0), device=z1.device)
    return (nn.functional.cross_entropy(logits, labels) + nn.functional.cross_entropy(logits.t(), labels)) / 2


def load_indices(path: Path, n: int) -> Dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    obj = json.loads(path.read_text())
    result = {k: np.asarray(v, dtype=np.int64) for k, v in obj.items() if k in {"train", "valid", "test"}}
    if set(result) != {"train", "valid", "test"}:
        raise ValueError(f"Split file must contain train/valid/test: {path}")
    for k, v in result.items():
        if len(v) and (v.min() < 0 or v.max() >= n):
            raise ValueError(f"{k} indices out of range for {path}")
    return result


def make_loader(dataset, indices: Sequence[int], batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader([dataset[int(i)] for i in indices], batch_size=batch_size, shuffle=shuffle)


@torch.no_grad()
def evaluate(model: GINTransfer, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch = batch.to(device)
        ys.append(batch.y.view(-1).float().cpu().numpy())
        ps.append(model(batch).sigmoid().cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    out = {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p))}
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if mask.any():
            ece += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    out["ece"] = float(ece)
    return out


def save_pretrained(path: Path, encoder: CategoricalGraphEncoder, dataset: str,
                    split: str, seed: int, indices: Sequence[int]) -> None:
    """Save the encoder together with the rows it was pretrained on.

    The rows are the point. A contrastive encoder that has seen a molecule has
    been shaped by it, even though it never saw its label, so an encoder
    pretrained on the whole dataset silently voids the scaffold split of every
    downstream run. Storing the index set lets gin_harness_runner.py prove the
    checkpoint never touched the molecules it is about to be tested on,
    instead of trusting a filename.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format": "gin_pretrained_v2",
        "state_dict": encoder.state_dict(),
        "pretrain_dataset": str(dataset),
        "pretrain_split": str(split),
        "pretrain_seed": int(seed),
        "pretrain_indices": torch.as_tensor(np.asarray(indices, dtype=np.int64)),
    }, path)


def load_pretrained(path: Path, device: torch.device) -> Tuple[dict, Optional[dict]]:
    """(state_dict, meta). meta is None for a pre-v2 checkpoint.

    A pre-v2 file is a bare state_dict with no record of what it saw. Those
    were produced by the version of this script that pretrained on the full
    dataset, so they cannot be shown to be leak-free -- the caller decides
    what to do about that.
    """
    obj = torch.load(path, map_location=device, weights_only=True)
    if isinstance(obj, dict) and obj.get("format") == "gin_pretrained_v2":
        meta = {
            "dataset": obj["pretrain_dataset"],
            "split": obj["pretrain_split"],
            "seed": int(obj["pretrain_seed"]),
            "indices": obj["pretrain_indices"].cpu().numpy(),
        }
        return obj["state_dict"], meta
    return obj, None


def check_pretrain_disjoint(meta: dict, idx: Dict[str, np.ndarray], dataset: str,
                            split: str, seed: int, strict: bool = True) -> None:
    """Refuse a checkpoint that was pretrained on this run's valid or test rows.

    Rows only collide within one dataset, so an encoder pretrained on MolHIV
    is always clean for BACE and BBBP -- that is ordinary transfer learning.
    Within a dataset the indices must not overlap: test rows would leak into
    the reported number, valid rows into early stopping.
    """
    if str(meta.get("dataset")) != str(dataset):
        print(f"  checkpoint pretrained on {meta.get('dataset')}, running on "
              f"{dataset}: no row overlap possible", flush=True)
        return
    seen = np.asarray(meta["indices"], dtype=np.int64)
    hits = []
    for part in ("valid", "test"):
        overlap = np.intersect1d(seen, np.asarray(idx[part], dtype=np.int64))
        if len(overlap):
            hits.append(f"{len(overlap)} of the {len(idx[part])} "
                        f"{part.upper()} molecules")
    if hits:
        # Report every contaminated part at once: fixing one and rediscovering
        # the other on the next run wastes a GPU hour for nothing.
        msg = (f"checkpoint was pretrained on " + " and ".join(hits) +
               f" of {dataset}/{split}/seed{seed}. The encoder has already "
               f"seen their structures, so this run would not measure "
               f"generalization to unseen scaffolds. Pretrain a checkpoint "
               f"for this split and seed.")
        if strict:
            raise SystemExit("refusing to run: " + msg)
        print("  warning: " + msg, flush=True)
        return
    print(f"  checkpoint rows are disjoint from valid and test "
          f"({len(seen)} pretraining rows)", flush=True)


def pretrain(encoder: CategoricalGraphEncoder, dataset, indices: Sequence[int],
             device: torch.device, epochs: int, batch_size: int, lr: float) -> None:
    """Contrastive pretraining on `indices` ONLY.

    `indices` is required, and must be the downstream TRAIN rows. It used to
    default to the whole dataset, which meant the encoder was pretrained on
    the validation and test molecules of every split -- no labels leaked, but
    the structures did, and the scaffold split exists precisely to keep those
    structures unseen. Passing the rows explicitly makes that mistake
    impossible to make silently.
    """
    if indices is None:
        raise ValueError(
            "pretrain() needs the rows to pretrain on -- pass the downstream "
            "train indices. Passing the whole dataset leaks test structures "
            "into the encoder.")
    subset = [dataset[int(i)] for i in indices]
    loader = DataLoader(subset, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW(encoder.parameters(), lr=lr, weight_decay=1e-5)
    encoder.train()
    for epoch in range(1, epochs + 1):
        running = 0.0
        for batch in loader:
            # Batch-wise graph views retain the original graph membership.
            views1 = [graph_view(d) for d in batch.to_data_list()]
            views2 = [graph_view(d) for d in batch.to_data_list()]
            b1 = next(iter(DataLoader(views1, batch_size=len(views1)))).to(device)
            b2 = next(iter(DataLoader(views2, batch_size=len(views2)))).to(device)
            opt.zero_grad(set_to_none=True)
            loss = nt_xent(encoder(b1), encoder(b2))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(encoder.parameters(), 5.0)
            opt.step()
            running += float(loss.item())
        print(f"pretrain epoch {epoch:03d}/{epochs}: loss={running / max(1, len(loader)):.4f}", flush=True)


def finetune(model: GINTransfer, train_loader: DataLoader, valid_loader: DataLoader, device: torch.device, epochs: int, lr: float, balanced_loss: bool = False) -> Dict[str, float]:
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    best_state, best_pr = None, -math.inf
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            logits = model(batch)
            y = batch.y.view(-1).float()
            if balanced_loss:
                # Per-batch class balancing. OFF by default: it trains the
                # model against a 50/50 prior, so its probabilities are not
                # calibrated to the real base rate and its ECE cannot be
                # compared with the other models'. On MolHIV (3.5% actives)
                # this put GIN's mean predicted probability at ~0.32 against
                # a 0.041 base rate and its ECE at 0.25-0.29, against
                # 0.007-0.025 for every unweighted model. Ranking metrics
                # (ROC-AUC, PR-AUC) are unaffected either way.
                pos = y.sum().clamp_min(1.0)
                neg = (y.numel() - y.sum()).clamp_min(1.0)
                weight = torch.where(y > 0.5, y.numel() / (2 * pos), y.numel() / (2 * neg))
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y, weight=weight)
            else:
                # Plain BCE, matching RF, FFN, D-MPNN (chemprop, no
                # --class-balance) and ChemBERTa (pos_weight=1.0).
                loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        metrics = evaluate(model, valid_loader, device)
        if metrics["pr_auc"] > best_pr:
            best_pr, best_state = metrics["pr_auc"], copy.deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    return evaluate(model, valid_loader, device)


def dataset_name(name: str) -> str:
    if name.startswith("ogbg-"):
        return name
    return {"molhiv": "ogbg-molhiv", "bace": "ogbg-molbace", "bbbp": "ogbg-molbbbp"}[name]


# The shared split files are named molhiv_*, bace_*, bbbp_*. Deriving that by
# stripping "ogbg-" from the OGB name gives molbace / molbbbp, which match
# nothing, so BACE and BBBP could never find their split file -- only MolHIV
# worked, because its OGB name happens to strip to the right thing.
SPLIT_PREFIX = {
    "ogbg-molhiv": "molhiv",
    "ogbg-molbace": "bace",
    "ogbg-molbbbp": "bbbp",
}


def split_prefix(ogb_name: str) -> str:
    """The prefix scaffoldgen.data writes split files under."""
    try:
        return SPLIT_PREFIX[ogb_name]
    except KeyError:
        raise ValueError(
            f"no shared split files for {ogb_name!r}; "
            f"expected one of {sorted(SPLIT_PREFIX)}") from None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ogbg-molhiv", choices=["ogbg-molhiv", "ogbg-molbace", "ogbg-molbbbp", "molhiv", "bace", "bbbp"])
    ap.add_argument("--split", default="random", choices=["random", "scaffold", "scaffold_official"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-root", type=Path, default=Path("data"))
    ap.add_argument("--splits-dir", type=Path, default=None)
    ap.add_argument("--pretrain-epochs", type=int, default=20)
    ap.add_argument("--finetune-epochs", type=int, default=50)
    ap.add_argument("--balanced-loss", action="store_true",
                    help="per-batch class balancing in the fine-tuning loss. "
                         "OFF by default: no other model in the project uses "
                         "it, and it makes this model's ECE incomparable.")
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--pretrain-limit", type=int, default=0, help="nonzero smoke-test limit")
    ap.add_argument("--pretrained-checkpoint", type=Path, default=None)
    ap.add_argument("--save-pretrained", type=Path, default=None)
    # NOT results/: this file is a development log, not a team result. It
    # labels both transfer modes model="gin" and adds a "transfer" column, so
    # its columns are a superset of the harness schema -- dropped into
    # results/ it would be picked up by harness.load_results and the two modes
    # would be averaged into one "gin" model, silently. Official numbers come
    # from gin_harness_runner.py, which logs gin_pretrained / gin_scratch
    # through the harness.
    ap.add_argument("--output", type=Path, default=Path("gin_transfer_dev.csv"),
                    help="development log; do NOT write it into results/")
    args = ap.parse_args()
    seed_everything(args.seed)
    name = dataset_name(args.dataset)
    root = args.data_root / "ogb"
    ds = PygGraphPropPredDataset(name=name, root=str(root))
    if args.pretrain_limit:
        ds = [ds[i] for i in range(min(args.pretrain_limit, len(ds)))]
        n = len(ds)
    else:
        n = len(ds)
    split_dir = args.splits_dir or (args.data_root / "splits")
    short = split_prefix(name)
    split_path = split_dir / f"{short}_{args.split}_seed{args.seed}.json"
    if args.pretrain_limit:
        # smoke test uses the first examples and a deterministic local split
        idx = {"train": np.arange(max(1, int(.8*n))), "valid": np.arange(max(1, int(.8*n)), max(2, int(.9*n))), "test": np.arange(max(2, int(.9*n)), n)}
    else:
        idx = load_indices(split_path, n)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = CategoricalGraphEncoder().to(device)
    if args.pretrained_checkpoint and args.pretrained_checkpoint.exists():
        state, meta = load_pretrained(args.pretrained_checkpoint, device)
        encoder.load_state_dict(state)
        print(f"loaded pretrained encoder: {args.pretrained_checkpoint}", flush=True)
        if meta is not None:
            check_pretrain_disjoint(meta, idx, short, args.split, args.seed)
        else:
            print("  warning: pre-v2 checkpoint with no record of the rows it "
                  "saw; cannot verify it is disjoint from this test set",
                  flush=True)
    else:
        # TRAIN rows only. Pretraining on valid would leak into early
        # stopping; pretraining on test would leak into the reported number.
        pretrain(encoder, ds, idx["train"], device, args.pretrain_epochs,
                 args.batch_size, lr=3e-4)
        if args.save_pretrained:
            save_pretrained(args.save_pretrained, encoder, short, args.split,
                            args.seed, idx["train"])
            print(f"saved pretrained encoder: {args.save_pretrained} "
                  f"(pretrained on {len(idx['train'])} train rows of "
                  f"{short}/{args.split}/seed{args.seed})", flush=True)
    results = []
    for mode, state in [("pretrained", copy.deepcopy(encoder.state_dict())), ("scratch", None)]:
        model = GINTransfer().to(device)
        if state is not None:
            model.encoder.load_state_dict(state)
        train_loader = make_loader(ds, idx["train"], args.batch_size, True)
        valid_loader = make_loader(ds, idx["valid"], args.batch_size, False)
        test_loader = make_loader(ds, idx["test"], args.batch_size, False)
        finetune(model, train_loader, valid_loader, device, args.finetune_epochs,
                 lr=1e-3, balanced_loss=args.balanced_loss)
        metrics = evaluate(model, test_loader, device)
        for metric, value in metrics.items():
            results.append({"model": "gin", "transfer": mode, "dataset": short, "split": args.split, "seed": args.seed, "metric": metric, "value": value})
        print(mode, metrics, flush=True)
    if args.output.resolve().parent.name == "results":
        raise SystemExit(
            f"refusing to write {args.output} into a results/ directory.\n"
            f"This CSV labels both transfer modes model=\"gin\", so the harness "
            f"would load it and average pretrained with scratch into one "
            f"model. Official GIN numbers come from gin_harness_runner.py; "
            f"point --output somewhere else."
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        f.write("model,transfer,dataset,split,seed,metric,value\n")
        for row in results:
            f.write(",".join(str(row[k]) for k in ["model", "transfer", "dataset", "split", "seed", "metric", "value"]) + "\n")


if __name__ == "__main__":
    main()
