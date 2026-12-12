#Nata Bobokhidze
"""Run the GIN transfer experiment through the team's official harness.

This reuses gin_transfer.py for the model and training code, while harness.py
owns metrics, result logging, and prediction files.
"""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from ogb.graphproppred import PygGraphPropPredDataset
from torch_geometric.loader import DataLoader

import harness
import gin_transfer as gt


DATASET_NAME = {"molhiv": "ogbg-molhiv", "bace": "ogbg-molbace", "bbbp": "ogbg-molbbbp"}
HARNESS_NAME = {"molhiv": "ogbg-molhiv", "bace": "bace", "bbbp": "bbbp"}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        batch = batch.to(device)
        ys.append(batch.y.view(-1).float().cpu().numpy())
        ps.append(model(batch).sigmoid().cpu().numpy())
    return np.concatenate(ys), np.concatenate(ps)


def load_indices(path: Path, n: int):
    obj = json.loads(path.read_text())
    out = {k: np.asarray(obj[k], dtype=np.int64) for k in ("train", "valid", "test")}
    for key, values in out.items():
        if len(values) and (values.min() < 0 or values.max() >= n):
            raise ValueError(f"{key} indices out of range: {path}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASET_NAME), required=True)
    ap.add_argument("--split", choices=("random", "scaffold"), required=True)
    ap.add_argument("--seed", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--mode", choices=("pretrained", "scratch"), required=True)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--splits-dir", type=Path, required=True)
    ap.add_argument("--pretrained-checkpoint", type=Path, default=None)
    ap.add_argument("--finetune-epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--balanced-loss", action="store_true",
                    help="per-batch class balancing in the loss. OFF by "
                         "default: no other model in the project uses it, and "
                         "it makes this model's ECE incomparable with theirs.")
    ap.add_argument("--allow-unverified-checkpoint", action="store_true",
                    help="accept a pre-v2 checkpoint that carries no record "
                         "of the rows it was pretrained on. Those were made "
                         "by the version that pretrained on the FULL dataset, "
                         "so the run cannot be shown to be leak-free.")
    args = ap.parse_args()

    gt.seed_everything(args.seed)
    ogb_name = DATASET_NAME[args.dataset]
    ds = PygGraphPropPredDataset(name=ogb_name, root=str(args.data_root / "ogb"))
    short = {"molhiv": "molhiv", "bace": "bace", "bbbp": "bbbp"}[args.dataset]
    split_file = args.splits_dir / f"{short}_{args.split}_seed{args.seed}.json"
    idx = load_indices(split_file, len(ds))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    encoder = gt.CategoricalGraphEncoder().to(device)
    if args.mode == "pretrained":
        if not args.pretrained_checkpoint or not args.pretrained_checkpoint.exists():
            raise FileNotFoundError("--mode pretrained requires an existing --pretrained-checkpoint")
        state, meta = gt.load_pretrained(args.pretrained_checkpoint, device)
        encoder.load_state_dict(state)
        print(f"loaded pretrained encoder: {args.pretrained_checkpoint}", flush=True)
        if meta is not None:
            # Hard stop if the encoder was pretrained on molecules this run
            # reports on. A "pretrained" number from a leaky checkpoint is
            # worse than no number, because it looks like a result.
            gt.check_pretrain_disjoint(meta, idx, short, args.split, args.seed)
        elif args.allow_unverified_checkpoint:
            print("  warning: pre-v2 checkpoint, provenance unverifiable; "
                  "continuing because --allow-unverified-checkpoint was given",
                  flush=True)
        else:
            raise SystemExit(
                f"refusing to run: {args.pretrained_checkpoint} is a pre-v2 "
                f"checkpoint with no record of the rows it was pretrained on. "
                f"The earlier version of gin_transfer.py pretrained on the "
                f"FULL dataset, so such a checkpoint has probably seen this "
                f"run's test molecules. Re-pretrain with the current "
                f"gin_transfer.py, or pass --allow-unverified-checkpoint if "
                f"you know it is clean.")
    init_state = copy.deepcopy(encoder.state_dict()) if args.mode == "pretrained" else None
    gt.seed_everything(args.seed)
    model = gt.GINTransfer().to(device)
    if init_state is not None:
        model.encoder.load_state_dict(init_state)
    train_loader = gt.make_loader(ds, idx["train"], args.batch_size, True)
    valid_loader = gt.make_loader(ds, idx["valid"], args.batch_size, False)
    test_loader = gt.make_loader(ds, idx["test"], args.batch_size, False)
    gt.finetune(model, train_loader, valid_loader, device, args.finetune_epochs,
                lr=1e-3, balanced_loss=args.balanced_loss)
    y_true, y_prob = predict(model, test_loader, device)
    model_name = "gin_pretrained" if args.mode == "pretrained" else "gin_scratch"
    metrics = harness.evaluate_and_log(
        model_name,
        HARNESS_NAME[args.dataset],
        args.split,
        args.seed,
        y_true,
        y_prob,
        test_idx=idx["test"],
    )
    print(model_name, metrics, flush=True)


if __name__ == "__main__":
    main()
