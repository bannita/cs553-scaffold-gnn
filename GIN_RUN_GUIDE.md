# GIN pretraining and transfer

The Nata work package: graph-level contrastive pretraining of a
categorical-feature GIN, downstream fine-tuning, and a pretrained-vs-scratch
comparison for the negative-transfer analysis.

Two scripts, with different jobs:

| script | job | writes |
|---|---|---|
| `gin_transfer.py` | contrastive pretraining, produces the encoder checkpoint | a development CSV, **not** a team result |
| `gin_harness_runner.py` | fine-tunes and logs the official numbers | `results/gin_*.csv` + `predictions/` via `harness.py` |

**Every reported number comes from `gin_harness_runner.py`.** It logs through
`harness.evaluate_and_log`, so the metrics are computed by the same code as
every other model and the prediction files carry `test_idx`, which the
familiarity analysis needs. `gin_transfer.py` has its own metric code and its
own CSV; use it only to make the checkpoint.

The split JSONs are fixed and shared. Do not regenerate them.

## Step 1 — pretrain once, save the encoder

```bash
python gin_transfer.py --dataset molhiv --split scaffold --seed 0 \
  --data-root <data> --splits-dir <data>/splits \
  --pretrain-epochs 20 --save-pretrained gin_encoder.pt
```

One checkpoint is reused for every dataset, split and seed below. This run
also fine-tunes and writes `gin_transfer_dev.csv`; ignore that file.

## Step 2 — the official runs

For each dataset (`molhiv`, `bace`, `bbbp`), each split (`random`,
`scaffold`) and each seed (`0`, `1`, `2`), run both modes:

```bash
python gin_harness_runner.py --dataset bace --split scaffold --seed 0 \
  --mode pretrained --pretrained-checkpoint gin_encoder.pt \
  --data-root <data> --splits-dir <data>/splits

python gin_harness_runner.py --dataset bace --split scaffold --seed 0 \
  --mode scratch \
  --data-root <data> --splits-dir <data>/splits
```

That is 36 runs: 3 datasets x 2 splits x 3 seeds x 2 modes. They log as
`gin_pretrained` and `gin_scratch`.

`--mode pretrained` requires an existing `--pretrained-checkpoint` and fails
without one, so a forgotten checkpoint cannot silently produce a second
randomly-initialised model labelled "pretrained".

Set `CS553_PROJECT` before running, so the harness writes to the shared
folder:

```bash
export CS553_PROJECT=/path/to/CS553_Project
```

## Splits

`random` and `scaffold` only. `harness.SPLITS` does not accept
`scaffold_official`, so it cannot be logged as an official result; adding it
is a team decision that changes a harness constant.

## Smoke test

```bash
python gin_transfer.py --pretrain-limit 32 --pretrain-epochs 1 --finetune-epochs 1
```

Checks the API only. Its AUC is meaningless, because a 32-molecule subset may
contain a single class.

## Two things to know about `gin_transfer.py`

It writes `model="gin"` for *both* transfer modes, with the mode in a separate
`transfer` column. Its columns are therefore a superset of the harness schema,
so a copy left in `results/` would be loaded by `harness.load_results` and the
two modes averaged into one "gin" model, silently. The script now refuses to
write into a `results/` directory, and `--output` defaults outside it.

Its `--split scaffold_official` option exists but produces a CSV nothing can
log, for the reason above.
