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
own CSV; use it only to make the checkpoints.

The split JSONs are fixed and shared. Do not regenerate them.

## What changed, and why the old numbers were withdrawn

Two bugs were found by auditing the saved runs. Both are fixed; everything
logged before the fix has to be re-run.

**1. Pretraining saw the test molecules.** `pretrain()` was called on the full
`PygGraphPropPredDataset`, not on the split's train rows, so the contrastive
encoder was shaped by every valid and test molecule. No labels leaked — the
objective never reads `y` — but the *structures* did, and keeping those
unseen is the entire point of a scaffold split. This affected the six MolHIV
`gin_pretrained` runs. BACE and BBBP were unaffected, because the encoder was
pretrained on MolHIV and had never seen a BACE or BBBP molecule.

`pretrain()` now takes the rows as a required argument, and checkpoints record
which rows they saw. `gin_harness_runner.py` refuses to run if the checkpoint
overlaps this run's valid or test set, so the mistake cannot silently recur.
A pre-fix checkpoint has no such record and is rejected outright; override
with `--allow-unverified-checkpoint` only if you can show it is clean.

**2. The loss was class-balanced and nothing else was.** `finetune()` applied
per-batch class weights, so the model was trained against a 50/50 prior. On
MolHIV (3.5% actives) that put its mean predicted probability at ~0.32
against a 0.041 base rate, and its ECE at 0.25–0.29 while every other model
sat at 0.007–0.025. Ranking metrics were unaffected, but the calibration
numbers were not comparable with anyone else's.

Plain BCE is now the default, matching RF, FFN, D-MPNN (chemprop, no
`--class-balance`) and ChemBERTa (`pos_weight=1.0`). `--balanced-loss`
restores the old behaviour for experiments; do not report its ECE alongside
the other models.

`test_gin_transfer.py` guards both fixes.

## Step 1 — pretrain per split and seed

The checkpoint is no longer universal. Because pretraining now uses only the
train rows, and the train rows differ per split and seed, MolHIV needs **six**
checkpoints instead of one:

```bash
for SPLIT in random scaffold; do
  for SEED in 0 1 2; do
    python gin_transfer.py --dataset molhiv --split $SPLIT --seed $SEED \
      --data-root <data> --splits-dir <data>/splits \
      --pretrain-epochs 20 \
      --save-pretrained checkpoints/gin_encoder_${SPLIT}_seed${SEED}.pt
  done
done
```

Each run also fine-tunes and writes `gin_transfer_dev.csv`; ignore that file.

## Step 2 — the official runs

For each dataset (`molhiv`, `bace`, `bbbp`), each split (`random`,
`scaffold`) and each seed (`0`, `1`, `2`), run both modes, passing the
checkpoint **for that split and seed**:

```bash
python gin_harness_runner.py --dataset bace --split scaffold --seed 0 \
  --mode pretrained \
  --pretrained-checkpoint checkpoints/gin_encoder_scaffold_seed0.pt \
  --data-root <data> --splits-dir <data>/splits

python gin_harness_runner.py --dataset bace --split scaffold --seed 0 \
  --mode scratch \
  --data-root <data> --splits-dir <data>/splits
```

That is 36 runs: 3 datasets x 2 splits x 3 seeds x 2 modes. They log as
`gin_pretrained` and `gin_scratch`.

For BACE and BBBP any MolHIV-pretrained checkpoint is leak-free — the row
numbers refer to different molecules entirely — but passing the matching
split/seed keeps the procedure uniform and the guard quiet.

`--mode pretrained` requires an existing `--pretrained-checkpoint` and fails
without one, so a forgotten checkpoint cannot silently produce a second
randomly-initialised model labelled "pretrained".

Set `CS553_PROJECT` before running, so the harness writes to the shared
folder:

```bash
export CS553_PROJECT=/path/to/CS553_Project
```

After the runs land, refresh the report tables:

```bash
python scripts/refresh_analysis.py
python scripts/audit_integrity.py
```

## Splits

Use `random` and `scaffold`. `harness.SPLITS` *does* contain
`scaffold_official` (with seed 0 only), so a `scaffold_official` run would log
successfully — there is no technical safeguard, only the team agreement that
it stays exploratory. An earlier version of this guide claimed the harness
rejected it; that was wrong.

## Smoke test

```bash
python gin_transfer.py --pretrain-limit 32 --pretrain-epochs 1 --finetune-epochs 1
```

Checks the API only. Its AUC is meaningless, because a 32-molecule subset may
contain a single class.

## One thing to know about `gin_transfer.py`

It writes `model="gin"` for *both* transfer modes, with the mode in a separate
`transfer` column. Its columns are therefore a superset of the harness schema,
so a copy left in `results/` would be loaded by `harness.load_results` and the
two modes averaged into one "gin" model, silently. The script refuses to
write into a `results/` directory, and `--output` defaults outside it.
