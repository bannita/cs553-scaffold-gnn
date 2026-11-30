# GIN pretraining and transfer

`gin_transfer.py` implements the Nata work package:

- graph-level contrastive pretraining of a categorical-feature GIN using two stochastic graph views;
- downstream binary classification fine-tuning;
- identical pretrained-vs-scratch comparison for the negative-transfer analysis;
- ROC-AUC, PR-AUC, and ECE logging in the same long CSV style as the shared results.

The script expects the fixed split JSONs in `--splits-dir`. Do not regenerate them.

From the Jupyter project directory:

```bash
python gin_transfer.py --dataset molhiv --split scaffold --seed 0 \
  --data-root . --splits-dir . --pretrain-epochs 20 --finetune-epochs 50 \
  --output gin_molhiv_scaffold_seed0.csv
```

Dataset shorthands are `molhiv`, `bace`, and `bbbp`; split names are `random`,
`scaffold`, and `scaffold_official`. The required main comparison is random vs
scaffold for seeds 0, 1, and 2. `scaffold_official` is an optional reference run.

For a quick API smoke test, use `--pretrain-limit 32 --pretrain-epochs 1
--finetune-epochs 1`; its AUC is not scientifically meaningful because the
subset may contain only one class.
