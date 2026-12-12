#!/usr/bin/env bash
# Ana Mkervalishvili
# ChemBERTa on the TEAM pipeline (Ana B.'s shared per-seed split files, OGB data order).
# For every (dataset, split, seed) it trains MEMBERS ensemble members on the SAME split.
#
# Order: all member-0 runs first, so a complete set of single-model results exists early;
# then the extra members that build the ensembles. Safe to re-run after any crash or timeout:
# finished runs are skipped and unfinished ones resume from their last epoch.
#
# Usage (inside tmux):   bash run_all_sg.sh             # pretrained ChemBERTa
#                        bash run_all_sg.sh scratch     # random-init comparison
# Options (environment):  REPO=/home/jovyan/cs553-scaffold-gnn   MEMBERS=3
set -u
cd /home/jovyan
REPO="${REPO:-/home/jovyan/cs553-scaffold-gnn}"
MEMBERS="${MEMBERS:-3}"
EXTRA=""
if [ "${1:-}" = "scratch" ]; then EXTRA="--from_scratch"; fi

for M in $(seq 0 $((MEMBERS - 1))); do
  for DATASET in bace bbbp hiv; do          # smallest first, so problems show up in minutes
    for SPLIT in ${SPLITS:-scaffold random}; do
      for SEED in ${SEEDS:-0 1 2}; do
        echo "=== ${DATASET} ${SPLIT} seed ${SEED} member ${M} ${EXTRA} ==="
        python chemberta_finetune.py --scaffoldgen_dir "$REPO" --project_dir "${PROJECT:-/home/jovyan/CS553_Project}" --dataset "$DATASET" --split "$SPLIT" \
          --seed "$SEED" --member "$M" $EXTRA \
          || echo "!!! FAILED: ${DATASET} ${SPLIT} seed ${SEED} member ${M}"
      done
    done
  done
done
