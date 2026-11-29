#!/usr/bin/env bash
# D-MPNN on the team pipeline (Ana B.'s shared split files via scaffoldgen).
# Same shape as Ana M.'s run_all_sg.sh: single models for everything first,
# so a complete baseline set exists early, then the uncertainty variants.
#
# Safe to re-run. dmpnn_sg.py skips anything already in results.csv.
#
# Usage (inside tmux):   bash run_all_dmpnn.sh
# Options (environment): REPO=/home/jovyan/cs553-scaffold-gnn  EPOCHS=50
set -u
cd /home/jovyan
REPO="${REPO:-/home/jovyan/cs553-scaffold-gnn}"
EPOCHS="${EPOCHS:-50}"

# Pass 1: one model per combination. Smallest dataset first, so any problem
# shows up in minutes rather than hours.
for DATASET in bace bbbp hiv; do
  for SPLIT in scaffold random; do
    for SEED in 0 1 2; do
      echo "=== ${DATASET} ${SPLIT} seed ${SEED} single ==="
      python dmpnn_sg.py --scaffoldgen_dir "$REPO" --datasets "$DATASET" \
        --splits "$SPLIT" --seeds "$SEED" --variants none --epochs "$EPOCHS" \
        || echo "!!! FAILED: ${DATASET} ${SPLIT} seed ${SEED} single"
    done
  done
done

# Pass 2: the uncertainty variants. Ensembles are the expensive ones, so they
# go last -- if time runs out, the core gap result is already complete.
for VARIANT in mcdropout ensemble; do
  for DATASET in bace bbbp hiv; do
    for SPLIT in scaffold random; do
      for SEED in 0 1 2; do
        echo "=== ${DATASET} ${SPLIT} seed ${SEED} ${VARIANT} ==="
        python dmpnn_sg.py --scaffoldgen_dir "$REPO" --datasets "$DATASET" \
          --splits "$SPLIT" --seeds "$SEED" --variants "$VARIANT" --epochs "$EPOCHS" \
          || echo "!!! FAILED: ${DATASET} ${SPLIT} seed ${SEED} ${VARIANT}"
      done
    done
  done
done
