#!/usr/bin/env bash
# Author: Nino Ghonghadze
# D-MPNN on the team pipeline: scaffoldgen.data for the shared splits,
# root harness.py for metrics, logging and prediction files.
#
# Completed runs are detected from the harness result files in
# $PROJECT/results/<model>.csv -- there is no results.csv any more.
# Re-running this script is safe; finished combinations are skipped.
#
# Usage (inside tmux):   bash run_all_dmpnn.sh
# Options (environment): REPO=... PROJECT=... EPOCHS=50
set -u
REPO="${REPO:-/home/jovyan/cs553-scaffold-gnn}"
PROJECT="${PROJECT:-/home/jovyan/CS553_Project}"
RESULTS="${PROJECT}/results"
EPOCHS="${EPOCHS:-50}"
cd "$(dirname "$0")"

# Pass 1: single models. Smallest dataset first, so a problem shows up in
# minutes rather than hours, and a complete baseline set exists early.
for DATASET in bace bbbp hiv; do
  for SPLIT in scaffold random; do
    for SEED in 0 1 2; do
      echo "=== ${DATASET} ${SPLIT} seed ${SEED} dmpnn ==="
      python dmpnn_sg.py --scaffoldgen_dir "$REPO" --results_dir "$RESULTS" \
        --datasets "$DATASET" --splits "$SPLIT" --seeds "$SEED" \
        --variants none --epochs "$EPOCHS" \
        || echo "!!! FAILED: ${DATASET} ${SPLIT} seed ${SEED} dmpnn"
    done
  done
done

# Pass 2: MC dropout. Same three split seeds as the single models.
for DATASET in bace bbbp hiv; do
  for SPLIT in scaffold random; do
    for SEED in 0 1 2; do
      echo "=== ${DATASET} ${SPLIT} seed ${SEED} dmpnn_mcd ==="
      python dmpnn_sg.py --scaffoldgen_dir "$REPO" --results_dir "$RESULTS" \
        --datasets "$DATASET" --splits "$SPLIT" --seeds "$SEED" \
        --variants mcdropout --epochs "$EPOCHS" \
        || echo "!!! FAILED: ${DATASET} ${SPLIT} seed ${SEED} dmpnn_mcd"
    done
  done
done

# Pass 3: ensembles, split seed 0 only. Every member must be tested on the
# same molecules, so the members differ by model seed and share one split
# file. Logged as seed 0. These are the most expensive runs, so they go last
# -- if time runs out, the core gap result is already complete.
for DATASET in bace bbbp hiv; do
  for SPLIT in scaffold random; do
    echo "=== ${DATASET} ${SPLIT} seed 0 dmpnn_ens ==="
    python dmpnn_sg.py --scaffoldgen_dir "$REPO" --results_dir "$RESULTS" \
      --datasets "$DATASET" --splits "$SPLIT" --seeds 0 \
      --variants ensemble --epochs "$EPOCHS" \
      || echo "!!! FAILED: ${DATASET} ${SPLIT} seed 0 dmpnn_ens"
  done
done
