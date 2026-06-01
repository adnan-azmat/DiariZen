#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=/home3/adnan/repos/DiariZen
RECIPE_DIR=$REPO_ROOT/recipes/target_stno

run_name=${RUN_NAME:-run04_ecapa_concat_5to12}
run_label=${RUN_LABEL:-$(date +%Y%m%d_%H%M%S)}
cache_root=${CACHE_ROOT:-/home3/adnan/data/diarization_datasets/AllDiairizationDataset/cache/target_stno_full_runs}
exp_root=${EXP_ROOT:-$RECIPE_DIR/exp_full}
gpu_ids=${STNO_GPU_IDS:-0,1,2,3}

export RUN_NAME="$run_name"
export RUN_LABEL="$run_label"
export CACHE_ROOT="$cache_root"
export EXP_ROOT="$exp_root"
export STNO_GPU_IDS="$gpu_ids"

sbatch \
  --job-name "stno_${run_name}" \
  --export=ALL \
  "$RECIPE_DIR/slurm_train_full_4gpu.sbatch"
