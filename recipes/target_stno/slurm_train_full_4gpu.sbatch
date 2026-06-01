#!/bin/bash
#SBATCH --job-name=stno_full
#SBATCH --output=/home3/adnan/repos/DiariZen/recipes/target_stno/slurm_logs/stno_full_%x_%j.out
#SBATCH --error=/home3/adnan/repos/DiariZen/recipes/target_stno/slurm_logs/stno_full_%x_%j.err
#SBATCH --partition=defq
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=72:00:00
#SBATCH --exclude=node02,node08

set -euo pipefail

REPO_ROOT=/home3/adnan/repos/DiariZen
RECIPE_DIR=$REPO_ROOT/recipes/target_stno
RUN_NAME=${RUN_NAME:-run04_ecapa_concat_5to12}
RUN_LABEL=${RUN_LABEL:-}
CACHE_ROOT=${CACHE_ROOT:-/home3/adnan/data/diarization_datasets/AllDiairizationDataset/cache/target_stno_full_runs}
EXP_ROOT=${EXP_ROOT:-$RECIPE_DIR/exp_full}
STNO_GPU_IDS=${STNO_GPU_IDS:-0,1,2,3}
FULL_RUN_EXTRA_ARGS=${FULL_RUN_EXTRA_ARGS:-}

mkdir -p "$REPO_ROOT/recipes/target_stno/slurm_logs"

source /home3/adnan/miniconda3/etc/profile.d/conda.sh
conda activate diarizen

cd "$RECIPE_DIR"

CMD=(
  python full_run.py run
  --run "$RUN_NAME"
  --cache-root "$CACHE_ROOT"
  --exp-root "$EXP_ROOT"
  --gpu-ids "$STNO_GPU_IDS"
)

if [[ -n "$RUN_LABEL" ]]; then
  CMD+=(--run-label "$RUN_LABEL")
fi

if [[ -n "$FULL_RUN_EXTRA_ARGS" ]]; then
  # Allow resume/skip flags to be passed without modifying this wrapper.
  read -r -a EXTRA_ARGS <<<"$FULL_RUN_EXTRA_ARGS"
  CMD+=("${EXTRA_ARGS[@]}")
fi

"${CMD[@]}"
