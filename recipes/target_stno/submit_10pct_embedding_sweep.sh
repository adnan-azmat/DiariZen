#!/bin/bash
set -euo pipefail

RECIPE_DIR=/home3/adnan/repos/DiariZen/recipes/target_stno
RUNS=(
  run01_wespeaker_concat_1to8
  run02_wespeaker_concat_5to12
  run03_ecapa_concat_1to8
  run04_ecapa_concat_5to12
  run05_wespeaker_topk_mean_12s
)

cd "$RECIPE_DIR"

for run_name in "${RUNS[@]}"; do
  sbatch --job-name "stno_${run_name}" --export=RUN_NAME="$run_name" slurm_10pct_embedding_sweep.sbatch
done
