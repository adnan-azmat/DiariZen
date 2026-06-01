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

source /home3/adnan/miniconda3/etc/profile.d/conda.sh
conda activate diarizen

cd "$RECIPE_DIR"

for run_name in "${RUNS[@]}"; do
  echo "== smoke ${run_name} =="
  python embedding_sweep.py run --run "$run_name" --mode smoke --device cuda
done
