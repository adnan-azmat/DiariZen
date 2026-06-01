#!/bin/bash
#SBATCH --job-name=stno_10pct_sweep
#SBATCH --output=/home3/adnan/repos/DiariZen/recipes/target_stno/slurm_logs/stno_10pct_sweep_%j.out
#SBATCH --error=/home3/adnan/repos/DiariZen/recipes/target_stno/slurm_logs/stno_10pct_sweep_%j.err
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=48:00:00
#SBATCH --exclude=node02,node08

set -euo pipefail

REPO_ROOT=/home3/adnan/repos/DiariZen
RECIPE_DIR=$REPO_ROOT/recipes/target_stno
RUN_NAME=${RUN_NAME:?RUN_NAME must be provided via sbatch --export=RUN_NAME=<run>}

mkdir -p "$RECIPE_DIR/slurm_logs"

source /home3/adnan/miniconda3/etc/profile.d/conda.sh
conda activate diarizen

cd "$RECIPE_DIR"

python embedding_sweep.py run --run "$RUN_NAME" --mode full --device cuda
