#!/bin/bash
#SBATCH --job-name=stno_cache
#SBATCH --output=/home3/adnan/repos/DiariZen/recipes/target_stno/slurm_logs/stno_cache_%A_%a.out
#SBATCH --error=/home3/adnan/repos/DiariZen/recipes/target_stno/slurm_logs/stno_cache_%A_%a.err
#SBATCH --partition=defq
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00
#SBATCH --array=0-9
#SBATCH --exclude=node02,node08

set -euo pipefail

REPO_ROOT=/home3/adnan/repos/DiariZen
RECIPE_DIR=$REPO_ROOT/recipes/target_stno
CACHE_DIR=/home3/adnan/data/diarization_datasets/AllDiairizationDataset/cache/target_stno_enrollment_cache
SHARD_COUNT=10
SHARD_INDEX=${SLURM_ARRAY_TASK_ID}

mkdir -p "$REPO_ROOT/recipes/target_stno/slurm_logs"

source /home3/adnan/miniconda3/etc/profile.d/conda.sh
conda activate diarizen

cd "$RECIPE_DIR"

for SPLIT in train dev; do
  python precompute_enrollment_cache.py \
    --split "$SPLIT" \
    --scp-file "/home3/adnan/data/diarization_datasets/AllDiairizationDataset/all_data/${SPLIT}/wav.scp" \
    --rttm-file "/home3/adnan/data/diarization_datasets/AllDiairizationDataset/all_data/${SPLIT}/rttm" \
    --uem-file "/home3/adnan/data/diarization_datasets/AllDiairizationDataset/all_data/${SPLIT}/all.uem" \
    --cache-dir "$CACHE_DIR" \
    --embedding-model "pyannote/wespeaker-voxceleb-resnet34-LM" \
    --device cuda \
    --sample-rate 16000 \
    --min-enrollment-duration 1.0 \
    --max-enrollment-duration 8.0 \
    --shard-count "$SHARD_COUNT" \
    --shard-index "$SHARD_INDEX"
done
