#!/bin/bash
#SBATCH --job-name=mcwgo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --output=logs/mcwgo/%x_%A_%a.out
#SBATCH --error=logs/mcwgo/%x_%A_%a.err

set -euo pipefail

REPO_ROOT="${KGFR_REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
CONFIG="${MCWGO_CONFIG:?MCWGO_CONFIG is required}"
PYTHON_BIN="${KGFR_PYTHON:-python}"
cd "$REPO_ROOT"
mkdir -p logs/mcwgo

hostname
nvidia-smi
"$PYTHON_BIN" run_mcwgo_pipeline.py \
  --config "$CONFIG" \
  --holdout-index "${SLURM_ARRAY_TASK_ID}"
