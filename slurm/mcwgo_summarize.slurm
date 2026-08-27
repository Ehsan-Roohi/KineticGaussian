#!/bin/bash
#SBATCH --job-name=mcwgo-summary
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/mcwgo/%x_%j.out
#SBATCH --error=logs/mcwgo/%x_%j.err

set -euo pipefail

REPO_ROOT="${KGFR_REPO_ROOT:-${SLURM_SUBMIT_DIR}}"
PYTHON_BIN="${KGFR_PYTHON:-python}"
cd "$REPO_ROOT"
"$PYTHON_BIN" scripts/summarize_mcwgo.py --root runs/mcwgo
