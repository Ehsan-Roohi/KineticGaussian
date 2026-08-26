#!/bin/bash
set -euo pipefail

ROOT="${KGFR_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON_BIN="${KGFR_PYTHON:-python}"
cd "$ROOT"

"$PYTHON_BIN" -m unittest tests/test_conditional_model.py tests/test_local_conditioning.py
"$PYTHON_BIN" scripts/prepare_local_conditioning_m6.py \
  --manifest data/unity_full_mach_manifest.json \
  --output-dir configs/generalization/local_m6 \
  --steps 160000

TASK_FILE="$ROOT/configs/generalization/local_m6/tasks.txt"
COUNT="$(wc -l < "$TASK_FILE")"
JOB_ID="$(sbatch --parsable --array="0-$((COUNT-1))%3" \
  --job-name=kg-local-M6 \
  --export=ALL,KGFR_REPO_ROOT="$ROOT",KGFR_TASK_FILE="$TASK_FILE",KGFR_PYTHON="$PYTHON_BIN" \
  slurm/conditional_array.slurm)"
echo "LOCAL_M6_JOB_ID=$JOB_ID"
echo "squeue -j $JOB_ID -o '%.22i %.10T %.12M %.12l %.35R'"
