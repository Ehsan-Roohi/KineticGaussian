#!/bin/bash
set -euo pipefail

ROOT="${KGFR_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
DEFAULT_PY=/work/pi_roohie_umass_edu/roohie_umass_edu/.conda/envs/dde-tf/bin/python
PYTHON_BIN="${KGFR_PYTHON:-$DEFAULT_PY}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Python environment is not executable: $PYTHON_BIN" >&2
  echo "Set KGFR_PYTHON to a Python installation containing torch." >&2
  exit 2
fi
if ! "$PYTHON_BIN" -c 'import torch; print(f"[kinetic-gaussian] torch={torch.__version__} cuda={torch.cuda.is_available()}")'; then
  echo "PyTorch import failed in $PYTHON_BIN" >&2
  exit 3
fi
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
