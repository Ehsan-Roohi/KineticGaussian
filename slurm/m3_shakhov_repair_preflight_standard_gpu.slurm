#!/bin/bash
#SBATCH --job-name=m3-shk-fixcheck
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --mail-user=roohie@umass.edu
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --output=logs/dvm/m3_shakhov_repair_preflight_%A.out
#SBATCH --error=logs/dvm/m3_shakhov_repair_preflight_%A.err

set -euo pipefail

REPO_ROOT=${KGFR_REPO_ROOT:-/project/pi_roohie_umass_edu/github_sync/KineticGaussian-shakhov-jfm}
PYTHON_EXE=${DVM_PYTHON:-/work/pi_roohie_umass_edu/roohie_umass_edu/.conda/envs/dsmc-gpu/bin/python}
FULLSTATE=${DVM_RESTART_FULLSTATE:?DVM_RESTART_FULLSTATE is required}
REPORT=${DVM_REPAIR_PREFLIGHT_REPORT:?DVM_REPAIR_PREFLIGHT_REPORT is required}

cd "$REPO_ROOT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[start] $(date -Is)"
echo "[job] ${SLURM_JOB_ID:-none} on ${SLURMD_NODENAME:-unknown}"
echo "[git] $(git rev-parse HEAD)"
echo "[fullstate] $FULLSTATE"
nvidia-smi

"$PYTHON_EXE" -m unittest \
  tests.test_dvm_variable_tau \
  tests.test_dvm_shakhov

# A small spatial chunk keeps the one-step audit within ordinary GPU memory.
"$PYTHON_EXE" dvm/scripts/diagnose_m3_shakhov_positivity.py \
  --fullstate "$FULLSTATE" \
  --out "$REPORT" \
  --device cuda \
  --dtype float64 \
  --cfl 0.75 \
  --x-chunk 64 \
  --corr-iters 5

echo "[report] $REPORT"
echo "[done] $(date -Is)"
