#!/bin/bash
#SBATCH --job-name=m3-shk-gpu
#SBATCH --partition=gpu
#SBATCH --qos=long
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3-00:00:00
#SBATCH --mail-user=roohie@umass.edu
#SBATCH --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80
#SBATCH --output=logs/dvm/m3_shakhov_standard_%A.out
#SBATCH --error=logs/dvm/m3_shakhov_standard_%A.err

set -euo pipefail

REPO_ROOT=${KGFR_REPO_ROOT:-/project/pi_roohie_umass_edu/github_sync/KineticGaussian-shakhov-jfm}
PYTHON_EXE=${DVM_PYTHON:-/work/pi_roohie_umass_edu/roohie_umass_edu/.conda/envs/dsmc-gpu/bin/python}
OUTPUT_ROOT=${KGFR_RESULTS_ROOT:-/project/pi_roohie_umass_edu/KineticGaussian_results/m3_shakhov_jfm_standard_manual}

cd "$REPO_ROOT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[start] $(date -Is)"
echo "[job] ${SLURM_JOB_ID:-none} on ${SLURMD_NODENAME:-unknown}"
echo "[physics] Shakhov Pr=2/3; phi=0.5; local tau=mu/p"
echo "[viscosity] mu/mu1=(T/T1)^0.5"
echo "[relaxation] tau/tau1=(T/T1)^0.5*(p1/p)"
echo "[positivity] four-moment exponential reprojection"
echo "[git] $(git rev-parse HEAD)"

GPU_NAME=$(
  "$PYTHON_EXE" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
)
echo "[gpu] $GPU_NAME"
nvidia-smi

"$PYTHON_EXE" dvm/scripts/run_m3_shakhov_jfm.py \
  --python "$PYTHON_EXE" \
  --device cuda \
  --profile-name standard-gpu \
  --x-chunk 64 \
  --output-root "$OUTPUT_ROOT"

echo "[done] $(date -Is)"
