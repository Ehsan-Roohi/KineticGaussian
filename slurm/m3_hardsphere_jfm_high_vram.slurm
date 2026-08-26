#!/bin/bash
#SBATCH --job-name=m3-hs-hi
#SBATCH --partition=gpu
#SBATCH --qos=long
#SBATCH --gpus=1
#SBATCH --constraint=vram80
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --mail-type=END,FAIL,TIME_LIMIT_80

set -euo pipefail

REPO_ROOT=${KGFR_REPO_ROOT:-/project/pi_roohie_umass_edu/github_sync/KineticGaussian}
PYTHON_EXE=${DVM_PYTHON:-/work/pi_roohie_umass_edu/roohie_umass_edu/.conda/envs/dsmc-gpu/bin/python}
OUTPUT_ROOT=${KGFR_RESULTS_ROOT:-/project/pi_roohie_umass_edu/KineticGaussian_results}

cd "$REPO_ROOT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[start] $(date -Is)"
echo "[profile] high-vram; x_chunk=256; M3; phi=0.5; local tau=mu/p"
echo "[git] $(git rev-parse HEAD)"
"$PYTHON_EXE" -c 'import torch; print("[torch]", torch.__version__, "cuda=", torch.cuda.is_available(), "device=", torch.cuda.get_device_name(0))'
nvidia-smi || true

"$PYTHON_EXE" dvm/scripts/run_m3_hardsphere_jfm.py \
  --profile high-vram \
  --python "$PYTHON_EXE" \
  --output-root "$OUTPUT_ROOT"

echo "[done] $(date -Is)"
