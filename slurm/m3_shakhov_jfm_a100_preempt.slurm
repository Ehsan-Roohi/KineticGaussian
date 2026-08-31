#!/bin/bash
#SBATCH --job-name=m3-shk-a100p
#SBATCH --partition=gpu,gpu-preempt
#SBATCH --qos=long
#SBATCH --gpus=1
#SBATCH --constraint=vram80
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=1-00:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --open-mode=append
#SBATCH --mail-user=roohie@umass.edu
#SBATCH --mail-type=BEGIN,END,FAIL,REQUEUE,TIME_LIMIT_80
#SBATCH --output=logs/dvm/m3_shakhov_preempt_%A.out
#SBATCH --error=logs/dvm/m3_shakhov_preempt_%A.err

set -euo pipefail

REPO_ROOT=${KGFR_REPO_ROOT:-/project/pi_roohie_umass_edu/github_sync/KineticGaussian-shakhov-jfm}
PYTHON_EXE=${DVM_PYTHON:-/work/pi_roohie_umass_edu/roohie_umass_edu/.conda/envs/dsmc-gpu/bin/python}
OUTPUT_ROOT=${KGFR_RESULTS_ROOT:-/project/pi_roohie_umass_edu/KineticGaussian_results/m3_shakhov_jfm_a100_preempt_manual}
CHECKPOINT_EVERY=${DVM_CHECKPOINT_EVERY:-3000}

cd "$REPO_ROOT"
mkdir -p logs/dvm "$OUTPUT_ROOT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export MPLBACKEND=Agg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "[start] $(date -Is)"
echo "[job] ${SLURM_JOB_ID:-none} restart_count=${SLURM_RESTART_COUNT:-0} on ${SLURMD_NODENAME:-unknown}"
echo "[partitions] requested gpu,gpu-preempt; allocated ${SLURM_JOB_PARTITION:-unknown}"
echo "[physics] Shakhov Pr=2/3; phi=0.5; local tau=mu/p"
echo "[viscosity] mu/mu1=(T/T1)^0.5"
echo "[relaxation] tau/tau1=(T/T1)^0.5*(p1/p)"
echo "[checkpoint] every $CHECKPOINT_EVERY steps plus USR1/TERM; atomic full distribution"
echo "[git] $(git rev-parse HEAD)"

GPU_NAME=$(
  "$PYTHON_EXE" -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
)
echo "[gpu] $GPU_NAME"
if [[ "$GPU_NAME" != *A100* ]]; then
  echo "[fatal] This workflow requires an NVIDIA A100; got: $GPU_NAME" >&2
  exit 10
fi
nvidia-smi

RUNNER_PID=""
REQUEUE_REQUESTED=0
REQUEUE_SIGNAL=""

request_checkpoint_and_requeue() {
  local received_signal=$1
  if [[ "$REQUEUE_REQUESTED" -eq 0 ]]; then
    REQUEUE_REQUESTED=1
    REQUEUE_SIGNAL=$received_signal
    echo "[signal] $received_signal received; requesting a safe checkpoint" >&2
    if [[ -n "$RUNNER_PID" ]] && kill -0 "$RUNNER_PID" 2>/dev/null; then
      kill -USR1 "$RUNNER_PID" 2>/dev/null || true
    fi
  fi
}

trap 'request_checkpoint_and_requeue USR1' USR1
trap 'request_checkpoint_and_requeue TERM' TERM

set +e
"$PYTHON_EXE" dvm/scripts/run_m3_shakhov_jfm.py \
  --python "$PYTHON_EXE" \
  --device cuda \
  --profile-name a100-preempt \
  --x-chunk 256 \
  --checkpoint-every "$CHECKPOINT_EVERY" \
  --resume-auto \
  --output-root "$OUTPUT_ROOT" &
RUNNER_PID=$!

# A trapped signal interrupts Bash's wait while the child is still saving.
# Keep waiting until the Python runner has actually reached a safe exit.
while true; do
  wait "$RUNNER_PID"
  RUNNER_RC=$?
  if kill -0 "$RUNNER_PID" 2>/dev/null; then
    continue
  fi
  break
done
set -e

CHECKPOINT="$OUTPUT_ROOT/m3_shakhov_pr2over3_phi0p5/a100-preempt/m3_shakhov_pr2over3_phi0p5_restart.npz"
FINAL_MOMENTS="$OUTPUT_ROOT/m3_shakhov_pr2over3_phi0p5/a100-preempt/m3_shakhov_pr2over3_phi0p5_moments.npz"

if [[ "$REQUEUE_REQUESTED" -eq 1 || "$RUNNER_RC" -eq 75 ]]; then
  if [[ -s "$CHECKPOINT" ]]; then
    echo "[checkpoint ready] $CHECKPOINT ($(du -h "$CHECKPOINT" | awk '{print $1}'))"
  elif [[ -s "$FINAL_MOMENTS" ]]; then
    echo "[resume ready] final moments exist; only post-processing remains"
  else
    echo "[checkpoint warning] no checkpoint yet; requeued attempt will restart from step 0" >&2
  fi
  echo "[requeue] signal=${REQUEUE_SIGNAL:-solver-request} job=$SLURM_JOB_ID at $(date -Is)"
  if scontrol requeue "$SLURM_JOB_ID"; then
    exit 0
  fi
  echo "[fatal] scontrol requeue failed for $SLURM_JOB_ID" >&2
  exit 76
fi

if [[ "$RUNNER_RC" -ne 0 ]]; then
  echo "[fatal] workflow exited with code $RUNNER_RC" >&2
  exit "$RUNNER_RC"
fi

echo "[done] $(date -Is)"
