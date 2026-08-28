#!/bin/bash
set -euo pipefail

REPO_ROOT=${KGFR_REPO_ROOT:-/project/pi_roohie_umass_edu/github_sync/KineticGaussian-shakhov-jfm}
RESULTS_BASE=${KGFR_RESULTS_BASE:-/project/pi_roohie_umass_edu/KineticGaussian_results}
MAIL_USER=${DVM_MAIL_USER:-roohie@umass.edu}
PRODUCTION_SLURM=${DVM_PRODUCTION_SLURM:-slurm/m3_shakhov_jfm_standard_gpu.slurm}
RUN_TAG=${DVM_RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
OUTPUT_ROOT="$RESULTS_BASE/m3_shakhov_jfm_$RUN_TAG"

cd "$REPO_ROOT"
mkdir -p logs/dvm "$OUTPUT_ROOT"

EXPECTED_BRANCH=agent/m3-shakhov-jfm-validation
CURRENT_BRANCH=$(git branch --show-current)
if [[ "$CURRENT_BRANCH" != "$EXPECTED_BRANCH" ]]; then
  echo "Expected branch $EXPECTED_BRANCH; found $CURRENT_BRANCH" >&2
  exit 3
fi
if [[ -n "$(git status --short)" ]]; then
  echo "Refusing to submit from a dirty worktree: $REPO_ROOT" >&2
  git status --short >&2
  exit 4
fi
if [[ ! -f "$PRODUCTION_SLURM" ]]; then
  echo "Production Slurm file not found: $PRODUCTION_SLURM" >&2
  exit 5
fi

JOB_ID=$(
  sbatch --parsable \
    --mail-user="$MAIL_USER" \
    --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80 \
    --export=ALL,KGFR_REPO_ROOT="$REPO_ROOT",KGFR_RESULTS_ROOT="$OUTPUT_ROOT" \
    "$PRODUCTION_SLURM"
)

echo "[submitted] job_id=$JOB_ID"
echo "[email] $MAIL_USER (BEGIN, END, FAIL, TIME_LIMIT_80)"
echo "[repo] $REPO_ROOT"
echo "[commit] $(git rev-parse HEAD)"
echo "[output_root] $OUTPUT_ROOT"
echo "[production_slurm] $PRODUCTION_SLURM"
echo "[logs] $REPO_ROOT/logs/dvm (job $JOB_ID)"
echo "[status] squeue -j $JOB_ID -o '%.18i %.12T %.12M %.12l %.30R'"
