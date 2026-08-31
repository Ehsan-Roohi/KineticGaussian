#!/bin/bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "Usage: bash scripts/unity_submit_m3_shakhov_repair_validation.sh FULLSTATE_NPZ" >&2
  exit 2
fi

REPO_ROOT=${KGFR_REPO_ROOT:-/project/pi_roohie_umass_edu/github_sync/KineticGaussian-shakhov-jfm}
RESULTS_BASE=${KGFR_RESULTS_BASE:-/project/pi_roohie_umass_edu/KineticGaussian_results}
MAIL_USER=${DVM_MAIL_USER:-roohie@umass.edu}
PREFLIGHT_SLURM=${DVM_PREFLIGHT_SLURM:-slurm/m3_shakhov_repair_preflight_standard_gpu.slurm}
PRODUCTION_SLURM=${DVM_PRODUCTION_SLURM:-slurm/m3_shakhov_jfm_standard_gpu.slurm}
PREFLIGHT_ONLY=${DVM_PREFLIGHT_ONLY:-0}
FULLSTATE=$1
RUN_TAG=${DVM_RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
OUTPUT_ROOT="$RESULTS_BASE/m3_shakhov_repair_jfm_$RUN_TAG"
PREFLIGHT_REPORT="$OUTPUT_ROOT/preflight/m3_shakhov_repair_preflight.json"

cd "$REPO_ROOT"
mkdir -p logs/dvm "$OUTPUT_ROOT/preflight"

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
if [[ ! -s "$FULLSTATE" ]]; then
  echo "Fullstate not found or empty: $FULLSTATE" >&2
  exit 5
fi
if [[ ! -f "$PREFLIGHT_SLURM" ]]; then
  echo "Preflight Slurm file not found: $PREFLIGHT_SLURM" >&2
  exit 6
fi
if [[ ! -f "$PRODUCTION_SLURM" ]]; then
  echo "Production Slurm file not found: $PRODUCTION_SLURM" >&2
  exit 7
fi
if [[ "$PREFLIGHT_ONLY" != 0 && "$PREFLIGHT_ONLY" != 1 ]]; then
  echo "DVM_PREFLIGHT_ONLY must be 0 or 1; found: $PREFLIGHT_ONLY" >&2
  exit 8
fi

PREFLIGHT_JOB=$(
  sbatch --parsable \
    --mail-user="$MAIL_USER" \
    --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80 \
    --export=ALL,KGFR_REPO_ROOT="$REPO_ROOT",DVM_RESTART_FULLSTATE="$FULLSTATE",DVM_REPAIR_PREFLIGHT_REPORT="$PREFLIGHT_REPORT" \
    "$PREFLIGHT_SLURM"
)

if [[ "$PREFLIGHT_ONLY" == 1 ]]; then
  echo "[preflight_job] $PREFLIGHT_JOB"
  echo "[production_job] not submitted (preflight-only mode)"
  echo "[email] $MAIL_USER"
  echo "[repo] $REPO_ROOT"
  echo "[commit] $(git rev-parse HEAD)"
  echo "[source_fullstate] $FULLSTATE"
  echo "[preflight_slurm] $PREFLIGHT_SLURM"
  echo "[preflight_report] $PREFLIGHT_REPORT"
  echo "[output_root] $OUTPUT_ROOT"
  echo "[watch] squeue -j $PREFLIGHT_JOB -o '%.18i %.24j %.12T %.12M %.12l %.30R'"
  exit 0
fi

PRODUCTION_JOB=$(
  sbatch --parsable \
    --dependency="afterok:$PREFLIGHT_JOB" \
    --mail-user="$MAIL_USER" \
    --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80 \
    --export=ALL,KGFR_REPO_ROOT="$REPO_ROOT",KGFR_RESULTS_ROOT="$OUTPUT_ROOT" \
    "$PRODUCTION_SLURM"
)

echo "[preflight_job] $PREFLIGHT_JOB"
echo "[production_job] $PRODUCTION_JOB (afterok:$PREFLIGHT_JOB)"
echo "[email] $MAIL_USER"
echo "[repo] $REPO_ROOT"
echo "[commit] $(git rev-parse HEAD)"
echo "[source_fullstate] $FULLSTATE"
echo "[preflight_slurm] $PREFLIGHT_SLURM"
echo "[production_slurm] $PRODUCTION_SLURM"
echo "[preflight_report] $PREFLIGHT_REPORT"
echo "[output_root] $OUTPUT_ROOT"
echo "[watch] squeue -j $PREFLIGHT_JOB,$PRODUCTION_JOB -o '%.18i %.24j %.12T %.12M %.12l %.30R'"
