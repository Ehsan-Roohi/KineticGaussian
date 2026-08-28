#!/bin/bash
set -euo pipefail

REPO_ROOT=${KGFR_REPO_ROOT:-/project/pi_roohie_umass_edu/github_sync/KineticGaussian-shakhov-jfm}
RESULTS_BASE=${KGFR_RESULTS_BASE:-/project/pi_roohie_umass_edu/KineticGaussian_results}
MAIL_USER=${DVM_MAIL_USER:-roohie@umass.edu}

cd "$REPO_ROOT"
mkdir -p logs/dvm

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

REPORT=$(
  find "$RESULTS_BASE" -type f \
    -name m3_shakhov_repair_preflight.json \
    -printf '%T@ %p\n' 2>/dev/null \
    | sort -nr | head -n 1 | cut -d' ' -f2-
)
if [[ -z "$REPORT" || ! -s "$REPORT" ]]; then
  echo "No completed Shakhov repair preflight report was found" >&2
  exit 5
fi
python3 -c \
  'import json,sys; report=json.load(open(sys.argv[1])); assert report["status"] == "PASS", report' \
  "$REPORT"

RUN_TAG=${DVM_RUN_TAG:-$(date -u +%Y%m%dT%H%M%SZ)}
OUTPUT_ROOT="$RESULTS_BASE/m3_shakhov_standard_jfm_$RUN_TAG"
mkdir -p "$OUTPUT_ROOT"

JOB=$(
  sbatch --parsable \
    --mail-user="$MAIL_USER" \
    --mail-type=BEGIN,END,FAIL,TIME_LIMIT_80 \
    --export=ALL,KGFR_REPO_ROOT="$REPO_ROOT",KGFR_RESULTS_ROOT="$OUTPUT_ROOT" \
    slurm/m3_shakhov_jfm_standard_gpu.slurm
)

echo "[production_job] $JOB"
echo "[email] $MAIL_USER"
echo "[repo] $REPO_ROOT"
echo "[commit] $(git rev-parse HEAD)"
echo "[accepted_preflight] $REPORT"
echo "[output_root] $OUTPUT_ROOT"
echo "[watch] squeue -j $JOB -o '%.18i %.24j %.12T %.12M %.12l %.30R'"
