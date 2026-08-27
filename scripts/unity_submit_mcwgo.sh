#!/bin/bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: bash scripts/unity_submit_mcwgo.sh /project/pi_roohie_umass_edu/BGK_shock" >&2
  exit 2
fi

BGK_ROOT="$(cd "$1" && pwd)"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_PY=/work/pi_roohie_umass_edu/roohie_umass_edu/.conda/envs/dde-tf/bin/python
PYTHON_BIN="${KGFR_PYTHON:-$DEFAULT_PY}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  PYTHON_BIN="$(command -v python)"
fi

cd "$REPO_ROOT"
MANIFEST="$REPO_ROOT/data/unity_mcwgo_manifest.json"
CONFIG="$REPO_ROOT/configs/mcwgo.unity.generated.json"
mkdir -p data configs logs/mcwgo runs/mcwgo

"$PYTHON_BIN" scripts/make_full_mach_manifest.py \
  --bgk-root "$BGK_ROOT" \
  --output "$MANIFEST" \
  --tags M1p5,M2,M2p5,M3,M4,M5,M6,M8,M12

"$PYTHON_BIN" - "$REPO_ROOT/configs/mcwgo.example.json" "$MANIFEST" "$CONFIG" <<'PY'
import json
import sys
from pathlib import Path

template = json.loads(Path(sys.argv[1]).read_text())
manifest = json.loads(Path(sys.argv[2]).read_text())
names = [item["name"] for item in manifest["cases"]]
expected = ["M1p5", "M2", "M2p5", "M3", "M4", "M5", "M6", "M8", "M12"]
if names != expected:
    raise SystemExit(f"Expected authoritative cases {expected}, found {names}")
for case in manifest["cases"]:
    if case.get("moment_path") is None:
        raise SystemExit(f"Missing high-moment file for {case['name']}")
template["manifest_path"] = str(Path(sys.argv[2]).resolve())
template["output_dir"] = str((Path.cwd() / "runs" / "mcwgo").resolve())
Path(sys.argv[3]).write_text(json.dumps(template, indent=2) + "\n")
print(f"[mcwgo] wrote {Path(sys.argv[3]).resolve()}")
PY

HOLDOUT_COUNT="$($PYTHON_BIN -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["holdout_cases"]))' "$CONFIG")"
if [[ "$HOLDOUT_COUNT" -lt 1 ]]; then
  echo "No MCWGO holdouts configured" >&2
  exit 2
fi

SMOKE_JOB="$(sbatch --parsable \
  --export="ALL,KGFR_REPO_ROOT=$REPO_ROOT,KGFR_PYTHON=$PYTHON_BIN" \
  slurm/smoke.slurm)"

MCWGO_JOB="$(sbatch --parsable \
  --dependency="afterok:$SMOKE_JOB" \
  --array="0-$((HOLDOUT_COUNT - 1))%1" \
  --export="ALL,KGFR_REPO_ROOT=$REPO_ROOT,KGFR_PYTHON=$PYTHON_BIN,MCWGO_CONFIG=$CONFIG" \
  slurm/mcwgo_fold_array.slurm)"

SUMMARY_JOB="$(sbatch --parsable \
  --dependency="afterok:$MCWGO_JOB" \
  --export="ALL,KGFR_REPO_ROOT=$REPO_ROOT,KGFR_PYTHON=$PYTHON_BIN" \
  slurm/mcwgo_summarize.slurm)"

echo "MCWGO_CONFIG=$CONFIG"
echo "Submitted software smoke test: $SMOKE_JOB"
echo "Submitted MCWGO fold array:   $MCWGO_JOB"
echo "Submitted summary job:        $SUMMARY_JOB"
echo "Monitor: squeue -j $SMOKE_JOB,$MCWGO_JOB,$SUMMARY_JOB"
echo "Logs:    $REPO_ROOT/logs/mcwgo"
echo "Output:  $REPO_ROOT/runs/mcwgo/summary/comparison.{csv,json,png}"
