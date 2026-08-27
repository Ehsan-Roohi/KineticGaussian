#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 INPUT.in [OUTPUT_DIR]" >&2
  exit 2
fi
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAVITY_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
INPUT="$(realpath "$1")"
OUTPUT="${2:-$CAVITY_DIR/runs/$(basename "$INPUT" .in)}"
if [[ ! -x "$CAVITY_DIR/bin/dvm2d_cavity_shakhov" ]]; then
  "$SCRIPT_DIR/build.sh"
fi
mkdir -p "$OUTPUT"
cp "$INPUT" "$OUTPUT/dvm_cavity.in"
(
  cd "$OUTPUT"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
  export OMP_PROC_BIND="${OMP_PROC_BIND:-spread}"
  export OMP_PLACES="${OMP_PLACES:-cores}"
  "$CAVITY_DIR/bin/dvm2d_cavity_shakhov" 2>&1 | tee stdout.log
)
echo "Outputs: $OUTPUT"
