#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CAVITY_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
mkdir -p "$CAVITY_DIR/bin"
gfortran -O3 -fopenmp -ffree-line-length-none \
  "$CAVITY_DIR/src/dvm2d_cavity_shakhov.f90" \
  -o "$CAVITY_DIR/bin/dvm2d_cavity_shakhov"
echo "$CAVITY_DIR/bin/dvm2d_cavity_shakhov"
