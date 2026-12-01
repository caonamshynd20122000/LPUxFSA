#!/usr/bin/env bash
set -euo pipefail

cd /data/namcv10/LPU
export TARGET_FREQ_MHZ="${TARGET_FREQ_MHZ:-100}"
export BIT_REV="${BIT_REV:-v108_beta_hephaestus}"
export MAX_THREADS="${MAX_THREADS:-8}"
export BUILD_JOBS="${BUILD_JOBS:-2}"

VIVADO="/tools/Xilinx/Vivado/2024.2/bin/vivado"
TCL="fpga/scripts/build_vcu118_v330.tcl"

if [ "${1:-validate}" = "validate" ]; then
  exec "${VIVADO}" -mode batch -nojournal -nolog -source "${TCL}" -tclargs validate_only
elif [ "${1:-}" = "build" ]; then
  exec "${VIVADO}" -mode batch -nojournal -nolog -source "${TCL}"
else
  echo "Usage: $0 [validate|build]" >&2
  exit 1
fi
