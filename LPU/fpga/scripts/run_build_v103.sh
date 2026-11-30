#!/bin/bash
# run_build_v103.sh — build the ZCU102 bitstream v103 (FSA on real memory, 50 MHz system clock).
#
#   fpga/scripts/run_build_v103.sh validate    # block design + source parse only (a few minutes)
#   fpga/scripts/run_build_v103.sh             # full build: synth, implementation, bitstream (hours)
#   fpga/scripts/run_build_v103.sh --bg        # full build detached from the terminal, log in vivado_v103_build.log
#
# Output: lpu_zcu102_v103.bit / .ltx / .mmi in the repo root.
# Inputs come from Bazel (bazel-bin); override with BAZEL_BIN / BAZEL_OUT if bazel-bin does not resolve
# on this machine.  Needs ~16 GB RAM and ~30 GB disk.
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

VIVADO_SETTINGS=${VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.2/settings64.sh}
[ -f "$VIVADO_SETTINGS" ] && source "$VIVADO_SETTINGS"
command -v vivado >/dev/null || { echo "vivado not on PATH (set VIVADO_SETTINGS)"; exit 1; }

# The repo's bazel-bin symlink follows the LAST bazel invocation: after a firmware build it points at the
# k8-fastbuild-ST-* tree, which has no fpga/build.* outputs, and build_v103.tcl stops with
# "Missing build input: fusesoc staged src".  Use the k8-fastbuild tree of the Bazel output base that
# belongs to this checkout instead.
STAGED=fpga/build.build_chip_zcu102_bitstream_highmem_rom/com.google.lpu_fpga_chip_zcu102_0.1/synth-vivado/src
if [ -z "${BAZEL_BIN:-}" ] && [ ! -d "$REPO/bazel-bin/$STAGED" ]; then
  for cand in /data/*/.cache/bazel-cache/xdg/bazel/_bazel_*/*/execroot/lpu_hw "$HOME"/.cache/bazel/_bazel_*/*/execroot/lpu_hw; do
    # execroot/lpu_hw/<pkg> are symlinks into the source tree: pick the one that points at THIS checkout
    [ -d "$cand/bazel-out/k8-fastbuild/bin/$STAGED" ] && [ "$(readlink "$cand/hdl" 2>/dev/null)" = "$REPO/hdl" ] || continue
    export BAZEL_OUT="$cand/bazel-out"
    export BAZEL_BIN="$cand/bazel-out/k8-fastbuild/bin"
    echo "using Bazel outputs from $BAZEL_BIN"
    break
  done
fi
if [ -z "${BAZEL_BIN:-}" ] && [ ! -d "$REPO/bazel-bin/$STAGED" ]; then
  echo "No Bazel output with the staged FPGA sources found for this checkout."
  echo "Set BAZEL_BIN=<output_base>/execroot/lpu_hw/bazel-out/k8-fastbuild/bin and BAZEL_OUT=<output_base>/execroot/lpu_hw/bazel-out,"
  echo "or run the bazel builds listed at the top of build_v103.tcl."
  exit 1
fi

MODE=${1:-full}
case "$MODE" in
  validate)
    exec vivado -mode batch -nojournal -nolog -source fpga/scripts/build_v103.tcl -tclargs validate_only ;;
  --bg)
    LOG="$REPO/vivado_v103_build.log"
    setsid nohup vivado -mode batch -nojournal -nolog -source fpga/scripts/build_v103.tcl > "$LOG" 2>&1 < /dev/null &
    echo "started (pid $!), log: $LOG"
    echo "watch:  tail -f $LOG        stop:  kill $!"
    ;;
  full|"")
    exec vivado -mode batch -nojournal -nolog -source fpga/scripts/build_v103.tcl ;;
  *) echo "usage: $0 [validate|--bg]"; exit 2 ;;
esac
