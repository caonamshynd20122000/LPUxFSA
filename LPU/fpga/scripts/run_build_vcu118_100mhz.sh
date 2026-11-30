#!/bin/bash
# run_build_vcu118_100mhz.sh — Build LPU v3.2.0 VCU118 bitstream @ 100 MHz (or TARGET_FREQ_MHZ)
#
# Usage (from /data/namcv10/LPU):
#   fpga/scripts/run_build_vcu118_100mhz.sh validate       # BD + RTL validation only (~30s)
#   fpga/scripts/run_build_vcu118_100mhz.sh                # Full 100 MHz build (foreground)
#   fpga/scripts/run_build_vcu118_100mhz.sh --bg           # Full 100 MHz build (background + log)
#   TARGET_FREQ_MHZ=75 fpga/scripts/run_build_vcu118_100mhz.sh --bg   # 75 MHz fallback
set -eu
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"

TARGET_FREQ_MHZ=${TARGET_FREQ_MHZ:-100}
export TARGET_FREQ_MHZ

VIVADO_SETTINGS=${VIVADO_SETTINGS:-/tools/Xilinx/Vivado/2024.2/settings64.sh}
[ -f "$VIVADO_SETTINGS" ] && source "$VIVADO_SETTINGS"
command -v vivado >/dev/null || { echo "vivado not on PATH (set VIVADO_SETTINGS)"; exit 1; }

STAGED=fpga/build.build_chip_zcu102_bitstream_highmem_rom/com.google.lpu_fpga_chip_zcu102_0.1/synth-vivado/src
if [ -z "${BAZEL_BIN:-}" ] && [ ! -d "$REPO/bazel-bin/$STAGED" ]; then
  for cand in /data/*/.cache/bazel-cache/xdg/bazel/_bazel_*/*/execroot/lpu_hw "$HOME"/.cache/bazel/_bazel_*/*/execroot/lpu_hw; do
    [ -d "$cand/bazel-out/k8-fastbuild/bin/$STAGED" ] && [ "$(readlink "$cand/hdl" 2>/dev/null)" = "$REPO/hdl" ] || continue
    export BAZEL_OUT="$cand/bazel-out"
    export BAZEL_BIN="$cand/bazel-out/k8-fastbuild/bin"
    echo "using Bazel outputs from $BAZEL_BIN"
    break
  done
fi

MODE=${1:-full}
case "$MODE" in
  validate)
    exec vivado -mode batch -nojournal -nolog -source fpga/scripts/build_vcu118_100mhz.tcl -tclargs validate_only ;;
  --bg)
    LOG="$REPO/vivado_vcu118_${TARGET_FREQ_MHZ}mhz_build.log"
    setsid nohup vivado -mode batch -nojournal -nolog -source fpga/scripts/build_vcu118_100mhz.tcl > "$LOG" 2>&1 < /dev/null &
    echo "started VCU118 ${TARGET_FREQ_MHZ} MHz build (pid $!), log: $LOG"
    echo "watch:  tail -f $LOG        stop:  kill $!"
    ;;
  full|"")
    exec vivado -mode batch -nojournal -nolog -source fpga/scripts/build_vcu118_100mhz.tcl ;;
  *)
    echo "usage: $0 [validate|--bg]"; exit 2 ;;
esac
