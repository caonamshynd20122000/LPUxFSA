#!/bin/bash
# Whole-SoC regression for the FSA 32x32 INT8 array with Xilinx DSP48E2 unisims_ver + glbl.v
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export REPO
export BAZEL_BIN=${BAZEL_BIN:-$REPO/bazel-bin}
B=${1:-${TMPDIR:-/tmp}/soc_fsa32_sim}
mkdir -p "$B"; cd "$B"
SUM=$B/summary.txt
: > "$SUM"
say() { echo "$@" | tee -a "$SUM"; }

say "== environment"
say "date:      $(date)"
say "host:      $(hostname)"
say "REPO:      $REPO"
say "BAZEL_BIN: $BAZEL_BIN"
say "xsim:      $(command -v xsim || echo 'NOT FOUND (source Vivado settings64.sh first)')"
command -v xvlog >/dev/null 2>&1 || { say "xvlog not on PATH"; exit 1; }
SUB=fpga/build.build_chip_zcu102_bitstream_highmem_rom/com.google.lpu_fpga_chip_zcu102_0.1/synth-vivado/src
for c in "$BAZEL_BIN" "$REPO/bazel-out/k8-fastbuild/bin" "$(dirname "$(dirname "$BAZEL_BIN")")/k8-fastbuild/bin"; do
  if [ -f "$c/hdl/chisel/src/bus/Axi2TLUL.sv" ]; then BAZEL_BIN=$c; break; fi
done
export BAZEL_BIN
PRIM=$BAZEL_BIN/$SUB
if [ ! -d "$PRIM" ] && [ -d "$REPO/.gs_cache_v103_src" ]; then
  PRIM="$REPO/.gs_cache_v103_src"
fi
say "BAZEL_BIN used: $BAZEL_BIN"
say "PRIM used:      $PRIM"
if [ ! -d "$PRIM" ]; then
  say "ERROR: $PRIM does not exist -> set BAZEL_BIN or populate .gs_cache_v103_src"; exit 1
fi
say "fsa dir:   $(ls "$REPO"/hdl/verilog/fsa/*.sv "$REPO"/hdl/verilog/fsa/*.v 2>/dev/null | wc -l) files, $(ls "$REPO"/hdl/verilog/fsa | grep -c Int8MacUnit) Int8MacUnit (must be 1 for the 32x32 INT8 build)"
[ -f "$REPO/hdl/verilog/fsa/Int8MacUnit.sv" ] || { say "ERROR: hdl/verilog/fsa is not the INT8 build"; exit 1; }

subst() { sed -e "s#\${BAZEL_BIN}/$SUB#$PRIM#g" -e "s#\${BAZEL_BIN}#$BAZEL_BIN#g" -e "s#\${REPO}#$REPO#g" "$1"; }
subst "$REPO/fpga/sim/soc_fsa_incs.in" > soc_fsa_incs
subst "$REPO/fpga/sim/soc_fsa_files.f.in" | grep -v '/hdl/verilog/fsa/' > soc_fsa_files.f
ls "$REPO"/hdl/verilog/fsa/*.sv "$REPO"/hdl/verilog/fsa/*.v >> soc_fsa_files.f
if [ "$(wc -l < soc_fsa_files.f)" -lt 100 ] || grep -q '\${' soc_fsa_files.f soc_fsa_incs; then
  say "ERROR: file list looks wrong ($(wc -l < soc_fsa_files.f) lines, unresolved \${...}); see $B/soc_fsa_files.f"; exit 1
fi

say "== compile"
xvlog -sv --relax -d SYNTHESIS -d XSIM --work work $(sed 's/^/-i /' soc_fsa_incs | tr '\n' ' ') -f soc_fsa_files.f > xvlog_lib.log 2>&1 \
  || { say "xvlog (lib) failed:"; grep -E "ERROR" xvlog_lib.log | head -20 | tee -a "$SUM"; exit 1; }
xvlog -sv --relax --work work $REPO/fpga/rtl/fsa_axi_adapter.sv $REPO/fpga/rtl/axi4_arb2.sv $REPO/fpga/sim/tb_soc_fsa32_mem.sv /tools/Xilinx/Vivado/2024.2/data/verilog/src/glbl.v > xvlog_tb.log 2>&1 \
  || { say "xvlog (tb) failed:"; grep -E "ERROR" xvlog_tb.log | head -20 | tee -a "$SUM"; exit 1; }
grep -E "does not have a parameter|VRFC 10-3380" xvlog_*.log | head -3 | tee -a "$SUM"
xelab -debug off --relax --timescale 1ns/1ps -L work -L unisims_ver tb_soc_fsa32_mem glbl -s snap > xelab.log 2>&1 \
  || { say "xelab failed:"; grep -E "ERROR" xelab.log | head -20 | tee -a "$SUM"; exit 1; }
say "compile + elaborate OK"
[ "${COMPILE_ONLY:-0}" = 1 ] && exit 0

fail=0; n=0
run() {
  local nkt=$1 mr=$2 lat=$3; shift 3; n=$((n+1))
  local tag=""; [ $# -gt 0 ] && tag=_$(echo "$*" | tr -c 'A-Za-z0-9\n' '_')
  local log=case_nkt${nkt}_mr${mr}_lat${lat}${tag}.log
  local t0=$SECONDS
  timeout 3600 xsim snap -runall -testplusarg NKT=$nkt -testplusarg MR=$mr -testplusarg LAT=$lat "$@" > "$log" 2>&1
  local res; res=$(grep -E "^RESULT" "$log" | head -1)
  if echo "$res" | grep -q PASS; then st=PASS; else st=FAIL; fail=$((fail+1)); fi
  say "$st nkt=$nkt mr=$mr lat=$lat $* ($((SECONDS-t0)) s) | ${res:-no RESULT line, see $log}"
  if [ $st = FAIL ]; then grep -E "TIMEOUT|ERROR|mismatch|C\[|row |bresp|rresp|expected" "$log" | head -12 | sed 's/^/    /' | tee -a "$SUM"; fi
}
say "== simulation"
if [ "${QUICK:-0}" = 1 ]; then
  run 1 32 4; run 2 1 4; run 2 32 0
else
  run 1 32 4
  run 1 1 4
  run 2 32 0
  run 2 32 12
  run 2 1 4
  run 4 5 4
  run 8 1 4
  run 8 32 4
fi
say "== done: $n cases, $fail failures"
exit $fail
