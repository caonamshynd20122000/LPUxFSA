#!/bin/bash
# Whole-SoC regression for the FSA 32x32 INT8 array:
#   AXI4FSA -> fsa_axi_adapter -> axi4_arb2 -> Chisel crossbar -> SRAM / DDR4 model
# Runs the same instruction sequence as fsa_gemm_ktiles() (sw/systolic/fsa_driver.h) and compares C with an INT8 reference.
#
# Usage: bash fpga/scripts/run_soc_fsa32_mem_test.sh [build_dir]
#   env: BAZEL_BIN  (default $REPO/bazel-bin; set it if that symlink does not resolve on this machine, e.g.
#                    BAZEL_BIN=<output_base>/execroot/lpu_hw/bazel-out/k8-fastbuild-ST-368ad21e680f/bin)
#        QUICK=1    run only 3 cases (smoke)
#        COMPILE_ONLY=1  stop after xvlog + xelab (no simulation)
#        PARTIAL=1  also run DMAROWS=MR cases (8, 16, 4, 3 rows) to characterise the partial-row DMA problem
#        SKIP_STREAM=1  skip the firmware-vs-testbench instruction-stream diff (needs gcc + python3 + numpy)
# Needs: Vivado xsim on PATH (source /tools/Xilinx/Vivado/2024.2/settings64.sh) and the Bazel-generated inputs that build_v10x.tcl uses.
#
# Output: <build_dir>/summary.txt (send this file back), plus one log per case: <build_dir>/case_*.log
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
# bazel-bin may point at the "-ST-<hash>" configuration; the FuseSoC output lives under plain k8-fastbuild/bin
for c in "$BAZEL_BIN" "$(dirname "$(dirname "$BAZEL_BIN")")/k8-fastbuild/bin" "$REPO/bazel-out/k8-fastbuild/bin"; do
  if [ -d "$c/$SUB" ]; then BAZEL_BIN=$c; break; fi
done
export BAZEL_BIN
PRIM=$BAZEL_BIN/$SUB
say "BAZEL_BIN used: $BAZEL_BIN"
if [ ! -d "$PRIM" ]; then
  say "ERROR: $PRIM does not exist -> set BAZEL_BIN to the bazel-out/k8-fastbuild/bin directory that contains fpga/build.build_chip_zcu102_bitstream_highmem_rom"; exit 1
fi
say "fsa dir:   $(ls "$REPO"/hdl/verilog/fsa/*.sv "$REPO"/hdl/verilog/fsa/*.v 2>/dev/null | wc -l) files, $(ls "$REPO"/hdl/verilog/fsa | grep -c Int8MacUnit) Int8MacUnit (must be 1 for the 32x32 INT8 build)"
[ -f "$REPO/hdl/verilog/fsa/Int8MacUnit.sv" ] || { say "ERROR: hdl/verilog/fsa is not the INT8 build"; exit 1; }

# ---- file lists: library part from the old template (everything that is not FSA), FSA part = whatever is in hdl/verilog/fsa ----
# (sed instead of envsubst: envsubst is not installed everywhere)
subst() { sed -e "s#\${BAZEL_BIN}#$BAZEL_BIN#g" -e "s#\${REPO}#$REPO#g" "$1"; }
subst "$REPO/fpga/sim/soc_fsa_incs.in" > soc_fsa_incs
subst "$REPO/fpga/sim/soc_fsa_files.f.in" | grep -v '/hdl/verilog/fsa/' > soc_fsa_files.f
ls "$REPO"/hdl/verilog/fsa/*.sv "$REPO"/hdl/verilog/fsa/*.v >> soc_fsa_files.f
if [ "$(wc -l < soc_fsa_files.f)" -lt 100 ] || grep -q '\${' soc_fsa_files.f soc_fsa_incs; then
  say "ERROR: file list looks wrong ($(wc -l < soc_fsa_files.f) lines, unresolved \${...}); see $B/soc_fsa_files.f"; exit 1
fi

# Library/IP sources: SYNTHESIS turns the lowRISC prim_assert macros off and XSIM guards the Chisel-emitted
# `default disable iff`; both use SystemVerilog features xsim does not implement yet.  --relax: lpu_soc.sv
# assigns plain logic to enum-typed struct fields (accepted by Vivado synthesis, rejected by xsim).
say "== compile"
xvlog -sv --relax -d SYNTHESIS -d XSIM --work work $(sed 's/^/-i /' soc_fsa_incs | tr '\n' ' ') -f soc_fsa_files.f > xvlog_lib.log 2>&1 \
  || { say "xvlog (lib) failed:"; grep -E "ERROR" xvlog_lib.log | head -20 | tee -a "$SUM"; exit 1; }
xvlog -sv --relax --work work $REPO/fpga/rtl/fsa_wide_dma.sv $REPO/fpga/sim/tb_soc_fsa32_mem.sv ${XILINX_VIVADO}/data/verilog/src/glbl.v > xvlog_tb.log 2>&1 \
  || { say "xvlog (tb) failed:"; grep -E "ERROR" xvlog_tb.log | head -20 | tee -a "$SUM"; exit 1; }
grep -E "does not have a parameter|VRFC 10-3380" xvlog_*.log | head -3 | tee -a "$SUM"
xelab -debug off --relax --timescale 1ns/1ps -L work -L unisims_ver tb_soc_fsa32_mem glbl -s snap > xelab.log 2>&1 \
  || { say "xelab failed:"; grep -E "ERROR" xelab.log | head -20 | tee -a "$SUM"; exit 1; }
say "compile + elaborate OK"
[ "${COMPILE_ONLY:-0}" = 1 ] && exit 0

# ---- cases ----
fail=0; n=0
run() {  # nkt mr lat [extra plusargs]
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
  # MR = valid rows checked; the DMAs always move 32 rows (firmware behaviour), rows past MR are stale data
  run 1 32 4      # one K tile, full 32 rows
  run 1 1 4       # one K tile, single token (1 valid row)
  run 2 32 0      # accumulate across K tiles, no DDR4 wait states
  run 2 32 12     # same, long DDR4 wait states
  run 2 1 4       # accumulate + single valid row (the GPT-2 decode case)
  run 4 5 4       # odd number of valid rows
  run 8 1 4       # K = 256, single valid row
  run 8 32 4      # K = 256, full tile (long instruction stream: 112 words)
fi
if [ "${PARTIAL:-0}" = 1 ]; then
  # Characterise the partial-row DMA problem (DMAROWS = MR): expected to FAIL for 1 and 5, to show whether multiples of 8 work.
  # Each failing case waits for the 2 ms simulated-time IRQ timeout.
  say "== partial-row DMA characterisation (informational, failures here do not count)"
  f0=$fail
  for r in 8 16 4 3; do run 2 $r 4 -testplusarg DMAROWS=$r; done
  fail=$f0
fi

# ---- instruction stream of the firmware vs. the testbench ----
if [ "${SKIP_STREAM:-0}" != 1 ] && command -v gcc >/dev/null 2>&1 && python3 -c 'import numpy' 2>/dev/null; then
  say "== instruction stream: firmware (host emulator) vs testbench"
  SW=$REPO/sw/systolic
  gcc -O1 -I"$SW" -o fsa_fc_host_test "$SW/fsa_fc_host_test.c" > gcc.log 2>&1 || { say "gcc failed, see gcc.log"; fail=$((fail+1)); }
  for cfg in "2 1" "4 5" "2 32"; do
    set -- $cfg; nkt=$1; mr=$2; K=$((nkt*32))
    python3 "$REPO/fpga/scripts/pack_fsa_weights.py" --emit-test sd "$mr" "$K" 32 1 > /dev/null
    FSA_DUMP=1 ./fsa_fc_host_test sd "$mr" "$K" 32 | grep '^W ' > stream_fw_${nkt}_${mr}.txt
    timeout 3600 xsim snap -runall -testplusarg NKT=$nkt -testplusarg MR=$mr -testplusarg LAT=0 -testplusarg DUMPWORDS=1 > stream_run_${nkt}_${mr}.log 2>&1
    grep '^W ' stream_run_${nkt}_${mr}.log > stream_tb_${nkt}_${mr}.txt
    if [ -s stream_fw_${nkt}_${mr}.txt ] && diff -q stream_fw_${nkt}_${mr}.txt stream_tb_${nkt}_${mr}.txt > /dev/null; then
      say "PASS stream nkt=$nkt mr=$mr: $(wc -l < stream_fw_${nkt}_${mr}.txt) words identical"
    else
      say "FAIL stream nkt=$nkt mr=$mr (diff firmware testbench):"
      diff stream_fw_${nkt}_${mr}.txt stream_tb_${nkt}_${mr}.txt | head -10 | sed 's/^/    /' | tee -a "$SUM"
      fail=$((fail+1))
    fi
  done
else
  say "== instruction stream diff skipped (SKIP_STREAM=1 or gcc/python3+numpy missing)"
fi

say "== total cases=$n failures=$fail"
say "summary written to $SUM"
[ $fail -eq 0 ]
