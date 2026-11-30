#!/bin/bash
# Whole-SoC regression: AXI4FSA -> fsa_axi_adapter -> axi4_arb2 -> Chisel crossbar -> SRAM / DDR4 model.
# Usage: run_soc_fsa_mem_test.sh [build_dir]
# Needs: Vivado xsim on PATH (source /tools/Xilinx/Vivado/2024.2/settings64.sh) and the Bazel-generated
# inputs that build_v10x.tcl uses.  Override with BAZEL_BIN if bazel-bin is not resolvable on this machine
# (e.g. BAZEL_BIN=<output_base>/execroot/lpu_hw/bazel-out/k8-fastbuild/bin).
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
export REPO
export BAZEL_BIN=${BAZEL_BIN:-$REPO/bazel-bin}
B=${1:-${TMPDIR:-/tmp}/soc_fsa_sim}
mkdir -p "$B"; cd "$B"
for f in soc_fsa_files.f.in soc_fsa_incs.in; do envsubst < "$REPO/fpga/sim/$f" > "${f%.in}"; done
# Library/IP sources: SYNTHESIS turns the lowRISC prim_assert macros off and XSIM guards the Chisel-emitted
# `default disable iff`; both use SystemVerilog features xsim does not implement yet.  --relax: lpu_soc.sv
# assigns plain logic to enum-typed struct fields (accepted by Vivado synthesis, rejected by xsim).
xvlog -sv --relax -d SYNTHESIS -d XSIM --work work $(sed 's/^/-i /' soc_fsa_incs | tr '\n' ' ') -f soc_fsa_files.f > xvlog_lib.log 2>&1 \
  || { echo "xvlog (lib) failed"; grep ERROR xvlog_lib.log | head; exit 1; }
xvlog -sv --relax --work work $REPO/fpga/rtl/fsa_axi_adapter.sv $REPO/fpga/rtl/axi4_arb2.sv $REPO/fpga/sim/tb_soc_fsa_mem.sv > xvlog_tb.log 2>&1 \
  || { echo "xvlog (tb) failed"; grep ERROR xvlog_tb.log | head; exit 1; }
grep -E "does not have a parameter|VRFC 10-3380" xvlog_*.log | head -3
xelab -debug off --relax --timescale 1ns/1ps -L work tb_soc_fsa_mem -s snap > xelab.log 2>&1 || { echo "xelab failed"; grep ERROR xelab.log | head; exit 1; }
fail=0; n=0
run() {  # nkt lat [extra plusargs]
  local nkt=$1 lat=$2; shift 2; n=$((n+1))
  timeout 900 xsim snap -runall -testplusarg NKT=$nkt -testplusarg LAT=$lat "$@" > r.log 2>&1
  local res; res=$(grep -E "^RESULT" r.log | head -1)
  if echo "$res" | grep -q PASS; then st=PASS; else st=FAIL; fail=$((fail+1)); fi
  echo "$st nkt=$nkt lat=$lat $* | $res"
}
for nkt in 1 2 4 8 16; do for lat in 0 4 12; do run $nkt $lat; done; done
echo "total=$n failures=$fail"
[ $fail -eq 0 ]
