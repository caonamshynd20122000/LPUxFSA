#!/bin/bash
# Regression for fsa_axi_adapter + axi4_arb2 (xsim).  Usage: run_fsa_adapter_tests.sh [build_dir]
# Needs Vivado (xvlog/xelab/xsim) on PATH, e.g. source /tools/Xilinx/Vivado/2024.2/settings64.sh
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
B=${1:-${TMPDIR:-/tmp}/fsa_adapter_sim}
mkdir -p "$B"; cd "$B"
FSA=$REPO/hdl/verilog/fsa
xvlog -sv --work work $FSA/*.sv $FSA/chipyard.harness.TestHarness.AXI4FSA8X8Fp16Config.top.mems.v \
      $REPO/fpga/rtl/fsa_axi_adapter.sv $REPO/fpga/rtl/axi4_arb2.sv $REPO/fpga/sim/tb_fsa_adapter.sv > xvlog.log 2>&1 \
  || { echo "xvlog failed"; grep ERROR xvlog.log | head; exit 1; }
xelab -debug off --timescale 1ns/1ps tb_fsa_adapter -s snap > xelab.log 2>&1 || { echo "xelab failed"; grep ERROR xelab.log | head; exit 1; }
fail=0; n=0
run() {  # lat nkt ps post [extra plusargs]
  local lat=$1 nkt=$2 ps=$3 post=$4; shift 4
  n=$((n+1))
  timeout 900 xsim snap -runall -testplusarg LAT=$lat -testplusarg NKT=$nkt -testplusarg PS=$ps \
       -testplusarg POST=$post "$@" > r.log 2>&1
  local res; res=$(grep -E "^RESULT" r.log | head -1)
  local pres; pres=$(grep -E "^PS RESULT" r.log | head -1)
  if echo "$res" | grep -q PASS && { [ "$ps" = 0 ] || echo "$pres" | grep -q PASS; }; then st=PASS; else st=FAIL; fail=$((fail+1)); fi
  echo "$st lat=$lat nkt=$nkt ps=$ps post=$post $* | $pres | $res"
}
for lat in 0 3 12; do for nkt in 1 4 16; do run $lat $nkt 0 0; done; done      # adapter only, read straight at IRQ
for lat in 0 3 12; do for nkt in 4 16; do run $lat $nkt 0 0 -testplusarg OOO=1; done; done   # reads returned out of order
for lat in 0 3 12; do for nkt in 2 8; do run $lat $nkt 120 0; done; done        # + PS traffic through the arbiter
run 3 4 60 0 -testplusarg OOO=1
run 12 40 400 0
echo "negative control (raw IRQ must FAIL):"; run 3 4 0 0 -testplusarg RAWIRQ=1
echo "total=$n failures=$fail (the negative control is expected to be 1 of them)"
