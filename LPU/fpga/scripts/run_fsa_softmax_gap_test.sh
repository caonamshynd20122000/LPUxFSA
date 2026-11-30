#!/bin/bash
# Shows whether the generated FSA (hdl/verilog/fsa) can do the softmax steps of attention.
#   bash fpga/scripts/run_fsa_softmax_gap_test.sh [build_dir]
# Needs Vivado xsim on PATH.  Exit code 0 only if all three properties hold (expected: 1 for the current INT8 design).
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
B=${1:-${TMPDIR:-/tmp}/fsa_softmax_gap}
mkdir -p "$B"; cd "$B"
F=$REPO/hdl/verilog/fsa
xvlog -sv --relax $F/Accumulator.sv $F/Int32AccUnit.sv $F/Int8MacUnit.sv $REPO/fpga/sim/tb_fsa_softmax_gap.sv > xvlog.log 2>&1 || { grep ERROR xvlog.log | head; exit 2; }
xelab -debug off --relax --timescale 1ns/1ps tb_fsa_softmax_gap -s snap > xelab.log 2>&1 || { grep ERROR xelab.log | head; exit 2; }
xsim snap -runall > sim.log 2>&1
grep -v -E "^(INFO|Vivado|Time resolution|run -all|source|\*\*|#|$)" sim.log
grep -q "^RESULT PASS" sim.log
