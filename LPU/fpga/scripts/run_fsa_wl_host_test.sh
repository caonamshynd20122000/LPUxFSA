#!/bin/bash
# run_fsa_wl_host_test.sh — host test of fsa_wl_fc() against a software model of the FSA 32x32 INT8 array
# (no hardware, no Vivado).
#   bash fpga/scripts/run_fsa_wl_host_test.sh
# Needs: gcc, python3 with numpy.  Works in a temp directory and removes it.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
SW=$(cd "$HERE/../../sw/systolic" && pwd)
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
python3 "$HERE/pack_fsa_weights.py" --self-test
fail=0
for mode in irq poll; do
  flags=""
  [ "$mode" = poll ] && flags="-DFSA_FC_USE_IRQ=0"
  gcc -O1 -Wall -Wextra $flags -I"$SW" -o "$T/t_$mode" "$SW/fsa_fc_host_test.c"
  echo "== completion: $mode"
  # M K N seed:  single token, odd M, full tile, M tiling (40 rows), GPT-2 shapes
  for shape in "1 32 32 1" "1 96 64 2" "5 64 32 3" "32 64 64 4" "40 96 64 5" "1 768 64 6" "1 3072 32 7" "1 768 3072 8"; do
    set -- $shape
    python3 "$HERE/pack_fsa_weights.py" --emit-test "$T/d" "$1" "$2" "$3" "$4" > /dev/null
    "$T/t_$mode" "$T/d" "$1" "$2" "$3" || fail=1
  done
done
[ $fail -eq 0 ] && echo "ALL PASS" || { echo "FAILED"; exit 1; }
