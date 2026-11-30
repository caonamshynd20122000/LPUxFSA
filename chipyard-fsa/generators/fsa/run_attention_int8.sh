#!/usr/bin/env bash
# Build + run the INT8 attention test with the Q1.7 exp2 PWL.
# Usage: ./run_attention_int8.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CONFIG=AXI4FSA32X32Int8AttentionConfig

cd "$ROOT/sims/verilator"
source "$ROOT/env.sh"
make verilog CONFIG="$CONFIG"
make -j8 CONFIG="$CONFIG"

cd "$ROOT/generators/fsa/python"
source .venv/bin/activate
export PYTHONPATH="$ROOT/generators/easyfloat:${PYTHONPATH:-}"
python3 main.py \
  --config "$CONFIG" \
  --engine Verilator \
  --seq_q 32 \
  --seq_kv 32
