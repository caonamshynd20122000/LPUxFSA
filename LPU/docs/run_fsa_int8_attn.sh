#!/usr/bin/env bash
# Build/run the FSA INT8 attention test after the INT8 softmax changes.
# The user runs this; the agent does not execute the build.
set -euo pipefail

REPO="/data/namcv10/chipyard-fsa/generators/fsa"
PY_DIR="${REPO}/python"
CONFIG="${CONFIG:-FSA32x32Int8Config}"
SEQ_Q="${SEQ_Q:-32}"
SEQ_KV="${SEQ_KV:-32}"
OUT_DIR="${OUT_DIR:-/tmp/fsa_int8_attn}"

mkdir -p "${OUT_DIR}"

cd "${PY_DIR}"

echo "=== FSA INT8 attention test ==="
echo "config : ${CONFIG}"
echo "seq_q  : ${SEQ_Q}"
echo "seq_kv : ${SEQ_KV}"
echo "out_dir: ${OUT_DIR}"
echo

# Optional GEMM sanity check (all-ones GEMM; should still pass after the
# softmax changes because GEMM uses ACC_SA_DIRECT / plain MAC).
if [[ "${RUN_GEMM:-0}" == "1" ]]; then
  echo "=== GEMM sanity ==="
  python main.py \
    --gemm \
    --config "${CONFIG}" \
    --diff --diff_verbose \
    --output_dir "${OUT_DIR}/gemm"
  echo
fi

# Attention test.
python main.py \
  --seq_q "${SEQ_Q}" \
  --seq_kv "${SEQ_KV}" \
  --config "${CONFIG}" \
  --diff --diff_verbose \
  --output_dir "${OUT_DIR}/attn"

echo
echo "=== done ==="
echo "Check: L >= 0, P in [0,127], O close to reference."
echo "If it fails, inspect expReg at step 4a (S-max), step 5 (Q4.4),"
echo "and the exp2 out_exp2 handshake."
