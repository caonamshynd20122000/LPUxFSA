#!/usr/bin/env bash
# ==============================================================================
# Script: generate_fsa_rtl.sh
# Purpose: Generate SystemVerilog / Verilog RTL for FSA (Fused Systolic Array)
#          Targeting Dual-Mode GEMM & Attention (INT8 32x32, d_head=64)
# ==============================================================================
set -eo pipefail
export RISCV="${RISCV:-}"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Default Configuration
# Available configs:
#   - AXI4FSA32X32Int8AttentionConfig: 32x32 INT8, d_head=64 (2-pass K-tiling), accRows=128
#   - AXI4FSA32X32Int8Config:          32x32 INT8 standard Dual-Mode / GEMM config
#   - AXI4FSA16X16Fp16Config:          16x16 FP16 baseline
CONFIG="${1:-AXI4FSA32X32Int8AttentionConfig}"
BUILD_SIM="${2:-false}" # Set to true to also build Verilator binary

echo "=================================================================="
echo " [FSA RTL GENERATOR] Chipyard-FSA SystemVerilog Generation"
echo " Configuration: ${CONFIG}"
echo " Root directory: ${ROOT_DIR}"
echo "=================================================================="

# 1. Activate Environment
echo "[1/3] Activating Chipyard environment..."
cd "${ROOT_DIR}"
if [ -f "/home/namcv10/miniforge3/etc/profile.d/conda.sh" ]; then
    source /home/namcv10/miniforge3/etc/profile.d/conda.sh
    conda activate "${ROOT_DIR}/.conda-env"
fi
source "${ROOT_DIR}/env.sh"

# 2. Generate SystemVerilog via CIRCT / Chisel Generator
echo "[2/3] Generating SystemVerilog RTL for ${CONFIG}..."
cd "${ROOT_DIR}/sims/verilator"
make verilog CONFIG="${CONFIG}"

GEN_DIR="${ROOT_DIR}/sims/verilator/generated-src/chipyard.harness.TestHarness.${CONFIG}"

echo ""
echo "=================================================================="
echo " [SUCCESS] SystemVerilog RTL Generated Successfully!"
echo " Location of generated files:"
echo "   -> Directory: ${GEN_DIR}"
echo "   -> SystemVerilog files: ${GEN_DIR}/gen-collateral/*.sv"
echo "   -> Config JSON:         ${GEN_DIR}/chipyard.harness.TestHarness.${CONFIG}.FSAConfig.json"
echo "   -> Top Filelist:        ${GEN_DIR}/chipyard.harness.TestHarness.${CONFIG}.top.f"
echo "   -> All Filelist:        ${GEN_DIR}/chipyard.harness.TestHarness.${CONFIG}.all.f"
echo "=================================================================="

# 3. Optional: Compile Verilator simulator binary
if [ "${BUILD_SIM}" = "true" ] || [ "${BUILD_SIM}" = "--build-sim" ]; then
    echo "[3/3] Compiling Verilator simulation binary..."
    NPROC=$(nproc 2>/dev/null || echo 4)
    make -j"${NPROC}" CONFIG="${CONFIG}"
    echo "=================================================================="
    echo " [SUCCESS] Simulator binary ready:"
    echo "   -> ${ROOT_DIR}/sims/verilator/simulator-chipyard.harness-${CONFIG}"
    echo "=================================================================="
fi
