#!/usr/bin/env bash
# =============================================================================
# run_tb_fsa_epilogue.sh -- Build & run 8-gate Verilator testbench for
# [Beta] - Hephaestus (v108_beta_hephaestus) inside keen_lehmann or local env.
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LPU_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
RTL_DIR="${LPU_ROOT}/fpga/rtl"
BUILD_DIR="${LPU_ROOT}/sim_build/tb_fsa_epilogue"
LOG_FILE="${BUILD_DIR}/verilator_tb_fsa_epilogue.log"

# Locate LPUChiselSubsystemHighmem.sv containing exact silicon CVFPU modules
CHISEL_SV="${CHISEL_SV:-}"
if [ -z "${CHISEL_SV}" ]; then
  for cand in \
    "${LPU_ROOT}/bazel-bin/hdl/chisel/src/soc/LPUChiselSubsystemHighmem.sv" \
    /bazel-cache/xdg/bazel/_bazel_*/*/execroot/lpu_hw/bazel-out/k8-fastbuild/bin/hdl/chisel/src/soc/LPUChiselSubsystemHighmem.sv \
    /data/*/.cache/bazel-cache/xdg/bazel/_bazel_*/*/execroot/lpu_hw/bazel-out/k8-fastbuild/bin/hdl/chisel/src/soc/LPUChiselSubsystemHighmem.sv; do
    if [ -f "${cand}" ]; then
      CHISEL_SV="${cand}"
      break
    fi
  done
fi

if [ -z "${CHISEL_SV}" ] || [ ! -f "${CHISEL_SV}" ]; then
  echo "ERROR: LPUChiselSubsystemHighmem.sv not found. Set CHISEL_SV=/path/to/LPUChiselSubsystemHighmem.sv" >&2
  exit 1
fi

mkdir -p "${BUILD_DIR}"
echo "INFO: Extracting silicon CVFPU slice from ${CHISEL_SV}"
sed -n '67240,77678p' "${CHISEL_SV}" > "${BUILD_DIR}/cvfpu_chisel_bundle.sv"

echo "INFO: Verilating tb_fsa_epilogue_top (demux + sequencer + epilogue + arb2_128 + CVFPU)..."
verilator --cc --exe --build -j 4 --sv \
  -Mdir "${BUILD_DIR}/obj_dir" \
  -I"${RTL_DIR}" \
  -Wno-ASCRANGE -Wno-WIDTH -Wno-UNOPTFLAT -Wno-UNSIGNED -Wno-CASEINCOMPLETE \
  -Wno-LATCH -Wno-BLKANDNBLK -Wno-PINCONNECTEMPTY -Wno-SYNCASYNCNET \
  -Wno-DECLFILENAME -Wno-IMPORTSTAR -Wno-GENUNNAMED -Wno-MULTIDRIVEN \
  -Wno-ALWCOMBORDER -Wno-TIMESCALEMOD -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM \
  -Wno-VARHIDDEN \
  -CFLAGS "-O2 -std=c++17" -LDFLAGS "-lm" \
  --top-module tb_fsa_epilogue_top \
  "${BUILD_DIR}/cvfpu_chisel_bundle.sv" \
  "${RTL_DIR}/axi_sys_demux.sv" \
  "${RTL_DIR}/axi4_arb2_128.sv" \
  "${RTL_DIR}/fsa_ktile_sequencer.sv" \
  "${RTL_DIR}/fsa_epilogue_engine.sv" \
  "${SCRIPT_DIR}/tb_fsa_epilogue_top.sv" \
  "${SCRIPT_DIR}/tb_fsa_epilogue.cpp"

echo "INFO: Running 8-gate bit-exact simulation..."
"${BUILD_DIR}/obj_dir/Vtb_fsa_epilogue_top" | tee "${LOG_FILE}"
echo "INFO: Log saved to ${LOG_FILE}"
