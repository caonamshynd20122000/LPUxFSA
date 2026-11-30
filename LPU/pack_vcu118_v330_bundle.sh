#!/usr/bin/env bash
# pack_vcu118_v330_bundle.sh — Pack a self-contained VCU118 V3.3.0-beta (100 MHz)
# bring-up + Mission-DSL 126/126 deployment bundle for ws2.
#
# Does NOT modify proven v3.2.0 files (lpu_vcu118_v103.*, pack_vcu118_bundle.sh,
# fpga/scripts/run_vcu118_jtag.tcl).
#
# Usage:
#   bash /data/namcv10/LPU/pack_vcu118_v330_bundle.sh                      # light ~22MB (no 156MB weights; default)
#   bash /data/namcv10/LPU/pack_vcu118_v330_bundle.sh with_weights         # full  ~175MB (includes mission_dsl_r6e_weights_wT.bin)
#   bash /data/namcv10/LPU/pack_vcu118_v330_bundle.sh /path/to/weights.bin # custom DDR4 W^T weights file
#
# Optional env vars:
#   REBUILD_FW=1   Run `bazel build` inside container before packing (default: 0)
#   OUT_BASE=...   Output directory for .tar.gz (default: /data/namcv10)
set -euo pipefail

ROOT="/data/namcv10/LPU"
OUT_BASE="${OUT_BASE:-/data/namcv10}"
STAMP="$(date +%Y%m%d_%H%M%S)"
BIT_REV="${BIT_REV:-v106}"
BUNDLE_NAME="vcu118_lpu_${BIT_REV}_v330_100mhz_${STAMP}"
OUT_DIR="${OUT_BASE}/${BUNDLE_NAME}"
OUT_TAR="${OUT_BASE}/${BUNDLE_NAME}.tar.gz"
PROJ_DIR="${ROOT}/vivado_vcu118_${BIT_REV}_v330_100m"
IMPL_DIR="${PROJ_DIR}/lpu_vcu118_${BIT_REV}_v330_100m.runs/impl_1"
BIT_TAG="lpu_vcu118_${BIT_REV}_v330_100mhz"

WEIGHT_MODE="${1:-no_weights}"   # no_weights | with_weights | /path/to/weights.bin
REBUILD_FW="${REBUILD_FW:-0}"

# Locate Bazel output root (works both inside container and on host)
BAZEL_OUT_ROOT=""
for cand in \
    "${ROOT}/bazel-out" \
    "/data/namcv10/.cache/bazel-cache/xdg/bazel/_bazel_namcv10/562cf84fd86e1b6549a0f3290cdbe06c/execroot/lpu_hw/bazel-out"
do
    if [[ -d "$cand" ]]; then
        BAZEL_OUT_ROOT="$cand"
        break
    fi
done
if [[ -z "$BAZEL_OUT_ROOT" ]]; then
    echo "ERROR: Could not locate bazel-out directory." >&2
    exit 1
fi

TARGETS=(
    "//sw/systolic:ddr4_smoke_v84_fpga"
    "//sw/fsa_test:fsa_dualmode_test_fpga"
    "//sw/systolic:gpt2_mdsl_126_fpga"
)

cd "$ROOT"
rm -rf "$OUT_DIR" "$OUT_TAR"
mkdir -p "$OUT_DIR/firmware" "$OUT_DIR/reports" "$OUT_DIR/weights"

echo "=== [1/5] Verifying & copying VCU118 V3.3.0 100 MHz bitstream, XDC & reports ==="
for ext in bit ltx mmi; do
    f="${BIT_TAG}.${ext}"
    if [[ ! -f "${ROOT}/${f}" ]]; then
        echo "ERROR: Missing ${ROOT}/${f} — build bitstream first." >&2
        exit 1
    fi
    cp -v "${ROOT}/${f}" "${OUT_DIR}/"
done

cp -v "${ROOT}/fpga/pins_vcu118.xdc" "${OUT_DIR}/"
[[ -f "${ROOT}/fpga/vcu118_impl.xdc" ]] && cp -v "${ROOT}/fpga/vcu118_impl.xdc" "${OUT_DIR}/"

# Bundle-local JTAG script pointing to v105_v330_100mhz (leaves repo script untouched)
if [[ ! -f "${ROOT}/fpga/scripts/run_vcu118_jtag.tcl" ]]; then
    echo "ERROR: Missing ${ROOT}/fpga/scripts/run_vcu118_jtag.tcl" >&2
    exit 1
fi
sed \
    -e "s|set bit_file \"./lpu_vcu118_v103.bit\"|set bit_file [expr {[info exists ::env(BIT_FILE)] ? \$::env(BIT_FILE) : \"./${BIT_TAG}.bit\"}]|" \
    -e "s|set ltx_file \"./lpu_vcu118_v103.ltx\"|set ltx_file [expr {[info exists ::env(LTX_FILE)] ? \$::env(LTX_FILE) : \"./${BIT_TAG}.ltx\"}]|" \
    "${ROOT}/fpga/scripts/run_vcu118_jtag.tcl" > "${OUT_DIR}/run_vcu118_v330_jtag.tcl"
echo "Generated ${OUT_DIR}/run_vcu118_v330_jtag.tcl (default bit=${BIT_TAG}.bit)"

# Timing, utilization, route, and methodology reports
for rpt in \
    "${PROJ_DIR}/timing_100mhz_summary.rpt" \
    "${PROJ_DIR}/util_100mhz.rpt" \
    "${IMPL_DIR}/chip_vcu118_route_status.rpt" \
    "${IMPL_DIR}/chip_vcu118_methodology_drc_routed.rpt"
do
    [[ -f "$rpt" ]] && cp -v "$rpt" "${OUT_DIR}/reports/"
done

echo "=== [2/5] Gathering V3.3.0 firmware binaries (.bin + .elf) ==="
if [[ "$REBUILD_FW" == "1" ]]; then
    if ! command -v bazel >/dev/null 2>&1; then
        echo "ERROR: REBUILD_FW=1 requested but 'bazel' is not in PATH (run inside container)." >&2
        exit 1
    fi
    bazel build "${TARGETS[@]}"
fi

copy_fw() {
    local rel_base="$1" # e.g. sw/systolic/gpt2_mdsl_126_fpga
    local ext="$2"
    local p=""
    # Pick the newest matching artifact across bazel-out/*/bin (avoids stale k8-opt builds)
    p="$(find -L "$BAZEL_OUT_ROOT" -maxdepth 6 -path "*/bin/${rel_base}.${ext}" ! -path "*sandbox*" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
    if [[ -z "$p" || ! -f "$p" ]]; then
        echo "ERROR: Missing firmware ${rel_base}.${ext} under ${BAZEL_OUT_ROOT}" >&2
        exit 1
    fi
    cp -vL "$p" "${OUT_DIR}/firmware/"
}

copy_fw "sw/systolic/ddr4_smoke_v84_fpga"     "bin"
copy_fw "sw/systolic/ddr4_smoke_v84_fpga"     "elf"
copy_fw "sw/fsa_test/fsa_dualmode_test_fpga"  "bin"
copy_fw "sw/fsa_test/fsa_dualmode_test_fpga"  "elf"
copy_fw "sw/systolic/gpt2_mdsl_126_fpga"      "bin"
copy_fw "sw/systolic/gpt2_mdsl_126_fpga"      "elf"

# Sanity check: ensure gpt2_mdsl_126_fpga.elf is the V3.3.0-beta build, not an older build
# (avoid `strings | grep -q` which triggers SIGPIPE=141 under `set -o pipefail`)
if ! grep -F -a -q "fsa_v330_batch_push_ntile" "${OUT_DIR}/firmware/gpt2_mdsl_126_fpga.elf"; then
    echo "ERROR: Packed gpt2_mdsl_126_fpga.elf does NOT contain V3.3.0 symbol 'fsa_v330_batch_push_ntile'!" >&2
    echo "       Rebuild inside container: bazel build //sw/systolic:gpt2_mdsl_126_fpga" >&2
    exit 1
fi
echo "Verified V3.3.0-beta symbol 'fsa_v330_batch_push_ntile' inside gpt2_mdsl_126_fpga.elf"

echo "=== [3/5] Handling DDR4 W^T weights (mode=${WEIGHT_MODE}) ==="
WEIGHT_SRC=""
WEIGHT_DST_NAME="mission_dsl_r6e_weights_wT.bin"
if [[ "$WEIGHT_MODE" == "no_weights" ]]; then
    echo "Skipping 156 MB weights (light bundle; pass path on ws2 when running mdsl126)."
elif [[ "$WEIGHT_MODE" == "with_weights" ]]; then
    for cand in \
        "/data/namcv10/mission_dsl_r6e_weights_wT/mission_dsl_r6e_weights_wT.bin" \
        "${ROOT}/weights/mission_dsl_r6e_weights_wT.bin"
    do
        if [[ -f "$cand" ]]; then
            WEIGHT_SRC="$cand"
            break
        fi
    done
    if [[ -z "$WEIGHT_SRC" ]]; then
        echo "ERROR: with_weights requested but mission_dsl_r6e_weights_wT.bin not found." >&2
        exit 1
    fi
else
    if [[ ! -f "$WEIGHT_MODE" ]]; then
        echo "ERROR: Custom weights file not found: $WEIGHT_MODE" >&2
        exit 1
    fi
    WEIGHT_SRC="$WEIGHT_MODE"
    WEIGHT_DST_NAME="$(basename "$WEIGHT_SRC")"
fi

if [[ -n "$WEIGHT_SRC" ]]; then
    cp -vL "$WEIGHT_SRC" "${OUT_DIR}/weights/${WEIGHT_DST_NAME}"
else
    rmdir "${OUT_DIR}/weights" 2>/dev/null || true
fi

echo "=== [4/5] Generating ws2 runner script, README & SHA256SUMS ==="
cat > "${OUT_DIR}/run_ws2_v330.sh" <<'EOF'
#!/usr/bin/env bash
# run_ws2_v330.sh — Bring-up & Mission-DSL 126/126 runner for VCU118 V3.3.0-beta @ 100 MHz
#
# Open USB-UART0 (115200 8N1) in another terminal first:
#   picocom -b 115200 /dev/ttyUSB0   # (or /dev/ttyUSB1)
#
# Usage:
#   ./run_ws2_v330.sh smoke                          # Step 1: Program 100 MHz bit + DDR4 smoke test
#   ./run_ws2_v330.sh dualmode                       # Step 2: 32x32 GEMM + Softmax regression (no_prog)
#   ./run_ws2_v330.sh mdsl126 [weights_r6e_wT.bin]   # Step 3: Load r6e W^T weights + run 126/126 (no_prog)
#   ./run_ws2_v330.sh mdsl126_fast                   # Step 4: Re-run 126/126 without reloading DDR4 (~2s)
#   ./run_ws2_v330.sh all [weights_r6e_wT.bin]       # Run Step 1 -> Step 2 -> Step 3 sequentially
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

MODE="${1:-smoke}"
WEIGHTS="${2:-weights/mission_dsl_r6e_weights_wT.bin}"
VIVADO="${VIVADO:-vivado}"
TCL="run_vcu118_v330_jtag.tcl"

run_smoke() {
    echo ">>> [Step 1] Programming VCU118 (100 MHz V3.3.0-beta) + DDR4 Smoke Test..."
    "$VIVADO" -mode batch -nojournal -nolog -source "$TCL" \
        -tclargs firmware/ddr4_smoke_v84_fpga.bin
}

run_dualmode() {
    echo ">>> [Step 2] Running 32x32 Dual-Mode GEMM + Softmax Regression (no_prog)..."
    "$VIVADO" -mode batch -nojournal -nolog -source "$TCL" \
        -tclargs firmware/fsa_dualmode_test_fpga.bin "" no_prog
}

run_mdsl126() {
    if [[ ! -f "$WEIGHTS" ]]; then
        echo "ERROR: Missing Mission-DSL r6e W^T weights: $WEIGHTS" >&2
        echo "Pass path explicitly: ./run_ws2_v330.sh mdsl126 /path/to/mission_dsl_r6e_weights_wT.bin" >&2
        exit 1
    fi
    echo ">>> [Step 3] Loading Mission-DSL r6e W^T weights ($WEIGHTS) + running 126/126 @ 100 MHz (no_prog)..."
    "$VIVADO" -mode batch -nojournal -nolog -source "$TCL" \
        -tclargs firmware/gpt2_mdsl_126_fpga.bin "$WEIGHTS" no_prog
}

run_mdsl126_fast() {
    echo ">>> [Step 3 fast] Re-running Mission-DSL 126/126 @ 100 MHz (weights already in DDR4 0xC0000000)..."
    "$VIVADO" -mode batch -nojournal -nolog -source "$TCL" \
        -tclargs firmware/gpt2_mdsl_126_fpga.bin "" no_prog
}

case "$MODE" in
    smoke)        run_smoke ;;
    dualmode)     run_dualmode ;;
    mdsl126)      run_mdsl126 ;;
    mdsl126_fast) run_mdsl126_fast ;;
    all)
        run_smoke
        echo ">>> Check UART: main_clk=100 MHz + DDR4 Smoke 16/16 PASS, then press Enter..."
        read -r _
        run_dualmode
        echo ">>> Check UART: Dual-Mode GEMM + Softmax PASS, then press Enter..."
        read -r _
        run_mdsl126
        ;;
    *)
        echo "Usage: $0 {smoke|dualmode|mdsl126 [weights.bin]|mdsl126_fast|all [weights.bin]}" >&2
        exit 1
        ;;
esac
EOF
chmod +x "${OUT_DIR}/run_ws2_v330.sh"

cat > "${OUT_DIR}/README_WS2_V330.txt" <<'EOF'
VCU118 LPU V3.3.0-beta (100 MHz) — Bring-Up & Mission-DSL 126/126 Bundle
========================================================================
Build specs:
  - FPGA      : VCU118 (xcvu9p-flga2104-2L-e), 100.000 MHz SoC/FSA, 300 MHz DDR4 UI
  - Timing    : ALL CONSTRAINTS MET — 0 / 724,584 failing endpoints!
                  * Main 100 MHz (mmcm_clkout1): WNS = +0.255 ns, WHS = +0.010 ns (0 errors)
                  * Global (incl. 300 MHz MIG) : WNS = +0.065 ns, WHS = +0.010 ns (0 errors)
                  * Methodology DRC            : 0 Critical Warnings (TIMING-14=0, LATCH-1=0)
  - Resources : LUT 38.47% | FF 12.07% | BRAM 34.81% | DSP 17.18% (1,175 DSP48E2)
  - V3.3.0-beta upgrades:
      1. FSA RTL: MxFunc GEMM_M1(8), LOAD_SHADOW(9), GEMM_M1_SWAP(10) + PE 8-bit regShadow/w_data
      2. FSA DMA: 128B AXI burst coalescing (arlen=15), DMARequest repeat bugfix, LSQ repeat==0 fix
      3. FSA SPAD/IQ: spadBanks=4 (4-slot ring), instructionQueueEntries=512, native io_irq
      4. 100 MHz RTL timing fixes: FPGA_BYPASS_ICG, LPUXbar HRspPass=false (depth=2),
         Csr direct forwarding, MatrixEngineController registered acc_ctrl, fsa_wide_dma R skid buffer
      5. Firmware: Batched Ping-Pong B=16 + Interleaved CPU post-process + 2-run Attention batching
      6. v106 Crossbar Fix: TlulSocket1N D-channel fifo_d output routing (fixes 128B SRAM arlen=15 beat drop) + Axi2TLUL write_data_q guard

Steps on ws2:
  0. Open USB-UART0 (115200 8N1):
       picocom -b 115200 /dev/ttyUSB0   # (or /dev/ttyUSB1)

  1. Program 100 MHz bitstream + DDR4 smoke test (verify clk_table main_clk=100 MHz & 16/16 PASS):
       ./run_ws2_v330.sh smoke

  2. Regression 32x32 GEMM + Softmax (no reprogram, ~2s):
       ./run_ws2_v330.sh dualmode

  3. Run Mission-DSL 126/126 (load r6e W^T weights into DDR4 0xC0000000):
       ./run_ws2_v330.sh mdsl126 /path/to/mission_dsl_r6e_weights_wT.bin
       # (or omit path if bundle was packed with `with_weights`)

  4. Re-run Mission-DSL 126/126 without reloading DDR4 weights (~2s):
       ./run_ws2_v330.sh mdsl126_fast
EOF

(
    cd "$OUT_DIR"
    sha256sum "${BIT_TAG}".{bit,ltx,mmi} run_vcu118_v330_jtag.tcl run_ws2_v330.sh firmware/*.bin > SHA256SUMS.txt
    if [[ -d weights ]]; then
        sha256sum weights/* >> SHA256SUMS.txt
    fi
)

echo "=== [5/5] Creating archive: ${OUT_TAR} ==="
tar -czf "$OUT_TAR" -C "$OUT_BASE" "$BUNDLE_NAME"
rm -rf "$OUT_DIR"

echo ""
echo "=== DONE ==="
ls -lh "$OUT_TAR"
tar -tzf "$OUT_TAR"
