#!/usr/bin/env bash
# pack_vcu118_bundle.sh — Rebuild (incremental) all 3 VCU118 firmware targets and
# pack a complete bring-up + GPT-2 124M inference bundle for ws2.
#
# Usage (inside container):
#   bash /data/namcv10/LPU/pack_vcu118_bundle.sh               # full bundle (includes 156MB weights/gpt2_weights_wT.bin)
#   bash /data/namcv10/LPU/pack_vcu118_bundle.sh no_weights    # light ~19MB bundle (if ws2 already has gpt2_weights_wT.bin)
#   bash /data/namcv10/LPU/pack_vcu118_bundle.sh /path/to/gpt2_weights_wT.bin
set -euo pipefail

ROOT="/data/namcv10/LPU"
OUT_BASE="/data/namcv10"
STAMP="$(date +%Y%m%d_%H%M%S)"
BUNDLE_NAME="vcu118_gpt2_v320_${STAMP}"
OUT_DIR="${OUT_BASE}/${BUNDLE_NAME}"
OUT_TAR="${OUT_BASE}/${BUNDLE_NAME}.tar.gz"
IMPL_DIR="${ROOT}/vivado_vcu118/lpu_vcu118.runs/impl_1"
INCLUDE_WEIGHTS="${1:-auto}" # auto | no_weights | /path/to/gpt2_weights_wT.bin

TARGETS=(
    "//sw/systolic:ddr4_smoke_v84_fpga"
    "//sw/fsa_test:fsa_dualmode_test_fpga"
    "//sw/systolic:gpt2_inference_hardware_int_fpga"
)

cd "$ROOT"
rm -rf "$OUT_DIR" "$OUT_TAR"
mkdir -p "$OUT_DIR/firmware" "$OUT_DIR/tools" "$OUT_DIR/reports" "$OUT_DIR/weights"

echo "=== [1/5] Verifying & copying VCU118 bitstream, XDC & JTAG loader ==="
for f in lpu_vcu118_v103.bit lpu_vcu118_v103.ltx lpu_vcu118_v103.mmi; do
    if [[ ! -f "$ROOT/$f" ]]; then
        echo "ERROR: Missing $ROOT/$f — build bitstream first." >&2
        exit 1
    fi
    cp -v "$ROOT/$f" "$OUT_DIR/"
done
cp -v "$ROOT/fpga/scripts/run_vcu118_jtag.tcl" "$OUT_DIR/"
cp -v "$ROOT/fpga/pins_vcu118.xdc" "$OUT_DIR/"
[[ -f "$ROOT/fpga/vcu118_impl.xdc" ]] && cp -v "$ROOT/fpga/vcu118_impl.xdc" "$OUT_DIR/"

for rpt in timing_final_fix.rpt route_status_final_fix.rpt utilization_final_fix.rpt; do
    [[ -f "$IMPL_DIR/$rpt" ]] && cp -v "$IMPL_DIR/$rpt" "$OUT_DIR/reports/"
done

echo "=== [2/5] Rebuilding 3 firmware targets via Bazel (fast if cached) ==="
bazel build "${TARGETS[@]}"

copy_fw() {
    local bazel_tgt="$1"
    local rel_base="$2" # e.g. sw/systolic/gpt2_inference_hardware_int_fpga
    local ext="$3"
    local p=""

    p="$(bazel cquery --output=files "${bazel_tgt}" 2>/dev/null | grep "\.${ext}$" | head -n 1 || true)"
    if [[ -n "$p" && -f "$ROOT/$p" ]]; then
        p="$ROOT/$p"
    else
        p="$(find -L "$ROOT/bazel-out/" -maxdepth 6 -path "*/bin/${rel_base}.${ext}" ! -path "*sandbox*" -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -n 1 | cut -d' ' -f2- || true)"
    fi
    if [[ -z "$p" || ! -f "$p" ]]; then
        echo "ERROR: Missing firmware ${rel_base}.${ext}" >&2
        exit 1
    fi
    cp -vL "$p" "$OUT_DIR/firmware/"
}

copy_fw "//sw/systolic:ddr4_smoke_v84_fpga"             "sw/systolic/ddr4_smoke_v84_fpga"             "bin"
copy_fw "//sw/systolic:ddr4_smoke_v84_fpga"             "sw/systolic/ddr4_smoke_v84_fpga"             "elf"
copy_fw "//sw/fsa_test:fsa_dualmode_test_fpga"          "sw/fsa_test/fsa_dualmode_test_fpga"          "bin"
copy_fw "//sw/fsa_test:fsa_dualmode_test_fpga"          "sw/fsa_test/fsa_dualmode_test_fpga"          "elf"
copy_fw "//sw/systolic:gpt2_inference_hardware_int_fpga" "sw/systolic/gpt2_inference_hardware_int_fpga" "bin"
copy_fw "//sw/systolic:gpt2_inference_hardware_int_fpga" "sw/systolic/gpt2_inference_hardware_int_fpga" "elf"

echo "=== [3/5] Copying weight tools & FSA transposed-tile GPT-2 weights (W^T) ==="
[[ -f "$ROOT/sw/systolic/pack_gpt2_weights.py" ]] && cp -v "$ROOT/sw/systolic/pack_gpt2_weights.py" "$OUT_DIR/tools/"
[[ -f "$ROOT/fpga/scripts/pack_fsa_weights.py" ]] && cp -v "$ROOT/fpga/scripts/pack_fsa_weights.py" "$OUT_DIR/tools/"
[[ -f "$ROOT/sw/systolic/calib_scales.json" ]]    && cp -v "$ROOT/sw/systolic/calib_scales.json"    "$OUT_DIR/tools/"

WEIGHT_SRC=""
if [[ "$INCLUDE_WEIGHTS" == "no_weights" ]]; then
    echo "Skipping GPT-2 weights (no_weights requested — ws2 must already have gpt2_weights_wT.bin)."
elif [[ "$INCLUDE_WEIGHTS" != "auto" ]]; then
    if [[ ! -f "$INCLUDE_WEIGHTS" ]]; then
        echo "ERROR: Specified weights file not found: $INCLUDE_WEIGHTS" >&2
        exit 1
    fi
    WEIGHT_SRC="$INCLUDE_WEIGHTS"
else
    # IMPORTANT: FSA requires TRANSPOSED 32x32 tiles (gpt2_weights_wT.bin), NOT old ZCU102 SA gpt2_weights.bin!
    for cand in \
        "$ROOT/weights/gpt2_weights_wT.bin" \
        "$ROOT/gpt2_weights_wT.bin" \
        "$ROOT/gpt2_weights_fsa.bin"
    do
        if [[ -f "$cand" ]]; then
            WEIGHT_SRC="$cand"
            break
        fi
    done
fi

if [[ -n "$WEIGHT_SRC" ]]; then
    echo "Including FSA W^T weights: $WEIGHT_SRC"
    cp -vL "$WEIGHT_SRC" "$OUT_DIR/weights/gpt2_weights_wT.bin"
    [[ -f "$ROOT/weights/SHA256SUMS" ]] && cp -v "$ROOT/weights/SHA256SUMS" "$OUT_DIR/weights/WEIGHTS_SHA256.txt"
else
    rmdir "$OUT_DIR/weights" 2>/dev/null || true
fi

echo "=== [4/5] Generating ws2 helper script, README & SHA256SUMS ==="
cat > "$OUT_DIR/run_ws2_gpt2.sh" <<'EOF'
#!/usr/bin/env bash
# Helper script to run VCU118 bring-up & GPT-2 124M inference on ws2.
# Open USB-UART0 in another terminal first:
#   picocom -b 115200 /dev/ttyUSB0   # (or /dev/ttyUSB1)
#
# Usage:
#   ./run_ws2_gpt2.sh smoke              # Step 1: Program FPGA + DDR4 smoke test
#   ./run_ws2_gpt2.sh dualmode           # Step 2: 32x32 GEMM + Softmax test (no reprogram)
#   ./run_ws2_gpt2.sh gpt2 [weights.bin] # Step 3: Load W^T weights + run GPT-2 124M (no reprogram)
#   ./run_ws2_gpt2.sh gpt2_fast          # Re-run GPT-2 without reloading DDR4 weights (~2s)
#   ./run_ws2_gpt2.sh all  [weights.bin] # Run Step 1 -> Step 2 -> Step 3 sequentially
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

MODE="${1:-all}"
WEIGHTS="${2:-weights/gpt2_weights_wT.bin}"
VIVADO="${VIVADO:-vivado}"

run_smoke() {
    echo ">>> [Step 1] Programming VCU118 + DDR4 Smoke Test..."
    "$VIVADO" -mode batch -nojournal -nolog -source run_vcu118_jtag.tcl \
        -tclargs firmware/ddr4_smoke_v84_fpga.bin
}

run_dualmode() {
    echo ">>> [Step 2] Running 32x32 Dual-Mode GEMM + Softmax Test (no_prog)..."
    "$VIVADO" -mode batch -nojournal -nolog -source run_vcu118_jtag.tcl \
        -tclargs firmware/fsa_dualmode_test_fpga.bin "" no_prog
}

run_gpt2() {
    if [[ ! -f "$WEIGHTS" ]]; then
        echo "ERROR: Missing FSA transposed weights: $WEIGHTS" >&2
        echo "Pass path explicitly: ./run_ws2_gpt2.sh gpt2 /path/to/gpt2_weights_wT.bin" >&2
        exit 1
    fi
    echo ">>> [Step 3] Loading GPT-2 124M W^T weights ($WEIGHTS) + running inference (no_prog)..."
    "$VIVADO" -mode batch -nojournal -nolog -source run_vcu118_jtag.tcl \
        -tclargs firmware/gpt2_inference_hardware_int_fpga.bin "$WEIGHTS" no_prog
}

run_gpt2_fast() {
    echo ">>> [Step 3 fast] Re-running GPT-2 124M (weights already in DDR4 0xC0000000)..."
    "$VIVADO" -mode batch -nojournal -nolog -source run_vcu118_jtag.tcl \
        -tclargs firmware/gpt2_inference_hardware_int_fpga.bin "" no_prog
}

case "$MODE" in
    smoke)     run_smoke ;;
    dualmode)  run_dualmode ;;
    gpt2)      run_gpt2 ;;
    gpt2_fast) run_gpt2_fast ;;
    all)
        run_smoke
        echo ">>> Check UART for DDR4 Smoke PASS (16/16 words), then press Enter to continue..."
        read -r _
        run_dualmode
        echo ">>> Check UART for Dual-Mode PASS (GEMM 0 mismatch, Softmax <=1 LSB), then press Enter..."
        read -r _
        run_gpt2
        ;;
    *)
        echo "Usage: $0 {smoke|dualmode|gpt2 [weights]|gpt2_fast|all [weights]}" >&2
        exit 1
        ;;
esac
EOF
chmod +x "$OUT_DIR/run_ws2_gpt2.sh"

cat > "$OUT_DIR/README_WS2.txt" <<'EOF'
VCU118 LPU v3.2.0 — Complete Bring-Up & GPT-2 124M Inference Bundle
===================================================================
Build specs:
  - FPGA: VCU118 (xcvu9p-flga2104-2L-e), 50 MHz SoC/FSA, 300 MHz DDR4 UI
  - Timing: WNS = +0.098 ns, WHS = +0.010 ns, 0 failing endpoints, 0 route errors
  - Fixes included:
      1. fsa_wide_dma (4x64-bit DDR4 -> ddr4_smc S01..S04, 1x128-bit SRAM -> fsa_sram)
      2. Dedicated JTAG debug_host (no axi4_arb2 deadlock) + clk_table (0x40001000) + TlulErrorResponder Get fix
      3. sram_socket register slice (fixes DDR4 smoke SRAM beat drops)
      4. CLOCK_DELAY_GROUP + USER_CLOCK_ROOT X4Y12 (clean timing closure)
      5. SW: fsa_poll_done() PLIC fix, Dual-Mode Softmax Run 2a/2b + drain fix,
         Opt 2 Double-Buffer W (sem 0/2) + Preload A (M=1, spad_stride=0)

Expected SHA256 of FSA W^T weights (gpt2_weights_wT.bin):
  5eef3234e885c4647b41bfd63c6831becddc59a41aa5651acd736659c4925288

Steps on ws2:
  0. Open USB-UART0 console (115200 8N1, CP2105):
       picocom -b 115200 /dev/ttyUSB0   # (or /dev/ttyUSB1)

  1. Program FPGA + DDR4 Smoke Test (verify clk_table=50 MHz, LED AY30 ON, 16/16 words PASS):
       ./run_ws2_gpt2.sh smoke

  2. Dual-Mode 32x32 GEMM + Softmax Test (no reprogram, ~2s):
       ./run_ws2_gpt2.sh dualmode

  3. GPT-2 124M Single-Token Inference (loads 156 MB W^T weights into DDR4 0xC0000000):
       ./run_ws2_gpt2.sh gpt2
       # (or pass existing path on ws2: ./run_ws2_gpt2.sh gpt2 /path/to/gpt2_weights_wT.bin)
     Expected UART output:
       Input Token: 15496 -> Next Token: 11  (target ~12-15M cycles / ~3.3-4.2 tok/s @ 50 MHz)

  4. Re-run GPT-2 without reloading 156 MB weights (fast ~2s):
       ./run_ws2_gpt2.sh gpt2_fast
EOF

(cd "$OUT_DIR" && sha256sum lpu_vcu118_v103.{bit,ltx,mmi} run_vcu118_jtag.tcl firmware/*.bin > SHA256SUMS.txt)
if [[ -f "$OUT_DIR/weights/gpt2_weights_wT.bin" ]]; then
    (cd "$OUT_DIR" && sha256sum weights/gpt2_weights_wT.bin >> SHA256SUMS.txt)
fi

echo "=== [5/5] Creating archive: $OUT_TAR ==="
tar -czf "$OUT_TAR" -C "$OUT_BASE" "$BUNDLE_NAME"
rm -rf "$OUT_DIR"

echo ""
echo "=== DONE ==="
ls -lh "$OUT_TAR"
tar -tzf "$OUT_TAR"
