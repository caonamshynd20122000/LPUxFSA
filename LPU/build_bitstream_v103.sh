#!/usr/bin/env bash
set -euo pipefail

cd /data/namcv10/LPU

echo "=== [1/3] Building Bazel Chisel & ROM inputs ==="
bazel build //hdl/chisel/src/soc:lpu_chisel_subsystem_highmem_cc_library_emit_verilog
bazel build //hdl/chisel/src/bus:Axi2TLUL.sv
bazel build //sw/systolic:ddr4_smoke_v84_fpga

DEFAULT_GS="/data/namcv10/LPU/bazel-bin/fpga/build.build_chip_zcu102_bitstream_highmem_rom/com.google.lpu_fpga_chip_zcu102_0.1/synth-vivado/src"
CACHED_GS="/data/namcv10/LPU/.gs_cache_v103_src"

echo "=== [2/3] Resolving FuseSoC staged RTL (GS_DIR) ==="
if [[ -d "$DEFAULT_GS" ]]; then
    export GS_DIR="$DEFAULT_GS"
    echo "Using bazel-bin GS_DIR: $GS_DIR"
elif [[ -d "$CACHED_GS/lowrisc_tlul_headers_0.1" ]]; then
    export GS_DIR="$CACHED_GS"
    echo "Using cached GS_DIR: $GS_DIR"
else
    echo "Staging FuseSoC RTL via --sandbox_debug (Vivado synth inside Bazel may stop as expected)..."
    TMP_LOG="/tmp/bazel_fusesoc_stage_$$.log"
    set +e
    bazel build --sandbox_debug //fpga:build_chip_zcu102_bitstream_highmem_rom 2>&1 | tee "$TMP_LOG"
    set -e

    if [[ -d "$DEFAULT_GS" ]]; then
        export GS_DIR="$DEFAULT_GS"
    else
        SANDBOX_RUNME=$(grep -oE '/[^ :]+/com\.google\.lpu_fpga_chip_zcu102_0\.1/synth-vivado/com\.google\.lpu_fpga_chip_zcu102_0\.1\.runs/synth_1/runme\.log' "$TMP_LOG" | tail -n 1 || true)
        if [[ -z "$SANDBOX_RUNME" ]]; then
            echo "ERROR: Could not locate FuseSoC sandbox path in $TMP_LOG"
            exit 1
        fi
        SANDBOX_GS="${SANDBOX_RUNME%/com.google.lpu_fpga_chip_zcu102_0.1.runs/synth_1/runme.log}/src"
        if [[ ! -d "$SANDBOX_GS" ]]; then
            echo "ERROR: Staged src directory not found at: $SANDBOX_GS"
            exit 1
        fi
        rm -rf "$CACHED_GS"
        cp -rL "$SANDBOX_GS" "$CACHED_GS"
        export GS_DIR="$CACHED_GS"
        echo "Cached FuseSoC staged RTL to: $GS_DIR"
    fi
    rm -f "$TMP_LOG"
fi

echo "=== [3/3] Launching Vivado build_v103.tcl ==="
free -h
exec vivado -mode batch -source fpga/scripts/build_v103.tcl
