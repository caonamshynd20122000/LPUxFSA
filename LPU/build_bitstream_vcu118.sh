#!/usr/bin/env bash
set -euo pipefail

cd /data/namcv10/LPU

echo "=== [1/3] Building Bazel Chisel & ROM inputs ==="
bazel build //sw/systolic:ddr4_smoke_v84_fpga
bazel build //hdl/chisel/src/bus:Axi2TLUL.sv
bazel build //hdl/chisel/src/soc:lpu_chisel_subsystem_highmem_cc_library_emit_verilog

DEFAULT_GS="/data/namcv10/LPU/bazel-bin/fpga/build.build_chip_zcu102_bitstream_highmem_rom/com.google.lpu_fpga_chip_zcu102_0.1/synth-vivado/src"
CACHED_GS="/data/namcv10/LPU/.gs_cache_v103_src"

echo "=== [2/3] Resolving FuseSoC staged RTL (GS_DIR) ==="
if [[ -f "$DEFAULT_GS/pulp-platform_riscv-dbg_0.1_0/pulp_riscv_dbg/src/dm_pkg.sv" ]]; then
    export GS_DIR="$DEFAULT_GS"
elif [[ -f "$CACHED_GS/pulp-platform_riscv-dbg_0.1_0/pulp_riscv_dbg/src/dm_pkg.sv" ]]; then
    export GS_DIR="$CACHED_GS"
else
    echo "Staging FuseSoC RTL into $CACHED_GS ..."
    TMP_LOG="/tmp/bazel_fusesoc_stage_$$.log"
    SB_ROOT="/bazel-cache/xdg/bazel/_bazel_namcv10/562cf84fd86e1b6549a0f3290cdbe06c/sandbox/linux-sandbox"
    bazel build //fpga:build_chip_zcu102_bitstream_highmem_rom > "$TMP_LOG" 2>&1 &
    BZ_PID=$!
    COPIED=0
    for _ in $(seq 1 120); do
        FOUND_DM=$(find "$SB_ROOT" -maxdepth 10 -path "*/synth-vivado/src/pulp-platform_riscv-dbg_0.1_0/pulp_riscv_dbg/src/dm_pkg.sv" 2>/dev/null | head -n 1 || true)
        if [[ -n "$FOUND_DM" ]]; then
            STAGE_SRC="${FOUND_DM%/pulp-platform_riscv-dbg_0.1_0/pulp_riscv_dbg/src/dm_pkg.sv}"
            rm -rf "$CACHED_GS"
            cp -rL "$STAGE_SRC" "$CACHED_GS"
            COPIED=1
            break
        fi
        if ! kill -0 "$BZ_PID" 2>/dev/null; then
            break
        fi
        sleep 2
    done
    kill "$BZ_PID" 2>/dev/null || true
    wait "$BZ_PID" 2>/dev/null || true
    if [[ "$COPIED" -ne 1 ]]; then
        echo "ERROR: Failed to stage FuseSoC RTL into $CACHED_GS. Bazel log:"
        tail -n 30 "$TMP_LOG" || true
        rm -f "$TMP_LOG"
        exit 1
    fi
    rm -f "$TMP_LOG"
    export GS_DIR="$CACHED_GS"
    echo "Cached FuseSoC staged RTL to: $GS_DIR"
fi

echo "=== [3/3] Launching Vivado build_vcu118.tcl ==="
free -h
exec vivado -mode batch -source fpga/scripts/build_vcu118.tcl "$@"
