package(default_visibility = ["//visibility:public"])

load("//rules:lpu_v2.bzl", "lpu_v2_binary")

# Cross-platform INT8 quantisation utilities (items 1–3 compile on RISC-V;
# item 4 — .qmat file I/O and quantize_gpt2_weights — excluded on RISC-V via
# #ifndef __riscv preprocessor guard).
#
# No target_compatible_with — usable on both host (x86) and lpu_v2.
#
# Compile checks:
#   Host (scalar path only):
#     gcc -std=c99 -Wall -Wextra -c -x c /dev/null \
#         -include sw/systolic/quantize.h -o /dev/null
#   RISC-V (items 1–3 only; item 4 excluded by preprocessor):
#     riscv32-unknown-elf-gcc -std=c99 -Wall \
#         -march=rv32imf_zve32x_zicsr_zifencei \
#         -c -x c /dev/null -include sw/systolic/quantize.h -o /dev/null
cc_library(
    name = "quantize",
    hdrs = ["quantize.h"],
)

# Integer-only (I-BERT-style) GPT-2 operator kernels — fixed-point requant,
# integer LayerNorm/GELU/Softmax/residual/attention. Scaffold landed in PR1
# (gpt2_qmul_t + rounding-shift primitive); kernels filled in by PR3..PR7.
# Pure integer, no FPU — see doc/AUDIT.md. Header-only, host- and RISC-V-buildable.
#
# FP-free gate (run on any binary that links the integer path):
#   tools/check_no_fp.sh <elf>
#
# Compile checks:
#   Host:
#     gcc -std=c99 -Wall -Wextra -c -x c /dev/null \
#         -include sw/systolic/gpt2_int_ops.h -o /dev/null
#   RISC-V:
#     riscv32-unknown-elf-gcc -std=c99 -Wall \
#         -march=rv32imf_zve32x_zicsr_zifencei \
#         -c -x c /dev/null -include sw/systolic/gpt2_int_ops.h -o /dev/null
cc_library(
    name = "gpt2_int_ops",
    hdrs = ["gpt2_int_ops.h"],
)

# Init-time producer of fixed-point requant params: float scale -> (mult,shift).
# Uses <math.h> (frexp/llround) and runs at setup only, never on the hot path —
# kept separate from the pure-integer gpt2_int_ops so the hot-path header stays
# FPU-free. See doc/AUDIT.md (PR2). Header-only, host- and RISC-V-buildable.
cc_library(
    name = "gpt2_qparams",
    hdrs = ["gpt2_qparams.h"],
    deps = [":gpt2_int_ops"],
)

# Unit test for the PR2 integer requant metadata path: validates that
# gpt2_quantize_multiplier() + gpt2_apply_qmul_i32() reproduce round(acc * scale)
# for representative scales/accumulators. Pure CPU math (no systolic RTL) — runs
# on the cheap core_mini_highmem_axi_sim.
#
# Run:
#   bazel build //sw/systolic:gpt2_qparams_test
#   <core_mini_highmem_axi_sim> --binary gpt2_qparams_test.elf
lpu_v2_binary(
    name = "gpt2_qparams_test",
    srcs = ["gpt2_qparams_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [
        ":gpt2_int_ops",
        ":gpt2_qparams",
    ],
)

# Unit test for the PR3 integer requant vector kernel: gpt2__requant_i32 vs the
# float gpt2__requant formula (+/-1 LSB), incl. INT8 saturation. Pure CPU math.
#
# Run:
#   bazel build //sw/systolic:gpt2_requant_test
#   <core_mini_highmem_axi_sim> --binary gpt2_requant_test.elf
lpu_v2_binary(
    name = "gpt2_requant_test",
    srcs = ["gpt2_requant_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [
        ":gpt2_int_ops",
        ":gpt2_qparams",
    ],
)

# Unit test for the PR4 integer residual add: gpt2__residual_add_i vs the float
# gpt2__residual_add formula (+/-1 LSB; exact when an operand ratio is 1).
#
# Run:
#   bazel build //sw/systolic:gpt2_residual_test
#   <core_mini_highmem_axi_sim> --binary gpt2_residual_test.elf
lpu_v2_binary(
    name = "gpt2_residual_test",
    srcs = ["gpt2_residual_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [
        ":gpt2_int_ops",
        ":gpt2_qparams",
    ],
)

# Unit test for the PR5 integer LayerNorm: gpt2__layer_norm_i vs the float
# gpt2__layer_norm formula (+/-2 LSB) incl. scale-invariance + low/zero variance.
#
# Run:
#   bazel build //sw/systolic:gpt2_layernorm_test
#   <core_mini_highmem_axi_sim> --binary gpt2_layernorm_test.elf
lpu_v2_binary(
    name = "gpt2_layernorm_test",
    srcs = ["gpt2_layernorm_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [
        ":gpt2_int_ops",
        ":gpt2_qparams",
    ],
)

# Unit test for the PR6 integer GELU: replicates the LUT bake and checks
# gpt2__gelu_i lookup vs the float GELU bit-for-bit (max |diff| = 0).
#
# Run:
#   bazel build //sw/systolic:gpt2_gelu_test
#   <core_mini_highmem_axi_sim> --binary gpt2_gelu_test.elf
lpu_v2_binary(
    name = "gpt2_gelu_test",
    srcs = ["gpt2_gelu_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [":gpt2_int_ops"],
)

# Unit test for the PR7 integer softmax+attention: builds the exp LUT + per-layer
# attention multipliers via gpt2_kvcache_init_int_params (GPT2_INT_ONLY) and
# checks gpt2__attention_kv_i vs the float gpt2__attention_kv (+/-2 LSB).
#
# Run:
#   bazel build //sw/systolic:gpt2_softmax_test
#   <core_mini_highmem_axi_sim> --binary gpt2_softmax_test.elf
lpu_v2_binary(
    name = "gpt2_softmax_test",
    srcs = ["gpt2_softmax_test.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [":gpt2_kvcache"],
)

# Double-buffered weight tile streaming for the 32×32 systolic array.
#
# Provides DMA-backed non-blocking prefetch of weight tiles from DDR4 →
# SRAM staging, overlapping the transfer with systolic compute.  Falls back
# to synchronous memcpy when use_dma=0 (simulation / bring-up).
#
# Depends on systolic_driver for WEIGHT_BUF/INPUT_BUF MMIO helpers and
# mmio_read32/mmio_write32.  No target_compatible_with — compiles on host
# (for unit testing) and lpu_v2.
#
# Compile checks:
#   Host:
#     gcc -std=c99 -Wall -Wextra -c -x c /dev/null \
#         -include sw/systolic/weight_loader.h -o /dev/null
#   RISC-V:
#     riscv32-unknown-elf-gcc -std=c99 -Wall \
#         -march=rv32imf_zve32x_zicsr_zifencei \
#         -c -x c /dev/null -include sw/systolic/weight_loader.h -o /dev/null
# Matmul back end for the FSA 32x32 INT8 array (compile with -DLPU_FSA to select it in gpt2_layer.h).
cc_library(
    name = "fsa_fc",
    hdrs = [
        "fsa_fc.h",
        "fsa_driver.h",
    ],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
)

cc_library(
    name = "weight_loader",
    hdrs = [
        "weight_loader.h",
        "fsa_driver.h",
    ],
    deps = [":systolic_driver"],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
)

# Header-only library wrapping the bare-metal systolic array driver.
# Depends on nothing beyond the standard C library — all MMIO helpers are
# defined inline in the header itself.
cc_library(
    name = "systolic_driver",
    hdrs = ["systolic_driver.h"],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
)

# GPT-2 tokenizer decode tables + header-only decoder (SW-2).
# gpt2_tokenizer_tables.h is generated by sw/ref/gen_tokenizer_tables.py.
# Table data is ~560 KB — link binary to SRAM (4 MB), not DTCM.
cc_library(
    name = "gpt2_tokenizer",
    hdrs = [
        "gpt2_tokenizer.h",
        "gpt2_tokenizer_tables.h",
    ],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
)

# Bare-metal integration test for the 32×32 systolic array.
#
# Memory layout requirements:
#   stack_size_bytes = 16384 — systolic_fc_int8() allocates three 32×32
#     tile buffers on the stack (1 KiB INT8 + 1 KiB INT8 + 4 KiB INT32 = 6 KiB).
#   dtcm_size_kbytes = 64    — test matrices + stack exceed the 32 KiB default.
#
# Run in simulation:
#   bazel run //sw/systolic:systolic_driver_test
# Run on hardware (load ELF via FTDI/JTAG):
#   bazel build //sw/systolic:systolic_driver_test && \
#     <load systolic_driver_test.elf>
lpu_v2_binary(
    name = "systolic_driver_test",
    srcs = ["systolic_driver_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 16384,
    deps = [":systolic_driver"],
)

# End-to-end test for the TLUL Bridge Burst Aggregation (M1).
#
# Verifies that consecutive CPU writes to Weight SRAM and Ifmap SRAM are
# aggregated into AXI4 bursts by the bridge, significantly reducing write
# overhead per tile (from ~1280 to ~776 cycles).
#
# Uses cycle counters (rdcycle64) for high-resolution timing verification.
#
# Run:
#   bazel run //sw/systolic:bridge_e2e_test
lpu_v2_binary(
    name = "bridge_e2e_test",
    srcs = ["bridge_e2e_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 16384,
    deps = [
        ":systolic_driver",
        ":weight_loader",
    ],
)

# GPT-2 124M linear layer inference benchmark.
#
# Runs three 128×128 INT8 linear projections representing:
#   - Attention output projection subset (W_o, 4×4 tiles)
#   - Attention Q-projection subset     (W_q, 4×4 tiles)
#   - MLP FC1 proxy                     (W_1, 4×4 tiles)
#
# Sim dimensions are 128×128 (16 tiles/layer) for reasonable sim runtime.
# For full GPT-2 768×768 on real hardware: set TEST_K=TEST_N=768 in
# gpt2_linear.c and increase dtcm_size_kbytes to 1024 here.
#
# Memory layout (sim, 128×128):
#   itcm_size_kbytes = 64  — code + printf + tiling loops
#   dtcm_size_kbytes = 64  — weight 128×128 INT8 = 16 KB + buffers + stack
#   stack_size_bytes = 16384 — systolic_fc_int8 tile buffers (6 KB)
# Integration test for weight_loader.h (double-buffered tiling, memcpy path).
#
# Tests M=1 (single-token) and M=32 (batched) FC layers with K=64, N=64
# (4×4 = 16 tiles each).  Compares against CPU scalar reference.
#
# Memory layout:
#   itcm_size_kbytes = 32   — code + printf
#   dtcm_size_kbytes = 64   — weight matrices (64×64 = 4 KB × 2 layouts),
#                             input/output arrays, staging buffers
#   stack_size_bytes = 8192 — a_tile (1 KB) + c_tile (4 KB) + headroom
#
# Run:
#   bazel build //sw/systolic:weight_loader_test
#   <sim> --binary weight_loader_test.elf
lpu_v2_binary(
    name = "weight_loader_test",
    srcs = ["weight_loader_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [":weight_loader"],
)

# systolic_wl_fc integration test — 8 configurations covering every branch
# of the double-buffer loop; designed to run via cosim_gpt2_sim (real RTL).
# Uses use_dma=0 (scalar fallback) — DMA mode 2 cannot be exercised in the
# TLM-based cosim_gpt2_sim (no DMA master port in Xbar.h).
#
# Branches covered:
#   A — 1 tile total (no prefetch ever)
#   B — K-only 2 tiles (prefetch fires once)
#   C — N-carry wrap (next_tk wraps, next_tj advances)
#   D — 4 tiles (K-wrap + N-advance)
#   E — M=32 full M-tile (no zero-padding)
#   F — M=33 partial M-tile (zero-padding guard in wl__pack_input / wl__accumulate)
#
# Memory (64 KB DTCM):
#   w_rowmaj + w_tiled : 8 KB, a_buf : 2 KB, y_hw + y_ref : 17 KB,
#   staging : 2 KB, stack (systolic_wl_fc tiles) : 5 KB  → ~34 KB total
#
# Run:
#   bazel build //sw/systolic:gpt2_linear_wl
#   bazel build //tests/verilator_sim:cosim_gpt2_sim
#   cosim_gpt2_sim --binary gpt2_linear_wl.elf
lpu_v2_binary(
    name = "gpt2_linear_wl",
    srcs = ["gpt2_linear_wl.c"],
    # R3/R4: validate the array K-tile accumulate + controller auto-sequence
    # (M=1) paths vs golden in cosim. use_dma=0 exercises the auto-seq driver
    # (wl__cpu_load_ifmap + NUM_KTILES/auto_seq CSRs) against the real R4 wrapper.
    copts = [
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
    ],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 16384,
    deps = [":weight_loader"],
)

# gpt2_linear_dma — full DMA pipeline (use_dma=2) validation binary.
# Identical test matrix to gpt2_linear_wl but initialises weight_loader with
# use_dma=2 so all data movement uses DMA (DDR→SRAM→WEIGHT_BUF, DTCM→INPUT_BUF,
# OUTPUT_BUF→DTCM).
#
# REQUIRES: CrossbarConfig "systolic" in DMA connections (fixed) +
#           FPGA hardware or a future Verilator sim with DMA master port.
#           CANNOT run in cosim_gpt2_sim (TLM Xbar.h has no DMA master port).
#
# Build:
#   bazel build //sw/systolic:gpt2_linear_dma
# Run (FPGA only):
#   <load ELF via FTDI SPI or JTAG>
lpu_v2_binary(
    name = "gpt2_linear_dma",
    srcs = ["gpt2_linear_dma.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 1024,
    stack_size_bytes = 16384,
    deps = [":weight_loader"],
)

# gpt2_linear_dma_direct — same 8-case use_dma=2 matrix as gpt2_linear_dma, but
# enables the matmul-glue DMA-direct-to-SRAM-output lever (WL_DMA_DIRECT_OUTPUT).
# In the batched M>1 accumulate drain, OUTPUT_SRAM is DMA'd straight into the
# strided hidden-state `output` rows (per-row contiguous DMAs), eliminating the
# c_tile staging drain + the mc*32 uncached-SRAM CPU strided copy.
#
# WL_ARRAY_ACCUMULATE is required so the M=32 case (Test 7) takes the HW K-tile
# accumulate path (tiles_m==1 -> batched Site 3) where the direct drain lives;
# M=33 (Test 8) still validates the non-direct fallback (tiles_m==2). Output
# bit-identical to gpt2_linear_dma in cosim (real DmaEngine + systolic RTL).
#
# Build:
#   bazel build //sw/systolic:gpt2_linear_dma_direct
# Run (cosim):
#   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#   ELF=$(find /data/.../bazel -name "gpt2_linear_dma_direct.elf" \
#               -not -path "*sandbox*" | head -1)
#   $SIM --binary $ELF
lpu_v2_binary(
    name = "gpt2_linear_dma_direct",
    srcs = ["gpt2_linear_dma.c"],
    copts = [
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_DMA_DIRECT_OUTPUT",
    ],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 1024,
    stack_size_bytes = 16384,
    deps = [":weight_loader"],
)

# gpt2_linear_dma_big — same use_dma=2 DMA path at FULL GPT-2 linear scale
# (K=768 N=768, tiles_k=24 tiles_n=24) against real DmaEngine + systolic RTL.
# Reproduces the FPGA "hang after ~8 N-tiles" regime in cosim (existing cases
# only reach tiles_n=2). Buffers in SRAM (4 MB cosim window).
lpu_v2_binary(
    name = "gpt2_linear_dma_big",
    srcs = ["gpt2_linear_dma_big.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 1024,
    stack_size_bytes = 16384,
    deps = [":weight_loader"],
)

# DMA engine end-to-end test — all buffers in SRAM (0x20200000+) to bypass
# the DTCM-inaccessibility constraint in cosim (CPU DTCM is internal to
# VCoreMiniHighmemAxi and unreachable by the DMA master port).
#
# Two test cases:
#   Case 1: 1×1 tile M=1 K=32 N=32  — descriptor read, Phase A→B→C, STATUS poll
#   Case 2: 2×2 tiles M=1 K=64 N=64 — K-strip fill, N-loop, K-accumulation
#
# Run:
#   bazel build //sw/systolic:dma_sram_test
#   bazel build //tests/verilator_sim:cosim_gpt2_sim
#   cosim_gpt2_sim --binary dma_sram_test.elf
lpu_v2_binary(
    name = "dma_sram_test",
    srcs = ["dma_sram_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [":systolic_driver"],
)

# Header-only GPT-2 decoder layer (12-step forward pass via systolic array).
# Requires weight_loader for systolic_wl_fc + wl_pack_tiled.
# Includes gpt2_kvcache.h for gpt2_layer_forward_kv() (Phase 3 KV cache path).
cc_library(
    name = "gpt2_layer",
    hdrs = ["gpt2_layer.h"],
    deps = [
        ":gpt2_kvcache",
        ":weight_loader",
        ":fsa_fc",
        ":quantize",
        ":gpt2_int_ops",
        ":gpt2_qparams",
    ],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
)

# TDD integration test for gpt2_layer.h.
# Runs on cosim_gpt2_sim (real systolic RTL) with d=32, d_ff=64, seq=1.
#
# Tests:
#   1. Zero weights: output == input ± 2  (residual bypass)
#   2. Patterned weights: hardware vs scalar C reference within ± 2
#
# Memory (compact test dimensions):
#   itcm_size_kbytes = 64  — code + printf + gpt2_layer_forward
#   dtcm_size_kbytes = 64  — weights (4×~3KB tiled + row-major) + buffers
#   stack_size_bytes = 8192 — systolic_wl_fc a_tile/c_tile (5 KB) + headroom
#
# Run:
#   bazel build //sw/systolic:gpt2_layer_test
#   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_layer_test.elf" \
#               -not -path "*sandbox*" | head -1)
#   $SIM --binary $ELF
lpu_v2_binary(
    name = "gpt2_layer_test",
    srcs = ["gpt2_layer_test.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [":gpt2_layer"],
)

# Phase 3: batched prefill (gpt2_layer_forward_kv_batched) vs serial, bit-identical.
lpu_v2_binary(
    name = "gpt2_batch_prefill_test",
    srcs = ["gpt2_batch_prefill_test.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [":gpt2_layer"],
)

# Header-only full GPT-2 inference pipeline.
# Wraps gpt2_layer_forward() loop + token/position embedding + LM head systolic
# matmul + greedy argmax.  seq_len=1 only (no KV-cache).
#
# Override GPT2_INF_MAX_D_MODEL / GPT2_INF_MAX_VOCAB before #include to
# reduce static scratch for small-d testing (e.g. d=32, vocab=64).
cc_library(
    name = "gpt2_inference",
    hdrs = ["gpt2_inference.h"],
    deps = [
        ":gpt2_layer",
    ],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
)

# "First light" TDD integration test for gpt2_inference.h.
# Exercises the full single-token pipeline on cosim_gpt2_sim (real RTL):
#   token embed → pos embed → 2×gpt2_layer_forward → final LN → LM head → argmax
#
# Tiny dimensions for cosim: d_model=32, d_ff=64, vocab=64, n_layers=2.
#
# Tests:
#   1. Zero weights: all logits=0, next_token=0
#   2. Patterned weights: hw vs scalar ref within ±4, argmax exact
#   3. Invalid token: returns -1
#
# Memory layout (64 KB DTCM):
#   Static weights (1 layer × 4 matrices × row+tiled): ~16 KB
#   Embeddings + LM head: ~4 KB
#   gpt2_layer.h scratch + gpt2_inference.h scratch: ~3 KB
#   Stack: gpt2_inference_forward LM-head inline (5 KB) +
#          gpt2_layer_forward FC inlines (5 KB) are live simultaneously
#          → ~11 KB peak; stack_size_bytes = 16384 required
#   Code + printf: ~5 KB   Total: ~33 KB static + 16 KB stack
#
# Run:
#   bazel build //sw/systolic:gpt2_inference_test
#   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_inference_test.elf" \
#               -not -path "*sandbox*" | head -1)
#   $SIM --binary $ELF
lpu_v2_binary(
    name = "gpt2_inference_test",
    srcs = ["gpt2_inference_test.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 16384,  # gpt2_inference_forward (LM head inline 5 KB) +
                               # gpt2_layer_forward (4×FC inline 5 KB) live
                               # simultaneously → ~11 KB peak + headroom
    linkopts = ["-u _printf_float"],  # enable float %f in newlib printf
    deps = [":gpt2_inference"],
)

# TDD integration test for wl_requantize_output() — H2 online INT8 requant.
#
# Tests:
#   1. Basic requant: scale=1.0, clamping, rounding, zero
#   2. Scaled requant: combined_scale = input_scale * weight_scale / out_scale
#   3. Chained FC: FC1 → requant → FC2 vs scalar reference (±2 tolerance)
#
# Run:
#   bazel build //sw/systolic:weight_loader_requant_test
#   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#   ELF=$(find /data/sonlm6/cache/bazel -name "weight_loader_requant_test.elf" \
#               -not -path "*sandbox*" | head -1)
#   $SIM --binary $ELF
lpu_v2_binary(
    name = "weight_loader_requant_test",
    srcs = ["weight_loader_requant_test.c"],
    semihosting = True,
    itcm_size_kbytes = 32,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    deps = [":weight_loader"],
)

# Bare-metal tokenizer decode test — SW-2
#
# Verifies gpt2_tokenizer.h decode functions against known GPT-2 token mappings.
# Table data (~560 KB) is placed in SRAM (4 MB); DTCM holds only stack + locals.
#
# Tests: single-token decode, sequence decode, return-value correctness, error paths.
#
# Run:
#   bazel build //sw/systolic:gpt2_tokenizer_test
#   SIM=bazel-bin/tests/verilator_sim/core_mini_highmem_axi_sim
#   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_tokenizer_test.elf" \
#               -not -path "*sandbox*" | head -1)
#   $SIM --binary $ELF
lpu_v2_binary(
    name = "gpt2_tokenizer_test",
    srcs = ["gpt2_tokenizer_test.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 8192,
    copts = ["-fno-builtin-strcmp", "-fno-builtin-memcmp", "-fno-builtin-strlen"],
    deps = [":gpt2_tokenizer"],
)

# ROM-targeted variant of gpt2_linear_dma for ZCU102 FPGA hardware validation.
#
# Links to ROM (0x10000000) so the NPU boots from the on-chip BRAM ROM.
# Uses //fpga:rom_boot_crt0 (.data copy from ROM to DTCM, no HTIF).
# Uses //fpga:rom_gloss to route printf() to the NPU UART at 0x40000000
# instead of the HTIF semihosting protocol (which blocks on real hardware).
#
# Build:
#   bazel build //sw/systolic:gpt2_linear_dma_rom
# Then generate a vmem from the .vmem output for Vivado MemInitFile.
lpu_v2_binary(
    name = "gpt2_linear_dma_rom",
    srcs = ["gpt2_linear_dma.c"],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/rom_highmem_16k_stack.ld",
    deps = [
        ":weight_loader",
        "//fpga:rom_gloss",
    ],
)

# ITCM-loadable FPGA variant of gpt2_linear_dma (loaded via SPI/zcu102_loader).
#
# Same as gpt2_linear_dma_rom but links .text to ITCM 0x0 (so SPI loader can
# write it). Uses //fpga:rom_boot_crt0 + //fpga:rom_gloss so printf reaches
# the NPU hardware UART (NOT the NOP //toolchain/crt _write or HTIF semihost).
#
# Run on ZCU102 (after bringup with por_bringup_zcu102.tcl):
#   zcu102_loader --serial <S> --load_elf <elf> --highmem --start_core
lpu_v2_binary(
    name = "gpt2_linear_dma_fpga",
    srcs = ["gpt2_linear_dma.c"],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":weight_loader",
        "//fpga:rom_gloss",
    ],
)

lpu_v2_binary(
    name = "ddr4_smoke_v84_fpga",
    srcs = ["ddr4_smoke_v84_fpga.c"],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":weight_loader",
        "//fpga:rom_gloss",
    ],
)

# Minimal CPU<->SRAM write/read isolation test (no weight_loader/DMA/printf).
lpu_v2_binary(
    name = "sram_isolation_test",
    srcs = ["sram_isolation_test.c"],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        "//fpga:rom_gloss",
    ],
)

# FSA bring-up bisect: bounded FSA programs + timed state polling, results
# mirrored to SRAM 0x20051000 (see fsa_bisect_test.c). Never blocks on the FSA.
lpu_v2_binary(
    name = "fsa_bisect_test_fpga",
    srcs = ["fsa_bisect_test.c"],
    hdrs = ["fsa_driver.h"],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        "//fpga:rom_gloss",
    ],
)

lpu_v2_binary(
    name = "gpt2_inference_hardware",
    srcs = ["gpt2_inference_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    semihosting = True,
    itcm_size_kbytes = 1024,
    dtcm_size_kbytes = 1024,
    stack_size_bytes = 16384,
    deps = [
        ":gpt2_inference",
    ],
)

# ROM-targeted variant of gpt2_inference_hardware for ZCU102.
lpu_v2_binary(
    name = "gpt2_inference_hardware_rom",
    srcs = ["gpt2_inference_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/rom_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# ITCM-loaded variant for v72+ bitstreams: xsdb loads ELF segments via
# debug_host_axi, ROM stub at 0x10000000 jumps to ITCM 0x0 to enter this binary.
# - GPT2_INF_LOGITS_AT_SRAM places the 200 KB internal logits buffer in NPU SRAM
#   (0x20000000, 1 MB available) instead of DTCM (256 KB, too small).
# - GPT2_INF_MAX_VOCAB=50272 matches the padded vocab size set by
#   gpt2_model_init_from_ddr (default 50257 was too small, caused inference err).
lpu_v2_binary(
    name = "gpt2_inference_hardware_fpga",
    srcs = ["gpt2_inference_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# Integer-only (PR9) single-token inference on FPGA: GPT2_INT_ONLY selects the
# integer kernels for the whole pipeline (embed + layers + final LN; matmuls on
# the systolic array). Definitive integration check — must print "Next Token: 11"
# (the float-static H3-E golden) for Input Token 15496.
lpu_v2_binary(
    name = "gpt2_inference_hardware_int_fpga",
    srcs = ["gpt2_inference_hardware.c"],
    hdrs = [
        "gpt2_weights.h",
        "fsa_driver.h",
        "fsa_fc.h",
    ],
    copts = [
        "-O3",
        "-fno-tree-vectorize",
        "-fno-tree-loop-distribute-patterns",
        "-DFSA_FUSED_FC_RQ",
        "-DFSA_HW_ATTN",
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DGPT2_INT_ONLY",
        # Matmul on the FSA 32x32 INT8 array (fsa_fc.h). Needs the 32x32 INT8 bitstream
        # (lpu_zcu102_v103.bit of 2026-10-27) and a weight blob packed with TRANSPOSED
        # 32x32 tiles (pack_gpt2_weights.py, see fsa_fc.h).
        "-DLPU_FSA",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# R1+bias HW validation (Phase A): single-token inference with WL_HW_REQUANT +
# WL_HW_REQUANT_BIAS so the BIASED layer matmuls (gpt2_layer_forward qkv/proj/
# fc1/fc2) use the wrapper bias-seed + HW read-out requant. Needs the v102
# bitstream (drainer requant + wrapper bias regfile). Expected: same
# "Next Token: 11" as the SW-bias path (bit-exact) -> proves the bias-seed.
lpu_v2_binary(
    name = "gpt2_inference_hardware_r1bias_fpga",
    srcs = ["gpt2_inference_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_INT_ONLY",
        # WL_PROFILE_SUBSTEP intentionally OFF: gpt2_inference_hardware.c doesn't
        # define the profiler counters the WL_HW_REQUANT path references (only the
        # generate .c does), and validation needs the output token, not cycles.
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_HW_REQUANT",
        "-DWL_HW_REQUANT_BIAS",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# Multi-token autoregressive generation on FPGA (L5). Same H3-E fixes as
# gpt2_inference_hardware_fpga (SRAM DMA buffers, K-strip chunking, real-vocab
# argmax) plus KV-cache prefill + generate. Prints generated token IDs over
# UART; host decodes via sw/ref/tokenize.py --decode. KV cache lives in SRAM.
lpu_v2_binary(
    name = "gpt2_generate_hardware_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        # Phase E: per-token dynamic activation quant (coherent multi-token text).
        "-DGPT2_DYNAMIC_ACT_SCALE",
        "-DGPT2_GEN_N_NEW=4",  # fewer tokens → faster FPGA coherence check
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# Integer-only (PR9) multi-token generation on FPGA: GPT2_INT_ONLY selects the
# integer kernels for the entire decoder layer + embed + final LN (matmuls on the
# systolic array). Uses the STATIC-scale path (NOT GPT2_DYNAMIC_ACT_SCALE), so
# gpt2__dyn_scratch is absent and the gen marker at 0x001000F8 is safe to use.
# Output matches the float static path within +/-1-2 (degenerate text — quality
# is the separate dynamic-act axis); this validates the integer HW pipeline.
lpu_v2_binary(
    name = "gpt2_generate_hardware_int_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",     # integer-only decoder layer + embed + final LN
        "-DGPT2_GEN_N_NEW=4",
        # F1 (streaming LM head) DROPPED: it was added on a SRAM miscount (the
        # separate 64 KB WEIGHT_SRAM BRAM was wrongly charged against the 1 MiB),
        # and its multi-call chunk path hangs at vocab=50272 (cosim + HW). The
        # v94-proven full-buffer LM head (196 KB logits) + the 792 KB KV@44 BOTH
        # fit in 1 MiB (~1000 KB, 16 KB headroom) with the re-packed SRAM map in
        # gpt2_generate_hardware.c. Same path r1base/r1meas ran on HW.
        "-DGPT2_INF_NO_STREAM_LMHEAD",
        # Perf (v91+ bitstream, incl. v94): without WL_WEIGHT_STREAM_ENGINE the
        # Phase-A weight fill used the slow per-1KB-tile DMA = 72% of all cycles
        # (~15 MB/s). The R6 streamer (32 B/cycle) cuts fillA 132x → total generate
        # 3.79e9 → 1.07e9 (3.55x), HW-measured on v94 (2026-06-11). WL_ARRAY_ACCUMULATE
        # matches the gpt2_generate_hardware_fpga reference (R3 HW drainer-accumulate).
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",  # R4 HW K-tile walk + resident-ifmap hoist: loadB 33%->9%
        # R1: OutputSramDrainer requants INT32->INT8 on read-out so firmware skips
        # its scalar requant pass. REQUIRES the R1 bitstream (v98+, drainer rq CSRs
        # 0x030/0x034) — on a pre-R1 bitstream (<=v97) the CSR writes are ignored
        # and the drain returns INT32, giving WRONG results. Engages on the no-bias
        # static-KV generate path; biased paths SW-fall-back (see GPT2_MATMUL_RQ).
        "-DWL_HW_REQUANT",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# seq_len=44 throughput measurement: fill the KV cache to its full 44-token
# capacity (default 1-token prompt + GEN_N_NEW=43 -> cur_len reaches 44) and
# dump the per-phase cycle breakdown. Same flags as gpt2_generate_hardware_int_fpga
# (full-buffer LM head + R1 + streamer/accumulate/auto-seq) + WL_PROFILE_SUBSTEP.
# tok/s = 43 / (gen_cycles / 100 MHz) = average decode rate over contexts 1..44.
lpu_v2_binary(
    name = "gpt2_generate_seq44_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=43",   # 1-token prompt + 43 new = 44-token KV fill
        "-DGPT2_INF_NO_STREAM_LMHEAD",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
        "-DWL_HW_REQUANT",
        "-DWL_PROFILE_SUBSTEP",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# 22-input / 22-output throughput: a 22-token prompt (21 batch-prefilled + last
# token folded into gen step 0) + 22 decoded tokens, total seq_len 44. Output
# tok/s = 22 / (gen_cycles / 100 MHz), i.e. INCLUDING the prefill cost. Decode
# runs at higher avg context (22..44) than the 1+43 fill, so it is the realistic
# "prompt + generate" number. Same flags as gpt2_generate_seq44_fpga.
lpu_v2_binary(
    name = "gpt2_generate_22x22_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_PROMPT=464,3139,286,4881,318,3271,11,475,340,373,1690,257,1049,1748,13,632,373,635,290,1115,262,995",
        "-DGPT2_GEN_N_NEW=22",   # 22-token prompt + 22 new = seq_len 44
        "-DGPT2_INF_NO_STREAM_LMHEAD",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
        "-DWL_HW_REQUANT",
        "-DWL_PROFILE_SUBSTEP",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# INT4 KV cache prototype (GPT2_KV_INT4): K/V packed to 4 bits, halving the cache
# to 9 KiB/token so the SAME 792 KiB KV region holds 88 tokens (2x the INT8 44).
# KV_CACHE_MAX_SEQ=88, prompt=1 + GEN_N_NEW=87 -> fills the full 88-token context
# (impossible with INT8 in 1 MiB). First ~43 tokens are directly comparable to
# gpt2_generate_seq44_fpga (INT8) for the 4-bit quality delta.
lpu_v2_binary(
    name = "gpt2_generate_int4_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_KV_INT4",          # 4-bit packed KV cache (9 KiB/token)
        "-DKV_CACHE_MAX_SEQ=88",   # 2x the INT8 44 in the same 792 KiB
        "-DGPT2_GEN_N_NEW=87",     # 1-token prompt + 87 new = full 88-token context
        "-DGPT2_INF_NO_STREAM_LMHEAD",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
        "-DWL_HW_REQUANT",
        "-DWL_PROFILE_SUBSTEP",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# seq_len=88 INT4 measurement variants (need the INT4 cache; INT8 maxes at 44).
# 22-input/66-output and 44-input/44-output, both filling the 88-token context.
lpu_v2_binary(
    name = "gpt2_generate_int4_22x66_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_KV_INT4",
        "-DKV_CACHE_MAX_SEQ=88",
        "-DGPT2_PROMPT=464,3139,286,4881,318,3271,11,475,340,373,1690,257,1049,1748,13,632,373,635,290,1115,262,995",
        "-DGPT2_GEN_N_NEW=66",   # 22-token prompt + 66 new = seq_len 88
        "-DGPT2_INF_NO_STREAM_LMHEAD",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
        "-DWL_HW_REQUANT",
        "-DWL_PROFILE_SUBSTEP",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


lpu_v2_binary(
    name = "gpt2_generate_int4_44x44_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_KV_INT4",
        "-DKV_CACHE_MAX_SEQ=88",
        "-DGPT2_PROMPT=464,3139,286,4881,318,3271,11,475,340,373,1690,257,1049,1748,13,632,373,635,290,1115,262,995,464,3139,286,4881,318,3271,11,475,340,373,1690,257,1049,1748,13,632,373,635,290,1115,262,995",
        "-DGPT2_GEN_N_NEW=44",   # 44-token prompt + 44 new = seq_len 88
        "-DGPT2_INF_NO_STREAM_LMHEAD",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
        "-DWL_HW_REQUANT",
        "-DWL_PROFILE_SUBSTEP",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# R1 measurement variants: isolate R1 (HW requant on the no-bias static-KV layers)
# from the F1 streaming LM head (which hangs at vocab=50272 on HW). KV=18 so the
# v94-proven full-buffer LM head fits (GPT2_INF_NO_STREAM_LMHEAD); full-buffer
# logits at 0x20070000 (after the small KV@18, no collision). Same v101 bitstream +
# already-loaded weights — only the ITCM payload differs. WL_PROFILE_SUBSTEP dumps
# the per-phase cycle breakdown to the mirror+0x80 so the 'rq' bucket (scalar
# requant) can be compared: r1meas (R1 on) should show rq ~ 0 + lower gen_cycles
# than r1base (R1 off, otherwise identical).
[
    lpu_v2_binary(
        name = "gpt2_generate_r1{suffix}_fpga".format(suffix = sfx),
        srcs = ["gpt2_generate_hardware.c"],
        hdrs = ["gpt2_weights.h"],
        copts = [
            "-DGPT2_INF_LOGITS_AT_SRAM=0x20070000",
            "-DGPT2_INF_MAX_VOCAB=50272",
            "-DWL_DBG_MARK=0x0010F004",
            "-DWL_DMA_STALL_DUMP=0x0010F020",
            "-DGPT2_GEN_MARK_ADDR=0x001000F8",
            "-DGPT2_INT_ONLY",
            "-DGPT2_GEN_N_NEW=4",
            "-DKV_CACHE_MAX_SEQ=18",
            "-DGPT2_INF_NO_STREAM_LMHEAD",
            "-DWL_PROFILE_SUBSTEP",
            "-DWL_WEIGHT_STREAM_ENGINE",
            "-DWL_ARRAY_ACCUMULATE",
            "-DWL_AUTO_SEQUENCE",
        ] + rqflag,
        semihosting = False,
        crt = "//fpga:rom_boot_crt0",
        linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
        deps = [
            ":gpt2_inference",
            "//fpga:rom_gloss",
        ],
    )
    for sfx, rqflag in [
        ("meas", ["-DWL_HW_REQUANT"]),
        ("base", []),
        # Phase A R1+bias compile/staging check: builds the WL_HW_REQUANT_BIAS path
        # (drainer bias-seed firmware) so BIASED matmuls can use HW requant. Same
        # payload as r1meas; needs the v102+ bias-regfile bitstream to RUN (the
        # feature is default-off — this target only proves the firmware compiles).
        ("bias", ["-DWL_HW_REQUANT", "-DWL_HW_REQUANT_BIAS"]),
    ]
]

# Profiling variant: int_fpga + WL_PROFILE_SUBSTEP. Accumulates per-phase cycles
# (fillA/pack/loadB/compC/acc) and dumps them to SRAM mirror+0x30 to localize the
# generate-path slowdown (3.76e9 cyc/4tok, ~20x). Same numerics as int_fpga.
lpu_v2_binary(
    name = "gpt2_generate_hardware_int_prof_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=4",
        "-DWL_PROFILE_SUBSTEP",
        "-DWL_WEIGHT_STREAM_ENGINE",  # R6 streamer (32 B/cycle) vs slow per-tile DMA
        "-DWL_ARRAY_ACCUMULATE",      # R3 HW drainer-accumulate vs CPU acc loop
        "-DWL_AUTO_SEQUENCE",         # R4 HW K-tile walk + resident-ifmap hoist (loadB)
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)



# BISECT (temp): which perf flag breaks token correctness? N_NEW=1, expect token 11.
lpu_v2_binary(
    name = "gpt2_generate_hardware_n1_base_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=1",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)

# BISECT (temp): which perf flag breaks token correctness? N_NEW=1, expect token 11.
lpu_v2_binary(
    name = "gpt2_generate_hardware_n1_stream_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=1",
        "-DWL_WEIGHT_STREAM_ENGINE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)

# BISECT (temp): which perf flag breaks token correctness? N_NEW=1, expect token 11.
lpu_v2_binary(
    name = "gpt2_generate_hardware_n1_stream_accum_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=1",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)

# BISECT (temp): which perf flag breaks token correctness? N_NEW=1, expect token 11.
lpu_v2_binary(
    name = "gpt2_generate_hardware_n1_all_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=1",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)


# BISECT (temp): dynamic per-token activation quant — does it give token 11?
lpu_v2_binary(
    name = "gpt2_generate_hardware_n1_dyn_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=1",
        "-DGPT2_DYNAMIC_ACT_SCALE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)


# BISECT (temp): 5-token prompt to validate the position fix for prompt_len>1.
# Golden (gpt2_generate.py, FP32 attn) for [464,3139,286,4881,318] = [11,262,11].
lpu_v2_binary(
    name = "gpt2_generate_hardware_p5_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000","-DGPT2_INF_MAX_VOCAB=50272","-DWL_DBG_MARK=0x0010F004","-DWL_DMA_STALL_DUMP=0x0010F020","-DGPT2_GEN_MARK_ADDR=0x001000F8","-DGPT2_INT_ONLY","-DGPT2_GEN_N_NEW=3","-DKV_CACHE_MAX_SEQ=8","-DGPT2_PROMPT=464,3139,286,4881,318","-DWL_WEIGHT_STREAM_ENGINE","-DWL_ARRAY_ACCUMULATE","-DWL_AUTO_SEQUENCE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)


# BISECT (temp): 5-token prompt + dynamic per-token quant.
lpu_v2_binary(
    name = "gpt2_generate_hardware_p5_dyn_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000","-DGPT2_INF_MAX_VOCAB=50272","-DWL_DBG_MARK=0x0010F004","-DWL_DMA_STALL_DUMP=0x0010F020","-DGPT2_GEN_MARK_ADDR=0x001000F8","-DGPT2_INT_ONLY","-DGPT2_GEN_N_NEW=3","-DKV_CACHE_MAX_SEQ=8","-DGPT2_PROMPT=464,3139,286,4881,318","-DGPT2_DYNAMIC_ACT_SCALE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)


# 18-INPUT + 18-OUTPUT e2e tok/s (prompt_len=18, n_new=18, KV_SEQ=36). All 3 perf flags.
lpu_v2_binary(
    name = "gpt2_generate_hardware_p18n18_prof_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000","-DGPT2_INF_MAX_VOCAB=50272","-DWL_DBG_MARK=0x0010F004","-DWL_DMA_STALL_DUMP=0x0010F020","-DGPT2_GEN_MARK_ADDR=0x001000F8","-DGPT2_INT_ONLY","-DGPT2_GEN_N_NEW=18","-DKV_CACHE_MAX_SEQ=36","-DGPT2_PROMPT=464,3139,286,4881,318,3271,11,475,340,373,1690,257,1049,1748,13,632,373,635","-DWL_WEIGHT_STREAM_ENGINE","-DWL_ARRAY_ACCUMULATE","-DWL_AUTO_SEQUENCE","-DWL_PROFILE_SUBSTEP",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)

lpu_v2_binary(
    name = "gpt2_generate_hardware_p18n18_batch_prof_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000","-DGPT2_INF_MAX_VOCAB=50272","-DWL_DBG_MARK=0x0010F004","-DWL_DMA_STALL_DUMP=0x0010F020","-DGPT2_GEN_MARK_ADDR=0x001000F8","-DGPT2_INT_ONLY","-DGPT2_GEN_N_NEW=18","-DKV_CACHE_MAX_SEQ=36","-DGPT2_PROMPT=464,3139,286,4881,318,3271,11,475,340,373,1690,257,1049,1748,13,632,373,635","-DWL_WEIGHT_STREAM_ENGINE","-DWL_ARRAY_ACCUMULATE","-DWL_AUTO_SEQUENCE","-DWL_PROFILE_SUBSTEP",
        "-DGPT2_BATCH_PREFILL",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [":gpt2_inference", "//fpga:rom_gloss"],
)

# N_NEW=18 PRODUCTION e2e tok/s (no profiler overhead): 3 perf flags, KV_SEQ=19.
lpu_v2_binary(
    name = "gpt2_generate_hardware_int_n18_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=18",
        "-DKV_CACHE_MAX_SEQ=19",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# N_NEW=18 e2e tok/s measurement: all 3 perf flags + profiler. KV_CACHE_MAX_SEQ=19
# (PROMPT_LEN=1 + 18). tok/s = 18 / (gen_cycles / 100MHz).
lpu_v2_binary(
    name = "gpt2_generate_hardware_int_n18_prof_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=18",
        "-DKV_CACHE_MAX_SEQ=19",
        "-DWL_PROFILE_SUBSTEP",
        "-DWL_WEIGHT_STREAM_ENGINE",
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# Same scalar firmware, N_NEW=16 (needs KV_CACHE_MAX_SEQ>=17, set in the source).
# For the 16-output-token tok/s measurement on v93.
lpu_v2_binary(
    name = "gpt2_generate_hardware_int_n16_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DWL_DBG_MARK=0x0010F004",
        "-DWL_DMA_STALL_DUMP=0x0010F020",
        "-DGPT2_GEN_MARK_ADDR=0x001000F8",
        "-DGPT2_INT_ONLY",
        "-DGPT2_GEN_N_NEW=16",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


# RVV variant of gpt2_generate_hardware_int_fpga: same firmware, but the elementwise
# kernels in gpt2_int_ops.h (gelu/requant/residual) take the zve32x vector path
# (-DGPT2_USE_RVV) and main() enables mstatus.VS. Runs ONLY on the v94 enableRvv
# bitstream (traps on v93). Use to validate token-11 bit-exactness + measure the
# elementwise speedup vs the scalar int_fpga build.
lpu_v2_binary(
    name = "gpt2_generate_hardware_rvv_fpga",
    srcs = ["gpt2_generate_hardware.c"],
    hdrs = ["gpt2_weights.h"],
    copts = [
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        # Markers moved OUT of .bss/.stack into free SRAM (0x20048028..0x2004FFFF
        # is unused, between the perf mirror and the KV cache at 0x20050000).
        # The DTCM addrs 0x0010F004 (inside .stack) and 0x001000F8 (inside .bss)
        # were CLOBBERING live memory under the RVV build's deeper vector stack
        # frames — suspected hang cause. SRAM markers are non-corrupting and
        # reliable for debug_host readback (0x420048040.. via the PS aperture).
        "-DWL_DBG_MARK=0x20048044",
        "-DWL_DMA_STALL_DUMP=0x20048048",
        "-DGPT2_GEN_MARK_ADDR=0x20048040",
        "-DGPT2_INT_ONLY",
        "-DGPT2_USE_RVV",      # opt-in: zve32x vector elementwise (v94 bitstream only)
        "-DGPT2_GEN_N_NEW=4",
        "-DWL_WEIGHT_STREAM_ENGINE",  # R6 streamer (see int_fpga note): 3.55x on generate
        "-DWL_ARRAY_ACCUMULATE",
        "-DWL_AUTO_SEQUENCE",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


lpu_v2_binary(
    name = "gpt2_linear",
    srcs = ["gpt2_linear.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 16384,
    deps = [
        ":systolic_driver",
        "//sw/opt:vector_kernels",
    ],
)

# ---------------------------------------------------------------------------
# KV cache (L3 — autoregressive generation, scaffold)
#
# Header-only cache + scalar multi-head attention over cached K/V vectors.
# Test binary is a TDD scaffold; see KV_CACHE_PLAN.md in this directory for
# the canonical spec, phase gates (C1-C5), and pickup instructions.
# ---------------------------------------------------------------------------
cc_library(
    name = "gpt2_kvcache",
    hdrs = ["gpt2_kvcache.h"],
    deps = [":gpt2_qparams"],
    target_compatible_with = ["//platforms/cpu:lpu_v2"],
)

# TDD test for KV cache (Phases 1-3, gates C1-C3).
# Phase 3 adds gpt2_layer_forward_kv() which uses the systolic array
# via systolic_wl_fc() — requires cosim_gpt2_sim (real RTL).
#
# Memory (Phase 3 adds 4 weight matrices tiled + row-major, ~12 KB, and
# gpt2_layer.h static scratch ~3 KB; matches gpt2_layer_test sizing):
#   itcm_size_kbytes = 64  — code + printf + gpt2_layer_forward_kv path
#   dtcm_size_kbytes = 64  — weights (4×~3KB tiled + row-major) + KV storage
#   stack_size_bytes = 16384 — 4×FC inlines peak ~11 KB + headroom
#
# Run:
#   bazel build //sw/systolic:gpt2_kvcache_test
#   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_kvcache_test.elf" \
#               -not -path "*sandbox*" | head -1)
#   $SIM --binary $ELF
lpu_v2_binary(
    name = "gpt2_kvcache_test",
    srcs = ["gpt2_kvcache_test.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 16384,
    deps = [
        ":gpt2_kvcache",
        ":gpt2_layer",
    ],
)

# TDD integration test for gpt2_inference_generate() — Phase 4 / C4 gate.
# Multi-layer multi-token generation with KV cache on cosim_gpt2_sim.
#
# Dimensions: d_model=32, n_head=1, d_ff=64, vocab=64, n_layers=2, max_seq=8.
#
# Tests:
#   test_gen_p1_n1    — degenerate: prompt=1 token, generate 1
#   test_gen_p1_n4    — clean: prompt=1, generate 4
#   test_gen_p4_n4    — real prefill + generation; hw vs scalar ref argmax exact
#   test_gen_overflow — prompt_len+n_new > max_seq returns -1
#   test_gen_invalid  — NULL args / out-of-range tokens return -1
#
# Memory budget (plan §8):
#   K+V storage (2 layers × 8 seq × 32 × 2) : 1 KB
#   Layer scratch (gpt2_layer.h static)       : ~3 KB
#   Weights (4 matrices × row+tiled) + embeds : ~16 KB
#   Reference scalar cache + scratch          : ~3 KB
#   Stack peak (n_layers × 4 FC inlines)      : ~12 KB
#   → dtcm_size_kbytes=64 sufficient
#
# Run:
#   bazel build //sw/systolic:gpt2_kvcache_inference_test
#   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_kvcache_inference_test.elf" \
#               -not -path "*sandbox*" | head -1)
#   timeout 900 $SIM --binary $ELF 2>&1 | tail -60
lpu_v2_binary(
    name = "gpt2_kvcache_inference_test",
    srcs = ["gpt2_kvcache_inference_test.c"],
    semihosting = True,
    itcm_size_kbytes = 64,
    dtcm_size_kbytes = 64,
    stack_size_bytes = 16384,
    linkopts = ["-u _printf_float"],
    deps = [":gpt2_inference"],
)

lpu_v2_binary(
    name = "fsa_attn_d64_test_fpga",
    srcs = ["fsa_attn_d64_test_fpga.c"],
    hdrs = ["fsa_driver.h"],
    copts = [
        "-O3",
        "-fno-tree-vectorize",
        "-fno-tree-loop-distribute-patterns",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        "//fpga:rom_gloss",
    ],
)

lpu_v2_binary(
    name = "gpt2_generate_fsa_fpga",
    srcs = ["gpt2_generate_fsa_fpga.c"],
    hdrs = [
        "gpt2_weights.h",
        "fsa_driver.h",
        "fsa_fc.h",
    ],
    copts = [
        "-O3",
        "-fno-tree-vectorize",
        "-fno-tree-loop-distribute-patterns",
        "-DFSA_FUSED_FC_RQ",
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DGPT2_INT_ONLY",
        "-DLPU_FSA",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


lpu_v2_binary(
    name = "gpt2_generate_fsa_dyn_fpga",
    srcs = ["gpt2_generate_fsa_dyn_fpga.c"],
    hdrs = [
        "gpt2_weights.h",
        "fsa_driver.h",
        "fsa_fc.h",
    ],
    copts = [
        "-O3",
        "-fno-tree-vectorize",
        "-fno-tree-loop-distribute-patterns",
        "-DFSA_FUSED_FC_RQ",
        "-DGPT2_DYNAMIC_ACT_SCALE",
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DLPU_FSA",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)


lpu_v2_binary(
    name = "gpt2_m32_ablation_fpga",
    srcs = ["gpt2_m32_ablation_fpga.c"],
    hdrs = [
        "gpt2_weights.h",
        "fsa_driver.h",
        "fsa_fc.h",
    ],
    copts = [
        "-O3",
        "-fno-tree-vectorize",
        "-fno-tree-loop-distribute-patterns",
        "-DFSA_FUSED_FC_RQ",
        "-DGPT2_DYNAMIC_ACT_SCALE",
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DLPU_FSA",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)

lpu_v2_binary(
    name = "gpt2_mdsl_126_fpga",
    srcs = ["gpt2_mdsl_126_fpga.c"],
    hdrs = [
        "gpt2_weights_mdsl.h",
        "mdsl_cases_126.h",
        "fsa_driver.h",
        "fsa_fc.h",
    ],
    copts = [
        "-O3",
        "-fno-tree-vectorize",
        "-fno-tree-loop-distribute-patterns",
        "-DFSA_FUSED_FC_RQ",
        "-DGPT2_DYNAMIC_ACT_SCALE",
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DLPU_FSA",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)

lpu_v2_binary(
    name = "gpt2_mdsl_126_v107_wp1_fpga",
    srcs = ["gpt2_mdsl_126_fpga.c"],
    hdrs = [
        "gpt2_weights_mdsl.h",
        "mdsl_cases_126.h",
        "fsa_driver.h",
        "fsa_fc.h",
    ],
    copts = [
        "-O3",
        "-fno-tree-vectorize",
        "-fno-tree-loop-distribute-patterns",
        "-DFSA_FUSED_FC_RQ",
        "-DGPT2_DYNAMIC_ACT_SCALE",
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DLPU_FSA",
        "-DFSA_V107_SEQ",
        "-DFSA_V330_BATCH_K24=8",
        "-DFSA_V330_BATCH_K96=4",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)

lpu_v2_binary(
    name = "gpt2_mdsl_126_beta_hephaestus_fpga",
    srcs = ["gpt2_mdsl_126_beta_hephaestus_fpga.c"],
    hdrs = [
        "gpt2_weights_mdsl.h",
        "mdsl_cases_126.h",
        "fsa_driver.h",
        "fsa_epilogue.h",
        "fsa_fc.h",
    ],
    copts = [
        "-O3",
        "-fno-tree-vectorize",
        "-fno-tree-loop-distribute-patterns",
        "-DFSA_FUSED_FC_RQ",
        "-DGPT2_DYNAMIC_ACT_SCALE",
        "-DGPT2_INF_LOGITS_AT_SRAM=0x20000000",
        "-DGPT2_INF_MAX_VOCAB=50272",
        "-DLPU_FSA",
        "-DFSA_V107_SEQ",
        "-DFSA_V330_BATCH_K24=8",
        "-DFSA_V330_BATCH_K96=4",
    ],
    semihosting = False,
    crt = "//fpga:rom_boot_crt0",
    linker_script = "//fpga:sw/rom_boot/itcm_highmem_16k_stack.ld",
    deps = [
        ":gpt2_inference",
        "//fpga:rom_gloss",
    ],
)
