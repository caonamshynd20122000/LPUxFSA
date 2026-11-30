# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LPU is an open-source NPU (Neural Processing Unit) from Google Research targeting ultra-low-power SoCs (wearables, AR glasses). It is a RV32IMF_Zve32x RISC-V processor with scalar, vector (RVV/SIMD), and matrix execution units. This repo extends it with a **32×32 systolic array** for LLM inference (GPT-2 124M). Current sustained throughput: **~0.50 TOPS @ 1 GHz** (diagonal-skew dataflow; 33% MAC utilisation; 132 cycles/tile; 2×32³×1GHz/132 = 0.497 TOPS — ≥1 TOPS achievable at ≥2 GHz or with larger arrays; commit `da0b66d`).

## Build & Test Commands

```bash
# Run primary cocotb test suite (verifies environment)
bazel run //tests/cocotb:core_mini_axi_sim_cocotb

# Build the Verilator simulator (HIGHMEM variant — required for bare-metal ELFs)
# Note: bare-metal binaries link DTCM at 0x00100000 (HIGHMEM layout).
#       core_mini_axi_sim uses non-HIGHMEM (DTCM at 0x00010000) and will crash.
bazel build //tests/verilator_sim:core_mini_highmem_axi_sim

# Run an ELF binary on the HIGHMEM simulator
bazel-bin/tests/verilator_sim/core_mini_highmem_axi_sim --binary <path-to>.elf

# Build and run the systolic driver integration test
bazel build //sw/systolic:systolic_driver_test
# Then run as above with core_mini_highmem_axi_sim

# Build and run the weight_loader integration test (scalar memcpy fallback, no DMA)
bazel build //sw/systolic:weight_loader_test
# Then run as above with core_mini_highmem_axi_sim

# Build the weight_loader cosim integration test — use_dma=0, 8 cases, real RTL
bazel build //sw/systolic:gpt2_linear_wl
# Run: SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#      ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_linear_wl.elf" -not -path "*sandbox*" | head -1)
#      $SIM --binary $ELF

# Build the full DMA pipeline cosim test — use_dma=2, Phase A/B/C, 8 cases, real RTL
bazel build //sw/systolic:gpt2_linear_dma
# Run: SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#      ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_linear_dma.elf" -not -path "*sandbox*" | head -1)
#      $SIM --binary $ELF

# Build and run the DMA engine smoke test (DmaEngine RTL in isolation, no systolic)
bazel build //sw/systolic:dma_sram_test
# Run: SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#      ELF=$(find /data/sonlm6/cache/bazel -name "dma_sram_test.elf" -not -path "*sandbox*" | head -1)
#      $SIM --binary $ELF

# Build the GPT-2 decoder layer test (12-step pipeline vs scalar ref, cosim)
bazel build //sw/systolic:gpt2_layer_test
# Run: SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#      ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_layer_test.elf" -not -path "*sandbox*" | head -1)
#      $SIM --binary $ELF

# Build the end-to-end inference pipeline test (embed→layers→LM head→argmax, cosim)
bazel build //sw/systolic:gpt2_inference_test
# Run: SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
#      ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_inference_test.elf" -not -path "*sandbox*" | head -1)
#      $SIM --binary $ELF

# Build a RISC-V binary example
bazel build //examples:lpu_v2_hello_world_add_floats

# Systolic array: Verilator lint check (all 8 RTL files — Phase A/B/C)
verilator --lint-only -Wall \
  +incdir+hdl/verilog/systolic/rtl \
  hdl/verilog/systolic/rtl/systolic_pkg.sv \
  hdl/verilog/systolic/rtl/pe.sv \
  hdl/verilog/systolic/rtl/systolic_array_32x32.sv \
  hdl/verilog/systolic/rtl/systolic_controller.sv \
  hdl/verilog/systolic/rtl/weight_sram_fetcher.sv \
  hdl/verilog/systolic/rtl/ifmap_sram_feeder.sv \
  hdl/verilog/systolic/rtl/output_sram_drainer.sv \
  hdl/verilog/systolic/rtl/axi_systolic_wrapper.sv

# Systolic array: cocotb simulation (AXI wrapper RTL, Python testbench)
cd hdl/verilog/systolic/sim && make

# RVV design: VCS compile individual modules (from hdl/verilog/rvv/)
make Aligner_tb   # or MultiFifo_tb

# UVM testbench (requires VCS and MPACT-Sim; set ROOTDIR first)
export ROOTDIR=$(pwd)/../../../..
cd tests/uvm && make run UVM_TESTNAME=<test> TEST_ELF=<path>

# FPGA Verilator sim (manual tag — slow)
bazel build //fpga:build_chip_verilator --config=...

# FPGA Vivado bitstream (manual tag — requires Vivado)
bazel build //fpga:build_chip_zcu102_bitstream

# Toolchain build (Docker/Rocky Linux)
docker build -t toolchain_test -f toolchain/build_scripts/toolchain_rockylinux_image.dockerfile toolchain/build_scripts/
docker run -v $(pwd)/toolchain/build_scripts:/toolchain/build_scripts -w /toolchain/build_scripts toolchain_test bash lpu_v2_toolchain_build.sh
```

## Architecture

### Processor Components

The LPU has three execution units working together:
- **Scalar core**: RV32IMF (four-stage in-order dispatch, out-of-order retire)
- **Vector core (RVV)**: 128-bit SIMD (`hdl/verilog/rvv/`)
- **Matrix unit (systolic array)**: ★ New — `hdl/verilog/systolic/`

Memory: 8 KB ITCM (0x00000000), DTCM (0x00100000, size configurable). External interfaces via AXI4. Bare-metal linker scripts use HIGHMEM layout: ITCM at 0x0, DTCM at 0x00100000.

### Systolic Array (`hdl/verilog/systolic/`)

- `rtl/systolic_pkg.sv` — Parameters, types, enums; `WEIGHT_SRAM_BASE=0x31000000`, `IFMAP_SRAM_BASE=0x32000000`, `OUTPUT_SRAM_BASE=0x33000000`
- `rtl/pe.sv` — Processing Element: INT8×INT8 MAC → INT32 accumulation
- `rtl/systolic_array_32x32.sv` — 32×32 PE grid (row-broadcast array; diagonal-skew sequencing applied in wrapper)
- `rtl/systolic_controller.sv` — FSM: `IDLE→LOAD(33)→COMPUTE(97)→DRAIN→DONE`; **132 cycles** per 32×32 tile (was 2084 with row-broadcast)
- `rtl/weight_sram_fetcher.sv` — **Phase A**: 64 KB BRAM weight tile store; AXI4 write slave (`ws_axi_*` at 0x31000000); tile streaming to PE weight_regs
- `rtl/ifmap_sram_feeder.sv` — **Phase B**: 1 KB BRAM activation tile store; AXI4 write slave (`if_axi_*` at 0x32000000); diagonal-skew feed to array rows
- `rtl/output_sram_drainer.sv` — **Phase C**: 4 KB BRAM result tile; parallel drain write (N INT32/cycle); AXI4 read-only slave (`os_axi_*` at 0x33000000)
- `rtl/axi_systolic_wrapper.sv` — Top-level AXI4 wrapper; 4 slave ports (s/ws/if/os_axi_*); WEIGHT_TILE CSR; diagonal-skew k_ctr; interrupt
- `rtl/tlul_to_axi4_bridge.sv` — 8-state burst-aggregating bridge: buffers up to 256 consecutive TLUL writes → single AXI4 INCR burst (awlen=N-1); posted-write D-ACK; flush on buffer full/gap/read/idle; one instance per device port
- `sim/tb_systolic_cocotb.py` — cocotb testbench (4 tests: identity matmul, random matmul, interrupt, sw_reset); `TOPLEVEL=AXISystolicWrapper`
- `sim/tb_bridge_burst.py` — cocotb testbench for `TlulToAxi4Bridge` burst aggregation (6 tests); run with `make -f Makefile_bridge`
- `sim/Makefile_bridge` — cocotb Makefile for bridge unit tests (`TOPLEVEL=TlulToAxi4Bridge`)
- `sim/systolic_system_top.sv` — integration wrapper: 4× `TlulToAxi4Bridge` + `AXISystolicWrapper`; used by E2E test
- `sim/tb_systolic_system_e2e.py` — system-level E2E test: TLUL→burst→systolic→readback, verifies full 32×32 INT8 matmul
- `sim/Makefile_system_e2e` — cocotb Makefile for system E2E test (`TOPLEVEL=systolic_system_top`)
- `INTEGRATION.md` — SoC integration guide with timing, memory map, port descriptions, known limitations

### Systolic Array SW Driver (`sw/systolic/`)

- `systolic_driver.h` — Inline bare-metal C driver: reset, load weights (ws_axi_*), load inputs (if_axi_*), start, poll, read results (os_axi_* at OUTPUT_SRAM_BASE), tiled FC
- `systolic_driver_test.c` — **Validates the raw AXI register-level driver (`systolic_driver.h`) without any tiling abstraction.** Tests: (1) single 32×32 INT8 matmul via direct MMIO writes, (2) tiled 64×96 FC (2 K-tiles × 3 N-tiles) with manual tile selection. Needed to confirm Phase A/B/C register map and AXI handshake are correct before higher-level APIs are layered on top. Target: `core_mini_highmem_axi_sim`. PASS confirmed.
- `gpt2_linear.c` — **GPT-2 124M attention projection demo / bring-up binary.** Runs a single linear projection (K=128, N=128 in sim; K=768, N=768 on FPGA) with scalar reference check and `heartbeat`/`test_result` symbols for waveform inspection. Why needed: first end-to-end proof that the systolic driver produces numerically correct results on real or simulated hardware before the weight-loader pipeline was built. Target: `core_mini_highmem_axi_sim` (sim) / FPGA. Reference only — use `gpt2_linear_wl` for the full test matrix.
- `weight_loader.h` — Header-only double-buffered weight loader: DMA prefetch of next tile while systolic computes current; scalar fallback for sim; `use_dma=0/1/2`; reads results from `OUTPUT_SRAM_BASE` (0x33000000) via `os_axi_*`; entry point `systolic_wl_fc()`; Phase-C completion: `wl__dma_read_results_systolic()` uses `systolic_wait_irq()` (WFI) when `wl__use_irq=1`, legacy 32768-iter timer otherwise; call `weight_loader_enable_irq()` after `systolic_plic_init()` to activate IRQ path
- `weight_loader_test.c` — **Validates `systolic_wl_fc()` (scalar/CPU path, `use_dma=0`) against a CPU reference matmul.** Tests: M=1 (K=64 N=64, 4-tile) and M=32 (K=64 N=64, exercises all M-tile loop branches including zero-padding for partial rows). Needed to verify the tiling loop and ping-pong staging logic without requiring real DMA or RTL cosim — fast iteration on `core_mini_highmem_axi_sim`. PASS confirmed.
- `gpt2_linear_wl.c` — **Validates `systolic_wl_fc()` against real VAXISystolicWrapper RTL (cosim) using the scalar/CPU data path (`use_dma=0`).** 8 test cases covering every branch of the double-buffer tiling loop: 1×1×1 (trivial), K-strip split (K=64), N-strip split (N=64), both splits, pattern variants P2/P3, full batch M=32, partial batch M=33 (zero-padding). Needed because `weight_loader_test` uses only a TLM functional model; this test gates correctness against the actual RTL before enabling DMA. Target: `cosim_gpt2_sim`. PASS confirmed.
- `gpt2_linear_dma.c` — **Validates the full DMA pipeline (`use_dma=2`): Phase A (SRAM→WEIGHT_SRAM via DMA), Phase B (SRAM→IFMAP_SRAM via DMA), Phase C (OUTPUT_SRAM→SRAM via DMA with hardware STATUS poll).** Same 8 test cases as `gpt2_linear_wl.c`. All buffers placed in main SRAM (0x20300000+) because the DMA TLM master cannot reach DTCM in cosim. Needed to prove the DMA engine, descriptor fetch, and poll-on-STATUS mechanism work end-to-end before FPGA flash. Target: `cosim_gpt2_sim`. PASS confirmed (all 8 tests). FPGA validation (H1) still pending.
- `dma_sram_test.c` — **Validates the DmaEngine RTL itself (`DmaRTLTarget`) in isolation, independent of the systolic array.** Two cases: (1) 1×1 tile DMA copy (M=1 K=32 N=32, 1024 B), (2) 2×2 tiles with K-accumulation (M=1 K=64 N=64). All buffers in SRAM (0x20200000+). Needed as a minimal DMA smoke test — if this fails, `gpt2_linear_dma` failures are DMA infrastructure bugs, not systolic integration bugs. Target: `cosim_gpt2_sim`. PASS confirmed.
- `bridge_e2e_test.c` — **Cycle-accurate timing benchmark for the M1 TLUL burst aggregation bridge.** Measures mcycle counts for 256 TLUL writes in single-beat mode vs. burst mode, verifying the 1.65× speedup claim (≈1280 → ≈776 cycles/tile). Why needed: confirms the burst FSM actually reduces write latency on real hardware; cosim TLM is cycle-inaccurate so this must run on FPGA for meaningful numbers. Target: `core_mini_highmem_axi_sim` (functional); FPGA required for real timing validation.
- `gpt2_layer.h` — Header-only GPT-2 transformer decoder layer: 12-step pre-norm pipeline (LN1 → QKV proj → split → multi-head attn → output proj → residual → LN2 → FFN → residual) using `systolic_wl_fc()` for all four matmuls (w_qkv, w_proj, w_fc1, w_fc2); INT8×INT8 quantized with per-tensor scales; supports configurable d_model, n_head, d_ff via macros (default: 128, 1, 64); includes `gpt2_layer_forward()` returning int (validation, seq_len==1 enforcement, bounds checks); helper functions for LayerNorm, requantization, residual add, GELU activation; static scratch buffers (macro-sized); ★ seq_len=1 attention triviality: softmax([scalar]) = 1.0, no compute needed
- `gpt2_layer_test.c` — **Validates the full 12-step GPT-2 decoder layer (`gpt2_layer.h`) against a scalar C reference.** Three cases: `test1_zero_weights` (zero-input sanity), `test2_patterned_weights` (INT8 numerics vs `ref_gpt2_layer_forward()` within ±2 tolerance), `test3_validation` (bad-input error paths). Needed to isolate layer-level correctness before stacking N layers in `gpt2_inference_test`; ±2 tolerance accounts for INT8 requantization rounding. Dims: DM=32, NH=1, DFF=64 (~3 KB DTCM). Target: `cosim_gpt2_sim`. PASS confirmed.
- `gpt2_inference.h` — Header-only full GPT-2 single-token inference pipeline (seq_len=1, no KV-cache): token embed → pos embed → N×`gpt2_layer_forward()` → final LayerNorm → LM head `systolic_wl_fc` → greedy argmax; `gpt2_model_t` descriptor (wte, wpe, layers, ln_f, lm_head, scale_act); `scale_act` = embedding output scale (calibrated); per-layer `layers[l].scale_act` = calibrated activation scale for layer l; inter-layer `cur_scale` tracks output scale and is passed as `scale_input` to each next layer; static scratch `x0`/`x1`/`logits` (macro-sized); all inter-layer copies use scalar loops (no newlib memcpy → no RVV fault)
- `gpt2_inference_test.c` — **Validates the end-to-end single-token inference pipeline (`gpt2_inference.h`) including embedding lookup, N decoder layers, LM head, and argmax.** Seven cases: `test1_zero_weights` (logits=0, argmax=0), `test2_patterned_weights` (next-token prediction vs scalar reference ±4), `test3_invalid_token` (out-of-range token error path), `test4_hello_token` ("Hello" token 15496%64=8 produces a plausible next-token), `test5_perf_counters` (mcycle instrumentation), `test_multi_layer(4)` and `test_multi_layer(8)` (accumulated INT8 rounding error ≤ ±2×n_layers; cosim shows max_logit_diff=0 for these patterns). Needed as the top-level integration gate — if this passes, the full inference stack (embeddings → layers → LM head) is numerically correct at tiny scale before scaling to real GPT-2 124M weights. Dims: d=32, d_ff=64, vocab=64, n_layers up to 8; `GPT2_INF_MAX_LAYERS=8`. Target: `cosim_gpt2_sim`. PASS confirmed (all 7 tests).
- `quantize.h` — INT8 symmetric quantization utilities: `wl_quantize_tensor()`, `wl_dequantize_tensor()`, per-tensor scale
- `quantize_weights.py` — Python script: loads `.npy` weight arrays, quantizes to INT8, writes packed binary blobs for bare-metal tests
- `BUILD` — `lpu_v2_binary` targets (itcm=32–64 KB, dtcm=64–1024 KB, stack=16 KB)

### FPGA SoC (`fpga/`)

`fpga/rtl/lpu_soc.sv` is the top-level SoC instantiation. FPGA targets: **Nexus** board and **ZCU102** (both xczu9eg-ffvb1156-2-e). The Verilator sim wrapper is `fpga/rtl/chip_verilator.sv`. **Primary target: ZCU102** (uses `chip_zcu102.sv`, `chip_zcu102.core`, and `pins.xdc`). Bazel targets `build_chip_nexus_bitstream` / `build_chip_zcu102_bitstream`. Hand-rolled Vivado build scripts live under `fpga/scripts/build_v<N>.tcl`; latest H1-stable is **v70** (working H1 DMA-from-systolic-SRAM bitstream) and the H3 PS-DDR4 path investigation continued through **v80/v81/v82** (see "In Progress" timeline below).
- `0x00000000` — ITCM (8 KB default; configurable)
- `0x00100000` — DTCM (HIGHMEM layout; size configurable)
- `0x10000000` — ROM
- `0x20000000` — SRAM (**1 MB**, range `0x100000`; per `CrossbarConfig.scala` — NOT 4 MB. On-chip buffers placed above ~1 MB hit unmapped space and hang DMA/CPU writes.)
- `0x30000000` — Systolic CTRL (AXISystolicWrapper primary port `s_axi_*`, 8 KB)
- `0x31000000` — Weight SRAM (WeightSramFetcher `ws_axi_*`, 64 KB; INT8 weight tiles)
- `0x32000000` — Ifmap SRAM (IfmapSramFeeder `if_axi_*`, 1 KB; INT8 activation tile)
- `0x33000000` — Output SRAM (OutputSramDrainer `os_axi_*`, 4 KB; INT32 result tile, read-only)
- `0x54000000` — UART
- `0x70000000` — DDR ctrl (ECC/init registers, 4 KB; `io_ddr_ctrl_axi`)
- `0x80000000` — DDR mem (1 GB; `io_ddr_mem_axi` → DDR4 stub C0; `ddr_mem` in CrossbarConfig)
- `0xC0000000` — DDR4 (1 GB; `io_ddr4_axi` → DDR4 stub C1; `ddr4` in CrossbarConfig)
- PS debug window: `0x4_0000_0000` (40-bit PS address) → NPU address `0x0` (1-to-1 truncation via `io_debug_host_axi`)

### Test Infrastructure

- **cocotb** (`tests/cocotb/`) — Python-based RTL tests run via Bazel; uses `lpu_test_utils/` for shared fixtures and AXI/SPI/TLUL interface helpers
- **Verilator** (`tests/verilator_sim/`) — C++ simulation for running ELF binaries. Use `core_mini_highmem_axi_sim` for all bare-metal binaries (DTCM at 0x00100000). `tests/systemc/Xbar.h` provides TLM models for SRAM (0x20000000), UART (0x54000000), systolic array (0x30000000), and DMA engine (0x40050000). `tests/systemc/DmaRTLTarget.h` wraps the Verilated `DmaEngine` as a TLM-2 blocking-transport target; `cosim_gpt2_sim` wires it in so DMA CSR accesses hit real RTL.
- **UVM** (`tests/uvm/`) — VCS-based UVM testbench co-simulating with MPACT-Sim; requires `ROOTDIR` env var and `vcs`/`clang++`
- **Renode** (`tests/renode/`) — Binary-level simulation

### Chisel Hardware (`hdl/chisel/src/`)

Parameterized hardware modules generated from Scala/Chisel:
- `common/` — Reusable modules (FIFOs, aligners)
- `lpu/` — Core variants, cache implementations
- `matcha/` — Top-level SoC configs (AXI2Sram, crossbar)
- `bus/` — AXI4 interface definitions

### FPGA Hardware Interaction (`lpu_test_utils/`)

`ftdi_spi_master.py` / `spi_master.py` — FTDI-based SPI interface for loading programs onto real FPGA hardware. `core_mini_axi_interface.py` — AXI interface abstraction used across cocotb tests.

### Architecture Documentation (`doc/`)

- `doc/hw_architecture.md` — Full hardware architecture review: ASCII block diagram, memory map, per-component sections (scalar, RVV, TLUL crossbar, systolic integration, memory, FPGA), known issues, and file reference.
- `doc/tutorials/cosim_gpt2_tutorial.md` — CPU+RTL co-simulation tutorial using `gpt2_linear.c`; includes side-by-side ASCII diagrams and alignment proof for diagonal-skew dataflow.

## Known Issues & Open Work (ranked by impact)

| # | Issue | File | Effort |
|---|-------|------|--------|
| 1 | ~~**1.6% MAC utilisation**~~ **RESOLVED** (`da0b66d`) — diagonal-skew dataflow; 33% MAC utilisation, ~0.50 TOPS @ 1 GHz (0.497; formula: 2×32³×1GHz/132) | `rtl/axi_systolic_wrapper.sv` | ✅ Done |
| 2 | ~~**DMA cannot access systolic array**~~ **RESOLVED** (`4c23919`) — `weight_sram`, `ifmap_sram`, `output_sram` added to DMA connections; `weight_loader.h` `use_dma=2` enables full DMA pipeline (ws_axi→compute→os_axi→DTCM). Validate on FPGA with `gpt2_linear_dma`. | `CrossbarConfig.scala`, `weight_loader.h` | ✅ Done |
| 3 | ~~**output_buf FF array (32,768 FFs)**~~ **RESOLVED** (`4c23919`) — OutputSramDrainer replaces flip-flop array with inferred BRAM at `os_axi_*` (0x33000000) | `rtl/output_sram_drainer.sv` | ✅ Done |
| 4 | ~~**No PLIC**~~ **RESOLVED** — PLIC Chisel module added upstream; `systolic_irq_o` wired to `ext_intrs[0]`; use `systolic_plic_init()` + `systolic_wait_irq()` for interrupt-driven completion instead of polling. | `fpga/rtl/lpu_soc.sv`, `sw/systolic/systolic_driver.h` | ✅ Done |
| 5 | ~~**TLUL bridge: no burst aggregation**~~ **RESOLVED** (M1) — burst aggregation; up to 256 beats/burst; reduces write overhead from ~1280 cycles to ~776 cycles/tile (1.65×); 6 cocotb tests in `tb_bridge_burst.py` | `rtl/tlul_to_axi4_bridge.sv` | ✅ Done |
| 6 | **No L1 data cache** — all SRAM accesses are uncached TLUL; performance bottleneck for large models | `hdl/chisel/src/lpu/` | Medium |
| 7 | **No requantisation in driver** — reads return raw INT32 from `OUTPUT_SRAM_BASE`; inference requires INT8 re-scale. `quantize.h` + `quantize_weights.py` handle offline weight quantization only. | `sw/systolic/systolic_driver.h` | Low |
| 8 | **TLUL bridge integrity** — TODO in `tlul_to_axi4_bridge.sv:14`: add `prim_secded_hamming_39_32_enc` | `rtl/tlul_to_axi4_bridge.sv` | Low |
| 9 | ~~**Cocotb testbench stale**~~ **RESOLVED** (`7b6c3e4`) — `tb_systolic_cocotb.py` rewritten for Phase A/B/C register map; `manual` tag removed from CI. | `hdl/verilog/systolic/sim/tb_systolic_cocotb.py` | ✅ Done |
| 10 | ~~**`io_ddr4_axi` W/B/R channels disconnected**~~ **RESOLVED** (`458df28`) — `soc_ddr4_*` intermediary signals were undeclared (implicit 1-bit wires); `b_valid`/`r_valid` hardwired `1'b0`; any access to `0xC0000000` caused AXI bus hang. Fix: declared all 32 signals with correct widths; wired W/B/R fully between `io_ddr4_axi` and DDR4 stub C1 port. | `fpga/rtl/chip_zcu102.sv` | ✅ Done (v50) |

## Development Roadmap / TODO

### In Progress
| # | Task | File/Target | Notes |
|---|------|-------------|-------|
| H3 | **Fix DMA-from-DDR4 hang & run GPT-2 124M on FPGA** — v82 multi-layer ILA (bridge + DmaEngine probes in same capture) definitively localized the bug to the **PS-side HPC0/SmartConnect/CCI-400 chain**. Bridge SV and DmaEngine.scala are proven innocent — both correctly wait for an AXI R that never returns. Three PS-AXI fix attempts were refuted. The practical escape hatch is MIG / PL-DDR4, now validated on `feature/ddr4-weight-loader`. | `fpga/rtl/tlul128_to_axi4_256bit_bridge.sv`, `hdl/chisel/src/bus/DmaEngine.scala`, MIG branch | v82/v83/v85 bitstreams all wedge identically; MIG path is the current executable route |
| H3-MIG | **MIG / PL-DDR4 escape hatch (v84)** — ✅ **HARDWARE-VALIDATED**. Routes NPU `0xC0000000` to the PL DDR4 SODIMM via real Xilinx UltraScale+ MIG IP instead of PS HPC0 (which deadlocked at `m_axi_rvalid` on v82/v83). Phase 2 restructure done: MIG is a BD cell + `ddr4_smc` SmartConnect (256→128, NUM_CLKS=2) does width conversion + CDC into the MIG UI clock. HW results: (1) PL-DDR4 smoke 864 PASS iterations (CPU r/w + DMA DDR4→SRAM); (2) DDR4-backed `systolic_wl_fc(use_dma=2)` PASS for one-tile, multi-K/N, AND batched M=32. | `fpga/rtl/mig_ddr4_wrapper.sv`, `fpga/scripts/build_v84.tcl`, `fpga/scripts/{por_bringup,fpga_run}_zcu102_v84.tcl`, `fpga/scripts/weight_loader.tcl`, `doc/H3_STATUS_FROM_CODEX_2026-05-27.md` | PR #6 `feature/gpt2-ddr4-linear`; the PS-HPC0 path is now bypassed — H3 DMA-from-DDR4 is functionally SOLVED |
| H3-GPT2 | ✅ **HARDWARE-VALIDATED (2026-05-31, v87)** — Real GPT-2 `c_proj` linear (M=1 K=768 N=768, input `wte.weight[15496]`) on PL-DDR4 produces output matching offline golden exactly: `y_hw[0..7]=[-2118,-1786,-843,59,176,-27,530,1437]`, `y_hw[256]=-6`. Root cause of prior hangs: `TlulSocket1N HReqPass=true` timing violation (20-way MuxCase → registered `dev_select_outstanding` glitch → error response → CPU `mcause=7` / DMA silent retry). Fix: `LPUXbar.scala HReqPass=false` for `lpu_core` (v86) and `dma` (v87). Current working bitstream: **v87** (`fpga/scripts/build_v87.tcl`). | `hdl/chisel/src/soc/LPUXbar.scala`, `fpga/scripts/build_v87.tcl`, `sw/systolic/gpt2_linear_ddr4_v84_fpga.c` | ✅ All 24 N-tiles correct, golden match confirmed |

### H3 investigation timeline (v80–v85)

| Bitstream | Change | Result |
|---|---|---|
| **v80** | Revert v76 parallel CF (typedef enum + no FSM attrs) | DMA still hangs; CF reads after wedge can't snapshot bridge state (gated on S_IDLE) |
| **v81** | + ILA on bridge (14 probes incl. `state_q`, AXI handshake, TLUL handshake) | First ILA capture: bridge correctly cycles `IDLE→S_RD_AR→S_RD_R→S_TL_D→IDLE` for ~7 beats then **wedges in S_RD_R waiting for `m_axi_rvalid`** that never comes |
| **v82** | + 8 DmaEngine probes (state, status_done, xfer counters) — **multi-layer ILA** | Definitive: ALL THREE layers frozen — DmaEngine `state=9 (sXferReadResp)`, bridge `state_q=2 (S_RD_R)`, `m_axi_rvalid=0` forever. Bug is **downstream of bridge** (PS AXI fabric) |
| **v83** | `lpu_soc.sv` ARCACHE/AWCACHE `4'b0000 → 4'b0011` (Normal Non-cacheable Bufferable, hypothesizing CCI-400 Device-NoBuffer corner case) | REFUTED — exact same deadlock signature |
| **v85** | HPC0_FPD → HP0_FPD (bypass CCI-400 coherency entirely; non-coherent PS port) | REFUTED — same deadlock + DMA dest still shows sentinel `0xAAAAAAAA` (beat 0 never wrote). Note: build had `S_AXI_HP0_FPD reset port not found` warning, so HP0 was likely silently stuck in reset; a fully wired HP0 attempt would need `apply_bd_automation -rule xilinx.com:bd_rule:axi4` |
| **v84 (MIG)** | Replace PS DDR4 path entirely with Xilinx UltraScale+ MIG IP → PL-side 512 MB DDR4 SODIMM. | Phase 1 (IP config) passed `vivado validate_only`; Phase 2 (synth-ready restructure: move MIG into BD as cell, add `ddr4_smc` SmartConnect for 256→128 conversion, rewire `chip_zcu102.sv`) completed and hardware-validated |

### Next Steps for H3 (ordered)

Steps H3-A through H3-C are **DONE** (MIG Phase 2 + v84 bitstream + smoke/systolic HW PASS). H3-D is **IN PROGRESS** (first 8 N-tiles proven, full layer not yet). Remaining:

| Step | Action | Success Criteria |
|------|--------|-----------------|
| H3-D | ✅ **DONE (2026-05-31, v87)** — All 24 N-tiles of `gpt2_linear_ddr4_v84_fpga` produce output matching offline golden. `sram_isolation_test mark=A4` confirms CPU→SRAM healthy. Root cause was `TlulSocket1N HReqPass=true` on lpu_core (20 devices) and dma (19 devices) sockets — fixed in v86/v87 via `HReqPass=false`. | ✅ golden match `y_hw[0..7]=[-2118,-1786,-843,59,176,-27,530,1437]`, `y_hw[256]=-6` |
| H3-E | ✅ **DONE (2026-06-02, v87)** — full GPT-2 124M inference runs end-to-end on ZCU102; **UART prints "Next Token: 11"** for Input Token 15496, matching float32 baseline, reproducible. Three fixes: (1) route DMA buffers to SRAM — v87 DMA can't reach DTCM (fdce1c23); (2) chunk K-strip to fit 64-tile WEIGHT_SRAM — mlp.c_proj K=3072 overflowed (ab79ac4c); (3) argmax over real vocab 50257 not padded 50272 — zero-padded rows won (a4fc9b53). | `sw/systolic/gpt2_inference_hardware.c`, `weight_loader.h`, `gpt2_inference.h` | ✅ token 11 on HW. Follow-up: perf counters overflow (cosmetic). |
| H3-F | Validate full 12-layer GPT-2 124M accuracy | output within ±4 logits of float32 reference |

### H3 hardware-iteration notes (from v84 validation, Codex 2026-05-27)

- **Weight loading into PL-DDR4: use debug-host base `0x4C0000000`** (NPU sees it as `0xC0000000`). Do NOT use `0x800000000` — it aliases 16 KiB windows on v84, so multi-chunk loads corrupt earlier chunks. `weight_loader.tcl` default was fixed to `0x4C0000000` + holds core in reset before loading.
- **Avoid direct XSDB DTCM reads on v84** — they wedge the DAP. Use UART, GPIO (`0xA0000000`), debug-host DTCM markers (`0x40010F000`), or ILA instead.
- **No-rebuild payload iteration**: `fpga_run_v84.tcl` loads via Core CSR path (`0x400200000`/`PC_START 0x400200004`) + ITCM (`0x400000000`), NOT ROM writes (ROM is `prim_rom_adv`, writes time out). Sequence: core reset+cg `0x3` → `PC_START=0`  → `dow` ITCM → release cg `0x1` → release reset `0x0`.
- v84/v86 had setup-timing violations (hold clean but WNS negative) due to `HReqPass=true` on lpu_core/dma sockets. v87 was the first working bitstream — `HReqPass=false` for both; WNS=-0.177, WHS=+0.007, functionally correct.
- **v88 is the current working bitstream** (`fpga/scripts/build_v88.tcl`) — v87 + a depth-2 read-ahead `DmaEngine` (overlaps the DDR4-read bridge with the WEIGHT_SRAM-write bridge, each still single-outstanding). WNS=-0.053, WHS=+0.008; token 11 bit-exact; weight DMA (fillA) 1.17× faster. Board scripts: `por_bringup_zcu102_v88.tcl`, `fpga_run_v88.tcl`. See **doc/AUDIT.md Section L** for the throughput analysis (3.80× single-token; 6.3 tok/s M=1 compute ceiling; the **~6 tok/s** inner-loop redesign roadmap R1→R3, with the R4 array-rewrite deferred).

### H3 board-recovery notes

ZCU102 DAP wedges at `0x30000021` after a wedged DMA or a direct DTCM read. Software resets (`rst -dap`, `rst -system` via PMU, `hw_server` restart) all FAIL to recover. Working recovery procedure:

- **SW9 (PROG_B) + SW4 (PS-SRST) + SW7 (SYSCTLR RST) pressed simultaneously** — ~3 seconds, no wall-power cycle needed, clears HPC0/SmartConnect in-flight state
- If buttons fail: full power removal (brick + USB/JTAG + aux), wait ≥60s, reconnect

This is documented as a learned-skill memory + in `doc/H3_STATUS_FROM_CODEX_2026-05-27.md`.
### Completed (this session)
| # | Task | File/Target | Notes |
|---|------|-------------|-------|
| H1 | ~~**FPGA hardware validation — gpt2_linear_dma**~~ **DONE (v70, 2026-05-19)** — All 8 tests PASS. Root cause: chisel `TlulWidthBridge` response-routing bug for sub-128-bit slaves. Bypass: `width=128` for systolic/ws/if/os in `CrossbarConfig.scala` + new `fpga/rtl/tlul128_to_axi4_32bit_bridge.sv`. Full details: `doc/FINDINGS_DMA_RESPONSE_ROUTING_BUG.md`. | `fpga/rtl/tlul128_to_axi4_32bit_bridge.sv`, `fpga/rtl/lpu_soc.sv`, `hdl/chisel/src/soc/CrossbarConfig.scala` | ✅ Done |
| v72 | ~~**Stub-ROM bitstream for JTAG payload iteration**~~ **DONE (2026-05-20)** — `jalr x0,0(x0)` stub enables `debug_host_axi`→ITCM load in ~30s without Vivado rebuild. EnableAutoboot=0. | `fpga/rtl/chip_zcu102.sv`, `fpga/scripts/build_v72.tcl` | ✅ Done |
| P1 | ~~**Analyze test5 mcycle perf counter results**~~ **DONE** — 0.0519 mTOPS @ d=32; MACs/cycle=0.032; TLUL single-beat write overhead dominates → M1 became top priority | `sw/systolic/gpt2_inference_test.c` | ✅ Done |
| H2 | ~~**Online INT8 requantization in weight_loader**~~ **DONE** — `wl_requantize_output()` added; TDD-verified with 3 cosim tests | `sw/systolic/weight_loader.h` | ✅ Done |
| M1 | ~~**TLUL bridge burst aggregation**~~ **DONE** — 8-state FSM; BURST_DEPTH=256; reduces ~1280→~776 cycles/tile (1.65×); 6 cocotb tests PASS | `rtl/tlul_to_axi4_bridge.sv` | ✅ Done |
| M3 | ~~**DMA TLM cosim support**~~ **DONE** — `gpt2_linear_dma` all 8 tests PASS; fix: `weight_loader_set_tile_bufs()` + SRAM-resident buffers at 0x20308020/0x20308420 | `sw/systolic/weight_loader.h`, `gpt2_linear_dma.c` | ✅ Done |
| M4 | ~~**Multi-layer gpt2_inference test (n_layers > 2)**~~ **DONE** — `test_multi_layer(4/8)` added; `GPT2_INF_MAX_LAYERS` 2→8; cosim PASS, `max_logit_diff=0` | `sw/systolic/gpt2_inference_test.c` | ✅ Done |

### High Priority (≤2 weeks)
| # | Task | File/Target | Notes |
|---|------|-------------|-------|
| H3 | **Run full GPT-2 124M inference on FPGA (H3-E)** — H3-D ✅ DONE (v87, token 11 rank 6). H3-E firmware ready: `gpt2_inference_hardware_fpga` (use_dma=2, IRQ Phase-C, INT32 biases, calibrated per-layer scales). `gpt2_weights.bin` updated. INT8 reference (`sw/ref/gpt2_int8_ref.py`) predicts **Next Token: 11** (rank 0). Board reconnect: reload weights → run binary → verify UART "Next Token: 11". | `sw/systolic/gpt2_inference_hardware_fpga`, `sw/systolic/gpt2_weights.h`, `fpga/scripts/weight_loader.tcl` | Firmware: use_dma=2, systolic_plic_init+weight_loader_enable_irq, per-layer scale_act |

### Medium Priority (milestone: ≥1 TOPS)
| # | Task | File/Target | Notes |
|---|------|-------------|-------|
| M2 | **Multi-phase perf breakdown profiling** — Use `gpt2_perf_counters_t` on real FPGA; tabulate embed/layer/lm_head/argmax vs theoretical; identify dominant bottleneck | `sw/systolic/gpt2_inference.h` | Needs H3 first |
| ~~M3~~ | ~~**DMA TLM cosim support**~~ **DONE** | `sw/systolic/weight_loader.h` | ✅ Done |
| ~~M4~~ | ~~**Multi-layer gpt2_inference test**~~ **DONE** | `sw/systolic/gpt2_inference_test.c` | ✅ Done |

### Low Priority / Future
| # | Task | File/Target | Notes |
|---|------|-------------|-------|
| L1 | **TLUL bridge ECC integrity** — Implement `prim_secded_hamming_39_32_enc` at `tlul_to_axi4_bridge.sv:14` | `rtl/tlul_to_axi4_bridge.sv` | Safety feature; low functional impact |
| L2 | **L1 data cache** — Add 4–8 KB direct-mapped cache in scalar core Chisel; eliminates uncached TLUL round-trips for weight streaming | `hdl/chisel/src/lpu/` | Medium Chisel effort; major perf win for large models |
| L3 | **KV-cache for autoregressive generation** — Extend `gpt2_layer.h` + `gpt2_inference.h` to support seq_len > 1 with incremental KV buffer update | `sw/systolic/gpt2_layer.h`, `gpt2_inference.h` | Currently seq_len=1 only |
| L4 | **≥1 TOPS target** — Clock systolic array at ≥2 GHz (FPGA PLL) or scale to 64×64 array (4× MACs) | `rtl/systolic_array_32x32.sv`, `fpga/rtl/` | Current: 0.497 TOPS @ 1 GHz |
| L5 | **Real GPT-2 124M autoregressive text generation** — Wire tokenizer + KV-cache + multi-token loop into a full demo binary | `sw/systolic/` | Depends on L3 + H3 |

## Toolchain Notes

- RISC-V wrappers in `toolchain/wrappers/` (`gcc`, `g++`, `clang`, `cpp`, `ar`, `ld`, `nm`, `objcopy`, `objdump`, `strip`) must be **executable symlinks** pointing to `driver.sh`. If missing (git deletes symlinks), recreate: `cd toolchain/wrappers && for t in gcc g++ clang cpp ar ld nm objcopy objdump strip gcov; do ln -sf driver.sh $t && chmod +x $t; done`
- The `driver.sh` script delegates to `external/toolchain_lpu_v2/bin/riscv32-unknown-elf-<tool>`.
- Bazel caches compiled ELFs; if wrappers go missing and you need a fresh build, restore wrappers first.

## Crossbar & SoC Configuration

- Crossbar topology defined in `hdl/chisel/src/soc/CrossbarConfig.scala` — edit here to change device access permissions.
- After editing CrossbarConfig, regenerate Chisel (`bazel build //hdl/chisel:chisel_gen`) and update `fpga/rtl/lpu_soc.sv` manually.
- Systolic devices: **D5** `systolic` at `0x30000000` (CTRL), **D6** `weight_sram` at `0x31000000`, **D7** `ifmap_sram` at `0x32000000`, **D8** `output_sram` at `0x33000000`; all accessible from CPU (H0) and DMA (H2).
- `systolic_irq_o` is wired to `ext_intrs[0]` → PLIC source 1. Call `systolic_plic_init()` once at startup, then use `systolic_wait_irq()` instead of `systolic_poll_done()` for interrupt-driven tile completion.

## SystemVerilog Coding Standards

1. `always_ff @(posedge clk)` for sequential; `always_comb` for combinational
2. `logic` everywhere — no `reg`/`wire` at module ports
3. `typedef enum logic [N:0]` for FSM states
4. Use packages (e.g., `systolic_pkg`) for shared parameters and types
5. Reset: synchronous active-high (`rst`)
6. Naming: `snake_case` for signals, `CamelCase` for modules/packages
7. Every module gets a header comment with interface description
8. No latches — cover all branches in combinational logic

## Environment

- Container: Podman-based (Debian Bookworm), run via `run.sh`
- Verilator: pre-installed in container
- Bazel: v7.4.1
- Python: 3.x with PyTorch (CPU) for GPT-2 reference
- RISC-V toolchain: RV32 cross-compiler built via `toolchain/build_scripts/`
- Personal paths (username, data root, Bazel cache): see `CLAUDE.local.md` (gitignored)

## graphify

This project has a graphify knowledge graph at graphify-out/.

Rules:
- Before answering architecture or codebase questions, read graphify-out/GRAPH_REPORT.md for god nodes and community structure
- If graphify-out/wiki/index.md exists, navigate it instead of reading raw files
- After modifying code files in this session, run `python3 -c "from graphify.watch import _rebuild_code; from pathlib import Path; _rebuild_code(Path('.'))"` to keep the graph current

# CLAUDE.md

Behavioral guidelines to reduce common LLM coding mistakes. Merge with project-specific instructions as needed.

**Tradeoff:** These guidelines bias toward caution over speed. For trivial tasks, use judgment.

## 1. Think Before Coding

**Don't assume. Don't hide confusion. Surface tradeoffs.**

Before implementing:
- State your assumptions explicitly. If uncertain, ask.
- If multiple interpretations exist, present them - don't pick silently.
- If a simpler approach exists, say so. Push back when warranted.
- If something is unclear, stop. Name what's confusing. Ask.

## 2. Simplicity First

**Minimum code that solves the problem. Nothing speculative.**

- No features beyond what was asked.
- No abstractions for single-use code.
- No "flexibility" or "configurability" that wasn't requested.
- No error handling for impossible scenarios.
- If you write 200 lines and it could be 50, rewrite it.

Ask yourself: "Would a senior engineer say this is overcomplicated?" If yes, simplify.

## 3. Surgical Changes

**Touch only what you must. Clean up only your own mess.**

When editing existing code:
- Don't "improve" adjacent code, comments, or formatting.
- Don't refactor things that aren't broken.
- Match existing style, even if you'd do it differently.
- If you notice unrelated dead code, mention it - don't delete it.

When your changes create orphans:
- Remove imports/variables/functions that YOUR changes made unused.
- Don't remove pre-existing dead code unless asked.

The test: Every changed line should trace directly to the user's request.

## 4. Goal-Driven Execution

**Define success criteria. Loop until verified.**

Transform tasks into verifiable goals:
- "Add validation" → "Write tests for invalid inputs, then make them pass"
- "Fix the bug" → "Write a test that reproduces it, then make it pass"
- "Refactor X" → "Ensure tests pass before and after"

For multi-step tasks, state a brief plan:
```
1. [Step] → verify: [check]
2. [Step] → verify: [check]
3. [Step] → verify: [check]
```

Strong success criteria let you loop independently. Weak criteria ("make it work") require constant clarification.

---

**These guidelines are working if:** fewer unnecessary changes in diffs, fewer rewrites due to overcomplication, and clarifying questions come before implementation rather than after mistakes.
