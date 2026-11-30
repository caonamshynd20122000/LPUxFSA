# 2 TOPS LPU Technical Specification — FPGA Demo

> **Status — target spec, not as-built.** This document specifies a forward-looking
> **2 TOPS** configuration: a **50×50** systolic array at **400 MHz**. The design currently
> **implemented and HW-validated** in this repository is the **32×32** array at **100 MHz**
> (GPT-2 124M INT8 inference on ZCU102). For the as-built architecture and measured results,
> see [hw_architecture.md](hw_architecture.md) and [FPGA_TEST_GUIDE_ZCU102.md](FPGA_TEST_GUIDE_ZCU102.md).

**Platform**: Xilinx xczu9eg-ffvb1156-2-e (ZCU102)  
**Host clock**: 100 MHz — PS FCLK0; CPU, DMA, AXI crossbar, peripherals  
**Compute clock**: 400 MHz — MMCM (Si570 300 MHz × 4/3); systolic array core only  
**Peak Throughput**: **2.0 TOPS** INT8 · RV32IMF host CPU

---

## 1. Hardware Features

**TOPS derivation**: Each DSP58E2 executes one INT8×INT8 MAC per cycle, pipelined at
400 MHz (xczu9eg-2e closes timing at 400 MHz with retiming enabled; Si570 USER CLK at
AL8/AL7 provides 300 MHz reference; MMCM multiplies to 400 MHz). Using 2,500 DSPs in the
systolic array: `2,500 × 1 INT8 MAC × 2 ops/MAC × 400 MHz = **2.0 TOPS**`.
Host/bus domain (CPU, DMA, AXI) runs at 100 MHz via PS FCLK0; AXI4 CDC bridges the two
clock domains at the systolic array boundary.

| Feature | Specification |
|---------|--------------|
| Compute core | 50×50 systolic PE array (2,500 PEs), diagonal-skew dataflow |
| Arithmetic | INT8 weight-stationary × INT8 activations → INT32 accumulation |
| Compute clock | 400 MHz (MMCM-derived; DSP pipeline retimed; AXI CDC to 100 MHz bus) |
| Host clock | 100 MHz PS FCLK0 (CPU, DMA, AXI crossbar, UART, SPI) |
| SIMD engine | RVV 8-lane × 128-bit; INT8 GELU/SiLU, LayerNorm, softmax |
| On-chip memory | 8 KB ITCM · 512 KB DTCM · 64 KB INT8 weight tile · 4 KB INT8 activation tile · 8 KB INT32 output tile |
| External memory | PS DDR4 4 GB via HP0 AXI @ 0xC0000000 (GPT-2 124M: ~157 MB INT8 weights) |
| DMA engine | 2-channel, 256-bit AXI4 burst; double-buffered tile prefetch (Phases A/B/C) |
| CPU | RV32IMF scalar core, 4-stage in-order, PLIC (8 sources), UART 115200 baud |
| Interconnect | AXI4 crossbar, 10 devices, 256-bit datapath, 32-bit address space |

---

## 2. LLM Concept & Capabilities

### LLM Function Library

| Function | Implementation |
|----------|---------------|
| INT8 Linear (GEMM) | Tiled 50×50 systolic matmul; INT8 W × INT8 A → INT32; K-strip & N-strip tiling |
| Multi-head Attention | `softmax(QK^T/√d)·V`; seq_len=1 fast path (scalar, O(d) only) |
| Layer Normalisation | RVV INT8 single-pass mean/variance/scale (8 lanes, 100 MHz) |
| GELU / SiLU | RVV piecewise-linear LUT approximation (8-segment, INT8) |
| Requantise | INT32 → INT8 scale+clamp fused into DMA output drain path |
| Embedding lookup | Indexed table in DTCM; 32-bit entry; position encoding accumulated in RVV |

### Supported LLM Models (INT8-quantised · seq\_len = 1 · greedy argmax)

| Model | Params | Weight size | MACs/token | Tokens/s @ 2 TOPS |
|-------|--------|-------------|-----------|-------------------|
| GPT-2 small | 124 M | ~124 MB | ~155 M | ~6,450 |
| GPT-2 medium | 345 M | ~345 MB | ~428 M | ~2,336 |
| DistilBERT-base | 66 M | ~66 MB | ~82 M | ~12,195 |
| TinyLlama-1.1B | 1.1 B | ~1.1 GB | ~2,200 M | ~455 |

_Token rate = Peak TOPS / (2 × MACs-per-token); effective throughput is DDR4-bandwidth-bound for large models (~77 ms/token for GPT-2 124M at system level)._

### Supported Tasks

| Task | Notes |
|------|-------|
| Autoregressive text generation | GPT-2 family; greedy or top-k decode on host CPU |
| Sentence classification | BERT-style encoder; single forward pass; softmax on CPU |
| Embedding extraction | Pooled `[CLS]` vector; 768-dim result to DDR4 |
| Weight quantisation (offline) | Post-training INT8 static quant via `quantize_weights.py`; per-tensor scale |

---

## 3. Sub-module Specifications

| Module | Key Parameters |
|--------|---------------|
| **Systolic Array** | 50×50 PEs; weight-stationary, diagonal-skew ifmap feed; INT8×INT8→INT32; ~200 cycles/tile (51-load + 99-compute + 50-drain); tile-done interrupt on PLIC ch 0; 400 MHz domain |
| **Weight SRAM** | 64 KB RAMB36 slave @ 0x31000000; one 50×1024 INT8 weight tile (50 KB); AXI4-Lite write |
| **Activation SRAM** | 4 KB RAMB36 slave @ 0x32000000; one 50-element INT8 activation strip |
| **Output SRAM** | 8 KB RAMB36 read slave @ 0x33000000; 50×50 INT32 results (10 KB, two sub-tiles) |
| **Clock Domain Crossing** | AXI4 CDC FIFO (async FIFO, 2-flop sync) at systolic array AXI boundary: 100 MHz ↔ 400 MHz |
| **RVV SIMD** | 8 lanes × 128-bit; INT8; GELU, SiLU, LayerNorm, softmax; 2 cycles/element; 100 MHz |
| **DMA Engine** | 2-channel; 256-bit AXI4 burst; max 256 beats/burst; Phases A (weights→WSRAM), B (ifmap→ISRAM), C (OSRAM→DDR) |
| **CPU Core** | RV32IMF; 100 MHz; 8 KB ITCM; 512 KB DTCM; PLIC 8-source; UART; SPI; boot from ROM @ 0x10000000 |
| **DDR4 Interface** | AXI4 slave @ 0xC0000000; PS DDR4 4 GB via HP0 aperture; 64-bit bus; PS-assisted calibration |

---

## 4. FPGA Resource Synthesis — xczu9eg (no over-utilisation)

> **Note**: values below are **bottom-up estimates** for the 50×50 INT8 design calibrated against real 32×32 synthesis (v50 build). The 32×32 baseline uses **6 DSPs** — all 1,024 INT8 MACs are LUT-fabric, giving empirical per-PE costs. The 50×50 target maps MACs to DSP58E2.
>
> **Scenario B (recommended)**: GPT-2 124M weights + KV-cache in PS DDR4 @ 0xC0000000; freed BRAM budget reallocated to maximum on-chip scratchpad (3 MB).

### 4.1 Summary Table

| Resource | Target B — weights in DRAM | Real synth (32×32 baseline) | Available | Target Util% |
|----------|----------------------------|-----------------------------|-----------|--------------|
| **LUT** | **~148,000** | 173,081 | 274,080 | **54 %** |
| **FF (Registers)** | **~140,000** | 166,928 | 548,160 | **26 %** |
| **RAMB36** | **~843** | 578 | 912 | **92 %** |
| **DSP58E2** | **2,520** | 6 | 2,520 | **100 %** |
| **URAM288** | **0** | 0 | 96 | **0 %** |
| IO Pads | 72 | 69 | 328 | 22 % |

### 4.2 LUT — per-block breakdown (~148 K total)

| Block | Est. LUT | Basis |
|-------|----------|-------|
| CPU scalar core (RV32IMF + FPU) | ~30,000 | Standard RV32IMF synthesis benchmarks |
| RVV SIMD (8-lane × 128-bit, INT8) | ~35,000 | SIMD lane logic + GELU/SiLU LUT table + LayerNorm |
| Systolic 50×50 — PE steering & cascade | ~20,000 | 2,500 PEs × ~8 LUT/PE (mux, valid, reset) — MAC in DSP |
| Systolic 50×50 — feeders, drainer, controller | ~15,000 | Phases A/B/C FSMs; diagonal-skew routing (50 rows vs 32) |
| Systolic 50×50 — AXI CDC FIFO (100↔400 MHz) | ~3,000 | Async FIFO + 2-flop sync |
| DMA engine (2-ch, 256-bit AXI4 burst) | ~18,000 | Descriptor fetch, address gen, burst FSM |
| AXI crossbar (10 devices, 256-bit) + TLUL bridges | ~20,000 | Arbitration, routing; 4× TLUL-to-AXI burst bridges |
| SPI (CDC FIFOs, protocol) + UART | ~7,000 | `spi2tlul` module dominates; large CDC FIFOs |
| **Total** | **~148,000** | |

_Calibration: 32×32 LUT-based MACs consume ~63 LUT/PE (63 K LUT for 1,024 PEs); remaining 110 K is non-systolic — consistent with per-block estimates above._

### 4.3 FF (Registers) — per-block breakdown (~140 K total)

| Block | Est. FF | Basis |
|-------|---------|-------|
| CPU scalar core (pipeline stages, register file, FPU, CSRs) | ~12,000 | RV32 reg file (1 K FF) + 4-stage pipeline + FPU regs |
| RVV SIMD (32×128-bit register file + pipeline) | ~45,000 | Register file = 32 K FF; pipeline + accumulate = 13 K |
| DMA engine + AXI crossbar + TLUL bridges | ~13,000 | Address counters, burst state, crossbar channel FFs |
| SPI CDC FIFOs + UART + misc | ~10,000 | `q_rd_data_cdc`/`q_wr_data_cdc` are 128-bit wide CDC chains |
| Systolic — PE external regs (2,500 × 17 FF) | ~43,000 | 8-bit weight latch + 8-bit activation pipe + valid/done |
| Systolic — ifmap diagonal-skew buffers | ~10,000 | Σ(0..49) × 8 bit = 9,800 FF (SRL16 or plain FF) |
| Systolic — feeders / drainer / controller state | ~7,000 | FSM regs, tile counters, AXI handshake FFs |
| **Total** | **~140,000** | |

_Note: DSP58E2 internal pipeline registers (A/B/M/P) do not count toward FPGA FF budget — they are inside the DSP tile. This is why 50×50 DSP-mapped has fewer FFs than 32×32 LUT-based (1,024 LUT PEs needed ~95 FF/PE for partial-product pipeline; 2,500 DSP PEs need only ~17 external FF/PE)._

### 4.4 RAMB36 — budget breakdown (~843 total, 92 %)

| Consumer | Size | RAMB36 | Notes |
|----------|------|--------|-------|
| ITCM (@ 0x00000000) | 8 KB | ~2 | Instruction cache |
| ROM (@ 0x10000000) | 64 KB | ~14 | Boot ROM |
| Weight tile SRAM (@ 0x31000000) | 64 KB | ~15 | 50×1024 INT8 weight tile staging |
| Activation tile SRAM (@ 0x32000000) | 4 KB | ~1 | 50-element INT8 strip |
| Output tile SRAM (@ 0x33000000) | 12 KB | ~3 | 50×50 INT32 results |
| PS BD FIFOs + SmartConnect misc | — | ~10 | AXI SmartConnect internal FIFOs |
| DTCM (@ 0x00100000) | 512 KB | ~114 | CPU stack, code, DMA descriptors |
| **On-chip SRAM (@ 0x20000000, maximised)** | **3 MB** | **~684** | Activation scratchpad / hot-tile prefetch |
| **Total** | **3.6 MB on-chip** | **~843** | **92 % of 912 available** |

- 3 MB SRAM replaces the weight-staging SRAM from Scenario A; GPT-2 124M weights (~124 MB INT8) and KV-cache (~9 MB INT8 at seq_len=512) live in PS DDR4
- Empirical rate from real synthesis: 228 RAMB36/MB; 3.5 MB variable SRAM = 798 tiles + 45 fixed = 843
- 69 RAMB36 headroom (8 %) intentionally left to avoid over-utilisation under minor synthesis variation
- **URAM option**: the 3 MB SRAM could instead use 86 URAM288 (89 % of 96), freeing ~684 RAMB36; requires RTL change to URAM-specific instantiation and accepts 2-cycle read latency

### 4.5 DSP58E2 — budget (2,520 = 100 %)

| Consumer | DSPs |
|----------|------|
| Systolic 50×50 INT8 MACs @ 400 MHz (1 DSP/PE) | 2,500 |
| RVV 8-lane SIMD (multiply-accumulate paths) | ~15 |
| DMA address arithmetic | ~5 |
| **Total** | **2,520** |

Synthesis retiming (`RETIMING true`) and `AggressiveExplore` implementation directives required to close 400 MHz timing on the DSP cascade chain.

**Binding constraint**: DSPs fully saturated. For 20 % headroom → reduce to 44×44 (1,936 PEs) → 1.55 TOPS @ 400 MHz.
