# Systolic Array — SoC Integration Guide

## 1. Connecting to the LPU AXI Fabric

### Existing interconnect

The LPU SoC (`fpga/rtl/lpu_soc.sv`) uses **TileLink Uncached Lightweight (TLUL)**
as its primary on-chip bus.  Current peripheral ports are:

| Port index | Device | Notes |
|---|---|---|
| 0 | ROM | `0x10000000`, 8 KB, read-only |
| 1 | SRAM | `0x20000000`, 4 MB, general-purpose data |
| — | ITCM | `0x00000000`, 8 KB, instruction TCM |
| — | DTCM | `0x00010000`, 32 KB, data TCM |

### Implemented bridge

`AXISystolicWrapper` exposes a standard **AXI4 subordinate** interface (32-bit address,
32-bit data, 4-bit ID).  A **TLUL-to-AXI4 bridge** (`rtl/tlul_to_axi4_bridge.sv`,
module `TlulToAxi4Bridge`) connects the crossbar device port to the wrapper.

The bridge is a single-outstanding-transaction design: it serialises TLUL's inherently
single-outstanding transactions into AXI4 single-beat `INCR` bursts.  No burst
aggregation is performed; each TLUL A-channel beat maps to one AXI4 write or read.

Base addresses (one TLUL device + bridge per AXI4 slave port):

| Device | Base | Size | AXI4 port | Purpose |
|---|---|---|---|---|
| systolic | `0x30000000` | 8 KB | `s_axi_*` | CTRL, STATUS, WEIGHT_TILE CSRs |
| weight_sram | `0x31000000` | 64 KB | `ws_axi_*` | WeightSramFetcher — INT8 weight tile store |
| ifmap_sram | `0x32000000` | 1 KB | `if_axi_*` | IfmapSramFeeder — INT8 activation tile store |
| output_sram | `0x33000000` | 4 KB | `os_axi_*` | OutputSramDrainer — INT32 result tile read |

```
  CPU / DMA (H0, H2)
       │ TLUL crossbar (4 device ports)
  ┌────┴─────────────────────────────────────────────┐
  │   D5 tl_systolic_*    D6 tl_weight_sram_*        │
  │   D7 tl_ifmap_sram_*  D8 tl_output_sram_*        │
  └────┬──────────┬──────────┬──────────┬────────────┘
       │          │          │          │
  TlulToAxi4 TlulToAxi4 TlulToAxi4 TlulToAxi4   ← rtl/tlul_to_axi4_bridge.sv
  Bridge(D5) Bridge(D6) Bridge(D7) Bridge(D8)
       │s_axi   │ws_axi    │if_axi    │os_axi
       └────────┴──────────┴──────────┴────────────►
                     AXISystolicWrapper              ← rtl/axi_systolic_wrapper.sv
                     (4 AXI4 slave ports)
```

Connection in `fpga/rtl/lpu_soc.sv`:

```systemverilog
// Four sets of TLUL device wires (crossbar → bridge) and AXI4 wires (bridge → wrapper)
TlulToAxi4Bridge i_tlul_axi4_bridge    ( .tl_a_*(tl_systolic_o),    .m_axi_*(axi_sys_*)    );
TlulToAxi4Bridge i_tlul_weight_bridge  ( .tl_a_*(tl_weight_sram_o), .m_axi_*(axi_ws_*)     );
TlulToAxi4Bridge i_tlul_ifmap_bridge   ( .tl_a_*(tl_ifmap_sram_o),  .m_axi_*(axi_if_*)     );
TlulToAxi4Bridge i_tlul_output_bridge  ( .tl_a_*(tl_output_sram_o), .m_axi_*(axi_os_*)     );

AXISystolicWrapper #(.BASE_ADDR(32'h3000_0000)) i_systolic (
  .clk(clk_i), .rst(~rst_ni),
  .s_axi_*  (axi_sys_*),   // CTRL/STATUS/WEIGHT_TILE
  .ws_axi_* (axi_ws_*),    // WeightSramFetcher
  .if_axi_* (axi_if_*),    // IfmapSramFeeder
  .os_axi_* (axi_os_*),    // OutputSramDrainer (read-only)
  .irq_o(systolic_irq_o)
);
```

---

## 2. Memory Map

### Primary port (`s_axi_*`) — Base `0x3000_0000` (8 KB window)

| Offset | Size | Name | Access | Description |
|---|---|---|---|---|
| `0x000` | 4 B | `CTRL` | RW | Control register |
| `0x004` | 4 B | `STATUS` | RO/W1C | Status register |
| `0x008` | 4 B | `WEIGHT_TILE` | RW | `[15:0]` = tile index for WeightSramFetcher (Phase A) |
| `0x00C–0x3FF` | — | *(reserved)* | — | — |
| `0x400–0x7FF` | 1 KB | *(deprecated WEIGHT_BUF)* | — | Writes silently ignored; reads return SLVERR. Use `ws_axi_*` at 0x31000000 |
| `0x800–0xBFF` | 1 KB | *(deprecated INPUT_BUF)* | — | Writes silently ignored; reads return SLVERR. Use `if_axi_*` at 0x32000000 |
| `0xC00–0x1BFF` | 4 KB | *(deprecated OUTPUT_BUF)* | — | Reads return SLVERR. Use `os_axi_*` at 0x33000000 |

### SRAM ports — separate crossbar devices

| Device | Base | Size | Port | Access | Layout |
|---|---|---|---|---|---|
| weight_sram | `0x31000000` | 64 KB | `ws_axi_*` | WO | Tile `t`, row `r`, col `c`: `BASE + t*1024 + r*32 + c` (INT8) |
| ifmap_sram | `0x32000000` | 1 KB | `if_axi_*` | WO | Row `r`, col `c`: `BASE + r*32 + c` (INT8) |
| output_sram | `0x33000000` | 4 KB | `os_axi_*` | RO | Row `m`, col `j`: `BASE + (m*32 + j)*4` (INT32); valid after `STATUS.done` |

### CTRL register (`0x000`)

| Bits | Field | Description |
|---|---|---|
| `[1:0]` | `mode` | Reserved (always WS); write `2'b00` |
| `[2]` | `start` | Write `1` to begin; self-clears after one cycle |
| `[3]` | `intr_en` | `1` = enable done interrupt on `irq_o` |
| `[4]` | `sw_reset` | Write `1` to reset FSM; self-clears |
| `[31:5]` | — | Reserved; read as 0 |

### STATUS register (`0x004`)

| Bits | Field | Description |
|---|---|---|
| `[2:0]` | `state` | Current FSM state (see table below) |
| `[3]` | `done` | Computation complete; write `1` to clear (W1C) |
| `[4]` | `busy` | `1` when state ≠ IDLE |
| `[31:5]` | — | Reserved |

FSM state encoding:

| `state[2:0]` | Name | Cycles | Meaning |
|---|---|---|---|
| `3'b000` | `ST_IDLE` | — | Ready to accept new job |
| `3'b001` | `ST_LOAD_WEIGHTS` | 33 (N+1) | Transferring `weight_buf` → PE `weight_reg`; one row per cycle, plus 1 settle cycle |
| `3'b010` | `ST_COMPUTE` | 97 (3N+1) | Diagonal-skew: row i receives A[t−2i][i]; all rows process in parallel; C[0..31] captured at t=64..95; see §4 |
| `3'b011` | `ST_DRAIN` | 1 | Done pulse; results valid in `OUTPUT_BUF` |
| `3'b100` | `ST_DONE` | 1 | Done held; returns to IDLE |

### Buffer layout

Both `WEIGHT_BUF` and `INPUT_BUF` use **row-major byte layout**:

```
byte_offset = row * 32 + col       (row, col ∈ 0..31)
```

`OUTPUT_BUF` uses **row-major 32-bit word layout**:

```
word_offset = row * 32 + col       → byte address = 0xC00 + (row*32 + col) * 4
```

---

## 3. Software Driver (C Pseudocode)

See `sw/systolic/systolic_driver.h` for the full inline bare-metal driver.
Key address constants (Phase A/B/C):

```c
#define SYSTOLIC_BASE       0x30000000UL  /* s_axi_*: CTRL/STATUS/WEIGHT_TILE */
#define WEIGHT_SRAM_BASE    0x31000000UL  /* ws_axi_*: INT8 weight tile store  */
#define IFMAP_SRAM_BASE     0x32000000UL  /* if_axi_*: INT8 activation tile    */
#define OUTPUT_SRAM_BASE    0x33000000UL  /* os_axi_*: INT32 result tile (RO)  */

#define SYSTOLIC_CTRL       (SYSTOLIC_BASE + 0x000)
#define SYSTOLIC_STATUS     (SYSTOLIC_BASE + 0x004)
#define SYSTOLIC_WEIGHT_TILE (SYSTOLIC_BASE + 0x008)  /* Phase A tile index */

#define CTRL_START    (1u << 2)
#define CTRL_INTR_EN  (1u << 3)
#define CTRL_SW_RESET (1u << 4)
#define STATUS_DONE   (1u << 3)
#define N             32
```

### Typical single-tile flow

```c
/* Step 1: SW reset (optional) */
*(volatile uint32_t *)SYSTOLIC_CTRL = CTRL_SW_RESET;

/* Step 2: load weight tile t into WeightSramFetcher via ws_axi_* */
/* Select tile index t for the controller to stream from WEIGHT_SRAM */
*(volatile uint32_t *)SYSTOLIC_WEIGHT_TILE = t;
/* Write 32×32 INT8 weights: tile t, row r, col c → BASE + t*1024 + r*32 + c */
const uint32_t *w_src = (const uint32_t *)weight_tile_int8;
volatile uint32_t *w_dst = (volatile uint32_t *)(WEIGHT_SRAM_BASE + t * 1024);
for (int i = 0; i < 256; i++) w_dst[i] = w_src[i];  /* 1024 bytes */

/* Step 3: load activation tile into IfmapSramFeeder via if_axi_* */
const uint32_t *a_src = (const uint32_t *)activation_tile_int8;
volatile uint32_t *a_dst = (volatile uint32_t *)IFMAP_SRAM_BASE;
for (int i = 0; i < 256; i++) a_dst[i] = a_src[i];  /* 1024 bytes */

/* Step 4: start — hardware runs LOAD(33) + COMPUTE(97) + DRAIN+DONE(2) = 132 cycles */
*(volatile uint32_t *)SYSTOLIC_CTRL = CTRL_START;

/* Step 5: poll STATUS.done (W1C) */
while (!(*(volatile uint32_t *)SYSTOLIC_STATUS & STATUS_DONE)) {}
*(volatile uint32_t *)SYSTOLIC_STATUS = STATUS_DONE;  /* clear done + irq */

/* Step 6: read result via OutputSramDrainer at os_axi_* (0x33000000) */
/* Row m, col j → OUTPUT_SRAM_BASE + (m*32 + j)*4  (INT32) */
const volatile uint32_t *c_src = (const volatile uint32_t *)OUTPUT_SRAM_BASE;
for (int i = 0; i < N * N; i++) result_int32[i] = c_src[i];
```

### Weight-reuse pattern (recommended for LLM inference)

Load the weight tile once, then process a batch of activation tiles.
The 33-cycle `LOAD_WEIGHTS` is amortised over all tiles in the batch:

```c
/* Set WEIGHT_TILE CSR once; load weights into ws_axi_* once */
*(volatile uint32_t *)SYSTOLIC_WEIGHT_TILE = tile_idx;
load_weight_tile_to_ws_axi(weight_tile, tile_idx);

for (int b = 0; b < batch; b++) {
    load_activation_tile_to_if_axi(activation_tiles[b]);
    *(volatile uint32_t *)SYSTOLIC_CTRL = CTRL_START;
    while (!(*(volatile uint32_t *)SYSTOLIC_STATUS & STATUS_DONE)) {}
    *(volatile uint32_t *)SYSTOLIC_STATUS = STATUS_DONE;
    read_result_from_os_axi(result_tiles[b]);   /* reads 0x33000000 */
}
```

For the production double-buffered DMA path see `sw/systolic/weight_loader.h`
(`systolic_wl_fc()` with `use_dma=0/1/2`).

---

## 4. Performance

### Array parameters

| Parameter | Value |
|---|---|
| Array size | 32 × 32 = 1024 PEs |
| PE operation | INT8 × INT8 → INT32 MAC, 2-stage pipeline |
| Peak MAC rate | 1024 MACs/cycle (all PEs active during COMPUTE) |
| Useful MACs per tile | N³ = 32³ = 32,768 |

### Timing per 32×32 tile

| Phase | Cycles | Description |
|---|---|---|
| `LOAD_WEIGHTS` | 33 | One weight row loaded per cycle (rows 0..31), plus 1 settle cycle (N+1) |
| `COMPUTE` | 97 | Diagonal-skew: PE row i receives A[t−2i][i] (valid when 0 ≤ t−2i < N); all 32 rows process in parallel; C[0..31] captured at t=64..95 (3N+1 total) |
| `DRAIN + DONE` | 2 | Done assertion; results latched in `OUTPUT_BUF` |
| **Total** | **132** | Per 32×32×32 tile (32,768 useful MACs; **15.8× faster** than original 2084-cycle row-broadcast) |

### Compute algorithm — diagonal-skew (weight-stationary, commit `da0b66d`)

During COMPUTE, each PE row i receives a **different element of A** on each cycle,
skewed by 2i cycles so that all rows contribute to the same output row m simultaneously.
The wrapper's `k_ctr` logic feeds `input_buf[k_ctr - 2*i][i]` to row i when
`2*i ≤ k_ctr < 2*i + N`:

```
t=0:  row 0 ← A[0][0],  rows 1..31 ← 0   (pipeline filling)
t=2:  row 0 ← A[2][0],  row 1 ← A[0][1], rows 2..31 ← 0
t=62: row 0 ← A[31][0], row 1 ← A[29][1], ..., row 31 ← A[0][31]  (all rows busy)
t=64: C[0][j] valid → written to OutputSramDrainer sram[0][j]
t=65: C[1][j] valid → written to OutputSramDrainer sram[1][j]
...
t=95: C[31][j] valid → written to OutputSramDrainer sram[31][j]
(CPU/DMA reads 0x33000000 after STATUS.done; no copy needed)
```

**MAC utilisation:** N³ MACs / (N² PEs × 3N cycles) = 1/3 ≈ **33%** (up from 1.6%).
For the detailed alignment proof and ASCII timing diagram see
`doc/tutorials/cosim_gpt2_tutorial.md` §"Diagonal-Skew Feed".

### Sustained TOPS at various clock frequencies

Sustained TOPS = (2 × N³ ops) × (f / T_total_cycles)

| Clock | Sustained TOPS | MAC utilisation | vs. row-broadcast |
|---|---|---|---|
| 100 MHz | 0.0497 | 33% | 15.8× |
| 500 MHz | 0.2485 | 33% | 15.8× |
| **1 GHz** | **0.497** | **33%** | **15.8×** |
| 1.5 GHz | 0.746 | 33% | 15.8× |
| **2 GHz** | **0.994** | 33% | — |

Peak TOPS (all PEs always busy) = 2 × 1024 × f: 2.048 TOPS @ 1 GHz.

### Effect of weight reuse (at 1 GHz, diagonal-skew)

With diagonal-skew, COMPUTE is 97 cycles and LOAD_WEIGHTS is 33 cycles (25% of
per-tile cost), so weight reuse now meaningfully reduces the amortised overhead.

| Batch B | Cycles/tile | Sustained TOPS | LOAD_WEIGHTS share |
|---|---|---|---|
| 1 (no reuse) | 132.0 | 0.497 | 25.0% |
| 2 | 115.5 | 0.568 | 14.3% |
| 4 | 107.3 | 0.611 | 7.7% |
| 8 | 103.1 | 0.636 | 4.0% |
| 32 | 100.0 | 0.655 | 1.0% |
| ∞ | 99.0 | **0.662** | 0% |

**Project target ≥ 1 TOPS:** achievable at ≥2 GHz with the current 33% utilisation
diagonal-skew design, or at 1 GHz with a larger (48×48 or 64×64) array.

---

## 5. Mapping to GPT-2 124M

### Layer shapes

GPT-2 124M has 12 transformer blocks.  The dominant compute is in `nn.Linear`:

| Layer | Shape (M × K × N) | MACs per token |
|---|---|---|
| Q/K/V projection | seq × 768 × 2304 | 1,769,472 |
| Attention output | seq × 768 × 768 | 589,824 |
| MLP fc1 | seq × 768 × 3072 | 2,359,296 |
| MLP fc2 | seq × 3072 × 768 | 2,359,296 |

All dimensions are multiples of 32, so 32×32 tiles divide evenly.

### Tiling strategy

A general `(M × K) × (K × N)` matmul tiles into:

```
tiles_m = ceil(M / 32)
tiles_k = ceil(K / 32)
tiles_n = ceil(N / 32)
total_weight_tiles = tiles_k × tiles_n      (unique weight tiles)
total_compute_ops  = tiles_m × tiles_k × tiles_n
```

**WS tiling loop** — loads each weight tile once, streams all M row-tiles:

```c
/* C[M][N] += A[M][K] × B[K][N]  (INT8 inputs, INT32 accumulation) */
for (int tj = 0; tj < tiles_n; tj++) {          /* output column tile */
    for (int tk = 0; tk < tiles_k; tk++) {      /* shared-dim tile    */

        /* Load weight tile B[tk*32 : (tk+1)*32][tj*32 : (tj+1)*32] */
        pack_tile_int8(B, tk*32, tj*32, w_tile);
        systolic_load_weights(w_tile);

        for (int ti = 0; ti < tiles_m; ti++) {  /* output row tile (reuse weight) */
            pack_tile_int8(A, ti*32, tk*32, a_tile);
            systolic_load_inputs(a_tile);
            systolic_start();
            systolic_wait_done_poll();
            systolic_read_output(c_partial);
            accumulate_tile_int32(C, ti*32, tj*32, c_partial);   /* C += partial */
        }
    }
}
```

### GPT-2 fc1 example (768 × 3072, single token, seq=1)

```
M=1, K=768, N=3072
tiles_m =  1,  tiles_k = 24,  tiles_n = 96
total tiles = 1 × 24 × 96 = 2304

Cycles at 1 GHz (diagonal-skew, B=1):
  per tile = 132 cycles
  total    = 2304 × 132 = 304,128 cycles ≈ 0.30 ms  (was 4.80 ms with row-broadcast)

For seq=512 (M=512, tiles_m=16):
  weight tiles loaded : 24 × 96 = 2304  (same; weights are fixed per layer)
  per weight tile, 16 input tiles reuse it (B=16 → cycles/tile = 33 + 16×97 = 1585)
  total = 2304 × 1585 = 3,651,840 cycles ≈ 3.65 ms  (was 75.7 ms)
```

### Memory bandwidth note

GPT-2 124M weights total ≈ 500 MB (FP32) → ≈ 125 MB at INT8.
At a DDR4-3200 peak of ~25 GB/s, loading all weights takes ≈ 5 ms.
**Weight reuse across the token sequence is essential**: for seq=512, each
weight byte is reused 512 times, reducing effective bandwidth to < 50 KB/s
per inference — well within on-chip SRAM capacity for hot tiles.

---

## 6. Known Limitations and Future Work

| # | Issue | Impact | Suggested fix |
|---|---|---|---|
| 1 | ~~**Low MAC utilisation (1.6%)**~~ **RESOLVED** (`da0b66d`) — diagonal-skew implemented | Was 31.5× slower; now 33% utilisation, ~0.50 TOPS @ 1 GHz | ✅ Done |
| 2 | ~~**DMA cannot access systolic array**~~ **RESOLVED** (`4c23919`) — weight_sram/ifmap_sram/output_sram added to DMA connections | DMA can now prefetch weights and read results without CPU | ✅ Done |
| 3 | ~~**output_buf FF array (32,768 FFs)**~~ **RESOLVED** (`4c23919`) — OutputSramDrainer replaces FF array | Saves 32,768 FFs for N=32; inferred BRAM | ✅ Done |
| 4 | **TLUL bridge: single-outstanding only** — no burst aggregation | Buffer fill (~1280 cycles of bus overhead for 256 single-beat writes) | Extend bridge to issue AXI INCR bursts for contiguous ws_axi_*/if_axi_* writes |
| 5 | **No integrity checking** — `tlul_to_axi4_bridge.sv:14` discards `a_user` integrity bits | Security: undetected data corruption on TLUL bus | Add `prim_secded_hamming_39_32_enc` on D-channel response |
| 6 | ~~**No online requantisation**~~ **RESOLVED** (`7b6c3e4`) — `systolic_dequant_results()` (INT32→float32) and `systolic_requant_results()` (INT32→INT8) added to `systolic_driver.h` | ✅ Done |
| 7 | ~~**Cocotb testbench stale**~~ **RESOLVED** (`7b6c3e4`) — `tb_systolic_cocotb.py` rewritten for Phase A/B/C register map; `manual` tag removed from CI | ✅ Done |
| 8 | ~~**No PLIC; polling only**~~ **RESOLVED** (`77002e8`) — `systolic_plic_init()` + `systolic_wait_irq()` (WFI-based) added to `systolic_driver.h`; `weight_loader_enable_irq()` in `weight_loader.h`; `systolic_irq_o` wired to `ext_intrs[0]` in `lpu_soc.sv` | ✅ Done |

---

## 7. Files Reference

| File | Description |
|---|---|
| `rtl/systolic_pkg.sv` | Shared parameters + FSM enum; `WEIGHT_SRAM_BASE=0x31000000`, `IFMAP_SRAM_BASE=0x32000000`, `OUTPUT_SRAM_BASE=0x33000000` |
| `rtl/pe.sv` | Single PE: weight_reg + 2-stage INT8 MAC pipeline |
| `rtl/systolic_array_32x32.sv` | 32×32 PE grid; row-broadcast array; diagonal-skew sequencing applied in wrapper |
| `rtl/systolic_controller.sv` | FSM: IDLE → LOAD_WEIGHTS(33) → COMPUTE(97) → DRAIN → DONE |
| `rtl/weight_sram_fetcher.sv` | **Phase A** — 64 KB BRAM; AXI4 write slave (`ws_axi_*`); synchronous-read tile streaming to controller |
| `rtl/ifmap_sram_feeder.sv` | **Phase B** — 1 KB BRAM; AXI4 write slave (`if_axi_*`); diagonal-skew row-element read port for wrapper |
| `rtl/output_sram_drainer.sv` | **Phase C** — 4 KB BRAM; parallel drain write port (N INT32/cycle from array); AXI4 read-only slave (`os_axi_*`) |
| `rtl/axi_systolic_wrapper.sv` | Top-level wrapper: 4 AXI4 slave ports (s/ws/if/os_axi_*), k_ctr, WEIGHT_TILE CSR, diagonal-skew control, interrupt |
| `rtl/tlul_to_axi4_bridge.sv` | TLUL→AXI4 single-transaction bridge (7-state FSM); one instance per device port |
| `sim/tb_systolic_cocotb.py` | cocotb testbench (rewritten for Phase A/B/C register map, commit `7b6c3e4`; `manual` tag removed) |
| `sw/systolic/systolic_driver.h` | Bare-metal C driver (header-only); reads results from `OUTPUT_SRAM_BASE` (Phase C) |
| `sw/systolic/systolic_driver_test.c` | Integration test: 32×32 matmul + 64×96 tiled FC |
| `sw/systolic/weight_loader.h` | Double-buffered loader: `use_dma=0` scalar (sim); `use_dma=1` DDR→SRAM→ws_axi; `use_dma=2` full DMA (ws_axi→compute→os_axi→DTCM). Entry: `systolic_wl_fc()` |
| `sw/systolic/weight_loader_test.c` | Integration test for `systolic_wl_fc()`: M=1 and M=32 tiled FC vs scalar reference |
| `sw/systolic/gpt2_linear_wl.c` | 8-case cosim integration test (all double-buffer branches); `use_dma=0`; runs on `cosim_gpt2_sim` |
| `sw/systolic/dma_sram_test.c` | DMA+systolic end-to-end cosim test (DmaEngine RTL + VAXISystolicWrapper); 1×1 tile and 2×2 tiled K-accumulation; runs on `cosim_gpt2_sim` |
| `sw/systolic/gpt2_linear_dma.c` | Same 8 cases with `use_dma=2` (full DMA pipeline); FPGA hardware only |
| `sw/systolic/quantize.h` | INT8 symmetric quantization: `wl_quantize_tensor()`, `wl_dequantize_tensor()` |
| `sw/systolic/quantize_weights.py` | Python: `.npy` → INT8 packed binary blobs for bare-metal tests |
