# [New] Coral LPU / FSA (Fused Systolic Array) Hardware Acceleration — 100 MHz Timing Closure, V3.3.0-Alpha RTL Architecture & Firmware Optimization

- **Project:** Coral LPU / FSA (Fused Systolic Array) Hardware Acceleration
- **Date:** November 27, 2026
- **Target Platform:** Xilinx Virtex UltraScale+ VCU118 (`xcvu9p-flga2104-2L-e`)
- **Milestone Version:** **LPU v3.3.0-Alpha** (`lpu_vcu118_v106_v330_100mhz.bit` @ 100.000 MHz)
- **Sign-Off Status:** **100 MHz SILICON & 126/126 ACCURACY VERIFIED — FW WAVE 1/2 BOARD TUNING IN PROGRESS**

---

## EXECUTIVE SUMMARY

The **LPU v3.3.0-Alpha** milestone delivers a **2× system frequency jump from 50.000 MHz (`v103`) to clean 100.000 MHz timing closure (`v106`)** alongside a major RTL microarchitecture overhaul targeting the `M = 1` autoregressive decode bottleneck exposed in `v3.2.1`. Across four implementation iterations (`v103 → v104 → v105 → v106`), all critical timing walls—starting from a `19.521 ns` 118-level combinational reciprocal divider (`Int32AccUnit.sv`), ASIC clock-gating skew (`-3.576 ns`), and cross-SLR bus/core return paths (`-0.841 ns`)—were systematically eliminated, achieving **0 / 735,596 failing setup endpoints** (`Global WNS = +0.072 ns`, `Main 100 MHz WNS = +0.112 ns`, `WHS = +0.010 ns`, **0 Critical Methodology DRCs**) while simultaneously **reducing CLB LUT usage by 89,169 LUTs** (`46.50% → 38.96%`).

At the RTL level, **LPU v3.3.0-Alpha** upgrades the 32×32 FSA core with an `M = 1` shadow-weight ISA (`GEMM_M1`, `LOAD_SHADOW`, `GEMM_M1_SWAP`, 8-bit PE `regShadow`), 128B AXI burst coalescing (`arlen=15`), `LSQ.scala` `repeat == 0` underflow repair, a 4-bank SPAD weight ring (`spadBanks = 4`, 192 rows), and a 512-word raw instruction queue (`rawInstQueue`)—validated at **95.1% PE utilization (`~33–34 cyc/KB`)** in Full-SoC XSIM. A subtle 128B SRAM burst beat-drop bug caught on `v105` silicon was root-caused to `TlulSocket1N.scala:137` (56 misrouted `fifo_d` ports) and resolved cleanly in `v106` (**8/8 hardware gate PASS**).

On live **100.000 MHz silicon**, baseline `v106` firmware passed **126/126 Mission-DSL r6e cases** (`FC_ST = 0`, `ATTN_MAX_ERR = 0`) at **4.23 tok/s Decode** (surpassing the Systolic Array 4.19 tok/s baseline and **1.54×–1.73×** faster than 50 MHz `v103`) and **1.705 out-tok/s E2E** (`81.84B` cycles across 4,084 steps). However, on-chip perf counters revealed that baseline firmware (`23 inst/K-tile` with ITCM `.rodata` loads and interleaved `B = 16` batches) severely starved the FSA (`Matrix Bubble = 85.8%`, `252 cyc/K-tile`) while `M = 1` prefill consumed `63.3%` of total runtime. To close this gap without rebuilding the bitstream, **Firmware Wave 1 (`A1 + A2`: `0 lw` unrolled prefetch kernels, Fit-in-IQ Ping-Pong `B_K24 = 2`, tail-batch fix)** and **Wave 2 (`A3`: bit-exact Batched Prefill `M ≤ 32`)** have been implemented and verified **0-bit diff** on a strict host RTL emulator, pending final `no_prog` silicon benchmarking.

---

## I. 50 MHz → 100.000 MHz TIMING CLOSURE CAMPAIGN (`v103 → v106`)

### 1.1 Critical Timing Walls & Root-Cause Fixes

Scaling the complete SoC + 32×32 FSA from 50 MHz (`20.0 ns` period) to **100.000 MHz (`10.0 ns` period, locked at an exact 3:1 integer ratio to the 300.000 MHz MIG UI clock)** required resolving four distinct timing barriers:

1. **Wall #1 — 118-Level Combinational Reciprocal Divider (`v103`: `19.521 ns`):**
   - **Critical Path (`timing_final_fix.rpt`):** `i_fsa/fsa/accumulator/accUnit_25/denomReg_reg[5]/C → divResult_reg[0]/D`, **Data Path = `19.521 ns`**, **118 logic levels** (`CARRY8=93, LUT1=1, LUT2=12, LUT3=11, LUT4=1`), capping `v103` at ~50.5 MHz.
   - **RTL Fix ([Int32AccUnit.sv](file:///data/namcv10/LPU/hdl/verilog/fsa/Int32AccUnit.sv), `recip_lut_4096x25.vh`):** Replaced the single-cycle 25-bit divider `2^24 / denom` with a **2-cycle synchronous 4096×25-bit BRAM ROM LUT** (`(* rom_style = "block" *)`, reset-free read inferred into `RAMB36E2` per AMD UG901) plus priority-encoded shift normalization:
     ```systemverilog
     (* rom_style = "block" *) reg [24:0] recip_rom [0:4095];
     always @(posedge clock) begin
       rom_q <= recip_rom[rom_addr]; // Cycle T->T+1 (~3 ns); T+1->T+2 shift -> divResult
     end
     ```
   - **Impact:** **100% bit-exact (0 LSB error)** for all $L \in [0, 4095]$ (covering 100% of 32-element Q0.7 FlashAttention rowsums, $\max L = 4064$; verified 4,096/4,096 in `xsim`), cut path delay `19.521 ns → ~3 ns`, and freed **~42K LUTs**.

2. **Wall #2 — Cascaded ASIC Clock-Gating Skew (`v104`: `WNS = -0.841 ns`, `1,261` Failing Endpoints):**
   - **Critical Path (`vivado_vcu118_100m/timing_100mhz_summary.rpt`):** `spi_master_flash/fifo/rsp_queue/sink/valid_reg_reg/C → rvv_core/coreAxi/readDataSkid_q/...` (**Data Path = `12.314 ns`**, **Clock Skew = `+2.162 ns`**, **Inter-SLR Compensation = `0.549 ns`**).
   - **RTL Fix (`build_vcu118_v330.tcl:308`):** Enabled `` `define FPGA_BYPASS_ICG=1 `` to bypass the ASIC latch+LUT `ClockGate` inside `rvv_core`, placing all scalar core registers directly on the single `mmcm_clkout1` BUFGCE tree—eliminating `-3.576 ns` cascaded clock skew and **all `TIMING-14` / `LATCH-1` Critical Warnings**.

3. **Wall #3 — Combinational Crossbar & Controller Return Cones (`v104 → v105`):**
   - **`LPUXbar HRspPass=false` (depth = 2):** Inserted response register stages on the TileLink crossbar, breaking the long combinational response cone from peripherals/SRAM back into `rvv_core/coreAxi/readDataSkid_q`.
   - **`Csr` Direct Forwarding + `MatrixEngineController` Registered `acc_ctrl`:** Cut deep combinational decode and accumulator-control paths inside the scalar core and FSA matrix controller.

4. **Wall #4 — Cross-SLR DDR4 Return Path (`fsa_wide_dma.sv:241-325`):**
   - Inserted a **2-entry full-throughput R Skid Buffer** on each 64-bit AXI `R` return channel between `ddr4_smc` (SLR2) and FSA `LoadQueue` (SLR0/1), registering the cross-SLR return while sustaining 1 beat/cycle simultaneous push/pop (`r_skid_cnt == 1`), paired with `HAS_CACHE=1` (`arcache=4'b0011`) for 64b→512b SmartConnect upsizing and `CLOCK_DELAY_GROUP ddr4_mmcm_grp`.

### 1.2 Timing & Utilization Progression (`v103` → `v106`)

| Build | Clock (`mmcm_clkout1`) | Global WNS / WHS | Main Clock WNS | Failing Endpoints | Methodology Critical DRC | CLB LUTs | CLB FFs | BRAM36 | DSP48E2 |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v103`** (v3.2.1) | 50.000 MHz | `+0.098` / `+0.010 ns` | `+0.187 ns` | `0 / 673,697` | — | `549,716` (`46.50%`) | `265,954` (`11.25%`) | `648` (`30.00%`) | `1,177` (`17.21%`) |
| **`v104`** (ROM only) | 100.000 MHz | `-0.841` / `+0.004 ns` | `-0.841 ns` | `1,261 / 673,065` | `TIMING-14` | `535,467` (`45.29%`) | `265,197` (`11.22%`) | `744` (`34.44%`) | `1,177` (`17.21%`) |
| **`v105`** (v3.3.0-α) | 100.000 MHz | `+0.065` / `+0.010 ns` | `+0.255 ns` | `0 / 724,584` | **0 Critical** | `454,812` (`38.47%`) | `285,472` (`12.07%`) | `752` (`34.81%`) | `1,175` (`17.18%`) |
| **`v106`** (Sign-Off) | **100.000 MHz** | **`+0.072` / `+0.010 ns`** | **`+0.112 ns`** | **`0 / 735,596`** | **0 Critical** (`TIMING-14=0`, `LATCH-1=0`) | **`460,547` (`38.96%`)** | **`290,939` (`12.30%`)** | **`752` (`34.81%`)** | **`1,175` (`17.18%`)** |

*All clock domains cleanly closed on `v106` (`timing_100mhz_summary.rpt`):* `mmcm_clkout0` (300 MHz DDR4 UI, `49,457` endpoints) WNS = `+0.168 ns`; `mmcm_clkout1` (100 MHz SoC/FSA, `652,455` endpoints) WNS = `+0.112 ns` (worst path cleanly inside scalar `rvv_core` `instructionBuffer → retirement_buffer`); Inter-clock `mmcm_clkout1 → mmcm_clkout0` (`712` endpoints) WNS = `+0.072 ns`, WHS = `+0.042 ns`. Total LUT savings vs `v103`: **-89,169 LUTs (-7.54%)**.

---

## II. V3.3.0-ALPHA RTL MICROARCHITECTURE UPGRADES & HARDWARE BUG FIXES

### 2.1 Breaking the `M = 1` Decode Floor (`95 → 32 cyc/KB` Hardware Ceiling)

1. **PE 8-Bit Shadow Register & Single-Cycle Swap (`PE.scala` / `PE.sv`):** Added `regShadow` (`8-bit`) alongside active stationary `reg_0` across all 1,024 PEs with dedicated `load_shadow` and `swap_shadow` control lines. New opcodes **`GEMM_M1 (8)`**, **`LOAD_SHADOW (9)`**, and **`GEMM_M1_SWAP (10)`** allow loading weight tile `W(k+1)` into `regShadow` while computing `M = 1` dot products on `W(k)`, then swapping all 1,024 weights in 1 cycle—eliminating the 31 wasted rows of `GEMM_32` and achieving **95.1% PE utilization (`~33–34 cyc/KB`)** in Full-SoC XSIM.
2. **128B DMA Burst Coalescing & `LSQ.scala` `repeat == 0` Fix:**
   - Coalesced 4 contiguous 32B rows per channel into **128B AXI bursts (`arlen = 15`, 16×64-bit beats)**, cutting AR request overhead by **4×** (8 bursts/KB instead of 32).
   - Fixed `DMARequest` repeat handling and `LSQ.scala` `repeat == 0` underflow (`0 - 1 = 511` in `StoreQueue` and pointer stall in `LoadQueue`), enabling exact `Store C` row counts (`repeat = B`, e.g., `B = 1, 2, 4` instead of forced `repeat = 8` with 7 garbage rows).
3. **4-Bank SPAD Weight Ring & 512-Word Instruction Queue (`AXI4FSA.sv`):** Expanded `spadBanks = 4` (within the 192-row SPAD: 4 slots `SPAD[0..127]` + `A[128..191]` for `K ≤ 64`; 3 slots `SPAD[0..95]` + `A[96..191]` for `FC2 K = 96`), expanded `rawInstQueue` (`Queue512_UInt32`) to **512 raw 32-bit words**, and wired native `io_irq`.

### 2.2 Critical Silicon Bug Fix: `TlulSocket1N.scala:137` 128B SRAM Burst Beat-Drop (`v105 → v106`)

- **Symptom on `v105` @ 100 MHz:** High-speed DDR4 128B bursts passed 100% (72/72 QKV N-tiles = 1,728 tiles), whereas 128B SRAM reads (`m_arlen = 7`) through `LPUXbar` stalled `LoadQueue` indefinitely (`rlast` never arrived → semaphore never released).
- **Root-Cause Analysis:** When `fsa_sram_bridge_8x64_to_128` unpacked 128-bit SRAM beats into 2×64-bit beats, alternating `rready = 0` backpressure hit a wiring bug at **`TlulSocket1N.scala:137`** where 56 D-channel socket ports read the `fifo_d` input instead of `fifo_d.io.host.d` output, silently dropping beat 2.
- **RTL Fix (`v106`):** Corrected all 56 `fifo_d` output connections in `TlulSocket1N` (0/56 exposed ports) and added a `write_data_q` guard in `Axi2TLUL.scala:161` → **100% 8/8 hardware gate PASS** on `v106` silicon.

---

## III. FIRMWARE ARCHITECTURE & OPTIMIZATIONS (BASELINE `v106` → WAVE 1 & WAVE 2)

### 3.1 Baseline `v106` Firmware (Silicon-Verified 126/126 PASS @ 100 MHz)

- **126-Case Mission-DSL r6e Benchmark ([gpt2_mdsl_126_fpga.c](file:///data/namcv10/LPU/sw/systolic/gpt2_mdsl_126_fpga.c)):** Per-token dynamic activation quantization + FP32 residual stream + 2 KB DTCM Symmetric GELU LUT (`max_abs_err = 7.0e-5`, zero `fdiv.s`) + Batched 2-Tile Attention (`pos ≥ 32`: cut FSA launches from 144/layer → 2/layer).
- **Silicon Forensics Caught Two Firmware Bottlenecks:**
  1. `emit_ktiles` executed **23 instructions/K-tile** (`4 lw` to ITCM `.rodata` paying `LPUXbar HRspPass=false` latency + `9` ALU/modulo-branch ops) with non-prefetched `LD → SH → SWAP`.
  2. Batch `B = 16` (`1,152` FSA instructions / `3,840` words > `512`-word `rawInstQueue`) forced interleaved CPU post-processing mid-batch and ran leftover post-process before `STOP` on tail batches → caused **`Matrix Bubble = 85.8%`** (`252 cyc/K-tile` vs `~35–40 cyc/K-tile` hardware capability).

### 3.2 Wave 1 (`A1 + A2`: `0 lw` Prefetch Kernels + Fit-in-IQ Ping-Pong — Built & Verified)

- **A1 ([fsa_driver.h](file:///data/namcv10/LPU/sw/systolic/fsa_driver.h)):** Rewrote K-tile emitters into dedicated register-pinned kernels with **DMA_LD prefetch +2 K-tiles ahead**, **0 `.rodata` `lw`**, and **0 modulo-slot branches**:
  - `fsa_v330_batch_push_ntile_s4` (**4-slot unroll ×4** for `K = 24`: QKV, OutProj, FC1, LM-Head) — verified in RV32 ELF disassembly at **`12.5 inst/K-tile`** (`0 lw`, `10 sw`, `2.25 ALU`, `0.25 branch`).
  - `fsa_v330_batch_push_ntile_s3` (**3-slot `SPAD[0..95]` unroll ×3** for `FC2 K = 96`, strictly respecting the 192-row SPAD bound) — verified at **`12.67 inst/K-tile`** (`0 lw`, `10 sw`, `2.33 ALU`, `0.33 branch`).
- **A2 ([fsa_fc.h](file:///data/namcv10/LPU/sw/systolic/fsa_fc.h), [gpt2_mdsl_126_fpga.c](file:///data/namcv10/LPU/sw/systolic/gpt2_mdsl_126_fpga.c)):** Switched all 6 FC routines to **Fit-in-IQ Ping-Pong** (`FSA_V330_BATCH_K24 = 2` → `486 ≤ 512` raw words; `FSA_V330_BATCH_K96 = 1`), emitting the entire batch + `FENCE + ST_SRAM + STOP` uninterrupted *before* CPU post-processes batch `b - 1` (structurally eliminating both mid-batch IQ starvation and tail-batch stalls), plus ×4 unrolled LM-Head SRAM argmax.

### 3.3 Wave 2 (`A3`: Bit-Exact Batched Prefill `M ≤ 32` — Implemented & 0-Bit Verified)

- **Motivation:** Across the 126 Mission-DSL cases (`4,084` total steps: `2,815` prefill + `1,269` decode, avg `P = 22.34`, range `8..35`), `M = 1` prefill consumed **`51.84B / 81.84B = 63.3%`** of total cycles.
- **Implementation ([fsa_driver.h](file:///data/namcv10/LPU/sw/systolic/fsa_driver.h), [gpt2_mdsl_126_fpga.c](file:///data/namcv10/LPU/sw/systolic/gpt2_mdsl_126_fpga.c)):**
  - Added `fsa_v330_launch_gemm_m32()` (`M = 32` GEMM, 2-slot W + 2-slot A = `128/192` SPAD rows, unroll ×2, prefetch +1, K-tiled `X_q` in SRAM for 128B coalesced bursts on both DDR4 `W` and SRAM `A`, fused single-run `ST_SRAM` 4 KB).
  - Repartitioned 1 MiB SRAM with **zero overlap** (`PREF_Q_SRAM` 24 KB, `PREF_C_BUF0/1` 8 KB, `PREF_RES_SRAM` 96 KB, `PREF_XQ_SRAM` 96 KB, `SRAM_Q_TILE`/`SRAM_OT_TILE` relocated cleanly above `PREF_XQ_SRAM`, `SRAM_CACHE_BASE` 199 KB at `0x2008_5000`) plus hybrid DTCM/SRAM/DDR4 spill for `V_f` (28/32 rows on-chip) and `FC1_f` (`0` DTCM `.bss` growth).
  - Preserved **100% bit-exactness with `M = 1`** via per-row dynamic scales `scale_x[m]`, identical IEEE-754 summation order, 12-head Batched Causal FlashAttention (`fsa_attention_d64`), and **exact sequential `g_v_scale[l]` mid-prompt rescale replay** (verified **0-bit diff** across `P = 2..32` under 4 forced mid-prompt rescalings on strict host RTL emulator). Tail prompt tokens (`pos = 32..34`) and all Decode tokens run via Wave 1 `M = 1`.

---

## IV. ACHIEVEMENTS VS. REMAINING GAPS (HONEST ASSESSMENT)

### 4.1 Summary of What Has Been Achieved

| Milestone Item | Status | Verified Metric / Evidence |
| --- | :---: | --- |
| **100.000 MHz Clean Timing Closure (`v106`)** | **DONE ✓** | `0 / 735,596` setup fails (`WNS +0.072 ns` global / `+0.112 ns` main), `WHS +0.010 ns`, **0 Critical DRC**, **38.96% LUT (-89K LUTs vs `v103`)** |
| **V3.3.0-Alpha RTL + `TlulSocket1N` Fix (`v106`)** | **DONE ✓** | `GEMM_M1` / `LOAD_SHADOW` / `GEMM_M1_SWAP` (`95.1%` PE util in XSIM), 128B DDR4 + SRAM coalescing **8/8 Silicon Gate PASS** |
| **126/126 Mission-DSL r6e Silicon Accuracy** | **DONE ✓** | **126/126 PASS @ 100.000 MHz**, `FC_ST = 0`, `ATTN_MAX_ERR = 0` |
| **Baseline `v106` @ 100 MHz Silicon Throughput** | **DONE ✓** | **Decode = 4.23 tok/s** (exceeds Systolic Array `4.19 tok/s`, **1.54×–1.73×** vs 50 MHz `v103`), **E2E = 1.705 out-tok/s** (`81.84B` cyc) |
| **FW Wave 1 (`A1+A2`) & Wave 2 (`A3` Prefill)** | **CODED & HOST-VERIFIED ✓** | ELF verified `12.5 inst/K-tile` (`0 lw`); Host RTL emulator **28/28 Wave 1 PASS** + **14/14 Wave 2 PASS (0-bit diff w/ 4 forced rescalings)** |

### 4.2 What Has NOT Been Achieved Yet (Open Gaps & Next Roadmap)

1. **Wave 1 + Wave 2 Silicon Board Sign-Off Pending:** While Wave 1 (`A1+A2`) and Wave 2 (`A3` Batched Prefill `M ≤ 32`) are fully implemented and 0-bit verified on the host RTL emulator, final `126/126` and `step0_read_perf.tcl` measurements on the VCU118 board (`no_prog`) are still pending to confirm the projected **~4.9–5.3 tok/s Decode** and **~3.5–4.2+ out-tok/s E2E** (breaking the `2.00 out-tok/s` milestone).
2. **Large Gap Between Measured `M = 1` Decode (`4.23 tok/s`) and FSA Hardware Peak (`~13–14.5 tok/s`):** Even after cutting K-tile code from `23 → 12.5 inst/K-tile`, pushing `10 sw` MMIO words per K-tile from a single scalar RISC-V core across `LPUXbar HRspPass=false` still costs ~60–90+ CPU cycles/K-tile—leaving the 32×32 FSA core partially CPU-feed-limited relative to its `32 cyc/KB` shadow-weight hardware capability. Closing this gap in **v3.3.0-Beta / GA** will require a lightweight **hardware K-tile descriptor / auto-looper** (1 command per N-tile instead of 10 MMIO writes per K-tile).
3. **RVV (`zve32x`) Still Disabled (`enableRvv = false`):** Scalar CPU non-linear operations (LayerNorm, Dynamic Quant, GELU, Residual, Argmax) still consume ~3.2–4.5M cycles/token and become the Amdahl wall once FSA feeding is fully saturated. Re-enabling 128-bit RVV (using >61% spare VU9P LUTs) is deferred to **v3.3.0-GA** to push Decode toward **18–20+ tok/s**.
4. **DDR4 Spill for Batched Prefill `FC1_f` (`m = 3..31`):** Because 1 MiB SRAM holds 576 KB KV-Cache + 199 KB bias overflow + 224 KB batched working sets, 29 of 32 `FC1_f` rows spill to uncached DDR4 (`0xCA12_0000`, 348 KB), costing ~3.5B CPU cycles across 126 cases (acceptable for `~3.5–4.2 out-tok/s` E2E, optimizable in future iterations).
