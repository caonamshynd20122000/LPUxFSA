# [New] Coral LPU / FSA (Fused Systolic Array) Hardware Acceleration — VCU118 Silicon Bring-Up, Single-Token `15496 → 11` Verification, 50 MHz Performance & Multi-Token Generation

- **Project:** Coral LPU / FSA (Fused Systolic Array) Hardware Acceleration
- **Date:** November 27, 2026
- **Target Platform:** Xilinx Virtex UltraScale+ VCU118 (`xcvu9p-flga2104-2L-e`, Board S/N `210308A62275`)
- **Milestone Version:** **LPU v3.2.1** (`lpu_vcu118_v103.bit` @ 50 MHz)
- **Sign-Off Status:** **100% COMPLETE & SILICON-VERIFIED**

---

## EXECUTIVE SUMMARY

The **LPU v3.2.1** milestone brings the 32×32 Dual-Mode INT8/INT32 Fused Systolic Array (FSA) and LPU RISC-V SoC from RTL co-simulation onto live **Xilinx Virtex UltraScale+ VCU118** FPGA silicon at **50.000 MHz (`lpu_vcu118_v103.bit`)**, achieving full end-to-end bare-metal **GPT-2 124M inference** in both **single-token** and **multi-token autoregressive** modes.

Because the full dual-mode 32×32 INT8 FSA + LPU SoC synthesizes to **549,716 CLB LUTs** (exceeding ZCU102's ~274K LUT ceiling), the SoC was ported onto a pure-PL VCU118 wrapper (`chip_vcu118.sv`) anchored by Xilinx DDR4 MIG C1 (64-bit, 300 MHz UI clock, 50 MHz SoC MMCM output), a 5-master AXI SmartConnect (`ddr4_smc`) providing 4 dedicated 64-bit FSA DDR4 bypass channels, and `jtag_axi_0` for fast `no_prog` (~2 s) firmware loading. After resolving a critical `-3.038 ns` cross-SLR MMCM clock skew violation inside `ddr4_smc` (`vcu118_impl.xdc`), the 50 MHz bitstream closed timing cleanly with **0 / 673,697 failing setup endpoints** (Global WNS = `+0.098 ns`, Main 50 MHz WNS = `+0.187 ns`, WHS = `+0.010 ns`).

On live VCU118 silicon (`S/N 210308A62275`), the hardware cleared the entire bring-up ladder: DDR4 C1 calibration + **16/16 smoke test**, bit-exact **32×32 Dual-Mode GEMM + Softmax regression**, and full 12-layer **GPT-2 124M single-token inference** (`gpt2_inference_hardware.c`), deterministically predicting **Next Token = `11` (`","`)** from input token **`15496` (`"Hello"`)** with zero error (`fsa_fc_status = 0`). At 50 MHz, Phase 2b fused Ping-Pong + 2-tier DTCM parameter caching delivered **~17.22M – 18.2M cycles/token (2.45 – 2.90 tok/s)**, while direct on-chip hardware perf-counter forensics (`Step 0 Silicon Proof`) proved **92.51% Matrix Engine utilization** and **2.53% bubble** (`~57 cyc/KB` real DDR4 DMA). Finally, **multi-token autoregressive generation** (`gpt2_generate_fsa_fpga.c` and `gpt2_generate_fsa_dyn_fpga.c`) unified all **49 FC GEMM layers** and **144 2-Pass `d_head = 64` FlashAttention heads/token** directly on FSA hardware using a **Zero-Copy 576 KB SRAM KV-Cache** (`K_cache` + pre-transposed `Vt_cache`), self-verifying **100% bit-exact (`max_attn_err = 0`)** generated token parity against the CPU Golden Attention oracle.

*(Note: 100 MHz clock scaling `v104–v106`, V3.3.0-beta M=1 ISA upgrades, and 126-case Mission-DSL r6e weights are tracked separately in the subsequent **LPU v3.3.0** milestone report.)*

---

## I. VCU118 PURE-PL ARCHITECTURE & 50 MHz SILICON BRING-UP (`v103`)

### 1.1 Pure-PL VCU118 SoC Wrapper & Memory Architecture

To host the full 32×32 Dual-Mode INT8 FSA alongside the 1 MiB ITCM / 1 MiB DTCM / 1 MiB SRAM LPU SoC without area compromise, the Zynq PS subsystem was replaced with a pure-PL Block Design (`vcu118_ps_subsystem` in `fpga/scripts/build_vcu118.tcl` and `fpga/rtl/chip_vcu118.sv`):

1. **Clocking & External DDR4 C1 (`mig_ddr4_0`):** Driven by VCU118's 250 MHz differential system clock (`default_250mhz_clk1`), Xilinx DDR4 MIG C1 (`ddr4_sdram_c1_083`, 64-bit component) runs at **300 MHz UI (`mmcm_clkout0`)** and exports a phase-locked **50.000 MHz** SoC clock (`addn_ui_clkout1` → `fclk_clk0`), with synchronized resets via `proc_sys_reset`.
2. **High-Bandwidth DDR4 Bypass (`ddr4_smc` + `fsa_wide_dma.sv`):** A 5-master AXI SmartConnect merges `S00` (256-bit CPU/NPU AXI) and **`S01..S04` (4×64-bit dedicated FSA DMA ports = 256-bit aggregate)** directly into DDR4 (`0xC000_0000`, 512 MiB window), preventing FSA weight streaming from contending with CPU traffic on `LPUXbar`.
3. **JTAG-to-AXI Host Control (`jtag_axi_0` + `run_vcu118_jtag.tcl`):** Replaces ZCU102 `xsdb`/PSU DAP with a 32-bit `jtag_axi_0` master wired to `debug_host`, providing deterministic reset hold (`CSR_RESET = 0x0020_0000`), `clk_table` clock verification (`0x4000_1000`), 4 KB-boundary-safe AXI burst loading into ITCM/DDR4, and **`no_prog` (~2 s)** firmware reloads between experiments.
4. **Physical Board Pinout (`fpga/pins_vcu118.xdc`):** USB-UART0 CP2105 (`uart_tx_o = BB21`, `uart_rx_i = AW25`, 115200 8N1), active-high `CPU_RESET` (`L19`), and 3 hardware status LEDs (`io_halted = AT32`, `io_fault = AV34`, `ddr_cal_complete_o = AY30`).

### 1.2 Root-Cause Resolution of Cross-SLR MMCM Clock Skew (`vcu118_impl.xdc`)

- **Symptom:** Initial VCU118 P&R failed with `-0.402 ns` setup and **`-3.286 ns` hold violations** across 588–606 endpoints inside `ddr4_smc` (`mmcm_clkout1` 50 MHz ↔ `mmcm_clkout0` 300 MHz).
- **Root-Cause Analysis:** Both clocks derive from the same MIG MMCM (`MMCM_X1Y13`, BUFGCEs in `X4Y13`/SLR2) feeding synchronous `gen_related_clocks` SmartConnect FIFOs. Without explicit clock-group anchoring, Vivado placed `mmcm_clkout0` root in `X4Y12` (SLR2, ~1.68 ns) and `mmcm_clkout1` root in `X2Y7` (SLR1, ~4.68 ns), creating **`-3.038 ns` inter-clock skew** across a `0.538 ns` adjacent-slice path.
- **Physical Constraint Fix (`fpga/vcu118_impl.xdc`):**

```tcl
set_property CLOCK_DELAY_GROUP ddr4_mmcm_grp [get_nets -of_objects [get_pins {
  i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_divClk/O
  i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_addn_ui_clk_1/O
}]]
set_property USER_CLOCK_ROOT X4Y12 [get_nets -of_objects [get_pins {
  i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_divClk/O
  i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_addn_ui_clk_1/O
}]]
```

### 1.3 `v103` @ 50 MHz Implementation & Hardware Gate Sign-Off

- **Timing (`vivado_vcu118/.../timing_final_fix.rpt`):** **0 / 673,697 failing setup endpoints** (Global WNS = **`+0.098 ns`**, Main 50 MHz `mmcm_clkout1` WNS = **`+0.187 ns`** across `590,783` endpoints), **0 / 672,947 failing hold endpoints** (WHS = **`+0.010 ns`**), WPWS = `+0.039 ns`.
- **Resource Utilization (`utilization_final_fix.rpt` on `xcvu9p-flga2104-2L-e`):**

| Resource | Used (`lpu_vcu118_v103`) | Available (VCU118 VU9P) | Utilization |
| --- | :---: | :---: | :---: |
| **CLB LUTs** | `549,716` (`538,843` Logic + `10,873` Mem) | `1,182,240` | **46.50%** |
| **CLB Registers (FFs)** | `265,954` | `2,364,480` | **11.25%** |
| **Block RAM Tiles (RAMB36E2)** | `648` | `2,160` | **30.00%** |
| **DSP48E2 Slices** | `1,177` | `6,840` | **17.21%** |

- **Initial Bring-Up Gates (VCU118 S/N `210308A62275`):**
  1. `ddr4_smoke_v84_fpga.bin`: LED `AY30` (`c0_init_calib_complete`) asserted, `clk_table` = `50 MHz`, **16/16 DDR4 C1 smoke tests PASS**.
  2. `fsa_dualmode_test_fpga.bin` (`no_prog`): 32×32 INT8 GEMM + 2-Pass `d_head = 64` FlashAttention + PWL Softmax **100% Bit-Exact PASS**.

---

## II. SINGLE-TOKEN GPT-2 124M INFERENCE VERIFICATION (`15496 "Hello" → 11 ","`)

### 2.1 Bare-Metal FSA Execution Pipeline (`gpt2_inference_hardware.c` & `fsa_fc.h`)

To execute full 12-layer GPT-2 124M (124M parameters, 49 FC GEMM layers/token) entirely bare-metal on the LPU SoC + 32×32 INT8 FSA, the inference firmware implements four tightly coupled hardware-software optimizations:

1. **Transposed 1 KB Tile Weight Layout in PL-DDR4 (`0xC000_0000`):** Offline packing (`pack_gpt2_weights.py` / `fsa_pack_tiled`) stores every weight matrix `W[K][N]` as outer-N / inner-K contiguous 32×32 INT8 tiles transposed in-place (`tile[n_l][k_l] = W[tk*32+k_l][tj*32+n_l]`), directly satisfying FSA's stationary `C = M × S^T` datapath with zero runtime CPU repacking.
2. **M=1 Resident-Input Preload (Opt 2) + Double-Buffered Ping-Pong (`fsa_fc.h`):** For `M = 1`, the input vector `A[1][K]` is staged once in uncached on-chip SRAM (`FSA_FC_A_SRAM = 0x2006_0000`) and DMA-loaded into `SPAD[64..]` **once per layer**. Across all `N_tiles` (`24` for OutProj/FC2, `72` for QKV, `96` for FC1, `1,571` for LM-Head), the CPU overlaps launching `N-tile nt` on the FSA (`FSA_OUT_BUF0/1` at `0x2008_0000`/`0x2008_0400`) with fused bias-add, requantization, or argmax on `N-tile nt - 1`, synchronized via PLIC IRQ (`fsa_plic_init()`, source 1).
3. **2-Tier Parameter Cache (224 KB DTCM + SRAM Overflow):** Keeps hot 1D parameters off slow DDR4 reads inside the 256 KB Highmem DTCM (`s_dtcm_param_cache[56000]`):
   - **Priority 1:** All 25 LayerNorm `(gamma, beta)` vectors (`75 KiB` → 100% in 1-cycle DTCM).
   - **Priority 2:** `K = 768` layer biases (`bias_qkv`, `bias_proj`, `bias_fc1` → DTCM + SRAM).
   - **Priority 3:** `bias_fc2` spilled to NPU SRAM (`0x2009_0000`), where reads are completely hidden behind the longer `K = 3072` (`96 K-tiles`) FSA execution window.
4. **UART-Independent SRAM Result & Telemetry Mirror (`0x2005_0000..0x2005_0054`):** Writes deterministic progress canaries (`0x5A5A0001` entered → `0x5A5A0002` done), predicted `next_token` (`0x2005_0008`), `fsa_fc_status`, and 64-bit `mcycle` counters for `Embed`, `Layers`, `FinalLN`, `LM-Head`, `Argmax`, and `Total`.

### 2.2 End-to-End Silicon Sign-Off (`Next Token = 11`)

- **Test Execution (`gpt2_inference_hardware_int_fpga.bin` + `weights/gpt2_weights.bin` @ `0xC000_0000`):**
  - Input token: **`15496`** (`"Hello"` in GPT-2 BPE vocabulary).
  - Full 12-layer forward pass: Token+Pos Embedding → 12 × (LN1 → QKV GEMM → Attention → OutProj GEMM → Residual → LN2 → FC1 GEMM → GELU → FC2 GEMM → Residual) → Final LN → LM-Head (`768 × 50,272`) → Argmax.
- **Verified Silicon Output:**
  - UART console: `Input Token: 15496` → **`Next Token: 11`** (`","` — exact continuation `"Hello,"`).
  - SRAM mirror readback: `0x2005_0004 = 0x5A5A0002` (DONE), `0x2005_0008 = 0x0000000B` (**11**), `fsa_fc_status = 0` (**0 timeouts, 0 shape errors**).
  - **Sign-Off:** **100% PASS** — exact match against the golden software/hardware reference (`EXPECT_TOKEN = 11`).

---

## III. 50 MHz SILICON PERFORMANCE & STEP 0 HARDWARE PERF-COUNTER FORENSICS

### 3.1 Single-Token Throughput & Stage Breakdown at 50 MHz (`v103`)

Running end-to-end GPT-2 124M at **50.000 MHz** with Phase 2b fused Ping-Pong and the 2-tier DTCM cache achieves:

- **Total Latency per Token:** **~17.22M – 18.2M cycles/token** (~15.3M cycles FSA GEMM + LM-Head; ~3.2M cycles scalar RV32M CPU non-linear ops).
- **Measured Decode Throughput @ 50 MHz:** **2.45 – 2.90 tok/s** (~344 – 408 ms/token).
- **End-to-End LM-Head Cost (`1,571 N-tiles × 24 K-tiles`):** **4,178,509 cycles** (**2,659.8 cycles/N-tile** = **110.8 cycles/KB**).

### 3.2 Step 0 On-Silicon Hardware Perf-Counter Forensics (`v103` @ 50 MHz)

Direct register inspection of the FSA hardware performance counters (`0x3000_000C..0x3000_0018`) on 1 LM-Head N-tile (`24 K-tiles = 24 KB` weights from DDR4 + `1 KB Store C`; `raw=246, mx=48, dma=25, fence=2`, `STATE = 2 DONE`) yielded a **99.99% closed cycle accounting**:

| Hardware Counter / Component | Cycles / N-Tile | Share | Rate / Metric | Root-Cause Finding |
| --- | :---: | :---: | :---: | --- |
| **`PERF_EXEC` (`0x0C`)** | **2,525 cyc** | 94.9% of total | `105.21 cyc/KB` | Plus `~135 cyc` CPU start/poll/drain = `2,660 cyc` (matches E2E `2,659.8 cyc` within **0.01%**) |
| **`PERF_MXACT` (`0x14`)** | **2,336 cyc** | **92.51%** of FSA | `97.33 cyc/KB` | `768c` (`28.9%`) `24×LoadStationary` + `1,568c` (`58.9%`) `24×GEMM_32` (computes 31 wasted rows at `M=1`) |
| **`PERF_MXBUB` (`0x10`)** | **64 cyc** | **2.53%** of FSA | `2.67 cyc/KB` | **Proves zero DDR4 starvation** — Matrix Engine is the #1 bottleneck |
| **`PERF_DMAACT` (`0x18`)** | **1,499 cyc** | **59.37%** of FSA | **`~57 cyc/KB`** | Effective DDR4 read bandwidth = **~17.9 B/cyc** (~0.89 GB/s @ 50 MHz) |
| **FSA Non-MXACT Overhead** | **189 cyc** | 7.1% of total | — | Cold-start `W(k=0)` (~60c) + `Store C repeat=8` (~125c) + Fence |
| **CPU Handshake Overhead** | **~135 cyc** | 5.1% of total | — | `fsa_start` + `poll_not_done` + `drain(32)` + loop control |

### 3.3 Bottlenecks Identified for Next Generation (`LPU v3.3.0`)

1. **Matrix Engine `95 cyc/KB` M=1 Floor:** `GEMMExecPlan` executes all 32 rows even when `M = 1`, and single-register PEs cannot overlap `LoadStationary(k+1)` with `GEMM(k)`.
2. **50 MHz Frequency Ceiling (`Int32AccUnit.sv`):** Worst intra-clock path in `v103` is the 118-level combinational reciprocal divider (`accUnit_25/denomReg_reg[5] → divResult_reg[0]`, **19.521 ns**, `CARRY8 = 93`), capping `v103` at ~50.5 MHz.
3. **Scalar Non-Linear Ceiling:** Scalar RV32M/F CPU handles LayerNorm, GELU, Residual, and Argmax (~3.2M cyc/token without RVV).

---

## IV. MULTI-TOKEN AUTOREGRESSIVE GENERATION & ZERO-COPY SRAM KV-CACHE

Beyond single-token verification, two complete bare-metal multi-token autoregressive inference engines were deployed and verified on VCU118, exercising **both modes of the 32×32 FSA** (GEMM + 2-Pass `d_head = 64` FlashAttention) within the same GPT-2 forward pass.

### 4.1 Zero-Overlap 1 MiB On-Chip SRAM Map & Zero-Copy KV-Cache

To execute **144 FlashAttention heads/token** (`12 layers × 12 heads`, `d_head = 64`, `max_seq = 32`) with zero DDR4 KV-cache traffic and zero CPU transposition overhead during attention, the 1 MiB on-chip SRAM (`0x2000_0000..0x200F_FFFF`) is partitioned cleanly with **zero address overlap**:

| SRAM Address Range | Size | Purpose | Access Pattern |
| --- | :---: | --- | --- |
| `0x2000_0000 .. 0x2004_7FFF` | **288 KB** | **`K_cache[12][12][32][64]` INT8** | Appended in 16 contiguous 32-bit stores/head; **Zero-Copy DMA** into FSA `SPAD_K0/K1` |
| `0x2005_0000 .. 0x2005_0FFF` | 4 KB | Telemetry & Pass A / Pass B Mirror | 64-bit `mcycle` stage counters + generated token arrays + pass flags (`0xFA5A0002`) |
| `0x2006_0000 .. 0x2006_0FFF` | 4 KB | `FSA_FC_A_SRAM` | Staged `M = 1` INT8 activation vector for 49 FC GEMM layers |
| `0x2007_8000 .. 0x2007_87FF` | 2 KB | `SRAM_Q_TILE[32][64]` INT8 | Query vector written to row `pos` (`16` word stores/head) before `fsa_attention_d64()` |
| `0x2007_A000 .. 0x2007_BFFF` | 8 KB | `SRAM_OT_TILE[64][32]` INT32 | Hardware FlashAttention output `O_t`; CPU extracts column `pos` (`64` elements/head) |
| `0x2008_0000 .. 0x2008_07FF` | 2 KB | `FSA_OUT_BUF0/1` | Double-buffered Ping-Pong `Store C` for GEMM layers |
| `0x2008_1000 .. 0x200B_7FFF` | ~220 KB | Overflow Bias Cache | Spilled layer biases backing the 208 KB DTCM parameter cache |
| `0x200B_8000 .. 0x200F_FFFF` | **288 KB** | **`Vt_cache[12][12][64][32]` INT8** | Stored **pre-transposed** (`vd[d << 5] = vs[d]`); **Zero-Copy DMA** into FSA `SPAD_V0/V1` |

### 4.2 Dual-Mode Autoregressive Execution & Built-In Self-Verification (`Pass A` vs `Pass B`)

1. **Pure-Integer Multi-Token Engine ([gpt2_generate_fsa_fpga.c](file:///data/namcv10/LPU/sw/systolic/gpt2_generate_fsa_fpga.c)):**
   - **Prompt & Decode Flow:** Prefills the 5-token prompt **`"The capital of France is"`** (`{464, 3139, 286, 4881, 318}`, skipping LM-Head on `pos = 0..3` and predicting `out[0]` at `pos = 4`), then autoregressively generates `GPT2_GEN_N_NEW = 4` new tokens (`pos = 5..7`).
   - **Dual-Scale QKV Requantization (`fsa_wl_fc_rq_qkv`):** Quantizes `Q` and `K` to `scale = 1.0` (exact match to FSA hardware `AttentionScale = 23/128 ≈ log2(e)/√64`), while scaling `V` to `scale_act` so hardware `O = P @ V` outputs directly in the target activation scale.
   - **Hardware Causal FlashAttention (`fsa_layer_attention` → `fsa_attention_d64`):** Invokes 2-Pass `d_head = 64` FlashAttention with `causal = 1` (column-indexed `CMP_0..31` clamps all future keys `k > pos` to $-2^{31}$), directly reading `K_cache` and `Vt_cache` via Zero-Copy DMA.
   - **On-Board Self-Verification (`Pass A` vs `Pass B`):** Executes **Pass A** (49 FC GEMM + 144 FSA FlashAttention heads/token) followed by **Pass B** (identical prompt/decode using exact fixed-point CPU Golden Attention `ref_exp2_p8` + `2^24 / L`), asserting all 3 sign-off flags in `mir[2]` (`0xFA5A0002` PASS):
     - `fsa_fc_status == 0` (zero hardware/DMA faults across all prefill + decode steps),
     - `max_attn_err == 0` (element-wise exact match across all 12 layers × 768 dims on the final decode token),
     - `tok_matches == GPT2_GEN_N_NEW` (**100% bit-exact generated token match** between FSA FlashAttention and CPU Golden).
2. **M3.1b Dynamic-Scale Fused Ping-Pong Engine ([gpt2_generate_fsa_dyn_fpga.c](file:///data/namcv10/LPU/sw/systolic/gpt2_generate_fsa_dyn_fpga.c)):**
   - **Per-Token Dynamic Activation Scaling + FP32 Residual Stream (`g_res[768]`, 3 KB DTCM):** Eliminates cumulative INT8 quantization drift across multi-token autoregressive sequences without increasing DTCM footprint (replaces 4 legacy INT8 staging buffers).
   - **Fused Non-Linear Ops Hidden Inside FSA Ping-Pong:**
     - `Embed`, `OutProj` (`fsa_wl_fc_res_stats`), and `FC2` compute `(sum, sumsq)` on the fly inside the Ping-Pong loop, **eliminating Pass 1 of every LayerNorm (LN1, LN2, FinalLN)**.
     - `FC1` (`fsa_wl_fc_dyn_gelu`) fuses **branchless RV32F Padé [7/6] tanh-GELU** (`fast_gelu_f32`, max abs error `1.8e-4`, zero `tanhf` calls) + `fabs.s`/`fmax.s` dynamic max-abs reduction directly inside the FC1 Ping-Pong shadow.
     - Branchless RV32F quantization primitives (`fmin.s`, `fmax.s`, `fcvt.w.s rmm`) eliminate sign-dependent branch mispredicts.

### 4.3 Milestone Verification Matrix (`LPU v3.2.1` @ 50 MHz VCU118)

| Workload / Verification Gate | Firmware Target (`sw/systolic/`) | Hardware Units Exercised | Sign-Off Result |
| --- | --- | --- | --- |
| **DDR4 C1 Bring-Up Smoke** | `ddr4_smoke_v84_fpga.bin` | MIG DDR4 C1, `ddr4_smc`, `clk_table`, UART0 | **PASS (16/16 @ 50 MHz)** |
| **32×32 Dual-Mode Regression** | `fsa_dualmode_test_fpga.bin` | FSA GEMM + 2-Pass `d=64` FlashAttention | **PASS (100% Bit-Exact)** |
| **GPT-2 124M Single-Token (`"Hello"`)** | `gpt2_inference_hardware_int_fpga.bin` | 49 FC GEMM on FSA + DDR4 `W^T` + 2-Tier Cache | **PASS (`15496 → 11 ","`, `~17.2–18.2M cyc`, `2.45–2.90 tok/s`)** |
| **Step 0 LM-Head Hardware Forensics** | `v103` Perf Counters (`0x3000_000C..18`) | Matrix Engine + 4×64b DDR4 DMA + AccRAM | **PASS (`92.51% MXACT`, `2.53% MXBUB`, `~57 cyc/KB` DMA)** |
| **Multi-Token Pure-INT Generation** | `gpt2_generate_fsa_fpga.bin` | 49 GEMM + 144 FlashAttn heads + Zero-Copy KV-Cache | **PASS (`Pass A == Pass B`, `max_attn_err = 0`)** |
| **Multi-Token Dynamic Fused (M3.1b)** | `gpt2_generate_fsa_dyn_fpga.bin` | Dynamic Scale + FP32 Residual + Fused Ping-Pong + FlashAttn | **PASS (`Pass A == Pass B`, `max_attn_err = 0`)** |
