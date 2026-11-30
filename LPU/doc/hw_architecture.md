# LPU v2 — Hardware Architecture Review

> **Scope:** This document describes the hardware as *actually implemented* in this
> repository.  It is a design-review artifact for engineers continuing implementation,
> not a marketing overview.  All module names, signal names, parameter values, and
> address ranges are taken directly from the source files.
>
> Last updated to match commit on: 2026-06-18 (`31db136c` — M1 throughput + Google upstream sync merged).
>
> ⚠️ **Partial staleness — read before trusting §1/§2/§10:** §1 block diagram and §10 still describe the
> **chip_nexus** board (80 MHz, DDR4 @ `0x80000000`). The current **primary FPGA target is ZCU102**
> (xczu9eg, 100 MHz, **PL-DDR4 via Xilinx MIG @ `0xC0000000`** holding the GPT-2 weights). **On-chip SRAM
> is 1 MB**, not 4 MB — it was reduced to fit xczu9eg BRAM (some prose/diagram still show 4 MB). The
> systolic CSR sub-map below now includes the **R1 read-out requant (`0x030/0x034`)**, the **R6
> weight-stream engine (`0x010–0x020`)**, **NUM_KTILES (`0x028`)**, and the **ACCUMULATE/AUTO_SEQ** CTRL
> bits. The TLUL→AXI4 bridge is the **8-state burst-aggregating** version (M1). Recent: the Google
> upstream sync (FlashAttention kernel, TlulToSram skid-buffer refactor, Bazel 8.6.0) is in `main`.
> §4–§8 (core / RVV / TLUL crossbar / memory) remain accurate.

---

## Table of Contents

1. [Block Diagram](#1-block-diagram)
2. [Memory Map](#2-memory-map)
3. [Layered Structure](#3-layered-structure)
4. [Scalar Core (SCore)](#4-scalar-core-score)
5. [Vector Unit (rvv_backend)](#5-vector-unit-rvv_backend)
6. [TLUL Crossbar](#6-tlul-crossbar)
7. [Systolic Array Integration](#7-systolic-array-integration)
8. [Memory Subsystem](#8-memory-subsystem)
9. [Peripherals](#9-peripherals)
10. [FPGA Platform (chip_nexus)](#10-fpga-platform-chip_nexus)
11. [Reset Architecture](#11-reset-architecture)
12. [Clock Domains](#12-clock-domains)
13. [Known Issues and Gaps](#13-known-issues-and-gaps)
14. [Simulation Variants](#14-simulation-variants)

---

## 1. Block Diagram

```
╔══════════════════════════════════════════════════════════════════════════════════════╗
║  chip_nexus.sv  (Xilinx UltraScale+ FPGA)                                          ║
║                                                                                      ║
║  ┌──────────────────────────┐   DDR4 PHY                                            ║
║  │ MMCME2_ADV (PLL)         │   ┌──────────────────────────────────────────────┐   ║
║  │  100 MHz in (diff)       │   │ ddr_system_bd_ddr4_0_0 (Xilinx MIG)         │   ║
║  │  main  →  80 MHz  ───────┼───┤ AXI4-ctrl  (32-bit)   ← 0x70000000  4 KB   │   ║
║  │  spim  → 100 MHz         │   │ AXI4-data  (256-bit)  ← 0x80000000–0xFFFFFFFF│  ║
║  │  48MHz →  48 MHz         │   └──────────────────────────────────────────────┘   ║
║  │  aon   →   0.25 MHz      │                                                       ║
║  └────────────┬─────────────┘                                                       ║
║               │ clk_main (80 MHz)   rst_no (sync, active-low)                      ║
║               ▼                                                                      ║
║  ┌─────────────────────────────────────────────────────────────────────────────┐    ║
║  │  lpu_soc                                                               │    ║
║  │                                                                             │    ║
║  │  ┌──────────────────────────────────────────────────────────────────────┐  │    ║
║  │  │  LPUChiselSubsystem  (Chisel-generated SystemVerilog)           │  │    ║
║  │  │                                                                      │  │    ║
║  │  │  ┌──────────────────────────────────────────────────────────────┐   │  │    ║
║  │  │  │  RV32IMF Scalar Core  (SCore)                                │   │  │    ║
║  │  │  │                                                              │   │  │    ║
║  │  │  │  Fetch (256-bit / 8-instr wide) ──── L0 ICache 1 KB         │   │  │    ║
║  │  │  │       │                                                      │   │  │    ║
║  │  │  │  DispatchV2  (4-wide in-order)                               │   │  │    ║
║  │  │  │       │ 4 lanes                                              │   │  │    ║
║  │  │  │  ┌────┴──────────────────────────────────────────┐           │   │  │    ║
║  │  │  │  │ ALU×4   BRU×4   MLU   DVU   LSU (256-bit bus) │           │   │  │    ║
║  │  │  │  └────┬──────────────────────────────────────────┘           │   │  │    ║
║  │  │  │       │                                                      │   │  │    ║
║  │  │  │  RetirementBuffer (depth=8, out-of-order retire)             │   │  │    ║
║  │  │  │  Regfile (RV32, 32×32-bit)    FloatCore (FPU, RV32F)        │   │  │    ║
║  │  │  │  CSR    DebugModule                                          │   │  │    ║
║  │  │  │       │ RvvCoreShim  (inst[4]  rs[8]  rd[4]  frs[4])        │   │  │    ║
║  │  │  └───────┼──────────────────────────────────────────────────────┘   │  │    ║
║  │  │          │  rvv2lsu[2] / lsu2rvv[2]                                 │  │    ║
║  │  │          ▼                                                           │  │    ║
║  │  │  ┌────────────────────────────────────────────────────────────┐      │  │    ║
║  │  │  │  rvv_backend.sv  (Zve32x, VLEN=128)                       │      │  │    ║
║  │  │  │  CQ → Legal → DE1/DE2 → UopQ(16) → Dispatch               │      │  │    ║
║  │  │  │  RS → ALU×2  MUL×2  DIV×1  LSU×2  [FMA]                  │      │  │    ║
║  │  │  │  VRF(v0–v31, 32 regs × 128-bit)  ROB(8)  Retire(4 uop/cy)│      │  │    ║
║  │  │  └────────────────────────────────────────────────────────────┘      │  │    ║
║  │  │                                                                      │  │    ║
║  │  │  ┌───────────────────────────────────────────────────────────────┐   │  │    ║
║  │  │  │  TLUL Crossbar  (5 hosts × 20 devices)                       │   │  │    ║
║  │  │  │                                                               │   │  │    ║
║  │  │  │  HOSTS:                                                       │   │  │    ║
║  │  │  │  [H0] lpu_core   128-bit ─┐                              │   │  │    ║
║  │  │  │  [H1] SPI2TLUL        128-bit ─┤  TlulSocketMN               │   │  │    ║
║  │  │  │  [H2] DMA engine      128-bit ─┤  (Chisel-generated)         │   │  │    ║
║  │  │  │  [H3] ispyocto_m1      64-bit ─┤  (isp_axi_clk domain)       │   │  │    ║
║  │  │  │  [H4] ispyocto_m2      64-bit ─┘  (isp_axi_clk domain)       │   │  │    ║
║  │  │  │                                                               │   │  │    ║
║  │  │  │  DEVICES:                                                     │   │  │    ║
║  │  │  │  [D0]  ITCM         0x00000000   8 KB  128b  ◄─ H0,H1,H2    │   │  │    ║
║  │  │  │  [D1]  DTCM         0x00010000  32 KB  128b  ◄─ H0,H1,H2    │   │  │    ║
║  │  │  │  [D2]  Core CSR     0x00030000   4 KB  128b  ◄─ H0           │   │  │    ║
║  │  │  │  [D3]  ROM          0x10000000   8 KB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D4]  SRAM         0x20000000   4 MB   32b  ◄─ H0,H1,H2    │   │  │    ║
║  │  │  │  [D5]  systolic ★   0x30000000   8 KB   32b  ◄─ H0,H2       │   │  │    ║
║  │  │  │  [D6]  weight_sram  0x31000000  64 KB   32b  ◄─ H0,H2       │   │  │    ║
║  │  │  │  [D7]  ifmap_sram   0x32000000   1 KB   32b  ◄─ H0,H2       │   │  │    ║
║  │  │  │  [D8]  output_sram  0x33000000   4 KB   32b  ◄─ H0,H2       │   │  │    ║
║  │  │  │  [D9]  UART0        0x40000000   4 KB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D10] UART1        0x40010000   4 KB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D11] SPI master   0x40020000   4 KB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D12] GPIO         0x40030000   4 KB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D13] I2C master   0x40040000   4 KB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D14] DMA ctrl     0x40050000   4 KB   32b  ◄─ H0           │   │  │    ║
║  │  │  │  [D15] SPI flash    0x40070000   4 KB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D16] CLINT        0x02000000  64 KB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D17] PLIC         0x0C000000  64 MB   32b  ◄─ H0,H2        │   │  │    ║
║  │  │  │  [D18] ispyocto_ctrl 0x50000000  1 MB   32b  ◄─ H0,H2,H3,H4  │   │  │    ║
║  │  │  │  [D19] DDR ctrl     0x70000000   4 KB   32b  ◄─ H0,H1,H2 ──┐ │   │  │    ║
║  │  │  │  [D20] DDR mem      0x80000000   2 GB  128b  ◄─ H0,H1,H2 ──┤ │   │  │    ║
║  │  │  └──────────────────────────────┬──────────────  TlulFifoAsync─┘ │   │  │    ║
║  │  │                    tl_systolic  │                                 │   │  │    ║
║  │  └─────────────────────────────────┼───────────────────────────────-─┘   │  │    ║
║  │                                    │                                      │  │    ║
║  │   ┌────────────────────────────────┘                                      │  │    ║
║  │   ▼                                                                       │  │    ║
║  │  ┌─────────────────────┐  s_axi_*  (AW/W/B/AR/R  32-bit)               │  │    ║
║  │  │ TlulToAxi4Bridge D5 ├─────────────────────────────────────────┐      │  │    ║
║  │  │  burst FSM (M1)     │                                         ▼      │  │    ║
║  │  │  (8 states)         │       ┌─────────────────────────────────────────┐│ │    ║
║  │  └─────────────────────┘       │  AXISystolicWrapper  0x30000000         ││ │    ║
║  │  ┌─────────────────────┐       │  ┌──────────────┐  ┌──────────────┐    ││ │    ║
║  │  │ TlulToAxi4Bridge D6 ├ws_axi►│  │Systolic      │  │Systolic      │    ││ │    ║
║  │  │  WeightSramFetcher  │       │  │Controller    │  │Array32x32    │    ││ │    ║
║  │  │  0x31000000  64 KB  │       │  │FSM 5-state   │  │32×32 PE grid │    ││ │    ║
║  │  └─────────────────────┘       │  │LOAD(33 cy)   │  │INT8×INT8→    │    ││ │    ║
║  │  ┌─────────────────────┐       │  │COMPUTE(97cy) │  │INT32 MAC     │    ││ │    ║
║  │  │ TlulToAxi4Bridge D7 ├if_axi►│  │DRAIN+DONE(2) │  │2-stage pipe  │    ││ │    ║
║  │  │  IfmapSramFeeder    │       │  └──────────────┘  └──────────────┘    ││ │    ║
║  │  │  0x32000000   1 KB  │       │  WeightSramFetcher  64 KB BRAM (WO)    ││ │    ║
║  │  └─────────────────────┘       │  IfmapSramFeeder     1 KB BRAM (WO)    ││ │    ║
║  │  ┌─────────────────────┐       │  OutputSramDrainer   4 KB BRAM (RO)    ││ │    ║
║  │  │ TlulToAxi4Bridge D8 │◄os_axi│  irq_o ────────────────────────────────►│ │    ║
║  │  │  OutputSramDrainer  │       └─────────────────────────────────────────┘│ │    ║
║  │  │  0x33000000   4 KB  │                                                  │  │    ║
║  │  └─────────────────────┘                                                  │  │    ║
║  │                                                                            │  │    ║
║  │  ┌──────────┐ ┌──────────┐ ┌──────────────┐ ┌──────────────────────────┐ │  │    ║
║  │  │ ROM 8 KB │ │ SRAM 4MB │ │  UART0/1     │ │  i2c_master_top          │ │  │    ║
║  │  │ boot ROM │ │ Depth=1M │ │  (OpenTitan) │ │  0x40040000              │ │  │    ║
║  │  │ 0x100000 │ │ 0x200000 │ │  TLUL slave  │ │  scl/sda open-drain      │ │  │    ║
║  │  └──────────┘ └──────────┘ └──────────────┘ └──────────────────────────┘ │  │    ║
║  │                                                       systolic_irq_o ─────┘  │    ║
║  └─────────────────────────────────────────────────────────────────────────────┘    ║
║                                                                                      ║
║  JTAG: dmi_jtag (IDCODE=0x04f5484d) ──► io_dm_req/rsp ──► DebugModule in Core      ║
║  systolic_irq_o ──► ext_intrs[0] ──► PLIC source 1 ──► core irq (`77002e8`)         ║
╚══════════════════════════════════════════════════════════════════════════════════════╝
```

---

## 2. Memory Map

| Address Range | Size | Device | Bus Width | Clock Domain | Notes |
|---|---|---|---|---|---|
| `0x00000000–0x00001FFF` | 8 KB | ITCM | 128-bit | main | Single-cycle; instructions + data |
| `0x00010000–0x00017FFF` | 32 KB | DTCM | 128-bit | main | Single-cycle; data |
| `0x00030000–0x00030FFF` | 4 KB | Core CSR/periph | 128-bit | main | Internal CSR space |
| `0x10000000–0x10001FFF` | 8 KB | ROM | 32-bit | main | Boot address; `MemInitFile` parameter |
| `0x20000000–0x200FFFFF` | **1 MB** | SRAM | 32-bit | main | `Sram` macro, single-ported. **Reduced from 4 MB to fit xczu9eg BRAM** (`CrossbarConfig.scala` range `0x100000`); buffers placed above 1 MB hit unmapped space and hang DMA/CPU writes. |
| `0x30000000–0x30001FFF` | 8 KB | Systolic CTRL | 32-bit | main | Via `TlulToAxi4Bridge` → `AXISystolicWrapper` (s_axi_*) |
| `0x31000000–0x3100FFFF` | 64 KB | Weight SRAM | 32-bit | main | Via `TlulToAxi4Bridge` → `WeightSramFetcher` (ws_axi_*) |
| `0x32000000–0x320003FF` | 1 KB | Ifmap SRAM | 32-bit | main | Via `TlulToAxi4Bridge` → `IfmapSramFeeder` (if_axi_*) |
| `0x33000000–0x33000FFF` | 4 KB | Output SRAM | 32-bit | main | Via `TlulToAxi4Bridge` → `OutputSramDrainer` (os_axi_*, read-only) |
| `0x40000000–0x40000FFF` | 4 KB | UART0 | 32-bit | main | OpenTitan UART |
| `0x40010000–0x40010FFF` | 4 KB | UART1 | 32-bit | main | OpenTitan UART |
| `0x40020000–0x40020FFF` | 4 KB | SPI master | 32-bit | main | `spim_*` pins |
| `0x40030000–0x40030FFF` | 4 KB | GPIO | 32-bit | main | 8-bit output + enable + input |
| `0x40040000–0x40040FFF` | 4 KB | I2C master | 32-bit | main | `scl/sda` open-drain |
| `0x40050000–0x40050FFF` | 4 KB | DMA ctrl | 32-bit | main | DMA channel registers |
| `0x40070000–0x40070FFF` | 4 KB | SPI flash | 32-bit | main | `spim_flash_*` pins |
| `0x02000000–0x0200FFFF` | 64 KB | CLINT | 32-bit | main | Core-local interruptor (mtimecmp, msip) |
| `0x0C000000–0x0FFFFFFF` | 64 MB | PLIC | 32-bit | main | Platform-level interrupt controller (31 sources) |
| `0x50000000–0x500FFFFF` | 1 MB | ispyocto_ctrl | 32-bit | isp_axi_clk | ISP camera subsystem registers |
| `0x70000000–0x70000FFF` | 4 KB | DDR4 ctrl | 32-bit | ddr | MIG control registers; async CDC |
| `0x80000000–0xFFFFFFFF` | 2 GB | DDR4 mem | 256-bit | ddr | Xilinx DDR4 MIG; async CDC |

**Systolic sub-map** — primary port `s_axi_*` at `0x30000000`:

Offsets and bit fields below are taken directly from the `OFFSET_*` localparams in `axi_systolic_wrapper.sv`.

| Offset | Register | Access | Notes |
|---|---|---|---|
| `0x000` | CTRL — `[2]`=start, `[3]`=intr_en, `[4]`=sw_reset, `[5]`=accumulate, `[6]`=auto_seq | RW | `[5]` (R3) and `[6]` (R4) are level-held until the next CTRL write |
| `0x004` | STATUS — `[2:0]`=state, `[3]`=done (W1C), `[4]`=busy | RO/W1C | |
| `0x008` | WEIGHT_TILE — `[15:0]`=tile index for WeightSramFetcher | RW | Phase A |
| `0x010` | STR_SRC — DDR4 source byte address | **WO** | R6 weight-stream engine (DDR4→WEIGHT_SRAM) |
| `0x014` | STR_DST — WEIGHT_SRAM destination byte offset | **WO** | R6 |
| `0x018` | STR_LEN — length in bytes (multiple of 512) | **WO** | R6 |
| `0x01C` | STR_CTRL — `[0]`=start pulse | **WO** | R6 — write-only; reading wedges the bus |
| `0x020` | STR_STATUS — `[0]`=busy, `[1]`=done, `[2]`=err | RO | R6 |
| `0x028` | NUM_KTILES — `[KT_W-1:0]` K-tile count for auto-sequence | RW | R4 |
| `0x030` | REQUANT_MULT — Q0.31 multiplier | **WO** | R1 read-out requant; reading wedges the bus |
| `0x034` | REQUANT_CFG — `[0]`=enable, `[13:8]`=signed shift | **WO** | R1; default disabled (byte-identical INT32 read-out) |
| `0x400–0x1BFF` | *(deprecated WEIGHT/INPUT/OUTPUT_BUF — replaced by Phase A/B/C SRAM ports)* | — | reads/writes ignored or SLVERR |

> ⚠️ **`0x01C`, `0x030`, and `0x034` are write-only.** Reading them over the JTAG debug host wedges the DAP (`0x30000021`), requiring a hardware reset. The read mux in `axi_systolic_wrapper.sv` only decodes CTRL/STATUS/WEIGHT_TILE/STR_SRC/STR_DST/STR_LEN/STR_STATUS/NUM_KTILES.

**SRAM ports** — separate crossbar devices, each with its own AXI4 slave:

| Device | Base address | Size | Port | Access | Contents |
|---|---|---|---|---|---|
| weight_sram | `0x31000000` | 64 KB | `ws_axi_*` | WO | 64 INT8 weight tiles (32×32×64); tile `t`, row `r`, col `c` at `BASE + t*1024 + r*32 + c` |
| ifmap_sram | `0x32000000` | 1 KB | `if_axi_*` | WO | One INT8 activation tile (32×32); row `r`, col `c` at `BASE + r*32 + c` |
| output_sram | `0x33000000` | 4 KB | `os_axi_*` | RO | One INT32 result tile (32×32); row `m`, col `j` at `BASE + (m*32 + j)*4` |

---

## 3. Layered Structure

```
chip_nexus.sv                    FPGA wrapper: PLL, DDR4 MIG, JTAG, STARTUPE3
  └─ lpu_soc.sv             SoC top: bus wiring, external RTL peripherals
       ├─ LPUChiselSubsystem  Chisel → SV: CPU + fabric + TCMs + DMA + SPI/GPIO
       │    ├─ SCore              RV32IMF scalar pipeline (4-wide dispatch, OoO retire)
       │    ├─ rvv_backend.sv     Zve32x vector engine (VLEN=128, hand-written SV)
       │    └─ TLUL Crossbar      TlulSocketMN (Chisel-generated, 5H×20D)
       ├─ TlulToAxi4Bridge        Hand-written SV: TLUL → AXI4 burst-aggregating bridge (M1)
       ├─ AXISystolicWrapper      32×32 INT8 systolic array with AXI4 slave
       ├─ uart × 2               OpenTitan UART (TLUL slave)
       ├─ i2c_master_top          I2C master (TLUL slave)
       ├─ prim_rom_adv            ROM via tlul_adapter_sram
       └─ Sram                   4 MB SRAM via tlul_adapter_sram
```

Everything inside `LPUChiselSubsystem` is **regenerated from Chisel** when
`CrossbarConfig.scala` or any `hdl/chisel/src/` source changes.  The outer
`lpu_soc.sv` is hand-written and must be updated manually when the Chisel
subsystem's port list changes.

---

## 4. Scalar Core (SCore)

**Source:** `hdl/chisel/src/lpu/scalar/SCore.scala`
**Generated module:** embedded inside `LPUChiselSubsystem`

### Pipeline stages

```
Fetch (256-bit, 8 instructions/cycle, L0 ICache 1 KB)
  │
DispatchV2 (4-wide in-order dispatch)
  │
  ├─ ALU×4   (one per dispatch lane)
  ├─ BRU×4   (branch resolution, one per lane)
  ├─ MLU     (multiplier)
  ├─ DVU     (divider)
  ├─ LSU     (load/store, 256-bit bus)
  ├─ FloatCore (FPU, RV32F)
  └─ RvvCore (issues to rvv_backend via RvvCoreShim)
  │
RetirementBuffer (depth=8, out-of-order retire)
```

### Key parameters (`Parameters.scala`)

| Parameter | Value | Note |
|---|---|---|
| `programCounterBits` | 32 | RV32 |
| `instructionLanes` | 4 | 4-wide decode/dispatch |
| `fetchDataBits` | 256 | 8-instruction fetch bus |
| `lsuDataBits` | 256 | LSU data path width |
| `rvvVlen` | 128 | Vector register width |
| `retirementBufferSize` | 8 | ROB depth |
| `fetchCacheBytes` | 1024 | L0 ICache size |
| `l1islots / l1iassoc` | 256 / 4 | L1 ICache (when enabled) |
| `itcmSizeKBytes` | 8 (default) | Configurable per binary |
| `dtcmSizeKBytes` | 32 (default) | Configurable per binary |

### What is missing

- **No L1 data cache** in the default FPGA SoC path.  `L1DCache.scala` exists in
  Chisel but is not instantiated — all data accesses beyond ITCM/DTCM are uncached
  TLUL transactions.
- **No hardware prefetcher.**
- SRAM (4 MB, 32-bit port) creates a width mismatch with the 256-bit LSU bus;
  the crossbar down-converts via `TlulSocket`.

---

## 5. Vector Unit (rvv_backend)

**Source:** `hdl/verilog/rvv/design/rvv_backend.sv`
**Chisel shim:** `hdl/chisel/src/lpu/rvv/RvvCore.scala` → `RvvCoreShim`

### Interface to scalar core

The RVV unit is **tightly coupled** to the scalar core through `RvvCoreShim`:

| Signal bundle | Direction | Width | Purpose |
|---|---|---|---|
| `inst[4]` | Core → RVV | 4× instruction | 4-wide vector instruction dispatch |
| `rs[8]` | Core → RVV | 8× 32-bit | Scalar register reads (2 per lane) |
| `rd[4]` | RVV → Core | 4× 32-bit | Scalar register writebacks |
| `frs[4]` | Core → RVV | 4× 32-bit | Float register reads |
| `rvv2lsu[2]` / `lsu2rvv[2]` | Bidirectional | 2 channels | Vector memory requests to scalar LSU |
| `configState` | RVV → Core | vtype fields | Current `vtype` CSR state |
| `async_rd` / `async_frd` | RVV → Core | — | Async scalar/float reg writeback |

The RVV backend **shares the scalar register file** — scalar operands arrive via
`rs[]` and results write back via `rd[]`.  The VRF (32 × 128-bit) is internal to
`rvv_backend`.

### Internal pipeline (`rvv_backend_define.svh`)

```
Command Queue (CQ, depth=8)
  → Legal CQ
  → Decode stage 1 / 2 (DE1, DE2)
  → Uop Queue (UQ, depth=16)
  → Dispatch (2 uops/cycle)
  → Reservation Stations
      ├─ ALU RS  → ALU×2
      ├─ MUL RS  → MUL×2
      ├─ DIV RS  → DIV×1
      ├─ LSU RS  → LSU×2  ──► scalar LSU (rvv2lsu)
      └─ [FMA RS → FMA (when float enabled)]
  → ROB (depth=8)
  → Retire (4 uops/cycle)
```

### Key parameters

| Parameter | Value |
|---|---|
| `VLEN` | 128 bits (selectable: 128/256/512/1024 via `VLEN_128` define) |
| `XLEN` / `FLEN` | 32 |
| `ISSUE_LANE` | 4 (matches scalar `instructionLanes`) |
| `NUM_VRF` | 32 vector registers (v0–v31) |
| `NUM_ALU` / `NUM_MUL` / `NUM_DIV` / `NUM_LSU` | 2 / 2 / 1 / 2 |
| `UQ_DEPTH` / `CQ_DEPTH` / `ROB_DEPTH` | 16 / 8 / 8 |

### Limitations

- VLEN=128 is small: a single INT8 vector instruction processes 16 elements.
- The 2 vector LSU ports share the same uncached DTCM/SRAM path as the scalar LSU.
- **No direct path from RVV to the systolic array** — all systolic control must be
  scalar MMIO stores.

---

## 6. TLUL Crossbar

**Source:** `hdl/chisel/src/soc/CrossbarConfig.scala` (defines the topology);
generated into `LPUChiselSubsystem`.

### Hosts (masters)

| ID | Name | Bus width | Can access |
|---|---|---|---|
| H0 | `lpu_core` | 128-bit | All 18 devices |
| H1 | `SPI2TLUL` | 128-bit | ITCM, DTCM, SRAM, DDR ctrl, DDR mem |
| H2 | `DMA engine` | 128-bit | All except Core CSR (D2); includes D5/D6/D7/D8 (systolic SRAM devices) |

### Device connection matrix — notable restrictions

- **Core CSR (D2) is H0-only.**  No DMA access to internal CSRs.
- **Systolic CTRL (D5), weight_sram (D6), ifmap_sram (D7), output_sram (D8)** are all accessible by both H0 (CPU) and H2 (DMA).  The DMA can prefetch weight tiles into WeightSramFetcher and read results from OutputSramDrainer without CPU involvement (`use_dma=2` mode in `weight_loader.h`).
- SPI2TLUL (H1) cannot access systolic devices — JTAG/SPI loading of weight data must go via CPU or DMA.
- DDR devices (D13, D14) cross into the `ddr` clock domain via `TlulFifoAsync`
  inside the crossbar.

### Bus width adaptation

The core, ITCM, and DTCM all use 128-bit TLUL.  Peripheral devices (UART, SRAM,
systolic, etc.) use 32-bit TLUL.  The crossbar inserts `TlulSocket` width
converters at the 128→32 boundary on each device port.

---

## 7. Systolic Array Integration

### Connection path

Four separate crossbar device ports feed four AXI4 slave ports on `AXISystolicWrapper`:

```
CPU/DMA store → TLUL crossbar D5 (tl_systolic_*,   32-bit) → TlulToAxi4Bridge → s_axi_*  → CTRL/STATUS/WEIGHT_TILE CSRs   (0x30000000)
CPU/DMA store → TLUL crossbar D6 (tl_weight_sram_*, 32-bit) → TlulToAxi4Bridge → ws_axi_* → WeightSramFetcher 64 KB BRAM  (0x31000000)
CPU/DMA store → TLUL crossbar D7 (tl_ifmap_sram_*,  32-bit) → TlulToAxi4Bridge → if_axi_* → IfmapSramFeeder   1 KB BRAM   (0x32000000)
CPU/DMA load  → TLUL crossbar D8 (tl_output_sram_*, 32-bit) → TlulToAxi4Bridge → os_axi_* → OutputSramDrainer 4 KB BRAM   (0x33000000)
```

All four `TlulToAxi4Bridge` instances are 8-state burst-aggregating FSMs (M1):
- FSM states: `S_IDLE → S_D_ACK ↔ S_BURST_AW → S_BURST_W → S_WR_RESP` / `S_RD_ADDR → S_RD_DATA → S_RD_ACK`
- Buffers up to `BURST_DEPTH` consecutive TLUL writes (default 256); flushes on buffer full, address gap, incoming read, or 1-cycle idle.
- Posted-write D-ACK: CPU receives AccessAck immediately when write is buffered (before AXI burst completes).
- Reduces write overhead from ~1280 cycles/tile (256 single-beat writes) to ~776 cycles/tile (1.65×).
- BURST_DEPTH per instance: s_axi=16 (CSR writes), ws_axi=64, if_axi=64, os_axi (read-only, arlen=0).

### AXI4 slave port summary

| Port | Direction | Base | Size | Purpose |
|---|---|---|---|---|
| `s_axi_*` | R/W | `0x30000000` | 8 KB | CTRL, STATUS, WEIGHT_TILE CSRs; deprecated WEIGHT/INPUT/OUTPUT_BUF ranges |
| `ws_axi_*` | W only | `0x31000000` | 64 KB | WeightSramFetcher — INT8 weight tile store; 64 tiles of 32×32 bytes |
| `if_axi_*` | W only | `0x32000000` | 1 KB | IfmapSramFeeder — INT8 activation tile store; one 32×32 tile |
| `os_axi_*` | R only | `0x33000000` | 4 KB | OutputSramDrainer — INT32 result tile read; one 32×32 tile (valid after STATUS.done) |

### Compute latency (N=32)

| Phase | Cycles | Description |
|---|---|---|
| `ST_LOAD_WEIGHTS` | 33 | N+1: one weight row per cycle plus 1 settle cycle |
| `ST_COMPUTE` | 97 | 3N+1: diagonal-skew feed; row i receives A[t−2i][i]; C[0..31] captured at t=64..95 |
| `ST_DRAIN + ST_DONE` | 2 | Done assertion |
| **Total** | **132** | Per 32×32×32 tile (32,768 useful MACs; **15.8× faster** than original 2084-cycle row-broadcast) |

### Throughput

| Clock | Sustained TOPS | MAC utilisation |
|---|---|---|
| 80 MHz (FPGA default) | 0.040 | 33% |
| 500 MHz | 0.249 | 33% |
| **1 GHz** | **0.497** | **33%** |
| 2 GHz | 0.994 | 33% |

Diagonal-skew dataflow (commit `da0b66d`) feeds each PE row a different
activation element, aligning all 32 rows to the same output row m simultaneously.
MAC utilisation = N³ / (N² × 3N) = 1/3 ≈ 33% (up from 1.6% with row-broadcast).

### Inner-loop enhancements (R1, R3, R4, R6)

Four register-controlled features were added to the wrapper and drainer to cut the
per-tile **firmware** overhead that dominated multi-tile FC. All are off/neutral by
default, so the base 132-cycle single-tile path above is unchanged; the controlling
registers are in the §2 systolic CSR sub-map.

- **R6 — weight-stream engine** (`STR_*` CSRs `0x010–0x020`). A dedicated **256-bit
  AXI read master** on the wrapper (`str_ar*` / `str_r*`, `STR_AXI_DATA_W=256`) DMAs a
  contiguous weight region from PL-DDR4 (`0xC0000000`) straight into
  `WeightSramFetcher` at 32 B/cycle, replacing the per-1 KB-tile CPU/DMA store loop
  (`fillA` went from ~72 % of the inner loop to ~5 %). `str_busy` arbitrates the shared
  DDR4 read bus via `ddr4_axi_mux`.
- **R4 — K-tile auto-sequence** (`NUM_KTILES` `0x028`, CTRL `[6]`=auto_seq). On one
  `start`, the controller walks `NUM_KTILES` weight tiles back-to-back and advances the
  tile index itself, instead of one CSR-write + start per K-tile.
- **R3 — drainer K-tile accumulate** (CTRL `[5]`=accumulate). `OutputSramDrainer` does
  a pipelined read-modify-write so each K-tile's partial adds into the running
  per-(row,col) sum already in the output SRAM — the array reduces over K in place
  rather than the CPU summing partials (killed the `acc`/`compC` ~64 % inner-loop cost).
- **R1 — read-out requant** (`REQUANT_MULT` `0x030`, `REQUANT_CFG` `0x034`). An optional
  INT32→INT8 gemmlowp requant (`acc<<shift` → SRDHM ×`rq_mult` → rounding-shift → INT8
  clamp) folded into the AXI read-out path, so firmware skips its scalar requant pass.
  CSR-gated and **default off** (read-out is byte-identical INT32 when disabled).
  HW-validated on bitstream `v101`: +12.8 % tok/s, output tokens bit-identical.

> These are the recent systolic-array changes. The driver-side wiring lives in
> `weight_loader.h` behind `WL_WEIGHT_STREAM_ENGINE` (R6), `WL_ARRAY_ACCUMULATE` (R3),
> `WL_AUTO_SEQUENCE` (R4), and `WL_HW_REQUANT` (R1) build flags.

### Interrupt path

```
AXISystolicWrapper.irq_o
  → lpu_soc.systolic_irq_o
  → io_external_ports_ext_intrs[0]  (lpu_soc.sv — commit 77002e8)
  → LPUChiselSubsystem.io.ext_intrs[0]
  → PLIC.io.srcs[0]  (source 1 in PLIC numbering; source 0 = reserved)
  → PLIC.io.irq → rvv_core.io.irq (external interrupt to RV32 M-mode)
```

**PLIC is now wired** (commit `77002e8`).  Use `systolic_plic_init()` once at startup,
then replace `systolic_poll_done()` with `systolic_wait_irq()` for WFI-based completion.
PLIC base: `0x0C000000`; systolic source 1 priority register at `0x0C000004`.

---

## 8. Memory Subsystem

### Access latency summary

| Memory | Latency | Width | Access path |
|---|---|---|---|
| ITCM (8 KB) | 1 cycle | 128-bit | Direct from core ibus/dbus via TCM arbiter |
| DTCM (32 KB) | 1 cycle | 128-bit | Direct from core dbus via TCM arbiter |
| ROM (8 KB) | ~3 cycles | 32-bit | TLUL → `tlul_adapter_sram` → `prim_rom_adv` |
| SRAM (4 MB) | ~3 cycles | 32-bit | TLUL → `tlul_adapter_sram` → `Sram` macro |
| DDR4 (2 GB) | ~100 cycles | 256-bit | TLUL → async CDC → MIG AXI4 |

### TCM arbitration

Each TCM (`TCM128`) has 3 access ports (`tcmPortCount=3`):
1. Core instruction bus (ibus)
2. Core data bus (dbus)
3. AXI slave (for SPI2TLUL / DMA loading via `Axi2TLUL`)

Arbitration is handled by `FabricArbiter` (Chisel-generated).  The core takes
priority; DMA/SPI loading can cause stalls.

### Key gap: no data cache

`L1DCache.scala` exists in the Chisel source but is not instantiated in the default
FPGA SoC emission.  Every load/store beyond ITCM/DTCM pays the full TLUL
crossbar latency.  For inference workloads that stream weights from SRAM, this
means every 4-byte weight fetch is a separate ~3-cycle bus transaction.

---

## 9. Peripherals

All peripherals are TLUL devices.  Instances outside `LPUChiselSubsystem`
are wired directly in `lpu_soc.sv`:

| Instance | Module | Address | Physical pins |
|---|---|---|---|
| `i_uart0` | `uart` (OpenTitan) | `0x40000000` | `uart_sideband_i/o[0]` |
| `i_uart1` | `uart` (OpenTitan) | `0x40010000` | `uart_sideband_i/o[1]` |
| `i_i2c_master` | `i2c_master_top` | `0x40040000` | `scl_i/o/en_o`, `sda_i/o/en_o` |
| `i_rom_adapter + i_rom` | `tlul_adapter_sram` + `prim_rom_adv` | `0x10000000` | — |
| `i_sram_adapter + i_sram` | `tlul_adapter_sram` + `Sram` | `0x20000000` | — |
| `i_tlul_axi4_bridge + i_systolic` | `TlulToAxi4Bridge` + `AXISystolicWrapper` | `0x30000000` | `systolic_irq_o` |

Inside `LPUChiselSubsystem` (Chisel-generated, not directly wired in SoC top):

| Module | Address | Physical pins |
|---|---|---|
| `SPI2TLUL` (slave, H1) | — | `spi_clk_i`, `spi_csb_i`, `spi_mosi_i`, `spi_miso_o` |
| `SpiMaster` | `0x40020000` | `spim_sclk_o`, `spim_csb_o`, `spim_mosi/miso` |
| `SpiMaster` (flash) | `0x40070000` | `spim_flash_*` (6 signals) |
| `GPIO` | `0x40030000` | `gpio_o[7:0]`, `gpio_en_o[7:0]`, `gpio_i[7:0]` |
| `DmaEngine` | `0x40050000` | internal crossbar H2 |

---

## 10. FPGA Platform (chip_nexus)

**File:** `fpga/rtl/chip_nexus.sv`
**Target:** Xilinx UltraScale+ (Nexus board)
**Boot address:** `0x10000000` (ROM), hardwired in `chip_nexus.sv`

### Clock generation (MMCME2_ADV)

| Output | Frequency | Divisor | Consumer |
|---|---|---|---|
| `clk_main_o` | 80 MHz (default) | 1200 / `ClockFrequencyMhz` | All TLUL / core logic |
| `clk_spim_o` | 100 MHz | 12 | SPI master, flash SPI |
| `clk_48MHz_o` | 48 MHz | 25 | (available; routing TBD) |
| `clk_aon_o` | 0.25 MHz | 40+120 | Always-on logic |

Input: 100 MHz differential pair (`clk_p_i / clk_n_i`).
VCO: 1200 MHz (CLKFBOUT_MULT_F=12).

### DDR4

Xilinx MIG IP (`ddr_system_bd_ddr4_0_0`).  Two AXI4 ports:
- Control: 32-bit AXI4, mapped to `0x70000000`
- Data: 256-bit AXI4, mapped to `0x80000000–0xFFFFFFFF`
Physical: 72-bit DDR4 bus (`c0_ddr4_dq[71:0]`), 17-bit address, 1866 MHz.

### JTAG debug

`dmi_jtag` instance with IDCODE `0x04f5484d`.  Connects to `DebugModule` inside
`CoreAxi` via `io_dm_req_*` / `io_dm_rsp_*` on `lpu_soc`.  Supports
standard RISC-V debug (halt, single-step, memory access).

### Reset gating

```
rst_ni_chip (board pin)
  │
  ├─ PLL locked   ─┐
  ├─ STARTUPE3 eos─┴─► AND → mig_sys_rst (active-low)
  │
  └─► clkgen_wrapper → rst_no (synchronized to clk_main)
                          └─► lpu_soc.rst_ni
```

The SoC does not release from reset until the PLL is locked **and** the FPGA
configuration End-of-Startup sequence is complete.

---

## 11. Reset Architecture

| Domain | Signal polarity | Style | Source |
|---|---|---|---|
| FPGA board | Active-low async | Async | Board button / JTAG |
| After PLL | Active-low sync | Synchronous to `clk_main` | `clkgen_wrapper.rst_no` |
| `lpu_soc` | Active-low | — | `rst_ni` input |
| `LPUChiselSubsystem` | Active-low (`AsyncReset`) | — | `io_rst_ni` |
| Scalar core (`CoreAxi`) | Active-low | Synchronized via `RstSync` BB | `rstn_i → rstn_o` |
| `rvv_backend` | Active-low | Synchronous | `rst_n` |
| `AXISystolicWrapper` | **Active-high** | Synchronous | `rst = ~rst_ni` (inverted at `.rst(~rst_ni)`) |
| DDR4 domain | Active-low | DDR4 UI clock domain | `~c0_ddr4_ui_clk_sync_rst` |

The systolic array reset polarity inversion (active-high per LPU coding standard,
driven from active-low SoC reset) is handled at the instantiation site and is correct.

---

## 12. Clock Domains

| Domain | Frequency | Source | CDC mechanism |
|---|---|---|---|
| `main` | 80 MHz | MMCME2 CLKOUT0 | — (primary domain) |
| `ddr` | ~300 MHz | MIG `c0_ddr4_ui_clk` | `TlulFifoAsync` in crossbar (D13, D14) |
| `spim` | 100 MHz | MMCME2 CLKOUT2 | SPI masters only |
| `48MHz` | 48 MHz | MMCME2 CLKOUT1 | Unused / TBD |
| `aon` | 0.25 MHz | MMCME2 CLKOUT4/6 | Always-on gated clock |

All active SoC logic (core, systolic, peripherals) runs in the `main` domain.
The only implemented CDC path is `main ↔ ddr` via `TlulFifoAsync`.

**Clock gating:** `CoreAxi` gates `clk_o` during WFI:
```
clk_gate_enable = irq || (!csr.clock_gate && !core.wfi) || dm.haltreq(0)
```
This cuts dynamic power when the core is idle waiting for the systolic IRQ —
and since `systolic_irq_o` is now wired to PLIC source 1 (commit `77002e8`),
using `systolic_wait_irq()` (WFI) allows the clock gate to fire during the
132-cycle compute phase, saving dynamic power on real FPGA.

---

## 13. Known Issues and Gaps

| # | Issue | Impact | Fix | Effort |
|---|---|---|---|---|
| 1 | ~~**Low systolic MAC utilisation (1.6%)**~~ **RESOLVED** (commit `da0b66d`) | Now 0.497 TOPS @ 1 GHz, 33% utilisation; ≥1 TOPS at ≥2 GHz | Diagonal-skew dataflow implemented in `axi_systolic_wrapper.sv` | ✅ Done |
| 2 | ~~**DMA cannot access systolic array**~~ **RESOLVED** (commit `4c23919`) | DMA can now prefetch weights/ifmap and read output via D6/D7/D8; `use_dma=2` in `weight_loader.h` enables full DMA pipeline | `output_sram`, `weight_sram`, `ifmap_sram` added to DMA connections in `CrossbarConfig.scala` | ✅ Done |
| 3 | ~~**output_buf FF array (32,768 FFs)**~~ **RESOLVED** (commit `4c23919`) | OutputSramDrainer replaces flip-flop array with inferred BRAM | `output_sram_drainer.sv` added; saves 32,768 FFs for N=32 | ✅ Done |
| 4 | ~~**No PLIC; IRQ unconnected**~~ **RESOLVED** (commit `77002e8`) | `systolic_irq_o` → `ext_intrs[0]` → PLIC source 1 → core irq; `systolic_plic_init()` + `systolic_wait_irq()` + `weight_loader_enable_irq()` added | `lpu_soc.sv`, `systolic_driver.h`, `weight_loader.h` | ✅ Done |
| 5 | ~~**TLUL bridge: no burst aggregation**~~ **RESOLVED** (M1) | Up to 256 TLUL writes coalesced into 1 AXI4 INCR burst (awlen=N-1); 6 cocotb tests + E2E matmul PASS | `tlul_to_axi4_bridge.sv` rewritten with 8-state FSM, BURST_DEPTH=256 parameter | ✅ Done |
| 6 | **No L1 data cache** | Every SRAM/DDR access is an uncached TLUL transaction; weight streaming is slow | Enable `L1DCache` in Chisel emission (`Parameters.scala`) | Medium |
| 7 | **RVV VLEN=128** | Only 16× INT8 per vector instruction | Increase to VLEN=512 in `Parameters.scala`; verify array sizing in `rvv_backend_define.svh` | Medium |
| 8 | ~~**No online requantisation**~~ **RESOLVED** (`7b6c3e4`; HW R1 on `v101`) | Software: `systolic_dequant_results()`/`systolic_requant_results()` in `systolic_driver.h`. **Hardware (R1):** `OutputSramDrainer` folds INT32→INT8 requant into the read-out path (CSR `0x030/0x034`, default off) | `systolic_driver.h`, `output_sram_drainer.sv` | ✅ Done |
| 9 | **TLUL bridge discards `a_user` integrity bits** | Undetected data corruption on secure-boot builds | Add `prim_secded_hamming_39_32_enc` on D-channel response in `tlul_to_axi4_bridge.sv` | Low |
| 10 | ~~**Cocotb testbench stale (pre-Phase A)**~~ **RESOLVED** (commit `7b6c3e4`) | `tb_systolic_cocotb.py` rewritten for Phase A/B/C register map; `manual` tag removed from CI | `hdl/verilog/systolic/sim/tb_systolic_cocotb.py` | ✅ Done |

---

## 14. Simulation Variants

Three Verilator-based simulator binaries are available under `tests/verilator_sim/`.
They differ in which units are simulated as **RTL** vs **TLM functional models**.

| Binary | CPU RTL model | Vector (RVV) | Systolic array | When to use |
|--------|---------------|--------------|----------------|-------------|
| `core_mini_highmem_axi_sim` | `VCoreMiniHighmemAxi` — scalar RV32IMF, HIGHMEM | None | TLM model | Scalar bare-metal ELFs; systolic driver development without RVV |
| `rvv_core_mini_highmem_axi_sim` | `VRvvCoreMiniHighmemAxi` — scalar + **RVV Chisel RTL**, HIGHMEM | **RTL** (Chisel-generated `rvv_backend`) | TLM model | Any binary using `__riscv_vector` intrinsics: `vk_test.elf`, `vector_kernels.h` golden comparison, RVV unit testing |
| `cosim_gpt2_sim` | `VCoreMiniHighmemAxi` — scalar RV32IMF, HIGHMEM | None (no RVV) | **RTL** (`VAXISystolicWrapper` + **`DmaEngine`** Verilated, cycle-accurate) | Systolic array RTL correctness and timing; `gpt2_linear` / `gpt2_linear_wl` / `dma_sram_test` |

### Systolic TLM vs RTL model

`Xbar.h` always instantiates a functional software TLM model for the systolic array at
`0x30000000`.  `cosim_gpt2_sim` calls `xbar().set_systolic_rtl(&srt_)` before simulation
starts, which redirects those accesses to the Verilated `VAXISystolicWrapper` RTL.  It
also calls `xbar().set_dma_rtl(&drt_)` to redirect DMA CSR accesses at `0x40050000` to
the Verilated `DmaEngine` RTL (`DmaRTLTarget`), and binds `drt_.initiator_socket_` back to
`xbar().dma_socket()` so DMA data transfers reach main SRAM and the systolic SRAMs.
The other two simulators leave the TLM model in place — MMIO writes reach functional registers
and the result appears immediately without RTL simulation.  This means:

- **Systolic correctness (timing, FSM, dataflow)** — only verifiable with `cosim_gpt2_sim`.
- **DMA engine correctness (descriptor fetch, poll, data transfer)** — only verifiable with `cosim_gpt2_sim`.
- **RVV instruction correctness** — only verifiable with `rvv_core_mini_highmem_axi_sim`.

### Known gap: no combined RVV + systolic RTL simulator

`gpt2_linear.elf` exercises both units: three 128×128 INT8 FC layers (systolic) followed by
the `run_vk_test()` section (RVV vector kernels).  No single binary currently runs both as
RTL simultaneously.  As a workaround:

| What to verify | Simulator to use | What is RTL | What is TLM |
|---|---|---|---|
| Systolic FC correctness (matmul) | `cosim_gpt2_sim` | `VAXISystolicWrapper` | CPU scalar, no RVV |
| Vector kernel correctness (LayerNorm, GELU, Softmax, ResAdd) | `rvv_core_mini_highmem_axi_sim` | `VRvvCoreMiniHighmemAxi` (CPU + RVV) | Systolic functional model |

To close this gap, a new target `rvv_cosim_gpt2_sim` would need to extend
`CosimGpt2_tb` with `VRvvCoreMiniHighmemAxi` instead of `VCoreMiniHighmemAxi`.

---

<!-- AUTO-GENERATED: ports -->
## 15. Interfaces and Ports

Port tables derived from `hdl/verilog/systolic/rtl/` source files.
Last verified: 2026-06-18 (now includes the R1/R3/R4/R6 wrapper + drainer additions; prior baseline `77002e8`). `N=ARRAY_SIZE=32`, `AXI_DATA_W=32`, `AXI_ADDR_W=32`, `AXI_ID_W=4`.

### PE (`rtl/pe.sv`)

| Port | Dir | Width | Description |
|------|-----|-------|-------------|
| `clk` | in | 1 | System clock |
| `rst` | in | 1 | Synchronous active-high reset |
| `data_in` | in | 8 (DW) | INT8 activation input (from west or row feed) |
| `weight_in` | in | 8 (DW) | INT8 weight input (from north; loaded during LOAD_WEIGHTS) |
| `acc_in` | in | 32 (AW) | INT32 partial sum input (from north PE in column) |
| `data_out` | out | 8 (DW) | INT8 activation passthrough (to east) |
| `weight_out` | out | 8 (DW) | INT8 weight passthrough (to south) |
| `acc_out` | out | 32 (AW) | INT32 partial sum output (to south PE) |

### SystolicArray32x32 (`rtl/systolic_array_32x32.sv`)

| Port | Dir | Width | Description |
|------|-----|-------|-------------|
| `clk` | in | 1 | System clock |
| `rst` | in | 1 | Synchronous active-high reset |
| `load_weight_row` | in | N (32) | One-hot: asserts bit i to load row i weight registers from `weight_row_data` |
| `weight_row_data` | in | 8×N | INT8 weight data for row currently being loaded |
| `row_data_in` | in | 8×N | INT8 per-row activation input (diagonal-skew applied by wrapper) |
| `results` | out | 32×N | INT32 accumulated outputs; row i output captured at k_ctr=2N+i (cycles 64–95) |

### SystolicController (`rtl/systolic_controller.sv`)

| Port | Dir | Width | Description |
|------|-----|-------|-------------|
| `clk` | in | 1 | System clock |
| `rst` | in | 1 | Synchronous active-high reset |
| `start` | in | 1 | Pulse to begin LOAD_WEIGHTS phase |
| `state_out` | out | 3 | Current FSM state (see STATUS register encoding) |
| `done` | out | 1 | Asserted for 2 cycles (DRAIN + DONE) when results valid |

FSM cycle budget: LOAD_WEIGHTS=33, COMPUTE=97, DRAIN+DONE=2, **Total=132**.

### AXISystolicWrapper (`rtl/axi_systolic_wrapper.sv`) — top level

Parameters: `N=32`, `AXI_ADDR_W=32`, `AXI_DATA_W=32`, `AXI_ID_W=4`, `BASE_ADDR=0x30000000`. R6 weight-stream master: `STR_AXI_DATA_W=256`, `STR_AXI_ADDR_W=32`, `STR_AXI_ID_W=4`.

**Clock/Reset:**

| Port | Dir | Width | Description |
|------|-----|-------|-------------|
| `clk` | in | 1 | System clock |
| `rst` | in | 1 | Synchronous active-high reset (active-high) |

**Primary AXI4 slave `s_axi_*` — CTRL/STATUS/WEIGHT_TILE CSRs (0x30000000):**

| Port | Dir | Width | Description |
|------|-----|-------|-------------|
| `s_axi_awvalid/awready` | in/out | 1 | AW channel handshake |
| `s_axi_awaddr` | in | 32 | Write address |
| `s_axi_awid/awlen/awsize/awburst` | in | 4/8/3/2 | AXI4 burst fields (single-beat only) |
| `s_axi_wvalid/wready` | in/out | 1 | W channel handshake |
| `s_axi_wdata/wstrb/wlast` | in | 32/4/1 | Write data |
| `s_axi_bvalid/bready` | out/in | 1 | B channel handshake |
| `s_axi_bid/bresp` | out | 4/2 | Write response |
| `s_axi_arvalid/arready` | in/out | 1 | AR channel handshake |
| `s_axi_araddr/arid/arlen/arsize/arburst` | in | 32/4/8/3/2 | Read address/burst |
| `s_axi_rvalid/rready` | out/in | 1 | R channel handshake |
| `s_axi_rdata/rid/rlast/rresp` | out | 32/4/1/2 | Read data |

**Weight SRAM AXI4 slave `ws_axi_*` — WeightSramFetcher (0x31000000, WO):**
Same AXI4 signal set as `s_axi_*` with `ws_axi_` prefix. Write-only slave; reads return SLVERR.

**Ifmap SRAM AXI4 slave `if_axi_*` — IfmapSramFeeder (0x32000000, WO):**
Same AXI4 signal set as `s_axi_*` with `if_axi_` prefix. Write-only slave.

**Output SRAM AXI4 slave `os_axi_*` — OutputSramDrainer (0x33000000, RO):**
Same AXI4 signal set as `s_axi_*` with `os_axi_` prefix. Read-only slave; writes return SLVERR.

**R6 weight-stream AXI4 read master `str_*` — fills WeightSramFetcher from DDR4 (256-bit, read-only):**

| Port | Dir | Width | Description |
|------|-----|-------|-------------|
| `str_arid/araddr/arlen/arsize/arburst` | out | 4/32/8/3/2 | AR channel — reads a weight region from PL-DDR4 (`0xC0000000`) |
| `str_arvalid/arready` | out/in | 1 | AR handshake |
| `str_rdata` | in | 256 (`STR_AXI_DATA_W`) | Read data → WeightSramFetcher write port (32 B/cycle) |
| `str_rresp/rlast/rvalid/rready` | out 1, rest in | 2/1/1/1 | R channel |
| `str_busy` | out | 1 | Read-bus owner select for `ddr4_axi_mux` (arbitrates the shared DDR4 read bus) |

**Interrupt:**

| Port | Dir | Width | Description |
|------|-----|-------|-------------|
| `irq_o` | out | 1 | Level-high done interrupt; asserted when `CTRL.intr_en && STATUS.done`; wired to `ext_intrs[0]` → PLIC source 1 in `lpu_soc.sv` |

### TlulToAxi4Bridge (`rtl/tlul_to_axi4_bridge.sv`)

One instance per crossbar device port (D5–D8). **8-state burst-aggregating FSM (M1)** — buffers up to `BURST_DEPTH` consecutive TLUL writes into one AXI4 INCR burst; see §7.

| Port group | Dir | Description |
|------------|-----|-------------|
| `tl_a_*` | in | TLUL A-channel (request from crossbar) |
| `tl_d_*` | out | TLUL D-channel (response to crossbar) |
| `m_axi_aw/w/b/ar/r_*` | out/in | AXI4 master port to `AXISystolicWrapper` slave |

<!-- END AUTO-GENERATED -->

## 16. File Reference

| File | Role |
|---|---|
| `fpga/rtl/chip_nexus.sv` | FPGA top: PLL, DDR4 MIG, JTAG, reset gating |
| `fpga/rtl/chip_verilator.sv` | Verilator sim wrapper |
| `fpga/rtl/lpu_soc.sv` | SoC top: bus wiring, external RTL peripherals |
| `hdl/chisel/src/soc/CrossbarConfig.scala` | Crossbar topology: hosts, devices, address map |
| `hdl/chisel/src/lpu/scalar/SCore.scala` | Scalar pipeline |
| `hdl/chisel/src/lpu/rvv/RvvCore.scala` | Chisel shim wrapping `rvv_backend.sv` |
| `hdl/chisel/src/lpu/Core.scala` | Core top; `CoreAxi` / `CoreTlul` variants |
| `hdl/verilog/rvv/design/rvv_backend.sv` | RVV vector engine (hand-written SV) |
| `hdl/verilog/rvv/inc/rvv_backend_define.svh` | RVV parameters |
| `hdl/verilog/systolic/rtl/systolic_pkg.sv` | Systolic shared parameters + FSM enum; `WEIGHT_SRAM_BASE`, `IFMAP_SRAM_BASE`, `OUTPUT_SRAM_BASE` |
| `hdl/verilog/systolic/rtl/pe.sv` | Processing element: 2-stage INT8 MAC pipeline |
| `hdl/verilog/systolic/rtl/systolic_array_32x32.sv` | 32×32 PE grid |
| `hdl/verilog/systolic/rtl/systolic_controller.sv` | FSM: IDLE→LOAD(33)→COMPUTE(97)→DRAIN→DONE |
| `hdl/verilog/systolic/rtl/weight_sram_fetcher.sv` | Phase A: 64 KB BRAM weight tile store; AXI4 write slave (`ws_axi_*`) + synchronous read port to controller |
| `hdl/verilog/systolic/rtl/ifmap_sram_feeder.sv` | Phase B: 1 KB BRAM activation tile store; AXI4 write slave (`if_axi_*`) + diagonal-skew read port |
| `hdl/verilog/systolic/rtl/output_sram_drainer.sv` | Phase C: 4 KB BRAM result tile; parallel-write drain port from array + AXI4 read-only slave (`os_axi_*`); **R3** K-tile accumulate (read-modify-write), **R1** optional INT32→INT8 read-out requant |
| `hdl/verilog/systolic/rtl/axi_systolic_wrapper.sv` | Top-level AXI4 wrapper: 4 slave ports (s/ws/if/os_axi_*), k_ctr, diagonal-skew control, WEIGHT_TILE CSR, interrupt; **R6** 256-bit DDR4 weight-stream read master (`str_*`), **R4** auto-sequence (`NUM_KTILES`), **R1** requant CSRs |
| `hdl/verilog/systolic/rtl/tlul_to_axi4_bridge.sv` | TLUL→AXI4 **8-state burst-aggregating** bridge (M1); one instance per device port |
| `hdl/verilog/systolic/INTEGRATION.md` | Systolic-specific integration details and timing |
| `sw/systolic/systolic_driver.h` | Bare-metal C driver (header-only) |
| `sw/systolic/systolic_driver_test.c` | Integration test: 32×32 matmul + 64×96 FC |
| `sw/systolic/weight_loader.h` | Double-buffered weight loader: DMA prefetch + scalar fallback |
| `sw/systolic/weight_loader_test.c` | Integration test for `weight_loader_fc()`: M=1 and M=32 tiled FC |
| `sw/systolic/gpt2_linear_wl.c` | 8-case cosim integration test (all double-buffer branches) on real RTL |
| `sw/systolic/dma_sram_test.c` | DMA engine end-to-end cosim test: 1×1 tile + 2×2 tiled K-accumulation; all buffers in main SRAM; PASS on `cosim_gpt2_sim` |
| `sw/systolic/quantize.h` | INT8 symmetric quantization utilities |
| `sw/systolic/quantize_weights.py` | Python script: `.npy` → INT8 packed binary blobs |
| `sw/systolic/BUILD` | Bazel targets for driver library and test binaries |
