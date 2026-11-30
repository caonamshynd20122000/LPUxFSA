# CPU + Systolic RTL Co-simulation: GPT-2 Linear Layers

This tutorial documents the integrated simulation that runs real RISC-V software on the
LPU CPU model while the systolic array executes as actual synthesised RTL (via
Verilator). `gpt2_linear.c` is the first real ML workload on this path.

---

## What Was Built

The co-simulation chains three independently verified components:

```
┌────────────────────────────────────────────────────────────┐
│ cosim_gpt2_sim (Verilator C++ simulation process)           │
│                                                            │
│  ┌───────────────────────────┐   TLM-2.0   ┌────────────┐ │
│  │ CoreMiniAxi_tb            │────0x30000000──▶│SystolicRTL│ │
│  │ (LPU CPU Verilator   │             │ Target     │ │
│  │  model + DTCM/ITCM/UART) │◀────irq_o────│            │ │
│  └───────────────────────────┘             └────────────┘ │
│         ▲                                        ▲        │
│   ELF binary                            VAXISystolic      │
│   (gpt2_linear.elf)                     Wrapper RTL       │
└────────────────────────────────────────────────────────────┘
```

- **CPU model**: `CoreMiniAxi_tb` — Verilated **scalar** RV32IMF LPU (no RVV vector
  core), loads ELF into ITCM/DTCM, runs until `tohost` semihosting halt.
- **Systolic RTL**: `VAXISystolicWrapper` — the exact same RTL synthesised for FPGA,
  wrapped in a TLM-2.0 target (`SystolicRTLTarget`).
- **Interconnect**: `Xbar` TLM crossbar dispatches 0x30000000–0x30001FFF to the RTL
  target; all other addresses use functional memory models.

> **Scope limitation**: `cosim_gpt2_sim` uses the scalar-only CPU model
> (`VCoreMiniHighmemAxi`).  It cannot execute RVV (`__riscv_vector`) instructions — any
> binary that includes vector kernels (`sw/opt/vector_kernels.h`) will trap on the first
> vector instruction.  Use `rvv_core_mini_highmem_axi_sim` when the workload uses RVV; in
> that simulator the systolic array is a TLM functional model (not RTL).  See
> `doc/hw_architecture.md §14` for a full comparison table.

---

## Software Flow: gpt2_linear.c

`sw/systolic/gpt2_linear.c` runs on the RISC-V CPU and exercises the systolic array
through MMIO using the bare-metal driver in `sw/systolic/systolic_driver.h`.

### MMIO Memory Map (Phase A/B/C — current register map)

The wrapper uses four separate AXI4 slave ports (one crossbar device each):

| Device | Base       | Size  | Port      | Access | Description                                      |
|--------|------------|-------|-----------|--------|--------------------------------------------------|
| systolic CTRL | `0x30000000` | 8 KB | `s_axi_*` | RW/RO | CSRs: CTRL(`0x000`), STATUS(`0x004`), WEIGHT_TILE(`0x008`) |
| weight_sram   | `0x31000000` | 64 KB | `ws_axi_*` | WO    | INT8 weight tiles; tile `t` at `BASE + t*1024`  |
| ifmap_sram    | `0x32000000` | 1 KB  | `if_axi_*` | WO    | INT8 activation tile; row `r`, col `c` at `BASE + r*32 + c` |
| output_sram   | `0x33000000` | 4 KB  | `os_axi_*` | RO    | INT32 result tile; (row `m`, col `j`) at `BASE + (m*32+j)*4` |

> **Note:** Offsets `0x400–0x7FF` (WEIGHT_BUF), `0x800–0xBFF` (INPUT_BUF), and `0xC00–0x1BFF`
> (OUTPUT_BUF) in the primary port are **deprecated** — reads return SLVERR, writes are
> ignored. All production paths use `ws_axi_*`, `if_axi_*`, `os_axi_*`.

CTRL register (`0x30000000 + 0x000`):

| Offset | Name | Access | Description |
|--------|------|--------|-------------|
| `0x000` | CTRL | RW | `[2]`=start (self-clear), `[3]`=intr_en, `[4]`=sw_reset |
| `0x004` | STATUS | RO/W1C | `[2:0]`=FSM state, `[3]`=done (W1C), `[4]`=busy |
| `0x008` | WEIGHT_TILE | RW | `[15:0]`=tile index for WeightSramFetcher (Phase A) |

### Per-Tile Sequence (systolic_driver.h — current API)

```
systolic_sw_reset()           → writes CTRL[4]=1 to 0x30000000, self-clears
systolic_set_weight_tile(t)   → writes tile index to WEIGHT_TILE (0x30000008)
systolic_load_weights(B_tile) → 256 × 4-byte writes to WEIGHT_SRAM_BASE (0x31000000)
systolic_load_inputs(A_tile)  → 256 × 4-byte writes to IFMAP_SRAM_BASE  (0x32000000)
systolic_start()              → writes CTRL[2]=1 to 0x30000000
systolic_poll_done()          → spins on STATUS[3] (0x30000004) until set, then W1C
systolic_read_results(C_tile) → 1024 × 4-byte reads from OUTPUT_SRAM_BASE (0x33000000)

// Interrupt-driven alternative (requires systolic_plic_init() at startup):
systolic_start_with_irq()     → writes CTRL[2:3]=1 (START | INTR_EN)
systolic_wait_irq()           → enables MIE, WFI, claims PLIC, W1C STATUS.done
```

**RTL cycles per 32×32 tile** (diagonal-skew dataflow):
- LOAD_WEIGHTS: 33 cycles (N+1)
- COMPUTE: 97 cycles (3N+1; one output row captured per cycle, cycles 64–95)
- DRAIN/DONE: 2 cycles
- **Total: ~132 cycles @ 1 GHz** (was 2084 with row-broadcast; 15.8× improvement)

### Tiling: systolic_fc_int8()

`systolic_fc_int8(K, N_out, A, B, C)` tiles a K×N_out fully-connected layer over a
grid of 32×32 tiles:

```
for kt in 0 .. ceil(K/32)-1:
  for nt in 0 .. ceil(N_out/32)-1:
    A_tile = A[0..31, kt*32 .. (kt+1)*32-1]   // one 32-row slice of A
    B_tile = B[kt*32 .. (kt+1)*32-1, nt*32 .. (nt+1)*32-1]
    run one tile → C_partial[0..31, nt*32..]
    C[*, nt*32..] += C_partial  // INT32 accumulate across K tiles
```

For the simulation workload (`TEST_K=128, TEST_N=128`): 4 K-tiles × 4 N-tiles = 16
tiles per layer, 16 × 132 ≈ 2,112 array cycles per layer.

### CPU Golden Reference

`cpu_fc(K, N_out, x, W, y)` runs the same matrix multiply in software on the RISC-V
CPU using scalar INT32 arithmetic. After `systolic_fc_int8()` completes, `verify()`
compares element-wise. Mismatches print a `MISMATCH` line; all-pass prints `=== LAYER PASSED ===`.

### Test Layers (gpt2_linear.c)

| Test    | K   | N   | Weight init `W[k][n]`          | Input init `x[k]`    |
|---------|-----|-----|--------------------------------|----------------------|
| W_o     | 128 | 128 | `((k*7 + n*3) % 11) - 5`      | `(k % 7) - 3`        |
| W_q     | 128 | 128 | `((k*3 + n*5) % 9) - 4`       | `(k % 5) - 2`        |
| MLP-FC1 | 128 | 128 | `((k*5 + n*2) % 13) - 6`      | `(k % 11) - 5`       |

(Sim uses K=N=128 for speed. Real GPT-2 124M: K=N=768, requiring 576 tiles/layer.)

---

## Building and Running

### Prerequisites

```bash
# Toolchain wrapper symlinks must exist
ls -la toolchain/wrappers/gcc   # should be symlink → driver.sh
# If missing:
cd toolchain/wrappers && for t in gcc g++ clang cpp ar ld nm objcopy objdump strip gcov; do
  ln -sf driver.sh $t && chmod +x $t
done && cd -
```

### Build

```bash
# Build the ELF (bare-metal RISC-V binary)
bazel build //sw/systolic:gpt2_linear

# Build the co-simulation binary
bazel build //tests/verilator_sim:cosim_gpt2_sim
```

### Run

```bash
ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_linear.elf" -not -path "*/sandbox*" | head -1)
bazel-bin/tests/verilator_sim/cosim_gpt2_sim --binary "$ELF"
```

Expected output (abridged):

```
[SRT] selftest: W[i][j]=(i+j)%7-3, A[m][k]=(m*3+k)%11-5
[SRT] selftest PASSED  C[0][0]=3 C[0][1]=-16
=== gpt2_linear: K=128 N=128 ===
Running layer W_o   ... (16 tiles)
=== LAYER PASSED ===   W_o
Running layer W_q   ... (16 tiles)
=== LAYER PASSED ===   W_q
Running layer MLP-FC1 ... (16 tiles)
=== LAYER PASSED ===   MLP-FC1
=== ALL TESTS PASSED ===
```

### Optional flags

```bash
# Instruction trace (very verbose)
cosim_gpt2_sim --binary "$ELF" --instr_trace

# Extend cycle budget (default 500M cycles)
cosim_gpt2_sim --binary "$ELF" --cycles 1000000000
```

---

## weight_loader_fc Integration Test (gpt2_linear_wl.c)

`sw/systolic/gpt2_linear_wl.c` is a companion cosim test that exercises the
double-buffered `weight_loader_fc()` API (from `weight_loader.h`) end-to-end on
the real `VAXISystolicWrapper` RTL.  It covers 8 configurations that together
fire every branch of the double-buffer loop at least once:

| Test | M  | K  | N  | tiles (m×k×n) | Branch covered                        |
|------|----|----|----|---------------|---------------------------------------|
| 1    | 1  | 32 | 32 | 1×1×1         | A — no prefetch ever                  |
| 2    | 1  | 64 | 32 | 1×2×1         | B — K-only prefetch                   |
| 3    | 1  | 32 | 64 | 1×1×2         | C — N-carry wrap                      |
| 4    | 1  | 64 | 64 | 1×2×2         | D — K-wrap + N-advance (pattern P1)   |
| 5    | 1  | 64 | 64 | 1×2×2         | D — same geometry, pattern P2         |
| 6    | 1  | 64 | 64 | 1×2×2         | D — same geometry, pattern P3         |
| 7    | 32 | 64 | 64 | 1×2×2         | E — full M-tile (no zero-padding)     |
| 8    | 33 | 64 | 64 | 2×2×2         | F — partial M-tile (row 32 zero-padded) |

Build and run:

```bash
bazel build //sw/systolic:gpt2_linear_wl //tests/verilator_sim:cosim_gpt2_sim
SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_linear_wl.elf" -not -path "*sandbox*" | head -1)
$SIM --binary "$ELF" 2>&1 | grep -E "^Test|^==="
```

Expected output:

```
Test 1 (M= 1 K=32 N=32 1x1x1 P1): PASS  (32 / 32)
Test 2 (M= 1 K=64 N=32 1x2x1 P1): PASS  (32 / 32)
Test 3 (M= 1 K=32 N=64 1x1x2 P1): PASS  (64 / 64)
Test 4 (M= 1 K=64 N=64 1x2x2 P1): PASS  (64 / 64)
Test 5 (M= 1 K=64 N=64 1x2x2 P2): PASS  (64 / 64)
Test 6 (M= 1 K=64 N=64 1x2x2 P3): PASS  (64 / 64)
Test 7 (M=32 K=64 N=64 1x2x2 P1): PASS  (2048 / 2048)
Test 8 (M=33 K=64 N=64 2x2x2 P1): PASS  (2112 / 2112)
=== ALL TESTS PASSED ===
```

> **Note:** `cosim_gpt2_sim` uses the scalar-only CPU model (no RVV).
> `weight_loader.h` uses scalar `wl__copy_words()` (not `memcpy`) to avoid
> vector instructions that would fault before the RVV unit is initialized.
> In simulation, `weight_loader_init(..., use_dma=0)` selects the scalar
> `memcpy` fallback; the DMA path activates on real hardware.

---

## Key Source Files

| File | Purpose |
|------|---------|
| `sw/systolic/systolic_driver.h` | Inline bare-metal C driver (reset, load, start, poll, read, tiled FC) |
| `sw/systolic/weight_loader.h` | Double-buffered weight loader with DMA prefetch + scalar fallback |
| `sw/systolic/gpt2_linear.c` | GPT-2 workload: 3 linear layers + CPU golden-reference verify |
| `sw/systolic/gpt2_linear_wl.c` | 8-case cosim integration test for `weight_loader_fc()` (all double-buffer branches) |
| `sw/systolic/systolic_driver_test.c` | Unit test: 32×32 matmul + 64×96 tiled FC |
| `tests/systemc/SystolicRTLTarget.h` | TLM-2.0 wrapper around `VAXISystolicWrapper` Verilated model |
| `tests/systemc/Xbar.h` | TLM crossbar; `set_systolic_rtl()` redirects 0x30000000 to RTL |
| `tests/verilator_sim/lpu/cosim_gpt2_sim.cc` | `CosimGpt2_tb`: extends `CoreMiniAxi_tb`, ticks both models in lockstep |
| `hdl/verilog/systolic/rtl/axi_systolic_wrapper.sv` | RTL being co-simulated |

---

## Compute Dataflows: Row-Broadcast vs Diagonal-Skew

### Row-by-Row Broadcast (original, ~2084 cycles/tile)

```
               col 0       col 1   ...  col 31
            ┌──────────┬──────────┬─────┬──────────┐
  t= 0..63  │ W[0][0]  │ W[0][1]  │     │ W[0][31] │  ← ALL rows broadcast A[0][i]
            │ W[1][0]  │ W[1][1]  │     │ W[1][31] │
            │   ...    │          │     │          │
            │ W[31][0] │ W[31][1] │     │W[31][31] │
            └──────────┴──────────┴─────┴──────────┘
  t=64: capture C[0][j] = Σ_i W[i][j] × A[0][i]

  t=64..127: broadcast A[1][i] to ALL rows for 64 cycles
  t=128: capture C[1][j] = Σ_i W[i][j] × A[1][i]
  ...
  32 sub-rounds × 64 cycles = 2048 compute cycles
```

**Problem:** For each output row m, hold the same A[m][*] for 2N=64 cycles waiting for
the N-deep vertical partial-sum chain to drain. Only 1/N = 3.1% of cycles produce a new
output column. The array spends 63 of every 64 cycles re-computing the same product.

---

### Diagonal-Skew Feed (optimised, ~132 cycles/tile)

```
  At compute cycle t:
    row 0  receives A[t][0]        (no delay)
    row 1  receives A[t-2][1]      (2 cycle delay)
    row 2  receives A[t-4][2]      (4 cycle delay)
    ...
    row i  receives A[t-2i][i]     (2i cycle delay; valid when 0 ≤ t-2i < N)
    row 31 receives A[t-62][31]    (62 cycle delay)
```

**Alignment proof:** A[m][i] enters PE[i][j] at cycle t = m + 2i. The PE's 2-cycle
pipeline propagates partial sum from row i−1 in exactly 2 cycles, so it arrives at
PE[i][j] with the SAME output-row index m at time m + 2i. After N rows:

```
  pe_acc_out[31][j] at t = m + 2×32 = m + 64:
    = Σ_{i=0}^{31} W[i][j] × A[m][i]  = C[m][j]  ✓
```

**Result timeline:**

```
  t= 0: row 0 ← A[0][0],  rows 1..31 ← 0  (pipeline filling)
  t= 2: row 0 ← A[2][0],  row 1 ← A[0][1], rows 2..31 ← 0
  t= 4: row 0 ← A[4][0],  row 1 ← A[2][1], row 2 ← A[0][2], ...
  ...
  t=62: row 0 ← A[31][0], row 1 ← A[29][1], ..., row 31 ← A[0][31]  (all rows busy)
  t=64: C[0][j] valid → captured to output_buf[0][j]
  t=65: C[1][j] valid → captured to output_buf[1][j]
  ...
  t=95: C[31][j] valid → captured to output_buf[31][j]
```

All 32 output rows captured in 32 consecutive cycles. Total compute: 3N+1 = 97 cycles
(vs N×2N+1 = 2049 before). **15.8× fewer RTL cycles; MAC utilisation 1.6% → 33%.**

---

## Bugs Fixed During Development

### SV Ordinal Reversal (fix commit: d6b30d5)

`arr_weight_row_data [N-1:0]` (descending) assigned from `weight_buf[i]` (ascending
`[N]`) caused SystemVerilog to reverse column indices by ordinal position:
`arr_weight_row_data[j] = weight_buf[i][N-1-j]` → all 1024 outputs exactly negated.

**Fix**: declare all three array intermediates with ascending bounds `[N]` to match the
buffer second dimension.

### AXI Handshake Deadlock (in SystolicRTLTarget)

Checking `awready` AFTER `wait()` (rather than before) caused the handshake to be
sampled one clock too late, stalling the AW channel indefinitely.

**Fix**: evaluate `awready`/`wready` in the combinational window before `wait(*clk_pos_event_)`.

---

## Known Limitations / Next Steps

| Item | Impact | File |
|------|--------|------|
| Row-broadcast: 1.6% MAC utilisation | 0.031 TOPS vs ≥1 TOPS target | `axi_systolic_wrapper.sv` |
| No INT32→INT8 requantisation | Inference chain incomplete | `systolic_driver.h` |
| DMA cannot reach systolic array | CPU must load all buffers (slow) | `CrossbarConfig.scala:123` |
| No PLIC wiring | Polling only; IRQ line unconnected | `lpu_soc.sv:141` |
| Full GPT-2 768×768 | Set `TEST_K=TEST_N=768`, dtcm=1024KB | `gpt2_linear.c`, BUILD |
