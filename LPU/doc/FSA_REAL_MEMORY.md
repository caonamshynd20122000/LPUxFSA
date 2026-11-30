# FSA 8x8 on real memory

The four DMA channels of `AXI4FSA` used to end in a mock responder inside `lpu_soc.sv` that returned a counter pattern and dropped writes.
They now reach SRAM and PL-DDR4 through a real path.
This note records the design, what was verified, and what was found on the way.

## Status

| Item                                              | State                                                        |
|---------------------------------------------------|--------------------------------------------------------------|
| Adapter + arbiter RTL                             | done, unit regression passes                                 |
| Whole-SoC simulation (real Chisel crossbar)       | 15/15 pass: 1-16 K tiles, DDR4 wait states 0 / 4 / 12        |
| C driver `fsa_driver.h`                           | instruction stream identical to the simulated one (1, 2, 5)  |
| Tcl library + xsdb script                         | library tested with tclsh, stream identical to the C driver  |
| Bitstream v102 (100 MHz)                          | synth OK; timing fails (WNS -5.9 ns), build abandoned        |
| Bitstream v103 (50 MHz)                           | build running, result pending                                |
| Run on the ZCU102 board                           | NOT done (no board was attached to the build machine)        |

## Data path

```text
AXI4FSA  4 x AXI4 (64-bit, no id/size/burst, no B)
   |
fsa_axi_adapter      single-beat 32-bit AXI4, unique id per request, IRQ gate
   |
axi4_arb2            shares the port with the PS debug window (PS = default owner)
   |
Chisel debug_host    Axi2TLUL -> crossbar (TlulWidthBridge 32 -> 128)
   |
   +--> SRAM   0x2000_0000   (on-chip, 1 MB)
   +--> DDR4   0xC000_0000   tlul128_to_axi4_256bit_bridge -> ddr4_axi_mux -> MIG
   +--> FSA config 0x3000_0000
```

No Chisel change and no regenerated Verilog are needed: `debug_host` already reaches SRAM, DDR4 and the FSA config port.
Throughput is limited by the 32-bit port (see "Limits").

## Findings

| Finding                                                                                                   | Consequence                                                                                       |
|-----------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------|
| FSA state register is at `0x30000008`; `0x30000004` is write-only (start) and reads back 0                | `fsa_driver.h` read the state at `+0x004`: any polling loop saw 0 forever. Fixed                  |
| `Axi2TLUL` gives every beat of an AXI burst the same TL-UL `source`                                       | `TlulWidthBridge` keeps the data lane per source, so a DDR4 read burst returned the last word four times |
| TL-UL sources are shared by reads and writes                                                              | reads use ids 2-9, writes ids 10-15, never the same id for both                                   |
| DONE / raw irq can rise before the store DMA has been acknowledged (the FSA never sees a write response)  | the adapter gates the irq that reaches the PLIC; state polling needs the sentinel check below     |
| With `DMA + FENCE(stop,dma)` already queued when START is written, FENCE can pass before the DMA is active | write START first, then stream the instructions (the verified recipe)                             |
| `debug_host` has no route to the PLIC                                                                     | the PS cannot read PLIC pending; poll the state register and the result sentinel instead          |
| The simulation needed `--relax` plus `SYNTHESIS`/`XSIM` defines for the library sources                    | `fpga/sim/run_soc_fsa_mem_test.sh` carries the flags; the repo's `i2c_master.sv` is stubbed for xsim |

## Timing of the full FSA (found while building v102)

v101 only contained a hollowed-out FSA: the mock responder left `aw_bits_addr`, `aw_bits_len` and `w_bits_data` unconnected, so synthesis removed everything that only feeds the store data (accumulator, accumulation RAM, most of the array).
v101 uses 88,788 CLB LUTs (32 %); v102, with the data path observable, uses 212,765 (78 %).
This is the first time the whole FSA 8x8 is built on this device.

| Build                | Endpoints | Worst setup slack at 100 MHz                  |
|----------------------|-----------|-----------------------------------------------|
| v101 (FSA pruned)    | 209,297   | -0.104 ns after routing                       |
| v102 after `opt`     | 271,809   | -9.486 ns (estimated nets)                    |
| v102 after placement | -         | -5.947 ns                                     |

The failing paths start at `fsa/mxControl/fsm_list_0/accumTimer` and end in the accumulator (`scale_*_mantissa`) and in `accRAM_sram` write data: 87-88 logic levels, all inside the FSA.
None of the 40 worst paths touches `fsa_axi_adapter` or `axi4_arb2`.
At roughly 16 ns of critical path the design needs a clock of about 50-60 MHz, or a pipelined accumulator (Chisel change in `Accumulator.scala` / `FPAccUnit`).

## Instruction recipe

```text
C[i][j] = sum_k sum_t M_k[i][t] * S_k[j][t]        (C = sum_k M_k x S_k^T)

START
for each K tile k:
  DMA  LOAD  S_k -> spad 0..7          sem0 acq 0, rel 1
  MX   LOAD_STATIONARY spad 7, stride -1, flags 0      sem0 acq 1, rel 0
  DMA  LOAD  M_k -> spad 8..15         sem1 acq 0, rel 1
  MX   GEMM  spad 8, stride +1, flag delayOutput, acc_zero only for k == 0     sem1 acq 1, rel 0
FENCE(stop, dma, matrix)               -> DONE
START
DMA  STORE accumulator -> C (8 rows x 32 B)         sem2 rel 1
FENCE(stop, dma, matrix)               -> DONE
```

For `y = x * W` the stationary tile must hold `W^T` (row j is column j of W).
Every DMA instruction must set `releaseValid`, otherwise the decoder stops accepting instructions.

## Files

| File                                  | Purpose                                                   |
|---------------------------------------|-----------------------------------------------------------|
| `fpga/rtl/fsa_axi_adapter.sv`         | 4 FSA channels -> one single-beat AXI4 master, IRQ gate   |
| `fpga/rtl/axi4_arb2.sv`               | two-master port arbiter (PS / FSA)                        |
| `fpga/rtl/lpu_soc.sv`                 | mock responder removed, adapter + arbiter in front of `debug_host` |
| `fpga/sim/tb_fsa_adapter.sv`          | FSA + adapter + arbiter, AXI4 memory with random latency, out-of-order reads, PS traffic |
| `fpga/sim/run_fsa_adapter_tests.sh`   | regression for the adapter and the arbiter                |
| `fpga/sim/tb_soc_fsa_mem.sv`          | whole SoC, PS-like master on the debug window, DDR4 model |
| `fpga/sim/run_soc_fsa_mem_test.sh`    | whole-SoC regression                                      |
| `sw/systolic/fsa_driver.h`            | register map fix, semaphore builders, `fsa_gemm_ktiles()` |
| `fpga/scripts/fsa_gemm_lib.tcl`       | instruction builders, tile packing, reference (tclsh-testable) |
| `fpga/scripts/fsa_gemm_real_zcu102.tcl` | xsdb test of the whole path from the PS                 |
| `fpga/scripts/build_v102.tcl`         | v101 + the two new RTL files (100 MHz, does not meet timing) |
| `fpga/scripts/build_v103.tcl`         | v102 at a 50 MHz system clock                             |

## Verify

```bash
source /tools/Xilinx/Vivado/2024.2/settings64.sh
fpga/sim/run_fsa_adapter_tests.sh                       # adapter + arbiter
BAZEL_BIN=<bazel-out>/k8-fastbuild/bin fpga/sim/run_soc_fsa_mem_test.sh   # whole SoC
tclsh fpga/scripts/tests/test_fsa_gemm_lib.tcl          # Tcl instruction library
```

## Build

```bash
export BAZEL_BIN=<bazel-out>/k8-fastbuild/bin BAZEL_OUT=<bazel-out>
vivado -mode batch -nojournal -nolog -source fpga/scripts/build_v103.tcl
```

`build_v103.tcl` is `build_v102.tcl` with the PS PL0 clock, `ClockFrequencyMhz` and `SpimClockFrequencyMhz` set to 50 MHz (see "Timing of the full FSA").
It writes `lpu_zcu102_v103.bit`, `.ltx` and `.mmi` next to the v101 files.
Cycle counts read from the FSA perf registers convert to time at 50 MHz.

## Run on the board

```bash
xsdb fpga/scripts/fsa_gemm_real_zcu102.tcl 4
```

The script is clock-independent (it polls the FSA state register).

Expected last line: `RESULT PASS (nk=4, 0 mismatches / 64)`.

## Limits and next steps

- Every FSA access is a single 32-bit beat on a 32-bit port, so a 128-byte tile costs 32 transactions and the FSA waits on them.
  Correct but far slower than the 8x8 compute.
  The next step is a dedicated 128-bit crossbar host (`HostConfig("fsa", 128)` in `CrossbarConfig.scala`, regenerate `LPUChiselSubsystemHighmem`): a 16-byte FSA row is then one TL-UL beat and no lane selection is involved.
- Addresses of every FSA request must be 4-byte aligned; a read burst may have at most 8 beats of 64 bits.
- Weights are expected as FP16 in DDR4.
  INT8-to-FP16 expansion is not implemented.
- The PS and the FSA share one port.
  A PS access issued while the FSA is streaming waits until the FSA has no request outstanding.
