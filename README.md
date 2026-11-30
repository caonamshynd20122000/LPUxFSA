# LPUxFSA — Dual-Mode 32×32 INT8 Flash Systolic Array + LPU SoC (VCU118 @ 100 MHz)

Combined monorepo containing both the **LPU SoC / FPGA / Firmware** codebase and the **Chipyard-FSA Chisel/Scala RTL generator** (with custom `generators/fsa` source inlined directly).

## Repository Structure

```text
LPUxFSA/
├── LPU/                                  # LPU SoC, VCU118 Vivado build, generated FSA SV, RISC-V firmware & docs
│   ├── fpga/rtl/                         # chip_vcu118.sv, lpu_soc.sv, fsa_wide_dma.sv, TLUL/AXI bridges
│   ├── fpga/scripts/                     # build_vcu118_v330.tcl (100 MHz v106), JTAG & weight-loader scripts
│   ├── hdl/chisel/                       # LPUChiselSubsystemHighmem, LPUXbar, Axi2TLUL, TlulSocket1N
│   ├── hdl/verilog/fsa/                  # Generated 32x32 Dual-Mode INT8 FSA SystemVerilog + BRAM Recip LUT
│   ├── sw/systolic/                      # fsa_driver.h, fsa_fc.h, gpt2_mdsl_126_fpga.c (Wave 1 + Wave 2 A3)
│   └── doc/                              # Architecture & silicon bring-up reports (v3.2.1 & v3.3.0-Alpha)
└── chipyard-fsa/                         # Chipyard-FSA Chisel generator & verification scripts
    ├── generators/fsa/                   # Inlined custom 32x32 Dual-Mode INT8 FSA Chisel/Scala + Python + cocotb
    ├── generators/chipyard/              # FSAConfig.scala
    ├── scripts/generate_fsa_rtl.sh       # RTL emission entry point
    ├── SUBMODULE_VERSIONS.txt            # Upstream Chipyard submodule commit manifest
    └── docs/                             # Dual-Mode GEMM/Attention design & fix reports
```

## Verified Silicon Milestone (`v106` @ 100 MHz on Xilinx VCU118)

- **FPGA:** `xcvu9p-flga2104-2L-e` (VCU118), DDR4 C1 (`512-bit @ 300 MHz`), SoC + FSA @ **100 MHz** (`WNS = +0.072 ns`, `0` failing endpoints)
- **Accelerator:** 32×32 Dual-Mode INT8 FSA (GEMM + causal FlashAttention, `GEMM_M1 (8)` / `LOAD_SHADOW (9)` / `GEMM_M1_SWAP (10)` + PE `regShadow`, 128B AXI burst coalescing, 4-bank SPAD, BRAM Recip LUT)
- **Mission-DSL r6e 126-Case GPT-2 Benchmark (Wave 2 A3 Batched Prefill `M <= 32` + Wave 1 `A1+A2` Decode):**
  - **Accuracy:** `126/126 PASS` (100% exact token ID + EOS + CRC32), `FC_ST = 0`, `ATTN_MAX_ERR = 0`
  - **Prefill:** `8.960 tok/s` (`TTFT avg = 2,493.5 ms`)
  - **Decode:** `4.571 tok/s` (`218.8 ms/tok`)
  - **End-to-End Output:** `2.357 out-tok/s` (`6.901 fwd-tok/s`)

## Notes on Large Artifacts & Upstream Submodules

- Large binary artifacts (`*.bit`, `*.bin` weights > 100 MB, Vivado `vivado_*/` work dirs, `cocotb/sim_build/`) are intentionally excluded via `.gitignore`.
- Custom FSA RTL sources are tracked directly under `chipyard-fsa/generators/fsa/`. Unmodified upstream Chipyard submodules are recorded in `chipyard-fsa/SUBMODULE_VERSIONS.txt` and `.gitmodules`.
