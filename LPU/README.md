# LPU

LPU is an open-source hardware-accelerator IP for ML inferencing, designed for
ultra-low-power System-on-Chips (SoCs) targeting wearable devices such as
hearables, augmented-reality (AR) glasses, and smart watches.

LPU is a neural processing unit (NPU) — also known as an AI accelerator or
deep-learning processor — based on the 32-bit RISC-V Instruction Set
Architecture (ISA). It combines three execution units that work together:
scalar, vector (SIMD), and matrix.

![LPU Architecture](doc/images/arch_data_flow.png)

See [doc/hw_architecture.md](doc/hw_architecture.md) for the architecture reference.

## Features

* RV32IMF_Zve32x RISC-V instruction set (specifically `rv32imf_zve32x_zicsr_zifencei_zbb`)
* 32-bit address space for applications and operating-system kernels
* Four-stage processor: in-order dispatch, out-of-order retire
* Four-way scalar, two-way vector dispatch
* 128-bit SIMD vector pipeline
* **32×32 systolic array** for matrix multiplication (INT8×INT8 → INT32; ~0.50 TOPS @ 1 GHz)
* 8 KB ITCM (tightly-coupled instruction memory)
* Configurable DTCM (tightly-coupled data memory; 32 KB base, up to 1024 KB)
* Both TCMs are single-cycle-latency SRAM — more efficient than cache
* AXI4 bus interfaces (manager and subordinate) for external memory and host configuration
* **GPT-2 124M LLM inference** — full single-token pipeline with quantized embeddings, transformer layers, and greedy sampling

## System Requirements

* Bazel 8.6.0 (per `.bazelversion`; a 7.4.1 binary also loads the config)
* Python 3.9–3.12 (3.13 support is in progress)
* [SRecord](https://srecord.sourceforge.net/)

## Quick Start

Run all commands from the repository root.

### Run tests

```bash
# Primary cocotb test suite (verifies the environment)
bazel run //tests/cocotb:core_mini_axi_sim_cocotb

# Systolic-array cocotb tests (Phase A/B/C RTL integration)
cd hdl/verilog/systolic/sim && make

# Systolic driver integration test on the bare-metal simulator
bazel build //sw/systolic:systolic_driver_test //tests/verilator_sim:core_mini_highmem_axi_sim
bazel-bin/tests/verilator_sim/core_mini_highmem_axi_sim \
  --binary "$(bazel cquery --output=files //sw/systolic:systolic_driver_test 2>/dev/null | grep '\.elf$')"

# Full GPT-2 inference pipeline (single-token cosim)
bazel build //sw/systolic:gpt2_inference_test //tests/verilator_sim:cosim_gpt2_sim
bazel-bin/tests/verilator_sim/cosim_gpt2_sim \
  --binary "$(bazel cquery --output=files //sw/systolic:gpt2_inference_test 2>/dev/null | grep '\.elf$')"
```

### Build and run a simple program

```bash
# Build a RISC-V scalar example
bazel build //examples:lpu_v2_hello_world_add_floats

# Build the Verilator simulator
#   core_mini_axi_sim          = scalar-only
#   core_mini_highmem_axi_sim  = bare-metal + systolic array
bazel build //tests/verilator_sim:core_mini_axi_sim

# Run the binary on the simulator
bazel-bin/tests/verilator_sim/core_mini_axi_sim \
  --binary "$(bazel cquery --output=files //examples:lpu_v2_hello_world_add_floats 2>/dev/null | grep '\.elf$')"
```
