# Community-8
*95 nodes*

## Key Nodes
- **core_mini_axi_tb.h** (degree 28) — `tests/verilator_sim/lpu/core_mini_axi_tb.h`
- **hw_primitives.cc** (degree 18) — `hw_sim/hw_primitives.cc`
- **main.cc** (degree 12) — `fpga/main.cc`
- **core_mini_axi_simulator.cc** (degree 11) — `hw_sim/core_mini_axi_simulator.cc`
- **DmaRTLTarget.h** (degree 9) — `tests/systemc/DmaRTLTarget.h`
- **instruction_trace.h** (degree 8) — `tests/systemc/instruction_trace.h`
- **top.cc** (degree 8) — `tests/vcs_sim/top.cc`
- **elf.h** (degree 8) — `tests/verilator_sim/elf.h`
- **SystolicRTLTarget.h** (degree 7) — `tests/systemc/SystolicRTLTarget.h`
- **cosim_gpt2_sim.cc** (degree 6) — `tests/verilator_sim/lpu/cosim_gpt2_sim.cc`
- **core_mini_axi_wrapper.h** (degree 5) — `hw_sim/core_mini_axi_wrapper.h`
- **Xbar.h** (degree 5) — `tests/systemc/Xbar.h`
- **lpu_simulator.h** (degree 4) — `hw_sim/lpu_simulator.h`
- **selftest_single_()** (degree 4) — `tests/systemc/SystolicRTLTarget.h`
- **selftest_()** (degree 4) — `tests/systemc/SystolicRTLTarget.h`

## Connections from top node: core_mini_axi_tb.h
- `imports` [EXTRACTED] → **utils.h** ([[Community-5]]) @ `tests/verilator_sim/lpu/core_mini_axi_tb.cc`
- `imports` [EXTRACTED] → **instruction_trace.h** ([[Community-8]]) @ `tests/verilator_sim/lpu/core_mini_axi_tb.h`
- `imports` [EXTRACTED] → **Xbar.h** ([[Community-8]]) @ `tests/verilator_sim/lpu/core_mini_axi_tb.h`
- `imports` [EXTRACTED] → **core_mini_axi_sim.cc** ([[Community-1]]) @ `tests/verilator_sim/lpu/core_mini_axi_sim.cc`
- `imports` [EXTRACTED] → **sysc_tb.h** ([[Community-3]]) @ `tests/verilator_sim/lpu/core_mini_axi_tb.h`
- `imports` [EXTRACTED] → **elf.h** ([[Community-8]]) @ `tests/verilator_sim/lpu/core_mini_axi_tb.cc`
- `imports` [EXTRACTED] → **util.h** ([[Community-3]]) @ `tests/verilator_sim/lpu/core_mini_axi_tb.h`
- `imports` [EXTRACTED] → **cosim_gpt2_sim.cc** ([[Community-8]]) @ `tests/verilator_sim/lpu/cosim_gpt2_sim.cc`
- `imports` [EXTRACTED] → **core_mini_axi_tb.h** ([[Community-8]]) @ `tests/verilator_sim/lpu/core_mini_axi_tb.cc`
- `contains` [EXTRACTED] → **CoreMiniAxi_tb()** ([[Community-8]]) @ `tests/verilator_sim/lpu/core_mini_axi_tb.cc`
