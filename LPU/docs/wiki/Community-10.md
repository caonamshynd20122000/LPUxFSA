# Community-10
*86 nodes*

## Key Nodes
- **LPUV2Simulator** (degree 30) — `sw/lpu_sim/lpu_v2_sim_utils.py`
- **lpu_v2_sim_pybind.cc** (degree 17) — `sw/lpu_sim/lpu_v2_sim_pybind.cc`
- **TestLPUV2SimPybind** (degree 12) — `sw/lpu_sim/lpu_v2_sim_test.py`
- **lpu_v2_sim_utils.py** (degree 8) — `sw/lpu_sim/lpu_v2_sim_utils.py`
- **._load_program()** (degree 7) — `sw/lpu_sim/lpu_v2_sim_test.py`
- **MpactDepthwiseConvTest** (degree 7) — `tests/cocotb/tutorial/tfmicro/npusim_depthwise_conv.py`
- **MpactConv2DTest** (degree 7) — `tests/cocotb/tutorial/tfmicro/npusim_conv2d.py`
- **.test_breakpoint()** (degree 4) — `sw/lpu_sim/lpu_v2_sim_test.py`
- **npusim_depthwise_conv.py** (degree 4) — `tests/cocotb/tutorial/tfmicro/npusim_depthwise_conv.py`
- **.test()** (degree 4) — `tests/cocotb/tutorial/tfmicro/npusim_depthwise_conv.py`
- **run_tests()** (degree 4) — `tests/cocotb/tutorial/tfmicro/npusim_depthwise_conv.py`
- **run_tests()** (degree 4) — `tests/cocotb/tutorial/tfmicro/npusim_conv2d.py`
- **._read_pc()** (degree 3) — `sw/lpu_sim/lpu_v2_sim_test.py`
- **.test_add_kernel()** (degree 3) — `sw/lpu_sim/lpu_v2_sim_test.py`
- **.test_step()** (degree 3) — `sw/lpu_sim/lpu_v2_sim_test.py`

## Connections from top node: LPUV2Simulator
- `uses` [INFERRED] → **TestLPUV2SimPybind** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Loads the test ELF program and returns entry point & symbol map.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Helper to read the current PC value.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Verifies end-to-end execution of a vector add kernel.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Verifies inputs are validated.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Verifies single stepping.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Verifies register access.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Verifies software breakpoints pause execution.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Verifies asynchronous halt.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
- `uses` [INFERRED] → **Verifies HTIF semihosting functionality.** ([[Community-10]]) @ `sw/lpu_sim/lpu_v2_sim_test.py`
