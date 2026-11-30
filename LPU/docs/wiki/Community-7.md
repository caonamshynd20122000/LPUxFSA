# Community-7
*96 nodes*

## Key Nodes
- **core_mini_axi_pyocd_gdbserver.py** (degree 16) — `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- **CoreMiniAxiTarget** (degree 16) — `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- **axi2tlul_cocotb_test.py** (degree 11) — `tests/cocotb/tlul/axi2tlul_cocotb_test.py`
- **tlul2axi_cocotb_test.py** (degree 11) — `tests/cocotb/tlul/tlul2axi_cocotb_test.py`
- **CoreMiniAxiCore** (degree 8) — `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- **CoreMiniAxiContext** (degree 8) — `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- **wait_for_signal()** (degree 8) — `tests/cocotb/tlul/tlul2axi_cocotb_test.py`
- **CoreMiniAxiProbe** (degree 7) — `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- **CoreMiniAxiSession** (degree 7) — `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- **reset_dut()** (degree 7) — `tests/cocotb/tlul/axi2tlul_cocotb_test.py`
- **reset_dut()** (degree 6) — `tests/cocotb/tlul/tlul2axi_cocotb_test.py`
- **tl_send_put()** (degree 6) — `tests/cocotb/tlul/tlul2axi_cocotb_test.py`
- **test_put_then_get()** (degree 6) — `tests/cocotb/tlul/tlul2axi_cocotb_test.py`
- **Enum** (degree 5) — ``
- **.run()** (degree 5) — `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`

## Connections from top node: core_mini_axi_pyocd_gdbserver.py
- `imports_from` [EXTRACTED] → **Enum** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **CoreMiniAxiDebugOps** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **CoreMiniAxiProbe** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **capabilities()** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **supported_wire_protocols()** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **wire_protocol()** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **CoreMiniAxiCore** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **core_registers()** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **memory_map()** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
- `contains` [EXTRACTED] → **CoreMiniAxiContext** ([[Community-7]]) @ `lpu_test_utils/core_mini_axi_pyocd_gdbserver.py`
