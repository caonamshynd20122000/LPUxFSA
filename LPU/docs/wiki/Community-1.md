# Community-1
*288 nodes*

## Key Nodes
- **Fixture** (degree 105) — `lpu_test_utils/sim_test_fixture.py`
- **CoreMiniAxiInterface** (degree 93) — `lpu_test_utils/core_mini_axi_interface.py`
- **rvv_load_store_test.py** (degree 56) — `tests/cocotb/rvv_load_store_test.py`
- **rvv_assembly_cocotb_test.py** (degree 22) — `tests/cocotb/rvv_assembly_cocotb_test.py`
- **core_mini_axi_sim.cc** (degree 20) — `tests/verilator_sim/lpu/core_mini_axi_sim.cc`
- **AxiResp** (degree 16) — `lpu_test_utils/core_mini_axi_interface.py`
- **AxiBurst** (degree 16) — `lpu_test_utils/core_mini_axi_interface.py`
- **vector_load_segmented_indexed()** (degree 16) — `tests/cocotb/rvv_load_store_test.py`
- **core_mini_axi_interface.py** (degree 15) — `lpu_test_utils/core_mini_axi_interface.py`
- **vector_load_store()** (degree 15) — `tests/cocotb/rvv_load_store_test.py`
- **.dm_read()** (degree 13) — `lpu_test_utils/core_mini_axi_interface.py`
- **vector_store_segmented_indexed()** (degree 12) — `tests/cocotb/rvv_load_store_test.py`
- **.__init__()** (degree 11) — `lpu_test_utils/core_mini_axi_interface.py`
- **.dm_write()** (degree 10) — `lpu_test_utils/core_mini_axi_interface.py`
- **.clear_valid()** (degree 8) — `lpu_test_utils/core_mini_axi_interface.py`

## Connections from top node: Fixture
- `uses` [INFERRED] → **CoreMiniAxiInterface** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `contains` [EXTRACTED] → **sim_test_fixture.py** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `method` [EXTRACTED] → **.__init__()** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `method` [EXTRACTED] → **.load_elf_and_lookup_symbols()** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `method` [EXTRACTED] → **.write()** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `method` [EXTRACTED] → **.write_word()** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `method` [EXTRACTED] → **.write_ptr()** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `method` [EXTRACTED] → **.read()** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `method` [EXTRACTED] → **.read_word()** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
- `method` [EXTRACTED] → **.run_to_halt()** ([[Community-1]]) @ `lpu_test_utils/sim_test_fixture.py`
