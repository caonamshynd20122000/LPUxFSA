# Community-0
*304 nodes*

## Key Nodes
- **SpiRegAddress** (degree 89) — `lpu_test_utils/spi_constants.py`
- **SpiCommand** (degree 89) — `lpu_test_utils/spi_constants.py`
- **TlStatus** (degree 89) — `lpu_test_utils/spi_constants.py`
- **TileLinkULInterface** (degree 84) — `lpu_test_utils/TileLinkULInterface.py`
- **FtdiSpiMaster** (degree 63) — `lpu_test_utils/ftdi_spi_master.py`
- **SPIMaster** (degree 49) — `lpu_test_utils/spi_master.py`
- **SPIDriver** (degree 30) — `utils/lpu_soc_loader/spi_driver.py`
- **AxiSlave** (degree 29) — `lpu_test_utils/axi_slave.py`
- **test_subsystem.py** (degree 21) — `tests/cocotb/tlul/test_subsystem.py`
- **SimSpiMaster** (degree 19) — `lpu_test_utils/run_sram_test.py`
- **SramTestRunner** (degree 15) — `lpu_test_utils/run_sram_test.py`
- **setup_dut()** (degree 15) — `tests/cocotb/tlul/test_subsystem.py`
- **test_spi_to_tlul.py** (degree 14) — `tests/cocotb/tlul/test_spi_to_tlul.py`
- **setup_dut()** (degree 13) — `tests/cocotb/tlul/lpu_xbar_test.py`
- **setup_dut()** (degree 13) — `tests/cocotb/tlul/test_spi_to_tlul.py`

## Connections from top node: SpiRegAddress
- `uses` [INFERRED] → **Writes a 16-byte bus line to a given address via the SPI bridge.** ([[Community-0]]) @ `utils/lpu_soc_loader/loader.py`
- `uses` [INFERRED] → **Writes multiple 16-byte bus lines to a given address via the SPI bridge.** ([[Community-0]]) @ `utils/lpu_soc_loader/loader.py`
- `uses` [INFERRED] → **Reads a single 128-bit line from memory via SPI.** ([[Community-0]]) @ `utils/lpu_soc_loader/loader.py`
- `uses` [INFERRED] → **Writes a 32-bit value by performing a read-modify-write on a 16-byte line.** ([[Community-0]]) @ `utils/lpu_soc_loader/loader.py`
- `uses` [INFERRED] → **SimSpiMaster** ([[Community-0]]) @ `lpu_test_utils/run_sram_test.py`
- `uses` [INFERRED] → **SramTestRunner** ([[Community-0]]) @ `lpu_test_utils/run_sram_test.py`
- `uses` [INFERRED] → **A simulation-compatible SPI master using the TCP DPI interface.** ([[Community-0]]) @ `lpu_test_utils/run_sram_test.py`
- `uses` [INFERRED] → **Reads a single 128-bit line from memory via SPI.** ([[Community-0]]) @ `lpu_test_utils/run_sram_test.py`
- `uses` [INFERRED] → **Writes a contiguous block of data.** ([[Community-0]]) @ `lpu_test_utils/run_sram_test.py`
- `uses` [INFERRED] → **Loads data handling unaligned start/end.** ([[Community-0]]) @ `lpu_test_utils/run_sram_test.py`
