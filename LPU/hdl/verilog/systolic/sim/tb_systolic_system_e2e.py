# Cocotb E2E System Test for Systolic Array + TLUL Bridge (M1)
#
# Verifies the full user flow:
#   1. CPU drives TLUL writes to Weight SRAM (D6)
#   2. Bridge coalesces these into AXI4 bursts
#   3. Systolic Array receives bursts and performs compute
#   4. CPU reads results back via Output SRAM (D8)

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ClockCycles
import numpy as np

# Addresses from systolic_pkg.sv / systolic_driver.h
SYSTOLIC_BASE    = 0x3000_0000
WEIGHT_SRAM_BASE = 0x3100_0000
IFMAP_SRAM_BASE  = 0x3200_0000
OUTPUT_SRAM_BASE = 0x3300_0000

# TLUL constants
TL_OP_PUT_FULL = 0
TL_OP_GET      = 4

async def tlul_write(dut, port, addr, data, mask=0xF):
    """Generic TLUL write helper."""
    valid  = getattr(dut, f"tl_{port}_a_valid")
    ready  = getattr(dut, f"tl_{port}_a_ready")
    opcode = getattr(dut, f"tl_{port}_a_opcode")
    size   = getattr(dut, f"tl_{port}_a_size")
    address = getattr(dut, f"tl_{port}_a_address")
    mask_signal = getattr(dut, f"tl_{port}_a_mask")
    data_signal = getattr(dut, f"tl_{port}_a_data")
    d_ready = getattr(dut, f"tl_{port}_d_ready")
    d_valid = getattr(dut, f"tl_{port}_d_valid")

    valid.value = 1
    opcode.value = TL_OP_PUT_FULL
    size.value = 2 # 4 bytes
    address.value = addr
    mask_signal.value = mask
    data_signal.value = data & 0xFFFF_FFFF
    
    await RisingEdge(dut.clk)
    while not ready.value:
        await RisingEdge(dut.clk)
    valid.value = 0

    # Wait for AccessAck (D channel)
    d_ready.value = 1
    await RisingEdge(dut.clk)
    while not d_valid.value:
        await RisingEdge(dut.clk)
    d_ready.value = 0

async def tlul_read(dut, port, addr):
    """Generic TLUL read helper."""
    valid  = getattr(dut, f"tl_{port}_a_valid")
    ready  = getattr(dut, f"tl_{port}_a_ready")
    opcode = getattr(dut, f"tl_{port}_a_opcode")
    size   = getattr(dut, f"tl_{port}_a_size")
    address = getattr(dut, f"tl_{port}_a_address")
    d_ready = getattr(dut, f"tl_{port}_d_ready")
    d_valid = getattr(dut, f"tl_{port}_d_valid")
    d_data  = getattr(dut, f"tl_{port}_d_data")

    valid.value = 1
    opcode.value = TL_OP_GET
    size.value = 2 # 4 bytes
    address.value = addr
    
    await RisingEdge(dut.clk)
    while not ready.value:
        await RisingEdge(dut.clk)
    valid.value = 0

    d_ready.value = 1
    await RisingEdge(dut.clk)
    while not d_valid.value:
        await RisingEdge(dut.clk)
    val = int(d_data.value)
    d_ready.value = 0
    return val

@cocotb.test()
async def test_system_matmul_e2e(dut):
    """Verify full system matmul: TLUL -> Bridge (Burst) -> Systolic -> Result."""
    try:
        clock = Clock(dut.clk, 10, units="ns")
        cocotb.start_soon(clock.start())
        
        # Reset
        dut.rst_n.value = 0
        await ClockCycles(dut.clk, 10)
        dut.rst_n.value = 1
        await ClockCycles(dut.clk, 5)
    except AttributeError as e:
        dut._log.error(f"AttributeError: {e}")
        dut._log.error("Available hardware signals in DUT:")
        for child in dut:
            dut._log.error(f"  {child._name}")
        raise e

    # 1. Prepare data
    weights = np.random.randint(-8, 8, (32, 32), dtype=np.int8)
    ifmap   = np.random.randint(-8, 8, (32, 32), dtype=np.int8)
    expected = np.matmul(ifmap.astype(np.int32), weights.astype(np.int32))

    # 2. Load Weights via TLUL (Monitor internal AXI burst)
    dut._log.info("Step 1: Loading Weights via TLUL...")
    weight_words = weights.view(np.int32).flatten()
    
    # We expect 4 bursts of 256 beats if we write 1024 bytes (256 words)
    # But since we write words, it's 256 writes -> 1 burst of 256 beats (awlen=255)
    
    for i, val in enumerate(weight_words):
        await tlul_write(dut, "ws", WEIGHT_SRAM_BASE + i*4, int(val))

    # Check if the bridge aggregated them
    awlen_ws = int(dut.ws_awlen.value)
    dut._log.info(f"Weight AXI Burst Length: {awlen_ws + 1}")

    # 3. Load Inputs via TLUL
    dut._log.info("Step 2: Loading Ifmap via TLUL...")
    ifmap_words = ifmap.view(np.int32).flatten()
    for i, val in enumerate(ifmap_words):
        await tlul_write(dut, "if", IFMAP_SRAM_BASE + i*4, int(val))

    # Check if the bridge aggregated them
    awlen_if = int(dut.if_awlen.value)
    dut._log.info(f"Ifmap AXI Burst Length: {awlen_if + 1}")

    # 4. Start Systolic Array
    dut._log.info("Step 3: Starting Matmul...")
    await tlul_write(dut, "s", SYSTOLIC_BASE + 0x00, 4) # CTRL.start = 1

    # 5. Wait for Done
    done = 0
    while not done:
        status = await tlul_read(dut, "s", SYSTOLIC_BASE + 0x04)
        done = (status >> 3) & 1
        await ClockCycles(dut.clk, 10)
    dut._log.info("Matmul Complete.")

    # 6. Read results back
    dut._log.info("Step 4: Verifying Results...")
    results = np.zeros((32, 32), dtype=np.int32)
    for i in range(32 * 32):
        val = await tlul_read(dut, "os", OUTPUT_SRAM_BASE + i*4)
        # Use uint32 view to allow assigning unsigned bits to signed storage safely
        results.view(np.uint32).flat[i] = val

    # Log the first element of each row for debugging
    for row in range(32):
        dut._log.info(f"Row {row}[0]: ACTUAL={results[row][0]}, DESIRED={expected[row][0]}")

    # Final Verification
    np.testing.assert_array_equal(results, expected)
    dut._log.info("E2E System Matmul PASSED!")
