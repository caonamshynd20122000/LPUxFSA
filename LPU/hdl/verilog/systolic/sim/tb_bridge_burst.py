# Cocotb testbench for TlulToAxi4Bridge burst aggregation (M1).
#
# Drives the TLUL A/D channels and monitors AXI4 master outputs to verify
# that consecutive TLUL writes are coalesced into single AXI4 INCR bursts.
#
# Tests:
#   test_single_write      — 1 TLUL write → 1 AXI beat (awlen=0)
#   test_burst_16          — 16 consecutive TLUL writes → 1 AXI burst (awlen=15)
#   test_burst_256         — 256 consecutive TLUL writes → 1 AXI burst (awlen=255)
#   test_addr_gap_flush    — 4 writes, gap, 4 writes → 2 AXI bursts (awlen=3 each)
#   test_write_then_read   — 4 writes then 1 read → burst then single read
#   test_data_integrity    — verify wdata/wstrb/addr match what was written
#
# Run:
#   cd hdl/verilog/systolic/sim
#   make -f Makefile_bridge
#   make -f Makefile_bridge TESTCASE=test_burst_256

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, ClockCycles

BASE_ADDR = 0x3100_0000   # Weight SRAM base (representative)
TL_OP_PUT_FULL = 0
TL_OP_GET      = 4
AXI_RESP_OKAY  = 0b00


# ---------------------------------------------------------------------------
# TLUL master driver: issue one A-channel transaction, wait for D-channel ACK
# ---------------------------------------------------------------------------

async def tlul_write(dut, addr, data, strobe=0xF, source=0):
    """Issue one TLUL PutFullData on the A channel; wait for D-channel ACK."""
    dut.tl_a_valid.value   = 1
    dut.tl_a_opcode.value  = TL_OP_PUT_FULL
    dut.tl_a_param.value   = 0
    dut.tl_a_size.value    = 2       # 4-byte transfer
    dut.tl_a_source.value  = source
    dut.tl_a_address.value = addr
    dut.tl_a_mask.value    = strobe
    dut.tl_a_data.value    = data & 0xFFFF_FFFF

    # Wait for tl_a_ready
    await RisingEdge(dut.clk_i)
    while not dut.tl_a_ready.value:
        await RisingEdge(dut.clk_i)
    dut.tl_a_valid.value = 0

    # Wait for tl_d_valid (D-channel AccessAck)
    dut.tl_d_ready.value = 1
    await RisingEdge(dut.clk_i)
    while not dut.tl_d_valid.value:
        await RisingEdge(dut.clk_i)
    dut.tl_d_ready.value = 0


async def tlul_read(dut, addr, source=0):
    """Issue one TLUL Get on the A channel; wait for D-channel AccessAckData."""
    dut.tl_a_valid.value   = 1
    dut.tl_a_opcode.value  = TL_OP_GET
    dut.tl_a_param.value   = 0
    dut.tl_a_size.value    = 2
    dut.tl_a_source.value  = source
    dut.tl_a_address.value = addr
    dut.tl_a_mask.value    = 0xF
    dut.tl_a_data.value    = 0

    await RisingEdge(dut.clk_i)
    while not dut.tl_a_ready.value:
        await RisingEdge(dut.clk_i)
    dut.tl_a_valid.value = 0

    dut.tl_d_ready.value = 1
    await RisingEdge(dut.clk_i)
    while not dut.tl_d_valid.value:
        await RisingEdge(dut.clk_i)
    data = int(dut.tl_d_data.value)
    dut.tl_d_ready.value = 0
    return data


# ---------------------------------------------------------------------------
# AXI4 slave responder: always-ready, captures burst transactions
# ---------------------------------------------------------------------------

class AxiSlaveMonitor:
    """Captures AXI4 write/read transactions issued by the bridge."""

    def __init__(self, dut):
        self.dut    = dut
        self.bursts = []          # list of {addr, len, data: [words], strb: [bytes]}
        self.reads  = []          # list of {addr, len}
        self._running = False

    def start(self):
        self._running = True
        cocotb.start_soon(self._aw_monitor())
        cocotb.start_soon(self._ar_monitor())
        # AXI slave: always accept
        self.dut.m_axi_awready.value = 1
        self.dut.m_axi_wready.value  = 1
        self.dut.m_axi_arready.value = 1
        self.dut.m_axi_bvalid.value  = 0
        self.dut.m_axi_rvalid.value  = 0
        self.dut.m_axi_rdata.value   = 0xDEAD_BEEF
        self.dut.m_axi_rresp.value   = 0
        self.dut.m_axi_rlast.value   = 0
        self.dut.m_axi_bid.value     = 0
        self.dut.m_axi_bresp.value   = 0
        self.dut.m_axi_rid.value     = 0

    async def _aw_monitor(self):
        """Capture write bursts: collect AW then W beats then send B response."""
        while self._running:
            await RisingEdge(self.dut.clk_i)
            if not self.dut.m_axi_awvalid.value:
                continue

            burst_addr  = int(self.dut.m_axi_awaddr.value)
            burst_len   = int(self.dut.m_axi_awlen.value)
            burst_data  = []
            burst_strb  = []

            # Collect W beats
            n_beats = burst_len + 1
            beats_got = 0
            while beats_got < n_beats:
                await RisingEdge(self.dut.clk_i)
                if self.dut.m_axi_wvalid.value and self.dut.m_axi_wready.value:
                    burst_data.append(int(self.dut.m_axi_wdata.value))
                    burst_strb.append(int(self.dut.m_axi_wstrb.value))
                    beats_got += 1

            self.bursts.append({
                "addr": burst_addr,
                "len":  burst_len,
                "data": burst_data,
                "strb": burst_strb,
            })

            # Send B response
            await RisingEdge(self.dut.clk_i)
            self.dut.m_axi_bvalid.value = 1
            self.dut.m_axi_bresp.value  = AXI_RESP_OKAY
            await RisingEdge(self.dut.clk_i)
            while not self.dut.m_axi_bready.value:
                await RisingEdge(self.dut.clk_i)
            self.dut.m_axi_bvalid.value = 0

    async def _ar_monitor(self):
        """Capture reads and send R response."""
        while self._running:
            await RisingEdge(self.dut.clk_i)
            if not self.dut.m_axi_arvalid.value:
                continue
            self.reads.append({
                "addr": int(self.dut.m_axi_araddr.value),
                "len":  int(self.dut.m_axi_arlen.value),
            })
            # Send R data
            await RisingEdge(self.dut.clk_i)
            self.dut.m_axi_rvalid.value = 1
            self.dut.m_axi_rdata.value  = 0xABCD_1234
            self.dut.m_axi_rlast.value  = 1
            await RisingEdge(self.dut.clk_i)
            while not self.dut.m_axi_rready.value:
                await RisingEdge(self.dut.clk_i)
            self.dut.m_axi_rvalid.value = 0
            self.dut.m_axi_rlast.value  = 0


async def reset_bridge(dut):
    """Assert active-low reset for 4 cycles."""
    dut.rst_ni.value       = 0
    dut.tl_a_valid.value   = 0
    dut.tl_d_ready.value   = 0
    for _ in range(4):
        await RisingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    await RisingEdge(dut.clk_i)


# ---------------------------------------------------------------------------
# test_single_write: 1 TLUL write → awlen=0 (single-beat AXI)
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_single_write(dut):
    """1 TLUL write must produce exactly 1 AXI burst with awlen=0."""
    cocotb.start_soon(Clock(dut.clk_i, 10, units="ns").start())
    mon = AxiSlaveMonitor(dut)
    mon.start()
    await reset_bridge(dut)

    await tlul_write(dut, BASE_ADDR, 0xDEAD_BEEF)
    await ClockCycles(dut.clk_i, 10)  # let burst complete

    assert len(mon.bursts) == 1, f"Expected 1 AXI burst, got {len(mon.bursts)}"
    assert mon.bursts[0]["len"]  == 0,          "Expected awlen=0 for single write"
    assert mon.bursts[0]["addr"] == BASE_ADDR,  "Address mismatch"
    assert mon.bursts[0]["data"][0] == 0xDEAD_BEEF, "Data mismatch"
    dut._log.info("test_single_write PASSED")


# ---------------------------------------------------------------------------
# test_burst_16: 16 consecutive writes → 1 AXI burst with awlen=15
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_burst_16(dut):
    """16 consecutive TLUL writes must produce 1 AXI burst with awlen=15."""
    cocotb.start_soon(Clock(dut.clk_i, 10, units="ns").start())
    mon = AxiSlaveMonitor(dut)
    mon.start()
    await reset_bridge(dut)

    n = 16
    words = [0xA000_0000 + i for i in range(n)]
    for i, w in enumerate(words):
        await tlul_write(dut, BASE_ADDR + i * 4, w)
    await ClockCycles(dut.clk_i, 20)

    assert len(mon.bursts) == 1, f"Expected 1 burst, got {len(mon.bursts)}: {mon.bursts}"
    b = mon.bursts[0]
    assert b["len"]  == n - 1, f"Expected awlen={n-1}, got {b['len']}"
    assert b["addr"] == BASE_ADDR, "Base address mismatch"
    for i in range(n):
        assert b["data"][i] == words[i], f"Data[{i}] mismatch: {b['data'][i]:#010x} vs {words[i]:#010x}"
    dut._log.info("test_burst_16 PASSED")


# ---------------------------------------------------------------------------
# test_burst_256: 256 consecutive writes → 1 AXI burst with awlen=255
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_burst_256(dut):
    """256 consecutive TLUL writes must produce 1 AXI burst with awlen=255."""
    cocotb.start_soon(Clock(dut.clk_i, 10, units="ns").start())
    mon = AxiSlaveMonitor(dut)
    mon.start()
    await reset_bridge(dut)

    n = 256
    words = [(i * 0x0101_0101) & 0xFFFF_FFFF for i in range(n)]
    for i, w in enumerate(words):
        await tlul_write(dut, BASE_ADDR + i * 4, w)
    await ClockCycles(dut.clk_i, 400)  # 256 W-beats + AW + B overhead ≈ 260 cycles

    assert len(mon.bursts) == 1, f"Expected 1 burst, got {len(mon.bursts)}"
    b = mon.bursts[0]
    assert b["len"] == 255, f"Expected awlen=255, got {b['len']}"
    assert b["addr"] == BASE_ADDR
    for i in range(n):
        assert b["data"][i] == words[i], f"Data[{i}] mismatch"
    dut._log.info("test_burst_256 PASSED")


# ---------------------------------------------------------------------------
# test_addr_gap_flush: gap in addresses → 2 AXI bursts
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_addr_gap_flush(dut):
    """Address gap between writes must trigger a flush and produce 2 AXI bursts."""
    cocotb.start_soon(Clock(dut.clk_i, 10, units="ns").start())
    mon = AxiSlaveMonitor(dut)
    mon.start()
    await reset_bridge(dut)

    # 4 consecutive writes to region A
    for i in range(4):
        await tlul_write(dut, BASE_ADDR + i * 4, 0xAAAA_0000 + i)
    # 4 consecutive writes to region B (gap of 0x100)
    for i in range(4):
        await tlul_write(dut, BASE_ADDR + 0x100 + i * 4, 0xBBBB_0000 + i)
    await ClockCycles(dut.clk_i, 30)

    assert len(mon.bursts) == 2, f"Expected 2 bursts, got {len(mon.bursts)}: {mon.bursts}"
    assert mon.bursts[0]["len"] == 3, f"First burst awlen={mon.bursts[0]['len']}"
    assert mon.bursts[1]["len"] == 3, f"Second burst awlen={mon.bursts[1]['len']}"
    assert mon.bursts[0]["addr"] == BASE_ADDR
    assert mon.bursts[1]["addr"] == BASE_ADDR + 0x100
    dut._log.info("test_addr_gap_flush PASSED")


# ---------------------------------------------------------------------------
# test_write_then_read: 4 writes then 1 read → burst then read
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_write_then_read(dut):
    """4 buffered writes followed by a read must flush writes first."""
    cocotb.start_soon(Clock(dut.clk_i, 10, units="ns").start())
    mon = AxiSlaveMonitor(dut)
    mon.start()
    await reset_bridge(dut)

    for i in range(4):
        await tlul_write(dut, BASE_ADDR + i * 4, 0xCCCC_0000 + i)
    await tlul_read(dut, 0x3000_0004)  # STATUS register read
    await ClockCycles(dut.clk_i, 20)

    assert len(mon.bursts) == 1, f"Expected 1 write burst before read"
    assert mon.bursts[0]["len"] == 3
    assert len(mon.reads) == 1
    dut._log.info("test_write_then_read PASSED")


# ---------------------------------------------------------------------------
# test_data_integrity: verify addr/data/strb forwarded correctly
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_data_integrity(dut):
    """Each write's address and strobe must be forwarded correctly in burst."""
    cocotb.start_soon(Clock(dut.clk_i, 10, units="ns").start())
    mon = AxiSlaveMonitor(dut)
    mon.start()
    await reset_bridge(dut)

    patterns = [
        (BASE_ADDR + 0,  0x1234_5678, 0xF),
        (BASE_ADDR + 4,  0x9ABC_DEF0, 0xF),
        (BASE_ADDR + 8,  0xCAFE_BABE, 0xF),
        (BASE_ADDR + 12, 0xDEAD_C0DE, 0xF),
    ]
    for addr, data, strb in patterns:
        await tlul_write(dut, addr, data, strobe=strb)
    await ClockCycles(dut.clk_i, 20)

    assert len(mon.bursts) == 1
    b = mon.bursts[0]
    assert b["addr"] == BASE_ADDR
    assert b["len"]  == 3
    for i, (_, exp_data, exp_strb) in enumerate(patterns):
        assert b["data"][i] == exp_data, f"beat {i}: data {b['data'][i]:#010x} != {exp_data:#010x}"
        assert b["strb"][i] == exp_strb, f"beat {i}: strb {b['strb'][i]} != {exp_strb}"
    dut._log.info("test_data_integrity PASSED")
