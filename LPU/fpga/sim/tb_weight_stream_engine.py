# Cocotb testbench for weight_stream_engine.sv (R6.1).
#
# Validates the dedicated DDR4->WEIGHT_SRAM streamer:
#   - issues multiple outstanding AXI read bursts (K=MAX_OUTSTANDING), never exceeding K
#   - single ARID, in-order R
#   - writes each 256-bit R beat to WEIGHT_SRAM at the correct byte offset, correct data
#   - asserts done; handles multi-burst transfers
#
#   cd fpga/sim && make -f Makefile_wse
#
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

BURST_BEATS     = 16
AXI_BYTES       = 32              # 256-bit beat = 32 B
BURST_BYTES     = BURST_BEATS * AXI_BYTES   # 512
MAX_OUTSTANDING = 4

def mem_byte(addr):
    return (addr * 7 + 0x11) & 0xFF

def mem_word(addr):
    """256-bit DDR4 word at 32 B-aligned byte address `addr`."""
    v = 0
    for b in range(AXI_BYTES):
        v |= mem_byte(addr + b) << (b * 8)
    return v


async def reset(dut):
    dut.rst.value = 1
    dut.cfg_src_addr.value = 0
    dut.cfg_dst_addr.value = 0
    dut.cfg_len_bytes.value = 0
    dut.cfg_start.value = 0
    dut.m_axi_arready.value = 0
    dut.m_axi_rvalid.value = 0
    dut.m_axi_rdata.value = 0
    dut.m_axi_rresp.value = 0
    dut.m_axi_rlast.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


class AxiReadSlave:
    """Eagerly accepts ARs (arready=1), tracks outstanding, asserts the streamer never
    exceeds MAX_OUTSTANDING and uses a single ARID. Returns each burst's beats in order
    after a latency, so multiple ARs accumulate (exercising multi-outstanding)."""
    def __init__(self, dut):
        self.dut = dut
        self.ar_count = 0
        self.inflight = 0
        self.max_concurrent = 0
        self.pending = []          # FIFO of accepted AR base addresses

    async def ar_accept(self):
        dut = self.dut
        dut.m_axi_arready.value = 1
        while True:
            await RisingEdge(dut.clk)
            if dut.m_axi_arvalid.value and dut.m_axi_arready.value:
                base = int(dut.m_axi_araddr.value)
                assert int(dut.m_axi_arlen.value) == BURST_BEATS - 1, "arlen"
                assert int(dut.m_axi_arsize.value) == 5, "arsize (32 B beats)"
                assert int(dut.m_axi_arid.value) == 0, "single ARID required"
                self.ar_count += 1
                self.inflight += 1
                self.max_concurrent = max(self.max_concurrent, self.inflight)
                assert self.inflight <= MAX_OUTSTANDING, \
                    f"exceeded MAX_OUTSTANDING: {self.inflight}"
                self.pending.append(base)

    async def r_return(self):
        dut = self.dut
        while True:
            await RisingEdge(dut.clk)
            if not self.pending:
                dut.m_axi_rvalid.value = 0
                continue
            # Latency before serving a burst, so ARs accumulate (multi-outstanding).
            for _ in range(6):
                await RisingEdge(dut.clk)
            base = self.pending.pop(0)
            for i in range(BURST_BEATS):
                dut.m_axi_rvalid.value = 1
                dut.m_axi_rdata.value = mem_word(base + i * AXI_BYTES)
                dut.m_axi_rresp.value = 0
                dut.m_axi_rlast.value = 1 if i == BURST_BEATS - 1 else 0
                await RisingEdge(dut.clk)
                while not dut.m_axi_rready.value:
                    await RisingEdge(dut.clk)
            dut.m_axi_rvalid.value = 0
            dut.m_axi_rlast.value = 0
            self.inflight -= 1


async def ws_capture(dut, store):
    """Record every WEIGHT_SRAM write (byte addr -> 256-bit data)."""
    while True:
        await RisingEdge(dut.clk)
        if dut.ws_we.value:
            store[int(dut.ws_waddr.value)] = int(dut.ws_wdata.value)


@cocotb.test()
async def test_stream_basic(dut):
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await reset(dut)
    slave = AxiReadSlave(dut)
    cocotb.start_soon(slave.ar_accept())
    cocotb.start_soon(slave.r_return())
    ws = {}
    cocotb.start_soon(ws_capture(dut, ws))

    SRC = 0xC0008000
    DST = 0x00001000
    NBURST = 6                       # 6 bursts -> exercises the K=4 cap
    LEN = NBURST * BURST_BYTES

    dut.cfg_src_addr.value = SRC
    dut.cfg_dst_addr.value = DST
    dut.cfg_len_bytes.value = LEN
    dut.cfg_start.value = 1
    await RisingEdge(dut.clk)
    dut.cfg_start.value = 0

    # Wait for done (with a generous timeout).
    cycles = 0
    while not dut.done.value:
        await RisingEdge(dut.clk)
        cycles += 1
        assert cycles < 5000, "timeout waiting for done"

    # Verify every 256-bit word landed at DST + k*32 with the right DDR4 data.
    nwords = LEN // AXI_BYTES
    for k in range(nwords):
        waddr = DST + k * AXI_BYTES
        assert waddr in ws, f"missing WEIGHT_SRAM write at {waddr:#x}"
        exp = mem_word(SRC + k * AXI_BYTES)
        assert ws[waddr] == exp, f"data @{waddr:#x}: got {ws[waddr]:#066x} exp {exp:#066x}"

    assert len(ws) == nwords, f"wrote {len(ws)} words, expected {nwords}"
    assert slave.ar_count == NBURST, f"issued {slave.ar_count} ARs, expected {NBURST}"
    assert slave.max_concurrent >= 2, \
        f"no multi-outstanding (max_concurrent={slave.max_concurrent})"
    dut._log.info(
        f"PASS stream: {nwords} words, {slave.ar_count} bursts, "
        f"max_concurrent={slave.max_concurrent} (cap {MAX_OUTSTANDING})")


@cocotb.test()
async def test_stream_single_burst(dut):
    """One burst (512 B) — minimal transfer, exact data + done."""
    cocotb.start_soon(Clock(dut.clk, 10, units="ns").start())
    await reset(dut)
    slave = AxiReadSlave(dut)
    cocotb.start_soon(slave.ar_accept())
    cocotb.start_soon(slave.r_return())
    ws = {}
    cocotb.start_soon(ws_capture(dut, ws))

    SRC = 0xC0010000
    DST = 0x00000000
    LEN = BURST_BYTES

    dut.cfg_src_addr.value = SRC
    dut.cfg_dst_addr.value = DST
    dut.cfg_len_bytes.value = LEN
    dut.cfg_start.value = 1
    await RisingEdge(dut.clk)
    dut.cfg_start.value = 0

    cycles = 0
    while not dut.done.value:
        await RisingEdge(dut.clk)
        cycles += 1
        assert cycles < 2000, "timeout"

    for k in range(BURST_BEATS):
        waddr = DST + k * AXI_BYTES
        assert ws.get(waddr) == mem_word(SRC + k * AXI_BYTES), f"data @{waddr:#x}"
    assert slave.ar_count == 1
    dut._log.info("PASS single-burst")
