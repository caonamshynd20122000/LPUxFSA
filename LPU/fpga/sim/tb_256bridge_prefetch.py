# Cocotb testbench for tlul128_to_axi4_256bit_bridge.sv — R1 burst-prefetch.
#
# Verifies the read-prefetch buffer: one AXI INCR burst (BURST_BEATS×256-bit) per
# miss, consecutive reads served as hits (no AXI), correct data, block-boundary
# re-burst, write invalidation, and SINGLE-OUTSTANDING (never 2 ARs in flight).
# BURST_BEATS below MUST match the localparam in the SV.
#
#   cd fpga/sim && make -f Makefile_256bridge
#
import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

TL_OP_GET       = 4
TL_OP_PUT_FULL  = 0
BURST_BEATS     = 16         # must match BURST_BEATS in the SV
BURST_BYTES     = BURST_BEATS * 32   # 512

# Model DDR4 byte value at a given address (deterministic, recognisable).
def mem_byte(addr):
    return (addr * 7 + 0x11) & 0xFF

def beat256(base, i):
    """256-bit AXI read-beat value for beat i of a burst starting at `base`."""
    v = 0
    for k in range(32):
        v |= mem_byte(base + i * 32 + k) << (k * 8)
    return v

def expect_chunk128(addr):
    """Expected tl_d_data (128-bit chunk) for a read at `addr` (16 B-aligned)."""
    a = addr & ~0xF
    v = 0
    for k in range(16):
        v |= mem_byte(a + k) << (k * 8)
    return v


async def reset(dut):
    dut.rst_ni.value = 0
    dut.tl_a_valid.value = 0
    dut.tl_d_ready.value = 0
    dut.m_axi_arready.value = 0
    dut.m_axi_awready.value = 0
    dut.m_axi_wready.value = 0
    dut.m_axi_bvalid.value = 0
    dut.m_axi_rvalid.value = 0
    dut.m_axi_rlast.value = 0
    dut.m_axi_rresp.value = 0
    dut.m_axi_bresp.value = 0
    for _ in range(5):
        await RisingEdge(dut.clk_i)
    dut.rst_ni.value = 1
    await RisingEdge(dut.clk_i)


class AxiReadSlave:
    """Models DDR4: accepts one AR, streams arlen+1 beats. Tracks AR count and
    asserts single-outstanding (rejects a 2nd AR before the burst completes)."""
    def __init__(self, dut):
        self.dut = dut
        self.ar_count = 0
        self.max_concurrent = 0
        self._inflight = 0

    async def run(self):
        dut = self.dut
        dut.m_axi_arready.value = 1
        while True:
            await RisingEdge(dut.clk_i)
            if dut.m_axi_arvalid.value and dut.m_axi_arready.value:
                base = int(dut.m_axi_araddr.value)
                length = int(dut.m_axi_arlen.value) + 1
                self.ar_count += 1
                self._inflight += 1
                self.max_concurrent = max(self.max_concurrent, self._inflight)
                assert self._inflight == 1, "MULTI-OUTSTANDING: 2nd AR before burst done"
                dut.m_axi_arready.value = 0
                for i in range(length):
                    dut.m_axi_rvalid.value = 1
                    dut.m_axi_rdata.value = beat256(base, i)
                    dut.m_axi_rlast.value = 1 if i == length - 1 else 0
                    dut.m_axi_rresp.value = 0
                    await RisingEdge(dut.clk_i)
                    while not dut.m_axi_rready.value:
                        await RisingEdge(dut.clk_i)
                dut.m_axi_rvalid.value = 0
                dut.m_axi_rlast.value = 0
                self._inflight -= 1
                dut.m_axi_arready.value = 1


async def tlul_read(dut, addr):
    dut.tl_a_valid.value = 1
    dut.tl_a_opcode.value = TL_OP_GET
    dut.tl_a_param.value = 0
    dut.tl_a_size.value = 2     # 4-byte DMA beat
    dut.tl_a_source.value = 0
    dut.tl_a_address.value = addr
    dut.tl_a_mask.value = 0xF
    dut.tl_a_data.value = 0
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


async def tlul_write(dut, addr):
    dut.tl_a_valid.value = 1
    dut.tl_a_opcode.value = TL_OP_PUT_FULL
    dut.tl_a_param.value = 0
    dut.tl_a_size.value = 2
    dut.tl_a_source.value = 0
    dut.tl_a_address.value = addr
    dut.tl_a_mask.value = 0xF
    dut.tl_a_data.value = 0xDEADBEEF
    # AXI write slave: ack aw/w, drive b
    dut.m_axi_awready.value = 1
    dut.m_axi_wready.value = 1
    await RisingEdge(dut.clk_i)
    while not dut.tl_a_ready.value:
        await RisingEdge(dut.clk_i)
    dut.tl_a_valid.value = 0
    dut.m_axi_bvalid.value = 1
    dut.m_axi_bresp.value = 0
    dut.tl_d_ready.value = 1
    await RisingEdge(dut.clk_i)
    while not dut.tl_d_valid.value:
        await RisingEdge(dut.clk_i)
    dut.m_axi_bvalid.value = 0
    dut.tl_d_ready.value = 0


@cocotb.test()
async def test_prefetch_hit_miss(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, units="ns").start())
    await reset(dut)
    slave = AxiReadSlave(dut)
    cocotb.start_soon(slave.run())

    base = 0xC0001000
    # First read: a miss → exactly one burst AR.
    d = await tlul_read(dut, base)
    assert d == expect_chunk128(base), f"miss data {d:032x}"
    assert slave.ar_count == 1, f"first read should issue 1 AR, got {slave.ar_count}"

    # All remaining 16-byte chunks within the SAME block → all hits, no new AR.
    for off in range(16, BURST_BYTES, 16):
        d = await tlul_read(dut, base + off)
        assert d == expect_chunk128(base + off), f"hit data @+{off}"
    assert slave.ar_count == 1, f"all hits, still 1 AR; got {slave.ar_count}"

    # Cross the block boundary → exactly one new burst.
    d = await tlul_read(dut, base + BURST_BYTES)
    assert d == expect_chunk128(base + BURST_BYTES)
    assert slave.ar_count == 2, f"boundary should re-burst; got {slave.ar_count}"

    assert slave.max_concurrent == 1, "must stay single-outstanding"
    dut._log.info("PASS hit/miss/boundary/single-outstanding")


@cocotb.test()
async def test_write_invalidate(dut):
    cocotb.start_soon(Clock(dut.clk_i, 10, units="ns").start())
    await reset(dut)
    slave = AxiReadSlave(dut)
    cocotb.start_soon(slave.run())

    base = 0xC0002000
    await tlul_read(dut, base)
    assert slave.ar_count == 1
    # write into the cached block → invalidate
    await tlul_write(dut, base + 0x40)
    # next read of the same block must re-burst (miss)
    d = await tlul_read(dut, base)
    assert d == expect_chunk128(base)
    assert slave.ar_count == 2, f"write should invalidate → re-burst; got {slave.ar_count}"
    dut._log.info("PASS write-invalidate")
