# Cocotb testbench for AXISystolicWrapper (32×32 systolic array).
#
# Tests:
#   test_weight_stationary_identity  - WS mode: identity weight matrix × identity
#                                      inputs → identity result
#   test_weight_stationary_matmul    - WS mode: known 32×32 matrix multiply,
#                                      verified against numpy reference
#   test_interrupt                   - Verify IRQ asserts on completion
#   test_sw_reset                    - Verify sw_reset clears state
#
# AXI memory map (Phase A/B/C):
#
#   Primary port (s_axi_*)  BASE = 0x3000_0000:
#     0x000  CTRL        RW  [2]=start (self-clearing), [3]=intr_en, [4]=sw_reset
#     0x004  STATUS      RO  [2:0]=state, [3]=done (W1C), [4]=busy
#     0x008  WEIGHT_TILE RW  [15:0]=tile_idx for WeightSramFetcher
#
#   Weight SRAM port (ws_axi_*)  BASE = 0x3100_0000  (64 KB, write-only):
#     Flat INT8 tile store; tile t, row r, col c at BASE + (t*32 + r)*4 + c//4
#     DMA/testbench writes entire K-strip here; WEIGHT_TILE CSR selects which
#     tile the Fetcher streams to the array during ST_LOAD_WEIGHTS.
#
#   Ifmap SRAM port (if_axi_*)  BASE = 0x3200_0000  (1 KB, write-only):
#     32×32 INT8 activation tile; row r, col c at BASE + r*32 + c.
#     Written before each compute; Feeder applies diagonal-skew during ST_COMPUTE.
#
#   Output SRAM port (os_axi_*)  BASE = 0x3300_0000  (4 KB, read-only):
#     32×32 INT32 result tile; row r, col c at BASE + (r*32 + c)*4.
#     Valid after STATUS.done; populated in parallel during ST_DRAIN.

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import Event, RisingEdge

# ---------------------------------------------------------------------------
# Address constants
# ---------------------------------------------------------------------------
CTRL_BASE    = 0x3000_0000   # primary port (s_axi_*)
WS_BASE      = 0x3100_0000   # Weight SRAM  (ws_axi_*)
IF_BASE      = 0x3200_0000   # Ifmap SRAM   (if_axi_*)
OS_BASE      = 0x3300_0000   # Output SRAM  (os_axi_*)

OFFSET_CTRL        = 0x000
OFFSET_STATUS      = 0x004
OFFSET_WEIGHT_TILE = 0x008
OFFSET_NUM_KTILES  = 0x028   # R4: K-tile count for auto-sequence
OFFSET_REQUANT_MULT = 0x030  # R1: Q0.31 read-out requant multiplier
OFFSET_REQUANT_CFG  = 0x034  # R1: [0]=enable, [13:8]=signed shift

CTRL_MODE_WS  = 0b00
CTRL_START    = (1 << 2)
CTRL_INTR_EN  = (1 << 3)
CTRL_SW_RESET = (1 << 4)
CTRL_ACCUM    = (1 << 5)      # R3: drainer K-tile accumulate
CTRL_AUTO_SEQ = (1 << 6)      # R4: controller K-tile auto-sequence

STATUS_DONE_BIT = (1 << 3)
STATUS_BUSY_BIT = (1 << 4)

AXI_RESP_OKAY = 0b00
N = 32  # array size


# ---------------------------------------------------------------------------
# Generic AXI4 helpers  (port selected by prefix string, e.g. "s_axi")
# ---------------------------------------------------------------------------

def _p(dut, prefix, sig):
    """Return dut.<prefix>_<sig>."""
    return getattr(dut, f"{prefix}_{sig}")


async def axi_write(dut, prefix, addr, data, strobe=0xF):
    """Single AXI4 write transaction on <prefix>_* port."""
    _p(dut, prefix, "awvalid").value = 1
    _p(dut, prefix, "awaddr").value  = addr
    _p(dut, prefix, "awid").value    = 0
    _p(dut, prefix, "awlen").value   = 0
    _p(dut, prefix, "awsize").value  = 2
    _p(dut, prefix, "awburst").value = 0b01
    await RisingEdge(dut.clk)
    while not _p(dut, prefix, "awready").value:
        await RisingEdge(dut.clk)
    _p(dut, prefix, "awvalid").value = 0

    _p(dut, prefix, "wvalid").value = 1
    _p(dut, prefix, "wdata").value  = data & 0xFFFF_FFFF
    _p(dut, prefix, "wstrb").value  = strobe
    _p(dut, prefix, "wlast").value  = 1
    await RisingEdge(dut.clk)
    while not _p(dut, prefix, "wready").value:
        await RisingEdge(dut.clk)
    _p(dut, prefix, "wvalid").value = 0
    _p(dut, prefix, "wlast").value  = 0

    _p(dut, prefix, "bready").value = 1
    await RisingEdge(dut.clk)
    while not _p(dut, prefix, "bvalid").value:
        await RisingEdge(dut.clk)
    resp = int(_p(dut, prefix, "bresp").value)
    _p(dut, prefix, "bready").value = 0
    if resp != AXI_RESP_OKAY:
        raise AssertionError(
            f"AXI write SLVERR ({resp:#04b}) at {addr:#010x} on {prefix}"
        )


async def axi_write_burst(dut, prefix, base_addr, data_bytes):
    """Write a byte array via a single AXI4 INCR burst on <prefix>_* port."""
    # Pad to 4-byte boundary
    pad = (-len(data_bytes)) % 4
    data_bytes = bytes(data_bytes) + b'\x00' * pad

    words   = [int.from_bytes(data_bytes[i:i+4], 'little')
               for i in range(0, len(data_bytes), 4)]
    n_beats = len(words)

    _p(dut, prefix, "awvalid").value = 1
    _p(dut, prefix, "awaddr").value  = base_addr
    _p(dut, prefix, "awid").value    = 0
    _p(dut, prefix, "awlen").value   = n_beats - 1
    _p(dut, prefix, "awsize").value  = 2
    _p(dut, prefix, "awburst").value = 0b01
    await RisingEdge(dut.clk)
    while not _p(dut, prefix, "awready").value:
        await RisingEdge(dut.clk)
    _p(dut, prefix, "awvalid").value = 0

    for beat, word in enumerate(words):
        _p(dut, prefix, "wvalid").value = 1
        _p(dut, prefix, "wdata").value  = word
        _p(dut, prefix, "wstrb").value  = 0xF
        _p(dut, prefix, "wlast").value  = 1 if beat == n_beats - 1 else 0
        await RisingEdge(dut.clk)
        while not _p(dut, prefix, "wready").value:
            await RisingEdge(dut.clk)
    _p(dut, prefix, "wvalid").value = 0
    _p(dut, prefix, "wlast").value  = 0

    _p(dut, prefix, "bready").value = 1
    await RisingEdge(dut.clk)
    while not _p(dut, prefix, "bvalid").value:
        await RisingEdge(dut.clk)
    _p(dut, prefix, "bready").value = 0


async def axi_read(dut, prefix, addr):
    """Single AXI4 read on <prefix>_* port; returns 32-bit data."""
    _p(dut, prefix, "arvalid").value = 1
    _p(dut, prefix, "araddr").value  = addr
    _p(dut, prefix, "arid").value    = 0
    _p(dut, prefix, "arlen").value   = 0
    _p(dut, prefix, "arsize").value  = 2
    _p(dut, prefix, "arburst").value = 0b01
    await RisingEdge(dut.clk)
    while not _p(dut, prefix, "arready").value:
        await RisingEdge(dut.clk)
    _p(dut, prefix, "arvalid").value = 0

    _p(dut, prefix, "rready").value = 1
    await RisingEdge(dut.clk)
    while not _p(dut, prefix, "rvalid").value:
        await RisingEdge(dut.clk)
    data = int(_p(dut, prefix, "rdata").value)
    _p(dut, prefix, "rready").value = 0
    return data


async def axi_read_burst(dut, prefix, base_addr, n_words):
    """Read n_words 32-bit words via a single AXI4 burst on <prefix>_* port."""
    _p(dut, prefix, "arvalid").value = 1
    _p(dut, prefix, "araddr").value  = base_addr
    _p(dut, prefix, "arid").value    = 0
    _p(dut, prefix, "arlen").value   = n_words - 1
    _p(dut, prefix, "arsize").value  = 2
    _p(dut, prefix, "arburst").value = 0b01
    await RisingEdge(dut.clk)
    while not _p(dut, prefix, "arready").value:
        await RisingEdge(dut.clk)
    _p(dut, prefix, "arvalid").value = 0

    words = []
    _p(dut, prefix, "rready").value = 1
    while len(words) < n_words:
        await RisingEdge(dut.clk)
        if _p(dut, prefix, "rvalid").value:
            words.append(int(_p(dut, prefix, "rdata").value))
    _p(dut, prefix, "rready").value = 0
    return words


# ---------------------------------------------------------------------------
# Higher-level helpers
# ---------------------------------------------------------------------------

async def reset_dut(dut):
    """Apply synchronous reset for 4 cycles; de-assert all AXI valids."""
    dut.rst.value = 1
    for prefix in ("s_axi", "ws_axi", "if_axi"):
        _p(dut, prefix, "awvalid").value = 0
        _p(dut, prefix, "wvalid").value  = 0
        _p(dut, prefix, "bready").value  = 0
    for prefix in ("s_axi", "os_axi"):
        _p(dut, prefix, "arvalid").value = 0
        _p(dut, prefix, "rready").value  = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def set_weight_tile(dut, tile_idx):
    """Write WEIGHT_TILE CSR to select which tile the Fetcher will stream."""
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_WEIGHT_TILE, tile_idx)


async def start_compute(dut):
    """Write CTRL to trigger computation (start + intr_en)."""
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_CTRL,
                    CTRL_MODE_WS | CTRL_START | CTRL_INTR_EN)


async def wait_for_done(dut, timeout_cycles=4000):
    """Poll STATUS register until done bit is set."""
    for _ in range(timeout_cycles):
        status = await axi_read(dut, "s_axi", CTRL_BASE + OFFSET_STATUS)
        if status & STATUS_DONE_BIT:
            return
        await RisingEdge(dut.clk)
    raise AssertionError(f"Timeout after {timeout_cycles} cycles waiting for STATUS.done")


async def clear_done(dut):
    """Clear STATUS.done via W1C."""
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_STATUS, STATUS_DONE_BIT)


async def write_weight_tile(dut, matrix_np, tile_idx=0):
    """Write a 32×32 INT8 weight matrix into Weight SRAM tile <tile_idx>.

    Each tile occupies 1024 bytes at WS_BASE + tile_idx * 1024.
    """
    assert matrix_np.shape == (N, N), f"Expected ({N},{N}), got {matrix_np.shape}"
    data = matrix_np.astype(np.int8).tobytes()
    dest = WS_BASE + tile_idx * N * N
    await axi_write_burst(dut, "ws_axi", dest, data)


async def write_input_tile(dut, matrix_np):
    """Write a 32×32 INT8 activation matrix into Ifmap SRAM."""
    assert matrix_np.shape == (N, N), f"Expected ({N},{N}), got {matrix_np.shape}"
    data = matrix_np.astype(np.int8).tobytes()
    await axi_write_burst(dut, "if_axi", IF_BASE, data)


async def read_output_tile(dut):
    """Read the 32×32 INT32 result from Output SRAM.

    OutputSramDrainer has a 4 KB (1024-word) read window.  AXI4 arlen is 8-bit
    (max 256 beats/burst), so 4 back-to-back 256-word bursts are used.
    """
    AXI_MAX_BURST = 256
    words  = []
    total  = N * N      # 1024 INT32 words
    offset = 0
    while offset < total:
        n    = min(AXI_MAX_BURST, total - offset)
        addr = OS_BASE + offset * 4
        words += await axi_read_burst(dut, "os_axi", addr, n)
        offset += n
    flat = [np.int32(w if w < 0x8000_0000 else w - 0x1_0000_0000)
            for w in words]
    return np.array(flat, dtype=np.int32).reshape(N, N)


# ---------------------------------------------------------------------------
# Test 1: Weight-Stationary — identity matrices
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_weight_stationary_identity(dut):
    """WS mode: I × I = I (32-bit identity result expected)."""
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    identity = np.eye(N, dtype=np.int8)

    await write_weight_tile(dut, identity, tile_idx=0)
    await write_input_tile(dut, identity)
    await set_weight_tile(dut, 0)
    await start_compute(dut)
    await wait_for_done(dut)

    result   = await read_output_tile(dut)
    expected = np.eye(N, dtype=np.int32)

    mismatch = int(np.sum(result != expected))
    assert mismatch == 0, (
        f"Identity WS test FAILED: {mismatch} mismatches.\n"
        f"result[0:4,0:4]=\n{result[0:4,0:4]}\n"
        f"expected[0:4,0:4]=\n{expected[0:4,0:4]}"
    )
    dut._log.info("test_weight_stationary_identity PASSED")
    await clear_done(dut)


# ---------------------------------------------------------------------------
# Test 2: Weight-Stationary — random small matrix multiply
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_weight_stationary_matmul(dut):
    """WS mode: random INT8 A × B, verified against numpy."""
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    rng = np.random.default_rng(seed=42)
    A = rng.integers(-8, 8, size=(N, N), dtype=np.int8)
    B = rng.integers(-8, 8, size=(N, N), dtype=np.int8)

    await write_weight_tile(dut, B, tile_idx=0)
    await write_input_tile(dut, A)
    await set_weight_tile(dut, 0)
    await start_compute(dut)
    await wait_for_done(dut)

    result   = await read_output_tile(dut)
    expected = A.astype(np.int32) @ B.astype(np.int32)

    mismatch = int(np.sum(result != expected))
    assert mismatch == 0, (
        f"WS matmul FAILED: {mismatch}/{N*N} mismatches.\n"
        f"Max error: {np.max(np.abs(result - expected))}"
    )
    dut._log.info("test_weight_stationary_matmul PASSED")
    await clear_done(dut)


# ---------------------------------------------------------------------------
# Test 2b: R1 read-out requant (INT32 -> INT8 on the os_axi read path)
# ---------------------------------------------------------------------------

def _to_int32(v):
    v &= 0xFFFF_FFFF
    return v - 0x1_0000_0000 if v >= 0x8000_0000 else v


def requant_ref(acc, mult, shift):
    """Python model of OutputSramDrainer.requant_col / firmware gpt2_apply_qmul_i32.

    SRDHM (a*b+2^30)>>31, then rounding-shift-right by -shift, then INT8 clamp.
    """
    acc = _to_int32(acc)
    mult = _to_int32(mult)
    left = shift if shift > 0 else 0
    right = 0 if shift > 0 else -shift
    x = _to_int32(acc << left) if left > 0 else acc
    hi = _to_int32((x * mult + (1 << 30)) >> 31)         # arithmetic >> (floor)
    if right == 0:
        rsr = hi
    else:
        rnd = 1 << (right - 1)
        rsr = (hi + rnd) >> right if hi >= 0 else -(((-hi) + rnd) >> right)
    return max(-128, min(127, rsr))


@cocotb.test()
async def test_readout_requant(dut):
    """R1: os_axi read with requant enabled returns INT8; disabled returns INT32."""
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    rng = np.random.default_rng(seed=7)
    A = rng.integers(-8, 8, size=(N, N), dtype=np.int8)
    B = rng.integers(-8, 8, size=(N, N), dtype=np.int8)

    await write_weight_tile(dut, B, tile_idx=0)
    await write_input_tile(dut, A)
    await set_weight_tile(dut, 0)

    # Requant scale 1/16 = 0.5 * 2^-3  ->  mult = 2^30, shift = -3 (right by 3).
    mult, shift = 0x4000_0000, -3
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_REQUANT_MULT, mult)
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_REQUANT_CFG,
                    1 | ((shift & 0x3F) << 8))            # enable + signed shift

    await start_compute(dut)
    await wait_for_done(dut)

    expected_i32 = A.astype(np.int32) @ B.astype(np.int32)
    expected_rq = np.array(
        [[requant_ref(int(expected_i32[r, c]), mult, shift) for c in range(N)]
         for r in range(N)], dtype=np.int32)

    result_rq = await read_output_tile(dut)              # requant ON
    mism = int(np.sum(result_rq != expected_rq))
    assert mism == 0, (
        f"R1 requant read FAILED: {mism}/{N*N} mismatches.\n"
        f"got[0,0:4]={result_rq[0,0:4]} exp[0,0:4]={expected_rq[0,0:4]}")

    # Disable requant -> raw INT32 must be served (backward-compatible path).
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_REQUANT_CFG, 0)
    result_raw = await read_output_tile(dut)
    mism_raw = int(np.sum(result_raw != expected_i32))
    assert mism_raw == 0, f"R1 rq_en=0 must return raw INT32: {mism_raw} mismatches"

    dut._log.info("test_readout_requant PASSED")
    await clear_done(dut)


# ---------------------------------------------------------------------------
# Test 3: Interrupt assertion and W1C clear
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_interrupt(dut):
    """Verify irq_o asserts when done and intr_en=1, clears on W1C."""
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    identity = np.eye(N, dtype=np.int8)
    await write_weight_tile(dut, identity, tile_idx=0)
    await write_input_tile(dut, identity)
    await set_weight_tile(dut, 0)
    await start_compute(dut)
    await wait_for_done(dut)

    irq = int(dut.irq_o.value)
    assert irq == 1, f"Expected irq_o=1 after done, got {irq}"

    await clear_done(dut)
    await RisingEdge(dut.clk)
    irq = int(dut.irq_o.value)
    assert irq == 0, f"Expected irq_o=0 after W1C clear, got {irq}"

    dut._log.info("test_interrupt PASSED")


# ---------------------------------------------------------------------------
# Test 4: Software reset
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_sw_reset(dut):
    """Verify sw_reset returns FSM to IDLE without completing computation."""
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    identity = np.eye(N, dtype=np.int8)
    await write_weight_tile(dut, identity, tile_idx=0)
    await write_input_tile(dut, identity)
    await set_weight_tile(dut, 0)

    # Start computation
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_CTRL,
                    CTRL_MODE_WS | CTRL_START)

    # After a few cycles, assert sw_reset
    for _ in range(10):
        await RisingEdge(dut.clk)
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_CTRL, CTRL_SW_RESET)
    await RisingEdge(dut.clk)

    status = await axi_read(dut, "s_axi", CTRL_BASE + OFFSET_STATUS)
    state  = status & 0x7
    busy   = (status >> 4) & 0x1
    assert state == 0, f"Expected state=IDLE(0) after sw_reset, got {state}"
    assert busy  == 0, f"Expected busy=0 after sw_reset, got {busy}"

    dut._log.info("test_sw_reset PASSED")


# ---------------------------------------------------------------------------
# Test 5: R4 controller K-tile auto-sequence (M=1)
# ---------------------------------------------------------------------------

async def _count_irq_rising(dut, stop_evt):
    """Background monitor: count rising edges of irq_o (intr_en=1) until stopped.
    With auto-sequence the controller must raise done/IRQ exactly once for the
    whole K-strip — so this should be 1, not K."""
    count = 0
    prev = 0
    while not stop_evt.is_set():
        await RisingEdge(dut.clk)
        cur = int(dut.irq_o.value)
        if cur and not prev:
            count += 1
        prev = cur
    return count


@cocotb.test()
async def test_auto_sequence_matmul(dut):
    """R4: controller walks K K-tiles in HW (M=1), accumulating in the drainer,
    and raises exactly ONE done/IRQ. Verifies row 0 == Σ_k A_k · W_k and that
    only one IRQ fired for the whole K-strip."""
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    K = 3                                   # K-tiles to auto-sequence
    rng = np.random.default_rng(seed=7)

    # K weight tiles (32×32 each) + K activation vectors (32 each), packed one
    # vector per row of the ifmap tile (row k = A_k; rows K..31 unused).
    W = [rng.integers(-8, 8, size=(N, N), dtype=np.int8) for _ in range(K)]
    act = np.zeros((N, N), dtype=np.int8)
    A = [rng.integers(-8, 8, size=(N,), dtype=np.int8) for _ in range(K)]
    for k in range(K):
        act[k, :] = A[k]

    for k in range(K):
        await write_weight_tile(dut, W[k], tile_idx=k)
    await write_input_tile(dut, act)         # packed: sram[k][i] = A_k[i]

    # NUM_KTILES = K, then start in auto-sequence mode (one start, one IRQ).
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_NUM_KTILES, K)

    # Monitor IRQ rising edges across the whole auto-sequenced run.
    stop_evt = Event()
    mon = cocotb.start_soon(_count_irq_rising(dut, stop_evt))

    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_CTRL,
                    CTRL_START | CTRL_AUTO_SEQ | CTRL_INTR_EN)
    await wait_for_done(dut)
    # let the monitor see the final state, then stop it
    for _ in range(4):
        await RisingEdge(dut.clk)
    stop_evt.set()
    irq_pulses = await mon

    result = await read_output_tile(dut)
    ref = np.zeros(N, dtype=np.int32)
    for k in range(K):
        ref += A[k].astype(np.int32) @ W[k].astype(np.int32)

    mismatch = int(np.sum(result[0, :] != ref))
    assert mismatch == 0, (
        f"Auto-seq matmul FAILED: {mismatch}/{N} mismatches in row 0.\n"
        f"result[0,0:6]={result[0,0:6]}\nref[0:6]      ={ref[0:6]}"
    )
    # Exactly one IRQ for the whole K-strip (the point of R4: 1 IRQ/N-tile).
    assert irq_pulses == 1, (
        f"Expected exactly 1 IRQ for {K} K-tiles, saw {irq_pulses}"
    )
    dut._log.info(f"test_auto_sequence_matmul PASSED (K={K}, 1 IRQ, row0 matches)")
    await clear_done(dut)


@cocotb.test()
async def test_auto_sequence_multichunk(dut):
    """R4: two auto-sequence passes accumulate into the same drainer, modelling
    a K-strip that spans more K-tiles than one ifmap pass (e.g. FC2 K=3072 → 3
    chunks). Pass 1 (accum bit=0) overwrites then accumulates within the chunk;
    pass 2 (accum bit=1) accumulates its tile 0 too, so the drainer holds the
    sum over BOTH chunks. Verifies the eff_accumulate override (~first|accum)."""
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    KPC = 2                                  # K-tiles per chunk
    CHUNKS = 2                               # total K = KPC*CHUNKS = 4
    rng = np.random.default_rng(seed=11)
    W = [rng.integers(-8, 8, size=(N, N), dtype=np.int8) for _ in range(KPC * CHUNKS)]
    A = [rng.integers(-8, 8, size=(N,), dtype=np.int8) for _ in range(KPC * CHUNKS)]

    for c in range(CHUNKS):
        # Load this chunk's KPC weight tiles (WS tiles 0..KPC-1) + packed acts.
        act = np.zeros((N, N), dtype=np.int8)
        for k in range(KPC):
            gk = c * KPC + k
            await write_weight_tile(dut, W[gk], tile_idx=k)
            act[k, :] = A[gk]
        await write_input_tile(dut, act)
        await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_NUM_KTILES, KPC)
        # chunk 0: accum bit 0 (tile 0 overwrites); chunk>0: accum bit 1 (carry).
        ctrl = CTRL_START | CTRL_AUTO_SEQ | CTRL_INTR_EN | (CTRL_ACCUM if c > 0 else 0)
        await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_CTRL, ctrl)
        await wait_for_done(dut)
        await clear_done(dut)                # re-arm done; drainer acc_reg persists

    result = await read_output_tile(dut)
    ref = np.zeros(N, dtype=np.int32)
    for gk in range(KPC * CHUNKS):
        ref += A[gk].astype(np.int32) @ W[gk].astype(np.int32)

    mismatch = int(np.sum(result[0, :] != ref))
    assert mismatch == 0, (
        f"Auto-seq multichunk FAILED: {mismatch}/{N} mismatches in row 0.\n"
        f"result[0,0:6]={result[0,0:6]}\nref[0:6]      ={ref[0:6]}"
    )
    dut._log.info("test_auto_sequence_multichunk PASSED "
                  f"({CHUNKS} chunks × {KPC} K-tiles accumulated across passes)")


# ---------------------------------------------------------------------------
# Test 5: Batched M=32 multi-K-tile accumulate  (Phase 1 — batched prefill)
#
# The drainer's R3 K-tile accumulate was M=1 (row-0-only via acc_reg).  Phase 1
# extends it to ALL 32 rows via in-SRAM read-modify-write, so the array can batch
# up to M=32 tokens per weight-load.  This test does a real M=32 matmul
# (A[32x64] @ B[64x32]) split into two K-tiles, accumulated in HARDWARE
# (auto_seq=0 single matmul per K-tile, full diagonal feed = all 32 rows,
# CTRL.accumulate carries the partial), and verifies EVERY one of the 32 output
# rows — not just row 0.  Pre-fix this fails on rows 1..31.
# ---------------------------------------------------------------------------

@cocotb.test()
async def test_batched_m32_ktile_accumulate(dut):
    """M=32 batched matmul, K=64 in two K-tiles, HW accumulate over all 32 rows."""
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    rng = np.random.default_rng(seed=7)
    K = 2 * N                                              # 64 = two K-tiles
    A = rng.integers(-8, 8, size=(N, K), dtype=np.int8)   # [32 x 64] = M=32 token rows
    B = rng.integers(-8, 8, size=(K, N), dtype=np.int8)   # [64 x 32]
    A0, A1 = A[:, 0:N], A[:, N:2 * N]                      # each [32 x 32]
    B0, B1 = B[0:N, :], B[N:2 * N, :]                      # each [32 x 32]

    # K-tile 0 — store (accumulate=0): full-diagonal feed (auto_seq=0 => m1_mode=0)
    await write_weight_tile(dut, B0, tile_idx=0)
    await write_input_tile(dut, A0)
    await set_weight_tile(dut, 0)
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_CTRL,
                    CTRL_MODE_WS | CTRL_START | CTRL_INTR_EN)          # accumulate=0
    await wait_for_done(dut)
    await clear_done(dut)

    # K-tile 1 — accumulate (CTRL.accumulate=1): drainer adds this partial to row m
    await write_weight_tile(dut, B1, tile_idx=1)
    await write_input_tile(dut, A1)
    await set_weight_tile(dut, 1)
    await axi_write(dut, "s_axi", CTRL_BASE + OFFSET_CTRL,
                    CTRL_MODE_WS | CTRL_START | CTRL_INTR_EN | CTRL_ACCUM)  # accumulate=1
    await wait_for_done(dut)

    result   = await read_output_tile(dut)
    expected = A.astype(np.int32) @ B.astype(np.int32)    # [32 x 32], all rows real

    mismatch = int(np.sum(result != expected))
    assert mismatch == 0, (
        f"Batched M=32 2-K-tile accumulate FAILED: {mismatch}/{N*N} mismatches.\n"
        f"Max error: {np.max(np.abs(result - expected))}\n"
        f"result[0:3,0:4]=\n{result[0:3,0:4]}\nexpected[0:3,0:4]=\n{expected[0:3,0:4]}"
    )
    # The pre-fix bug is row-0-only accumulate: explicitly assert a non-zero row.
    row31 = int(np.sum(result[31] != expected[31]))
    assert row31 == 0, (
        f"Row 31 accumulate FAILED (row-0-only drainer bug not fixed): "
        f"result[31,0:4]={result[31,0:4]} expected[31,0:4]={expected[31,0:4]}"
    )
    dut._log.info("test_batched_m32_ktile_accumulate PASSED "
                  "(all 32 rows accumulate across 2 K-tiles)")
    await clear_done(dut)
