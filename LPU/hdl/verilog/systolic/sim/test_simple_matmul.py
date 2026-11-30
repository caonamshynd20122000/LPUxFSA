# Copyright 2024 Google LLC
#
# Cocotb test: simple 4×4 logical matmul on the 32×32 WS systolic array RTL.
#
# Strategy:
#   - Embed a 4×4 matrix in the top-left corner of 32×32 zero matrices.
#   - Load into the real RTL, run LOAD_WEIGHTS + COMPUTE, read back OUTPUT_BUF.
#   - Verify against numpy, then save all data to matmul_result.json.
#
# Run:
#   cd hdl/verilog/systolic/sim
#   make MODULE=test_simple_matmul
#   python3 visualize_matmul.py

import json
import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge

# ── AXI memory map ────────────────────────────────────────────────────────────
BASE_ADDR          = 0x3000_0000
OFFSET_CTRL        = 0x000
OFFSET_STATUS      = 0x004
OFFSET_WEIGHT_BASE = 0x400
OFFSET_INPUT_BASE  = 0x800
OFFSET_OUTPUT_BASE = 0xC00

CTRL_START       = (1 << 2)
CTRL_INTR_EN     = (1 << 3)
STATUS_DONE_BIT  = (1 << 3)
AXI_RESP_OKAY    = 0
N                = 32


# ── AXI helpers ───────────────────────────────────────────────────────────────

async def axi_write(dut, addr, data, strobe=0xF):
    dut.s_axi_awvalid.value = 1
    dut.s_axi_awaddr.value  = addr
    dut.s_axi_awid.value    = 0
    dut.s_axi_awlen.value   = 0
    dut.s_axi_awsize.value  = 2
    dut.s_axi_awburst.value = 0b01
    await RisingEdge(dut.clk)
    while not dut.s_axi_awready.value:
        await RisingEdge(dut.clk)
    dut.s_axi_awvalid.value = 0

    dut.s_axi_wvalid.value = 1
    dut.s_axi_wdata.value  = data & 0xFFFF_FFFF
    dut.s_axi_wstrb.value  = strobe
    dut.s_axi_wlast.value  = 1
    await RisingEdge(dut.clk)
    while not dut.s_axi_wready.value:
        await RisingEdge(dut.clk)
    dut.s_axi_wvalid.value = 0
    dut.s_axi_wlast.value  = 0

    dut.s_axi_bready.value = 1
    await RisingEdge(dut.clk)
    while not dut.s_axi_bvalid.value:
        await RisingEdge(dut.clk)
    dut.s_axi_bready.value = 0


async def axi_write_burst(dut, base_addr, data_bytes):
    while len(data_bytes) % 4:
        data_bytes += b'\x00'
    words   = [int.from_bytes(data_bytes[i:i+4], 'little') for i in range(0, len(data_bytes), 4)]
    n_beats = len(words)

    dut.s_axi_awvalid.value = 1
    dut.s_axi_awaddr.value  = base_addr
    dut.s_axi_awid.value    = 0
    dut.s_axi_awlen.value   = n_beats - 1
    dut.s_axi_awsize.value  = 2
    dut.s_axi_awburst.value = 0b01
    await RisingEdge(dut.clk)
    while not dut.s_axi_awready.value:
        await RisingEdge(dut.clk)
    dut.s_axi_awvalid.value = 0

    for beat_idx, word in enumerate(words):
        dut.s_axi_wvalid.value = 1
        dut.s_axi_wdata.value  = word
        dut.s_axi_wstrb.value  = 0xF
        dut.s_axi_wlast.value  = 1 if beat_idx == n_beats - 1 else 0
        await RisingEdge(dut.clk)
        while not dut.s_axi_wready.value:
            await RisingEdge(dut.clk)
    dut.s_axi_wvalid.value = 0
    dut.s_axi_wlast.value  = 0

    dut.s_axi_bready.value = 1
    await RisingEdge(dut.clk)
    while not dut.s_axi_bvalid.value:
        await RisingEdge(dut.clk)
    dut.s_axi_bready.value = 0


async def axi_read_burst(dut, base_addr, n_words):
    dut.s_axi_arvalid.value = 1
    dut.s_axi_araddr.value  = base_addr
    dut.s_axi_arid.value    = 0
    dut.s_axi_arlen.value   = n_words - 1
    dut.s_axi_arsize.value  = 2
    dut.s_axi_arburst.value = 0b01
    await RisingEdge(dut.clk)
    while not dut.s_axi_arready.value:
        await RisingEdge(dut.clk)
    dut.s_axi_arvalid.value = 0

    words = []
    dut.s_axi_rready.value = 1
    while len(words) < n_words:
        await RisingEdge(dut.clk)
        if dut.s_axi_rvalid.value:
            words.append(int(dut.s_axi_rdata.value))
    dut.s_axi_rready.value = 0
    return words


async def reset_dut(dut):
    dut.rst.value = 1
    for sig in [dut.s_axi_awvalid, dut.s_axi_wvalid, dut.s_axi_bready,
                dut.s_axi_arvalid, dut.s_axi_rready]:
        sig.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst.value = 0
    await RisingEdge(dut.clk)


async def wait_for_done(dut, timeout_cycles=512):
    for _ in range(timeout_cycles):
        await axi_write(dut, BASE_ADDR + OFFSET_CTRL, 0)  # dummy; just need a read
        # Use a read instead
        dut.s_axi_arvalid.value = 1
        dut.s_axi_araddr.value  = BASE_ADDR + OFFSET_STATUS
        dut.s_axi_arid.value    = 0
        dut.s_axi_arlen.value   = 0
        dut.s_axi_arsize.value  = 2
        dut.s_axi_arburst.value = 0b01
        await RisingEdge(dut.clk)
        while not dut.s_axi_arready.value:
            await RisingEdge(dut.clk)
        dut.s_axi_arvalid.value = 0
        dut.s_axi_rready.value  = 1
        await RisingEdge(dut.clk)
        while not dut.s_axi_rvalid.value:
            await RisingEdge(dut.clk)
        status = int(dut.s_axi_rdata.value)
        dut.s_axi_rready.value = 0
        if status & STATUS_DONE_BIT:
            return
        await RisingEdge(dut.clk)
    raise RuntimeError("Timeout waiting for done")


async def read_output_matrix(dut):
    AXI_MAX_BURST = 256
    words  = []
    total  = N * N
    offset = 0
    while offset < total:
        n    = min(AXI_MAX_BURST, total - offset)
        addr = BASE_ADDR + OFFSET_OUTPUT_BASE + offset * 4
        words += await axi_read_burst(dut, addr, n)
        offset += n
    flat = [np.int32(w if w < 0x8000_0000 else w - 0x1_0000_0000) for w in words]
    return np.array(flat, dtype=np.int32).reshape(N, N)


# ── Test ──────────────────────────────────────────────────────────────────────

@cocotb.test()
async def test_simple_4x4_matmul(dut):
    """
    Embed a hand-crafted 4×4 matmul in the top-left of 32×32 zero matrices.
    Verify RTL output against numpy, then save all data to matmul_result.json.

    4×4 values chosen to be small enough to trace by hand:
      A_small = [[1, 2, 0, 1],    B_small = [[2, 0, 1, 1],
                 [3, 0, 1, 2],               [0, 1, 2, 0],
                 [0, 1, 3, 1],               [1, 3, 0, 1],
                 [2, 1, 0, 2]]               [1, 0, 1, 2]]
    """
    clock = Clock(dut.clk, 10, units="ns")
    cocotb.start_soon(clock.start())
    await reset_dut(dut)

    # ── define small matrices ──────────────────────────────────────────────────
    A_small = np.array([[1, 2, 0, 1],
                        [3, 0, 1, 2],
                        [0, 1, 3, 1],
                        [2, 1, 0, 2]], dtype=np.int8)

    B_small = np.array([[2, 0, 1, 1],
                        [0, 1, 2, 0],
                        [1, 3, 0, 1],
                        [1, 0, 1, 2]], dtype=np.int8)

    K = A_small.shape[0]  # logical dimension = 4

    # Embed in 32×32 (remaining entries stay zero from buffer init)
    A_full = np.zeros((N, N), dtype=np.int8)
    B_full = np.zeros((N, N), dtype=np.int8)
    A_full[:K, :K] = A_small
    B_full[:K, :K] = B_small

    C_ref_small = A_small.astype(np.int32) @ B_small.astype(np.int32)  # 4×4 reference
    C_ref_full  = A_full.astype(np.int32)  @ B_full.astype(np.int32)   # 32×32 reference

    dut._log.info(f"A (4×4 logical):\n{A_small}")
    dut._log.info(f"B (4×4 logical):\n{B_small}")
    dut._log.info(f"C = A@B reference:\n{C_ref_small}")

    # ── load buffers ──────────────────────────────────────────────────────────
    await axi_write_burst(dut, BASE_ADDR + OFFSET_WEIGHT_BASE, B_full.tobytes())
    await axi_write_burst(dut, BASE_ADDR + OFFSET_INPUT_BASE,  A_full.tobytes())

    # ── start (WS mode = bits[1:0]=00, start = bit[2]) ────────────────────────
    ctrl_val = CTRL_START | CTRL_INTR_EN
    await axi_write(dut, BASE_ADDR + OFFSET_CTRL, ctrl_val)

    # ── wait for done ─────────────────────────────────────────────────────────
    await wait_for_done(dut)

    # ── read back output ──────────────────────────────────────────────────────
    C_hw_full = await read_output_matrix(dut)
    C_hw_small = C_hw_full[:K, :K]

    dut._log.info(f"RTL output (4×4 top-left):\n{C_hw_small}")

    # ── verify ────────────────────────────────────────────────────────────────
    mismatches = int(np.sum(C_hw_full != C_ref_full))
    assert mismatches == 0, (
        f"FAILED: {mismatches} mismatches\n"
        f"RTL result (4×4):\n{C_hw_small}\n"
        f"Expected  (4×4):\n{C_ref_small}"
    )
    dut._log.info("PASSED — RTL output matches numpy reference")

    # ── per-step intermediate results: ALL N steps mirroring the RTL FSM ────────
    # The RTL always runs N compute steps (one per output row) over the full
    # N×N arrays regardless of the logical K×K sub-matrix size.
    step_results = []
    for m in range(N):
        row = [int(sum(int(B_full[k, j]) * int(A_full[m, k]) for k in range(N)))
               for j in range(N)]
        step_results.append(row)

    # ── save results for visualizer ───────────────────────────────────────────
    payload = {
        "K":             K,
        "N":             N,
        "A_small":       A_small.tolist(),
        "B_small":       B_small.tolist(),
        "A_full":        A_full.tolist(),
        "B_full":        B_full.tolist(),
        "C_ref_small":   C_ref_small.tolist(),
        "C_hw_small":    C_hw_small.tolist(),
        "step_results":  step_results,   # N×N: C[m][j] captured at RTL step m
        "match":         mismatches == 0,
    }
    with open("matmul_result.json", "w") as f:
        json.dump(payload, f, indent=2)
    dut._log.info("Saved matmul_result.json  →  run: python3 visualize_matmul.py")
