"""
Unit tests for fpga/scripts/weight_loader.tcl and weight_loader_lib.tcl.

Tests run offline (no hardware, no tclsh required).  Three layers:
  1. File-existence / structure  — RED until the .tcl files are created.
  2. TCL constant/structure validation — grep the .tcl source for required
     literals and proc definitions.
  3. Pure-logic spec — Python mirrors of the TCL helper procs; these define
     the algorithm contract and are always CI-runnable.

Run with:  pytest fpga/scripts/tests/test_weight_loader.py -v
"""

import os
import re
import struct
import tempfile
import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

HERE        = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(HERE, "..")
LOADER_TCL  = os.path.join(SCRIPTS_DIR, "weight_loader.tcl")
LIB_TCL     = os.path.join(SCRIPTS_DIR, "weight_loader_lib.tcl")


def _read_tcl(path: str) -> str:
    with open(path) as f:
        return f.read()


# ===========================================================================
# 1. File-existence (RED until files are created)
# ===========================================================================

def test_weight_loader_tcl_exists():
    assert os.path.isfile(LOADER_TCL), f"Missing: {LOADER_TCL}"


def test_weight_loader_lib_tcl_exists():
    assert os.path.isfile(LIB_TCL), f"Missing: {LIB_TCL}"


# ===========================================================================
# 2. TCL structure / constant validation
# ===========================================================================

def test_default_debug_host_pl_ddr_base_is_0x4c0000000():
    src = _read_tcl(LIB_TCL)
    assert "0x4C0000000" in src, \
        "LIB must define default debug-host PL-DDR base 0x4C0000000"


def test_default_chunk_size_is_1mb():
    src = _read_tcl(LIB_TCL)
    assert "1048576" in src, "LIB must define default CHUNK_SIZE of 1048576"


def test_lib_exports_wl_parse_args():
    src = _read_tcl(LIB_TCL)
    assert re.search(r"proc\s+wl_parse_args\b", src), \
        "LIB must define proc wl_parse_args"


def test_lib_exports_wl_calc_chunks():
    src = _read_tcl(LIB_TCL)
    assert re.search(r"proc\s+wl_calc_chunks\b", src), \
        "LIB must define proc wl_calc_chunks"


def test_lib_exports_wl_calc_chunk_params():
    src = _read_tcl(LIB_TCL)
    assert re.search(r"proc\s+wl_calc_chunk_params\b", src), \
        "LIB must define proc wl_calc_chunk_params"


def test_lib_exports_wl_bytes_to_le32():
    src = _read_tcl(LIB_TCL)
    assert re.search(r"proc\s+wl_bytes_to_le32\b", src), \
        "LIB must define proc wl_bytes_to_le32"


def test_lib_exports_wl_read_boundary_words():
    src = _read_tcl(LIB_TCL)
    assert re.search(r"proc\s+wl_read_boundary_words\b", src), \
        "LIB must define proc wl_read_boundary_words"


def test_loader_sources_lib():
    src = _read_tcl(LOADER_TCL)
    assert re.search(r"source\s+.*weight_loader_lib\.tcl", src), \
        "weight_loader.tcl must source weight_loader_lib.tcl"


def test_loader_calls_connect():
    src = _read_tcl(LOADER_TCL)
    assert re.search(r"\bconnect\b", src), \
        "weight_loader.tcl must call 'connect' (xsdb)"


def test_loader_calls_disconnect():
    src = _read_tcl(LOADER_TCL)
    assert re.search(r"\bdisconnect\b", src), \
        "weight_loader.tcl must call 'disconnect' (xsdb)"


def test_loader_calls_dow():
    src = _read_tcl(LOADER_TCL)
    assert re.search(r"\bdow\b", src), \
        "weight_loader.tcl must call 'dow' for JTAG download"


def test_loader_delegates_arg_parsing():
    src = _read_tcl(LOADER_TCL)
    assert "wl_parse_args" in src, \
        "weight_loader.tcl must delegate arg parsing to wl_parse_args"


def test_loader_validates_bin_file_exists():
    src = _read_tcl(LOADER_TCL)
    assert re.search(r"file\s+exists", src), \
        "weight_loader.tcl must guard against missing binary file"


def test_loader_has_inter_chunk_delay():
    src = _read_tcl(LOADER_TCL)
    # 'after N' is the TCL/xsdb sleep; required to avoid PS DAP wedge on ZCU102
    assert re.search(r"\bafter\s+\d+", src), \
        "weight_loader.tcl must use 'after N' inter-chunk delay (DAP drain)"


def test_loader_accepts_bin_flag():
    src = _read_tcl(LOADER_TCL)
    assert "--bin" in src, "weight_loader.tcl must accept --bin flag"


def test_loader_accepts_base_addr_flag():
    src = _read_tcl(LOADER_TCL)
    assert "--base-addr" in src, "weight_loader.tcl must accept --base-addr flag"


def test_loader_accepts_chunk_size_flag():
    src = _read_tcl(LOADER_TCL)
    assert "--chunk-size" in src, "weight_loader.tcl must accept --chunk-size flag"


def test_loader_accepts_verify_flag():
    src = _read_tcl(LOADER_TCL)
    assert "--verify" in src, "weight_loader.tcl must accept --verify flag"


def test_loader_holds_core_reset():
    src = _read_tcl(LOADER_TCL)
    assert "CORE_CSR_DBG" in src
    assert "0x400200000" in src
    assert "CORE_RESET_AND_GATE" in src


# ===========================================================================
# 3. Pure-logic spec (Python mirrors of TCL procs)
# ===========================================================================

# --- wl_calc_chunks ---

def _calc_chunks(bin_size: int, chunk_size: int) -> int:
    if bin_size == 0:
        return 0
    return (bin_size + chunk_size - 1) // chunk_size


def test_calc_chunks_exact_multiple():
    assert _calc_chunks(4 * 1024 * 1024, 1 * 1024 * 1024) == 4


def test_calc_chunks_not_multiple():
    assert _calc_chunks(4 * 1024 * 1024 + 1, 1 * 1024 * 1024) == 5


def test_calc_chunks_less_than_one():
    assert _calc_chunks(512 * 1024, 1 * 1024 * 1024) == 1


def test_calc_chunks_exactly_one():
    assert _calc_chunks(1 * 1024 * 1024, 1 * 1024 * 1024) == 1


def test_calc_chunks_zero():
    assert _calc_chunks(0, 1 * 1024 * 1024) == 0


def test_calc_chunks_gpt2_weights():
    # gpt2_weights.bin = 163_015_680 bytes, 1 MB chunks → 156 chunks
    assert _calc_chunks(163_015_680, 1_048_576) == 156


# --- wl_calc_chunk_params ---

def _calc_chunk_params(idx: int, bin_size: int, chunk_size: int):
    offset = idx * chunk_size
    length = min(chunk_size, bin_size - offset)
    return offset, length


def test_chunk_params_first():
    off, ln = _calc_chunk_params(0, 4 * 1024 * 1024, 1 * 1024 * 1024)
    assert off == 0
    assert ln == 1024 * 1024


def test_chunk_params_middle():
    off, ln = _calc_chunk_params(2, 4 * 1024 * 1024, 1 * 1024 * 1024)
    assert off == 2 * 1024 * 1024
    assert ln == 1024 * 1024


def test_chunk_params_last_exact():
    off, ln = _calc_chunk_params(3, 4 * 1024 * 1024, 1 * 1024 * 1024)
    assert off == 3 * 1024 * 1024
    assert ln == 1024 * 1024


def test_chunk_params_last_partial():
    sz = 4 * 1024 * 1024 + 300
    off, ln = _calc_chunk_params(4, sz, 1 * 1024 * 1024)
    assert off == 4 * 1024 * 1024
    assert ln == 300


def test_chunk_params_single_small_file():
    off, ln = _calc_chunk_params(0, 512 * 1024, 1 * 1024 * 1024)
    assert off == 0
    assert ln == 512 * 1024


# --- wl_bytes_to_le32 ---

def _bytes_to_le32(b: bytes) -> int:
    assert len(b) == 4
    return struct.unpack("<I", b)[0]


def test_le32_zeros():
    assert _bytes_to_le32(b"\x00\x00\x00\x00") == 0


def test_le32_deadbeef():
    assert _bytes_to_le32(b"\xEF\xBE\xAD\xDE") == 0xDEADBEEF


def test_le32_cafebabe():
    assert _bytes_to_le32(b"\xBE\xBA\xFE\xCA") == 0xCAFEBABE


def test_le32_lsb_only():
    assert _bytes_to_le32(b"\x01\x00\x00\x00") == 1


def test_le32_msb_byte():
    assert _bytes_to_le32(b"\x00\x00\x00\x01") == 0x01000000


# --- wl_read_boundary_words ---

def _read_boundary_words(path: str):
    with open(path, "rb") as f:
        first = struct.unpack("<I", f.read(4))[0]
        f.seek(-4, 2)
        last = struct.unpack("<I", f.read(4))[0]
    return first, last


def test_boundary_words_known():
    data = b"\xAA\xBB\xCC\xDD" + b"\x00" * 8 + b"\x11\x22\x33\x44"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
        f.write(data)
        path = f.name
    try:
        first, last = _read_boundary_words(path)
        assert first == 0xDDCCBBAA
        assert last  == 0x44332211
    finally:
        os.unlink(path)


def test_boundary_words_four_byte_file():
    data = b"\x12\x34\x56\x78"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
        f.write(data)
        path = f.name
    try:
        first, last = _read_boundary_words(path)
        assert first == last == 0x78563412
    finally:
        os.unlink(path)


def test_boundary_words_two_words():
    data = b"\x01\x00\x00\x00" + b"\x02\x00\x00\x00"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
        f.write(data)
        path = f.name
    try:
        first, last = _read_boundary_words(path)
        assert first == 1 and last == 2
    finally:
        os.unlink(path)
