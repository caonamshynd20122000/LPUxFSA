# Community-3
*162 nodes*

## Key Nodes
- **vdecode.h** (degree 42) — `tests/verilator_sim/lpu/vdecode.h`
- **sysc_tb.h** (degree 33) — `tests/verilator_sim/sysc_tb.h`
- **valu.h** (degree 18) — `tests/verilator_sim/lpu/valu.h`
- **VAlu()** (degree 18) — `tests/verilator_sim/lpu/valu.h`
- **lpu_cfg.h** (degree 12) — `tests/verilator_sim/lpu/lpu_cfg.h`
- **fifo.h** (degree 11) — `tests/verilator_sim/fifo.h`
- **sdata()** (degree 10) — `tests/verilator_sim/lpu/vdecode.h`
- **core_if.h** (degree 10) — `tests/verilator_sim/lpu/core_if.h`
- **memory_if.h** (degree 9) — `tests/verilator_sim/lpu/memory_if.h`
- **util.h** (degree 8) — `tests/verilator_sim/util.h`
- **vencodeop.h** (degree 7) — `tests/verilator_sim/lpu/vencodeop.h`
- **debug_if.h** (degree 6) — `tests/verilator_sim/lpu/debug_if.h`
- **core_tb.cc** (degree 6) — `tests/verilator_sim/lpu/core_tb.cc`
- **vldst_tb.cc** (degree 6) — `tests/verilator_sim/lpu/vldst_tb.cc`
- **vst_tb.cc** (degree 6) — `tests/verilator_sim/lpu/vst_tb.cc`

## Connections from top node: vdecode.h
- `imports` [EXTRACTED] → **vencodeop.h** ([[Community-3]]) @ `tests/verilator_sim/lpu/vdecode.h`
- `contains` [EXTRACTED] → **VDecode()** ([[Community-3]]) @ `tests/verilator_sim/lpu/vdecode.h`
- `contains` [EXTRACTED] → **VDecodeBits** ([[Community-3]]) @ `hdl/chisel/src/lpu/vector/VDecode.scala`
- `contains` [EXTRACTED] → **VDecodeCmdq** ([[Community-3]]) @ `hdl/chisel/src/lpu/vector/VDecode.scala`
- `contains` [EXTRACTED] → **VDecodeActive** ([[Community-3]]) @ `hdl/chisel/src/lpu/vector/VDecode.scala`
- `contains` [EXTRACTED] → **VDecodeActive2** ([[Community-3]]) @ `hdl/chisel/src/lpu/vector/VDecode.scala`
- `contains` [EXTRACTED] → **VAddr** ([[Community-3]]) @ `hdl/chisel/src/lpu/vector/VDecode.scala`
- `contains` [EXTRACTED] → **VAddrTag** ([[Community-3]]) @ `hdl/chisel/src/lpu/vector/VDecode.scala`
- `contains` [EXTRACTED] → **SAddrData** ([[Community-3]]) @ `hdl/chisel/src/lpu/vector/VDecode.scala`
- `contains` [EXTRACTED] → **sdata()** ([[Community-3]]) @ `tests/verilator_sim/lpu/vdecode.h`
