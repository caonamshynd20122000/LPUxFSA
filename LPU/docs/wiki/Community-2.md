# Community-2
*167 nodes*

## Key Nodes
- **LPU.scala** (degree 33) — `hdl/chisel/src/matcha/LPU.scala`
- **TileLinkUL.scala** (degree 18) — `hdl/chisel/src/bus/TileLinkUL.scala`
- **DmaEngine.scala** (degree 12) — `hdl/chisel/src/bus/DmaEngine.scala`
- **Spi2TLUL.scala** (degree 8) — `hdl/chisel/src/bus/Spi2TLUL.scala`
- **DmaEngineSpec** (degree 8) — `hdl/chisel/src/bus/DmaEngineTest.scala`
- **RvvInterface.scala** (degree 7) — `hdl/chisel/src/lpu/rvv/RvvInterface.scala`
- **FloatCore.scala** (degree 7) — `hdl/chisel/src/lpu/float/FloatCore.scala`
- **SpiMaster.scala** (degree 7) — `hdl/chisel/src/bus/SpiMaster.scala`
- **CrossbarConfig.scala** (degree 6) — `hdl/chisel/src/soc/CrossbarConfig.scala`
- **RvvCore.scala** (degree 5) — `hdl/chisel/src/lpu/rvv/RvvCore.scala`
- **FloatCoreInterface.scala** (degree 5) — `hdl/chisel/src/lpu/float/FloatCoreInterface.scala`
- **FloatInstruction** (degree 5) — `hdl/chisel/src/lpu/float/FloatCoreInterface.scala`
- **TlulSocketM1.scala** (degree 5) — `hdl/chisel/src/bus/TlulSocketM1.scala`
- **SecdedEncoderTestbench.scala** (degree 5) — `hdl/chisel/src/bus/SecdedEncoderTestbench.scala`
- **LPUChiselSubsystem.scala** (degree 5) — `hdl/chisel/src/soc/LPUChiselSubsystem.scala`

## Connections from top node: LPU.scala
- `contains` [EXTRACTED] → **LPU** ([[Community-2]]) @ `hdl/chisel/src/matcha/LPU.scala`
- `contains` [EXTRACTED] → **EmitLPU** ([[Community-2]]) @ `hdl/chisel/src/matcha/LPU.scala`
- `imports` [EXTRACTED] → **Core.scala** ([[Community-2]]) @ `hdl/chisel/src/lpu/Core.scala`
- `imports` [EXTRACTED] → **RvvInterface.scala** ([[Community-2]]) @ `hdl/chisel/src/lpu/rvv/RvvInterface.scala`
- `imports` [EXTRACTED] → **RvvCore.scala** ([[Community-2]]) @ `hdl/chisel/src/lpu/rvv/RvvCore.scala`
- `imports` [EXTRACTED] → **Lsu.scala** ([[Community-12]]) @ `hdl/chisel/src/lpu/scalar/Lsu.scala`
- `imports` [EXTRACTED] → **Decode.scala** ([[Community-24]]) @ `hdl/chisel/src/lpu/scalar/Decode.scala`
- `imports` [EXTRACTED] → **Csr.scala** ([[Community-46]]) @ `hdl/chisel/src/lpu/scalar/Csr.scala`
- `imports` [EXTRACTED] → **SCore.scala** ([[Community-2]]) @ `hdl/chisel/src/lpu/scalar/SCore.scala`
- `imports` [EXTRACTED] → **FloatCoreInterface.scala** ([[Community-2]]) @ `hdl/chisel/src/lpu/float/FloatCoreInterface.scala`
