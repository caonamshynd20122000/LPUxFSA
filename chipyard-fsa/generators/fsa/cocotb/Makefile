# ==============================================================================
# Makefile for Cocotb Simulation of AXI4FSA (32x32 INT8)
# ==============================================================================

# Simulator selection
SIM ?= verilator
TOPLEVEL_LANG ?= verilog

# Directory containing generated SystemVerilog collateral
GEN_DIR = /data/namcv10/chipyard-fsa/sims/verilator/generated-src/chipyard.harness.TestHarness.FSA32X32Int8Config/gen-collateral

# Exact minimal list of Verilog/SystemVerilog sources required by AXI4FSA
VERILOG_SOURCES = \
    $(GEN_DIR)/AXI4FSA.sv \
    $(GEN_DIR)/AccumulationSRAM.sv \
    $(GEN_DIR)/Accumulator.sv \
    $(GEN_DIR)/CMP.sv \
    $(GEN_DIR)/DMA.sv \
    $(GEN_DIR)/Decoder.sv \
    $(GEN_DIR)/Ehr.sv \
    $(GEN_DIR)/FSA.sv \
    $(GEN_DIR)/InputDelayer.sv \
    $(GEN_DIR)/InputDelayer_1.sv \
    $(GEN_DIR)/InstructionMerger.sv \
    $(GEN_DIR)/InstructionMerger_1.sv \
    $(GEN_DIR)/Int32AccUnit.sv \
    $(GEN_DIR)/Int32CmpUnit.sv \
    $(GEN_DIR)/Int8MacUnit.sv \
    $(GEN_DIR)/LoadQueue.sv \
    $(GEN_DIR)/MatrixControlFSM.sv \
    $(GEN_DIR)/MatrixEngineController.sv \
    $(GEN_DIR)/OutputDelayer.sv \
    $(GEN_DIR)/PE.sv \
    $(GEN_DIR)/Queue256_UInt32.sv \
    $(GEN_DIR)/Queue2_DMAInstruction.sv \
    $(GEN_DIR)/Queue2_RegMapperOutput.sv \
    $(GEN_DIR)/Queue2_UInt128.sv \
    $(GEN_DIR)/Queue8_MatrixInstruction.sv \
    $(GEN_DIR)/RequestPartitioner.sv \
    $(GEN_DIR)/ScratchPadSRAM.sv \
    $(GEN_DIR)/Semaphores.sv \
    $(GEN_DIR)/StoreQueue.sv \
    $(GEN_DIR)/SystolicArray.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_0.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_1.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_10.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_11.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_12.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_13.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_14.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_15.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_1_0.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_2.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_2_0.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_3.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_3_0.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_4.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_5.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_6.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_7.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_8.sv \
    $(GEN_DIR)/banks_subBanks_sram_mem_9.sv \
    $(GEN_DIR)/chipyard.harness.TestHarness.FSA32X32Int8Config.top.mems.v \
    $(GEN_DIR)/ram_256x32.sv \
    $(GEN_DIR)/ram_2x102.sv \
    $(GEN_DIR)/ram_2x128.sv \
    $(GEN_DIR)/ram_2x33.sv \
    $(GEN_DIR)/ram_8x48.sv

# Top-level DUT and Cocotb Python test module
TOPLEVEL = AXI4FSA
MODULE = test_fsa_int8

# Verilator compilation and runtime flags
EXTRA_ARGS += --trace --trace-fst --trace-structs -Wno-fatal

# Include standard Cocotb simulation rules
include $(shell cocotb-config --makefiles)/Makefile.sim