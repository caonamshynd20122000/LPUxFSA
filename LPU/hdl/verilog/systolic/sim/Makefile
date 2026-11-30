# Copyright 2024 Google LLC
#
# Cocotb/Verilator Makefile for AXISystolicWrapper
# Usage:
#   cd hdl/verilog/systolic/sim
#   make                        # run all tests with Verilator
#   make SIM=icarus             # run with Icarus Verilog
#   make WAVES=1                # enable VCD waveform dump
#   make TESTCASE=test_interrupt # run a single test

SIM            ?= verilator
TOPLEVEL_LANG  ?= verilog
TOPLEVEL       ?= AXISystolicWrapper
MODULE         ?= tb_systolic_cocotb

# Source files — order matters: package first, then leaves, then top
VERILOG_SOURCES := \
    $(abspath ../rtl/systolic_pkg.sv) \
    $(abspath ../rtl/pe.sv) \
    $(abspath ../rtl/systolic_array_32x32.sv) \
    $(abspath ../rtl/systolic_controller.sv) \
    $(abspath ../rtl/axi_systolic_wrapper.sv)

# Verilator-specific flags
ifeq ($(SIM),verilator)
  COMPILE_ARGS += --sv +incdir+$(abspath ../rtl) -Wno-UNOPTFLAT -Wno-WIDTH
  ifeq ($(WAVES),1)
    COMPILE_ARGS += --trace
  endif
endif

# Prefer the active environment's cocotb-config; allow local overrides.
COCOTB_BIN      ?= $(shell command -v cocotb-config)
COCOTB_PYPATH   ?= $(shell python3 -c 'import site; print(site.getsitepackages()[0])')

# PYTHONPATH: cocotb dist-packages + repo root (for shared test utilities)
export PYTHONPATH := $(COCOTB_PYPATH):$(abspath ../..)

include $(shell PYTHONPATH=$(COCOTB_PYPATH) $(COCOTB_BIN) --makefiles)/Makefile.sim
