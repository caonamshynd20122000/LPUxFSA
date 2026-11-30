# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

load("@lpu_hw//rules:chisel.bzl", "chisel_binary", "chisel_cc_library", "chisel_library")
load("@lpu_hw//rules:coco_tb.bzl", "verilator_cocotb_model")

package(default_visibility = ["//visibility:public"])

load(
    "//tests/cocotb:build_defs.bzl",
    "VERILATOR_BUILD_ARGS",
)

chisel_library(
    name = "crossbar_config_lib",
    srcs = [
        "CrossbarConfig.scala",
        "SoCRecords.scala",
        "SoCChiselConfig.scala",
        "TlulSram.scala",
    ],
    deps = [
        "//hdl/chisel/src/bus",
        "//hdl/chisel/src/lpu:lpu_params",
        "//hdl/chisel/src/lpu:srams",
        "//hdl/chisel/src/lpu:lpu_scalar",
    ],
)

chisel_binary(
    name = "validate_crossbar_config",
    main_class = "lpu.soc.CrossbarConfigValidator",
    deps = [":crossbar_config_lib"],
)

chisel_library(
    name = "lpu_xbar_lib",
    srcs = ["LPUXbar.scala"],
    deps = [
        ":crossbar_config_lib",
        "//hdl/chisel/src/bus",
        "//hdl/chisel/src/lpu",
        "//hdl/chisel/src/lpu:lpu_params",
    ],
)

chisel_cc_library(
    name = "lpu_xbar_cc_library",
    chisel_lib = ":lpu_xbar_lib",
    emit_class = "lpu.soc.LPUXbarEmitter",
    module_name = "LPUXbar",
)

chisel_cc_library(
    name = "lpu_xbar_testharness_cc_library",
    chisel_lib = ":lpu_xbar_lib",
    emit_class = "lpu.soc.LPUXbarEmitter",
    module_name = "LPUXbarTestHarness",
    gen_flags = ["--enableTestHarness"],
)

verilator_cocotb_model(
    name = "lpu_xbar_testharness_model",
    cflags = VERILATOR_BUILD_ARGS,
    hdl_toplevel = "LPUXbarTestHarness",
    trace = True,
    verilog_source = ":lpu_xbar_testharness_cc_library_emit_verilog",
    deps = [
        "//hdl/verilog:sram_backdoor",
    ],
)

chisel_library(
    name = "lpu_chisel_subsystem_lib",
    srcs = ["LPUChiselSubsystem.scala"],
    deps = [
        ":crossbar_config_lib",
        ":lpu_xbar_lib",
        "//hdl/chisel/src/bus",
        "//hdl/chisel/src/common:library",
        "//hdl/chisel/src/lpu",
        "//hdl/chisel/src/lpu:lpu_params",
    ],
)

chisel_cc_library(
    name = "lpu_chisel_subsystem_cc_library",
    chisel_lib = ":lpu_chisel_subsystem_lib",
    emit_class = "lpu.soc.LPUChiselSubsystemEmitter",
    module_name = "LPUChiselSubsystem",
)


verilator_cocotb_model(
    name = "lpu_chisel_subsystem_model",
    cflags = VERILATOR_BUILD_ARGS,
    hdl_toplevel = "LPUChiselSubsystem",
    trace = True,
    verilog_source = "//hdl/chisel/src/soc:LPUChiselSubsystem.sv",
    deps = [
        "//hdl/verilog:sram_backdoor",
    ],
)

chisel_cc_library(
    name = "lpu_chisel_subsystem_testharness_cc_library",
    chisel_lib = ":lpu_chisel_subsystem_lib",
    emit_class = "lpu.soc.LPUChiselSubsystemEmitter",
    module_name = "LPUChiselSubsystemTestHarness",
    gen_flags = ["--enableTestHarness"],
)

verilator_cocotb_model(
    name = "lpu_chisel_subsystem_testharness_model",
    cflags = VERILATOR_BUILD_ARGS,
    hdl_toplevel = "LPUChiselSubsystemTestHarness",
    trace = True,
    verilog_source = ":lpu_chisel_subsystem_testharness_cc_library_emit_verilog",
    deps = [
        "//hdl/verilog:sram_backdoor",
    ],
)

# Highmem defined to be 1024kB itcm and 1024kB dtcm at this time.
# CSR base address set to 0x200000 for highmem or any non default itcm size
# (default itcm size is itcm 8 / dtcm 32)
chisel_cc_library(
    name = "lpu_chisel_subsystem_highmem_cc_library",
    chisel_lib = ":lpu_chisel_subsystem_lib",
    emit_class = "lpu.soc.LPUChiselSubsystemEmitter",
    module_name = "LPUChiselSubsystemHighmem",
    gen_flags = [
        "--itcmSizeKBytes",
        "1024",
        "--dtcmSizeKBytes",
        "256",
    ],
)

chisel_cc_library(
    name = "lpu_chisel_subsystem_itcm512kb_dtcm512kb_cc_library",
    chisel_lib = ":lpu_chisel_subsystem_lib",
    emit_class = "lpu.soc.LPUChiselSubsystemEmitter",
    module_name = "LPUChiselSubsystem_ITCM512KB_DTCM512KB",
    gen_flags = [
        "--itcmSizeKBytes",
        "512",
        "--dtcmSizeKBytes",
        "512",
    ],
)

chisel_cc_library(
    name = "lpu_chisel_subsystem_highmem_testharness_cc_library",
    chisel_lib = ":lpu_chisel_subsystem_lib",
    emit_class = "lpu.soc.LPUChiselSubsystemEmitter",
    module_name = "LPUChiselSubsystemHighmemTestHarness",
    gen_flags = [
        "--enableTestHarness",
        "--itcmSizeKBytes",
        "1024",
        "--dtcmSizeKBytes",
        "1024",
    ],
)

verilator_cocotb_model(
    name = "lpu_chisel_subsystem_highmem_testharness_model",
    cflags = VERILATOR_BUILD_ARGS,
    hdl_toplevel = "LPUChiselSubsystemHighmemTestHarness",
    trace = True,
    verilog_source = ":lpu_chisel_subsystem_highmem_testharness_cc_library_emit_verilog",
    deps = [
        "//hdl/verilog:sram_backdoor",
    ],
)
