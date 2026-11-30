# Copyright 2024 Google LLC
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

load("@lpu_hw//rules:chisel.bzl", "chisel_cc_library", "chisel_library")

package(default_visibility = ["//visibility:public"])

chisel_library(
    name = "matcha",
    srcs = [
        "Axi2Sram.scala",
        "Crossbar.scala",
        "LPU.scala",
        "MatchaParameters.scala",
    ],
    deps = [
        "//hdl/chisel/src/bus:bus",
        "//hdl/chisel/src/common:common",
        "//hdl/chisel/src/lpu:clock_gate",
        "//hdl/chisel/src/lpu:lpu",
        "//hdl/chisel/src/lpu:lpu_base",
    ],
)

chisel_cc_library(
    name = "lpu_cc_library",
    chisel_lib = ":matcha",
    emit_class = "matcha.EmitLPU",
    module_name = "LPU",
    verilog_deps = [
        "//hdl/verilog:sram_1rw_256x256",
        "//hdl/verilog:sram_1rw_256x288",
    ],
    extra_outs = [
        "VLPU_parameters.h",
    ],
    vopts = [
        "-DUSE_GENERIC",
    ],
)

chisel_cc_library(
    name = "lpu_scalar_cc_library",
    chisel_lib = ":matcha",
    emit_class = "matcha.EmitLPU",
    module_name = "LPUScalar",
    verilog_deps = [
        "//hdl/verilog:sram_1rw_256x256",
        "//hdl/verilog:sram_1rw_256x288",
    ],
    verilog_file_path = "LPUScalar.sv",
    gen_flags = [
        "--enableVector=False",
        "--moduleName=LPUScalar",
    ],
    extra_outs = [
        "VLPUScalar_parameters.h",
    ],
    vopts = [
        "-DUSE_GENERIC",
    ],
)

chisel_cc_library(
    name = "lpu_mini_cc_library",
    chisel_lib = ":matcha",
    emit_class = "matcha.EmitLPU",
    module_name = "LPUMini",
    verilog_deps = [
        "//hdl/verilog:sram_1rw_256x256",
        "//hdl/verilog:sram_1rw_256x288",
    ],
    verilog_file_path = "LPUMini.sv",
    gen_flags = [
        "--enableFetchL0=False",
        "--fetchDataBits=128",
        "--lsuDataBits=128",
        "--enableVector=False",
        "--moduleName=LPUMini",
    ],
    extra_outs = [
        "VLPUMini_parameters.h",
    ],
    vopts = [
        "-DUSE_GENERIC",
    ],
)

chisel_cc_library(
    name = "crossbar_cc_library",
    chisel_lib = ":matcha",
    emit_class = "matcha.EmitCrossbar",
    module_name = "Crossbar",
)
