# Copyright 2023 Google LLC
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

genrule(
    name = "matcha_lpu_verilog",
    srcs = [
        "//hdl/chisel/src/matcha:LPU.sv",
        "//hdl/chisel/src/matcha:Crossbar.sv",
        "//hdl/verilog:ClockGate.sv",
        "//hdl/verilog:Sram_1rw_256x256.v",
        "//hdl/verilog:Sram_1rwm_256x288.v",
    ],
    outs = [
        "lpu.sv",
        "crossbar.sv",
        "ClockGate.sv",
        "Sram_1rw_256x256.v",
        "Sram_1rwm_256x288.v",
    ],
    # Prepend extra definition on LPU.v for DV. Collect other verilog files
    # to the GenDir so they can be referenced by lpu.core.
    cmd = """
    echo "\\`define STOP_COND 0
\\`define PRINTF_COND 0
\\`define ASSERT_VERBOSE_COND 0
" > $(location lpu.sv)
    cat $(location //hdl/chisel/src/matcha:LPU.sv) >> $(location lpu.sv)
    echo "\\`define STOP_COND 0
\\`define PRINTF_COND 0
\\`define ASSERT_VERBOSE_COND 0
" > $(location crossbar.sv)
    cat $(location //hdl/chisel/src/matcha:Crossbar.sv) >> $(location crossbar.sv)
    cp -f $(location //hdl/verilog:ClockGate.sv) $(location ClockGate.sv)
    cp -f $(location //hdl/verilog:Sram_1rw_256x256.v) $(location Sram_1rw_256x256.v)
    cp -f $(location //hdl/verilog:Sram_1rwm_256x288.v) $(location Sram_1rwm_256x288.v)
    """,
    visibility = ["//visibility:public"],
)

# Generate lpu.core from this template so it can sit at the same GenDir as
# the RTL files.
genrule(
    name = "lpu_core",
    srcs = [
        "crossbar.core.in",
        "lpu.core.in",
        "matcha_lpu_verilog",
    ],
    outs = [
        "crossbar.core",
        "lpu.core",
    ],
    cmd = """
    cp -f $(location lpu.core.in) $(location lpu.core)
    cp -f $(location crossbar.core.in) $(location crossbar.core)
    """,
    visibility = ["//visibility:public"],
)
