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

package(default_visibility = ["//visibility:public"])

genrule(
    name = "lpu_chisel_subsystem_itcm512kb_dtcm512kb_verilog",
    srcs = ["//hdl/chisel/src/soc:LPUChiselSubsystem_ITCM512KB_DTCM512KB.sv"],
    outs = ["LPUChiselSubsystem_ITCM512KB_DTCM512KB.sv"],
    cmd = "cp $< $@; sed -i -e 's/LPUChiselSubsystem_ITCM512KB_DTCM512KB/LPUChiselSubsystem/g' $@",
)

genrule(
    name = "generate_core_file",
    srcs = [
        "lpu_chisel_subsystem_itcm512kb_dtcm512kb.core.tpl",
        ":lpu_chisel_subsystem_itcm512kb_dtcm512kb_verilog",
    ],
    outs = ["lpu_chisel_subsystem_itcm512kb_dtcm512kb.core"],
    cmd = "sed 's|__VERILOG_FILE__|LPUChiselSubsystem_ITCM512KB_DTCM512KB.sv|' $(location lpu_chisel_subsystem_itcm512kb_dtcm512kb.core.tpl) > $@",
)

filegroup(
    name = "rtl_files",
    srcs = glob([
        "*.sv",
        "*.core",
    ]) + [
        ":LPUChiselSubsystem_ITCM512KB_DTCM512KB.sv",
    ],
)
