// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// File list for LPU UVM Testbench compilation

// Defines
+define+USE_GENERIC

// --- Include Directories ---
+incdir+./common
+incdir+./common/lpu_axi_master
+incdir+./common/lpu_axi_slave
+incdir+./common/lpu_irq
+incdir+./common/transaction_item
+incdir+./common/rvvi
+incdir+./common/cosim
+incdir+./env
+incdir+./tests
+incdir+./tb
+incdir+../../

// --- Source Files ---

// Backdoor DPI
../../hdl/verilog/sram_backdoor.cc

// Interfaces
./common/lpu_axi_master/lpu_axi_master_if.sv
./common/lpu_axi_slave/lpu_axi_slave_if.sv
./common/lpu_irq/lpu_irq_if.sv
./common/cosim/lpu_cosim_dpi_if.sv

// UVM Packages (in dependency order)
./common/memory_map_pkg.sv
./common/transaction_item/transaction_item_pkg.sv
./common/lpu_axi_master/lpu_axi_master_agent_pkg.sv
./common/lpu_axi_slave/lpu_axi_slave_agent_pkg.sv
./common/lpu_irq/lpu_irq_agent_pkg.sv
./common/cosim/lpu_rvvi_agent_pkg.sv
./common/cosim/lpu_cosim_checker_pkg.sv
./env/lpu_env_pkg.sv
./tests/lpu_test_pkg.sv

// Top-Level Testbench
./tb/lpu_tb_top.sv
