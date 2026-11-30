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

`ifndef LPU_RVVI_AGENT_PKG_SV
`define LPU_RVVI_AGENT_PKG_SV

`include "uvm_pkg.sv"
`include "lpu_macros.sv"
`include "lpu_rvvi_monitor_if.sv"

//----------------------------------------------------------------------------
// Package: lpu_rvvi_agent_pkg
// Description: Package holding rvvi agent component.
//----------------------------------------------------------------------------
package lpu_rvvi_agent_pkg;

    import uvm_pkg::*;

    //macros & types
    `include "lpu_rvvi_types.sv"

    //transaction
    `include "lpu_rvvi_transaction.sv"
    `include "lpu_rvvi_decode_transaction.sv"
    `include "lpu_rv32i_transaction.sv"  //Integer Instruction Set
    `include "lpu_rv32v_transaction.sv"  //Vector Operations
    `include "lpu_rv32f_transaction.sv"  //Single-Precision Floating-Point
    `include "lpu_rv32m_transaction.sv"  //Integer Multiplication and Division
    `include "lpu_rv32zicsr_transaction.sv"  //Control and Status Register(CSR) Instructions
    `include "lpu_rv32zbb_transaction.sv"  // bit_manipulation Instructions
    `include "lpu_rv32zifencei_transaction.sv"  // Instruction-Fetch Fence
    //monitor
    `include "lpu_rvvi_monitor.sv"

    //coverage component
    `include "lpu_cov.sv"

    // component part
    `include "lpu_rvvi_agent.sv"

endpackage: lpu_rvvi_agent_pkg

`endif  // lpu_RVVI_AGENT_PKG_SV
