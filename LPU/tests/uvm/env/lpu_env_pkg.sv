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

//----------------------------------------------------------------------------
// Package: lpu_env_pkg
// Description: Package for the LPU UVM Environment.
//----------------------------------------------------------------------------
package lpu_env_pkg;

  import uvm_pkg::*;
  `include "uvm_macros.svh"

  // Import agent packages
  import lpu_axi_master_agent_pkg::*;
  import lpu_axi_slave_agent_pkg::*;
  import lpu_irq_agent_pkg::*;
  import lpu_rvvi_agent_pkg::*;
  import lpu_cosim_checker_pkg::*;

  //--------------------------------------------------------------------------
  // Class: lpu_env
  //--------------------------------------------------------------------------
  class lpu_env extends uvm_env;
    `uvm_component_utils(lpu_env)

    // Agent and Checker Handles
    lpu_axi_master_agent m_master_agent; // Drives DUT Slave Port
    lpu_axi_slave_agent  m_slave_agent;  // Responds to DUT Master Port
    lpu_irq_agent        m_irq_agent;    // Drives IRQ/Control Signals
    lpu_rvvi_agent       m_rvvi_agent;   // Passive agent for RVVI
    lpu_cosim_checker    m_cosim_checker; // Manages co-simulation against MPACT simulator

    // Constructor
    function new(string name = "lpu_env", uvm_component parent = null);
      super.new(name, parent);
    endfunction : new

    // Build phase: Create agent instances
    virtual function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      `uvm_info(get_type_name(), "Build phase starting", UVM_MEDIUM)

      // Create the components
      m_master_agent = lpu_axi_master_agent::type_id::create("m_master_agent", this);
      m_slave_agent  = lpu_axi_slave_agent::type_id::create("m_slave_agent", this);
      m_irq_agent    = lpu_irq_agent::type_id::create("m_irq_agent", this);
      m_rvvi_agent   = lpu_rvvi_agent::type_id::create("m_rvvi_agent", this);
      m_cosim_checker = lpu_cosim_checker::type_id::create("m_cosim_checker", this);

      `uvm_info(get_type_name(), "Build phase finished", UVM_MEDIUM)
    endfunction : build_phase

    // Connect phase: Connect components if needed (e.g., monitors later)
    virtual function void connect_phase(uvm_phase phase);
      super.connect_phase(phase);
    endfunction : connect_phase

  endclass : lpu_env

endpackage : lpu_env_pkg
