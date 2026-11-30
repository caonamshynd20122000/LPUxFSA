# Copyright 2026 Google LLC
# Tcl script to generate the Zynq UltraScale+ Block Design for ZCU102.

set project_name "zynq_bd_temp"
set project_dir "./zynq_bd_temp"

# Create a temporary project
create_project -force $project_name $project_dir -part xczu9eg-ffvb1156-2-e
set_property board_part xilinx.com:zcu102:part0:3.4 [current_project]

# Create Block Design
create_bd_design "zynq_ps_subsystem"

# Create and configure Zynq UltraScale+ PS IP
set zynq_ultra_ps_e_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]

# Apply ZCU102 Board Preset (configures clocks, DDR, and MIOs)
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e -config {apply_board_preset "1" }  [get_bd_cells zynq_ultra_ps_e_0]

# Enable PL Clocks: FCLK_CLK0 = 100 MHz
set_property -dict [list CONFIG.PSU__FPGA_PL0_ENABLE {1} CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100}] [get_bd_cells zynq_ultra_ps_e_0]

# Disable default AXI interfaces to keep it minimal
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {0} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__M_AXI_GP2 {0}] [get_bd_cells zynq_ultra_ps_e_0]

# Create interface ports for external world
create_bd_port -dir O -type clk fclk_clk0
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_ports fclk_clk0]

create_bd_port -dir O -type rst pl_resetn0
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_ports pl_resetn0]

# Save and validate
validate_bd_design
save_bd_design

# Generate the targets (RTL, etc.)
generate_target all [get_files zynq_ps_subsystem.bd]

# Export the BD for FuseSoC
# We'll export the Verilog netlist and the wrapper.
file copy -force ${project_dir}/${project_name}.gen/sources_1/bd/zynq_ps_subsystem/synth/zynq_ps_subsystem.v fpga/zynq_ps_subsystem.v
file copy -force ${project_dir}/${project_name}.gen/sources_1/bd/zynq_ps_subsystem/hdl/zynq_ps_subsystem_wrapper.v fpga/zynq_ps_subsystem_wrapper.v

close_project
# cleanup
# file delete -force $project_dir
