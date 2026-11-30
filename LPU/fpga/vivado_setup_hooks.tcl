# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

## Elevate warning for not finding file for readmemh to ERROR.
set_msg_config -id {[Synth 8-4445]} -new_severity ERROR

set workroot [pwd]
puts "--- DEBUG: HELLO FROM HOOK. workroot=$workroot ---"

# Build the Zynq PS Block Design from scratch rather than loading from a file.
#
# Loading an external .bd via add_files triggers [filemgmt 20-1381] (overlap
# with the project directory).  Creating the BD with create_bd_design places it
# inside the project so make_wrapper works without the IPI restriction error.
# This mirrors the v44.tcl BD setup: PS + SmartConnect + AXI GPIO + AXI UART
# Lite + debug_host external AXI master port.
create_bd_design "zynq_ps_subsystem"

# PS: enable FCLK0 + M_AXI_HPM0_FPD (32-bit)
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
set_property -dict [list \
    CONFIG.PSU__FPGA_PL0_ENABLE                {1}   \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {100} \
    CONFIG.PSU__USE__M_AXI_GP0                 {1}   \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH            {32}  \
    CONFIG.PSU__USE__M_AXI_GP1                 {0}   \
    CONFIG.PSU__USE__M_AXI_GP2                 {0}   \
] $ps
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
               [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]

# proc_sys_reset
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_0
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]   [get_bd_pins rst_0/slowest_sync_clk]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_pins rst_0/ext_reset_in]

# SmartConnect: 1 PS master → 3 slaves (AXI GPIO, AXI UART Lite, debug_host)
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc
set_property CONFIG.NUM_SI {1} [get_bd_cells axi_smc]
set_property CONFIG.NUM_MI {3} [get_bd_cells axi_smc]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]   [get_bd_pins axi_smc/aclk]
connect_bd_net [get_bd_pins rst_0/interconnect_aresetn]   [get_bd_pins axi_smc/aresetn]
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] \
                    [get_bd_intf_pins axi_smc/S00_AXI]

# AXI GPIO (32-bit all-input) at 0xA0000000 — gpio_in feeds PS heartbeat/diag
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio axi_gpio_0
set_property -dict [list \
    CONFIG.C_GPIO_WIDTH {32} \
    CONFIG.C_ALL_INPUTS {1}  \
    CONFIG.C_IS_DUAL    {0}  \
] [get_bd_cells axi_gpio_0]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins axi_gpio_0/s_axi_aclk]
connect_bd_net [get_bd_pins rst_0/peripheral_aresetn]   [get_bd_pins axi_gpio_0/s_axi_aresetn]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M00_AXI] [get_bd_intf_pins axi_gpio_0/S_AXI]
create_bd_port -dir I -from 31 -to 0 gpio_in
connect_bd_net [get_bd_pins axi_gpio_0/gpio_io_i] [get_bd_ports gpio_in]

# AXI UART Lite at 0xA0010000 — NPU UART TX routed to PS for relay
create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite axi_uartlite_0
set_property -dict [list \
    CONFIG.C_BAUDRATE   {115200} \
    CONFIG.C_DATA_BITS  {8}      \
    CONFIG.C_USE_PARITY {0}      \
] [get_bd_cells axi_uartlite_0]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins axi_uartlite_0/s_axi_aclk]
connect_bd_net [get_bd_pins rst_0/peripheral_aresetn]   [get_bd_pins axi_uartlite_0/s_axi_aresetn]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M01_AXI] [get_bd_intf_pins axi_uartlite_0/S_AXI]
create_bd_port -dir I npu_uart_tx
connect_bd_net [get_bd_pins axi_uartlite_0/rx] [get_bd_ports npu_uart_tx]

# debug_host external AXI master port — window into NPU crossbar at 0xA8000000
set debug_host_port [create_bd_intf_port -mode Master \
    -vlnv xilinx.com:interface:aximm_rtl:1.0 debug_host]
set_property -dict [list CONFIG.PROTOCOL {AXI4}] $debug_host_port
connect_bd_intf_net [get_bd_intf_pins axi_smc/M02_AXI] [get_bd_intf_ports debug_host]

# Address map
assign_bd_address
set_property offset 0xA0000000 \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_axi_gpio_0_Reg}]
set_property range 4K \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_axi_gpio_0_Reg}]
set_property offset 0xA0010000 \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_axi_uartlite_0_Reg}]
set_property range 64K \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_axi_uartlite_0_Reg}]
set_property offset 0xA8000000 \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_debug_host_Reg}]
set_property range 128M \
    [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_debug_host_Reg}]

# FCLK and PL reset external ports
create_bd_port -dir O -type clk fclk_clk0
set_property CONFIG.ASSOCIATED_BUSIF {debug_host} [get_bd_ports fclk_clk0]
set_property CONFIG.FREQ_HZ \
    [get_property CONFIG.FREQ_HZ [get_bd_pins axi_smc/aclk]] \
    [get_bd_intf_ports debug_host]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]    [get_bd_ports fclk_clk0]
create_bd_port -dir O -type rst pl_resetn0
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_ports pl_resetn0]

# Validate, save, generate synthesis targets, and add wrapper to fileset
validate_bd_design
save_bd_design
set bd_file [get_files zynq_ps_subsystem.bd]
generate_target all $bd_file
set bd_wrapper [make_wrapper -files $bd_file -top]
add_files -norecurse $bd_wrapper

# Fix up MemInitFile path if it's relative to the execroot but we are in a subdirectory
# This is common in Bazel builds where FuseSoC runs in a subdirectory of the sandbox.
set generics [get_property generic [get_filesets sources_1]]
set new_generics [list]
set changed 0
foreach g $generics {
    if {[regexp {MemInitFile=\"?([^\"]*)\"?} $g match val]} {
        if {$val != "" && ![file exists $val]} {
            # Search for the file in parent directories (up to 10 levels)
            set search_root $workroot
            set found 0
            for {set i 0} {$i < 10} {incr i} {
                set search_root [file dirname $search_root]
                if {[file exists [file join $search_root $val]]} {
                    set val [file normalize [file join $search_root $val]]
                    set found 1
                    break
                }
            }
            if {$found} {
                set changed 1
            }
        }
        # Re-quote the value for the generic property
        lappend new_generics "MemInitFile=\"$val\""
    } else {
        lappend new_generics $g
    }
}
if {$changed} {
    set_property generic $new_generics [get_filesets sources_1]
}

# Synthesis retiming: required to close 100 MHz timing on long paths in the
# NPU crossbar / RISC-V pipeline (WNS=-2.874 without retiming).
set_property STEPS.SYNTH_DESIGN.ARGS.RETIMING true [get_runs synth_1]

# Aggressive implementation strategy: needed because activating the DDR clock
# domain (v49+) adds routing pressure that stalls the default router.
set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE         ExploreWithRemap    [get_runs impl_1]
set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE       AltSpreadLogic_high [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE   AggressiveExplore   [get_runs impl_1]
set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE       AggressiveExplore   [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true             [get_runs impl_1]

# Register the pre-optimization hooks (pin check, pblocks, etc.)
set_property STEPS.OPT_DESIGN.TCL.PRE "${workroot}/vivado_pre_opt_hooks.tcl" [get_runs impl_1]

# If we see the Xilinx DDR core, register the post-bitstream hook to stitch the calibration FW.
if {[file exists "${workroot}/src/xilinx_ddr4_0_0.1_0"]} {
    set_property STEPS.WRITE_BITSTREAM.TCL.POST "${workroot}/vivado_hook_write_bitstream_post.tcl" [get_runs impl_1]
}
