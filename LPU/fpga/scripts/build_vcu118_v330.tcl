# build_vcu118_v330.tcl — LPU V3.3.0-beta (GEMM_M1 + Shadow Weight Overlap + 128B DMA Coalesce + 4-Bank SPAD + HAS_CACHE=1)
# Target: Xilinx VCU118 (xcvu9p-flga2104-2L-e)
# Key changes vs build_vcu118.tcl (50 MHz v103):
#   1. Uses BRAM ROM LUT 4096x25 in hdl/verilog/fsa/Int32AccUnit.sv (eliminates 19.52 ns div24 path).
#   2. Sets MIG ADDN_UI_CLKOUT1_FREQ_HZ = TARGET_FREQ_MHZ (default 100 MHz; 1200/12 exact 3:1 w/ 300 MHz DDR4 UI).
#   3. Sets ClockFrequencyMhz & SpimClockFrequencyMhz = TARGET_FREQ_MHZ (clk_table / UART / SPI).
#   4. Isolated project dir ./vivado_vcu118_${FREQ}m & outputs lpu_vcu118_v104_${FREQ}mhz.{bit,ltx,mmi}
#      (never overwrites proven 50 MHz v103 build or bitstream!).
#   5. Uses timing-driven Place/PhysOpt/Route directives for 100 MHz closure.
#
# Usage (from /data/namcv10/LPU):
#   # Quick BD + RTL validation only (~30s):
#   vivado -mode batch -nojournal -nolog -source fpga/scripts/build_vcu118_100mhz.tcl -tclargs validate_only
#
#   # Full 100 MHz build:
#   vivado -mode batch -nojournal -nolog -source fpga/scripts/build_vcu118_100mhz.tcl
#
#   # Optional fallback to 75 MHz if 100 MHz has small residual WNS:
#   TARGET_FREQ_MHZ=75 vivado -mode batch -nojournal -nolog -source fpga/scripts/build_vcu118_100mhz.tcl

set max_threads  [expr {[info exists ::env(MAX_THREADS)] && $::env(MAX_THREADS) ne "" ? $::env(MAX_THREADS) : 8}]
set_param general.maxThreads $max_threads

proc envdef {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}

set target_freq  [envdef TARGET_FREQ_MHZ "100"]
set bit_rev      [envdef BIT_REV "v108_beta_hephaestus"]
set build_jobs   [envdef BUILD_JOBS "2"]
set project_name "lpu_vcu118_${bit_rev}_v330_${target_freq}m"
set project_dir  "./vivado_vcu118_${bit_rev}_v330_${target_freq}m"
set part         "xcvu9p-flga2104-2L-e"
set root         [file normalize "."]

set validate_only 0
if {[llength $argv] > 0 && [lindex $argv 0] eq "validate_only"} {
    set validate_only 1
    puts "INFO: build_vcu118_v330.tcl running in VALIDATE_ONLY mode (freq=${target_freq} MHz, jobs=${build_jobs}, maxThreads=${max_threads})"
}

set staged_rel "fpga/build.build_chip_zcu102_bitstream_highmem_rom/com.google.lpu_fpga_chip_zcu102_0.1/synth-vivado/src"
set bazel_bin [envdef BAZEL_BIN "${root}/bazel-bin"]
set bazel_out [envdef BAZEL_OUT "${root}/bazel-out"]

# Auto-discover Bazel k8-fastbuild output base if repo bazel-bin symlink points to container /bazel-cache or k8-opt
if {![file isdirectory "${bazel_bin}/${staged_rel}"]} {
    set _cands [concat \
        [glob -nocomplain "/data/*/.cache/bazel-cache/xdg/bazel/_bazel_*/*/execroot/lpu_hw"] \
        [glob -nocomplain "$::env(HOME)/.cache/bazel/_bazel_*/*/execroot/lpu_hw"]]
    foreach _c $_cands {
        if {[file isdirectory "${_c}/bazel-out/k8-fastbuild/bin/${staged_rel}"]} {
            set _hdl ""
            catch { set _hdl [file readlink "${_c}/hdl"] }
            if {$_hdl eq "${root}/hdl" || $_hdl eq ""} {
                set bazel_out "${_c}/bazel-out"
                set bazel_bin "${_c}/bazel-out/k8-fastbuild/bin"
                puts "INFO: Auto-discovered Bazel outputs at ${bazel_bin}"
                break
            }
        }
    }
}
if {![file isdirectory $bazel_bin]} {
    error "bazel-bin not found at '$bazel_bin'. Set BAZEL_BIN & BAZEL_OUT."
}
if {![file isdirectory $bazel_out]} {
    if {[catch {set _bb_real [file readlink $bazel_bin]}]} { set _bb_real $bazel_bin }
    set bazel_out [file dirname [file dirname $_bb_real]]
}

set gs          [envdef GS_DIR      "${bazel_bin}/${staged_rel}"]
set CHISEL_SV   [envdef CHISEL_SV   "${bazel_bin}/hdl/chisel/src/soc/LPUChiselSubsystemHighmem.sv"]
set AXI2TLUL_SV [envdef AXI2TLUL_SV "${bazel_bin}/hdl/chisel/src/bus/Axi2TLUL.sv"]
set MEMFILE     [envdef MEMFILE     ""]
if {$MEMFILE eq ""} {
    set _mem_cands [lsort [glob -nocomplain "${bazel_out}/k8-fastbuild*/bin/sw/systolic/ddr4_smoke_v84_fpga.vmem"]]
    if {[llength $_mem_cands] == 0} {
        set _mem_cands [lsort [glob -nocomplain "${bazel_out}/k8-opt*/bin/sw/systolic/ddr4_smoke_v84_fpga.vmem"]]
    }
    if {[llength $_mem_cands] == 0} {
        error "ROM image ddr4_smoke_v84_fpga.vmem not found."
    }
    set MEMFILE [lindex $_mem_cands end]
}

foreach {desc path} [list \
        "fusesoc staged src ($gs)" $gs \
        "Chisel subsystem"         $CHISEL_SV \
        "Axi2TLUL.sv"              $AXI2TLUL_SV \
        "ROM image"                $MEMFILE \
        "Recip ROM LUT"            "${root}/hdl/verilog/fsa/recip_lut_4096x25.vh"] {
    if {![file exists $path]} {
        error "Missing build input: $desc -> '$path'."
    }
}

puts "INFO: Building LPU VCU118 @ ${target_freq} MHz (project_dir=${project_dir})"

file delete -force $project_dir
create_project $project_name $project_dir -part $part

set vcu118_boards [get_board_parts -quiet -latest_file_version *vcu118*]
if {[llength $vcu118_boards] == 0} {
    error "VCU118 board_part not found in Vivado."
}
set_property board_part [lindex $vcu118_boards 0] [current_project]
puts "INFO: Using board_part: [get_property board_part [current_project]]"

# ── Block Design: Pure-PL Clock (${target_freq} MHz from MIG MMCM), DDR4 C1, JTAG-to-AXI ──
create_bd_design vcu118_ps_subsystem

set mig [create_bd_cell -type ip -vlnv xilinx.com:ip:ddr4 mig_ddr4_0]
set_property -dict [list \
    CONFIG.C0_DDR4_BOARD_INTERFACE   {ddr4_sdram_c1_083} \
    CONFIG.ADDN_UI_CLKOUT1_FREQ_HZ   $target_freq \
] $mig
catch { set_property CONFIG.C0_CLOCK_BOARD_INTERFACE {default_250mhz_clk1} $mig }

# Export DDR4 physical pins & sys_clk/sys_rst
create_bd_port -dir I sys_rst
connect_bd_net [get_bd_ports sys_rst] [get_bd_pins mig_ddr4_0/sys_rst]

set c0_sys_clk [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:diff_clock_rtl:1.0 c0_sys_clk]
set_property CONFIG.FREQ_HZ {250000000} $c0_sys_clk
connect_bd_intf_net [get_bd_intf_ports c0_sys_clk] [get_bd_intf_pins mig_ddr4_0/C0_SYS_CLK]

create_bd_port -dir O c0_init_calib_complete
connect_bd_net [get_bd_pins mig_ddr4_0/c0_init_calib_complete] [get_bd_ports c0_init_calib_complete]

foreach {port_name dir size} {
    c0_ddr4_act_n      O 1
    c0_ddr4_adr        O 17
    c0_ddr4_ba         O 2
    c0_ddr4_bg         O 1
    c0_ddr4_cke        O 1
    c0_ddr4_odt        O 1
    c0_ddr4_cs_n       O 1
    c0_ddr4_ck_t       O 1
    c0_ddr4_ck_c       O 1
    c0_ddr4_reset_n    O 1
} {
    if {$size == 1} { create_bd_port -dir $dir $port_name } else { create_bd_port -dir $dir -from [expr {$size - 1}] -to 0 $port_name }
    connect_bd_net [get_bd_pins mig_ddr4_0/$port_name] [get_bd_ports $port_name]
}
foreach {port_name size} {
    c0_ddr4_dm_dbi_n 8
    c0_ddr4_dq        64
    c0_ddr4_dqs_c     8
    c0_ddr4_dqs_t     8
} {
    create_bd_port -dir IO -from [expr {$size - 1}] -to 0 $port_name
    connect_bd_net [get_bd_pins mig_ddr4_0/$port_name] [get_bd_ports $port_name]
}

# ${target_freq} MHz system clock & reset
create_bd_port -dir O -type clk fclk_clk0
connect_bd_net [get_bd_pins mig_ddr4_0/addn_ui_clkout1] [get_bd_ports fclk_clk0]

set rst_0 [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_0]
connect_bd_net [get_bd_pins mig_ddr4_0/addn_ui_clkout1] [get_bd_pins rst_0/slowest_sync_clk]
connect_bd_net [get_bd_pins mig_ddr4_0/c0_ddr4_ui_clk_sync_rst] [get_bd_pins rst_0/ext_reset_in]

create_bd_port -dir O -type rst pl_resetn0
connect_bd_net [get_bd_pins rst_0/peripheral_aresetn] [get_bd_ports pl_resetn0]

set rst_mig [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_mig]
connect_bd_net [get_bd_pins mig_ddr4_0/c0_ddr4_ui_clk] [get_bd_pins rst_mig/slowest_sync_clk]
connect_bd_net [get_bd_pins mig_ddr4_0/c0_ddr4_ui_clk_sync_rst] [get_bd_pins rst_mig/ext_reset_in]
connect_bd_net [get_bd_pins rst_mig/peripheral_aresetn] [get_bd_pins mig_ddr4_0/c0_ddr4_aresetn]

# JTAG-to-AXI Master -> debug_host
set jtag_axi [create_bd_cell -type ip -vlnv xilinx.com:ip:jtag_axi jtag_axi_0]
set_property -dict [list CONFIG.PROTOCOL {0} CONFIG.M_AXI_DATA_WIDTH {32}] $jtag_axi
connect_bd_net [get_bd_pins mig_ddr4_0/addn_ui_clkout1] [get_bd_pins jtag_axi_0/aclk]
connect_bd_net [get_bd_pins rst_0/peripheral_aresetn] [get_bd_pins jtag_axi_0/aresetn]

set debug_host_axi [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 debug_host]
set_property -dict [list CONFIG.PROTOCOL {AXI4}] $debug_host_axi
connect_bd_intf_net [get_bd_intf_pins jtag_axi_0/M_AXI] [get_bd_intf_ports debug_host]

# NPU 256-bit DDR4 SmartConnect + 4x 64-bit FSA DDR4 ports -> MIG
set ddr4_smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect ddr4_smc]
set_property -dict [list CONFIG.NUM_SI {5} CONFIG.NUM_MI {1} CONFIG.NUM_CLKS {2}] $ddr4_smc
connect_bd_net [get_bd_pins mig_ddr4_0/addn_ui_clkout1] [get_bd_pins ddr4_smc/aclk]
connect_bd_net [get_bd_pins mig_ddr4_0/c0_ddr4_ui_clk] [get_bd_pins ddr4_smc/aclk1]
connect_bd_net [get_bd_pins rst_0/interconnect_aresetn] [get_bd_pins ddr4_smc/aresetn]

set ddr4_npu_axi [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 ddr4_npu_axi]
set_property -dict [list \
    CONFIG.PROTOCOL {AXI4} CONFIG.DATA_WIDTH {256} CONFIG.ADDR_WIDTH {40} \
    CONFIG.ID_WIDTH {1} CONFIG.HAS_BURST {1} CONFIG.HAS_LOCK {1} \
    CONFIG.HAS_CACHE {1} CONFIG.HAS_QOS {1} \
    CONFIG.NUM_READ_OUTSTANDING {8} CONFIG.NUM_WRITE_OUTSTANDING {8} \
] $ddr4_npu_axi
connect_bd_intf_net [get_bd_intf_ports ddr4_npu_axi] [get_bd_intf_pins ddr4_smc/S00_AXI]

for {set idx 0} {$idx < 4} {incr idx} {
    set s_idx [expr {$idx + 1}]
    set p_name "fsa_ddr_${idx}_axi"
    set fsa_port [create_bd_intf_port -mode Slave -vlnv xilinx.com:interface:aximm_rtl:1.0 $p_name]
    set_property -dict [list \
        CONFIG.PROTOCOL {AXI4} CONFIG.DATA_WIDTH {64} CONFIG.ADDR_WIDTH {40} \
        CONFIG.ID_WIDTH {4} CONFIG.HAS_BURST {1} CONFIG.HAS_LOCK {0} \
        CONFIG.HAS_CACHE {1} CONFIG.HAS_PROT {0} CONFIG.HAS_QOS {0} \
        CONFIG.NUM_READ_OUTSTANDING {8} CONFIG.NUM_WRITE_OUTSTANDING {8} \
    ] $fsa_port
    connect_bd_intf_net [get_bd_intf_ports $p_name] [get_bd_intf_pins ddr4_smc/S0${s_idx}_AXI]
}
connect_bd_intf_net [get_bd_intf_pins ddr4_smc/M00_AXI] [get_bd_intf_pins mig_ddr4_0/C0_DDR4_S_AXI]

set_property CONFIG.ASSOCIATED_BUSIF {debug_host:ddr4_npu_axi:fsa_ddr_0_axi:fsa_ddr_1_axi:fsa_ddr_2_axi:fsa_ddr_3_axi} [get_bd_ports fclk_clk0]

assign_bd_address
foreach seg [get_bd_addr_segs -quiet {ddr4_npu_axi/SEG_mig_ddr4_0_C0_DDR4_ADDRESS_BLOCK}] {
    set_property range 512M $seg
    set_property offset 0xC0000000 $seg
}
for {set idx 0} {$idx < 4} {incr idx} {
    foreach seg [get_bd_addr_segs -quiet "fsa_ddr_${idx}_axi/SEG_mig_ddr4_0_C0_DDR4_ADDRESS_BLOCK"] {
        set_property range 512M $seg
        set_property offset 0xC0000000 $seg
    }
}
foreach seg [get_bd_addr_segs -quiet {jtag_axi_0/Data/SEG_debug_host_Reg}] {
    catch {
        set_property range 4G $seg
        set_property offset 0x00000000 $seg
    }
}
validate_bd_design
save_bd_design
generate_target all [get_files vcu118_ps_subsystem.bd]
make_wrapper -files [get_files ${project_dir}/${project_name}.srcs/sources_1/bd/vcu118_ps_subsystem/vcu118_ps_subsystem.bd] -top
add_files -norecurse [glob ${project_dir}/${project_name}.gen/sources_1/bd/vcu118_ps_subsystem/hdl/*.v]
close_bd_design [get_bd_designs vcu118_ps_subsystem]

# ── RTL Sources ───────────────────────────────────────────────────────────────
set dbg_src "${gs}/pulp-platform_riscv-dbg_0.1_0/pulp_riscv_dbg/src"
foreach f [list dm_pkg.sv dmi_jtag.sv dmi_jtag_tap.sv dmi_cdc.sv dm_csrs.sv dm_mem.sv dm_sba.sv dm_top.sv] {
    read_verilog -sv ${dbg_src}/${f}
}
read_verilog -sv ${gs}/lowrisc_prim_secded_0.1/rtl/prim_secded_pkg.sv
read_verilog -sv ${root}/fpga/rtl/top_pkg.sv
read_verilog -sv ${gs}/lowrisc_prim_mubi_pkg_0.1/rtl/prim_mubi_pkg.sv
read_verilog -sv ${gs}/lowrisc_tlul_headers_0.1/rtl/tlul_pkg.sv
read_verilog -sv ${root}/hdl/verilog/systolic/rtl/systolic_pkg.sv
read_verilog -sv ${gs}/lpuv2_ip_i2c_master_0.1/i2c_master_pkg.sv

foreach f [concat \
    [glob -nocomplain ${gs}/*/*_pkg.sv] \
    [glob -nocomplain ${gs}/*/*/*_pkg.sv] \
    [glob -nocomplain ${gs}/*/*/*/*_pkg.sv]] {
    if {[string match "*com.google.lpu_systolic*" $f]} { continue }
    if {[llength [get_files -quiet [file tail $f]]] == 0} { read_verilog -sv $f }
}

read_verilog -sv ${CHISEL_SV}
read_verilog -sv ${AXI2TLUL_SV}
read_verilog -sv ${root}/fpga/ip/sram/Sram.sv
read_verilog -sv ${root}/fpga/ip/sram/SramFpga.sv
read_verilog -sv ${root}/fpga/rtl/chip_vcu118.sv
read_verilog -sv ${root}/fpga/rtl/lpu_soc.sv
read_verilog -sv ${root}/fpga/rtl/tlul128_to_axi4_32bit_bridge.sv
read_verilog -sv ${root}/fpga/rtl/tlul128_to_axi4_256bit_bridge.sv
read_verilog -sv ${root}/fpga/rtl/ddr4_axi_mux.sv
read_verilog -sv ${root}/fpga/rtl/fsa_wide_dma.sv
read_verilog -sv ${root}/fpga/rtl/fsa_ktile_sequencer.sv
read_verilog -sv ${root}/fpga/rtl/axi_sys_demux.sv
read_verilog -sv ${root}/fpga/rtl/axi4_arb2_128.sv
read_verilog -sv ${root}/fpga/rtl/fsa_epilogue_engine.sv
read_verilog -sv ${root}/fpga/rtl/autoboot.sv
read_verilog -sv ${root}/fpga/rtl/clk_table.sv

foreach f [glob -nocomplain ${root}/hdl/verilog/fsa/*.sv ${root}/hdl/verilog/fsa/*.v] {
    read_verilog -sv $f
}
foreach f [concat \
    [glob -nocomplain ${gs}/*/*.sv]    [glob -nocomplain ${gs}/*/*.v] \
    [glob -nocomplain ${gs}/*/*/*.sv]  [glob -nocomplain ${gs}/*/*/*.v] \
    [glob -nocomplain ${gs}/*/*/*/*.sv] [glob -nocomplain ${gs}/*/*/*/*.v]] {
    if {[string match "*ddr4_stub*" $f]} { continue }
    if {[string match "*com.google.lpu_systolic*" $f]} { continue }
    if {[llength [get_files -quiet [file tail $f]]] == 0} { catch { read_verilog -sv $f } }
}

add_files -fileset constrs_1 ${root}/fpga/pins_vcu118.xdc
add_files -fileset constrs_1 ${root}/fpga/vcu118_impl.xdc
set_property USED_IN {implementation} [get_files ${root}/fpga/vcu118_impl.xdc]
set_property include_dirs [list \
    ${gs}/lowrisc_prim_assert_0.1/rtl \
    ${gs}/lowrisc_prim_secded_0.1/rtl \
    ${gs}/lowrisc_prim_util_memload_0/rtl \
    ${gs}/lowrisc_prim_fifo_0/rtl \
    ${root}/hdl/verilog/fsa \
    ${root}/fpga/rtl \
] [get_filesets sources_1]

set_property top chip_vcu118 [get_filesets sources_1]
set_property generic [list \
    "ClockFrequencyMhz=${target_freq}" \
    "SpimClockFrequencyMhz=${target_freq}" \
    "MemInitFile=$MEMFILE" \
    "BootAddr=268435456" \
    "EnableAutoboot=1" \
    "ItcmSizeKBytes=1024" \
    "DtcmSizeKBytes=1024" \
] [get_filesets sources_1]

# Bypass ASIC latch+LUT ClockGate on FPGA to run rvv_core on the single mmcm_clkout1 tree
# (eliminates -3.576 ns cascaded clock skew and TIMING-14 critical warnings on VU9P).
set_property verilog_define [list "FPGA_BYPASS_ICG=1"] [get_filesets sources_1]

set_msg_config -id {[Synth 8-4445]} -new_severity ERROR

if {$validate_only} {
    puts "INFO: VALIDATE_ONLY (${target_freq} MHz) — exiting after BD validation."
    close_project
    exit 0
}

# Timing-driven implementation settings for 100 MHz closure on VU9P
set_property STEPS.SYNTH_DESIGN.TCL.PRE [file normalize ${root}/fpga/scripts/limit_threads_pre.tcl] [get_runs synth_1]
set_property STEPS.OPT_DESIGN.TCL.PRE   [file normalize ${root}/fpga/scripts/limit_threads_pre.tcl] [get_runs impl_1]
set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE                Explore           [get_runs impl_1]
set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE              Explore           [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.IS_ENABLED               true              [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE           AggressiveExplore [get_runs impl_1]
set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE              AggressiveExplore [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED    true              [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE Explore          [get_runs impl_1]

puts "INFO: Launching impl_1 -to_step write_bitstream (freq=${target_freq} MHz, jobs=${build_jobs}, maxThreads=${max_threads})"
launch_runs impl_1 -to_step write_bitstream -jobs $build_jobs
wait_on_run impl_1

set status [get_property STATUS [get_runs impl_1]]
puts "=== impl_1 status (${target_freq} MHz): $status ==="

open_run [get_runs impl_1]
set rpt_timing "${project_dir}/timing_${target_freq}mhz_summary.rpt"
set rpt_util   "${project_dir}/util_${target_freq}mhz.rpt"
report_timing_summary -delay_type min_max -max_paths 10 -file $rpt_timing
report_utilization -file $rpt_util

set wns "N/A"; set whs "N/A"; set tns "N/A"; set ths "N/A"
catch { set wns [get_property STATS.WNS [get_runs impl_1]] }
catch { set whs [get_property STATS.WHS [get_runs impl_1]] }
catch { set tns [get_property STATS.TNS [get_runs impl_1]] }
catch { set ths [get_property STATS.THS [get_runs impl_1]] }
puts [format "=== TIMING (%s MHz): WNS=%s ns, TNS=%s ns, WHS=%s ns, THS=%s ns ===" $target_freq $wns $tns $whs $ths]
puts "  Reports: $rpt_timing | $rpt_util"

set tag "lpu_vcu118_${bit_rev}_v330_${target_freq}mhz"
set bit_file [get_property DIRECTORY [get_runs impl_1]]/chip_vcu118.bit
set ltx_file [get_property DIRECTORY [get_runs impl_1]]/chip_vcu118.ltx
if {[file exists $bit_file]} {
    file copy -force $bit_file ${root}/${tag}.bit
    puts "SUCCESS: ${root}/${tag}.bit"
    if {[file exists $ltx_file]} {
        file copy -force $ltx_file ${root}/${tag}.ltx
        puts "SUCCESS: ${root}/${tag}.ltx"
    }
    write_mem_info -force ${root}/${tag}.mmi
    puts "SUCCESS: ${root}/${tag}.mmi"
} else {
    puts "ERROR: bitstream not found at $bit_file"
}
close_project
exit
