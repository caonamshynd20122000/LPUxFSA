# build_v103.tcl — v102 (FSA DMA on real memory) at a 50 MHz system clock.
# Why: with the FSA data path observable (v101 left the DMA data outputs unconnected, so synthesis pruned the
# accumulator, the accumulation RAM and most of the array) the full FSA does not meet 100 MHz: v102 post-place
# WNS = -5.9 ns, worst paths accumTimer -> Accumulator / accRAM write data (87 logic levels, all inside the FSA).
# A ~16 ns critical path fits a 20 ns period.
# Delta vs v102 (nothing else changes):
#   * PS PL0 reference clock 100 -> 50 MHz (every PL clock in the BD is pl_clk0; the MIG side keeps its own
#     ui_clk and crosses in ddr4_smc)
#   * ClockFrequencyMhz 100 -> 50 and SpimClockFrequencyMhz 100 -> 50 (clk_table.sv reports them to firmware:
#     UART / SPI dividers; clk_spim is the same net as clk)
# Cycle counts in firmware / scripts convert to wall-clock time at 50 MHz, not 100 MHz.
# build_v103.tcl — v101 + FSA DMA wired to REAL memory.
# Delta vs v101 (RTL only; Chisel, BD, constraints and MIG unchanged):
#   * rtl/fsa_axi_adapter.sv : 4 bare AXI4 DMA channels of AXI4FSA -> one 32-bit AXI4 master, single-beat
#                              requests with unique ids (TlulWidthBridge keeps the lane per TL source),
#                              IRQ held back until every write has been acknowledged.
#   * rtl/axi4_arb2.sv       : shares the Chisel debug_host port between the PS debug window and the adapter.
#   * rtl/lpu_soc.sv         : mock DMA responder removed; adapter + arbiter in front of debug_host.
# Verified in simulation: fpga/sim/tb_soc_fsa_mem.sv (whole SoC, Chisel crossbar, DDR4 model) and
# fpga/sim/run_fsa_adapter_tests.sh.
# build_v103.tcl — v93 scalar + R1 read-out requant, 1-STAGE pipelined drainer.
# R1 history on this ~91%-congested device: v98 ran the requant combinationally
# on os_axi_rdata -> setup WNS=-0.460; v99 split it 2-stage (~97 extra FFs) ->
# UNROUTABLE (hold-fix blew congestion to 453k overlaps). v103 uses a SINGLE
# rdata_q register (R_REQ; ~33 FFs, near v98's routable footprint) that still
# removes the long AXI-fabric routing from the requant path. cocotb 8/8 PASS +
# lint clean. Same wrapper CSRs REQUANT_MULT=0x030 / REQUANT_CFG=0x034 (default
# off, rq_en=0 bit-identical), scalar base (enableRvv=false; R6/R3/R4 included).
# Pair with firmware -DWL_HW_REQUANT (gpt2_generate_hardware_int_fpga; the +1
# read-latency cycle is transparent to the AXI/DMA handshake).
#
# ── inherited v93 notes ──
# v92 (R6 streamer + R3 accumulate) + R4 controller K-tile auto-sequence (M=1).
#
# Delta vs v92: the SystolicController now walks all K-tiles of an N-tile in HW
# (NUM_KTILES CSR 0x028 + CTRL bit6 auto_seq) and raises ONE done/IRQ per chunk,
# the IfmapSramFeeder reads a packed [K-tile][N] M=1 layout (ktile_sel/m1_mode),
# and the wrapper muxes tile_idx/accumulate/ktile_sel from the controller. This
# collapses the per-K-tile loadB DMA + IRQ overhead (~29× fewer) — the keystone
# toward the 6 tok/s path. RTL is cocotb-gated (6/6) + cosim-validated (8/8,
# gpt2_linear_wl -DWL_AUTO_SEQUENCE).
# Run the WL_AUTO_SEQUENCE firmware variant on this bitstream only (auto-seq
# mis-runs on v92, which lacks the R4 RTL).
# Still includes R3 (drainer accumulate, CTRL bit5) + R6:
# weight_stream_engine (inside AXISystolicWrapper, CSR-programmed) + ddr4_axi_mux
# (shares io_ddr4_axi between the bridge and the streamer). The streamer reads PL-DDR4
# as a multi-outstanding 256-bit AXI master and writes WEIGHT_SRAM 32 B/cycle, bypassing
# the per-beat TL-UL socket that pinned fillA to ~22 MB/s.
# ── original v89/R1 notes below ──
#
# Identical to v88 (DmaEngine depth-2 read-ahead pipeline) EXCEPT
# fpga/rtl/tlul128_to_axi4_256bit_bridge.sv now issues one AXI INCR burst
# (8x256-bit = 256 B) per read miss into a prefetch buffer and serves
# consecutive DMA reads as hits (single-outstanding; v70 stability preserved).
# cocotb-validated (fpga/sim/tb_256bridge_prefetch.py, 2/2 PASS). Targets the
# fillA weight-DMA bottleneck (AUDIT.md Section L.5 R1).
#
# Validation-only run:
#   vivado -mode batch -nojournal -nolog -source build_v103.tcl -tclargs validate_only
# Full build (no extra arg).
set project_name "lpu_v103"
set project_dir  "./vivado_v103"
set part         "xczu9eg-ffvb1156-2-e"
set root         [file normalize "."]

# Parse args — "validate_only" stops after validate_bd_design / IP elaboration.
set validate_only 0
if {[llength $argv] > 0 && [lindex $argv 0] eq "validate_only"} {
    set validate_only 1
    puts "INFO: build_v103.tcl running in VALIDATE_ONLY mode (no synth/impl/bitgen)"
}

# ── Build inputs (Bazel-generated; resolved portably) ─────────────────────────
# The inputs below are produced by Bazel and live under per-machine, per-user
# absolute paths, so we resolve them from the repo-root `bazel-bin` / `bazel-out`
# convenience symlinks (created by any `bazel build`) instead of hardcoding one
# developer's cache. Run Vivado from the repo root so `$root/bazel-bin` resolves,
# or override any value via the matching env var (BAZEL_BIN, BAZEL_OUT, GS_DIR,
# CHISEL_SV, AXI2TLUL_SV, MEMFILE).
#
# Generate the inputs first (from the repo root):
#   bazel build //fpga:build_chip_zcu102_bitstream_highmem_rom                                   ;# stages $gs
#   bazel build //hdl/chisel/src/soc:lpu_chisel_subsystem_highmem_cc_library_emit_verilog   ;# $CHISEL_SV
#   bazel build //hdl/chisel/src/bus:Axi2TLUL.sv                                                  ;# $AXI2TLUL_SV
#   bazel build //sw/systolic:ddr4_smoke_v84_fpga                                                 ;# $MEMFILE (ROM image)
# The first build stages the upstream RTL ($gs) before it reaches synthesis, and
# those staged files persist on disk, so THIS script — not that build — produces
# the bitstream.
proc envdef {name default} {
    if {[info exists ::env($name)] && $::env($name) ne ""} { return $::env($name) }
    return $default
}

set bazel_bin [envdef BAZEL_BIN "${root}/bazel-bin"]
if {![file isdirectory $bazel_bin]} {
    error "bazel-bin not found at '$bazel_bin'. Run the bazel builds listed above from the repo root, or set \$BAZEL_BIN."
}
# bazel-bin -> .../bazel-out/k8-fastbuild/bin ; the ROM .vmem is built under a
# sibling host-tool (-ST-) config, so resolve bazel-out (two levels up) for it.
set bazel_out [envdef BAZEL_OUT "${root}/bazel-out"]
if {![file isdirectory $bazel_out]} {
    if {[catch {set _bb_real [file readlink $bazel_bin]}]} { set _bb_real $bazel_bin }
    set bazel_out [file dirname [file dirname $_bb_real]]
}

# FuseSoC-staged upstream RTL (riscv-dbg, lowRISC prims, TL-UL headers, i2c, ...).
set gs        [envdef GS_DIR      "${bazel_bin}/fpga/build.build_chip_zcu102_bitstream_highmem_rom/com.google.lpu_fpga_chip_zcu102_0.1/synth-vivado/src"]
# Chisel SoC subsystem (highmem) and AXI->TL-UL bridge — both Bazel-emitted.
set CHISEL_SV   [envdef CHISEL_SV   "${bazel_bin}/hdl/chisel/src/soc/LPUChiselSubsystemHighmem.sv"]
set AXI2TLUL_SV [envdef AXI2TLUL_SV "${bazel_bin}/hdl/chisel/src/bus/Axi2TLUL.sv"]
# ROM init image (MemInitFile). Lives beside bazel-bin under k8-fastbuild-ST-*.
set MEMFILE     [envdef MEMFILE     ""]
if {$MEMFILE eq ""} {
    set _mem_cands [lsort [glob -nocomplain "${bazel_out}/k8-fastbuild*/bin/sw/systolic/ddr4_smoke_v84_fpga.vmem"]]
    if {[llength $_mem_cands] == 0} {
        error "ROM image ddr4_smoke_v84_fpga.vmem not found under '${bazel_out}/k8-fastbuild*/bin/sw/systolic/'. Run: bazel build //sw/systolic:ddr4_smoke_v84_fpga (or set \$MEMFILE)."
    }
    set MEMFILE [lindex $_mem_cands end]
}

# Fail early (with an actionable message) if any input is missing, instead of a
# cryptic Vivado "file does not exist" mid-synthesis.
foreach {desc path} [list \
        "fusesoc staged src ($gs)" $gs \
        "Chisel subsystem"         $CHISEL_SV \
        "Axi2TLUL.sv"              $AXI2TLUL_SV \
        "ROM image"                $MEMFILE] {
    if {![file exists $path]} {
        error "Missing build input: $desc -> '$path'. See the bazel build commands at the top of this script, or set the matching env var."
    }
}
puts "INFO: build inputs resolved:\n  gs        = $gs\n  CHISEL_SV = $CHISEL_SV\n  AXI2TLUL  = $AXI2TLUL_SV\n  MEMFILE   = $MEMFILE"

file delete -force $project_dir
create_project $project_name $project_dir -part $part
set_property board_part xilinx.com:zcu102:part0:3.4 [current_project]

# ── 1. PS Block Design (identical to v70) ────────────────────────────────────
create_bd_design "zynq_ps_subsystem"
set ps [create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e zynq_ultra_ps_e_0]
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset "1"} $ps

set_property -dict [list \
    CONFIG.PSU__FPGA_PL0_ENABLE                {1}   \
    CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ {50}  \
    CONFIG.PSU__USE__M_AXI_GP0                 {1}   \
    CONFIG.PSU__MAXIGP0__DATA_WIDTH            {32}  \
] $ps
set_property -dict [list \
    CONFIG.PSU__USE__M_AXI_GP1 {0} \
    CONFIG.PSU__USE__M_AXI_GP2 {0} \
] $ps

connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/maxihpm0_fpd_aclk] \
               [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]

set rst_ip [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_0]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]    [get_bd_pins rst_0/slowest_sync_clk]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0]  [get_bd_pins rst_0/ext_reset_in]

set sc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect axi_smc]
set_property CONFIG.NUM_SI {1} $sc
set_property CONFIG.NUM_MI {3} $sc
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]       [get_bd_pins axi_smc/aclk]
connect_bd_net [get_bd_pins rst_0/interconnect_aresetn]       [get_bd_pins axi_smc/aresetn]
connect_bd_intf_net [get_bd_intf_pins zynq_ultra_ps_e_0/M_AXI_HPM0_FPD] \
                    [get_bd_intf_pins axi_smc/S00_AXI]

set gpio_ip [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_gpio axi_gpio_0]
set_property -dict [list \
    CONFIG.C_GPIO_WIDTH  {32} \
    CONFIG.C_ALL_INPUTS  {1}  \
    CONFIG.C_IS_DUAL     {0}  \
] $gpio_ip
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]  [get_bd_pins axi_gpio_0/s_axi_aclk]
connect_bd_net [get_bd_pins rst_0/peripheral_aresetn]    [get_bd_pins axi_gpio_0/s_axi_aresetn]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M00_AXI]  [get_bd_intf_pins axi_gpio_0/S_AXI]

create_bd_port -dir I -from 31 -to 0 gpio_in
connect_bd_net [get_bd_pins axi_gpio_0/gpio_io_i] [get_bd_ports gpio_in]

set uart_ip [create_bd_cell -type ip -vlnv xilinx.com:ip:axi_uartlite axi_uartlite_0]
set_property -dict [list \
    CONFIG.C_BAUDRATE   {115200} \
    CONFIG.C_DATA_BITS  {8}      \
    CONFIG.C_USE_PARITY {0}      \
] $uart_ip
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]   [get_bd_pins axi_uartlite_0/s_axi_aclk]
connect_bd_net [get_bd_pins rst_0/peripheral_aresetn]      [get_bd_pins axi_uartlite_0/s_axi_aresetn]
connect_bd_intf_net [get_bd_intf_pins axi_smc/M01_AXI]    [get_bd_intf_pins axi_uartlite_0/S_AXI]

create_bd_port -dir I npu_uart_tx
connect_bd_net [get_bd_pins axi_uartlite_0/rx] [get_bd_ports npu_uart_tx]

set debug_host_axi [create_bd_intf_port -mode Master -vlnv xilinx.com:interface:aximm_rtl:1.0 debug_host]
set_property -dict [list CONFIG.PROTOCOL {AXI4}] $debug_host_axi
connect_bd_intf_net [get_bd_intf_pins axi_smc/M02_AXI] [get_bd_intf_ports debug_host]

assign_bd_address
set_property offset 0xA0000000 [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_axi_gpio_0_Reg}]
set_property range 4K [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_axi_gpio_0_Reg}]
set_property offset 0xA0010000 [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_axi_uartlite_0_Reg}]
set_property range 64K [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_axi_uartlite_0_Reg}]
set_property offset 0x400000000 [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_debug_host_Reg}]
set_property range 4G [get_bd_addr_segs {zynq_ultra_ps_e_0/Data/SEG_debug_host_Reg}]

create_bd_port -dir O -type clk fclk_clk0
set_property CONFIG.ASSOCIATED_BUSIF {debug_host} [get_bd_ports fclk_clk0]
set_property CONFIG.FREQ_HZ [get_property CONFIG.FREQ_HZ [get_bd_pins axi_smc/aclk]] [get_bd_intf_ports debug_host]
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0]    [get_bd_ports fclk_clk0]
create_bd_port -dir O -type rst pl_resetn0
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_resetn0] [get_bd_ports pl_resetn0]

# ── 1h. Real DDR4 MIG IP in BD (PL-DDR4 escape hatch) ───────────────────────
# The MIG IP only supports a 128-bit AXI port for this x16 configuration.
# Keep the NPU-facing external port at 256 bits and let SmartConnect perform
# the 256→128 width conversion and clock-domain crossing into the MIG UI clock.
set ddr4_smc [create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect ddr4_smc]
set_property -dict [list \
    CONFIG.NUM_SI   {1} \
    CONFIG.NUM_MI   {1} \
    CONFIG.NUM_CLKS {2} \
] $ddr4_smc
connect_bd_net [get_bd_pins zynq_ultra_ps_e_0/pl_clk0] [get_bd_pins ddr4_smc/aclk]
connect_bd_net [get_bd_pins rst_0/interconnect_aresetn] [get_bd_pins ddr4_smc/aresetn]

set ddr4_npu_axi [create_bd_intf_port -mode Slave \
    -vlnv xilinx.com:interface:aximm_rtl:1.0 ddr4_npu_axi]
set_property -dict [list \
    CONFIG.PROTOCOL {AXI4} \
    CONFIG.DATA_WIDTH {256} \
    CONFIG.ADDR_WIDTH {40} \
    CONFIG.ID_WIDTH {1} \
    CONFIG.HAS_BURST {1} \
    CONFIG.HAS_LOCK {1} \
    CONFIG.HAS_CACHE {1} \
    CONFIG.HAS_QOS {1} \
    CONFIG.NUM_READ_OUTSTANDING {8} \
    CONFIG.NUM_WRITE_OUTSTANDING {8} \
] $ddr4_npu_axi
set_property CONFIG.FREQ_HZ [get_property CONFIG.FREQ_HZ [get_bd_pins ddr4_smc/aclk]] $ddr4_npu_axi
connect_bd_intf_net [get_bd_intf_ports ddr4_npu_axi] [get_bd_intf_pins ddr4_smc/S00_AXI]

set mig [create_bd_cell -type ip -vlnv xilinx.com:ip:ddr4 mig_ddr4_0]
set_property -dict [list \
    CONFIG.C0.DDR4_TimePeriod        {833} \
    CONFIG.C0.DDR4_InputClockPeriod  {3332} \
    CONFIG.C0.DDR4_MemoryPart        {MT40A256M16GE-075E} \
    CONFIG.C0.DDR4_DataWidth         {16} \
    CONFIG.C0.DDR4_DataMask          {DM_NO_DBI} \
    CONFIG.C0.DDR4_AxiDataWidth      {128} \
    CONFIG.C0.DDR4_AxiAddressWidth   {29} \
    CONFIG.C0.DDR4_AxiIDWidth        {1} \
    CONFIG.C0.DDR4_AxiSelection      {true} \
    CONFIG.System_Clock              {Differential} \
    CONFIG.Reference_Clock           {Differential} \
] $mig
connect_bd_intf_net [get_bd_intf_pins ddr4_smc/M00_AXI] \
                    [get_bd_intf_pins mig_ddr4_0/C0_DDR4_S_AXI]
connect_bd_net [get_bd_pins mig_ddr4_0/c0_ddr4_ui_clk] [get_bd_pins ddr4_smc/aclk1]

set rst_mig [create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset rst_mig]
connect_bd_net [get_bd_pins mig_ddr4_0/c0_ddr4_ui_clk] [get_bd_pins rst_mig/slowest_sync_clk]
connect_bd_net [get_bd_pins rst_0/peripheral_reset] [get_bd_pins rst_mig/ext_reset_in]
connect_bd_net [get_bd_pins rst_mig/peripheral_aresetn] [get_bd_pins mig_ddr4_0/c0_ddr4_aresetn]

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
    c0_init_calib_complete O 1
} {
    if {$size == 1} {
        create_bd_port -dir $dir $port_name
    } else {
        create_bd_port -dir $dir -from [expr {$size - 1}] -to 0 $port_name
    }
    connect_bd_net [get_bd_pins mig_ddr4_0/$port_name] [get_bd_ports $port_name]
}

foreach {port_name size} {
    c0_ddr4_dm_dbi_n 2
    c0_ddr4_dq        16
    c0_ddr4_dqs_c     2
    c0_ddr4_dqs_t     2
} {
    create_bd_port -dir IO -from [expr {$size - 1}] -to 0 $port_name
    connect_bd_net [get_bd_pins mig_ddr4_0/$port_name] [get_bd_ports $port_name]
}

set c0_sys_clk [create_bd_intf_port -mode Slave \
    -vlnv xilinx.com:interface:diff_clock_rtl:1.0 c0_sys_clk]
set_property CONFIG.FREQ_HZ {300120048} $c0_sys_clk
connect_bd_intf_net [get_bd_intf_ports c0_sys_clk] [get_bd_intf_pins mig_ddr4_0/C0_SYS_CLK]

create_bd_port -dir I sys_rst
connect_bd_net [get_bd_ports sys_rst] [get_bd_pins mig_ddr4_0/sys_rst]

assign_bd_address
foreach seg [get_bd_addr_segs -quiet {ddr4_npu_axi/SEG_mig_ddr4_0_C0_DDR4_ADDRESS_BLOCK}] {
    set_property offset 0xC0000000 $seg
    set_property range 512M $seg
}

set_property CONFIG.ASSOCIATED_BUSIF {debug_host:ddr4_npu_axi} [get_bd_ports fclk_clk0]

validate_bd_design
save_bd_design
generate_target all [get_files zynq_ps_subsystem.bd]
make_wrapper -files [get_files \
    ${project_dir}/${project_name}.srcs/sources_1/bd/zynq_ps_subsystem/zynq_ps_subsystem.bd] -top
add_files -norecurse \
    [glob ${project_dir}/${project_name}.gen/sources_1/bd/zynq_ps_subsystem/hdl/*.v]

close_bd_design [get_bd_designs zynq_ps_subsystem]

# ── 2. Packages in dependency order ──────────────────────────────────────────
set dbg_src "${gs}/pulp-platform_riscv-dbg_0.1_0/pulp_riscv_dbg/src"
read_verilog -sv ${dbg_src}/dm_pkg.sv
read_verilog -sv ${dbg_src}/dmi_jtag.sv
read_verilog -sv ${dbg_src}/dmi_jtag_tap.sv
read_verilog -sv ${dbg_src}/dmi_cdc.sv
read_verilog -sv ${dbg_src}/dm_csrs.sv
read_verilog -sv ${dbg_src}/dm_mem.sv
read_verilog -sv ${dbg_src}/dm_sba.sv
read_verilog -sv ${dbg_src}/dm_top.sv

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
    if {[llength [get_files -quiet [file tail $f]]] == 0} {
        read_verilog -sv $f
    }
}

# ── 3. Key RTL ────────────────────────────────────────────────────────────────
read_verilog -sv ${CHISEL_SV}
read_verilog -sv ${AXI2TLUL_SV}
read_verilog -sv ${root}/fpga/ip/sram/Sram.sv
read_verilog -sv ${root}/fpga/ip/sram/SramFpga.sv

read_verilog -sv ${root}/fpga/rtl/chip_zcu102.sv
read_verilog -sv ${root}/fpga/rtl/lpu_soc.sv
read_verilog -sv ${root}/fpga/rtl/tlul128_to_axi4_32bit_bridge.sv
read_verilog -sv ${root}/fpga/rtl/tlul128_to_axi4_256bit_bridge.sv
read_verilog -sv ${root}/fpga/rtl/ddr4_axi_mux.sv
read_verilog -sv ${root}/fpga/rtl/fsa_axi_adapter.sv
read_verilog -sv ${root}/fpga/rtl/axi4_arb2.sv
read_verilog -sv ${root}/fpga/rtl/autoboot.sv
read_verilog -sv ${root}/fpga/rtl/clk_table.sv
read_verilog -sv ${root}/fpga/rtl/clkgen_wrapper.sv
read_verilog -sv ${root}/fpga/rtl/clkgen_xilultrascaleplus.sv

# Read all 59 FSA generated files (.sv and .v)
foreach f [glob -nocomplain ${root}/hdl/verilog/fsa/*.sv ${root}/hdl/verilog/fsa/*.v] {
    read_verilog -sv $f
}

# NOTE: ddr4_stub.sv and mig_ddr4_wrapper.sv are not read here. The generated
# zynq_ps_subsystem_wrapper now owns the real MIG IP and exposes the NPU-facing
# ddr4_npu_axi slave port.

# ── 4. Remaining gathered_src ─────────────────────────────────────────────────
foreach f [concat \
    [glob -nocomplain ${gs}/*/*.sv]    [glob -nocomplain ${gs}/*/*.v] \
    [glob -nocomplain ${gs}/*/*/*.sv]  [glob -nocomplain ${gs}/*/*/*.v] \
    [glob -nocomplain ${gs}/*/*/*/*.sv] [glob -nocomplain ${gs}/*/*/*/*.v]] {
    # Skip the old stub — superseded by MIG IP
    if {[string match "*ddr4_stub*" $f]} { continue }
    # Use the worktree-local systolic RTL above so timing fixes are tested.
    if {[string match "*com.google.lpu_systolic*" $f]} { continue }
    if {[llength [get_files -quiet [file tail $f]]] == 0} {
        catch { read_verilog -sv $f }
    }
}

# ── 5. Constraints ────────────────────────────────────────────────────────────
add_files -fileset constrs_1 ${root}/fpga/pins.xdc
# Asynchronous crossings that pins.xdc leaves open (jtag_tck_i <-> clk_pl_0, clk_pl_0 -> spi_clk_i) are cut with
# false paths (the mechanism pins.xdc already uses for spi_clk_i -> clk_pl_0).  Without it the v103 routed
# design had 98 failing endpoints, WNS -3.084 ns; with it the worst slack is +0.196 ns (checked on the routed
# checkpoint with fpga/scripts/check_timing_cdc_fix.tcl).
add_files -fileset constrs_1 ${root}/fpga/cdc_timing_false_path.xdc
# timing exceptions only matter in implementation; keep them out of synthesis
set_property USED_IN_SYNTHESIS false [get_files ${root}/fpga/cdc_timing_false_path.xdc]

# ── 6. Include dirs, top, generics ───────────────────────────────────────────
set_property include_dirs [list \
    ${gs}/lowrisc_prim_assert_0.1/rtl \
    ${gs}/lowrisc_prim_secded_0.1/rtl \
    ${gs}/lowrisc_prim_util_memload_0/rtl \
    ${gs}/lowrisc_prim_fifo_0/rtl \
    ${root}/hdl/verilog/fsa \
] [get_filesets sources_1]

set_property top chip_zcu102 [get_filesets sources_1]
set_property generic [list \
    "ClockFrequencyMhz=50"       \
    "SpimClockFrequencyMhz=50"   \
    "MemInitFile=$MEMFILE"       \
    "BootAddr=268435456"         \
    "EnableAutoboot=1"           \
    "ItcmSizeKBytes=1024"        \
    "DtcmSizeKBytes=1024"        \
] [get_filesets sources_1]

set_msg_config -id {[Synth 8-4445]} -new_severity ERROR

# ── 7. Validate-only early exit ──────────────────────────────────────────────
if {$validate_only} {
    puts "INFO: VALIDATE_ONLY — exiting after BD validation + IP elaboration."
    puts "INFO: chip_zcu102 top + MIG IP wrapper compiled, no synth/impl."
    close_project
    exit 0
}

# ── 8. Synthesis strategy ─────────────────────────────────────────────────────
set_property STEPS.SYNTH_DESIGN.ARGS.DIRECTIVE AreaOptimized_high [get_runs synth_1]
set_property STEPS.SYNTH_DESIGN.ARGS.CONTROL_SET_OPT_THRESHOLD 16 [get_runs synth_1]
set_property STEPS.SYNTH_DESIGN.ARGS.RETIMING false [get_runs synth_1]
set_property STEPS.SYNTH_DESIGN.TCL.PRE [file normalize ${root}/fpga/scripts/limit_threads_pre.tcl] [get_runs synth_1]

# # ── 8b. ILA hook (minimal 6 probes, see ila_v103_post_synth.tcl) ──────────────
# if {[file exists ${root}/fpga/scripts/ila_v103_post_synth.tcl]} {
#     set_property STEPS.OPT_DESIGN.TCL.PRE \
#         [file normalize ${root}/fpga/scripts/ila_v103_post_synth.tcl] [get_runs impl_1]
# }

# ── 9. Implementation strategy (congestion-focused) ───────────────────────────
# v103 retry vs v100 (which hit "congestion level 6, not routable"): shrink the
# netlist (opt ExploreArea) and stop the pre-route phys_opt from inserting
# congestion-causing replication (Explore, not AggressiveExplore). Keep the
# max-spread placer (AltSpreadLogic_high) that let v98 route, and thorough route.
set_property STEPS.OPT_DESIGN.TCL.PRE                [file normalize ${root}/fpga/scripts/limit_threads_pre.tcl] [get_runs impl_1]
set_property STEPS.OPT_DESIGN.ARGS.DIRECTIVE         ExploreArea           [get_runs impl_1]
set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE       AltSpreadLogic_high   [get_runs impl_1]
set_property STEPS.PHYS_OPT_DESIGN.ARGS.DIRECTIVE    Explore               [get_runs impl_1]
set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE       AggressiveExplore     [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.ARGS.DIRECTIVE AggressiveExplore [get_runs impl_1]
set_property STEPS.POST_ROUTE_PHYS_OPT_DESIGN.IS_ENABLED true              [get_runs impl_1]

# ── 10. Build ─────────────────────────────────────────────────────────────────
set_param general.maxThreads 2
launch_runs impl_1 -to_step write_bitstream -jobs 1
wait_on_run impl_1

set status [get_property STATUS [get_runs impl_1]]
puts "impl_1 status: $status"

set bit_file [get_property DIRECTORY [get_runs impl_1]]/chip_zcu102.bit
set ltx_file [get_property DIRECTORY [get_runs impl_1]]/chip_zcu102.ltx
if {[file exists $bit_file]} {
    file copy -force $bit_file ${root}/lpu_zcu102_v103.bit
    puts "SUCCESS: lpu_zcu102_v103.bit"

    if {[file exists $ltx_file]} {
        file copy -force $ltx_file ${root}/lpu_zcu102_v103.ltx
        puts "SUCCESS: lpu_zcu102_v103.ltx"
    }

    open_run [get_runs impl_1]
    write_mem_info -force ${root}/lpu_zcu102_v103.mmi
    puts "SUCCESS: lpu_zcu102_v103.mmi"
} else {
    puts "ERROR: bitstream not found at $bit_file"
}
close_project
exit
