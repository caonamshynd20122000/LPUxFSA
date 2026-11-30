# run_vcu118_jtag.tcl — Program VCU118 bitstream and load/boot firmware via jtag_axi_0
#
# Usage (on ws2 where VCU118 is attached):
#   vivado -mode batch -nojournal -nolog -source fpga/scripts/run_vcu118_jtag.tcl \
#          -tclargs <firmware.bin> [weights_ddr4.bin] [no_prog]
#
# Examples:
#   # Program bitstream + run DDR4 smoke test:
#   vivado -mode batch -nojournal -nolog -source fpga/scripts/run_vcu118_jtag.tcl \
#          -tclargs bazel-bin/sw/systolic/ddr4_smoke_v84_fpga.bin
#
#   # Re-load Dual-Mode test WITHOUT reprogramming FPGA (fast ~2s):
#   vivado -mode batch -nojournal -nolog -source fpga/scripts/run_vcu118_jtag.tcl \
#          -tclargs bazel-bin/sw/systolic/fsa_dualmode_test_fpga.bin "" no_prog
#
#   # Load GPT-2 firmware + DDR4 weights:
#   vivado -mode batch -nojournal -nolog -source fpga/scripts/run_vcu118_jtag.tcl \
#          -tclargs bazel-bin/sw/systolic/gpt2_inference_hardware_int_fpga.bin weights_fsa.bin no_prog
#
# UART console: 115200 8N1 on VCU118 USB-UART0 (CP2105, usually /dev/ttyUSB0 or /dev/ttyUSB1).

if {[llength $argv] < 1} {
    puts "Usage: vivado -mode batch -source fpga/scripts/run_vcu118_jtag.tcl -tclargs <firmware.bin> \[weights.bin\] \[no_prog\]"
    exit 1
}

set fw_bin   [lindex $argv 0]
set ddr_bin  [expr {[llength $argv] >= 2 ? [lindex $argv 1] : ""}]
set prog_opt [expr {[llength $argv] >= 3 ? [lindex $argv 2] : "prog"}]

set bit_file "./lpu_vcu118_v103.bit"
set ltx_file "./lpu_vcu118_v103.ltx"

if {![file exists $fw_bin]} {
    error "Firmware binary not found: $fw_bin"
}
if {$ddr_bin ne "" && ![file exists $ddr_bin]} {
    error "DDR4 binary not found: $ddr_bin"
}

# ── SoC Address Map (Highmem 1MB ITCM / 1MB DTCM) ─────────────────────────────
set CSR_BASE      0x00200000
set CSR_RESET     0x00200000
set CSR_PC_START  0x00200004
set CSR_STATUS    0x00200008
set ITCM_BASE     0x00000000
set DDR4_BASE     0xC0000000
set CLK_TBL_MAGIC 0x40001000
set CLK_TBL_MAIN  0x40001004

# ── JTAG-to-AXI Helper Procs ──────────────────────────────────────────────────
set txn_idx 0

proc axi_write32 {axi addr val} {
    global txn_idx
    incr txn_idx
    set tname "wr_${txn_idx}"
    set ahex [format "%08x" $addr]
    set vhex [format "%08x" $val]
    create_hw_axi_txn -quiet -force $tname $axi -address $ahex -data $vhex -type write
    run_hw_axi -quiet [get_hw_axi_txns $tname]
    delete_hw_axi_txn -quiet [get_hw_axi_txns $tname]
}

proc axi_read32 {axi addr} {
    global txn_idx
    incr txn_idx
    set tname "rd_${txn_idx}"
    set ahex [format "%08x" $addr]
    create_hw_axi_txn -quiet -force $tname $axi -address $ahex -type read
    run_hw_axi -quiet [get_hw_axi_txns $tname]
    set data [get_property DATA [get_hw_axi_txns $tname]]
    delete_hw_axi_txn -quiet [get_hw_axi_txns $tname]
    return [expr "0x$data"]
}

proc axi_write_bin {axi base_addr filename} {
    global txn_idx
    set fsize [file size $filename]
    puts "  Loading $filename ($fsize bytes) -> 0x[format %08X $base_addr] ..."
    set fp [open $filename "rb"]
    fconfigure $fp -translation binary
    set raw [read $fp]
    close $fp

    # Pad to 4-byte boundary
    set rem [expr {$fsize % 4}]
    if {$rem != 0} {
        append raw [string repeat "\x00" [expr {4 - $rem}]]
        set fsize [expr {$fsize + (4 - $rem)}]
    }

    set total_words [expr {$fsize / 4}]
    set burst_max   256
    set word_idx    0

    while {$word_idx < $total_words} {
        set nwords [expr {min($burst_max, $total_words - $word_idx)}]
        set cur_addr [expr {$base_addr + $word_idx * 4}]
        # Do not cross 4KB AXI burst boundary
        set max_in_4k [expr {(0x1000 - ($cur_addr & 0xFFF)) / 4}]
        if {$nwords > $max_in_4k} { set nwords $max_in_4k }

        set chunk [string range $raw [expr {$word_idx * 4}] [expr {($word_idx + $nwords) * 4 - 1}]]
        binary scan $chunk "i*" vals
        set hex_list {}
        foreach v $vals {
            lappend hex_list [format "%08x" [expr {$v & 0xFFFFFFFF}]]
        }

        incr txn_idx
        set tname "wb_${txn_idx}"
        create_hw_axi_txn -quiet -force $tname $axi \
            -address [format "%08x" $cur_addr] \
            -len $nwords \
            -data $hex_list \
            -type write
        run_hw_axi -quiet [get_hw_axi_txns $tname]
        delete_hw_axi_txn -quiet [get_hw_axi_txns $tname]

        incr word_idx $nwords
        if {($word_idx % 16384) == 0 || $word_idx == $total_words} {
            puts "    wrote [expr {$word_idx * 4}] / $fsize bytes"
        }
    }
}

# ── 1. Connect to VCU118 Hardware Target ──────────────────────────────────────
open_hw_manager
connect_hw_server -allow_non_jtag
open_hw_target

set dev [lindex [get_hw_devices xcvu9p*] 0]
if {$dev eq ""} {
    error "No xcvu9p (VCU118) device found on JTAG chain."
}
current_hw_device $dev
puts "INFO: Connected to device: $dev"

# ── 2. Program Bitstream (unless no_prog) ─────────────────────────────────────
if {$prog_opt ne "no_prog"} {
    if {![file exists $bit_file]} {
        error "Bitstream not found: $bit_file"
    }
    set_property PROGRAM.FILE $bit_file $dev
    if {[file exists $ltx_file]} {
        set_property PROBES.FILE $ltx_file $dev
        set_property FULL_PROBES.FILE $ltx_file $dev
    }
    puts "INFO: Programming $bit_file ..."
    program_hw_devices $dev
    after 1000
}
refresh_hw_device $dev

set axi [lindex [get_hw_axis -of_objects $dev] 0]
if {$axi eq ""} {
    error "jtag_axi_0 not found! Check that lpu_vcu118_v103.ltx is loaded and MIG clock is running."
}
puts "INFO: Using JTAG-to-AXI master: $axi"

# ── 3. Verify PL Clock & SoC Bus Alive ────────────────────────────────────────
set magic [axi_read32 $axi $CLK_TBL_MAGIC]
set fmhz  [axi_read32 $axi $CLK_TBL_MAIN]
puts "INFO: clk_table magic=0x[format %08X $magic] (expect 0x434C4B54), main_clk=${fmhz} MHz"
if {$magic != 0x434C4B54} {
    error "clk_table magic mismatch! Check VCU118 power, MIG calibration LED (AY30), and CPU_RESET (L19)."
}

# ── 4. Hold Core in Reset, Load ITCM (+ optional DDR4), Boot from 0x0 ──────────
puts "INFO: Holding RISC-V core in reset (CSR 0x00200000 = 0x3)..."
axi_write32 $axi $CSR_RESET 0x3

axi_write_bin $axi $ITCM_BASE $fw_bin

if {$ddr_bin ne ""} {
    axi_write_bin $axi $DDR4_BASE $ddr_bin
}

puts "INFO: Setting PC start = 0x00000000 and releasing reset..."
axi_write32 $axi $CSR_PC_START 0x00000000
axi_write32 $axi $CSR_RESET    0x1
after 10
axi_write32 $axi $CSR_RESET    0x0
after 100

set st [axi_read32 $axi $CSR_STATUS]
puts "INFO: Core released! CSR_STATUS = 0x[format %08X $st] (bit0=halted, bit1=fault)"
puts "INFO: Watch USB-UART0 (115200 8N1) for firmware output."

close_hw_target
disconnect_hw_server
close_hw_manager
exit 0
