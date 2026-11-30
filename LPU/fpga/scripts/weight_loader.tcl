# weight_loader.tcl  Generic DDR4 weight loader for ZCU102 via xsdb.
#
# Loads any binary blob into PL-DDR4 through the NPU debug-host aperture.
# Pre-condition: por_bringup_zcu102_v84.tcl ran successfully and MIG calibrated.
# Run ONCE per board power cycle; DDR4 persists across NPU resets.
#
# Usage:
#   xsdb weight_loader.tcl --bin <file> [OPTIONS]
#
# Options:
#   --bin        <path>          Path to binary blob (required)
#   --base-addr  <hex>           PS debug-host destination (default: 0x4C0000000)
#   --chunk-size <bytes>         Bytes per JTAG transfer (default: 1048576 = 1 MB)
#   --verify     boundary|none   Post-load check mode (default: boundary)

set CORE_CSR_DBG 0x400200000
set CORE_RESET_AND_GATE 0x00000003

set SCRIPT_DIR [file dirname [file normalize [info script]]]
source [file join $SCRIPT_DIR weight_loader_lib.tcl]

# --- Parse arguments -------------------------------------------------------
set opts [wl_parse_args $argv]
set bin_path   [dict get $opts bin]
set base_addr  [dict get $opts base_addr]
set chunk_size [dict get $opts chunk_size]
set verify     [dict get $opts verify]

# --- Validate source file ---------------------------------------------------
if {![file exists $bin_path]} {
    puts "ERROR: binary file not found: $bin_path"
    exit 1
}
set bin_size [file size $bin_path]
if {$bin_size < 4} {
    puts "ERROR: binary too small (< 4 bytes): $bin_path"
    exit 1
}

set num_chunks [wl_calc_chunks $bin_size $chunk_size]
puts "Source : $bin_path"
puts "Size   : $bin_size bytes ([format %.2f [expr {$bin_size / 1048576.0}]] MB)"
puts "Target : PS debug-host 0x[format %x $base_addr]"
puts "Chunks : $num_chunks × [expr {$chunk_size / 1024}] KB  (last may be shorter)"
puts "Verify : $verify"

# --- Connect to PS ----------------------------------------------------------
set hw_server_url "tcp:172.19.25.2:3121"
if {[info exists ::env(HW_SERVER_URL)] && $::env(HW_SERVER_URL) ne ""} {
    set hw_server_url $::env(HW_SERVER_URL)
}

puts "Connecting to hw_server at $hw_server_url..."
connect -url $hw_server_url
configparams force-mem-access 1
after 500
targets -set -nocase -filter {name =~ "PSU"}

# Stop any looping NPU payload before writing the DDR4 weight window.
puts ""
puts "Holding LPU core in reset..."
mwr -force $CORE_CSR_DBG $CORE_RESET_AND_GATE
after 100
puts "  OK"

# --- Pre-load DDR4 sanity check ---------------------------------------------
puts ""
puts "Pre-check: PL-DDR4 write/readback through debug-host..."
if {[catch {
    mwr -force $base_addr 0xCAFEBABE
    after 50
    set rb [mrd -value -force $base_addr]
    if {$rb != 0xCAFEBABE} {
        puts "  FAIL: readback 0x[format %08X $rb] != 0xCAFEBABE"
        puts "  PL-DDR4 not calibrated. Re-run por_bringup_zcu102_v101.tcl."
        disconnect
        exit 1
    }
    puts "  OK (0x[format %08X $rb])"
} err]} {
    puts "  FAIL: $err"
    puts "  Re-run por_bringup_zcu102_v101.tcl to calibrate PL-DDR4."
    disconnect
    exit 1
}

# --- Chunked load -----------------------------------------------------------
puts ""
puts "Loading ([format %.0f [expr {$num_chunks * $chunk_size / 1048576.0}]] MB nominal)..."
puts "  Inter-chunk delay: 200 ms  |  DAP reconnect every 16 chunks"

set chunk_tmp [file join /tmp "wl_chunk_[pid].bin"]
set src_fh [open $bin_path rb]
fconfigure $src_fh -translation binary
set t0 [clock milliseconds]

for {set i 0} {$i < $num_chunks} {incr i} {
    set params [wl_calc_chunk_params $i $bin_size $chunk_size]
    set off [lindex $params 0]
    set len [lindex $params 1]

    seek $src_fh $off
    set data [read $src_fh $len]
    set tmp_fh [open $chunk_tmp wb]
    fconfigure $tmp_fh -translation binary
    puts -nonewline $tmp_fh $data
    close $tmp_fh

    set ps_addr [expr {$base_addr + $off}]
    if {[catch {dow -data $chunk_tmp $ps_addr} err]} {
        puts "ERROR: chunk $i (offset 0x[format %x $off]) failed: $err"
        close $src_fh
        file delete -force $chunk_tmp
        disconnect
        exit 1
    }

    after 200

    if {($i + 1) % 16 == 0 || $i == $num_chunks - 1} {
        set elapsed [expr {([clock milliseconds] - $t0) / 1000.0}]
        set done_mb [format %.1f [expr {(($i + 1.0) * $chunk_size) / 1048576.0}]]
        puts "  chunk [format %3d [expr {$i + 1}]]/${num_chunks}  ~${done_mb} MB  t+[format %.0f $elapsed]s"
        # Drain DAP pipeline to avoid 0x30000021 error on ZCU102.
        disconnect
        after 500
        connect -url $hw_server_url
        configparams force-mem-access 1
        targets -set -nocase -filter {name =~ "PSU"}
    }
}

close $src_fh
file delete -force $chunk_tmp
set total_ms [expr {[clock milliseconds] - $t0}]
puts "  Done: [format %.0f [expr {$total_ms / 1000.0}]]s  ([format %.2f [expr {($bin_size / 1048576.0) / ($total_ms / 1000.0)}]] MB/s)"

# --- Post-load verification -------------------------------------------------
if {$verify eq "boundary"} {
    puts ""
    puts "Verify: boundary words..."
    set words [wl_read_boundary_words $bin_path]
    set first_exp [lindex $words 0]
    set last_exp  [lindex $words 1]

    set first_addr $base_addr
    set last_addr  [expr {$base_addr + $bin_size - 4}]

    set first_rb [mrd -value -force $first_addr]
    set last_rb  [mrd -value -force $last_addr]

    set ok 1
    foreach {label exp rb addr} [list \
        first $first_exp $first_rb $first_addr \
        last  $last_exp  $last_rb  $last_addr] {
        set match [expr {$rb == $exp ? "MATCH" : "MISMATCH"}]
        puts "  PS 0x[format %x $addr] ($label): file=0x[format %08X $exp]  dram=0x[format %08X $rb]  $match"
        if {$rb != $exp} { set ok 0 }
    }

    if {!$ok} {
        puts "WARN: boundary mismatch  possible DAP flakiness or DDR4 calibration regression."
        disconnect
        exit 1
    }
} elseif {$verify eq "none"} {
    puts "Verify: skipped (--verify none)"
} else {
    puts "WARN: unknown verify mode '$verify'  skipping verification"
}

puts ""
puts "=== Blob loaded to PS debug-host 0x[format %x $base_addr]  (NPU sees it at 0xC0000000) ==="

# Post-load SRAM health check: write a sentinel to SRAM_DESC (NPU 0x20032800)
# via debug-host (0x420032800) and read it back.  A wedged CPU->SRAM path shows
# up here (misread) before we waste a run discovering it from the payload.
puts "Post-load SRAM health check..."
if {[catch {
    mwr -force 0x420032800 0xC0FFEE42
    after 30
    set rb [mrd -value -force 0x420032800]
    if {$rb != 0xC0FFEE42} {
        puts "  WARN: SRAM readback 0x[format %08X $rb] != 0xC0FFEE42  CPU->SRAM path may be wedged"
        puts "  Run por_bringup_zcu102_v101.tcl again before launching payload"
    } else {
        puts "  SRAM OK (0x[format %08X $rb])"
    }
} err]} {
    puts "  WARN: SRAM probe failed ($err)  CPU->SRAM path may be wedged"
}

puts "Next: xsdb fpga/scripts/fpga_run_v87.tcl <payload.bin>"
disconnect