# por_bringup_zcu102_v103.tcl  ZCU102 bringup for the v103 bitstream (FSA on real memory, 50 MHz system clock)
#
# Same flow as por_bringup_zcu102_v101.tcl, with two differences that matter:
#   * programs ./lpu_zcu102_v103.bit
#   * psu_init comes from the v103 project ONLY.  psu_init.tcl programs the PS PLLs: the v103 one sets the PL0
#     reference clock to 50 MHz, the v101 / v88 ones to 100 MHz.  Running a 50 MHz bitstream with the old
#     psu_init puts the fabric back at 100 MHz and the FSA misses timing, so there is no fallback to old projects.
#
# Usage:  [HW_SERVER_URL=tcp:<host>:3121] [JTAG_SERIAL=<cable serial>] xsdb fpga/scripts/por_bringup_zcu102_v103.tcl
#         (run from the repo root, where lpu_zcu102_v103.bit is)
# Defaults: hw_server tcp:172.16.36.2:3121, board = JTAG cable 210308A65523.  That hw_server hosts several boards
# (two of them also xczu9), so every target below is selected by the cable serial; without it the first PSU/PL on
# the server would be programmed.
# Not run by the author; compare its output with a v101 bring-up and report differences.

set hw_server_url "tcp:172.16.36.2:3121"
if {[info exists ::env(HW_SERVER_URL)] && $::env(HW_SERVER_URL) ne ""} {
    set hw_server_url $::env(HW_SERVER_URL)
}
set jtag_serial "210308A65523"
if {[info exists ::env(JTAG_SERIAL)] && $::env(JTAG_SERIAL) ne ""} {
    set jtag_serial $::env(JTAG_SERIAL)
}

# Select a target by name on THIS board's JTAG cable.  Target ids are not used: they change after fpga/rst and
# differ between runs; the cable serial is stable.
proc sel {pat} {
    global jtag_serial
    set f [format {jtag_cable_serial == "%s" && name =~ "%s"} $jtag_serial $pat]
    targets -set -nocase -filter $f
}

puts "Connecting to hw_server at $hw_server_url..."
if {[catch {connect -url $hw_server_url} err]} {
    puts "FAILED to connect to $hw_server_url: $err"
    exit 1
}

if {[string first $jtag_serial [jtag targets]] < 0} {
    puts "FAILED: no JTAG cable with serial $jtag_serial on $hw_server_url.  Cables there:"
    puts [jtag targets]
    disconnect; exit 1
}
puts "Board: JTAG cable serial $jtag_serial"
if {![file exists "./lpu_zcu102_v103.bit"]} {
    puts "FAILED: ./lpu_zcu102_v103.bit not found (run from the repo root)"
    disconnect; exit 1
}

configparams force-mem-access 1
after 6000

# -----------------------------------------------------------------------
# Step 1: Program v103 bitstream
# -----------------------------------------------------------------------
puts "\nStep 1: Program v103 bitstream..."
if {[catch {
    # `fpga` needs the FPGA-device target of THIS board.  On a hw_server with several boards it refuses
    # ("Multiple FPGA devices found") unless that target is selected; the device is the level-0 "PS TAP".
    # PL is the fallback.  Both are looked up on this board's cable, so a refusal programs nothing.
    set programmed 0
    foreach cand {"PS TAP" "PL"} {
        if {[catch {sel $cand} e]} { puts "  (no target '$cand' on cable $jtag_serial: $e)"; continue }
        puts "  fpga on target '$cand' of cable $jtag_serial"
        if {![catch {fpga -file "./lpu_zcu102_v103.bit"} e]} { set programmed 1; break }
        puts "  fpga on '$cand' failed: $e"
    }
    if {!$programmed} { error "bitstream was not programmed" }
    after 1000
    puts "  OK"
} err]} {
    puts "  FAILED: $err"
    puts "  Check: JTAG USB cable, hw_server.  List this board's targets with:"
    puts "         targets -target-properties -filter {jtag_cable_serial == \"$jtag_serial\"}"
    disconnect; exit 1
}

# -----------------------------------------------------------------------
# Step 2: Reset sequence
# -----------------------------------------------------------------------
puts "\nStep 2: Reset sequence..."
set dap_rst_ok 0
if {![catch {sel "*DAP*"} err]} {
    if {![catch {rst -dap} err2]} {
        puts "  rst -dap: OK"
        set dap_rst_ok 1
        after 1000
    }
}

set psu_fpd_ok 0
if {![catch {sel "PSU"} err]} {
    if {![catch {mrd -value -force 0xFF5E0024} r]} {
        puts "  PSU/LPD accessible (IOPLL FRAC_CFG = 0x[format %08X $r])"
        set psu_fpd_ok 1
    }
}

if {!$psu_fpd_ok} {
    puts "  PSU LPD not accessible  running rst -srst..."
    if {![catch {
        sel "*PS TAP*"
        rst -srst
        puts "  rst -srst: OK; waiting 8s for PMU ROM..."
        after 8000
        sel "PSU"
        if {![catch {mrd -value -force 0xFF5E0024} r]} {
            puts "  PSU/LPD now accessible (IOPLL FRAC_CFG = 0x[format %08X $r])"
            set psu_fpd_ok 1
        }
    } err]} {} else {
        puts "  rst -srst: FAILED ($err)"
    }
}

# -----------------------------------------------------------------------
# Step 3: psu_init (v103 project only)
# -----------------------------------------------------------------------
puts "\nStep 3: psu_init..."
set PSU_INIT "vivado_v103/lpu_v103.gen/sources_1/bd/zynq_ps_subsystem/ip/zynq_ps_subsystem_zynq_ultra_ps_e_0_0/psu_init.tcl"
if {![file exists $PSU_INIT]} {
    puts "ERROR: $PSU_INIT not found (run from the repo root, after the v103 build)."
    puts "       Do NOT use the psu_init.tcl of v101/v88: it sets PL0 to 100 MHz."
    disconnect; exit 1
}
puts "  Using: $PSU_INIT"

if {[catch {sel "PSU"} err]} {
    catch {sel "*DAP*"}
}

source $PSU_INIT
if {[catch {psu_init} err]} {
    puts "  psu_init error (may be non-fatal): $err"
} else {
    puts "  psu_init: OK"
}
after 1000

# PL0 reference clock control register: report it so the 50 MHz setting can be checked
# (CRL_APB PL0_REF_CTRL: [2:0] SRCSEL, [13:8] DIVISOR0, [21:16] DIVISOR1).  Expect a larger divider than v101.
if {![catch {sel "PSU"}]} {
    if {![catch {mrd -value -force 0xFF5E00C0} pl0]} {
        puts [format "  PL0_REF_CTRL = 0x%08X  (SRCSEL=%d DIVISOR0=%d DIVISOR1=%d)" $pl0 [expr {$pl0 & 7}] [expr {($pl0 >> 8) & 0x3F}] [expr {($pl0 >> 16) & 0x3F}]]
    }
}

# -----------------------------------------------------------------------
# Step 4: PS-PL isolation removal (autoboot fires here)
# -----------------------------------------------------------------------
puts "\nStep 4: PS-PL isolation removal (autoboot fires)..."
if {[catch {
    sel "PSU"
    psu_ps_pl_isolation_removal
    psu_ps_pl_reset_config
    after 500
    puts "  OK  autoboot has triggered"
} err]} {
    puts "  BLOCKED: $err"
    disconnect; exit 1
}

# -----------------------------------------------------------------------
# Step 4b: wait for MIG calibration before anything touches DDR4
# (ddr_cal_complete_o is wired to LED AJ15; there is no direct read path from xsdb)
# -----------------------------------------------------------------------
puts "\nStep 4b: Waiting for MIG calibration (500 ms)..."
after 500
puts "  Done (assumed calibrated; check LED AJ15 if DDR4 reads look wrong)"

# -----------------------------------------------------------------------
# Step 5: A53 bootloop
# -----------------------------------------------------------------------
puts "\nStep 5: A53 bootloop..."
if {[catch {
    sel "PSU"
    mwr 0xFFFF0000 0x14000000
    sel "Cortex-A53 #0"
    rst -processor -clear-registers
    after 100; rwr pc 0xFFFF0000; con; after 300; stop
    puts "  A53 parked at 0xFFFF0000"
} err]} {
    puts "  A53 bootloop FAILED (non-fatal): $err"
}

# -----------------------------------------------------------------------
# Step 6: AXI GPIO + heartbeat
# -----------------------------------------------------------------------
puts "\nStep 6: Liveness check (GPIO at 0xA0000000)..."
puts "  bit[0]=io_halted  bit[1]=io_fault  bits[28:2]=count_diag_gray"
if {[catch {
    sel "PSU"
    for {set i 0} {$i < 4} {incr i} {
        set v [mrd -value 0xA0000000]
        set halted [expr $v & 1]
        set fault [expr ($v >> 1) & 1]
        puts "    t+[expr $i*250]ms: gpio=0x[format %08X $v]  halted=$halted  fault=$fault"
        after 250
    }
} err]} {
    puts "  GPIO read FAILED: $err"
}

puts "\n=== Bringup complete ==="
puts "Next:  HW_SERVER_URL=$hw_server_url xsdb fpga/scripts/fsa_gemm_real_zcu102.tcl 4"
puts "==="

disconnect
exit
