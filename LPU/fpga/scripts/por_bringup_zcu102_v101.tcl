# por_bringup_zcu102_v101.tcl  ZCU102 bringup for v101 (MIG / PL-DDR4) bitstream
#
# Same flow as v88 but adds a MIG calibration wait after psu_init.
# MIG c0_init_calib_complete must assert before NPU touches 0xC0000000,
# otherwise DMA reads return undefined data.
#
# Usage: xsdb por_bringup_zcu102_v101.tcl

# -----------------------------------------------------------------------
# Connect to remote hw_server (172.19.25.2:3121)
# -----------------------------------------------------------------------
set hw_server_url "tcp:172.19.25.2:3121"
if {[info exists ::env(HW_SERVER_URL)] && $::env(HW_SERVER_URL) ne ""} {
    set hw_server_url $::env(HW_SERVER_URL)
}

puts "Connecting to hw_server at $hw_server_url..."
if {[catch {connect -url $hw_server_url} err]} {
    puts "FAILED to connect to $hw_server_url: $err"
    exit 1
}

configparams force-mem-access 1
after 6000

# -----------------------------------------------------------------------
# Step 1: Program v101 bitstream
# -----------------------------------------------------------------------
puts "\nStep 1: Program v101 bitstream..."
if {[catch {
    targets -set -nocase -filter {name =~ "PL"}
    fpga -file "./lpu_zcu102_v101.bit"
    after 1000
    puts "  OK"
} err]} {
    puts "  FAILED: $err"
    puts "  Check: JTAG USB cable, hw_server, lpu_zcu102_v101.bit in current directory"
    disconnect; exit 1
}

# -----------------------------------------------------------------------
# Step 2: Reset sequence (same as v88)
# -----------------------------------------------------------------------
puts "\nStep 2: Reset sequence..."
set dap_rst_ok 0
if {![catch {targets -set -nocase -filter {name =~ "*DAP*"}} err]} {
    if {![catch {rst -dap} err2]} {
        puts "  rst -dap: OK"
        set dap_rst_ok 1
        after 1000
    }
}

set psu_fpd_ok 0
if {![catch {targets -set -nocase -filter {name =~ "PSU"}} err]} {
    if {![catch {mrd -value -force 0xFF5E0024} r]} {
        puts "  PSU/LPD accessible (IOPLL FRAC_CFG = 0x[format %08X $r])"
        set psu_fpd_ok 1
    }
}

if {!$psu_fpd_ok} {
    puts "  PSU LPD not accessible  running rst -srst..."
    if {![catch {
        targets -set -nocase -filter {name =~ "*PS TAP*"}
        rst -srst
        puts "  rst -srst: OK; waiting 8s for PMU ROM..."
        after 8000
        targets -set -nocase -filter {name =~ "PSU"}
        if {![catch {mrd -value -force 0xFF5E0024} r]} {
            puts "  PSU/LPD now accessible (IOPLL FRAC_CFG = 0x[format %08X $r])"
            set psu_fpd_ok 1
        }
    } err]} {} else {
        puts "  rst -srst: FAILED ($err)"
    }
}

# -----------------------------------------------------------------------
# Step 3: psu_init
# -----------------------------------------------------------------------
puts "\nStep 3: psu_init..."
set PSU_INIT ""
foreach candidate {
    "vivado_v101/lpu_v101.gen/sources_1/bd/zynq_ps_subsystem/ip/zynq_ps_subsystem_zynq_ultra_ps_e_0_0/psu_init.tcl"
    "vivado_v88/lpu_v88.gen/sources_1/bd/zynq_ps_subsystem/ip/zynq_ps_subsystem_zynq_ultra_ps_e_0_0/psu_init.tcl"
} {
    if {[file exists $candidate]} { set PSU_INIT $candidate; break }
}
if {$PSU_INIT eq ""} { puts "ERROR: psu_init.tcl not found"; disconnect; exit 1 }
puts "  Using: $PSU_INIT"

if {[catch {targets -set -nocase -filter {name =~ "PSU"}} err]} {
    catch {targets -set -nocase -filter {name =~ "*DAP*"}}
}

source $PSU_INIT
if {[catch {psu_init} err]} {
    puts "  psu_init error (may be non-fatal): $err"
} else {
    puts "  psu_init: OK"
}
after 1000

# -----------------------------------------------------------------------
# Step 4: PS-PL isolation removal (autoboot fires here)
# -----------------------------------------------------------------------
puts "\nStep 4: PS-PL isolation removal (autoboot fires)..."
if {[catch {
    targets -set -nocase -filter {name =~ "PSU"}
    psu_ps_pl_isolation_removal
    psu_ps_pl_reset_config
    after 500
    puts "  OK  autoboot has triggered"
} err]} {
    puts "  BLOCKED: $err"
    disconnect; exit 1
}

# -----------------------------------------------------------------------
# Step 4b (v101 NEW): Wait for MIG calibration before letting CPU touch DDR4
# -----------------------------------------------------------------------
# ddr_cal_complete_o is wired to LED AJ15. We do not have a direct read
# path from xsdb to that pin, but the MIG typically calibrates in 1-2 ms
# at 1200 MT/s. Wait 50 ms to be safe, then verify with the canary's
# first marker (DTCM 0x200 = 0xD7000001).
#
# If the canary marker never appears, calibration likely failed 
# see Vivado HW Manager ? ILA core ? cal_post_status[8:0].
puts "\nStep 4b: Waiting for MIG calibration (50 ms)..."
after 50
puts "  Done (assumed calibrated)"

# -----------------------------------------------------------------------
# Step 5: A53 bootloop
# -----------------------------------------------------------------------
puts "\nStep 5: A53 bootloop..."
if {[catch {
    targets -set -nocase -filter {name =~ "PSU"}
    mwr 0xFFFF0000 0x14000000
    targets -set -nocase -filter {name =~ "Cortex-A53 #0"}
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
    targets -set -nocase -filter {name =~ "PSU"}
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
puts "Now start UART reader to capture canary output:"
puts "  python3 /tmp/cp2108_uart_reader.py /tmp/uart_v101.log"
puts "Expected (canary): DTCM 0x200 = 0xD7000001 progressing to 0xD700000A"
puts "Expected (DMA OK): 0xC0000000 round-trip 0xDEADBEEF read-back matches"
puts "==="

disconnect
exit