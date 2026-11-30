# por_bringup_zcu102.tcl — ZCU102 bringup for v50 bitstream
#
# Bringup session lessons (2026-05-13):
#   rst -dap   : clears JTAG error state; if PS was already initialized, reveals PSU
#   rst -srst  : fully resets PS back to uninitialized; use ONLY if PS not initialized
#   fpga -file : must come FIRST — blocks until JTAG chain is fully enumerated
#   configparams force-mem-access 1  (not force-mem-accesses — different parameter)
#   psu_init requires PSU or DAP context; "Context does not support memory read"
#              means the target is PL or PMU (no memory access)
#   After rst -srst, wait ≥8s for PMU ROM to init LPD before running psu_init
#
# Sequence:
#   1. fpga -file     — force JTAG enumeration + program PL
#   2. rst -dap       — clear JTAG error (if DAP present: PS already initialized)
#      OR rst -srst   — reset PS (if DAP absent: trigger PMU ROM re-init)
#   3. psu_init       — configure PS PLLs/clocks
#   4. isolation      — remove PS-PL isolation
#   5. A53 bootloop   — stable JTAG access
#   6. GPIO check     — confirm PL fabric alive
#
# Usage: xsdb por_bringup_zcu102.tcl

connect
configparams force-mem-access 1
after 6000

# -----------------------------------------------------------------------
# Step 1: Program v50 bitstream
# targets -set PL blocks until hw_server fully enumerates JTAG chain.
# -----------------------------------------------------------------------
puts "\nStep 1: Program v50 bitstream..."
if {[catch {
    targets -set -nocase -filter {name =~ "PL"}
    fpga -file "./lpu_zcu102_v50.bit"
    after 1000
    puts "  OK"
} err]} {
    puts "  FAILED: $err"
    puts "  Check: JTAG USB cable, hw_server, lpu_zcu102_v50.bit in current directory"
    disconnect; exit 1
}

# -----------------------------------------------------------------------
# Step 2: Reset sequence
#   Case A: DAP present → PS may already be initialized → rst -dap first
#   Case B: DAP absent / PSU visible → PS reset by prior script → rst -srst
#           to trigger PMU ROM re-init, then wait 8s before psu_init
# -----------------------------------------------------------------------
puts "\nStep 2: Reset sequence..."

set dap_rst_ok 0
if {![catch {targets -set -nocase -filter {name =~ "*DAP*"}} err]} {
    if {![catch {rst -dap} err2]} {
        puts "  rst -dap: OK (PS may be initialized — check targets)"
        set dap_rst_ok 1
        after 1000
    } else {
        puts "  rst -dap on DAP: $err2"
    }
}

# Check if PSU is now visible with FPD powered (A53 in "Reset" or "L2 Cache Reset")
set psu_fpd_ok 0
if {![catch {targets -set -nocase -filter {name =~ "PSU"}} err]} {
    # Check if PSU is in a workable state by trying a read.
    # mrd -value returns just the integer; mrd -force returns "ADDR: VAL".
    if {![catch {mrd -value -force 0xFF5E0024} r]} {
        puts "  PSU/LPD accessible (IOPLL FRAC_CFG = 0x[format %08X $r])"
        set psu_fpd_ok 1
    }
}

if {!$psu_fpd_ok} {
    puts "  PSU LPD not accessible — running rst -srst to trigger PMU ROM re-init..."
    if {![catch {
        targets -set -nocase -filter {name =~ "*PS TAP*"}
        rst -srst
        puts "  rst -srst: OK"
        puts "  Waiting 8s for PMU ROM to initialize LPD..."
        after 8000
        targets -set -nocase -filter {name =~ "PSU"}
        if {![catch {mrd -value -force 0xFF5E0024} r]} {
            puts "  PSU/LPD now accessible (IOPLL FRAC_CFG = 0x[format %08X $r])"
            set psu_fpd_ok 1
        } else {
            puts "  PSU/LPD still not accessible after rst -srst"
        }
    } err]} {} else {
        puts "  rst -srst: FAILED ($err)"
    }
}

# -----------------------------------------------------------------------
# Step 3: psu_init — configure PS PLLs and FCLK0
# Run on PSU context (now accessible after rst sequence above).
# -----------------------------------------------------------------------
puts "\nStep 3: psu_init..."
set PSU_INIT ""
foreach candidate {
    "vivado_v49/lpu_v49.gen/sources_1/bd/zynq_ps_subsystem/ip/zynq_ps_subsystem_zynq_ultra_ps_e_0_0/psu_init.tcl"
    "vivado_v45/lpu_v45.gen/sources_1/bd/zynq_ps_subsystem/ip/zynq_ps_subsystem_zynq_ultra_ps_e_0_0/psu_init.tcl"
} {
    if {[file exists $candidate]} { set PSU_INIT $candidate; break }
}
if {$PSU_INIT eq ""} { puts "ERROR: psu_init.tcl not found"; disconnect; exit 1 }
puts "  Using: $PSU_INIT"

if {[catch {targets -set -nocase -filter {name =~ "PSU"}} err]} {
    puts "  WARNING: PSU target not found; psu_init will run in DAP context"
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
# Step 4: PS-PL isolation removal
# -----------------------------------------------------------------------
puts "\nStep 4: PS-PL isolation removal..."
if {[catch {
    targets -set -nocase -filter {name =~ "PSU"}
    psu_ps_pl_isolation_removal
    psu_ps_pl_reset_config
    after 500
    puts "  OK"
} err]} {
    puts "  BLOCKED: $err"
    puts ""
    puts "  PSU target not found or inaccessible."
    puts "  Last resort: hardware power cycle"
    puts "    ZCU102 SW1 rocker switch: off → 5s → on"
    puts "    Then re-run: xsdb por_bringup_zcu102.tcl"
    disconnect; exit 1
}

# -----------------------------------------------------------------------
# Step 5: A53 bootloop for stable JTAG memory access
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
# Step 6: Confirm PL fabric alive
# -----------------------------------------------------------------------
puts "\nStep 6: AXI GPIO (0xA0000000)..."
if {[catch {
    set gpio [mrd -value 0xA0000000]
    puts "  GPIO = 0x[format %08X $gpio]"
    if {$gpio != 0} {
        puts "  SUCCESS: PL FABRIC ALIVE"
        puts "  Run: xsdb h1_verify_v50.tcl"
    } else {
        puts "  WARNING: GPIO reads 0 — FCLK0 may not be running"
    }
} err]} {
    puts "  GPIO FAILED: $err"
    puts "  AP timeout = FCLK0 not configured (psu_init error) or PS-PL isolation active"
    puts "  Re-run this script or power cycle if repeated"
}

puts "\n=== Final targets ==="
targets
puts "==="

disconnect
exit
