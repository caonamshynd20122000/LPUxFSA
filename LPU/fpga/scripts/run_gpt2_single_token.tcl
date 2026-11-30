# run_gpt2_single_token.tcl  load the single-token GPT-2 firmware into the ITCM of one board, run it, report the result.
#   xsdb fpga/scripts/run_gpt2_single_token.tcl <firmware.bin> [timeout_s]
# env: HW_SERVER_URL (default tcp:172.16.36.2:3121)  JTAG_SERIAL (default 210308A65523)  EXPECT_TOKEN (default 11)
# Needs, in this power cycle: por_bringup_zcu102_v103.tcl, then weight_loader.tcl with the transposed-tile blob.
# Firmware = bazel //sw/systolic:gpt2_inference_hardware_int_fpga (.bin).  Result mirror in SRAM (PS = NPU + 0x420000000):
#   0x20050000 0x5A5A0001 main entered     0x20050004 0x5A5A0002 done / 0x5A5AEEEE failed
#   0x20050008 next token                  0x2005000C/0x20050010 cycles lo/hi
#   0x20050014 fsa_fc_status on failure (1 bad shape, 2 FSA timeout, 3 input too large)
# Only SRAM is read (safe aperture); DTCM, DDR4 and the FSA registers are never read here.

if {$argc < 1} { puts "usage: xsdb run_gpt2_single_token.tcl <firmware.bin> \[timeout_s\]"; exit 1 }
set BIN [lindex $argv 0]
set timeout_s 1800
if {$argc > 1} { set timeout_s [lindex $argv 1] }
if {![file exists $BIN]} { puts "ERROR: firmware not found: $BIN"; exit 1 }
if {[file size $BIN] >= 1048576} { puts "ERROR: $BIN is >= 1 MB; dow -data of that size wedges the DAP"; exit 1 }

set hw_server_url "tcp:172.16.36.2:3121"
if {[info exists ::env(HW_SERVER_URL)] && $::env(HW_SERVER_URL) ne ""} { set hw_server_url $::env(HW_SERVER_URL) }
set jtag_serial "210308A65523"
if {[info exists ::env(JTAG_SERIAL)] && $::env(JTAG_SERIAL) ne ""} { set jtag_serial $::env(JTAG_SERIAL) }
set expect_token 11
if {[info exists ::env(EXPECT_TOKEN)] && $::env(EXPECT_TOKEN) ne ""} { set expect_token $::env(EXPECT_TOKEN) }

proc sel {pat} {
    global jtag_serial
    set f [format {jtag_cable_serial == "%s" && name =~ "%s"} $jtag_serial $pat]
    targets -set -nocase -filter $f
}
proc rd {a} { return [lindex [mrd -value -force $a] 0] }

set DBG 0x400000000
set CSR [expr {$DBG + 0x00200000}]
set PC  [expr {$CSR + 0x4}]
set M   0x420050000

puts "Connecting to hw_server at $hw_server_url..."
connect -url $hw_server_url
if {[string first $jtag_serial [jtag targets]] < 0} {
    puts "FAILED: no JTAG cable with serial $jtag_serial on $hw_server_url.  Cables there:"
    puts [jtag targets]
    disconnect; exit 1
}
puts "Board: JTAG cable serial $jtag_serial"
configparams force-mem-access 1
after 500
sel "PSU"

puts "Clear result mirror, hold reset (CSR=0x3), PC_START=0, load ITCM ($BIN, [file size $BIN] bytes)..."
mwr -force $CSR 0x00000003; after 20
foreach off {0x00 0x04 0x08 0x0C 0x10 0x14} { mwr -force [expr {$M + $off}] 0x00000000 }
mwr -force $PC 0x00000000
dow -data $BIN $DBG
mwr -force $CSR 0x00000001; after 20      ;# release clock gate
mwr -force $CSR 0x00000000; after 200     ;# release reset -> run from PC 0
puts "Core released.  Waiting up to ${timeout_s}s for the done marker (polling SRAM every 2 s)..."

set t0 [clock seconds]
set state running
set entered 0
while {[expr {[clock seconds] - $t0}] < $timeout_s} {
    after 2000
    set mk [rd [expr {$M + 0x04}]]
    if {!$entered && [rd $M] == 0x5A5A0001} { set entered 1; puts "  main() entered at t+[expr {[clock seconds] - $t0}]s" }
    if {$mk == 0x5A5A0002} { set state done; break }
    if {$mk == 0x5A5AEEEE} { set state failed; break }
}
set dt [expr {[clock seconds] - $t0}]

puts "============================================================"
if {$state eq "done"} {
    set token [rd [expr {$M + 0x08}]]
    set cyc [expr {([rd [expr {$M + 0x10}]] << 32) | [rd [expr {$M + 0x0C}]]}]
    puts "finished after ~${dt}s (wall)"
    puts "next token = $token   (expected $expect_token)"
    puts "cycles     = $cyc   (~[format %.2f [expr {$cyc / 50.0e6}]] s at 50 MHz)"
    if {$token == $expect_token} { puts "RESULT PASS" } else { puts "RESULT FAIL (token differs)" }
} elseif {$state eq "failed"} {
    set st [rd [expr {$M + 0x14}]]
    puts "firmware reported failure, fsa_fc_status = $st (1 bad shape, 2 FSA timeout, 3 input too large)"
    puts "RESULT FAIL"
} else {
    puts "no done marker after ${dt}s.  mirror: \[0x00\]=[format 0x%08X [rd $M]]  \[0x04\]=[format 0x%08X [rd [expr {$M + 0x04}]]]"
    if {!$entered} { puts "main() was never entered: boot/ITCM problem (check bring-up, firmware .bin)" } \
    else           { puts "main() entered but did not finish: stuck in an FSA/DMA wait, or just slow (raise timeout_s)" }
    puts "RESULT FAIL (timeout)"
}
puts "============================================================"
disconnect
exit
