# fpga_tokps.tcl - run a single-token GPT-2 payload on the ZCU102 and report
# cycles and tok/s (FSA / SA bring-up).
#
# Usage (from the repo root, after por_bringup_zcu102_v101.tcl + weight_loader.tcl):
#   xsdb fpga/scripts/fpga_tokps.tcl <payload.bin> [timeout_seconds]
#
# Environment:
#   HW_SERVER_URL  default tcp:172.19.25.2:3121
#   TARGET_SERIAL  optional JTAG cable serial filter (only needed if the
#                  hw_server sees several boards)
#   CLK_HZ         core clock used for tok/s, default 100e6
#
# Loads the payload to ITCM with the core held in reset, runs it, polls the SRAM
# mirror written by gpt2_inference_hardware.c:
#   0x420050000 = 0x5A5A0001  main entered
#   0x420050004 = 0x5A5A0002  inference done
#   0x420050008 = next token
#   0x42005000C/0x420050010 = total_cycles lo/hi
# If it does not finish, the core is halted through the debug module and
# dpc/ra/sp/a0..a3 are printed, then the core is resumed.

if {[llength $argv] < 1} { puts "usage: xsdb fpga_tokps.tcl <payload.bin> \[timeout_s\]"; exit 1 }
set BIN [lindex $argv 0]
set TIMEOUT_S 30
if {[llength $argv] > 1} { set TIMEOUT_S [lindex $argv 1] }
if {![file exists $BIN]} { puts "ERROR: payload not found: $BIN"; exit 1 }

set URL "tcp:172.19.25.2:3121"
if {[info exists ::env(HW_SERVER_URL)] && $::env(HW_SERVER_URL) ne ""} { set URL $::env(HW_SERVER_URL) }
set SERIAL ""
if {[info exists ::env(TARGET_SERIAL)]} { set SERIAL $::env(TARGET_SERIAL) }
set CLK_HZ 100.0e6
if {[info exists ::env(CLK_HZ)] && $::env(CLK_HZ) ne ""} { set CLK_HZ $::env(CLK_HZ) }

set DBG 0x400000000
set CSR 0x400200000
set FLAG_MAIN 0x420050000
set FLAG_DONE 0x420050004
set FLAG_TOK  0x420050008
set FLAG_CLO  0x42005000C
set FLAG_CHI  0x420050010

proc rd {a} { return [lindex [mrd -value -force $a] 0] }

puts "Connecting to $URL ..."
connect -url $URL
configparams force-mem-access 1
after 200
if {$SERIAL ne ""} {
    targets -set -nocase -filter "name =~ \"PSU\" && jtag_cable_serial =~ \"*$SERIAL*\""
} else {
    targets -set -nocase -filter {name =~ "PSU"}
}

# Debug-module access through the Core CSR window (op: 1=READ, 2=WRITE).
proc dm {reg data op} {
    global CSR
    mwr -force [expr {$CSR+0x814}] 0
    mwr -force [expr {$CSR+0x800}] $reg
    mwr -force [expr {$CSR+0x804}] $data
    mwr -force [expr {$CSR+0x808}] $op
    set i 0
    for {set i 0} {$i < 100} {incr i} {
        if {([rd [expr {$CSR+0x814}]] & 2) != 0} { break }
        after 20
    }
    set d [rd [expr {$CSR+0x80C}]]
    mwr -force [expr {$CSR+0x814}] 0
    if {$i == 100} { puts "  WARNING: no DM response for reg $reg" }
    return $d
}
proc gpr {n}  { dm 0x17 [expr {0x00200000 | (0x1000 + $n)}] 2; return [dm 0x4 0 1] }
proc csrr {n} { dm 0x17 [expr {0x00200000 | $n}] 2;            return [dm 0x4 0 1] }

puts "Hold core in reset, load $BIN ..."
mwr -force $CSR 0x00000003
after 50
mwr -force [expr {$CSR+4}] 0x00000000
foreach a [list $FLAG_MAIN $FLAG_DONE $FLAG_TOK $FLAG_CLO $FLAG_CHI] { mwr -force $a 0 }
dow -data $BIN $DBG
after 100

# ITCM readback of the first 4 words against the file.
set fh [open $BIN rb]
set head [read $fh 16]
close $fh
binary scan $head iiii f0 f1 f2 f3
set exp [list [expr {$f0 & 0xFFFFFFFF}] [expr {$f1 & 0xFFFFFFFF}] [expr {$f2 & 0xFFFFFFFF}] [expr {$f3 & 0xFFFFFFFF}]]
set got [list]
foreach off {0 4 8 12} { lappend got [rd [expr {$DBG + $off}]] }
if {$exp eq $got} {
    puts "ITCM readback OK ([format %08X [lindex $got 0]] ...)"
} else {
    puts "ERROR: ITCM readback mismatch"
    set sf ""; foreach v $exp { append sf [format "%08X " $v] }
    set si ""; foreach v $got { append si [format "%08X " $v] }
    puts "  file : $sf"
    puts "  itcm : $si"
    disconnect
    exit 1
}

puts "Run ..."
mwr -force $CSR 0x00000001
after 20
mwr -force $CSR 0x00000000
after 200

set done 0
set polls [expr {$TIMEOUT_S * 2}]
for {set i 0} {$i < $polls} {incr i} {
    after 500
    set m [rd $FLAG_MAIN]
    set d [rd $FLAG_DONE]
    if {$d == 0x5A5A0002} { set done 1; break }
}

puts ""
puts "================ RESULT ================"
puts [format "main  = 0x%08X (want 0x5A5A0001)" [rd $FLAG_MAIN]]
puts [format "done  = 0x%08X (want 0x5A5A0002)" [rd $FLAG_DONE]]
puts [format "token = %d" [rd $FLAG_TOK]]
if {$done} {
    set cyc [expr {([rd $FLAG_CHI] << 32) | [rd $FLAG_CLO]}]
    puts "total_cycles = $cyc"
    puts [format "latency       = %.3f ms @ %.0f MHz" [expr {double($cyc) / $CLK_HZ * 1000.0}] [expr {$CLK_HZ / 1.0e6}]]
    puts [format "tok/s         = %.3f" [expr {$CLK_HZ / double($cyc)}]]
} else {
    puts "NOT DONE after ${TIMEOUT_S}s - inspecting core"
    dm 0x10 0x80000001 2
    set halted 0
    for {set k 0} {$k < 50} {incr k} {
        set s [dm 0x11 0 1]
        if {($s >> 9) & 1} { set halted 1; break }
        after 20
    }
    if {$halted} {
        puts [format "dpc = 0x%08X" [csrr 0x7B1]]
        puts [format "ra  = 0x%08X" [gpr 1]]
        puts [format "sp  = 0x%08X" [gpr 2]]
        foreach n {10 11 12 13} { puts [format "a%d  = 0x%08X" [expr {$n-10}] [gpr $n]] }
        dm 0x10 0x40000001 2
        after 50
        dm 0x10 0x00000001 2
    } else {
        puts "could not halt core"
    }
}
puts "========================================"
disconnect
exit
