# fpga_run_read_v101.tcl — load the GPT-2 generate payload to ITCM, run it, poll
# the done-marker, and decode the perf mirror. Mirror at 0x20035000 (debug-host
# 0x420035000) for the full-buffer LM-head relayout (logits reclaim 0x20000000).
# Reuses the proven v93 debug_host reset/start sequence. SRAM reads are safe.
#   xsdb fpga/scripts/fpga_run_read_v101.tcl <payload.bin>
set BIN [lindex $argv 0]
if {![file exists $BIN]} { puts "ERROR: bin not found: $BIN"; exit 1 }
set DBG 0x400000000
set CSR [expr {$DBG + 0x00200000}]   ;# highmem Core CSR
set PC  [expr {$CSR + 0x4}]          ;# PC_START
set M   0x420035000                  ;# perf mirror (NPU 0x20035000)

connect
configparams force-mem-access 1
targets -set -nocase -filter {name =~ "PSU"}
proc rd {a} { return [lindex [mrd -value $a] 0] }

puts "Hold reset (CSR=0x3), PC_START=0, load ITCM ($BIN)..."
mwr $CSR 0x00000003; after 20
mwr $PC  0x00000000
dow -data $BIN $DBG
mwr $CSR 0x00000001; after 20        ;# release clock gate
mwr $CSR 0x00000000; after 200       ;# release reset -> run from PC 0

puts "Waiting for generate to finish (mirror done marker 0x6E000002)..."
set done 0
for {set i 0} {$i < 120} {incr i} {
    after 1000
    if {[rd $M] == 0x6E000002} { set done 1; puts "  done at ~${i}s"; break }
}
if {!$done} { puts "  WARNING: done not seen; last marker = [format 0x%08X [rd $M]]" }

set nnew [rd [expr {$M+0x04}]]
set lo   [rd [expr {$M+0x08}]]; set hi [rd [expr {$M+0x0C}]]
set cyc  [expr {($hi<<32)|$lo}]
puts "============================================================"
puts "prompt_len  = [rd [expr {$M+0x10}]]"
puts "N_NEW       = $nnew"
puts "gen_cycles  = $cyc"
if {$cyc>0 && $nnew>0} {
    puts "tok/s@100MHz = [format %.3f [expr {double($nnew)/(double($cyc)/100.0e6)}]]   (v93 baseline 3.48)"
}
puts -nonewline "tokens      ="
for {set i 0} {$i<$nnew} {incr i} { puts -nonewline " [rd [expr {$M+0x14+4*$i}]]" }
puts ""
puts "--- per-phase cycles (rq = the R1 target; should drop vs v93) ---"
set names {fillA pack loadB compC acc elt ln rq res gelu mm}
for {set i 0} {$i<11} {incr i} {
    set pl [rd [expr {$M+0x200+8*$i}]]; set ph [rd [expr {$M+0x204+8*$i}]]
    puts [format "  %-6s = %d" [lindex $names $i] [expr {($ph<<32)|$pl}]]
}
puts "============================================================"
disconnect
exit
