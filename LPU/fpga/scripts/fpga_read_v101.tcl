# fpga_read_v101.tcl — read the GPT-2 generate perf mirror after a v101 run.
# The mirror MOVED for the 44-token relayout: 0x20006000 (debug-host 0x420006000),
# was 0x20048000 on v88-v94. Reading SRAM via debug-host is SAFE (unlike UART/
# GPIO/DMA). Run in the same xsdb session right after fpga_run (target already set),
# or standalone:  xsdb fpga/scripts/fpga_read_v101.tcl
if {[llength [targets]] == 0} { connect; after 4000 }
set M 0x420006000
proc rd {a} { return [lindex [mrd -value $a] 0] }

puts "done_marker = [format 0x%08X [rd $M]]   (0x6E000002 = done)"
set nnew   [rd [expr {$M + 0x04}]]
set lo     [rd [expr {$M + 0x08}]]
set hi     [rd [expr {$M + 0x0C}]]
set cyc    [expr {($hi << 32) | $lo}]
set plen   [rd [expr {$M + 0x10}]]
puts "prompt_len  = $plen"
puts "N_NEW       = $nnew"
puts "gen_cycles  = $cyc"
if {$cyc > 0 && $nnew > 0} {
    puts "tok/s @100MHz= [format %.3f [expr {double($nnew) / (double($cyc) / 100.0e6)}]]  (v93 baseline 3.48)"
}
puts -nonewline "tokens      ="
for {set i 0} {$i < $nnew} {incr i} { puts -nonewline " [rd [expr {$M + 0x14 + 4*$i}]]" }
puts ""

# WL_PROFILE_SUBSTEP breakdown (mirror+0x80, 11 x uint64). With WL_HW_REQUANT the
# 'rq' bucket (scalar requant) should DROP vs v93 — that is the R1 effect to confirm.
puts "--- per-phase cycles (rq = the R1 target) ---"
set names {fillA pack loadB compC acc elt ln rq res gelu mm}
for {set i 0} {$i < 11} {incr i} {
    set pl [rd [expr {$M + 0x80 + 8*$i}]]
    set ph [rd [expr {$M + 0x84 + 8*$i}]]
    puts [format "  %-6s = %d" [lindex $names $i] [expr {($ph << 32) | $pl}]]
}
