# Plain-tclsh tests for fsa_gemm_lib.tcl.   tclsh fpga/scripts/tests/test_fsa_gemm_lib.tcl [c_words_file nk]
#
# The optional arguments cross-check the instruction stream against the one printed by the C driver
# (sw/systolic/fsa_driver.h, host build) -- both are verified against the simulated whole SoC.
set here [file dirname [file normalize [info script]]]
source [file join $here .. fsa_gemm_lib.tcl]

set fails 0
proc check {name got want} {
    global fails
    if {$got eq $want} { puts "PASS  $name" } else { puts "FAIL  $name: got '$got' want '$want'"; incr fails }
}

# FP16 encode of exactly-representable integers
check fp16(0)   [fsa::fp16_enc 0]   0
check fp16(1)   [format %04X [fsa::fp16_enc 1]]   3C00
check fp16(-5)  [format %04X [fsa::fp16_enc -5]]  C500
check fp16(4)   [format %04X [fsa::fp16_enc 4]]   4400
check fp16(-2)  [format %04X [fsa::fp16_enc -2]]  C000
check fp16(5)   [format %04X [fsa::fp16_enc 5]]   4500
check fp16(-6)  [format %04X [fsa::fp16_enc -6]]  C600
# FP32 decode
check f32(-124.0) [fsa::f32_dec 0xC2F80000] -124.0
check f32(36.0)   [fsa::f32_dec 0x42100000] 36.0

# first words of the verified recipe (taken from the simulation trace): DMA LD stationary, LOAD_STATIONARY
set prog [fsa::gemm_program 0xC0000000 128 0x20050000 128 2 0x20040200]
set run1 [lindex $prog 0]
check run1_len(nk=2)   [llength $run1] 29
check dma_w0           [format %08x [lindex $run1 0]] 40890040
check dma_w3           [format %08x [lindex $run1 3]] 01800000
check ldstat_w0        [format %08x [lindex $run1 4]] 20980000
check ldstat_w1        [format %08x [lindex $run1 5]] 00007f80
# tile packing: row 0 of S_0 is {-5 -2 1 4 -4 -1 2 5} -> words 0xC000C500 0x44003C00 0xBC00C400 0x45004000
check tile_words_row0  [lrange [fsa::tile_words [fsa::tile_s 0]] 0 3] [list [expr {0xC000C500}] [expr {0x44003C00}] [expr {0xBC00C400}] [expr {0x45004000}]]

# optional cross-check against the C driver stream
if {$argc >= 2} {
    set cfile [lindex $argv 0]; set nk [lindex $argv 1]
    set prog [fsa::gemm_program 0xC0000000 128 0x20050000 128 $nk 0x20040200]
    set want {}
    set f [open $cfile]; foreach line [split [read $f] "\n"] {
        if {[llength $line] == 3 && [lindex $line 0] eq "W"} { lappend want [lindex $line 1] [lindex $line 2] }
    }
    close $f
    set got {}
    lappend got 30000004 00000001
    foreach w [lindex $prog 0] { lappend got 30000000 [format %08x $w] }
    lappend got 30000004 00000001
    foreach w [lindex $prog 1] { lappend got 30000000 [format %08x $w] }
    check "stream_vs_C_driver(nk=$nk)" $got $want
}

puts [expr {$fails == 0 ? "ALL PASS" : "$fails FAILED"}]
exit [expr {$fails != 0}]
