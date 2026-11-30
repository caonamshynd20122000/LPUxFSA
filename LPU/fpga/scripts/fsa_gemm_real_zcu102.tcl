# fsa_gemm_real_zcu102.tcl — run the FSA 8x8 GEMM from the PS on the real memory path (bitstream >= v102).
#
#   xsdb fpga/scripts/fsa_gemm_real_zcu102.tcl [nk]          ;# nk = number of K tiles (default 4)
#
# What it does (the same sequence as fpga/sim/tb_soc_fsa_mem.sv, which passes 0/64 on the simulated SoC):
#   1. park the RISC-V core in reset (it must not touch DDR4/SRAM while the test runs)
#   2. write nk stationary tiles to PL-DDR4 (NPU 0xC0000000) and nk moving tiles to SRAM (NPU 0x20050000),
#      fill the result tile in SRAM (NPU 0x20040200) with the sentinel 0xDEADBEEF
#   3. START, stream the accumulate program, wait for DONE
#   4. START, stream the store program, wait for DONE
#   5. wait until all 64 result words left the sentinel (DONE can rise before the last store is acknowledged:
#      the PLIC irq is gated on that, the state register is not), read C back and compare with the reference
#
# NPU address A is reached through the debug window at 0x4_0000_0000 + A.
# NOT YET RUN ON HARDWARE: written against the simulated SoC; first run on a v102 bitstream is the first
# hardware test of this path.
set here [file dirname [file normalize [info script]]]
source [file join $here fsa_gemm_lib.tcl]

set nk [expr {$argc > 0 ? [lindex $argv 0] : 4}]
set DBG   0x400000000
set CSR   [expr {$DBG + 0x00200000}]          ;# highmem core CSR (bit0 clock gate, bit1 reset), as in fpga_run_read_v101.tcl
set FSA   [expr {$DBG + 0x30000000}]
set S_ADDR 0xC0000000                          ;# stationary tiles, PL-DDR4
set M_ADDR 0x20050000                          ;# moving tiles, SRAM
set C_ADDR 0x20040200                          ;# result tile, SRAM
set SENT   0xDEADBEEF

# hw_server: HW_SERVER_URL=tcp:<host>:3121 (same variable as the bring-up scripts), default = local hw_server
if {[info exists ::env(HW_SERVER_URL)] && $::env(HW_SERVER_URL) ne ""} {
    connect -url $::env(HW_SERVER_URL)
} else {
    connect
}
configparams force-mem-access 1
targets -set -nocase -filter {name =~ "PSU"}

proc rd {a} { return [expr {[lindex [mrd -value $a] 0] & 0xFFFFFFFF}] }
proc wr {a v} { mwr $a $v }

puts "== park the core in reset =="
wr $CSR 0x00000003
after 20

puts "== load $nk K tiles =="
for {set k 0} {$k < $nk} {incr k} {
    set sw [fsa::tile_words [fsa::tile_s $k]]
    set mw [fsa::tile_words [fsa::tile_m $k]]
    set a [expr {$DBG + $S_ADDR + $k * 128}]
    foreach w $sw { wr $a $w; set a [expr {$a + 4}] }
    set a [expr {$DBG + $M_ADDR + $k * 128}]
    foreach w $mw { wr $a $w; set a [expr {$a + 4}] }
}
for {set r 0} {$r < 64} {incr r} { wr [expr {$DBG + $C_ADDR + 4*$r}] $SENT }

# read back one stationary and one moving word as a quick load check
set s0 [rd [expr {$DBG + $S_ADDR}]]; set m0 [rd [expr {$DBG + $M_ADDR}]]
puts [format "load check: DDR4\[0\]=%08X (exp %08X)  SRAM\[0\]=%08X (exp %08X)" $s0 [lindex [fsa::tile_words [fsa::tile_s 0]] 0] \
      $m0 [lindex [fsa::tile_words [fsa::tile_m 0]] 0]]

set prog [fsa::gemm_program $S_ADDR 128 $M_ADDR 128 $nk $C_ADDR]

proc run_program {words} {
    global FSA
    wr [expr {$FSA + 0x4}] 1                          ;# START first, then the instructions
    for {set i 0} {$i < 200} {incr i} {               ;# wait until the previous DONE has cleared
        if {([rd [expr {$FSA + 0x8}]] & 3) != 2} break
    }
    foreach w $words { wr $FSA $w }
    for {set i 0} {$i < 20000} {incr i} {
        if {([rd [expr {$FSA + 0x8}]] & 3) == 2} { return $i }
    }
    return -1
}

puts "== run 1: accumulate =="
set r1 [run_program [lindex $prog 0]]
puts "   state polls to DONE: $r1"
puts "== run 2: store =="
set r2 [run_program [lindex $prog 1]]
puts "   state polls to DONE: $r2"
if {$r1 < 0 || $r2 < 0} { puts "RESULT FAIL (FSA did not reach DONE)"; exit 1 }

puts "== wait for the store to land =="
set landed 0
for {set t 0} {$t < 200 && !$landed} {incr t} {
    set landed 1
    for {set r 0} {$r < 64} {incr r} {
        if {[rd [expr {$DBG + $C_ADDR + 4*$r}]] == $SENT} { set landed 0; break }
    }
}
if {!$landed} { puts "RESULT FAIL (result tile still holds the sentinel)"; exit 1 }

set ref [fsa::reference $nk]
set bad 0
for {set i 0} {$i < 8} {incr i} {
    set row {}
    for {set j 0} {$j < 8} {incr j} {
        set v [fsa::f32_dec [rd [expr {$DBG + $C_ADDR + 4*($i*8+$j)}]]]
        lappend row [format %7d [expr {int($v)}]]
        if {$v != [lindex $ref [expr {$i*8+$j}]]} { incr bad }
    }
    puts "row $i: [join $row {}]"
}
puts "perf: exec=[rd [expr {$FSA + 0x0C}]] cycles, dma_active=[rd [expr {$FSA + 0x18}]], enq=[rd [expr {$FSA + 0x2C}]] deq=[rd [expr {$FSA + 0x30}]]"
puts [expr {$bad == 0 ? "RESULT PASS (nk=$nk, 0 mismatches / 64)" : "RESULT FAIL (nk=$nk, $bad mismatches / 64)"}]
exit [expr {$bad != 0}]
