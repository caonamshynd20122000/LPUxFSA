# fsa_gemm_lib.tcl — pure-logic library for driving the FSA 8x8 GEMM from the PS.
#
# No xsdb calls here; every proc is testable with plain tclsh (see fpga/scripts/tests/test_fsa_gemm_lib.tcl).
# The instruction recipe is the one verified in simulation (fpga/sim/tb_soc_fsa_mem.sv, 0/64 mismatches on the
# whole SoC) and is word-for-word identical to fsa_gemm_ktiles() in sw/systolic/fsa_driver.h:
#
#   C[i][j] = sum_{k<nk} sum_t  M_k[i][t] * S_k[j][t]            (C = sum_k M_k x S_k^T)
#
#   S_k  stationary 8x8 FP16 tile (row-major, 128 B)   M_k  moving 8x8 FP16 tile (128 B)
#   C    8x8 FP32 (row-major, 256 B), written once after all K tiles
#
# Register map (FSA config port, NPU address 0x30000000):
#   +0x00 W instruction word   +0x04 W start (bit0)   +0x08 R state (0 IDLE, 1 ACTIVE, 2 DONE)

namespace eval fsa {
    variable FSA_BASE 0x30000000
}

proc fsa::u32 {v} { return [expr {$v & 0xFFFFFFFF}] }

# ---- number formats (exact for small integers) ----------------------------------------------------
# IEEE half precision encode of an integer with |v| < 2048.
proc fsa::fp16_enc {v} {
    if {$v == 0} { return 0 }
    set s [expr {$v < 0 ? 1 : 0}]
    set m [expr {abs($v)}]
    set p 0
    for {set b 0} {$b < 12} {incr b} { if {($m >> $b) & 1} { set p $b } }
    return [expr {($s << 15) | (($p + 15) << 10) | ((($m << (10 - $p)) & 0x3FF))}]
}

# IEEE single precision word -> Tcl double
proc fsa::f32_dec {w} {
    binary scan [binary format i [expr {$w & 0xFFFFFFFF}]] f x
    return $x
}

# ---- instruction builders --------------------------------------------------------------------------
# header [28:24] semId [23] acquireValid [22:20] acquireVal [19] releaseValid [18:16] releaseVal
proc fsa::sem_bits {sid acq aqv rel rlv} {
    return [expr {(($sid & 0x1F) << 24) | (($acq & 1) << 23) | (($aqv & 7) << 20) | (($rel & 1) << 19) | (($rlv & 7) << 16)}]
}

proc fsa::inst_fence {stop dma matrix} {
    return [list [expr {(($matrix & 1) << 28) | (($dma & 1) << 27) | (($stop & 1) << 26)}]]
}

# func: 0 = LOAD (memory -> scratchpad), 1 = STORE (accumulator -> memory)
proc fsa::inst_dma {func accum sram_addr sram_stride mem_addr row_bytes mem_stride rows sem} {
    set w0 [expr {(2 << 29) | $sem | (($func & 0xF) << 12) | (($rows & 0x1FF) << 3)}]
    set w1 [expr {(($sram_addr & 0x3F) << 12) | (($sram_stride & 0x1F) << 7) | (($accum & 1) << 6) | (($mem_stride >> 15) & 0x3F)}]
    set w2 [expr {($row_bytes & 0x3FF) | (($mem_stride & 0x7FFF) << 10) | (($mem_addr & 0x7F) << 25)}]
    set w3 [expr {($mem_addr >> 7) & 0x1FFFFFF}]
    return [list [fsa::u32 $w0] [fsa::u32 $w1] [fsa::u32 $w2] [fsa::u32 $w3]]
}

# func: 0 = LOAD_STATIONARY, 5 = GEMM.  flags: bit0 delayOutput, bit1 revOutput, bit2 revInput
proc fsa::inst_mx {func spad_addr spad_stride flags acc_addr acc_stride acc_zero sem wait_prev} {
    set w0 [expr {(1 << 29) | $sem | (($func & 0x1F) << 11) | (($wait_prev & 1) << 10)}]
    set w1 [expr {(($spad_addr & 0x3F) << 12) | (($spad_stride & 0x1F) << 7) | (($flags & 7) << 4)}]
    set w2 [expr {(($acc_addr & 0xF) << 12) | (($acc_stride & 0x1F) << 7) | (($acc_zero & 1) << 6)}]
    return [list [fsa::u32 $w0] [fsa::u32 $w1] [fsa::u32 $w2]]
}

# Returns {run1 run2}: instruction word lists of the accumulate run and of the store run.
proc fsa::gemm_program {stat_addr stat_stride mov_addr mov_stride nk c_addr} {
    set run1 {}
    for {set k 0} {$k < $nk} {incr k} {
        lappend run1 {*}[fsa::inst_dma 0 0 0 1 [expr {$stat_addr + $k * $stat_stride}] 16 16 8 [fsa::sem_bits 0 1 0 1 1]]
        lappend run1 {*}[fsa::inst_mx 0 7 -1 0 0 0 0 [fsa::sem_bits 0 1 1 1 0] 0]
        lappend run1 {*}[fsa::inst_dma 0 0 8 1 [expr {$mov_addr + $k * $mov_stride}] 16 16 8 [fsa::sem_bits 1 1 0 1 1]]
        lappend run1 {*}[fsa::inst_mx 5 8 1 1 0 1 [expr {$k == 0}] [fsa::sem_bits 1 1 1 1 0] 0]
    }
    lappend run1 {*}[fsa::inst_fence 1 1 1]
    set run2 {}
    lappend run2 {*}[fsa::inst_dma 1 1 0 1 $c_addr 32 32 8 [fsa::sem_bits 2 0 0 1 1]]
    lappend run2 {*}[fsa::inst_fence 1 1 1]
    return [list $run1 $run2]
}

# ---- tiles and reference -----------------------------------------------------------------------------
# Deterministic small-integer test tiles (same formulas as the simulation testbenches).
proc fsa::tile_s {k} {
    set t {}
    for {set i 0} {$i < 8} {incr i} { set r {}
        for {set j 0} {$j < 8} {incr j} { lappend r [expr {(($i*7 + $j*3 + 2*$i*$j + 5*$k) % 11) - 5}] }
        lappend t $r }
    return $t
}
proc fsa::tile_m {k} {
    set t {}
    for {set i 0} {$i < 8} {incr i} { set r {}
        for {set j 0} {$j < 8} {incr j} { lappend r [expr {(($i*5 + $j*3 + $i*$j + 3*$k) % 13) - 6}] }
        lappend t $r }
    return $t
}

# 8x8 integer tile -> 32 little-endian 32-bit words (two FP16 per word, row-major)
proc fsa::tile_words {tile} {
    set words {}
    foreach row $tile {
        for {set j 0} {$j < 8} {incr j 2} {
            lappend words [expr {([fsa::fp16_enc [lindex $row [expr {$j+1}]]] << 16) | [fsa::fp16_enc [lindex $row $j]]}]
        }
    }
    return $words
}

# Reference: C[i][j] = sum_k sum_t M_k[i][t] * S_k[j][t]   -> list of 64 ints, row-major
proc fsa::reference {nk} {
    set c {}
    for {set i 0} {$i < 8} {incr i} {
        for {set j 0} {$j < 8} {incr j} {
            set sum 0
            for {set k 0} {$k < $nk} {incr k} {
                set m [fsa::tile_m $k]; set s [fsa::tile_s $k]
                for {set t 0} {$t < 8} {incr t} {
                    incr sum [expr {[lindex $m $i $t] * [lindex $s $j $t]}]
                }
            }
            lappend c $sum
        }
    }
    return $c
}
