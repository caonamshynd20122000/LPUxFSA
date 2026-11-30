# weight_loader_lib.tcl — pure-logic library for the DDR4 weight loader.
#
# No xsdb calls here; all procs are testable with plain tclsh.
# Source this from weight_loader.tcl, which provides the xsdb entry point.
#
# Defaults (callers may override via wl_parse_args or direct assignment):
#   PS_DDR_BASE  0x4C0000000   — debug-host aperture for NPU PL-DDR4 0xC0000000
#   CHUNK_SIZE   1048576       — 1 MB per dow -data transfer (DAP safety limit)

# ---------------------------------------------------------------------------
# wl_parse_args argv
#   Parses the command-line argv list for weight_loader.tcl.
#   Returns a dict with keys:
#     bin        — path to binary blob (required)
#     base_addr  — PS debug-host PL-DDR4 base (default: 0x4C0000000)
#     chunk_size — bytes per JTAG chunk (default: 1048576)
#     verify     — none | boundary (default: boundary)
#   Exits with code 1 on missing required flags or unknown flags.
# ---------------------------------------------------------------------------
proc wl_parse_args {argv} {
    set opts [dict create \
        bin        "" \
        base_addr  0x4C0000000 \
        chunk_size 1048576 \
        verify     boundary \
    ]
    set i 0
    while {$i < [llength $argv]} {
        set flag [lindex $argv $i]
        switch -- $flag {
            --bin {
                incr i
                dict set opts bin [lindex $argv $i]
            }
            --base-addr {
                incr i
                dict set opts base_addr [lindex $argv $i]
            }
            --chunk-size {
                incr i
                dict set opts chunk_size [lindex $argv $i]
            }
            --verify {
                incr i
                dict set opts verify [lindex $argv $i]
            }
            default {
                puts stderr "ERROR: unknown flag: $flag"
                puts stderr "Usage: xsdb weight_loader.tcl --bin <file> \[--base-addr 0x4C0000000\] \[--chunk-size 1048576\] \[--verify boundary|none\]"
                exit 1
            }
        }
        incr i
    }
    if {[dict get $opts bin] eq ""} {
        puts stderr "ERROR: --bin is required"
        puts stderr "Usage: xsdb weight_loader.tcl --bin <file> \[--base-addr 0x4C0000000\] \[--chunk-size 1048576\] \[--verify boundary|none\]"
        exit 1
    }
    return $opts
}

# ---------------------------------------------------------------------------
# wl_calc_chunks bin_size chunk_size
#   Returns the number of chunks needed to transfer bin_size bytes,
#   using ceiling division.  Returns 0 for an empty file.
# ---------------------------------------------------------------------------
proc wl_calc_chunks {bin_size chunk_size} {
    if {$bin_size == 0} { return 0 }
    return [expr {($bin_size + $chunk_size - 1) / $chunk_size}]
}

# ---------------------------------------------------------------------------
# wl_calc_chunk_params chunk_idx bin_size chunk_size
#   Returns a two-element list {offset length} for the given chunk index.
#   The last chunk may be shorter than chunk_size.
# ---------------------------------------------------------------------------
proc wl_calc_chunk_params {chunk_idx bin_size chunk_size} {
    set offset [expr {$chunk_idx * $chunk_size}]
    set length [expr {min($chunk_size, $bin_size - $offset)}]
    return [list $offset $length]
}

# ---------------------------------------------------------------------------
# wl_bytes_to_le32 bytes
#   Converts a 4-byte binary string to an unsigned 32-bit integer (LE).
#   Mirrors Python struct.unpack("<I", ...).
# ---------------------------------------------------------------------------
proc wl_bytes_to_le32 {bytes} {
    binary scan $bytes iu val
    return $val
}

# ---------------------------------------------------------------------------
# wl_read_boundary_words bin_path
#   Opens bin_path and returns {first_le32 last_le32} — the first and last
#   4 bytes of the file decoded as little-endian uint32.
#   Used for post-load integrity verification.
# ---------------------------------------------------------------------------
proc wl_read_boundary_words {bin_path} {
    set fh [open $bin_path rb]
    fconfigure $fh -translation binary
    set first_bytes [read $fh 4]
    seek $fh -4 end
    set last_bytes [read $fh 4]
    close $fh
    return [list [wl_bytes_to_le32 $first_bytes] [wl_bytes_to_le32 $last_bytes]]
}
