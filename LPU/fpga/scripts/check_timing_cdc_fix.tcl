# check_timing_cdc_fix.tcl — test timing constraints for the asynchronous crossings on the ALREADY ROUTED v103
# design, without a new synthesis / implementation (a few minutes, ~10 GB RAM).
#
#   cd /data/namcv10/LPU
#   source /tools/Xilinx/Vivado/2024.2/settings64.sh
#   vivado -mode batch -nojournal -nolog -source fpga/scripts/check_timing_cdc_fix.tcl 2>&1 | tee check_timing.log
#
# Optional: CHECKPOINT=<file.dcp> to use another routed checkpoint.
#
# Three stages, each followed by the slack of the three crossings and of the clk_pl_0 internal paths:
#   0  as built
#   1  + fpga/cdc_timing_false_path.xdc (set_false_path: the mechanism pins.xdc already uses)
# Result on the routed v103: stage 0 worst slack -3.084 ns, stage 1 +0.196 ns.  (A set_max_delay -datapath_only
# version was tried first and changed nothing.)
# The checkpoint is NOT written back, nothing in vivado_v103/ changes.

set root [file normalize "."]
set dcp  "$root/vivado_v103/lpu_v103.runs/impl_1/chip_zcu102_routed.dcp"
if {[info exists ::env(CHECKPOINT)] && $::env(CHECKPOINT) ne ""} { set dcp $::env(CHECKPOINT) }
if {![file exists $dcp]} { error "routed checkpoint not found: $dcp" }

proc slack_of {paths} {
    if {[llength $paths] == 0} { return "no path" }
    set s [get_property SLACK [lindex $paths 0]]
    # an empty slack means the path is cut by a false path / clock group (nothing is timed)
    if {$s eq ""} { return "      n/a (not timed: false path / clock group)" }
    return [format "%8.3f ns" $s]
}

proc show {title} {
    puts "\n=== $title ==="
    set w [get_timing_paths -max_paths 1 -setup]
    puts "  worst setup slack overall : [slack_of $w]"
    if {[llength $w]} {
        set p [lindex $w 0]
        puts "  worst path                : [get_property STARTPOINT_CLOCK $p] -> [get_property ENDPOINT_CLOCK $p]"
    }
    foreach {src dst} {jtag_tck_i clk_pl_0  clk_pl_0 jtag_tck_i  clk_pl_0 spi_clk_i  spi_clk_i clk_pl_0} {
        set p [get_timing_paths -from [get_clocks $src] -to [get_clocks $dst] -max_paths 1 -setup]
        puts [format "  %-11s -> %-11s : %s" $src $dst [slack_of $p]]
    }
    puts "  clk_pl_0 internal (SoC + FSA) : [slack_of [get_timing_paths -from [get_clocks clk_pl_0] -to [get_clocks clk_pl_0] -max_paths 1 -setup]]   <- real logic margin"
}

puts "INFO: opening $dcp"
open_checkpoint $dcp
puts "clocks in the design: [get_property NAME [get_clocks]]"
puts "clk_pl_0 period: [get_property PERIOD [get_clocks clk_pl_0]] ns"
show "STAGE 0: as built"

puts "\n>>> reading fpga/cdc_timing_false_path.xdc (set_false_path) <<<"
read_xdc -verbose $root/fpga/cdc_timing_false_path.xdc
show "STAGE 1: + cdc_timing_false_path.xdc"

report_timing_summary -delay_type min_max -max_paths 10 -file $root/timing_cdc_fix_summary.rpt
report_clock_interaction -delay_type max -file $root/timing_cdc_fix_clocks.rpt
puts "\nReports: $root/timing_cdc_fix_summary.rpt  $root/timing_cdc_fix_clocks.rpt"
puts "Reading: if the worst slack in STAGE 1 is >= 0 the false-path file removes the 98 violations."
close_design
exit
