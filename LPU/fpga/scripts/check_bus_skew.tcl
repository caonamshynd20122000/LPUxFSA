# check_bus_skew.tcl — confirm that the set_bus_skew constraints of the IP are still met with the false paths of
# fpga/cdc_timing_false_path.xdc, on the ALREADY ROUTED v103 design (a few minutes, no new build).
#
#   cd /data/namcv10/LPU
#   source /tools/Xilinx/Vivado/2024.2/settings64.sh
#   vivado -mode batch -nojournal -nolog -source fpga/scripts/check_bus_skew.tcl 2>&1 | tee check_bus_skew.log
#
# Optional: CHECKPOINT=<file.dcp>.  Output: bus_skew.rpt in the repo root; nothing in vivado_v103/ is written.

set root [file normalize "."]
set dcp  "$root/vivado_v103/lpu_v103.runs/impl_1/chip_zcu102_routed.dcp"
if {[info exists ::env(CHECKPOINT)] && $::env(CHECKPOINT) ne ""} { set dcp $::env(CHECKPOINT) }
if {![file exists $dcp]} { error "routed checkpoint not found: $dcp" }

open_checkpoint $dcp
read_xdc $root/fpga/cdc_timing_false_path.xdc
report_bus_skew -file $root/bus_skew.rpt
puts "\n=== bus skew summary (a negative slack would be a violation) ==="
set rpt [open $root/bus_skew.rpt r]
set txt [read $rpt]
close $rpt
set n 0
foreach line [split $txt "\n"] {
    if {[regexp -nocase {slack|violat|no constraint|bus skew} $line] && $n < 25} { puts $line; incr n }
}
puts "\nFull report: $root/bus_skew.rpt"
close_design
exit
