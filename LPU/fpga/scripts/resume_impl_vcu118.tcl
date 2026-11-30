# Fast-resume implementation from existing chip_vcu118_opt.dcp
# Applies fpga/vcu118_impl.xdc (CLOCK_DELAY_GROUP + USER_CLOCK_ROOT X4Y12)
# and runs place -> phys_opt -> route -> post-route phys_opt -> write_bitstream.
#
# Usage (from /data/namcv10/LPU):
#   vivado -mode batch -source fpga/scripts/resume_impl_vcu118.tcl 2>&1 | tee /data/namcv10/vivado_vcu118_resume.log

set_param general.maxThreads 8

set root [file normalize "."]
set impl_dir "${root}/vivado_vcu118/lpu_vcu118.runs/impl_1"
set opt_dcp  "${impl_dir}/chip_vcu118_opt.dcp"
set impl_xdc "${root}/fpga/vcu118_impl.xdc"

if {![file exists $opt_dcp]} {
    error "opt checkpoint not found: $opt_dcp (run full build_vcu118.tcl instead)"
}

puts "=== Opening checkpoint: $opt_dcp ==="
open_checkpoint $opt_dcp

puts "=== Reading implementation XDC: $impl_xdc ==="
read_xdc $impl_xdc

puts "=== Verifying CLOCK_DELAY_GROUP & USER_CLOCK_ROOT ==="
foreach pin {i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_divClk/O i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_addn_ui_clk_1/O} {
    set net [get_nets -quiet -of_objects [get_pins -quiet $pin]]
    puts "  $pin -> net=$net | CDG=[get_property -quiet CLOCK_DELAY_GROUP $net] | UCR=[get_property -quiet USER_CLOCK_ROOT $net]"
}

puts "=== Step 1/5: place_design -directive AltSpreadLogic_medium ==="
place_design -directive AltSpreadLogic_medium
write_checkpoint -force "${impl_dir}/chip_vcu118_placed_fix.dcp"
report_timing_summary -delay_type min_max -max_paths 5 -file "${impl_dir}/timing_placed_fix.rpt"
puts "--- Post-Place Timing Summary ---"
report_timing_summary -delay_type min_max -max_paths 1 -no_header

puts "=== Step 2/5: phys_opt_design -directive Explore ==="
phys_opt_design -directive Explore
write_checkpoint -force "${impl_dir}/chip_vcu118_physopt_fix.dcp"

puts "=== Step 3/5: route_design -directive Explore ==="
route_design -directive Explore
write_checkpoint -force "${impl_dir}/chip_vcu118_routed_fix.dcp"
report_route_status -file "${impl_dir}/route_status_fix.rpt"
report_timing_summary -delay_type min_max -max_paths 5 -file "${impl_dir}/timing_routed_fix.rpt"
puts "--- Post-Route Timing Summary ---"
report_timing_summary -delay_type min_max -max_paths 1 -no_header

puts "=== Step 4/5: post-route phys_opt_design -directive Explore ==="
phys_opt_design -directive Explore
write_checkpoint -force "${impl_dir}/chip_vcu118_postroute_fix.dcp"
report_timing_summary -delay_type min_max -max_paths 10 -file "${impl_dir}/timing_final_fix.rpt"
report_utilization -file "${impl_dir}/utilization_final_fix.rpt"
report_route_status -file "${impl_dir}/route_status_final_fix.rpt"
puts "--- Final Post-Route PhysOpt Timing Summary ---"
report_timing_summary -delay_type min_max -max_paths 1 -no_header

puts "=== Step 5/5: write_bitstream + ltx + mmi ==="
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
set bit_out "${impl_dir}/chip_vcu118_fix.bit"
set ltx_out "${impl_dir}/chip_vcu118_fix.ltx"
write_bitstream -force $bit_out
catch { write_debug_probes -force $ltx_out }

if {[file exists $bit_out]} {
    file copy -force $bit_out "${root}/lpu_vcu118_v103.bit"
    puts "SUCCESS: ${root}/lpu_vcu118_v103.bit"
    if {[file exists $ltx_out]} {
        file copy -force $ltx_out "${root}/lpu_vcu118_v103.ltx"
        puts "SUCCESS: ${root}/lpu_vcu118_v103.ltx"
    }
    write_mem_info -force "${root}/lpu_vcu118_v103.mmi"
    puts "SUCCESS: ${root}/lpu_vcu118_v103.mmi"
} else {
    error "Bitstream was not generated at $bit_out"
}

close_design
exit
