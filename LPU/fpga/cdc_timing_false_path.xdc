# cdc_timing_false_path.xdc — cut the asynchronous crossings that pins.xdc leaves open.
#
# Problem (v103 routed report, 98 failing endpoints, WNS -3.084 ns):
#   clk_pl_0 (PS FCLK0) is not in the set_clock_groups of pins.xdc and only spi_clk_i -> clk_pl_0 has a false
#   path, so Vivado times the remaining crossings as if the clocks were related:
#       jtag_tck_i -> clk_pl_0   WNS -3.084 ns, 53 endpoints  (riscv-dbg dmi_cdc, 2-phase handshake; the
#                                "requirement" is 0.100 ns: edge of a 2000 ns clock against a 20.001 ns clock)
#       clk_pl_0   -> spi_clk_i  WNS -0.355 ns, 45 endpoints  (spi2tlul read-data CDC)
#   Every other clock pair meets timing.
#
# Result (checked on the routed v103 checkpoint, fpga/scripts/check_timing_cdc_fix.tcl):
#   worst setup slack +0.196 ns (clk_pl_0 -> clk_pl_0, i.e. the SoC + FSA logic at 50 MHz); the three crossings
#   below are no longer timed.
#
# Same mechanism as the set_false_path of pins.xdc (spi_clk_i -> clk_pl_0).  A false path leaves no delay check
# on these crossings; they rely on the synchronizers of the CDC cells.  (A set_max_delay -datapath_only
# version was tried first and had no effect on the routed checkpoint.)
# Note: the design contains set_bus_skew constraints (from IP); run report_bus_skew after a build to confirm
# they are still met.
#
# Used by fpga/scripts/build_v103.tcl (added after pins.xdc).

set_false_path -from [get_clocks jtag_tck_i] -to [get_clocks clk_pl_0]
set_false_path -from [get_clocks clk_pl_0]   -to [get_clocks jtag_tck_i]
set_false_path -from [get_clocks clk_pl_0]   -to [get_clocks spi_clk_i]
