# Implementation-only constraints for chip_vcu118 (xcvu9p-flga2104-2L-e)
#
# Root cause of -0.402 ns setup / -3.286 ns hold violations across 588-606 pins
# inside ddr4_smc (mmcm_clkout1 50 MHz <-> mmcm_clkout0 300 MHz):
#   Both clocks come from the SAME MIG MMCM (MMCM_X1Y13, BUFGCEs in X4Y13/SLR2),
#   and SmartConnect uses synchronous gen_related_clocks FIFOs. Without a shared
#   CLOCK_DELAY_GROUP, Vivado places mmcm_clkout0 root at X4Y12 (SLR2, ~1.68 ns)
#   and mmcm_clkout1 root at X2Y7 (SLR1, ~4.68 ns), creating -3.038 ns clock skew
#   across a 0.538 ns adjacent-slice data path.
#
# Fix (AMD UG949): match clock delay & anchor both roots at X4Y12 (SLR2, optimal
# for 300 MHz MIG + ddr4_smc; 50 MHz intra-clock has 20 ns period).
set_property CLOCK_DELAY_GROUP ddr4_mmcm_grp [get_nets -of_objects [get_pins {i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_divClk/O i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_addn_ui_clk_1/O}]]
set_property USER_CLOCK_ROOT X4Y12 [get_nets -of_objects [get_pins {i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_divClk/O i_bd/vcu118_ps_subsystem_i/mig_ddr4_0/inst/u_ddr4_infrastructure/u_bufg_addn_ui_clk_1/O}]]
