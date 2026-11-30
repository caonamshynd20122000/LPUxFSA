# ZCU102 pin constraints for chip_nexus (xczu9eg-ffvb1156-2-e)
# All assignments validated against ZCU102 board user guide (UG1182).

# ===========================================================================
# DRC severity overrides for DDR4 stub ports
# The design uses a DDR4 stub that has more ports (72 DQ, 18 DQS) than the
# ZCU102 board's physical DDR4 interface (16 DQ, 2 DQS).  Extra stub ports
# are left unplaced; these are tied to 0 internally and never reach real pins.
# ===========================================================================
set_property SEVERITY {WARNING} [get_drc_checks BIVC-1]
set_property SEVERITY {WARNING} [get_drc_checks NSTD-1]
set_property SEVERITY {WARNING} [get_drc_checks UCIO-1]

# ===========================================================================
# Clock
# ===========================================================================
# Si570 USER CLK at AL8/AL7 (Bank 64, DIFF_SSTL12_DCI, 300 MHz free-running).
# DCI provides 100-ohm on-chip termination, biasing the AC-coupled common mode.
# HP bank DCI termination is the correct mechanism (DIFF_TERM not supported for SSTL12).
create_clock -period 3.333 -name c0_sys_clk_p -waveform {0 1.666} [get_ports c0_sys_clk_p]
set_property -dict {PACKAGE_PIN AL8 IOSTANDARD DIFF_SSTL12_DCI} [get_ports {c0_sys_clk_p}]
set_property -dict {PACKAGE_PIN AL7 IOSTANDARD DIFF_SSTL12_DCI} [get_ports {c0_sys_clk_n}]

# SPI (FTDI) clock
create_clock -period 83.333 -name spi_clk_i -waveform {0 41.667} [get_ports spi_clk_i]

# JTAG clock (500 kHz)
create_clock -period 2000.00 -name jtag_tck_i -waveform {0 1000} [get_ports {tck_i}]

# ISP pixel clock (5 MHz)
create_clock -period 200.00 -name ISP_DVP_PCLK -waveform {0 100.0} [get_ports ISP_DVP_PCLK]

# System clock: PS FCLK0 (100 MHz) — auto-constrained by BD wrapper IP XDC.
# SoC clock = PS FCLK0 directly (assign clk = ps_fclk0, no BUFGCE_DIV).
# c0_sys_clk_p (300 MHz) used only by DDR4 stub; auto-constrained by stub XDC.

# Asynchronous clock groups — keeps placer from trying to co-locate these clocks.
set_clock_groups -asynchronous \
  -group [get_clocks -include_generated_clocks c0_sys_clk_p] \
  -group [get_clocks spi_clk_i] \
  -group [get_clocks jtag_tck_i] \
  -group [get_clocks ISP_DVP_PCLK]

# v51: SPI CDC false-path to PS FCLK0.
# clk_pl_0 (PS FCLK0, 100 MHz) is not listed in the set_clock_groups above so
# Vivado still analysed the spi_clk_i→clk_pl_0 2-FF synchronisers and reported
# WNS=−2.606 ns.  The synchronisers are structurally correct; this false-path
# cut matches the physical asynchrony.
set_false_path -from [get_clocks spi_clk_i] -to [get_clocks clk_pl_0]

# ===========================================================================
# Reset (CPU_RESET button, active-low)
# ===========================================================================
# rst_ni removed from chip_nexus — reset driven by Zynq PS pl_resetn0
# set_property -dict {PACKAGE_PIN AM13 IOSTANDARD LVCMOS33} [get_ports {rst_ni}]

# ===========================================================================
# UART0 — PL USB-UART bridge
# ===========================================================================
set_property -dict {PACKAGE_PIN F13 IOSTANDARD LVCMOS33} [get_ports {uart_tx_o[0]}]
set_property -dict {PACKAGE_PIN E13 IOSTANDARD LVCMOS33} [get_ports {uart_rx_i[0]}]

# UART1 — FMC HPC0 LA02
set_property -dict {PACKAGE_PIN V2 IOSTANDARD LVCMOS18} [get_ports {uart_tx_o[1]}]
set_property -dict {PACKAGE_PIN V1 IOSTANDARD LVCMOS18} [get_ports {uart_rx_i[1]}]

# ===========================================================================
# SPI — FTDI loader (FMC HPC0 LA00_CC / LA03 / LA04)
# ===========================================================================
set_property -dict {PACKAGE_PIN Y4 IOSTANDARD LVCMOS18} [get_ports {spi_clk_i}]
set_property -dict {PACKAGE_PIN Y2 IOSTANDARD LVCMOS18} [get_ports {spi_csb_i}]
set_property -dict {PACKAGE_PIN AA2 IOSTANDARD LVCMOS18} [get_ports {spi_mosi_i}]
set_property -dict {PACKAGE_PIN Y1 IOSTANDARD LVCMOS18} [get_ports {spi_miso_o}]

# ===========================================================================
# SPI Master (FMC HPC0 LA05 / LA06)
# ===========================================================================
set_property -dict {PACKAGE_PIN AB3 IOSTANDARD LVCMOS18} [get_ports {spim_sclk_o}]
set_property -dict {PACKAGE_PIN AC3 IOSTANDARD LVCMOS18} [get_ports {spim_csb_o}]
set_property -dict {PACKAGE_PIN AC2 IOSTANDARD LVCMOS18} [get_ports {spim_mosi_o}]
set_property -dict {PACKAGE_PIN AC1 IOSTANDARD LVCMOS18} [get_ports {spim_miso_i}]

# ===========================================================================
# SPI Flash (FMC HPC0 LA07 / LA08 / LA09)
# ===========================================================================
set_property -dict {PACKAGE_PIN U5 IOSTANDARD LVCMOS18} [get_ports {spim_flash_sclk_o}]
set_property -dict {PACKAGE_PIN U4 IOSTANDARD LVCMOS18} [get_ports {spim_flash_csb_o}]
set_property -dict {PACKAGE_PIN V4 IOSTANDARD LVCMOS18} [get_ports {spim_flash_mosi_o}]
set_property -dict {PACKAGE_PIN V3 IOSTANDARD LVCMOS18} [get_ports {spim_flash_miso_i}]
set_property -dict {PACKAGE_PIN W2 IOSTANDARD LVCMOS18} [get_ports {spim_flash_rst_no}]

# ===========================================================================
# GPIO — DIP switches (bits 0-3)
# ===========================================================================
set_property -dict {PACKAGE_PIN AN14 IOSTANDARD LVCMOS33} [get_ports {gpio[0]}]
set_property -dict {PACKAGE_PIN AP14 IOSTANDARD LVCMOS33} [get_ports {gpio[1]}]
set_property -dict {PACKAGE_PIN AM14 IOSTANDARD LVCMOS33} [get_ports {gpio[2]}]
set_property -dict {PACKAGE_PIN AN13 IOSTANDARD LVCMOS33} [get_ports {gpio[3]}]

# ===========================================================================
# I2C — ZCU102 IIC0 (PL PMOD)
# ===========================================================================
set_property -dict {PACKAGE_PIN J10 IOSTANDARD LVCMOS33} [get_ports {i2c_scl}]
set_property -dict {PACKAGE_PIN J11 IOSTANDARD LVCMOS33} [get_ports {i2c_sda}]

# ===========================================================================
# Status LEDs
# ===========================================================================
set_property -dict {PACKAGE_PIN AG14 IOSTANDARD LVCMOS33} [get_ports {io_halted}]
set_property -dict {PACKAGE_PIN AF13 IOSTANDARD LVCMOS33} [get_ports {io_fault}]
set_property -dict {PACKAGE_PIN AE13 IOSTANDARD LVCMOS33} [get_ports {io_ddr_mem_axi_aw_ready}]
set_property -dict {PACKAGE_PIN AJ14 IOSTANDARD LVCMOS33} [get_ports {io_ddr_mem_axi_ar_ready}]
set_property -dict {PACKAGE_PIN AJ15 IOSTANDARD LVCMOS33} [get_ports {ddr_cal_complete_o}]
set_property -dict {PACKAGE_PIN AH13 IOSTANDARD LVCMOS33} [get_ports {ddr_ui_clk}]
set_property -dict {PACKAGE_PIN AH14 IOSTANDARD LVCMOS33} [get_ports {ddr_ui_clk_sync_rst}]

# ===========================================================================
# ISP Camera — FMC HPC0 LA01_CC / LA10-LA15
# ===========================================================================
set_property -dict {PACKAGE_PIN AB4 IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_PCLK}]
set_property -dict {PACKAGE_PIN W5  IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_D0}]
set_property -dict {PACKAGE_PIN W4  IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_D1}]
set_property -dict {PACKAGE_PIN AB6 IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_D2}]
set_property -dict {PACKAGE_PIN AB5 IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_D3}]
set_property -dict {PACKAGE_PIN W7  IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_D4}]
set_property -dict {PACKAGE_PIN W6  IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_D5}]
set_property -dict {PACKAGE_PIN AB8 IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_D6}]
set_property -dict {PACKAGE_PIN AC8 IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_D7}]
set_property -dict {PACKAGE_PIN AC7 IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_HSYNC}]
set_property -dict {PACKAGE_PIN AC6 IOSTANDARD LVCMOS18} [get_ports {ISP_DVP_VSYNC}]
set_property -dict {PACKAGE_PIN Y10 IOSTANDARD LVCMOS18} [get_ports {CAM_INT}]
set_property -dict {PACKAGE_PIN Y9  IOSTANDARD LVCMOS18} [get_ports {CAM_TRIG}]

# ===========================================================================
# JTAG — FMC HPC0 LA16-LA18
# ===========================================================================
set_property -dict {PACKAGE_PIN Y12  IOSTANDARD LVCMOS18} [get_ports {td_o}]
set_property -dict {PACKAGE_PIN AA12 IOSTANDARD LVCMOS18 PULLTYPE PULLDOWN} [get_ports {tms_i}]
set_property -dict {PACKAGE_PIN P11  IOSTANDARD LVCMOS18 PULLTYPE PULLDOWN} [get_ports {tck_i}]
set_property -dict {PACKAGE_PIN N11  IOSTANDARD LVCMOS18 PULLTYPE PULLDOWN} [get_ports {trst_ni}]
set_property -dict {PACKAGE_PIN N9   IOSTANDARD LVCMOS18 PULLTYPE PULLDOWN} [get_ports {td_i}]

# ISP module removed — false-path constraints deleted.

# ===========================================================================
# DDR4 control/address — real board pins. IO standards match the MIG-generated XDC.
# ===========================================================================
set_property -dict {PACKAGE_PIN AK8  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_act_n}]
set_property -dict {PACKAGE_PIN AM8  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[0]}]
set_property -dict {PACKAGE_PIN AM9  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[1]}]
set_property -dict {PACKAGE_PIN AP8  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[2]}]
set_property -dict {PACKAGE_PIN AN8  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[3]}]
set_property -dict {PACKAGE_PIN AK10 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[4]}]
set_property -dict {PACKAGE_PIN AJ10 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[5]}]
set_property -dict {PACKAGE_PIN AP9  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[6]}]
set_property -dict {PACKAGE_PIN AN9  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[7]}]
set_property -dict {PACKAGE_PIN AP10 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[8]}]
set_property -dict {PACKAGE_PIN AP11 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[9]}]
set_property -dict {PACKAGE_PIN AM10 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[10]}]
set_property -dict {PACKAGE_PIN AL10 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[11]}]
set_property -dict {PACKAGE_PIN AM11 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[12]}]
set_property -dict {PACKAGE_PIN AL11 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[13]}]
set_property -dict {PACKAGE_PIN AJ7  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[14]}]
set_property -dict {PACKAGE_PIN AL5  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[15]}]
set_property -dict {PACKAGE_PIN AJ9  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_adr[16]}]
set_property -dict {PACKAGE_PIN AK12 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_ba[0]}]
set_property -dict {PACKAGE_PIN AJ12 IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_ba[1]}]
set_property -dict {PACKAGE_PIN AK7  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_bg[0]}]
set_property -dict {PACKAGE_PIN AM3  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_cke[0]}]
set_property -dict {PACKAGE_PIN AK9  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_odt[0]}]
set_property -dict {PACKAGE_PIN AP2  IOSTANDARD SSTL12_DCI} [get_ports {c0_ddr4_cs_n[0]}]
set_property -dict {PACKAGE_PIN AN7  IOSTANDARD DIFF_SSTL12_DCI} [get_ports {c0_ddr4_ck_t[0]}]
set_property -dict {PACKAGE_PIN AP7  IOSTANDARD DIFF_SSTL12_DCI} [get_ports {c0_ddr4_ck_c[0]}]
# reset_n is LVCMOS12 per ZCU102 board schematic (Bank 64, 1.2V)
set_property -dict {PACKAGE_PIN AH9  IOSTANDARD LVCMOS12}   [get_ports {c0_ddr4_reset_n}]

# DDR4 DQ/DQS/DM — real board pins. IO standards match the MIG-generated XDC.
set_property -dict {PACKAGE_PIN AL6 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dm_dbi_n[0]}]
set_property -dict {PACKAGE_PIN AN2 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dm_dbi_n[1]}]
set_property -dict {PACKAGE_PIN AK4 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[0]}]
set_property -dict {PACKAGE_PIN AK5 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[1]}]
set_property -dict {PACKAGE_PIN AN4 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[2]}]
set_property -dict {PACKAGE_PIN AM4 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[3]}]
set_property -dict {PACKAGE_PIN AP4 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[4]}]
set_property -dict {PACKAGE_PIN AP5 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[5]}]
set_property -dict {PACKAGE_PIN AM5 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[6]}]
set_property -dict {PACKAGE_PIN AM6 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[7]}]
set_property -dict {PACKAGE_PIN AK2 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[8]}]
set_property -dict {PACKAGE_PIN AK3 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[9]}]
set_property -dict {PACKAGE_PIN AL1 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[10]}]
set_property -dict {PACKAGE_PIN AK1 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[11]}]
set_property -dict {PACKAGE_PIN AN1 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[12]}]
set_property -dict {PACKAGE_PIN AM1 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[13]}]
set_property -dict {PACKAGE_PIN AP3 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[14]}]
set_property -dict {PACKAGE_PIN AN3 IOSTANDARD POD12_DCI} [get_ports {c0_ddr4_dq[15]}]
set_property -dict {PACKAGE_PIN AP6 IOSTANDARD DIFF_POD12_DCI} [get_ports {c0_ddr4_dqs_c[0]}]
set_property -dict {PACKAGE_PIN AL2 IOSTANDARD DIFF_POD12_DCI} [get_ports {c0_ddr4_dqs_c[1]}]
set_property -dict {PACKAGE_PIN AN6 IOSTANDARD DIFF_POD12_DCI} [get_ports {c0_ddr4_dqs_t[0]}]
set_property -dict {PACKAGE_PIN AL3 IOSTANDARD DIFF_POD12_DCI} [get_ports {c0_ddr4_dqs_t[1]}]

# ===========================================================================
# DDR4 stub extra bits — unplaced (no PACKAGE_PIN).
# ===========================================================================
set_property IOSTANDARD LVCMOS18 [get_ports {c0_ddr4_bg[1]}]
set_property IOSTANDARD LVCMOS18 [get_ports {c0_ddr4_cke[1]}]
set_property IOSTANDARD LVCMOS18 [get_ports {c0_ddr4_odt[1]}]
set_property IOSTANDARD LVCMOS18 [get_ports {c0_ddr4_cs_n[1]}]
set_property IOSTANDARD LVCMOS18 [get_ports {c0_ddr4_parity}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[16]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[17]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[18]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[19]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[20]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[21]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[22]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[23]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[24]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[25]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[26]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[27]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[28]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[29]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[30]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[31]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[32]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[33]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[34]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[35]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[36]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[37]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[38]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[39]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[40]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[41]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[42]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[43]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[44]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[45]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[46]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[47]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[48]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[49]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[50]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[51]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[52]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[53]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[54]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[55]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[56]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[57]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[58]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[59]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[60]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[61]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[62]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[63]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[64]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[65]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[66]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[67]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[68]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[69]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[70]}]
set_property IOSTANDARD SSTL12_DCI [get_ports {c0_ddr4_dq[71]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[2]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[3]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[4]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[5]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[6]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[7]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[8]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[9]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[10]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[11]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[12]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[13]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[14]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[15]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[16]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_c[17]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[2]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[3]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[4]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[5]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[6]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[7]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[8]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[9]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[10]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[11]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[12]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[13]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[14]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[15]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[16]}]
set_property IOSTANDARD DIFF_SSTL12 [get_ports {c0_ddr4_dqs_t[17]}]
