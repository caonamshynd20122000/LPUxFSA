# VCU118 constraints for chip_vcu118 (xcvu9p-flga2104-2L-e)
# Verified against Vivado 2024.2 XilinxBoardStore vcu118/2.4 (board.xml + part0_pins.xml).
# DDR4 C1 (ddr4_sdram_c1_083) and c0_sys_clk (default_250mhz_clk1) are auto-constrained by MIG board XDC.

# VCU118 USB-UART0 (CP2105):
#   board.xml rs232_uart: TxD (FPGA out) -> USB_UART_TX (BB21), RxD (FPGA in) -> USB_UART_RX (AW25)
set_property -dict {PACKAGE_PIN BB21 IOSTANDARD LVCMOS18} [get_ports {uart_tx_o}]
set_property -dict {PACKAGE_PIN AW25 IOSTANDARD LVCMOS18} [get_ports {uart_rx_i}]

# VCU118 Status LEDs (GPIO_LED_0..2, active-high, LVCMOS12 DRIVE 8)
set_property -dict {PACKAGE_PIN AT32 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {io_halted}]
set_property -dict {PACKAGE_PIN AV34 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {io_fault}]
set_property -dict {PACKAGE_PIN AY30 IOSTANDARD LVCMOS12 DRIVE 8} [get_ports {ddr_cal_complete_o}]

# VCU118 CPU_RESET pushbutton (active-high, LVCMOS12)
set_property -dict {PACKAGE_PIN L19 IOSTANDARD LVCMOS12} [get_ports {sys_rst_i}]

# Compress bitstream for faster VU9P JTAG programming
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]
