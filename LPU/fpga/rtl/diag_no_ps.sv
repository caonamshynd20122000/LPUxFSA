module diag_no_ps (
    input  [0:0] clk_in_p,
    input  [0:0] clk_in_n,
    output [1 : 0] uart_tx_o,
    output io_halted,
    // Dummy ports to match pins.xdc
    input  spi_clk_i,
    input  spi_csb_i,
    input  spi_mosi_i,
    output spi_miso_o,
    output [3:0] gpio,
    output io_fault
);
  logic sys_clk_raw, sys_clk;
  IBUFDS i_ibufds (.I(clk_in_p[0]), .IB(clk_in_n[0]), .O(sys_clk_raw));
  BUFG i_bufg (.I(sys_clk_raw), .O(sys_clk));

  // 300 MHz / 2^28 ≈ 1.1 Hz
  logic [27:0] count;
  always_ff @(posedge sys_clk) count <= count + 1'b1;
  assign io_halted = count[27];
  assign io_fault  = 1'b1;

  // UART at 115200 baud @ 300 MHz (divisor = 2604)
  logic [11:0] uart_cnt;
  logic [9:0]  uart_frame;
  logic [3:0]  uart_bits;

  assign uart_tx_o[0] = (uart_bits == 0) ? 1'b1 : uart_frame[0];
  assign uart_tx_o[1] = 1'b1;

  always_ff @(posedge sys_clk) begin
    if (uart_bits == 0) begin
      uart_frame <= {1'b1, 8'h41, 1'b0}; // Start + 'A' + Stop
      uart_bits  <= 4'd10;
      uart_cnt   <= 2603;
    end else if (uart_cnt == 0) begin
      uart_frame <= {1'b1, uart_frame[9:1]};
      uart_bits  <= uart_bits - 1;
      uart_cnt   <= 2603;
    end else begin
      uart_cnt <= uart_cnt - 1;
    end
  end

  assign spi_miso_o = 1'b0;
  assign gpio = 4'b1010;

endmodule
