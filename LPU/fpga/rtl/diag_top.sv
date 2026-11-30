module diag_top (
    input  [0:0] clk_in_p,
    input  [0:0] clk_in_n,
    input  spi_clk_i,
    input  spi_csb_i,
    input  spi_mosi_i,
    output spi_miso_o,
    output [1 : 0] uart_tx_o,
    input  [1 : 0] uart_rx_i,
    output [3 : 0] gpio,
    output io_halted,
    output io_fault
);
  logic ps_fclk0, ps_resetn0, clk_50mhz;

  // Instantiate the PS block
  zynq_ps_subsystem_wrapper i_ps (
    .fclk_clk0(ps_fclk0),
    .pl_resetn0(ps_resetn0)
  );

  // Use the divider (exactly as in v20)
  BUFGCE_DIV #(.BUFGCE_DIVIDE(2), .IS_CLR_INVERTED(1'b0), .IS_CE_INVERTED(1'b0)) i_bufgce_div2 (
    .I   (ps_fclk0),
    .CE  (1'b1),
    .CLR (1'b0),
    .O   (clk_50mhz)
  );

  // Heartbeat on io_halted (AG14)
  logic [26:0] count;
  always_ff @(posedge clk_50mhz or negedge ps_resetn0) begin
    if (!ps_resetn0) count <= 0;
    else             count <= count + 1;
  end
  assign io_halted = count[25]; 
  assign io_fault  = ps_resetn0; // io_fault (AF13) will be ON when reset is released

  // Constant 'A' on UART0 (F13) @ 115200 baud
  // 50 MHz / 115200 ≈ 434 cycles
  logic [8:0]  uart_cnt;
  logic [9:0]  uart_frame;
  logic [3:0]  uart_bits;

  assign uart_tx_o[0] = (uart_bits == 0) ? 1'b1 : uart_frame[0];
  assign uart_tx_o[1] = 1'b1;

  always_ff @(posedge clk_50mhz or negedge ps_resetn0) begin
    if (!ps_resetn0) begin
      uart_cnt <= 0; uart_frame <= 10'h3ff; uart_bits <= 0;
    end else if (uart_bits == 0) begin
      uart_frame <= {1'b1, 8'h41, 1'b0}; // Start + 'A' + Stop
      uart_bits  <= 4'd10;
      uart_cnt   <= 433;
    end else if (uart_cnt == 0) begin
      uart_frame <= {1'b1, uart_frame[9:1]};
      uart_bits  <= uart_bits - 1;
      uart_cnt   <= 433;
    end else begin
      uart_cnt <= uart_cnt - 1;
    end
  end

  assign spi_miso_o = 1'b0;
  assign gpio = 4'b1010;

endmodule
