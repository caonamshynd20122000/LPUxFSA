`timescale 1ns / 1ps

module tb_fsa_dma_proof;

  logic clk;
  logic rst_n;

  // AXI Control Slave Interface
  logic        awvalid, awready;
  logic [15:0] awaddr;
  logic        wvalid,  wready;
  logic [31:0] wdata;
  logic        bvalid,  bready;
  logic        arvalid, arready;
  logic [15:0] araddr;
  logic        rvalid,  rready;
  logic [31:0] rdata;
  logic        io_irq;

  // DMA Channels 0..3 (Connected to DUT)
  logic [3:0]  dut_awvalid, dut_awready;
  logic [31:0] dut_awaddr[4];
  logic [7:0]  dut_awlen[4];
  logic [3:0]  dut_wvalid,  dut_wready;
  logic [63:0] dut_wdata[4];
  logic [3:0]  dut_wlast;
  logic [3:0]  dut_arvalid, dut_arready;
  logic [31:0] dut_araddr[4];
  logic [7:0]  dut_arlen[4];
  logic [3:0]  dut_rvalid,  dut_rready;
  logic [63:0] dut_rdata[4];
  logic [3:0]  dut_rlast;

  // 1. Clock Generation (100 MHz -> period 10ns)
  initial begin
    clk = 0;
    forever #5 clk = ~clk;
  end

  // 2. Instantiate DUT
  AXI4FSA dut (
    .clock                         (clk),
    .reset                         (~rst_n),
    .auto_config_in_aw_ready       (awready),
    .auto_config_in_aw_valid       (awvalid),
    .auto_config_in_aw_bits_id     (1'b0),
    .auto_config_in_aw_bits_addr   (awaddr),
    .auto_config_in_w_ready        (wready),
    .auto_config_in_w_valid        (wvalid),
    .auto_config_in_w_bits_data    (wdata),
    .auto_config_in_w_bits_strb    (4'hF),
    .auto_config_in_b_ready        (bready),
    .auto_config_in_b_valid        (bvalid),
    .auto_config_in_ar_ready       (arready),
    .auto_config_in_ar_valid       (arvalid),
    .auto_config_in_ar_bits_id     (1'b0),
    .auto_config_in_ar_bits_addr   (araddr),
    .auto_config_in_ar_bits_size   (3'b010),
    .auto_config_in_r_ready        (rready),
    .auto_config_in_r_valid        (rvalid),
    .auto_config_in_r_bits_data    (rdata),
    .io_irq                        (io_irq),

    // Channel 0..3 Connections
    .auto_dma_out_0_aw_ready (dut_awready[0]), .auto_dma_out_0_aw_valid (dut_awvalid[0]), .auto_dma_out_0_aw_bits_addr (), .auto_dma_out_0_aw_bits_len (),
    .auto_dma_out_0_w_ready (dut_wready[0]), .auto_dma_out_0_w_valid (dut_wvalid[0]), .auto_dma_out_0_w_bits_data (), .auto_dma_out_0_w_bits_last (dut_wlast[0]),
    .auto_dma_out_0_b_bits_id (1'b0), .auto_dma_out_0_b_bits_resp (2'b00),
    .auto_dma_out_0_ar_ready (dut_arready[0]), .auto_dma_out_0_ar_valid (dut_arvalid[0]), .auto_dma_out_0_ar_bits_addr (dut_araddr[0]), .auto_dma_out_0_ar_bits_len (dut_arlen[0]),
    .auto_dma_out_0_r_ready (dut_rready[0]), .auto_dma_out_0_r_valid (dut_rvalid[0]), .auto_dma_out_0_r_bits_id (1'b0), .auto_dma_out_0_r_bits_data (dut_rdata[0]), .auto_dma_out_0_r_bits_resp (2'b00), .auto_dma_out_0_r_bits_last (dut_rlast[0]),

    .auto_dma_out_1_aw_ready (dut_awready[1]), .auto_dma_out_1_aw_valid (dut_awvalid[1]), .auto_dma_out_1_aw_bits_addr (), .auto_dma_out_1_aw_bits_len (),
    .auto_dma_out_1_w_ready (dut_wready[1]), .auto_dma_out_1_w_valid (dut_wvalid[1]), .auto_dma_out_1_w_bits_data (), .auto_dma_out_1_w_bits_last (dut_wlast[1]),
    .auto_dma_out_1_b_bits_id (1'b0), .auto_dma_out_1_b_bits_resp (2'b00),
    .auto_dma_out_1_ar_ready (dut_arready[1]), .auto_dma_out_1_ar_valid (dut_arvalid[1]), .auto_dma_out_1_ar_bits_addr (dut_araddr[1]), .auto_dma_out_1_ar_bits_len (dut_arlen[1]),
    .auto_dma_out_1_r_ready (dut_rready[1]), .auto_dma_out_1_r_valid (dut_rvalid[1]), .auto_dma_out_1_r_bits_id (1'b0), .auto_dma_out_1_r_bits_data (dut_rdata[1]), .auto_dma_out_1_r_bits_resp (2'b00), .auto_dma_out_1_r_bits_last (dut_rlast[1]),

    .auto_dma_out_2_aw_ready (dut_awready[2]), .auto_dma_out_2_aw_valid (dut_awvalid[2]), .auto_dma_out_2_aw_bits_addr (), .auto_dma_out_2_aw_bits_len (),
    .auto_dma_out_2_w_ready (dut_wready[2]), .auto_dma_out_2_w_valid (dut_wvalid[2]), .auto_dma_out_2_w_bits_data (), .auto_dma_out_2_w_bits_last (dut_wlast[2]),
    .auto_dma_out_2_b_bits_id (1'b0), .auto_dma_out_2_b_bits_resp (2'b00),
    .auto_dma_out_2_ar_ready (dut_arready[2]), .auto_dma_out_2_ar_valid (dut_arvalid[2]), .auto_dma_out_2_ar_bits_addr (dut_araddr[2]), .auto_dma_out_2_ar_bits_len (dut_arlen[2]),
    .auto_dma_out_2_r_ready (dut_rready[2]), .auto_dma_out_2_r_valid (dut_rvalid[2]), .auto_dma_out_2_r_bits_id (1'b0), .auto_dma_out_2_r_bits_data (dut_rdata[2]), .auto_dma_out_2_r_bits_resp (2'b00), .auto_dma_out_2_r_bits_last (dut_rlast[2]),

    .auto_dma_out_3_aw_ready (dut_awready[3]), .auto_dma_out_3_aw_valid (dut_awvalid[3]), .auto_dma_out_3_aw_bits_addr (), .auto_dma_out_3_aw_bits_len (),
    .auto_dma_out_3_w_ready (dut_wready[3]), .auto_dma_out_3_w_valid (dut_wvalid[3]), .auto_dma_out_3_w_bits_data (), .auto_dma_out_3_w_bits_last (dut_wlast[3]),
    .auto_dma_out_3_b_bits_id (1'b0), .auto_dma_out_3_b_bits_resp (2'b00),
    .auto_dma_out_3_ar_ready (dut_arready[3]), .auto_dma_out_3_ar_valid (dut_arvalid[3]), .auto_dma_out_3_ar_bits_addr (dut_araddr[3]), .auto_dma_out_3_ar_bits_len (dut_arlen[3]),
    .auto_dma_out_3_r_ready (dut_rready[3]), .auto_dma_out_3_r_valid (dut_rvalid[3]), .auto_dma_out_3_r_bits_id (1'b0), .auto_dma_out_3_r_bits_data (dut_rdata[3]), .auto_dma_out_3_r_bits_resp (2'b00), .auto_dma_out_3_r_bits_last (dut_rlast[3])
  );

  // 3. Parallel AXI Responders
  for (genvar ch = 0; ch < 4; ch++) begin : gen_dma_resp
    initial begin
      dut_arready[ch] = 1'b0;
      dut_rvalid[ch]  = 1'b0;
      dut_rlast[ch]   = 1'b0;
      dut_rdata[ch]   = 64'h0;
      dut_awready[ch] = 1'b1;
      dut_wready[ch]  = 1'b1;
      wait (rst_n == 1'b1);
      forever begin
        @(posedge clk);
        dut_arready[ch] = 1'b1;
        if (dut_arvalid[ch] && dut_arready[ch]) begin
          int burst_len;
          burst_len = dut_arlen[ch];
          @(posedge clk);
          dut_arready[ch] = 1'b0;
          for (int b = 0; b <= burst_len; b++) begin
            dut_rvalid[ch] <= 1'b1;
            dut_rdata[ch]  <= 64'h01010101_01010101 + b + (ch << 16);
            dut_rlast[ch]  <= (b == burst_len);
            do begin @(posedge clk); end while (!dut_rready[ch]);
          end
          dut_rvalid[ch] <= 1'b0;
          dut_rlast[ch]  <= 1'b0;
        end
      end
    end
  end

  // =========================================================================
  // 4. FIRMWARE DRIVER REPLICATION TASKS (SystemVerilog-compliant)
  // =========================================================================
  task automatic fsa_write_word(input [31:0] word);
    begin
      @(posedge clk);
      awaddr  <= 16'h0000; awvalid <= 1'b1;
      wdata   <= word;     wvalid  <= 1'b1;
      bready  <= 1'b1;
      wait(awready && wready);
      @(posedge clk);
      awvalid <= 1'b0; wvalid <= 1'b0;
      wait(bvalid);
      @(posedge clk);
      bready  <= 1'b0;
    end
  endtask

  task automatic fsa_push_dma(input [3:0] func, input [5:0] sram_addr, input [4:0] sram_stride,
                              input [31:0] mem_addr, input [9:0] row_bytes, input [14:0] mem_stride,
                              input [8:0] num_rows, input int sem_id);
    logic [31:0] w0, w1, w2, w3;
    begin
      w0 = (2 << 29) | ((sem_id & 5'h1F) << 24) | (1 << 19) /* releaseValid */ | ((func & 4'hF) << 12) | ((num_rows & 9'h1FF) << 3);
      w1 = ((sram_addr & 6'h3F) << 12) | ((sram_stride & 5'h1F) << 7);
      w2 = (row_bytes & 10'h3FF) | ((mem_stride & 15'h7FFF) << 10) | ((mem_addr & 32'h7F) << 25);
      w3 = (mem_addr >> 7) & 32'h1FFFFFF;
      fsa_write_word(w0);
      fsa_write_word(w1);
      fsa_write_word(w2);
      fsa_write_word(w3);
    end
  endtask

  task automatic fsa_push_matrix(input [4:0] func, input [5:0] spad_addr, input [4:0] spad_stride,
                                 input [3:0] acc_addr, input [4:0] acc_stride, input int acc_zero, input int sem_id);
    logic [31:0] w0, w1, w2;
    begin
      w0 = (1 << 29) | ((sem_id & 5'h1F) << 24) | ((func & 5'h1F) << 11);
      w1 = ((spad_addr & 6'h3F) << 12) | ((spad_stride & 5'h1F) << 7);
      w2 = ((acc_addr & 4'hF) << 12) | ((acc_stride & 5'h1F) << 7) | ((acc_zero & 1) << 6);
      fsa_write_word(w0);
      fsa_write_word(w1);
      fsa_write_word(w2);
    end
  endtask

  task automatic fsa_push_fence(input int stop, input int dma, input int matrix);
    logic [31:0] w;
    begin
      w = ((matrix & 1) << 28) | ((dma & 1) << 27) | ((stop & 1) << 26);
      fsa_write_word(w);
    end
  endtask

  // EXACT REPLICATION OF fsa_matmul_8x8
  task automatic fsa_matmul_8x8(input [31:0] a_addr, input [31:0] b_addr, input [31:0] c_addr);
    begin
      $display("[FIRMWARE] Calling fsa_matmul_8x8(A=0x%08X, B=0x%08X, C=0x%08X)...", a_addr, b_addr, c_addr);

      // 1. DMA: Load Weights (B) to SPAD 0
      fsa_push_dma(4'h0, 6'h0, 5'h1, b_addr, 10'd16, 15'd16, 9'd8, 0);
      // 2. Matrix: LOAD_STATIONARY
      fsa_push_matrix(5'h0, 6'h0, 5'h1, 4'h0, 5'h0, 0, 0);
      // 3. DMA: Load Activations (A) to SPAD 8
      fsa_push_dma(4'h0, 6'h8, 5'h1, a_addr, 10'd16, 15'd16, 9'd8, 0);
      // 4. Matrix: GEMM (A * B -> ACC 0)
      fsa_push_matrix(5'h5, 6'h8, 5'h1, 4'h0, 5'h1, 1, 0);
      // 5. Fence (stop=1, matrix=1)
      fsa_push_fence(1 /* stop */, 0 /* dma */, 1 /* matrix */);

      // 6. fsa_start() (write set_active = 1 to 0x0004)
      @(posedge clk);
      awaddr <= 16'h0004; awvalid <= 1'b1;
      wdata  <= 32'h00000001; wvalid <= 1'b1; bready <= 1'b1;
      wait(awready && wready);
      @(posedge clk);
      awvalid <= 1'b0; wvalid <= 1'b0;
      wait(bvalid);
      @(posedge clk);
      bready <= 1'b0;

      // 7. fsa_wait_irq()
      $display("[FIRMWARE] Waiting for hardware interrupt (io_irq == 1)...");
      wait(io_irq == 1'b1);
      $display("[FIRMWARE] >>> SUCCESS: Interrupt received for this GEMM!");

      // 8. Clear interrupt / Ack by resetting state back to IDLE (0x0004 = 0)
      @(posedge clk);
      awaddr <= 16'h0004; awvalid <= 1'b1;
      wdata  <= 32'h00000000; wvalid <= 1'b1; bready <= 1'b1;
      wait(awready && wready);
      @(posedge clk);
      awvalid <= 1'b0; wvalid <= 1'b0;
      wait(bvalid);
      @(posedge clk);
      bready <= 1'b0;
      #20;
    end
  endtask

  // =========================================================================
  // 5. Multi-Iteration Scenario: Run 3 Matmul Calls Like Real Firmware
  // =========================================================================
  initial begin
    rst_n   = 0;
    awvalid = 0; wvalid = 0; bready = 0;
    arvalid = 0; rready = 0;

    #50; rst_n = 1; #50;

    $display("=== STARTING MULTI-ITERATION FIRMWARE SIMULATION ===");

    // Call #1: Layer 0 MatMul
    fsa_matmul_8x8(32'h20000000, 32'h20000080, 32'h20000100);
    #100;

    // Call #2: Layer 1 MatMul
    fsa_matmul_8x8(32'h20001000, 32'h20001080, 32'h20001100);
    #100;

    // Call #3: Layer 2 MatMul
    fsa_matmul_8x8(32'h20002000, 32'h20002080, 32'h20002100);
    #100;

    $display("=============================================================");
    $display(">>> ALL 3 GEMM CALLS COMPLETED SUCCESSFULLY WITH INTERRUPTS! <<<");
    $display("=============================================================");

    #500;
    $finish;
  end

endmodule
