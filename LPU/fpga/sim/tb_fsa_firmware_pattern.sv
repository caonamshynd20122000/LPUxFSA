`timescale 1ns / 1ps
//
// tb_fsa_firmware_pattern.sv
//
// Reproduces what sw/systolic/weight_loader.h:systolic_wl_fc() does on the
// ZCU102 FSA bitstream, against the same DMA responder logic that lpu_soc.sv
// uses on the board ("Synthesizable AXI4 DMA Responder for AXI4FSA"):
//
//   fsa_start();                       // before pushing
//   repeat (NKT) { DMA(LD weights), MX(LOAD_STATIONARY), DMA(LD A), MX(GEMM) }
//   DMA(ST acc); FENCE(stop=1,dma=1,matrix=1);
//   wait for io_irq
//
// Each scenario runs after a DUT reset with a watchdog. A stall is reported
// with how many instruction words the DUT accepted and the DUT/DMA state.
//
//   +RELEASE=1   set releaseValid (bit 19) on DMA instructions (tb_fsa_dma_proof style)
//   +NKT=<n>     run only this K-tile count (default: 1 2 4 8 16 28 40)
//
module tb_fsa_firmware_pattern;

  localparam int WATCHDOG_NS = 2_000_000;   // 200k cycles at 100 MHz

  logic clk;
  logic rst_n;

  // AXI control slave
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

  // DMA channels 0..3
  logic [3:0]  dut_awvalid, dut_awready;
  logic [3:0]  dut_wvalid,  dut_wready;
  logic [3:0]  dut_wlast;
  logic [3:0]  dut_arvalid, dut_arready;
  logic [31:0] dut_araddr[4];
  logic [7:0]  dut_arlen[4];
  logic [3:0]  dut_rvalid,  dut_rready;
  logic [63:0] dut_rdata[4];
  logic [3:0]  dut_rlast;

  initial begin
    clk = 0;
    forever #5 clk = ~clk;
  end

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

  // ---------------------------------------------------------------------------
  // DMA responder: same logic as the gen_fsa_dma_hw block in fpga/rtl/lpu_soc.sv
  // ---------------------------------------------------------------------------
  integer ar_cnt  [4];
  integer rbeat_cnt[4];
  integer aw_cnt  [4];

  for (genvar ch = 0; ch < 4; ch++) begin : gen_dma_resp
    logic [7:0] burst_cnt;
    logic       reading;

    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        dut_arready[ch] <= 1'b1;
        dut_rvalid[ch]  <= 1'b0;
        dut_rlast[ch]   <= 1'b0;
        dut_rdata[ch]   <= 64'h0;
        burst_cnt       <= 8'h0;
        reading         <= 1'b0;
        dut_awready[ch] <= 1'b1;
        dut_wready[ch]  <= 1'b1;
      end else begin
        dut_awready[ch] <= 1'b1;
        dut_wready[ch]  <= 1'b1;

        if (!reading) begin
          dut_arready[ch] <= 1'b1;
          if (dut_arvalid[ch] && dut_arready[ch]) begin
            reading         <= 1'b1;
            dut_arready[ch] <= 1'b0;
            burst_cnt       <= dut_arlen[ch];
            dut_rvalid[ch]  <= 1'b1;
            dut_rdata[ch]   <= 64'h01010101_01010101;
            dut_rlast[ch]   <= (dut_arlen[ch] == 8'h0);
          end
        end else begin
          if (dut_rvalid[ch] && dut_rready[ch]) begin
            if (burst_cnt == 8'h0) begin
              reading         <= 1'b0;
              dut_rvalid[ch]  <= 1'b0;
              dut_rlast[ch]   <= 1'b0;
              dut_arready[ch] <= 1'b1;
            end else begin
              burst_cnt       <= burst_cnt - 1'b1;
              dut_rdata[ch]   <= dut_rdata[ch] + 1'b1;
              dut_rlast[ch]   <= (burst_cnt == 8'h1);
            end
          end
        end
      end
    end

    // Traffic counters for diagnostics
    initial begin ar_cnt[ch] = 0; rbeat_cnt[ch] = 0; aw_cnt[ch] = 0; end
    always @(posedge clk) begin
      if (rst_n) begin
        if (dut_arvalid[ch] && dut_arready[ch]) ar_cnt[ch]    <= ar_cnt[ch] + 1;
        if (dut_rvalid[ch]  && dut_rready[ch])  rbeat_cnt[ch] <= rbeat_cnt[ch] + 1;
        if (dut_awvalid[ch] && dut_awready[ch]) aw_cnt[ch]    <= aw_cnt[ch] + 1;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Firmware driver (fsa_driver.h) replication
  // ---------------------------------------------------------------------------
  bit     release_en;
  integer words_pushed;

  task automatic fsa_write_word(input [31:0] word);
    begin
      @(posedge clk);
      awaddr  <= 16'h0000; awvalid <= 1'b1;
      wdata   <= word;     wvalid  <= 1'b1;
      bready  <= 1'b1;
      wait (awready && wready);
      @(posedge clk);
      awvalid <= 1'b0; wvalid <= 1'b0;
      wait (bvalid);
      @(posedge clk);
      bready  <= 1'b0;
      words_pushed++;
    end
  endtask

  task automatic fsa_start;
    begin
      @(posedge clk);
      awaddr <= 16'h0004; awvalid <= 1'b1;
      wdata  <= 32'h00000001; wvalid <= 1'b1; bready <= 1'b1;
      wait (awready && wready);
      @(posedge clk);
      awvalid <= 1'b0; wvalid <= 1'b0;
      wait (bvalid);
      @(posedge clk);
      bready <= 1'b0;
    end
  endtask

  // Same field packing as fsa_push_dma() in sw/systolic/fsa_driver.h.
  task automatic fsa_push_dma(input [3:0] func, input bit is_accum,
                              input [5:0] sram_addr, input [4:0] sram_stride,
                              input [31:0] mem_addr, input [9:0] row_bytes,
                              input [31:0] mem_stride, input [8:0] num_rows,
                              input int sem_id);
    logic [31:0] w0, w1, w2, w3;
    begin
      w0 = (32'd2 << 29) | ((sem_id & 32'h1F) << 24) | ((func & 32'hF) << 12) | ((num_rows & 32'h1FF) << 3);
      if (release_en) w0 = w0 | (32'd1 << 19);
      w1 = ((sram_addr & 32'h3F) << 12) | ((sram_stride & 32'h1F) << 7) | ((is_accum ? 32'd1 : 32'd0) << 6)
         | (((mem_stride >> 15) & 32'h3F) << 0);
      w2 = (row_bytes & 32'h3FF) | ((mem_stride & 32'h7FFF) << 10) | ((mem_addr & 32'h7F) << 25);
      w3 = (mem_addr >> 7) & 32'h1FFFFFF;
      fsa_write_word(w0);
      fsa_write_word(w1);
      fsa_write_word(w2);
      fsa_write_word(w3);
    end
  endtask

  task automatic fsa_push_matrix(input [4:0] func, input [5:0] spad_addr, input [4:0] spad_stride,
                                 input [3:0] acc_addr, input [4:0] acc_stride,
                                 input int acc_zero, input int sem_id);
    logic [31:0] w0, w1, w2;
    begin
      w0 = (32'd1 << 29) | ((sem_id & 32'h1F) << 24) | ((func & 32'h1F) << 11);
      w1 = ((spad_addr & 32'h3F) << 12) | ((spad_stride & 32'h1F) << 7);
      w2 = ((acc_addr & 32'hF) << 12) | ((acc_stride & 32'h1F) << 7) | ((acc_zero & 1) << 6);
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

  // systolic_wl_fc() inner structure for one N-slice with `nkt` K-tiles.
  task automatic run_fc_slice(input int nkt);
    int k;
    begin
      fsa_start();
      for (k = 0; k < nkt; k++) begin
        fsa_push_dma(4'h0, 1'b0, 6'h0, 5'h1, 32'hC000_0000 + k * 128, 10'd16, 32'd16, 9'd8, 0);
        fsa_push_matrix(5'h0, 6'h0, 5'h1, 4'h0, 5'h0, 0, 0);
        fsa_push_dma(4'h0, 1'b0, 6'h8, 5'h1, 32'h2004_0100, 10'd16, 32'd16, 9'd8, 0);
        fsa_push_matrix(5'h5, 6'h8, 5'h1, 4'h0, 5'h1, (k == 0) ? 1 : 0, 0);
      end
      fsa_push_dma(4'h1, 1'b1, 6'h0, 5'h1, 32'h2004_0200, 10'd32, 32'd32, 9'd8, 0);
      fsa_push_fence(1, 1, 1);
      wait (io_irq == 1'b1);
    end
  endtask

  // ---------------------------------------------------------------------------
  // Scenario runner with watchdog and diagnostics
  // ---------------------------------------------------------------------------
  task automatic dut_reset;
    begin
      awvalid = 0; wvalid = 0; bready = 0; arvalid = 0; rready = 0;
      awaddr = 0; wdata = 0; araddr = 0;
      rst_n = 0;
      repeat (8) @(posedge clk);
      rst_n = 1;
      repeat (8) @(posedge clk);
    end
  endtask

  task automatic run_scenario(input int nkt);
    bit     stalled;
    int     expected;
    time    t_start;
    begin
      dut_reset();
      for (int c = 0; c < 4; c++) begin ar_cnt[c] = 0; rbeat_cnt[c] = 0; aw_cnt[c] = 0; end
      words_pushed = 0;
      stalled      = 0;
      expected     = nkt * 14 + 4 + 1;
      t_start      = $time;

      fork : scen
        begin
          run_fc_slice(nkt);
          disable scen;
        end
        begin
          #(WATCHDOG_NS);
          stalled = 1;
          disable scen;
        end
      join

      if (!stalled) begin
        $display("RESULT nkt=%0d : PASS  irq seen, words=%0d/%0d, time=%0t", nkt, words_pushed, expected, $time - t_start);
      end else begin
        $display("RESULT nkt=%0d : STALL words accepted=%0d of %0d", nkt, words_pushed, expected);
        $display("   DUT: state=%0d is_active=%0d rawQ.enq_ready=%0d rawQ.deq_valid=%0d decoder.in_ready=%0d io_irq=%0d",
                 dut.state, dut.is_active, dut._rawInstQueue_io_enq_ready,
                 dut._rawInstQueue_io_deq_valid, dut._decoder_io_in_ready, io_irq);
        for (int c = 0; c < 4; c++)
          $display("   DMA ch%0d: ar_issued=%0d r_beats=%0d aw_issued=%0d | arvalid=%0b arready=%0b rvalid=%0b rready=%0b wvalid=%0b",
                   c, ar_cnt[c], rbeat_cnt[c], aw_cnt[c], dut_arvalid[c], dut_arready[c],
                   dut_rvalid[c], dut_rready[c], dut_wvalid[c]);
      end
    end
  endtask

  // ---------------------------------------------------------------------------
  initial begin
    int nkt_only;
    int rel;
    int list[$];
    rel = 0;
    release_en = 0;
    if ($value$plusargs("RELEASE=%d", rel)) release_en = (rel != 0);
    if ($value$plusargs("NKT=%d", nkt_only)) list = {nkt_only};
    else list = {1, 2, 4, 8, 16, 28, 40};

    rst_n = 0;
    #50;
    $display("=== firmware-pattern FSA test (releaseValid on DMA = %0d) ===", release_en);
    foreach (list[i]) run_scenario(list[i]);
    $display("=== done ===");
    $finish;
  end

endmodule
