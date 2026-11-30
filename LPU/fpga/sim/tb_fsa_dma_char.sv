`timescale 1ns / 1ps
//
// tb_fsa_dma_char.sv -- characterise the real AXI behaviour and the GEMM
// numerics of AXI4FSA (8x8 FP16) against a behavioural memory.
//
// Each of the 4 DMA channels is served by its own responder backed by ONE byte
// array (index = addr[19:0]).  Every AR/AW is logged, so we learn:
//   * which channel carries which DMA instruction,
//   * burst lengths, alignment, ordering of AW/W,
//   * the matrix convention (C = A*B ? A*B^T ? transposed ?) by comparing the
//     C tile written back by the store DMA with four candidate references.
//
// Data are small integers, exactly representable in FP16 and in FP32, so the
// comparison is exact.
//
// Verified with this testbench (AXI4FSA from hdl/verilog/fsa, 8x8 FP16):
//  * Every DMA instruction must set releaseValid (header bit 19), otherwise the
//    decoder stalls.  Each 8-row DMA is split over the 4 channels (2 rows each,
//    one AR/AW burst per row); a channel issues two AWs before any W data.
//  * DMA -> scratchpad placement is correct (see +MON=1 monitor).
//  * The GEMM (func 5) needs input skew: spad flag delayOutput (bit 4) must be
//    set on the GEMM spad word, otherwise the result is a skewed wavefront.
//  * Result convention: C = M x S^T  (M = moving tile, S = stationary tile, both
//    as stored row-major in the scratchpad).  Exact matches (0/64) with
//    non-degenerate data:
//        LOAD_STATIONARY: spad_addr = base+7, stride = -1 (rows read in reverse),
//                         flags 0, and GEMM flags = delayOutput only (+LSREV=1 +GFL=1)
//    (also LSFL=2/GFL=5, LSFL=4/GFL=5, LSFL=6/GFL=1 with +LSREV=1).
//    Without +LSREV the result is the 180-degree rotated variant
//    C[i][j] = sum_k M[i][k] * S[7-j][7-k]  (GEMM flags revInput|delayOutput).
//  * For y = x*W the stationary tile must therefore hold W^T (row j = column j of W).
//  * The store DMA must not read the accumulator before the accumulation of the
//    GEMM has finished: the plan releases its semaphore after the scratchpad read
//    (cycle rows-1), ~16 cycles before accumulate ends.  A delay of >= 10 cycles
//    (+STDLY=10) between GEMM and ST in this testbench is enough; a matrix fence is not.
//
// Plusargs: +SYNC=0|1|2  +PAT=0..4 (+SR +SC)  +GFL=<0..7> +LSFL=<0..7> +LSREV=1
//           +STDLY=<cycles>  +MON=1 (internal scratchpad/accumulator monitor)
//
module tb_fsa_dma_char;

  localparam logic [31:0] W_ADDR = 32'hC000_0000;   // B tile (FP16 8x8, row = 16 B)
  localparam logic [31:0] A_ADDR = 32'h2004_0100;   // A tile (FP16 8x8)
  localparam logic [31:0] C_ADDR = 32'h2004_0200;   // C tile (FP32 8x8, row = 32 B)

  logic clk, rst_n;

  // control slave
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

  // DMA channels
  logic [3:0]  d_awvalid, d_awready;
  logic [31:0] d_awaddr[4];
  logic [7:0]  d_awlen[4];
  logic [3:0]  d_wvalid,  d_wready;
  logic [63:0] d_wdata[4];
  logic [3:0]  d_wlast;
  logic [3:0]  d_arvalid, d_arready;
  logic [31:0] d_araddr[4];
  logic [7:0]  d_arlen[4];
  logic [3:0]  d_rvalid,  d_rready;
  logic [63:0] d_rdata[4];
  logic [3:0]  d_rlast;

  initial begin clk = 0; forever #5 clk = ~clk; end

  AXI4FSA dut (
    .clock(clk), .reset(~rst_n),
    .auto_config_in_aw_ready(awready), .auto_config_in_aw_valid(awvalid),
    .auto_config_in_aw_bits_id(1'b0), .auto_config_in_aw_bits_addr(awaddr),
    .auto_config_in_w_ready(wready), .auto_config_in_w_valid(wvalid),
    .auto_config_in_w_bits_data(wdata), .auto_config_in_w_bits_strb(4'hF),
    .auto_config_in_b_ready(bready), .auto_config_in_b_valid(bvalid),
    .auto_config_in_ar_ready(arready), .auto_config_in_ar_valid(arvalid),
    .auto_config_in_ar_bits_id(1'b0), .auto_config_in_ar_bits_addr(araddr),
    .auto_config_in_ar_bits_size(3'b010),
    .auto_config_in_r_ready(rready), .auto_config_in_r_valid(rvalid),
    .auto_config_in_r_bits_data(rdata),
    .io_irq(io_irq),
    .auto_dma_out_0_aw_ready(d_awready[0]), .auto_dma_out_0_aw_valid(d_awvalid[0]), .auto_dma_out_0_aw_bits_addr(d_awaddr[0]), .auto_dma_out_0_aw_bits_len(d_awlen[0]),
    .auto_dma_out_0_w_ready(d_wready[0]), .auto_dma_out_0_w_valid(d_wvalid[0]), .auto_dma_out_0_w_bits_data(d_wdata[0]), .auto_dma_out_0_w_bits_last(d_wlast[0]),
    .auto_dma_out_0_b_bits_id(1'b0), .auto_dma_out_0_b_bits_resp(2'b00),
    .auto_dma_out_0_ar_ready(d_arready[0]), .auto_dma_out_0_ar_valid(d_arvalid[0]), .auto_dma_out_0_ar_bits_addr(d_araddr[0]), .auto_dma_out_0_ar_bits_len(d_arlen[0]),
    .auto_dma_out_0_r_ready(d_rready[0]), .auto_dma_out_0_r_valid(d_rvalid[0]), .auto_dma_out_0_r_bits_id(1'b0), .auto_dma_out_0_r_bits_data(d_rdata[0]), .auto_dma_out_0_r_bits_resp(2'b00), .auto_dma_out_0_r_bits_last(d_rlast[0]),
    .auto_dma_out_1_aw_ready(d_awready[1]), .auto_dma_out_1_aw_valid(d_awvalid[1]), .auto_dma_out_1_aw_bits_addr(d_awaddr[1]), .auto_dma_out_1_aw_bits_len(d_awlen[1]),
    .auto_dma_out_1_w_ready(d_wready[1]), .auto_dma_out_1_w_valid(d_wvalid[1]), .auto_dma_out_1_w_bits_data(d_wdata[1]), .auto_dma_out_1_w_bits_last(d_wlast[1]),
    .auto_dma_out_1_b_bits_id(1'b0), .auto_dma_out_1_b_bits_resp(2'b00),
    .auto_dma_out_1_ar_ready(d_arready[1]), .auto_dma_out_1_ar_valid(d_arvalid[1]), .auto_dma_out_1_ar_bits_addr(d_araddr[1]), .auto_dma_out_1_ar_bits_len(d_arlen[1]),
    .auto_dma_out_1_r_ready(d_rready[1]), .auto_dma_out_1_r_valid(d_rvalid[1]), .auto_dma_out_1_r_bits_id(1'b0), .auto_dma_out_1_r_bits_data(d_rdata[1]), .auto_dma_out_1_r_bits_resp(2'b00), .auto_dma_out_1_r_bits_last(d_rlast[1]),
    .auto_dma_out_2_aw_ready(d_awready[2]), .auto_dma_out_2_aw_valid(d_awvalid[2]), .auto_dma_out_2_aw_bits_addr(d_awaddr[2]), .auto_dma_out_2_aw_bits_len(d_awlen[2]),
    .auto_dma_out_2_w_ready(d_wready[2]), .auto_dma_out_2_w_valid(d_wvalid[2]), .auto_dma_out_2_w_bits_data(d_wdata[2]), .auto_dma_out_2_w_bits_last(d_wlast[2]),
    .auto_dma_out_2_b_bits_id(1'b0), .auto_dma_out_2_b_bits_resp(2'b00),
    .auto_dma_out_2_ar_ready(d_arready[2]), .auto_dma_out_2_ar_valid(d_arvalid[2]), .auto_dma_out_2_ar_bits_addr(d_araddr[2]), .auto_dma_out_2_ar_bits_len(d_arlen[2]),
    .auto_dma_out_2_r_ready(d_rready[2]), .auto_dma_out_2_r_valid(d_rvalid[2]), .auto_dma_out_2_r_bits_id(1'b0), .auto_dma_out_2_r_bits_data(d_rdata[2]), .auto_dma_out_2_r_bits_resp(2'b00), .auto_dma_out_2_r_bits_last(d_rlast[2]),
    .auto_dma_out_3_aw_ready(d_awready[3]), .auto_dma_out_3_aw_valid(d_awvalid[3]), .auto_dma_out_3_aw_bits_addr(d_awaddr[3]), .auto_dma_out_3_aw_bits_len(d_awlen[3]),
    .auto_dma_out_3_w_ready(d_wready[3]), .auto_dma_out_3_w_valid(d_wvalid[3]), .auto_dma_out_3_w_bits_data(d_wdata[3]), .auto_dma_out_3_w_bits_last(d_wlast[3]),
    .auto_dma_out_3_b_bits_id(1'b0), .auto_dma_out_3_b_bits_resp(2'b00),
    .auto_dma_out_3_ar_ready(d_arready[3]), .auto_dma_out_3_ar_valid(d_arvalid[3]), .auto_dma_out_3_ar_bits_addr(d_araddr[3]), .auto_dma_out_3_ar_bits_len(d_arlen[3]),
    .auto_dma_out_3_r_ready(d_rready[3]), .auto_dma_out_3_r_valid(d_rvalid[3]), .auto_dma_out_3_r_bits_id(1'b0), .auto_dma_out_3_r_bits_data(d_rdata[3]), .auto_dma_out_3_r_bits_resp(2'b00), .auto_dma_out_3_r_bits_last(d_rlast[3])
  );

  // ---------------------------------------------------------------------------
  // Behavioural memory (1 MiB, index = addr[19:0])
  // ---------------------------------------------------------------------------
  logic [7:0] mem [0:(1<<20)-1];

  function automatic logic [63:0] rd64(input logic [31:0] a);
    logic [19:0] i;
    begin
      i = a[19:0];
      rd64 = {mem[i+7], mem[i+6], mem[i+5], mem[i+4], mem[i+3], mem[i+2], mem[i+1], mem[i]};
    end
  endfunction

  task automatic wr64(input logic [31:0] a, input logic [63:0] d);
    logic [19:0] i;
    begin
      i = a[19:0];
      for (int b = 0; b < 8; b++) mem[i+b] = d[8*b +: 8];
    end
  endtask

  integer n_ar [4];
  integer n_aw [4];

  for (genvar ch = 0; ch < 4; ch++) begin : gen_ch
    logic [7:0]  burst_cnt;
    logic        reading;
    logic [31:0] cur_addr;
    logic        aw_pend;
    logic [31:0] w_addr;
    logic [8:0]  w_beats;

    initial begin n_ar[ch] = 0; n_aw[ch] = 0; end

    // read channel
    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        d_arready[ch] <= 1'b1; d_rvalid[ch] <= 1'b0; d_rlast[ch] <= 1'b0;
        d_rdata[ch] <= 64'h0; burst_cnt <= 8'h0; reading <= 1'b0; cur_addr <= 32'h0;
      end else begin
        if (!reading) begin
          d_arready[ch] <= 1'b1;
          if (d_arvalid[ch] && d_arready[ch]) begin
            reading <= 1'b1; d_arready[ch] <= 1'b0;
            cur_addr <= d_araddr[ch]; burst_cnt <= d_arlen[ch];
            d_rvalid[ch] <= 1'b1; d_rdata[ch] <= rd64(d_araddr[ch]);
            d_rlast[ch] <= (d_arlen[ch] == 8'h0);
            n_ar[ch] = n_ar[ch] + 1;
            $display("[%0t] CH%0d AR addr=%08X len=%0d (%0d bytes)", $time, ch, d_araddr[ch], d_arlen[ch], (d_arlen[ch]+1)*8);
          end
        end else if (d_rvalid[ch] && d_rready[ch]) begin
          if (burst_cnt == 8'h0) begin
            reading <= 1'b0; d_rvalid[ch] <= 1'b0; d_rlast[ch] <= 1'b0; d_arready[ch] <= 1'b1;
          end else begin
            burst_cnt <= burst_cnt - 1'b1;
            cur_addr  <= cur_addr + 8;
            d_rdata[ch] <= rd64(cur_addr + 8);
            d_rlast[ch] <= (burst_cnt == 8'h1);
          end
        end
      end
    end

    // write channel: AWs are queued (the FSA issues several AWs before any W
    // data); W beats consume the oldest AW. B is not visible to the FSA.
    logic [31:0] aw_q[$];
    logic        w_active;
    integer      w_beat_no;

    always @(posedge clk or negedge rst_n) begin
      if (!rst_n) begin
        d_awready[ch] <= 1'b1; d_wready[ch] <= 1'b1;
        aw_q.delete(); w_active = 1'b0; w_addr = 32'h0; w_beat_no = 0;
      end else begin
        d_awready[ch] <= 1'b1; d_wready[ch] <= 1'b1;
        if (d_awvalid[ch] && d_awready[ch]) begin
          aw_q.push_back(d_awaddr[ch]);
          n_aw[ch] = n_aw[ch] + 1;
          $display("[%0t] CH%0d AW addr=%08X len=%0d (%0d bytes) queued=%0d", $time, ch, d_awaddr[ch], d_awlen[ch], (d_awlen[ch]+1)*8, aw_q.size());
        end
        if (d_wvalid[ch] && d_wready[ch]) begin
          if (!w_active) begin
            if (aw_q.size() == 0) $display("[%0t] CH%0d WARNING: W beat without any queued AW", $time, ch);
            else begin w_addr = aw_q.pop_front(); w_active = 1'b1; w_beat_no = 0; end
          end
          if (w_active) begin
            wr64(w_addr, d_wdata[ch]);
            w_addr = w_addr + 8; w_beat_no = w_beat_no + 1;
            if (d_wlast[ch]) w_active = 1'b0;
          end
        end
      end
    end
  end


  // ---------------------------------------------------------------------------
  // Optional internal monitors (+MON=1): scratchpad writes/reads and accumulator writes
  // ---------------------------------------------------------------------------
  function automatic int h2i(input logic [15:0] h);
    real r; int e;
    begin
      e = h[14:10];
      if (e == 0) r = 0.0;
      else r = (1.0 + h[9:0] / 1024.0) * (2.0 ** (e - 15));
      if (h[15]) r = -r;
      h2i = int'(r);
    end
  endfunction

  function automatic int f2i(input logic [31:0] b);
    shortreal f;
    begin f = $bitstoshortreal(b); f2i = int'(f); end
  endfunction

  int mon_en;
  initial begin if (!$value$plusargs("MON=%d", mon_en)) mon_en = 0; end

  always @(posedge clk) if (mon_en && rst_n) begin
    if (dut.fsa.spRAM_sram.io_narrowWrite_0_valid)
      $display("[%0t] SPW0 row=%0d sb=%0d  %0d %0d %0d %0d", $time, dut.fsa.spRAM_sram.io_narrowWrite_0_addr, dut.fsa.spRAM_sram.io_narrowWrite_0_subBankIdx,
        h2i(dut.fsa.spRAM_sram.io_narrowWrite_0_data_0), h2i(dut.fsa.spRAM_sram.io_narrowWrite_0_data_1), h2i(dut.fsa.spRAM_sram.io_narrowWrite_0_data_2), h2i(dut.fsa.spRAM_sram.io_narrowWrite_0_data_3));
    if (dut.fsa.spRAM_sram.io_narrowWrite_1_valid)
      $display("[%0t] SPW1 row=%0d sb=%0d  %0d %0d %0d %0d", $time, dut.fsa.spRAM_sram.io_narrowWrite_1_addr, dut.fsa.spRAM_sram.io_narrowWrite_1_subBankIdx,
        h2i(dut.fsa.spRAM_sram.io_narrowWrite_1_data_0), h2i(dut.fsa.spRAM_sram.io_narrowWrite_1_data_1), h2i(dut.fsa.spRAM_sram.io_narrowWrite_1_data_2), h2i(dut.fsa.spRAM_sram.io_narrowWrite_1_data_3));
    if (dut.fsa.spRAM_sram.io_narrowWrite_2_valid)
      $display("[%0t] SPW2 row=%0d sb=%0d  %0d %0d %0d %0d", $time, dut.fsa.spRAM_sram.io_narrowWrite_2_addr, dut.fsa.spRAM_sram.io_narrowWrite_2_subBankIdx,
        h2i(dut.fsa.spRAM_sram.io_narrowWrite_2_data_0), h2i(dut.fsa.spRAM_sram.io_narrowWrite_2_data_1), h2i(dut.fsa.spRAM_sram.io_narrowWrite_2_data_2), h2i(dut.fsa.spRAM_sram.io_narrowWrite_2_data_3));
    if (dut.fsa.spRAM_sram.io_narrowWrite_3_valid)
      $display("[%0t] SPW3 row=%0d sb=%0d  %0d %0d %0d %0d", $time, dut.fsa.spRAM_sram.io_narrowWrite_3_addr, dut.fsa.spRAM_sram.io_narrowWrite_3_subBankIdx,
        h2i(dut.fsa.spRAM_sram.io_narrowWrite_3_data_0), h2i(dut.fsa.spRAM_sram.io_narrowWrite_3_data_1), h2i(dut.fsa.spRAM_sram.io_narrowWrite_3_data_2), h2i(dut.fsa.spRAM_sram.io_narrowWrite_3_data_3));
    if (dut.fsa.spRAM_sram.io_fullRead_0_valid)
      $display("[%0t] SPR  row=%0d  %0d %0d %0d %0d %0d %0d %0d %0d", $time, dut.fsa.spRAM_sram.io_fullRead_0_addr,
        h2i(dut.fsa.spRAM_sram.io_fullRead_0_data_0), h2i(dut.fsa.spRAM_sram.io_fullRead_0_data_1), h2i(dut.fsa.spRAM_sram.io_fullRead_0_data_2), h2i(dut.fsa.spRAM_sram.io_fullRead_0_data_3),
        h2i(dut.fsa.spRAM_sram.io_fullRead_0_data_4), h2i(dut.fsa.spRAM_sram.io_fullRead_0_data_5), h2i(dut.fsa.spRAM_sram.io_fullRead_0_data_6), h2i(dut.fsa.spRAM_sram.io_fullRead_0_data_7));
    if (dut.fsa.accRAM_sram.io_fullWrite_0_valid)
      $display("[%0t] ACW  row=%0d  %0d %0d %0d %0d %0d %0d %0d %0d", $time, dut.fsa.accRAM_sram.io_fullWrite_0_addr,
        f2i(dut.fsa.accRAM_sram.io_fullWrite_0_data_0), f2i(dut.fsa.accRAM_sram.io_fullWrite_0_data_1), f2i(dut.fsa.accRAM_sram.io_fullWrite_0_data_2), f2i(dut.fsa.accRAM_sram.io_fullWrite_0_data_3),
        f2i(dut.fsa.accRAM_sram.io_fullWrite_0_data_4), f2i(dut.fsa.accRAM_sram.io_fullWrite_0_data_5), f2i(dut.fsa.accRAM_sram.io_fullWrite_0_data_6), f2i(dut.fsa.accRAM_sram.io_fullWrite_0_data_7));
  end

  // ---------------------------------------------------------------------------
  // FP16 helper (signed small integers) and driver
  // ---------------------------------------------------------------------------
  function automatic logic [15:0] int2h(input int v);
    int m, p;
    logic s;
    begin
      if (v == 0) int2h = 16'h0000;
      else begin
        s = (v < 0);
        m = s ? -v : v;
        p = 0;
        for (int b = 0; b < 12; b++) if (m[b]) p = b;
        int2h = {s, 5'(p + 15), 10'((m << (10 - p)) & 32'h3FF)};
      end
    end
  endfunction

  bit release_en = 1;

  task automatic fsa_write_word(input [31:0] word);
    begin
      @(posedge clk);
      awaddr <= 16'h0000; awvalid <= 1'b1;
      wdata <= word; wvalid <= 1'b1; bready <= 1'b1;
      wait (awready && wready);
      @(posedge clk);
      awvalid <= 1'b0; wvalid <= 1'b0;
      wait (bvalid);
      @(posedge clk);
      bready <= 1'b0;
    end
  endtask

  task automatic fsa_start;
    begin
      @(posedge clk);
      awaddr <= 16'h0004; awvalid <= 1'b1;
      wdata <= 32'h1; wvalid <= 1'b1; bready <= 1'b1;
      wait (awready && wready);
      @(posedge clk);
      awvalid <= 1'b0; wvalid <= 1'b0;
      wait (bvalid);
      @(posedge clk);
      bready <= 1'b0;
    end
  endtask

  task automatic push_dma(input [3:0] func, input bit is_accum, input [5:0] sram_addr,
                          input [4:0] sram_stride, input [31:0] mem_addr, input [9:0] row_bytes,
                          input [31:0] mem_stride, input [8:0] num_rows);
    logic [31:0] w0, w1, w2, w3;
    begin
      w0 = (32'd2 << 29) | ((func & 32'hF) << 12) | ((num_rows & 32'h1FF) << 3);
      if (release_en) w0 = w0 | (32'd1 << 19);
      w1 = ((sram_addr & 32'h3F) << 12) | ((sram_stride & 32'h1F) << 7) | ((is_accum ? 32'd1 : 32'd0) << 6)
         | (((mem_stride >> 15) & 32'h3F));
      w2 = (row_bytes & 32'h3FF) | ((mem_stride & 32'h7FFF) << 10) | ((mem_addr & 32'h7F) << 25);
      w3 = (mem_addr >> 7) & 32'h1FFFFFF;
      fsa_write_word(w0); fsa_write_word(w1); fsa_write_word(w2); fsa_write_word(w3);
    end
  endtask

  task automatic push_matrix(input [4:0] func, input [5:0] spad_addr, input [4:0] spad_stride,
                             input [3:0] acc_addr, input [4:0] acc_stride, input int acc_zero);
    logic [31:0] w0, w1, w2;
    begin
      w0 = (32'd1 << 29) | ((func & 32'h1F) << 11);
      w1 = ((spad_addr & 32'h3F) << 12) | ((spad_stride & 32'h1F) << 7);
      w2 = ((acc_addr & 32'hF) << 12) | ((acc_stride & 32'h1F) << 7) | ((acc_zero & 1) << 6);
      fsa_write_word(w0); fsa_write_word(w1); fsa_write_word(w2);
    end
  endtask

  // Semaphore-aware variants following generators/fsa/python/fsa/kernel.py:
  //   header[28:24]=semId [23]=acquireValid [22:20]=acquireVal [19]=releaseValid [18:16]=releaseVal
  function automatic logic [31:0] sem_bits(input int sid, input bit aq, input int aqv, input bit rl, input int rlv);
    sem_bits = ((sid & 32'h1F) << 24) | ((aq ? 32'd1 : 32'd0) << 23) | ((aqv & 32'h7) << 20)
             | ((rl ? 32'd1 : 32'd0) << 19) | ((rlv & 32'h7) << 16);
  endfunction

  task automatic push_dma_s(input [3:0] func, input bit is_accum, input [5:0] sram_addr,
                            input [4:0] sram_stride, input [31:0] mem_addr, input [9:0] row_bytes,
                            input [31:0] mem_stride, input [8:0] num_rows,
                            input int sid, input bit aq, input int aqv, input bit rl, input int rlv);
    logic [31:0] w0, w1, w2, w3;
    begin
      w0 = (32'd2 << 29) | sem_bits(sid, aq, aqv, rl, rlv) | ((func & 32'hF) << 12) | ((num_rows & 32'h1FF) << 3);
      w1 = ((sram_addr & 32'h3F) << 12) | ((sram_stride & 32'h1F) << 7) | ((is_accum ? 32'd1 : 32'd0) << 6)
         | (((mem_stride >> 15) & 32'h3F));
      w2 = (row_bytes & 32'h3FF) | ((mem_stride & 32'h7FFF) << 10) | ((mem_addr & 32'h7F) << 25);
      w3 = (mem_addr >> 7) & 32'h1FFFFFF;
      fsa_write_word(w0); fsa_write_word(w1); fsa_write_word(w2); fsa_write_word(w3);
    end
  endtask

  task automatic push_mx_s(input [4:0] func, input [5:0] spad_addr, input [4:0] spad_stride,
                           input [3:0] acc_addr, input [4:0] acc_stride, input int acc_zero,
                           input int sid, input bit aq, input int aqv, input bit rl, input int rlv,
                           input bit wait_prev_acc, input [2:0] fl);
    logic [31:0] w0, w1, w2;
    begin
      w0 = (32'd1 << 29) | sem_bits(sid, aq, aqv, rl, rlv) | ((func & 32'h1F) << 11) | ((wait_prev_acc ? 32'd1 : 32'd0) << 10);
      w1 = ((spad_addr & 32'h3F) << 12) | ((spad_stride & 32'h1F) << 7) | ({29'b0, fl} << 4);   // revInput[6] revOutput[5] delayOutput[4]
      w2 = ((acc_addr & 32'hF) << 12) | ((acc_stride & 32'h1F) << 7) | ((acc_zero & 1) << 6);
      fsa_write_word(w0); fsa_write_word(w1); fsa_write_word(w2);
    end
  endtask

  task automatic push_fence(input int stop, input int dma, input int matrix);
    begin
      fsa_write_word(((matrix & 1) << 28) | ((dma & 1) << 27) | ((stop & 1) << 26));
    end
  endtask

  // ---------------------------------------------------------------------------
  // Test
  // ---------------------------------------------------------------------------
  int A_i [8][8];
  int B_i [8][8];
  int Cm  [8][8];       // matrix read back from memory (as int)
  int Ref [24][8][8];
  string names [24];

  int use_fence;
  int use_sync;
  int ls_fl;
  int pat, sr, sc;
  int st_dly;
  int ls_rev;
  int g_fl;

  initial begin
    int wd;
    rst_n = 0; awvalid = 0; wvalid = 0; bready = 0; arvalid = 0; rready = 0;
    awaddr = 0; wdata = 0; araddr = 0;
    for (int i = 0; i < (1<<20); i++) mem[i] = 8'h00;

    // Data: small distinct integers
    // Data pattern (+PAT): 0 mixed, 1 stationary=I, 2 moving=I, 3 one-hot stationary (+SR,+SC),
    // 4 one-hot moving (+MR,+MC).  A_i = MOVING tile, B_i = STATIONARY tile.
    if (!$value$plusargs("PAT=%d", pat)) pat = 0;
    if (!$value$plusargs("SR=%d", sr)) sr = 0;
    if (!$value$plusargs("SC=%d", sc)) sc = 0;
    $display("pattern = %0d (sr=%0d sc=%0d)", pat, sr, sc);
    for (int i = 0; i < 8; i++)
      for (int k = 0; k < 8; k++) begin
        case (pat)
          1: begin B_i[i][k] = (i == k) ? 1 : 0;  A_i[i][k] = 10*i + k + 1; end
          2: begin A_i[i][k] = (i == k) ? 1 : 0;  B_i[i][k] = 10*i + k + 1; end
          3: begin B_i[i][k] = (i == sr && k == sc) ? 1 : 0;  A_i[i][k] = 10*i + k + 1; end
          4: begin A_i[i][k] = (i == sr && k == sc) ? 1 : 0;  B_i[i][k] = 10*i + k + 1; end
          default: begin
            // non-degenerate, non-periodic data (no repeated rows/columns)
            A_i[i][k] = ((i*5 + k*3 + i*k) % 13) - 6;
            B_i[i][k] = ((i*7 + k*3 + 2*i*k) % 11) - 5;
          end
        endcase
      end
    for (int r = 0; r < 8; r++)
      for (int c = 0; c < 8; c++) begin
        {mem[A_ADDR[19:0] + r*16 + c*2 + 1], mem[A_ADDR[19:0] + r*16 + c*2]} = int2h(A_i[r][c]);
        {mem[W_ADDR[19:0] + r*16 + c*2 + 1], mem[W_ADDR[19:0] + r*16 + c*2]} = int2h(B_i[r][c]);
      end
    for (int r = 0; r < 64; r++) {mem[C_ADDR[19:0]+r*4+3], mem[C_ADDR[19:0]+r*4+2], mem[C_ADDR[19:0]+r*4+1], mem[C_ADDR[19:0]+r*4]} = 32'hDEADBEEF;

    // Reference candidates. A_i = tile loaded as MOVING, B_i = tile loaded as STATIONARY.
    for (int i = 0; i < 8; i++)
      for (int n = 0; n < 8; n++) begin
        int s1, s2, s3, s4;
        s1 = 0; s2 = 0; s3 = 0; s4 = 0;
        for (int k = 0; k < 8; k++) begin
          s1 += A_i[i][k] * B_i[k][n];     // A x B
          s2 += A_i[i][k] * B_i[n][k];     // A x B^T
          s3 += B_i[i][k] * A_i[k][n];     // B x A
          s4 += B_i[i][k] * A_i[n][k];     // B x A^T
        end
        Ref[0][i][n] = s1;  Ref[1][i][n] = s2;  Ref[2][n][i] = s1;  Ref[3][n][i] = s2;
        Ref[4][i][n] = s3;  Ref[5][i][n] = s4;  Ref[6][n][i] = s3;  Ref[7][n][i] = s4;
      end

    names[0]="A x B"; names[1]="A x B^T"; names[2]="(A x B)^T"; names[3]="(A x B^T)^T";
    names[4]="B x A (stationary x moving)"; names[5]="B x A^T"; names[6]="(B x A)^T"; names[7]="(B x A^T)^T";
    // D4 symmetries of the moving tile A_i (expected when stationary = I) and of B_i (moving = I)
    for (int t = 0; t < 8; t++) begin
      names[8+t]  = $sformatf("D4[%0d] of A (moving)", t);
      names[16+t] = $sformatf("D4[%0d] of B (stationary)", t);
      for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) begin
          int ri, rj;
          case (t)
            0: begin ri = i;   rj = j;   end
            1: begin ri = j;   rj = i;   end
            2: begin ri = 7-i; rj = j;   end
            3: begin ri = i;   rj = 7-j; end
            4: begin ri = 7-i; rj = 7-j; end
            5: begin ri = 7-j; rj = i;   end
            6: begin ri = j;   rj = 7-i; end
            default: begin ri = 7-j; rj = 7-i; end
          endcase
          Ref[8+t][i][j]  = A_i[ri][rj];
          Ref[16+t][i][j] = B_i[ri][rj];
        end
    end

    #50; rst_n = 1; #50;
    $display("=== FSA DMA characterisation (real memory) ===");

    // Same instruction order as fsa_matmul_8x8 / systolic_wl_fc, plus the ST DMA
    // +FENCE=1 inserts non-stop fences between dependent instructions.
    if (!$value$plusargs("FENCE=%d", use_fence)) use_fence = 0;
    $display("use_fence = %0d", use_fence);

    if (!$value$plusargs("SYNC=%d", use_sync)) use_sync = 0;
    if (!$value$plusargs("LSFL=%d", ls_fl)) ls_fl = 0;
    if (!$value$plusargs("GFL=%d", g_fl)) g_fl = 0;
    if (!$value$plusargs("STDLY=%d", st_dly)) st_dly = 0;
    if (!$value$plusargs("LSREV=%d", ls_rev)) ls_rev = 0;
    $display("use_sync = %0d", use_sync);

    fsa_start();
    if (use_sync == 0) begin
      push_dma(4'h0, 1'b0, 6'h0, 5'h1, W_ADDR, 10'd16, 32'd16, 9'd8);          // LD B -> spad 0
      if (use_fence) push_fence(0, 1, 0);
      push_matrix(5'h0, 6'h0, 5'h1, 4'h0, 5'h0, 0);                              // LOAD_STATIONARY
      if (use_fence) push_fence(0, 0, 1);
      push_dma(4'h0, 1'b0, 6'h8, 5'h1, A_ADDR, 10'd16, 32'd16, 9'd8);          // LD A -> spad 8
      if (use_fence) push_fence(0, 1, 0);
      push_matrix(5'h5, 6'h8, 5'h1, 4'h0, 5'h1, 1);                              // GEMM
      if (use_fence) push_fence(0, 0, 1);
      push_dma(4'h1, 1'b1, 6'h0, 5'h1, C_ADDR, 10'd32, 32'd32, 9'd8);          // ST ACC -> C
      push_fence(1, 1, 1);
    end else begin
      // Semaphore-synchronised sequence (ping-pong per producer/consumer pair)
      //  sem 0 : stationary tile   (DMA acq0 rel1  ->  MX acq1 rel0)
      //  sem 1 : moving tile       (DMA acq0 rel1  ->  MX acq1 rel0)
      push_dma_s(4'h0, 1'b0, 6'h0, 5'h1, W_ADDR, 10'd16, 32'd16, 9'd8, 0, 1'b1, 0, 1'b1, 1);
      push_mx_s (5'h0, ls_rev ? 6'd7 : 6'd0, ls_rev ? 5'h1F : 5'h1, 4'h0, 5'h0, 0, 0, 1'b1, 1, 1'b1, 0, 1'b0, ls_fl[2:0]);
      push_dma_s(4'h0, 1'b0, 6'h8, 5'h1, A_ADDR, 10'd16, 32'd16, 9'd8, 1, 1'b1, 0, 1'b1, 1);
      push_mx_s (5'h5, 6'h8, 5'h1, 4'h0, 5'h1, 1,                      1, 1'b1, 1, 1'b1, 0, 1'b0, g_fl[2:0]);
      if (use_sync == 2) push_fence(0, 0, 1);                             // matrix fully done (accumulate)
      repeat (st_dly) @(posedge clk);                                     // +STDLY=<cycles>: wait before the store
      push_dma_s(4'h1, 1'b1, 6'h0, 5'h1, C_ADDR, 10'd32, 32'd32, 9'd8, 2, 1'b0, 0, 1'b1, 1);   // every DMA must release (bit19)
      push_fence(1, 1, 1);
    end

    fork
      begin wait (io_irq == 1'b1); $display("[%0t] IRQ seen", $time); end
      begin #2_000_000; $display("TIMEOUT: no IRQ"); $finish; end
    join_any
    disable fork;
    repeat (200) @(posedge clk);

    // Read back C
    for (int r = 0; r < 8; r++) begin
      string line;
      line = "";
      for (int c = 0; c < 8; c++) begin
        logic [31:0] bits;
        real f;
        bits = {mem[C_ADDR[19:0]+r*32+c*4+3], mem[C_ADDR[19:0]+r*32+c*4+2], mem[C_ADDR[19:0]+r*32+c*4+1], mem[C_ADDR[19:0]+r*32+c*4]};
        f = $bitstoshortreal(bits);
        Cm[r][c] = (bits == 32'hDEADBEEF) ? 32'sh7FFFFFFF : int'(f);
        line = {line, $sformatf("%8d", Cm[r][c])};
      end
      $display("C row %0d:%s", r, line);
    end

    for (int h = 0; h < 24; h++) begin
      int bad;
      bad = 0;
      for (int r = 0; r < 8; r++) for (int c = 0; c < 8; c++) if (Cm[r][c] != Ref[h][r][c]) bad++;
      $display("hypothesis %-30s : %s (%0d mismatches / 64)", names[h], (bad == 0) ? "MATCH" : "no", bad);
    end
    for (int c = 0; c < 4; c++) $display("channel %0d: AR=%0d AW=%0d", c, n_ar[c], n_aw[c]);
    $display("=== done ===");
    $finish;
  end

endmodule
