`timescale 1ns / 1ps
//
// tb_fsa_gemm_multitile.sv -- accumulate NKT K-tiles on the FSA with the verified
// instruction recipe and compare the stored C tile with an exact reference.
//
//   for k in 0..NKT-1:
//     DMA LD  S_k (stationary) -> spad rows 0..7    (sem0: acq 0 / rel 1)
//     LOAD_STATIONARY  spad_addr=7, stride=-1       (sem0: acq 1 / rel 0)   [rows read in reverse]
//     DMA LD  M_k (moving)     -> spad rows 8..15   (sem1: acq 0 / rel 1)
//     GEMM  spad_addr=8, flags=delayOutput, acc_zero = (k==0)   (sem1: acq 1 / rel 0)
//   FENCE(stop,dma,mx) -> IRQ ; wait ; start ; DMA ST acc -> C ; FENCE(stop) -> IRQ
//
// Reference: C[i][j] = sum_k sum_t M_k[i][t] * S_k[j][t]     (C = sum_k M_k x S_k^T)
//
// Plusargs: +NKT=<n> (default 4, max 64)  +STDLY=<cycles> (default 80)
//           +GFL=<0..7> (default 1)  +LSFL=<0..7> (default 0)
//
module tb_fsa_gemm_multitile;

  localparam logic [31:0] W_ADDR = 32'hC000_0000;   // stationary tiles (FP16 8x8, row = 16 B)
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
  localparam int NKT_MAX = 64;
  localparam logic [31:0] M_BASE = 32'h2005_0000;      // moving tiles (index = addr[19:0] = 0x50000+)

  int NS [NKT_MAX][8][8];
  int NM [NKT_MAX][8][8];
  int Cref [8][8];
  int Cobs [8][8];
  int nkt, st_dly, g_fl, ls_fl, ls_rev_dummy;

  task automatic wait_irq(input int timeout_ns, input string tag);
    bit to;
    begin
      to = 0;
      fork : irqw
        begin wait (io_irq == 1'b1); disable irqw; end
        begin #(timeout_ns); to = 1; disable irqw; end
      join
      if (to) begin $display("TIMEOUT waiting for IRQ (%s)", tag); $finish; end
    end
  endtask

  initial begin
    rst_n = 0; awvalid = 0; wvalid = 0; bready = 0; arvalid = 0; rready = 0;
    awaddr = 0; wdata = 0; araddr = 0;
    for (int i = 0; i < (1<<20); i++) mem[i] = 8'h00;

    if (!$value$plusargs("NKT=%d", nkt)) nkt = 4;
    if (!$value$plusargs("STDLY=%d", st_dly)) st_dly = 80;
    if (!$value$plusargs("GFL=%d", g_fl)) g_fl = 1;
    if (!$value$plusargs("LSFL=%d", ls_fl)) ls_fl = 0;
    if (nkt < 1) nkt = 1;
    if (nkt > NKT_MAX) nkt = NKT_MAX;
    $display("=== multi K-tile GEMM: NKT=%0d STDLY=%0d GFL=%0d LSFL=%0d ===", nkt, st_dly, g_fl, ls_fl);

    // tile data (small integers, exact in FP16/FP32)
    for (int k = 0; k < nkt; k++)
      for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++) begin
          NS[k][i][j] = ((i*7 + j*3 + 2*i*j + 5*k) % 11) - 5;
          NM[k][i][j] = ((i*5 + j*3 + i*j + 3*k) % 13) - 6;
          {mem[W_ADDR[19:0] + k*128 + i*16 + j*2 + 1], mem[W_ADDR[19:0] + k*128 + i*16 + j*2]} = int2h(NS[k][i][j]);
          {mem[M_BASE[19:0] + k*128 + i*16 + j*2 + 1], mem[M_BASE[19:0] + k*128 + i*16 + j*2]} = int2h(NM[k][i][j]);
        end
    for (int r = 0; r < 64; r++) {mem[C_ADDR[19:0]+r*4+3], mem[C_ADDR[19:0]+r*4+2], mem[C_ADDR[19:0]+r*4+1], mem[C_ADDR[19:0]+r*4]} = 32'hDEADBEEF;

    // exact reference
    for (int i = 0; i < 8; i++)
      for (int j = 0; j < 8; j++) begin
        int s;
        s = 0;
        for (int k = 0; k < nkt; k++)
          for (int t = 0; t < 8; t++) s += NM[k][i][t] * NS[k][j][t];
        Cref[i][j] = s;
      end

    #50; rst_n = 1; #50;

    // ---- phase 1: accumulate all K tiles ----
    fsa_start();
    for (int k = 0; k < nkt; k++) begin
      push_dma_s(4'h0, 1'b0, 6'd0, 5'h1, W_ADDR + k*128, 10'd16, 32'd16, 9'd8, 0, 1'b1, 0, 1'b1, 1);
      push_mx_s (5'h0, 6'd7, 5'h1F, 4'h0, 5'h0, 0,                 0, 1'b1, 1, 1'b1, 0, 1'b0, ls_fl[2:0]);
      push_dma_s(4'h0, 1'b0, 6'd8, 5'h1, M_BASE + k*128, 10'd16, 32'd16, 9'd8, 1, 1'b1, 0, 1'b1, 1);
      push_mx_s (5'h5, 6'd8, 5'h1, 4'h0, 5'h1, (k == 0) ? 1 : 0,   1, 1'b1, 1, 1'b1, 0, 1'b0, g_fl[2:0]);
    end
    push_fence(1, 1, 1);
    wait_irq(5_000_000, "phase 1 (accumulate)");
    $display("[%0t] phase 1 done (all GEMMs issued and retired)", $time);
    repeat (st_dly) @(posedge clk);

    // ---- phase 2: store the accumulator ----
    fsa_start();
    fork : wlow
      begin wait (io_irq == 1'b0); disable wlow; end
      begin #1000; disable wlow; end
    join
    push_dma_s(4'h1, 1'b1, 6'd0, 5'h1, C_ADDR, 10'd32, 32'd32, 9'd8, 2, 1'b0, 0, 1'b1, 1);
    push_fence(1, 1, 1);
    wait_irq(2_000_000, "phase 2 (store)");
    repeat (200) @(posedge clk);

    // ---- compare ----
    begin
      int bad;
      bad = 0;
      for (int r = 0; r < 8; r++)
        for (int c = 0; c < 8; c++) begin
          logic [31:0] bits;
          bits = {mem[C_ADDR[19:0]+r*32+c*4+3], mem[C_ADDR[19:0]+r*32+c*4+2], mem[C_ADDR[19:0]+r*32+c*4+1], mem[C_ADDR[19:0]+r*32+c*4]};
          Cobs[r][c] = (bits == 32'hDEADBEEF) ? 32'sh7FFFFFFF : int'($bitstoshortreal(bits));
          if (Cobs[r][c] != Cref[r][c]) bad++;
        end
      for (int r = 0; r < 8; r++) begin
        string o, e;
        o = ""; e = "";
        for (int c = 0; c < 8; c++) begin o = {o, $sformatf("%7d", Cobs[r][c])}; e = {e, $sformatf("%7d", Cref[r][c])}; end
        $display("row %0d  obs:%s", r, o);
        $display("row %0d  ref:%s", r, e);
      end
      $display("RESULT NKT=%0d : %s (%0d mismatches / 64)", nkt, (bad == 0) ? "PASS" : "FAIL", bad);
    end
    $finish;
  end

endmodule
