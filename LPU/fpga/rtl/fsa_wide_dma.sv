// fsa_wide_dma.sv — High-bandwidth 8-channel DMA crossbar/bridge for AXI4FSA (32x32)
// Replaces fsa_axi_adapter.sv (32-bit single-beat) and axi4_arb2:
//   1. fsa_ch_demux64 (x8): splits DDR4 (0xC000_0000+, addr[31:30]==2'b11) vs SRAM (0x2000_0000+)
//      while preserving native 64-bit AXI4 bursts.
//   2. fsa_mux2to1_64 (x4): merges channel pairs (0/1, 2/3, 4/5, 6/7) -> 4x 64-bit AXI4 (256-bit
//      aggregate) directly into vcu118_ps_subsystem/ddr4_smc (S01_AXI..S04_AXI).
//   3. fsa_sram_bridge_8x64_to_128 (x1): bridges 8x 64-bit SRAM channels -> 1x 128-bit AXI4 burst
//      master into dedicated LPUXbar host `fsa_sram`.
//   4. wr_pending_tracker: counts global AW-B across DDR4 + SRAM and gates f_irq_o until all
//      posted writes have received BVALID.

`timescale 1ns/1ps

module fsa_ch_demux64 (
  input  logic        clk,
  input  logic        rst_n,

  // Upstream from AXI4FSA channel
  input  logic        f_arvalid,
  output logic        f_arready,
  input  logic [31:0] f_araddr,
  input  logic [7:0]  f_arlen,
  output logic        f_rvalid,
  input  logic        f_rready,
  output logic [63:0] f_rdata,
  output logic        f_rlast,

  input  logic        f_awvalid,
  output logic        f_awready,
  input  logic [31:0] f_awaddr,
  input  logic [7:0]  f_awlen,
  input  logic        f_wvalid,
  output logic        f_wready,
  input  logic [63:0] f_wdata,
  input  logic        f_wlast,

  // Downstream DDR4 (64-bit)
  output logic        ddr_arvalid,
  input  logic        ddr_arready,
  output logic [31:0] ddr_araddr,
  output logic [7:0]  ddr_arlen,
  input  logic        ddr_rvalid,
  output logic        ddr_rready,
  input  logic [63:0] ddr_rdata,
  input  logic        ddr_rlast,

  output logic        ddr_awvalid,
  input  logic        ddr_awready,
  output logic [31:0] ddr_awaddr,
  output logic [7:0]  ddr_awlen,
  output logic        ddr_wvalid,
  input  logic        ddr_wready,
  output logic [63:0] ddr_wdata,
  output logic        ddr_wlast,

  // Downstream SRAM (64-bit)
  output logic        sram_arvalid,
  input  logic        sram_arready,
  output logic [31:0] sram_araddr,
  output logic [7:0]  sram_arlen,
  input  logic        sram_rvalid,
  output logic        sram_rready,
  input  logic [63:0] sram_rdata,
  input  logic        sram_rlast,

  output logic        sram_awvalid,
  input  logic        sram_awready,
  output logic [31:0] sram_awaddr,
  output logic [7:0]  sram_awlen,
  output logic        sram_wvalid,
  input  logic        sram_wready,
  output logic [63:0] sram_wdata,
  output logic        sram_wlast
);

  // Address decode: 0xC000_0000..0xFFFF_FFFF -> DDR4, else -> SRAM
  wire is_ddr_r = (f_araddr[31:30] == 2'b11);
  wire is_ddr_w = (f_awaddr[31:30] == 2'b11);

  // Read destination FIFO (depth 4, 1 = DDR4, 0 = SRAM)
  logic [3:0] rd_fifo;
  logic [1:0] rd_wptr, rd_rptr;
  logic [2:0] rd_cnt;

  wire rd_full  = (rd_cnt == 3'd4);
  wire rd_empty = (rd_cnt == 3'd0);
  wire rd_head  = rd_fifo[rd_rptr];

  assign f_arready    = !rd_full && (is_ddr_r ? ddr_arready : sram_arready);
  assign ddr_arvalid  = f_arvalid && !rd_full &&  is_ddr_r;
  assign sram_arvalid = f_arvalid && !rd_full && !is_ddr_r;
  assign ddr_araddr   = f_araddr;
  assign ddr_arlen    = f_arlen;
  assign sram_araddr  = f_araddr;
  assign sram_arlen   = f_arlen;

  assign f_rvalid     = !rd_empty && (rd_head ? ddr_rvalid : sram_rvalid);
  assign f_rdata      = rd_head ? ddr_rdata : sram_rdata;
  assign f_rlast      = rd_head ? ddr_rlast : sram_rlast;
  assign ddr_rready   = !rd_empty &&  rd_head && f_rready;
  assign sram_rready  = !rd_empty && !rd_head && f_rready;

  wire rd_push = f_arvalid && f_arready;
  wire rd_pop  = f_rvalid  && f_rready && f_rlast;

  // Write destination FIFO (depth 4, 1 = DDR4, 0 = SRAM)
  logic [3:0] wr_fifo;
  logic [1:0] wr_wptr, wr_rptr;
  logic [2:0] wr_cnt;

  wire wr_full  = (wr_cnt == 3'd4);
  wire wr_empty = (wr_cnt == 3'd0);
  wire wr_head  = wr_fifo[wr_rptr];

  assign f_awready    = !wr_full && (is_ddr_w ? ddr_awready : sram_awready);
  assign ddr_awvalid  = f_awvalid && !wr_full &&  is_ddr_w;
  assign sram_awvalid = f_awvalid && !wr_full && !is_ddr_w;
  assign ddr_awaddr   = f_awaddr;
  assign ddr_awlen    = f_awlen;
  assign sram_awaddr  = f_awaddr;
  assign sram_awlen   = f_awlen;

  assign ddr_wvalid   = !wr_empty &&  wr_head && f_wvalid;
  assign sram_wvalid  = !wr_empty && !wr_head && f_wvalid;
  assign ddr_wdata    = f_wdata;
  assign ddr_wlast    = f_wlast;
  assign sram_wdata   = f_wdata;
  assign sram_wlast   = f_wlast;
  assign f_wready     = !wr_empty && (wr_head ? ddr_wready : sram_wready);

  wire wr_push = f_awvalid && f_awready;
  wire wr_pop  = f_wvalid  && f_wready && f_wlast;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rd_fifo <= 4'b0;
      rd_wptr <= 2'b0;
      rd_rptr <= 2'b0;
      rd_cnt  <= 3'b0;
      wr_fifo <= 4'b0;
      wr_wptr <= 2'b0;
      wr_rptr <= 2'b0;
      wr_cnt  <= 3'b0;
    end else begin
      if (rd_push) begin
        rd_fifo[rd_wptr] <= is_ddr_r;
        rd_wptr <= rd_wptr + 2'd1;
      end
      if (rd_pop) begin
        rd_rptr <= rd_rptr + 2'd1;
      end
      rd_cnt <= rd_cnt + (rd_push ? 3'd1 : 3'd0) - (rd_pop ? 3'd1 : 3'd0);

      if (wr_push) begin
        wr_fifo[wr_wptr] <= is_ddr_w;
        wr_wptr <= wr_wptr + 2'd1;
      end
      if (wr_pop) begin
        wr_rptr <= wr_rptr + 2'd1;
      end
      wr_cnt <= wr_cnt + (wr_push ? 3'd1 : 3'd0) - (wr_pop ? 3'd1 : 3'd0);
    end
  end

endmodule


module fsa_mux2to1_64 (
  input  logic             clk,
  input  logic             rst_n,

  // 2 slave channels (64-bit)
  input  logic [1:0]       s_arvalid,
  output logic [1:0]       s_arready,
  input  logic [1:0][31:0] s_araddr,
  input  logic [1:0][7:0]  s_arlen,
  output logic [1:0]       s_rvalid,
  input  logic [1:0]       s_rready,
  output logic [1:0][63:0] s_rdata,
  output logic [1:0]       s_rlast,

  input  logic [1:0]       s_awvalid,
  output logic [1:0]       s_awready,
  input  logic [1:0][31:0] s_awaddr,
  input  logic [1:0][7:0]  s_awlen,
  input  logic [1:0]       s_wvalid,
  output logic [1:0]       s_wready,
  input  logic [1:0][63:0] s_wdata,
  input  logic [1:0]       s_wlast,

  // 1 master AXI4 64-bit port -> ddr4_smc
  output logic             m_awvalid,
  input  logic             m_awready,
  output logic [3:0]       m_awid,
  output logic [31:0]      m_awaddr,
  output logic [7:0]       m_awlen,
  output logic [2:0]       m_awsize,
  output logic [1:0]       m_awburst,
  output logic             m_wvalid,
  input  logic             m_wready,
  output logic [63:0]      m_wdata,
  output logic [7:0]       m_wstrb,
  output logic             m_wlast,
  input  logic             m_bvalid,
  output logic             m_bready,
  input  logic [3:0]       m_bid,
  input  logic [1:0]       m_bresp,

  output logic             m_arvalid,
  input  logic             m_arready,
  output logic [3:0]       m_arid,
  output logic [31:0]      m_araddr,
  output logic [7:0]       m_arlen,
  output logic [2:0]       m_arsize,
  output logic [1:0]       m_arburst,
  input  logic             m_rvalid,
  output logic             m_rready,
  input  logic [3:0]       m_rid,
  input  logic [63:0]      m_rdata,
  input  logic [1:0]       m_rresp,
  input  logic             m_rlast,

  output logic             b_fire_o
);

  // AR round-robin arbitration (locked while m_arvalid && !m_arready)
  logic ar_rr;
  logic ar_lock, ar_sel_q;
  wire  ar_sel_cand = (s_arvalid[0] && s_arvalid[1]) ? ar_rr : s_arvalid[1];
  wire  ar_sel      = ar_lock ? ar_sel_q : ar_sel_cand;

  assign m_arvalid    = s_arvalid[0] | s_arvalid[1];
  assign m_arid       = {3'b000, ar_sel};
  assign m_araddr     = s_araddr[ar_sel];
  assign m_arlen      = s_arlen[ar_sel];
  assign m_arsize     = 3'd3;   // 8 bytes/beat
  assign m_arburst    = 2'b01;  // INCR
  assign s_arready[0] = m_arready && (ar_sel == 1'b0);
  assign s_arready[1] = m_arready && (ar_sel == 1'b1);

  // R response: 2-entry full-throughput register slice (skid buffer) for 100 MHz timing closure
  // Breaks combinational m_rready/m_rvalid/m_rdata across SLR boundary between ddr4_smc and loadQueue
  // while sustaining 1 beat/cycle (simultaneous push & pop when r_skid_cnt == 1).
  logic [65:0] r_skid_mem [0:1]; // {rid[0], rlast, rdata[63:0]}
  logic        r_skid_wptr, r_skid_rptr;
  logic [1:0]  r_skid_cnt;

  wire         r_skid_empty = (r_skid_cnt == 2'd0);
  wire         r_skid_full  = (r_skid_cnt == 2'd2);
  wire [65:0]  r_skid_head  = r_skid_mem[r_skid_rptr];
  wire         r_head_id    = r_skid_head[65];
  wire         r_head_last  = r_skid_head[64];
  wire [63:0]  r_head_data  = r_skid_head[63:0];

  assign m_rready     = !r_skid_full;
  assign s_rvalid[0]  = !r_skid_empty && (r_head_id == 1'b0);
  assign s_rvalid[1]  = !r_skid_empty && (r_head_id == 1'b1);
  assign s_rdata[0]   = r_head_data;
  assign s_rdata[1]   = r_head_data;
  assign s_rlast[0]   = r_head_last;
  assign s_rlast[1]   = r_head_last;

  wire r_skid_push = m_rvalid && m_rready;
  wire r_skid_pop  = !r_skid_empty && (r_head_id ? s_rready[1] : s_rready[0]);

  // AW round-robin arbitration (locked while m_awvalid && !m_awready) + W ordering FIFO (depth 4)
  logic       aw_rr;
  logic       aw_lock, aw_sel_q;
  logic [3:0] w_ord_fifo;
  logic [1:0] w_ord_wptr, w_ord_rptr;
  logic [2:0] w_ord_cnt;

  wire w_ord_full  = (w_ord_cnt == 3'd4);
  wire w_ord_empty = (w_ord_cnt == 3'd0);
  wire w_ord_head  = w_ord_fifo[w_ord_rptr];

  wire aw_sel_cand = (s_awvalid[0] && s_awvalid[1]) ? aw_rr : s_awvalid[1];
  wire aw_sel      = aw_lock ? aw_sel_q : aw_sel_cand;

  assign m_awvalid    = !w_ord_full && (s_awvalid[0] | s_awvalid[1]);
  assign m_awid       = {3'b000, aw_sel};
  assign m_awaddr     = s_awaddr[aw_sel];
  assign m_awlen      = s_awlen[aw_sel];
  assign m_awsize     = 3'd3;   // 8 bytes/beat
  assign m_awburst    = 2'b01;  // INCR
  assign s_awready[0] = !w_ord_full && m_awready && (aw_sel == 1'b0);
  assign s_awready[1] = !w_ord_full && m_awready && (aw_sel == 1'b1);

  assign m_wvalid    = !w_ord_empty && s_wvalid[w_ord_head];
  assign m_wdata     = s_wdata[w_ord_head];
  assign m_wstrb     = 8'hFF;
  assign m_wlast     = s_wlast[w_ord_head];
  assign s_wready[0] = !w_ord_empty && (w_ord_head == 1'b0) && m_wready;
  assign s_wready[1] = !w_ord_empty && (w_ord_head == 1'b1) && m_wready;

  assign m_bready    = 1'b1;
  assign b_fire_o    = m_bvalid && m_bready;

  wire aw_push = m_awvalid && m_awready;
  wire w_pop   = m_wvalid  && m_wready && m_wlast;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      ar_rr      <= 1'b0;
      ar_lock    <= 1'b0;
      ar_sel_q   <= 1'b0;
      aw_rr      <= 1'b0;
      aw_lock    <= 1'b0;
      aw_sel_q   <= 1'b0;
      w_ord_fifo  <= 4'b0;
      w_ord_wptr  <= 2'b0;
      w_ord_rptr  <= 2'b0;
      w_ord_cnt   <= 3'b0;
      r_skid_wptr <= 1'b0;
      r_skid_rptr <= 1'b0;
      r_skid_cnt  <= 2'd0;
    end else begin
      if (r_skid_push) begin
        r_skid_mem[r_skid_wptr] <= {m_rid[0], m_rlast, m_rdata};
        r_skid_wptr <= ~r_skid_wptr;
      end
      if (r_skid_pop) begin
        r_skid_rptr <= ~r_skid_rptr;
      end
      r_skid_cnt <= r_skid_cnt + (r_skid_push ? 2'd1 : 2'd0) - (r_skid_pop ? 2'd1 : 2'd0);
      if (m_arvalid && m_arready) begin
        ar_rr   <= ~ar_sel;
        ar_lock <= 1'b0;
      end else if (m_arvalid && !ar_lock) begin
        ar_lock  <= 1'b1;
        ar_sel_q <= ar_sel;
      end

      if (aw_push) begin
        aw_rr   <= ~aw_sel;
        aw_lock <= 1'b0;
        w_ord_fifo[w_ord_wptr] <= aw_sel;
        w_ord_wptr <= w_ord_wptr + 2'd1;
      end else if (m_awvalid && !aw_lock) begin
        aw_lock  <= 1'b1;
        aw_sel_q <= aw_sel;
      end

      if (w_pop) begin
        w_ord_rptr <= w_ord_rptr + 2'd1;
      end
      w_ord_cnt <= w_ord_cnt + (aw_push ? 3'd1 : 3'd0) - (w_pop ? 3'd1 : 3'd0);
    end
  end

endmodule


module fsa_sram_bridge_8x64_to_128 (
  input  logic             clk,
  input  logic             rst_n,

  // 8 slave channels (64-bit)
  input  logic [7:0]       s_arvalid,
  output logic [7:0]       s_arready,
  input  logic [7:0][31:0] s_araddr,
  input  logic [7:0][7:0]  s_arlen,
  output logic [7:0]       s_rvalid,
  input  logic [7:0]       s_rready,
  output logic [7:0][63:0] s_rdata,
  output logic [7:0]       s_rlast,

  input  logic [7:0]       s_awvalid,
  output logic [7:0]       s_awready,
  input  logic [7:0][31:0] s_awaddr,
  input  logic [7:0][7:0]  s_awlen,
  input  logic [7:0]       s_wvalid,
  output logic [7:0]       s_wready,
  input  logic [7:0][63:0] s_wdata,
  input  logic [7:0]       s_wlast,

  // 1 master AXI4 128-bit port -> LPUXbar `fsa_sram`
  output logic             m_awvalid,
  input  logic             m_awready,
  output logic [3:0]       m_awid,
  output logic [31:0]      m_awaddr,
  output logic [7:0]       m_awlen,
  output logic [2:0]       m_awsize,
  output logic [1:0]       m_awburst,
  output logic             m_wvalid,
  input  logic             m_wready,
  output logic [127:0]     m_wdata,
  output logic [15:0]      m_wstrb,
  output logic             m_wlast,
  input  logic             m_bvalid,
  output logic             m_bready,
  input  logic [3:0]       m_bid,
  input  logic [1:0]       m_bresp,

  output logic             m_arvalid,
  input  logic             m_arready,
  output logic [3:0]       m_arid,
  output logic [31:0]      m_araddr,
  output logic [7:0]       m_arlen,
  output logic [2:0]       m_arsize,
  output logic [1:0]       m_arburst,
  input  logic             m_rvalid,
  output logic             m_rready,
  input  logic [3:0]       m_rid,
  input  logic [127:0]     m_rdata,
  input  logic [1:0]       m_rresp,
  input  logic             m_rlast,

  output logic             b_fire_o
);

  // =========================================================================
  // Read Path: 8x 64-bit -> 1x 128-bit (up to 8 outstanding bursts, 1 per ch)
  // =========================================================================
  logic [7:0]         rd_busy;
  logic [7:0]         rd_single;     // f_arlen == 0 (8B read)
  logic [7:0]         rd_odd;        // f_araddr[3] for 8B read
  logic [7:0]         r_buf_valid;
  logic [7:0][127:0]  r_buf_data;
  logic [7:0]         r_buf_last;
  logic [7:0]         r_half;        // 0 = [63:0], 1 = [127:64]

  logic [2:0] rd_rr;
  logic       rd_lock;
  logic [2:0] rd_sel_q;
  logic       rd_found;
  logic [2:0] rd_sel;
  logic [7:0] rd_elig;

  assign rd_elig = s_arvalid & ~rd_busy;

  always_comb begin
    if (rd_lock) begin
      rd_found = 1'b1;
      rd_sel   = rd_sel_q;
    end else begin
      rd_found = 1'b0;
      rd_sel   = rd_rr;
      for (int i = 0; i < 8; i++) begin
        logic [2:0] idx;
        idx = rd_rr + i[2:0];
        if (!rd_found && rd_elig[idx]) begin
          rd_found = 1'b1;
          rd_sel   = idx;
        end
      end
    end
  end

  assign m_arvalid = rd_found;
  assign m_arid    = {1'b0, rd_sel};
  assign m_araddr  = {s_araddr[rd_sel][31:4], 4'b0000};
  assign m_arlen   = {1'b0, s_arlen[rd_sel][7:1]};
  assign m_arsize  = 3'd4;   // 16 bytes/beat
  assign m_arburst = 2'b01;  // INCR

  always_comb begin
    s_arready = 8'b0;
    if (rd_found && m_arready) s_arready[rd_sel] = 1'b1;
  end

  wire [2:0] r_ch = m_rid[2:0];
  assign m_rready = !r_buf_valid[r_ch];

  always_comb begin
    for (int c = 0; c < 8; c++) begin
      s_rvalid[c] = r_buf_valid[c];
      if (rd_single[c]) begin
        s_rdata[c] = rd_odd[c] ? r_buf_data[c][127:64] : r_buf_data[c][63:0];
        s_rlast[c] = r_buf_last[c];
      end else begin
        s_rdata[c] = r_half[c] ? r_buf_data[c][127:64] : r_buf_data[c][63:0];
        s_rlast[c] = r_buf_last[c] && r_half[c];
      end
    end
  end

  // =========================================================================
  // Write Path: per-channel 128B (8x128b) staging buffer -> 128-bit bursts
  // =========================================================================
  // Supports up to 16x 64-bit beats per burst (awlen64 <= 15, i.e., 128B row of C).
  logic [7:0]        w_collecting;   // AW accepted, collecting 64-bit W beats
  logic [7:0]        w_ready_tx;     // Full burst collected, waiting for m_sram TX
  logic [7:0][31:0]  w_base_addr;
  logic [7:0][2:0]   w_len128;       // (awlen64+1)/2 - 1 (0..7)
  logic [7:0]        w_single64;     // awlen64 == 0
  logic [7:0]        w_odd64;        // awaddr[3] when awlen64 == 0
  logic [7:0][3:0]   w_in_cnt;       // 0..15 64-bit beats received

  // 8 channels x 8 entries x 128-bit = 64 x 128-bit (split lo/hi 64-bit for clean xsim & LUTRAM)
  logic [63:0]  w_mem_lo   [0:63];
  logic [63:0]  w_mem_hi   [0:63];
  logic [7:0]   w_strb_lo  [0:63];
  logic [7:0]   w_strb_hi  [0:63];

  // Upstream AW/W acceptance (no head-of-line blocking across channels)
  always_comb begin
    for (int c = 0; c < 8; c++) begin
      s_awready[c] = !w_collecting[c] && !w_ready_tx[c];
      s_wready[c]  = w_collecting[c];
    end
  end

  // Downstream 128-bit TX state machine
  typedef enum logic [1:0] { WTX_IDLE, WTX_AW, WTX_DATA } wtx_state_e;
  wtx_state_e wtx_state;
  logic [2:0] wtx_rr;
  logic [2:0] wtx_ch;
  logic [2:0] wtx_beat;
  logic       wtx_aw_done;

  logic       wtx_found;
  logic [2:0] wtx_sel;
  always_comb begin
    wtx_found = 1'b0;
    wtx_sel   = wtx_rr;
    for (int i = 0; i < 8; i++) begin
      logic [2:0] idx;
      idx = wtx_rr + i[2:0];
      if (!wtx_found && w_ready_tx[idx]) begin
        wtx_found = 1'b1;
        wtx_sel   = idx;
      end
    end
  end

  wire [5:0] wtx_rd_addr = {wtx_ch, wtx_beat};
  assign m_awvalid = (wtx_state == WTX_AW) || (wtx_state == WTX_DATA && !wtx_aw_done);
  assign m_awid    = {1'b0, wtx_ch};
  assign m_awaddr  = {w_base_addr[wtx_ch][31:4], 4'b0000};
  assign m_awlen   = {5'b0, w_len128[wtx_ch]};
  assign m_awsize  = 3'd4;   // 16 bytes/beat
  assign m_awburst = 2'b01;  // INCR

  assign m_wvalid  = (wtx_state == WTX_DATA);
  assign m_wdata   = {w_mem_hi[wtx_rd_addr], w_mem_lo[wtx_rd_addr]};
  assign m_wstrb   = {w_strb_hi[wtx_rd_addr], w_strb_lo[wtx_rd_addr]};
  assign m_wlast   = (wtx_beat == w_len128[wtx_ch]);

  assign m_bready  = 1'b1;
  assign b_fire_o  = m_bvalid && m_bready;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rd_busy      <= 8'b0;
      rd_single    <= 8'b0;
      rd_odd       <= 8'b0;
      r_buf_valid  <= 8'b0;
      r_buf_last   <= 8'b0;
      r_half       <= 8'b0;
      rd_rr        <= 3'd0;
      rd_lock      <= 1'b0;
      rd_sel_q     <= 3'd0;
      for (int c = 0; c < 8; c++) r_buf_data[c] <= 128'b0;

      w_collecting <= 8'b0;
      w_ready_tx   <= 8'b0;
      w_single64   <= 8'b0;
      w_odd64      <= 8'b0;
      for (int c = 0; c < 8; c++) begin
        w_base_addr[c] <= 32'b0;
        w_len128[c]    <= 3'b0;
        w_in_cnt[c]    <= 4'b0;
      end

      wtx_state    <= WTX_IDLE;
      wtx_rr       <= 3'd0;
      wtx_ch       <= 3'd0;
      wtx_beat     <= 3'd0;
      wtx_aw_done  <= 1'b0;
    end else begin
      // ---- Read AR accept ----
      if (rd_found && m_arready) begin
        rd_busy[rd_sel]   <= 1'b1;
        rd_single[rd_sel] <= (s_arlen[rd_sel] == 8'd0);
        rd_odd[rd_sel]    <= s_araddr[rd_sel][3];
        rd_rr             <= rd_sel + 3'd1;
        rd_lock           <= 1'b0;
      end else if (rd_found && !rd_lock) begin
        rd_lock  <= 1'b1;
        rd_sel_q <= rd_sel;
      end

      // ---- Read R accept from m_sram ----
      if (m_rvalid && m_rready) begin
        r_buf_valid[r_ch] <= 1'b1;
        r_buf_data[r_ch]  <= m_rdata;
        r_buf_last[r_ch]  <= m_rlast;
        r_half[r_ch]      <= 1'b0;
      end

      // ---- Read R drain to upstream channels ----
      for (int c = 0; c < 8; c++) begin
        if (s_rvalid[c] && s_rready[c]) begin
          if (rd_single[c] || r_half[c] == 1'b1) begin
            r_buf_valid[c] <= 1'b0;
            r_half[c]      <= 1'b0;
            if (s_rlast[c]) rd_busy[c] <= 1'b0;
          end else begin
            r_half[c] <= 1'b1;
          end
        end
      end

      // ---- Write AW/W collection per channel ----
      for (int c = 0; c < 8; c++) begin
        if (s_awvalid[c] && s_awready[c]) begin
          w_collecting[c] <= 1'b1;
          w_base_addr[c]  <= s_awaddr[c];
          w_single64[c]   <= (s_awlen[c] == 8'd0);
          w_odd64[c]      <= s_awaddr[c][3];
          w_len128[c]     <= s_awlen[c][3:1];
          w_in_cnt[c]     <= 4'd0;
        end
        if (s_wvalid[c] && s_wready[c]) begin
          if (w_single64[c]) begin
            if (w_odd64[c]) begin
              w_mem_hi [{c[2:0], w_in_cnt[c][3:1]}] <= s_wdata[c];
              w_strb_hi[{c[2:0], w_in_cnt[c][3:1]}] <= 8'hFF;
              w_mem_lo [{c[2:0], w_in_cnt[c][3:1]}] <= 64'b0;
              w_strb_lo[{c[2:0], w_in_cnt[c][3:1]}] <= 8'h00;
            end else begin
              w_mem_lo [{c[2:0], w_in_cnt[c][3:1]}] <= s_wdata[c];
              w_strb_lo[{c[2:0], w_in_cnt[c][3:1]}] <= 8'hFF;
              w_mem_hi [{c[2:0], w_in_cnt[c][3:1]}] <= 64'b0;
              w_strb_hi[{c[2:0], w_in_cnt[c][3:1]}] <= 8'h00;
            end
          end else if (w_in_cnt[c][0]) begin
            w_mem_hi [{c[2:0], w_in_cnt[c][3:1]}] <= s_wdata[c];
            w_strb_hi[{c[2:0], w_in_cnt[c][3:1]}] <= 8'hFF;
          end else begin
            w_mem_lo [{c[2:0], w_in_cnt[c][3:1]}] <= s_wdata[c];
            w_strb_lo[{c[2:0], w_in_cnt[c][3:1]}] <= 8'hFF;
          end
          w_in_cnt[c] <= w_in_cnt[c] + 4'd1;
          if (s_wlast[c]) begin
            w_collecting[c] <= 1'b0;
            w_ready_tx[c]   <= 1'b1;
          end
        end
      end

      // ---- Write TX FSM to m_sram ----
      case (wtx_state)
        WTX_IDLE: begin
          if (wtx_found) begin
            wtx_ch      <= wtx_sel;
            wtx_beat    <= 3'd0;
            wtx_aw_done <= 1'b0;
            wtx_rr      <= wtx_sel + 3'd1;
            wtx_state   <= WTX_DATA;
          end
        end
        WTX_AW: begin
          if (m_awvalid && m_awready) begin
            wtx_aw_done        <= 1'b1;
            w_ready_tx[wtx_ch] <= 1'b0;
            wtx_state          <= WTX_IDLE;
          end
        end
        WTX_DATA: begin
          if (m_awvalid && m_awready) begin
            wtx_aw_done <= 1'b1;
          end
          if (m_wvalid && m_wready) begin
            if (m_wlast) begin
              if (wtx_aw_done || (m_awvalid && m_awready)) begin
                w_ready_tx[wtx_ch] <= 1'b0;
                wtx_state          <= WTX_IDLE;
              end else begin
                wtx_state          <= WTX_AW;
              end
            end else begin
              wtx_beat <= wtx_beat + 3'd1;
            end
          end
        end
        default: wtx_state <= WTX_IDLE;
      endcase
    end
  end

endmodule


module fsa_wide_dma (
  input  logic             clk,
  input  logic             rst_n,

  // 8x AXI4FSA 64-bit DMA slave ports
  input  logic [7:0]       f_arvalid,
  output logic [7:0]       f_arready,
  input  logic [7:0][31:0] f_araddr,
  input  logic [7:0][7:0]  f_arlen,
  output logic [7:0]       f_rvalid,
  input  logic [7:0]       f_rready,
  output logic [7:0][63:0] f_rdata,
  output logic [7:0]       f_rlast,

  input  logic [7:0]       f_awvalid,
  output logic [7:0]       f_awready,
  input  logic [7:0][31:0] f_awaddr,
  input  logic [7:0][7:0]  f_awlen,
  input  logic [7:0]       f_wvalid,
  output logic [7:0]       f_wready,
  input  logic [7:0][63:0] f_wdata,
  input  logic [7:0]       f_wlast,

  // IRQ gating + write-pending status
  input  logic             f_irq_i,
  output logic             f_irq_o,
  output logic             wr_busy_o,

  // 4x 64-bit AXI4 Master ports -> ddr4_smc (S01_AXI .. S04_AXI)
  output logic [3:0]       m_ddr_awvalid,
  input  logic [3:0]       m_ddr_awready,
  output logic [3:0][3:0]  m_ddr_awid,
  output logic [3:0][31:0] m_ddr_awaddr,
  output logic [3:0][7:0]  m_ddr_awlen,
  output logic [3:0][2:0]  m_ddr_awsize,
  output logic [3:0][1:0]  m_ddr_awburst,
  output logic [3:0]       m_ddr_wvalid,
  input  logic [3:0]       m_ddr_wready,
  output logic [3:0][63:0] m_ddr_wdata,
  output logic [3:0][7:0]  m_ddr_wstrb,
  output logic [3:0]       m_ddr_wlast,
  input  logic [3:0]       m_ddr_bvalid,
  output logic [3:0]       m_ddr_bready,
  input  logic [3:0][3:0]  m_ddr_bid,
  input  logic [3:0][1:0]  m_ddr_bresp,

  output logic [3:0]       m_ddr_arvalid,
  input  logic [3:0]       m_ddr_arready,
  output logic [3:0][3:0]  m_ddr_arid,
  output logic [3:0][31:0] m_ddr_araddr,
  output logic [3:0][7:0]  m_ddr_arlen,
  output logic [3:0][2:0]  m_ddr_arsize,
  output logic [3:0][1:0]  m_ddr_arburst,
  input  logic [3:0]       m_ddr_rvalid,
  output logic [3:0]       m_ddr_rready,
  input  logic [3:0][3:0]  m_ddr_rid,
  input  logic [3:0][63:0] m_ddr_rdata,
  input  logic [3:0][1:0]  m_ddr_rresp,
  input  logic [3:0]       m_ddr_rlast,

  // 1x 128-bit AXI4 Master port -> LPUXbar `fsa_sram`
  output logic             m_sram_awvalid,
  input  logic             m_sram_awready,
  output logic [3:0]       m_sram_awid,
  output logic [31:0]      m_sram_awaddr,
  output logic [7:0]       m_sram_awlen,
  output logic [2:0]       m_sram_awsize,
  output logic [1:0]       m_sram_awburst,
  output logic             m_sram_wvalid,
  input  logic             m_sram_wready,
  output logic [127:0]     m_sram_wdata,
  output logic [15:0]      m_sram_wstrb,
  output logic             m_sram_wlast,
  input  logic             m_sram_bvalid,
  output logic             m_sram_bready,
  input  logic [3:0]       m_sram_bid,
  input  logic [1:0]       m_sram_bresp,

  output logic             m_sram_arvalid,
  input  logic             m_sram_arready,
  output logic [3:0]       m_sram_arid,
  output logic [31:0]      m_sram_araddr,
  output logic [7:0]       m_sram_arlen,
  output logic [2:0]       m_sram_arsize,
  output logic [1:0]       m_sram_arburst,
  input  logic             m_sram_rvalid,
  output logic             m_sram_rready,
  input  logic [3:0]       m_sram_rid,
  input  logic [127:0]     m_sram_rdata,
  input  logic [1:0]       m_sram_rresp,
  input  logic             m_sram_rlast
);

  // Internal demuxed 64-bit wires (8 DDR4 channels, 8 SRAM channels)
  logic [7:0]       d_arvalid, d_arready, d_rvalid, d_rready, d_rlast;
  logic [7:0][31:0] d_araddr;
  logic [7:0][7:0]  d_arlen;
  logic [7:0][63:0] d_rdata;
  logic [7:0]       d_awvalid, d_awready, d_wvalid, d_wready, d_wlast;
  logic [7:0][31:0] d_awaddr;
  logic [7:0][7:0]  d_awlen;
  logic [7:0][63:0] d_wdata;

  logic [7:0]       s_arvalid, s_arready, s_rvalid, s_rready, s_rlast;
  logic [7:0][31:0] s_araddr;
  logic [7:0][7:0]  s_arlen;
  logic [7:0][63:0] s_rdata;
  logic [7:0]       s_awvalid, s_awready, s_wvalid, s_wready, s_wlast;
  logic [7:0][31:0] s_awaddr;
  logic [7:0][7:0]  s_awlen;
  logic [7:0][63:0] s_wdata;

  // Khối 1: 8x fsa_ch_demux64
  genvar c;
  generate
    for (c = 0; c < 8; c++) begin : gen_demux
      fsa_ch_demux64 u_demux (
        .clk          (clk),
        .rst_n        (rst_n),
        .f_arvalid    (f_arvalid[c]),
        .f_arready    (f_arready[c]),
        .f_araddr     (f_araddr[c]),
        .f_arlen      (f_arlen[c]),
        .f_rvalid     (f_rvalid[c]),
        .f_rready     (f_rready[c]),
        .f_rdata      (f_rdata[c]),
        .f_rlast      (f_rlast[c]),
        .f_awvalid    (f_awvalid[c]),
        .f_awready    (f_awready[c]),
        .f_awaddr     (f_awaddr[c]),
        .f_awlen      (f_awlen[c]),
        .f_wvalid     (f_wvalid[c]),
        .f_wready     (f_wready[c]),
        .f_wdata      (f_wdata[c]),
        .f_wlast      (f_wlast[c]),
        .ddr_arvalid  (d_arvalid[c]),
        .ddr_arready  (d_arready[c]),
        .ddr_araddr   (d_araddr[c]),
        .ddr_arlen    (d_arlen[c]),
        .ddr_rvalid   (d_rvalid[c]),
        .ddr_rready   (d_rready[c]),
        .ddr_rdata    (d_rdata[c]),
        .ddr_rlast    (d_rlast[c]),
        .ddr_awvalid  (d_awvalid[c]),
        .ddr_awready  (d_awready[c]),
        .ddr_awaddr   (d_awaddr[c]),
        .ddr_awlen    (d_awlen[c]),
        .ddr_wvalid   (d_wvalid[c]),
        .ddr_wready   (d_wready[c]),
        .ddr_wdata    (d_wdata[c]),
        .ddr_wlast    (d_wlast[c]),
        .sram_arvalid (s_arvalid[c]),
        .sram_arready (s_arready[c]),
        .sram_araddr  (s_araddr[c]),
        .sram_arlen   (s_arlen[c]),
        .sram_rvalid  (s_rvalid[c]),
        .sram_rready  (s_rready[c]),
        .sram_rdata   (s_rdata[c]),
        .sram_rlast   (s_rlast[c]),
        .sram_awvalid (s_awvalid[c]),
        .sram_awready (s_awready[c]),
        .sram_awaddr  (s_awaddr[c]),
        .sram_awlen   (s_awlen[c]),
        .sram_wvalid  (s_wvalid[c]),
        .sram_wready  (s_wready[c]),
        .sram_wdata   (s_wdata[c]),
        .sram_wlast   (s_wlast[c])
      );
    end
  endgenerate

  // Khối 2: 4x fsa_mux2to1_64 -> DDR4
  logic [3:0] ddr_b_fire;
  genvar p;
  generate
    for (p = 0; p < 4; p++) begin : gen_ddr_mux
      fsa_mux2to1_64 u_mux (
        .clk       (clk),
        .rst_n     (rst_n),
        .s_arvalid (d_arvalid[2*p +: 2]),
        .s_arready (d_arready[2*p +: 2]),
        .s_araddr  (d_araddr [2*p +: 2]),
        .s_arlen   (d_arlen  [2*p +: 2]),
        .s_rvalid  (d_rvalid [2*p +: 2]),
        .s_rready  (d_rready [2*p +: 2]),
        .s_rdata   (d_rdata  [2*p +: 2]),
        .s_rlast   (d_rlast  [2*p +: 2]),
        .s_awvalid (d_awvalid[2*p +: 2]),
        .s_awready (d_awready[2*p +: 2]),
        .s_awaddr  (d_awaddr [2*p +: 2]),
        .s_awlen   (d_awlen  [2*p +: 2]),
        .s_wvalid  (d_wvalid [2*p +: 2]),
        .s_wready  (d_wready [2*p +: 2]),
        .s_wdata   (d_wdata  [2*p +: 2]),
        .s_wlast   (d_wlast  [2*p +: 2]),
        .m_awvalid (m_ddr_awvalid[p]),
        .m_awready (m_ddr_awready[p]),
        .m_awid    (m_ddr_awid[p]),
        .m_awaddr  (m_ddr_awaddr[p]),
        .m_awlen   (m_ddr_awlen[p]),
        .m_awsize  (m_ddr_awsize[p]),
        .m_awburst (m_ddr_awburst[p]),
        .m_wvalid  (m_ddr_wvalid[p]),
        .m_wready  (m_ddr_wready[p]),
        .m_wdata   (m_ddr_wdata[p]),
        .m_wstrb   (m_ddr_wstrb[p]),
        .m_wlast   (m_ddr_wlast[p]),
        .m_bvalid  (m_ddr_bvalid[p]),
        .m_bready  (m_ddr_bready[p]),
        .m_bid     (m_ddr_bid[p]),
        .m_bresp   (m_ddr_bresp[p]),
        .m_arvalid (m_ddr_arvalid[p]),
        .m_arready (m_ddr_arready[p]),
        .m_arid    (m_ddr_arid[p]),
        .m_araddr  (m_ddr_araddr[p]),
        .m_arlen   (m_ddr_arlen[p]),
        .m_arsize  (m_ddr_arsize[p]),
        .m_arburst (m_ddr_arburst[p]),
        .m_rvalid  (m_ddr_rvalid[p]),
        .m_rready  (m_ddr_rready[p]),
        .m_rid     (m_ddr_rid[p]),
        .m_rdata   (m_ddr_rdata[p]),
        .m_rresp   (m_ddr_rresp[p]),
        .m_rlast   (m_ddr_rlast[p]),
        .b_fire_o  (ddr_b_fire[p])
      );
    end
  endgenerate

  // Khối 3: 1x fsa_sram_bridge_8x64_to_128 -> SRAM
  logic sram_b_fire;
  fsa_sram_bridge_8x64_to_128 u_sram_bridge (
    .clk       (clk),
    .rst_n     (rst_n),
    .s_arvalid (s_arvalid),
    .s_arready (s_arready),
    .s_araddr  (s_araddr),
    .s_arlen   (s_arlen),
    .s_rvalid  (s_rvalid),
    .s_rready  (s_rready),
    .s_rdata   (s_rdata),
    .s_rlast   (s_rlast),
    .s_awvalid (s_awvalid),
    .s_awready (s_awready),
    .s_awaddr  (s_awaddr),
    .s_awlen   (s_awlen),
    .s_wvalid  (s_wvalid),
    .s_wready  (s_wready),
    .s_wdata   (s_wdata),
    .s_wlast   (s_wlast),
    .m_awvalid (m_sram_awvalid),
    .m_awready (m_sram_awready),
    .m_awid    (m_sram_awid),
    .m_awaddr  (m_sram_awaddr),
    .m_awlen   (m_sram_awlen),
    .m_awsize  (m_sram_awsize),
    .m_awburst (m_sram_awburst),
    .m_wvalid  (m_sram_wvalid),
    .m_wready  (m_sram_wready),
    .m_wdata   (m_sram_wdata),
    .m_wstrb   (m_sram_wstrb),
    .m_wlast   (m_sram_wlast),
    .m_bvalid  (m_sram_bvalid),
    .m_bready  (m_sram_bready),
    .m_bid     (m_sram_bid),
    .m_bresp   (m_sram_bresp),
    .m_arvalid (m_sram_arvalid),
    .m_arready (m_sram_arready),
    .m_arid    (m_sram_arid),
    .m_araddr  (m_sram_araddr),
    .m_arlen   (m_sram_arlen),
    .m_arsize  (m_sram_arsize),
    .m_arburst (m_sram_arburst),
    .m_rvalid  (m_sram_rvalid),
    .m_rready  (m_sram_rready),
    .m_rid     (m_sram_rid),
    .m_rdata   (m_sram_rdata),
    .m_rresp   (m_sram_rresp),
    .m_rlast   (m_sram_rlast),
    .b_fire_o  (sram_b_fire)
  );

  // Khối 4: wr_pending_tracker (global AW - B across DDR4 + SRAM)
  logic [7:0] wr_pending;
  logic [3:0] aw_cnt, b_cnt;

  always_comb begin
    aw_cnt = 4'd0;
    for (int i = 0; i < 8; i++) begin
      if (f_awvalid[i] && f_awready[i]) aw_cnt = aw_cnt + 4'd1;
    end
    b_cnt = {3'b0, sram_b_fire};
    for (int i = 0; i < 4; i++) begin
      if (ddr_b_fire[i]) b_cnt = b_cnt + 4'd1;
    end
  end

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      wr_pending <= 8'd0;
    end else begin
      wr_pending <= wr_pending + {4'b0, aw_cnt} - {4'b0, b_cnt};
    end
  end

  assign wr_busy_o = (wr_pending != 8'd0);
  assign f_irq_o   = f_irq_i && (wr_pending == 8'd0);

endmodule
