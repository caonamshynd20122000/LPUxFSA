`timescale 1ns/1ps
// =============================================================================
// axi4_arb2_128.sv -- [Beta] - Hephaestus (v108_beta_hephaestus)
//
// Two-master / one-slave 128-bit AXI4 arbiter for i_chisel_subsystem.io_fsa_sram_axi_*
//   Master 0 (m0): i_fsa_wide_dma     (HIGH PRIORITY -- protects 35.43 cyc/K-tile FSA DMA)
//   Master 1 (m1): i_fsa_epilogue     (bounded bursts ARLEN/AWLEN <= 7 -> <= 8 beats)
//
// Safety properties (inherited from axi4_arb2.sv):
//   - Whole-port ownership changes ONLY on clean transaction boundaries
//     (wr_out == 0 && rd_out == 0 && !owner_w_v && !aw_hs && !ar_hs), so no ID
//     remapping is required and responses route strictly by `owner`.
//   - Never blocks AW/AR while the owner is presenting W (`~owner_w_v`), keeping
//     fsa_wide_dma's simultaneous AW+W (`WTX_DATA`) 100% deadlock-free.
//   - Priority + anti-starvation:
//       * When owner == 1 (epilogue) and m0 requests: immediately hold off new m1
//         AW/AR so m1 finishes its <=8-beat burst and hands back to m0 promptly.
//       * When owner == 0 (wide_dma) and m1 requests: m0 keeps priority for up to
//         M0_BURST_QUOTA consecutive transactions, then yields 1 turn so m1 never starves
//         during continuous M=32 FSA DMA transfers.
// =============================================================================

module axi4_arb2_128 #(
  parameter int ADDR_W         = 32,
  parameter int DATA_W         = 128,
  parameter int STRB_W         = DATA_W / 8,
  parameter int ID_W           = 4,
  parameter int M0_BURST_QUOTA = 8
) (
  input  logic              clk_i,
  input  logic              rst_ni,

  // ---------------- Master 0 (High Priority: i_fsa_wide_dma) ----------------
  input  logic              m0_awvalid,
  output logic              m0_awready,
  input  logic [ADDR_W-1:0] m0_awaddr,
  input  logic [ID_W-1:0]   m0_awid,
  input  logic [7:0]        m0_awlen,
  input  logic [2:0]        m0_awsize,
  input  logic [1:0]        m0_awburst,
  input  logic              m0_wvalid,
  output logic              m0_wready,
  input  logic [DATA_W-1:0] m0_wdata,
  input  logic [STRB_W-1:0] m0_wstrb,
  input  logic              m0_wlast,
  output logic              m0_bvalid,
  input  logic              m0_bready,
  output logic [ID_W-1:0]   m0_bid,
  output logic [1:0]        m0_bresp,
  input  logic              m0_arvalid,
  output logic              m0_arready,
  input  logic [ADDR_W-1:0] m0_araddr,
  input  logic [ID_W-1:0]   m0_arid,
  input  logic [7:0]        m0_arlen,
  input  logic [2:0]        m0_arsize,
  input  logic [1:0]        m0_arburst,
  output logic              m0_rvalid,
  input  logic              m0_rready,
  output logic [DATA_W-1:0] m0_rdata,
  output logic [ID_W-1:0]   m0_rid,
  output logic [1:0]        m0_rresp,
  output logic              m0_rlast,

  // ---------------- Master 1 (Epilogue Engine: burst <= 8 beats) ------------
  input  logic              m1_awvalid,
  output logic              m1_awready,
  input  logic [ADDR_W-1:0] m1_awaddr,
  input  logic [ID_W-1:0]   m1_awid,
  input  logic [7:0]        m1_awlen,
  input  logic [2:0]        m1_awsize,
  input  logic [1:0]        m1_awburst,
  input  logic              m1_wvalid,
  output logic              m1_wready,
  input  logic [DATA_W-1:0] m1_wdata,
  input  logic [STRB_W-1:0] m1_wstrb,
  input  logic              m1_wlast,
  output logic              m1_bvalid,
  input  logic              m1_bready,
  output logic [ID_W-1:0]   m1_bid,
  output logic [1:0]        m1_bresp,
  input  logic              m1_arvalid,
  output logic              m1_arready,
  input  logic [ADDR_W-1:0] m1_araddr,
  input  logic [ID_W-1:0]   m1_arid,
  input  logic [7:0]        m1_arlen,
  input  logic [2:0]        m1_arsize,
  input  logic [1:0]        m1_arburst,
  output logic              m1_rvalid,
  input  logic              m1_rready,
  output logic [DATA_W-1:0] m1_rdata,
  output logic [ID_W-1:0]   m1_rid,
  output logic [1:0]        m1_rresp,
  output logic              m1_rlast,

  // ---------------- Slave Side (io_fsa_sram_axi_*) --------------------------
  output logic              s_awvalid,
  input  logic              s_awready,
  output logic [ADDR_W-1:0] s_awaddr,
  output logic [ID_W-1:0]   s_awid,
  output logic [7:0]        s_awlen,
  output logic [2:0]        s_awsize,
  output logic [1:0]        s_awburst,
  output logic              s_wvalid,
  input  logic              s_wready,
  output logic [DATA_W-1:0] s_wdata,
  output logic [STRB_W-1:0] s_wstrb,
  output logic              s_wlast,
  input  logic              s_bvalid,
  output logic              s_bready,
  input  logic [ID_W-1:0]   s_bid,
  input  logic [1:0]        s_bresp,
  output logic              s_arvalid,
  input  logic              s_arready,
  output logic [ADDR_W-1:0] s_araddr,
  output logic [ID_W-1:0]   s_arid,
  output logic [7:0]        s_arlen,
  output logic [2:0]        s_arsize,
  output logic [1:0]        s_arburst,
  input  logic              s_rvalid,
  output logic              s_rready,
  input  logic [DATA_W-1:0] s_rdata,
  input  logic [ID_W-1:0]   s_rid,
  input  logic [1:0]        s_rresp,
  input  logic              s_rlast
);

  logic       owner_q;          // 0 = m0 (wide_dma), 1 = m1 (epilogue)
  logic       fresh_q;          // guarantees new owner issues at least 1 tx before yielding
  logic [7:0] wr_out_q;         // outstanding AW without B
  logic [7:0] rd_out_q;         // outstanding AR without RLAST
  logic [3:0] m0_streak_q;      // consecutive m0 txs accepted while m1 is waiting

  wire m0_req     = m0_awvalid | m0_wvalid | m0_arvalid;
  wire m1_req     = m1_awvalid | m1_wvalid | m1_arvalid;
  wire other_req  = owner_q ? m0_req : m1_req;
  wire owner_w_v  = owner_q ? m1_wvalid  : m0_wvalid;
  wire owner_aw_v = owner_q ? m1_awvalid : m0_awvalid;
  wire owner_ar_v = owner_q ? m1_arvalid : m0_arvalid;
  wire owner_idle = (wr_out_q == 8'd0) && (rd_out_q == 8'd0) && !owner_w_v;

  // Priority hold-off:
  //   - If m1 owns the port and m0 requests: hold off new m1 AW/AR immediately (after fresh_q clears).
  //   - If m0 owns the port and m1 requests: only hold off m0 after M0_BURST_QUOTA consecutive txs
  //     (when m0 is idle, owner_idle triggers immediate handover to m1 with zero hold-off!).
  wire m0_quota_hit = (m0_streak_q >= M0_BURST_QUOTA[3:0]);
  wire yield_req    = owner_q ? m0_req : (m1_req && m0_quota_hit);
  wire blk          = yield_req & ~owner_w_v & ~fresh_q;

  // ---- Request MUX ----
  assign s_awvalid  = (owner_q ? m1_awvalid : m0_awvalid) & ~blk;
  assign s_awaddr   = owner_q ? m1_awaddr   : m0_awaddr;
  assign s_awid     = owner_q ? m1_awid     : m0_awid;
  assign s_awlen    = owner_q ? m1_awlen    : m0_awlen;
  assign s_awsize   = owner_q ? m1_awsize   : m0_awsize;
  assign s_awburst  = owner_q ? m1_awburst  : m0_awburst;
  assign m0_awready = s_awready & ~owner_q & ~blk;
  assign m1_awready = s_awready &  owner_q & ~blk;

  assign s_wvalid   = owner_q ? m1_wvalid : m0_wvalid;
  assign s_wdata    = owner_q ? m1_wdata  : m0_wdata;
  assign s_wstrb    = owner_q ? m1_wstrb  : m0_wstrb;
  assign s_wlast    = owner_q ? m1_wlast  : m0_wlast;
  assign m0_wready  = s_wready & ~owner_q;
  assign m1_wready  = s_wready &  owner_q;

  assign s_arvalid  = (owner_q ? m1_arvalid : m0_arvalid) & ~blk;
  assign s_araddr   = owner_q ? m1_araddr   : m0_araddr;
  assign s_arid     = owner_q ? m1_arid     : m0_arid;
  assign s_arlen    = owner_q ? m1_arlen    : m0_arlen;
  assign s_arsize   = owner_q ? m1_arsize   : m0_arsize;
  assign s_arburst  = owner_q ? m1_arburst  : m0_arburst;
  assign m0_arready = s_arready & ~owner_q & ~blk;
  assign m1_arready = s_arready &  owner_q & ~blk;

  // ---- Response Routing ----
  assign m0_bvalid = s_bvalid & ~owner_q;
  assign m1_bvalid = s_bvalid &  owner_q;
  assign m0_bid    = s_bid;
  assign m1_bid    = s_bid;
  assign m0_bresp  = s_bresp;
  assign m1_bresp  = s_bresp;
  assign s_bready  = owner_q ? m1_bready : m0_bready;

  assign m0_rvalid = s_rvalid & ~owner_q;
  assign m1_rvalid = s_rvalid &  owner_q;
  assign m0_rdata  = s_rdata;
  assign m1_rdata  = s_rdata;
  assign m0_rid    = s_rid;
  assign m1_rid    = s_rid;
  assign m0_rresp  = s_rresp;
  assign m1_rresp  = s_rresp;
  assign m0_rlast  = s_rlast;
  assign m1_rlast  = s_rlast;
  assign s_rready  = owner_q ? m1_rready : m0_rready;

  // ---- Ownership & Outstanding Tracking ----
  wire aw_hs = s_awvalid && s_awready;
  wire b_hs  = s_bvalid  && s_bready;
  wire ar_hs = s_arvalid && s_arready;
  wire r_hs  = s_rvalid  && s_rready && s_rlast;

  wire handover_to_other = owner_idle && other_req && !aw_hs && !ar_hs &&
                           !(fresh_q && (owner_aw_v || owner_ar_v)) &&
                           (owner_q || !m0_req || m0_quota_hit);

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      owner_q     <= 1'b0;
      fresh_q     <= 1'b0;
      wr_out_q    <= 8'd0;
      rd_out_q    <= 8'd0;
      m0_streak_q <= 4'd0;
    end else begin
      wr_out_q <= wr_out_q + {7'b0, aw_hs} - {7'b0, b_hs};
      rd_out_q <= rd_out_q + {7'b0, ar_hs} - {7'b0, r_hs};

      if (handover_to_other) begin
        owner_q     <= ~owner_q;
        fresh_q     <= 1'b1;
        m0_streak_q <= 4'd0;
      end else if (aw_hs || ar_hs) begin
        fresh_q <= 1'b0;
        if (!owner_q && m1_req) begin
          if (m0_streak_q != 4'hF) m0_streak_q <= m0_streak_q + 4'd1;
        end else if (!owner_q && !m1_req) begin
          m0_streak_q <= 4'd0;
        end
      end else if (!owner_q && !m1_req) begin
        m0_streak_q <= 4'd0;
      end
    end
  end

endmodule
