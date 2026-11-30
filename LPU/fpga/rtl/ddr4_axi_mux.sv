// ddr4_axi_mux.sv
//
// R6.2b — 2:1 AXI4 READ mux onto the single ddr4_npu_axi port.
//
// Lets the weight_stream_engine (R6) share the MIG ddr4_smc slave port with the existing
// tlul128_to_axi4_256bit_bridge WITHOUT adding a 2nd SmartConnect SI (BD change).
//
//   M0 = bridge  (full AW/W/B/AR/R)        ┐
//                                          ├── mux ──> S (to ddr4_smc S00_AXI)
//   M1 = streamer (AR/R only, read-only)   ┘
//
// Design:
//   - WRITE channels (AW/W/B) ALWAYS pass through from the bridge (M0). The streamer never
//     writes DDR4, and AXI read/write channels are independent, so writes need no muxing.
//   - READ channels (AR/R) are muxed by `sel` (1 = streamer owns reads, 0 = bridge).
//   - Safe handoff: `sel` only changes when no read is outstanding (rd_inflight == 0), so a
//     switch never misroutes an in-flight R. In the GPT-2 flow the CPU serializes (programs the
//     streamer, then waits) so the bridge is idle at handoff anyway; this just guarantees it.
//
// v70-safety: single reader at a time; outstanding-gated switch => no R misrouting/deadlock.

module ddr4_axi_mux #(
    parameter int AXI_ADDR_W = 32,
    parameter int AXI_DATA_W = 256,
    parameter int AXI_ID_W   = 4
) (
    input  logic clk,
    input  logic rst,

    // Read-owner request: 1 = streamer wants the read channels (held while busy).
    input  logic                      sel_stream,

    // ── M0: bridge (full AXI) ────────────────────────────────────────────────
    input  logic [AXI_ID_W-1:0]       m0_awid,
    input  logic [AXI_ADDR_W-1:0]     m0_awaddr,
    input  logic [7:0]                m0_awlen,
    input  logic [2:0]                m0_awsize,
    input  logic [1:0]                m0_awburst,
    input  logic                      m0_awvalid,
    output logic                      m0_awready,
    input  logic [AXI_DATA_W-1:0]     m0_wdata,
    input  logic [(AXI_DATA_W/8)-1:0] m0_wstrb,
    input  logic                      m0_wlast,
    input  logic                      m0_wvalid,
    output logic                      m0_wready,
    output logic [AXI_ID_W-1:0]       m0_bid,
    output logic [1:0]                m0_bresp,
    output logic                      m0_bvalid,
    input  logic                      m0_bready,
    input  logic [AXI_ID_W-1:0]       m0_arid,
    input  logic [AXI_ADDR_W-1:0]     m0_araddr,
    input  logic [7:0]                m0_arlen,
    input  logic [2:0]                m0_arsize,
    input  logic [1:0]                m0_arburst,
    input  logic                      m0_arvalid,
    output logic                      m0_arready,
    output logic [AXI_ID_W-1:0]       m0_rid,
    output logic [AXI_DATA_W-1:0]     m0_rdata,
    output logic [1:0]                m0_rresp,
    output logic                      m0_rlast,
    output logic                      m0_rvalid,
    input  logic                      m0_rready,

    // ── M1: streamer (read-only) ─────────────────────────────────────────────
    input  logic [AXI_ID_W-1:0]       m1_arid,
    input  logic [AXI_ADDR_W-1:0]     m1_araddr,
    input  logic [7:0]                m1_arlen,
    input  logic [2:0]                m1_arsize,
    input  logic [1:0]                m1_arburst,
    input  logic                      m1_arvalid,
    output logic                      m1_arready,
    output logic [AXI_DATA_W-1:0]     m1_rdata,
    output logic [1:0]                m1_rresp,
    output logic                      m1_rlast,
    output logic                      m1_rvalid,
    input  logic                      m1_rready,

    // ── S: to ddr4_smc S00_AXI ───────────────────────────────────────────────
    output logic [AXI_ID_W-1:0]       s_awid,
    output logic [AXI_ADDR_W-1:0]     s_awaddr,
    output logic [7:0]                s_awlen,
    output logic [2:0]                s_awsize,
    output logic [1:0]                s_awburst,
    output logic                      s_awvalid,
    input  logic                      s_awready,
    output logic [AXI_DATA_W-1:0]     s_wdata,
    output logic [(AXI_DATA_W/8)-1:0] s_wstrb,
    output logic                      s_wlast,
    output logic                      s_wvalid,
    input  logic                      s_wready,
    input  logic [AXI_ID_W-1:0]       s_bid,
    input  logic [1:0]                s_bresp,
    input  logic                      s_bvalid,
    output logic                      s_bready,
    output logic [AXI_ID_W-1:0]       s_arid,
    output logic [AXI_ADDR_W-1:0]     s_araddr,
    output logic [7:0]                s_arlen,
    output logic [2:0]                s_arsize,
    output logic [1:0]                s_arburst,
    output logic                      s_arvalid,
    input  logic                      s_arready,
    input  logic [AXI_ID_W-1:0]       s_rid,
    input  logic [AXI_DATA_W-1:0]     s_rdata,
    input  logic [1:0]                s_rresp,
    input  logic                      s_rlast,
    input  logic                      s_rvalid,
    output logic                      s_rready
);

  // ── Outstanding-read tracker + safe sel handoff ─────────────────────────────
  // sel only changes when no read is in flight, so an in-flight R never misroutes.
  logic        sel_q;            // 0 = bridge owns reads, 1 = streamer
  logic [7:0]  rd_inflight_q;    // AR accepted, R-last pending
  wire s_ar_fire = s_arvalid && s_arready;
  wire s_r_last  = s_rvalid  && s_rready && s_rlast;

  always_ff @(posedge clk) begin
    if (rst) begin
      sel_q         <= 1'b0;
      rd_inflight_q <= 8'd0;
    end else begin
      rd_inflight_q <= rd_inflight_q + (s_ar_fire ? 8'd1 : 8'd0)
                                     - (s_r_last  ? 8'd1 : 8'd0);
      if (rd_inflight_q == 8'd0 && !s_ar_fire) begin
        sel_q <= sel_stream;       // switch owner only when idle
      end
    end
  end

  // ── WRITE channels: always bridge (M0) <-> S ────────────────────────────────
  assign s_awid    = m0_awid;
  assign s_awaddr  = m0_awaddr;
  assign s_awlen   = m0_awlen;
  assign s_awsize  = m0_awsize;
  assign s_awburst = m0_awburst;
  assign s_awvalid = m0_awvalid;
  assign m0_awready = s_awready;
  assign s_wdata   = m0_wdata;
  assign s_wstrb   = m0_wstrb;
  assign s_wlast   = m0_wlast;
  assign s_wvalid  = m0_wvalid;
  assign m0_wready = s_wready;
  assign m0_bid    = s_bid;
  assign m0_bresp  = s_bresp;
  assign m0_bvalid = s_bvalid;
  assign s_bready  = m0_bready;

  // ── READ AR channel: mux by sel_q ───────────────────────────────────────────
  assign s_arid    = sel_q ? m1_arid    : m0_arid;
  assign s_araddr  = sel_q ? m1_araddr  : m0_araddr;
  assign s_arlen   = sel_q ? m1_arlen   : m0_arlen;
  assign s_arsize  = sel_q ? m1_arsize  : m0_arsize;
  assign s_arburst = sel_q ? m1_arburst : m0_arburst;
  assign s_arvalid = sel_q ? m1_arvalid : m0_arvalid;
  assign m0_arready = sel_q ? 1'b0 : s_arready;
  assign m1_arready = sel_q ? s_arready : 1'b0;

  // ── READ R channel: route to the current owner ──────────────────────────────
  assign m0_rid    = s_rid;
  assign m0_rdata  = s_rdata;
  assign m0_rresp  = s_rresp;
  assign m0_rlast  = s_rlast;
  assign m0_rvalid = sel_q ? 1'b0 : s_rvalid;
  assign m1_rdata  = s_rdata;
  assign m1_rresp  = s_rresp;
  assign m1_rlast  = s_rlast;
  assign m1_rvalid = sel_q ? s_rvalid : 1'b0;
  assign s_rready  = sel_q ? m1_rready : m0_rready;

endmodule
