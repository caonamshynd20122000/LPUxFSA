// Top-level module for system-level E2E testing of the Systolic Array
// with TLUL-to-AXI4 bridges.

`ifndef SYSTOLIC_SYSTEM_TOP_SV
`define SYSTOLIC_SYSTEM_TOP_SV

/* verilator lint_off PINMISSING */

module systolic_system_top #(
  parameter int AXI_ADDR_W = 32,
  parameter int AXI_DATA_W = 32,
  parameter int AXI_ID_W   = 8,
  parameter int TL_AIW     = 8,
  parameter int TL_SZW     = 2,
  parameter int TL_DBW     = 4
) (
  input  logic clk,
  input  logic rst_n,

  // TLUL primary port (CTRL/STATUS/INPUT_BUF/OUTPUT_BUF)
  input  logic              tl_s_a_valid,
  output logic              tl_s_a_ready,
  input  logic [2:0]        tl_s_a_opcode,
  input  logic [TL_SZW-1:0] tl_s_a_size,
  input  logic [TL_AIW-1:0] tl_s_a_source,
  input  logic [31:0]       tl_s_a_address,
  input  logic [TL_DBW-1:0] tl_s_a_mask,
  input  logic [31:0]       tl_s_a_data,
  output logic              tl_s_d_valid,
  input  logic              tl_s_d_ready,
  output logic [2:0]        tl_s_d_opcode,
  output logic [TL_SZW-1:0] tl_s_d_size,
  output logic [TL_AIW-1:0] tl_s_d_source,
  output logic [31:0]       tl_s_d_data,

  // TLUL Weight SRAM port (ws_axi)
  input  logic              tl_ws_a_valid,
  output logic              tl_ws_a_ready,
  input  logic [2:0]        tl_ws_a_opcode,
  input  logic [TL_SZW-1:0] tl_ws_a_size,
  input  logic [TL_AIW-1:0] tl_ws_a_source,
  input  logic [31:0]       tl_ws_a_address,
  input  logic [TL_DBW-1:0] tl_ws_a_mask,
  input  logic [31:0]       tl_ws_a_data,
  output logic              tl_ws_d_valid,
  input  logic              tl_ws_d_ready,
  output logic [TL_SZW-1:0] tl_ws_d_size,
  output logic [TL_AIW-1:0] tl_ws_d_source,
  output logic [31:0]       tl_ws_d_data,

  // TLUL Ifmap SRAM port (if_axi)
  input  logic              tl_if_a_valid,
  output logic              tl_if_a_ready,
  input  logic [2:0]        tl_if_a_opcode,
  input  logic [TL_SZW-1:0] tl_if_a_size,
  input  logic [TL_AIW-1:0] tl_if_a_source,
  input  logic [31:0]       tl_if_a_address,
  input  logic [TL_DBW-1:0] tl_if_a_mask,
  input  logic [31:0]       tl_if_a_data,
  output logic              tl_if_d_valid,
  input  logic              tl_if_d_ready,
  output logic [TL_SZW-1:0] tl_if_d_size,
  output logic [TL_AIW-1:0] tl_if_d_source,
  output logic [31:0]       tl_if_d_data,

  // TLUL Output SRAM port (os_axi)
  input  logic              tl_os_a_valid,
  output logic              tl_os_a_ready,
  input  logic [2:0]        tl_os_a_opcode,
  input  logic [TL_SZW-1:0] tl_os_a_size,
  input  logic [TL_AIW-1:0] tl_os_a_source,
  input  logic [31:0]       tl_os_a_address,
  output logic              tl_os_d_valid,
  input  logic              tl_os_d_ready,
  output logic [TL_SZW-1:0] tl_os_d_size,
  output logic [TL_AIW-1:0] tl_os_d_source,
  output logic [31:0]       tl_os_d_data,

  output logic              systolic_irq_o
);

  // AXI signals
  logic s_awvalid, s_awready, s_wvalid, s_wready, s_bvalid, s_bready, s_wlast;
  logic [31:0] s_awaddr, s_araddr;
  logic [AXI_ID_W-1:0] s_awid, s_bid, s_arid, s_rid;
  logic [7:0]  s_awlen, s_arlen;
  logic [2:0]  s_awsize, s_arsize;
  logic [1:0]  s_awburst, s_arburst, s_bresp, s_rresp;
  logic [31:0] s_wdata, s_rdata;
  logic [TL_DBW-1:0] s_wstrb;
  logic s_arvalid, s_arready, s_rvalid, s_rready, s_rlast;

  logic ws_awvalid, ws_awready, ws_wvalid, ws_wready, ws_bvalid, ws_bready, ws_wlast;
  logic [31:0] ws_awaddr;
  logic [AXI_ID_W-1:0] ws_awid, ws_bid;
  logic [7:0]  ws_awlen;
  logic [2:0]  ws_awsize;
  logic [1:0]  ws_awburst, ws_bresp;
  logic [31:0] ws_wdata;
  logic [TL_DBW-1:0] ws_wstrb;

  logic if_awvalid, if_awready, if_wvalid, if_wready, if_bvalid, if_bready, if_wlast;
  logic [31:0] if_awaddr;
  logic [AXI_ID_W-1:0] if_awid, if_bid;
  logic [7:0]  if_awlen;
  logic [2:0]  if_awsize;
  logic [1:0]  if_awburst, if_bresp;
  logic [31:0] if_wdata;
  logic [TL_DBW-1:0] if_wstrb;

  logic os_arvalid, os_arready, os_rvalid, os_rready, os_rlast;
  logic [31:0] os_araddr, os_rdata;
  logic [AXI_ID_W-1:0] os_arid, os_rid;
  logic [7:0]  os_arlen;
  logic [2:0]  os_arsize;
  logic [1:0]  os_arburst, os_rresp;

  TlulToAxi4Bridge #(.BURST_DEPTH(16)) u_bridge_s (
    .clk_i(clk), .rst_ni(rst_n),
    .tl_a_valid(tl_s_a_valid), .tl_a_ready(tl_s_a_ready), .tl_a_opcode(tl_s_a_opcode),
    .tl_a_size(tl_s_a_size), .tl_a_source(tl_s_a_source),
    .tl_a_address(tl_s_a_address), .tl_a_data(tl_s_a_data), .tl_a_mask(tl_s_a_mask),
    .tl_d_valid(tl_s_d_valid), .tl_d_ready(tl_s_d_ready), .tl_d_opcode(tl_s_d_opcode),
    .tl_d_size(tl_s_d_size), .tl_d_source(tl_s_d_source),
    .tl_d_data(tl_s_d_data),
    .m_axi_awvalid(s_awvalid), .m_axi_awready(s_awready), .m_axi_awaddr(s_awaddr),
    .m_axi_awid(s_awid), .m_axi_awlen(s_awlen), .m_axi_awsize(s_awsize), .m_axi_awburst(s_awburst),
    .m_axi_wvalid(s_wvalid), .m_axi_wready(s_wready), .m_axi_wdata(s_wdata), .m_axi_wstrb(s_wstrb),
    .m_axi_wlast(s_wlast), .m_axi_bvalid(s_bvalid), .m_axi_bready(s_bready), .m_axi_bid(s_bid), .m_axi_bresp(s_bresp),
    .m_axi_arvalid(s_arvalid), .m_axi_arready(s_arready), .m_axi_araddr(s_araddr),
    .m_axi_arid(s_arid), .m_axi_arlen(s_arlen), .m_axi_arsize(s_arsize), .m_axi_arburst(s_arburst),
    .m_axi_rvalid(s_rvalid), .m_axi_rready(s_rready), .m_axi_rdata(s_rdata), .m_axi_rid(s_rid),
    .m_axi_rlast(s_rlast), .m_axi_rresp(s_rresp)
  );

  TlulToAxi4Bridge #(.BURST_DEPTH(64)) u_bridge_ws (
    .clk_i(clk), .rst_ni(rst_n),
    .tl_a_valid(tl_ws_a_valid), .tl_a_ready(tl_ws_a_ready), .tl_a_opcode(tl_ws_a_opcode),
    .tl_a_size(tl_ws_a_size), .tl_a_source(tl_ws_a_source),
    .tl_a_address(tl_ws_a_address), .tl_a_data(tl_ws_a_data), .tl_a_mask(tl_ws_a_mask),
    .tl_d_valid(tl_ws_d_valid), .tl_d_ready(tl_ws_d_ready),
    .tl_d_size(tl_ws_d_size), .tl_d_source(tl_ws_d_source),
    .tl_d_data(tl_ws_d_data),
    .m_axi_awvalid(ws_awvalid), .m_axi_awready(ws_awready), .m_axi_awaddr(ws_awaddr),
    .m_axi_awid(ws_awid), .m_axi_awlen(ws_awlen), .m_axi_awsize(ws_awsize), .m_axi_awburst(ws_awburst),
    .m_axi_wvalid(ws_wvalid), .m_axi_wready(ws_wready), .m_axi_wdata(ws_wdata), .m_axi_wstrb(ws_wstrb),
    .m_axi_wlast(ws_wlast), .m_axi_bvalid(ws_bvalid), .m_axi_bready(ws_bready), .m_axi_bid(ws_bid), .m_axi_bresp(ws_bresp)
  );

  TlulToAxi4Bridge #(.BURST_DEPTH(64)) u_bridge_if (
    .clk_i(clk), .rst_ni(rst_n),
    .tl_a_valid(tl_if_a_valid), .tl_a_ready(tl_if_a_ready), .tl_a_opcode(tl_if_a_opcode),
    .tl_a_size(tl_if_a_size), .tl_a_source(tl_if_a_source),
    .tl_a_address(tl_if_a_address), .tl_a_data(tl_if_a_data), .tl_a_mask(tl_if_a_mask),
    .tl_d_valid(tl_if_d_valid), .tl_d_ready(tl_if_d_ready),
    .tl_d_size(tl_if_d_size), .tl_d_source(tl_if_d_source),
    .tl_d_data(tl_if_d_data),
    .m_axi_awvalid(if_awvalid), .m_axi_awready(if_awready), .m_axi_awaddr(if_awaddr),
    .m_axi_awid(if_awid), .m_axi_awlen(if_awlen), .m_axi_awsize(if_awsize), .m_axi_awburst(if_awburst),
    .m_axi_wvalid(if_wvalid), .m_axi_wready(if_wready), .m_axi_wdata(if_wdata), .m_axi_wstrb(if_wstrb),
    .m_axi_wlast(if_wlast), .m_axi_bvalid(if_bvalid), .m_axi_bready(if_bready), .m_axi_bid(if_bid), .m_axi_bresp(if_bresp)
  );

  TlulToAxi4Bridge u_bridge_os (
    .clk_i(clk), .rst_ni(rst_n),
    .tl_a_valid(tl_os_a_valid), .tl_a_ready(tl_os_a_ready), .tl_a_opcode(tl_os_a_opcode),
    .tl_a_size(tl_os_a_size), .tl_a_source(tl_os_a_source),
    .tl_a_address(tl_os_a_address),
    .tl_d_valid(tl_os_d_valid), .tl_d_ready(tl_os_d_ready),
    .tl_d_size(tl_os_d_size), .tl_d_source(tl_os_d_source),
    .tl_d_data(tl_os_d_data),
    .m_axi_arvalid(os_arvalid), .m_axi_arready(os_arready), .m_axi_araddr(os_araddr),
    .m_axi_arid(os_arid), .m_axi_arlen(os_arlen), .m_axi_arsize(os_arsize), .m_axi_arburst(os_arburst),
    .m_axi_rvalid(os_rvalid), .m_axi_rready(os_rready), .m_axi_rdata(os_rdata), .m_axi_rid(os_rid),
    .m_axi_rlast(os_rlast), .m_axi_rresp(os_rresp)
  );


  AXISystolicWrapper u_systolic (
    .clk(clk), .rst(~rst_n),
    .s_axi_awvalid(s_awvalid), .s_axi_awready(s_awready), .s_axi_awaddr(s_awaddr),
    .s_axi_awid(s_awid), .s_axi_awlen(s_awlen), .s_axi_awsize(s_awsize), .s_axi_awburst(s_awburst),
    .s_axi_wvalid(s_wvalid), .s_axi_wready(s_wready), .s_axi_wdata(s_wdata), .s_axi_wstrb(s_wstrb), .s_axi_wlast(s_wlast),
    .s_axi_bvalid(s_bvalid), .s_axi_bready(s_bready), .s_axi_bid(s_bid), .s_axi_bresp(s_bresp),
    .s_axi_arvalid(s_arvalid), .s_axi_arready(s_arready), .s_axi_araddr(s_araddr),
    .s_axi_arid(s_arid), .s_axi_arlen(s_arlen), .s_axi_arsize(s_arsize), .s_axi_arburst(s_arburst),
    .s_axi_rvalid(s_rvalid), .s_axi_rready(s_rready), .s_axi_rdata(s_rdata), .s_axi_rid(s_rid), .s_axi_rlast(s_rlast), .s_axi_rresp(s_rresp),
    .ws_axi_awvalid(ws_awvalid), .ws_axi_awready(ws_awready), .ws_axi_awaddr(ws_awaddr),
    .ws_axi_awid(ws_awid), .ws_axi_awlen(ws_awlen), .ws_axi_awsize(ws_awsize), .ws_axi_awburst(ws_awburst),
    .ws_axi_wvalid(ws_wvalid), .ws_axi_wready(ws_wready), .ws_axi_wdata(ws_wdata), .ws_axi_wstrb(ws_wstrb), .ws_axi_wlast(ws_wlast),
    .ws_axi_bvalid(ws_bvalid), .ws_axi_bready(ws_bready), .ws_axi_bid(ws_bid), .ws_axi_bresp(ws_bresp),
    .if_axi_awvalid(if_awvalid), .if_axi_awready(if_awready), .if_axi_awaddr(if_awaddr),
    .if_axi_awid(if_awid), .if_axi_awlen(if_awlen), .if_axi_awsize(if_awsize), .if_axi_awburst(if_awburst),
    .if_axi_wvalid(if_wvalid), .if_axi_wready(if_wready), .if_axi_wdata(if_wdata), .if_axi_wstrb(if_wstrb), .if_axi_wlast(if_wlast),
    .if_axi_bvalid(if_bvalid), .if_axi_bready(if_bready), .if_axi_bid(if_bid), .if_axi_bresp(if_bresp),
    .os_axi_arvalid(os_arvalid), .os_axi_arready(os_arready), .os_axi_araddr(os_araddr),
    .os_axi_arid(os_arid), .os_axi_arlen(os_arlen), .os_axi_arsize(os_arsize), .os_axi_arburst(os_arburst),
    .os_axi_rvalid(os_rvalid), .os_axi_rready(os_rready), .os_axi_rdata(os_rdata), .os_axi_rid(os_rid), .os_axi_rlast(os_rlast), .os_axi_rresp(os_rresp),
    .irq_o(systolic_irq_o)
  );


endmodule

`endif
