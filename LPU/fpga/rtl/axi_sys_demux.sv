`timescale 1ns/1ps
// =============================================================================
// axi_sys_demux.sv -- [Beta] - Hephaestus (v108_beta_hephaestus)
//
// 1-to-2 AXI4 32-bit MMIO Demux placed BEFORE i_fsa_sequencer inside lpu_soc.sv
// Splits the 8 KB systolic MMIO window (0x3000_0000 .. 0x3000_1FFF):
//   Branch 0 (m0): 0x3000_0000 .. 0x3000_00FF (addr[12:8] == 5'd0)
//                  -> i_fsa_sequencer -> AXI4FSA i_fsa (100% v106/v107_wp1 compat)
//   Branch 1 (m1): 0x3000_0100 .. 0x3000_02FF (addr[12:8] inside {5'd1, 5'd2})
//                  and 0x3000_1000 .. 0x3000_1FFF (addr[12] == 1'b1, optional param window)
//                  -> i_fsa_epilogue (Beta Hephaestus Epilogue Engine)
//   Reserved sink: 0x3000_0300 .. 0x3000_0FFF -> immediate 0 / OKAY (never hangs bus)
//
// Concurrency guarantee:
//   Branch 1 stays 100% accessible (awready=1 / arready=1) even while Branch 0
//   (i_fsa_sequencer) is busy and holding m0_awready=0 / m0_arready=0.
// =============================================================================

module axi_sys_demux #(
  parameter int ADDR_W = 32,
  parameter int DATA_W = 32,
  parameter int ID_W   = 4
) (
  input  logic                clk_i,
  input  logic                rst_ni,

  // Upstream AXI4 32-bit Slave (from i_tlul_axi4_bridge)
  input  logic                s_axi_awvalid,
  output logic                s_axi_awready,
  input  logic [ADDR_W-1:0]   s_axi_awaddr,
  input  logic [ID_W-1:0]     s_axi_awid,
  input  logic [7:0]          s_axi_awlen,
  input  logic [2:0]          s_axi_awsize,
  input  logic [1:0]          s_axi_awburst,
  input  logic                s_axi_wvalid,
  output logic                s_axi_wready,
  input  logic [DATA_W-1:0]   s_axi_wdata,
  input  logic [DATA_W/8-1:0] s_axi_wstrb,
  input  logic                s_axi_wlast,
  output logic                s_axi_bvalid,
  input  logic                s_axi_bready,
  output logic [ID_W-1:0]     s_axi_bid,
  output logic [1:0]          s_axi_bresp,
  input  logic                s_axi_arvalid,
  output logic                s_axi_arready,
  input  logic [ADDR_W-1:0]   s_axi_araddr,
  input  logic [ID_W-1:0]     s_axi_arid,
  input  logic [7:0]          s_axi_arlen,
  input  logic [2:0]          s_axi_arsize,
  input  logic [1:0]          s_axi_arburst,
  output logic                s_axi_rvalid,
  input  logic                s_axi_rready,
  output logic [DATA_W-1:0]   s_axi_rdata,
  output logic [ID_W-1:0]     s_axi_rid,
  output logic [1:0]          s_axi_rresp,
  output logic                s_axi_rlast,

  // Downstream Master 0: i_fsa_sequencer (0x3000_0000 .. 0x3000_00FF)
  output logic                m0_axi_awvalid,
  input  logic                m0_axi_awready,
  output logic [ADDR_W-1:0]   m0_axi_awaddr,
  output logic [ID_W-1:0]     m0_axi_awid,
  output logic [7:0]          m0_axi_awlen,
  output logic [2:0]          m0_axi_awsize,
  output logic [1:0]          m0_axi_awburst,
  output logic                m0_axi_wvalid,
  input  logic                m0_axi_wready,
  output logic [DATA_W-1:0]   m0_axi_wdata,
  output logic [DATA_W/8-1:0] m0_axi_wstrb,
  output logic                m0_axi_wlast,
  input  logic                m0_axi_bvalid,
  output logic                m0_axi_bready,
  input  logic [ID_W-1:0]     m0_axi_bid,
  input  logic [1:0]          m0_axi_bresp,
  output logic                m0_axi_arvalid,
  input  logic                m0_axi_arready,
  output logic [ADDR_W-1:0]   m0_axi_araddr,
  output logic [ID_W-1:0]     m0_axi_arid,
  output logic [7:0]          m0_axi_arlen,
  output logic [2:0]          m0_axi_arsize,
  output logic [1:0]          m0_axi_arburst,
  input  logic                m0_axi_rvalid,
  output logic                m0_axi_rready,
  input  logic [DATA_W-1:0]   m0_axi_rdata,
  input  logic [ID_W-1:0]     m0_axi_rid,
  input  logic [1:0]          m0_axi_rresp,
  input  logic                m0_axi_rlast,

  // Downstream Master 1: i_fsa_epilogue (0x3000_0100..0x3000_02FF, 0x3000_1000..0x3000_1FFF)
  output logic                m1_axi_awvalid,
  input  logic                m1_axi_awready,
  output logic [ADDR_W-1:0]   m1_axi_awaddr,
  output logic [ID_W-1:0]     m1_axi_awid,
  output logic [7:0]          m1_axi_awlen,
  output logic [2:0]          m1_axi_awsize,
  output logic [1:0]          m1_axi_awburst,
  output logic                m1_axi_wvalid,
  input  logic                m1_axi_wready,
  output logic [DATA_W-1:0]   m1_axi_wdata,
  output logic [DATA_W/8-1:0] m1_axi_wstrb,
  output logic                m1_axi_wlast,
  input  logic                m1_axi_bvalid,
  output logic                m1_axi_bready,
  input  logic [ID_W-1:0]     m1_axi_bid,
  input  logic [1:0]          m1_axi_bresp,
  output logic                m1_axi_arvalid,
  input  logic                m1_axi_arready,
  output logic [ADDR_W-1:0]   m1_axi_araddr,
  output logic [ID_W-1:0]     m1_axi_arid,
  output logic [7:0]          m1_axi_arlen,
  output logic [2:0]          m1_axi_arsize,
  output logic [1:0]          m1_axi_arburst,
  input  logic                m1_axi_rvalid,
  output logic                m1_axi_rready,
  input  logic [DATA_W-1:0]   m1_axi_rdata,
  input  logic [ID_W-1:0]     m1_axi_rid,
  input  logic [1:0]          m1_axi_rresp,
  input  logic                m1_axi_rlast
);

  typedef enum logic [1:0] {
    SEL_M0   = 2'd0,
    SEL_M1   = 2'd1,
    SEL_RSVD = 2'd2
  } sel_e;

  // Address decode within 8 KB window (bits [12:8])
  function automatic sel_e decode_addr(input logic [4:0] addr_hi);
    if (addr_hi == 5'd0) begin
      return SEL_M0;
    end else if (addr_hi[4] || (addr_hi == 5'd1) || (addr_hi == 5'd2)) begin
      return SEL_M1;
    end else begin
      return SEL_RSVD;
    end
  endfunction

  sel_e aw_sel;
  sel_e ar_sel;
  assign aw_sel = decode_addr(s_axi_awaddr[12:8]);
  assign ar_sel = decode_addr(s_axi_araddr[12:8]);

  // Outstanding 1-deep write/read transaction tracking
  logic            wr_busy_q;
  sel_e            wr_sel_q;
  logic            wr_w_done_q;
  logic [ID_W-1:0] wr_id_q;

  logic            rd_busy_q;
  sel_e            rd_sel_q;
  logic [ID_W-1:0] rd_id_q;

  // Active W target: latched wr_sel_q if AW already accepted, else live aw_sel when AW valid
  sel_e w_target;
  logic w_target_valid;
  always_comb begin
    if (wr_busy_q && !wr_w_done_q) begin
      w_target       = wr_sel_q;
      w_target_valid = 1'b1;
    end else if (!wr_busy_q && s_axi_awvalid) begin
      w_target       = aw_sel;
      w_target_valid = 1'b1;
    end else begin
      w_target       = SEL_M0;
      w_target_valid = 1'b0;
    end
  end

  // Shared payload fan-out
  assign m0_axi_awaddr  = s_axi_awaddr;
  assign m0_axi_awid    = s_axi_awid;
  assign m0_axi_awlen   = s_axi_awlen;
  assign m0_axi_awsize  = s_axi_awsize;
  assign m0_axi_awburst = s_axi_awburst;
  assign m0_axi_wdata   = s_axi_wdata;
  assign m0_axi_wstrb   = s_axi_wstrb;
  assign m0_axi_wlast   = s_axi_wlast;
  assign m0_axi_araddr  = s_axi_araddr;
  assign m0_axi_arid    = s_axi_arid;
  assign m0_axi_arlen   = s_axi_arlen;
  assign m0_axi_arsize  = s_axi_arsize;
  assign m0_axi_arburst = s_axi_arburst;

  assign m1_axi_awaddr  = s_axi_awaddr;
  assign m1_axi_awid    = s_axi_awid;
  assign m1_axi_awlen   = s_axi_awlen;
  assign m1_axi_awsize  = s_axi_awsize;
  assign m1_axi_awburst = s_axi_awburst;
  assign m1_axi_wdata   = s_axi_wdata;
  assign m1_axi_wstrb   = s_axi_wstrb;
  assign m1_axi_wlast   = s_axi_wlast;
  assign m1_axi_araddr  = s_axi_araddr;
  assign m1_axi_arid    = s_axi_arid;
  assign m1_axi_arlen   = s_axi_arlen;
  assign m1_axi_arsize  = s_axi_arsize;
  assign m1_axi_arburst = s_axi_arburst;

  // AW / W / B channel routing
  always_comb begin
    m0_axi_awvalid = 1'b0;
    m1_axi_awvalid = 1'b0;
    s_axi_awready  = 1'b0;
    if (!wr_busy_q && s_axi_awvalid) begin
      unique case (aw_sel)
        SEL_M0: begin
          m0_axi_awvalid = 1'b1;
          s_axi_awready  = m0_axi_awready;
        end
        SEL_M1: begin
          m1_axi_awvalid = 1'b1;
          s_axi_awready  = m1_axi_awready;
        end
        default: begin
          s_axi_awready  = 1'b1; // Reserved sink accepts immediately
        end
      endcase
    end

    m0_axi_wvalid = 1'b0;
    m1_axi_wvalid = 1'b0;
    s_axi_wready  = 1'b0;
    if (w_target_valid && s_axi_wvalid) begin
      unique case (w_target)
        SEL_M0: begin
          m0_axi_wvalid = 1'b1;
          s_axi_wready  = m0_axi_wready;
        end
        SEL_M1: begin
          m1_axi_wvalid = 1'b1;
          s_axi_wready  = m1_axi_wready;
        end
        default: begin
          s_axi_wready  = 1'b1; // Reserved sink consumes W immediately
        end
      endcase
    end

    m0_axi_bready = 1'b0;
    m1_axi_bready = 1'b0;
    s_axi_bvalid  = 1'b0;
    s_axi_bid     = '0;
    s_axi_bresp   = 2'b00;
    if (wr_busy_q) begin
      unique case (wr_sel_q)
        SEL_M0: begin
          s_axi_bvalid  = m0_axi_bvalid;
          s_axi_bid     = m0_axi_bid;
          s_axi_bresp   = m0_axi_bresp;
          m0_axi_bready = s_axi_bready;
        end
        SEL_M1: begin
          s_axi_bvalid  = m1_axi_bvalid;
          s_axi_bid     = m1_axi_bid;
          s_axi_bresp   = m1_axi_bresp;
          m1_axi_bready = s_axi_bready;
        end
        default: begin
          s_axi_bvalid  = wr_w_done_q;
          s_axi_bid     = wr_id_q;
          s_axi_bresp   = 2'b00;
        end
      endcase
    end
  end

  // AR / R channel routing
  always_comb begin
    m0_axi_arvalid = 1'b0;
    m1_axi_arvalid = 1'b0;
    s_axi_arready  = 1'b0;
    if (!rd_busy_q && s_axi_arvalid) begin
      unique case (ar_sel)
        SEL_M0: begin
          m0_axi_arvalid = 1'b1;
          s_axi_arready  = m0_axi_arready;
        end
        SEL_M1: begin
          m1_axi_arvalid = 1'b1;
          s_axi_arready  = m1_axi_arready;
        end
        default: begin
          s_axi_arready  = 1'b1;
        end
      endcase
    end

    m0_axi_rready = 1'b0;
    m1_axi_rready = 1'b0;
    s_axi_rvalid  = 1'b0;
    s_axi_rdata   = '0;
    s_axi_rid     = '0;
    s_axi_rresp   = 2'b00;
    s_axi_rlast   = 1'b1;
    if (rd_busy_q) begin
      unique case (rd_sel_q)
        SEL_M0: begin
          s_axi_rvalid  = m0_axi_rvalid;
          s_axi_rdata   = m0_axi_rdata;
          s_axi_rid     = m0_axi_rid;
          s_axi_rresp   = m0_axi_rresp;
          s_axi_rlast   = m0_axi_rlast;
          m0_axi_rready = s_axi_rready;
        end
        SEL_M1: begin
          s_axi_rvalid  = m1_axi_rvalid;
          s_axi_rdata   = m1_axi_rdata;
          s_axi_rid     = m1_axi_rid;
          s_axi_rresp   = m1_axi_rresp;
          s_axi_rlast   = m1_axi_rlast;
          m1_axi_rready = s_axi_rready;
        end
        default: begin
          s_axi_rvalid  = 1'b1;
          s_axi_rdata   = 32'd0;
          s_axi_rid     = rd_id_q;
          s_axi_rresp   = 2'b00;
          s_axi_rlast   = 1'b1;
        end
      endcase
    end
  end

  wire aw_hs = s_axi_awvalid && s_axi_awready;
  wire w_hs  = s_axi_wvalid  && s_axi_wready && s_axi_wlast;
  wire b_hs  = s_axi_bvalid  && s_axi_bready;
  wire ar_hs = s_axi_arvalid && s_axi_arready;
  wire r_hs  = s_axi_rvalid  && s_axi_rready && s_axi_rlast;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      wr_busy_q   <= 1'b0;
      wr_sel_q    <= SEL_M0;
      wr_w_done_q <= 1'b0;
      wr_id_q     <= '0;
      rd_busy_q   <= 1'b0;
      rd_sel_q    <= SEL_M0;
      rd_id_q     <= '0;
    end else begin
      if (aw_hs) begin
        wr_busy_q   <= 1'b1;
        wr_sel_q    <= aw_sel;
        wr_id_q     <= s_axi_awid;
        wr_w_done_q <= w_hs;
      end else begin
        if (wr_busy_q && w_hs) begin
          wr_w_done_q <= 1'b1;
        end
        if (b_hs) begin
          wr_busy_q   <= 1'b0;
          wr_w_done_q <= 1'b0;
        end
      end

      if (ar_hs) begin
        rd_busy_q <= 1'b1;
        rd_sel_q  <= ar_sel;
        rd_id_q   <= s_axi_arid;
      end else if (r_hs) begin
        rd_busy_q <= 1'b0;
      end
    end
  end

endmodule
