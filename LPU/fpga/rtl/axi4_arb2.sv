// axi4_arb2.sv
//
// Two-master / one-slave AXI4 port arbiter (32-bit data, 4-bit id).
// The whole port is owned by one master at a time.  Ownership only changes when
// the owner has nothing outstanding (every AW answered by B, every AR by its
// last R) and is not presenting W data, so no id remapping is needed and
// responses are routed purely by `owner`.
//
// Fairness: while the non-owner has a request pending, the owner's NEW AW/AR
// are held off, so the owner drains and the port is handed over (bounded wait).
//
// m0 = default owner after reset (PS debug window), m1 = second master (FSA).
module axi4_arb2 (
  input  logic        clk,
  input  logic        rst_n,

  // ---------------- master 0 ----------------
  input  logic        m0_awvalid, output logic m0_awready,
  input  logic [31:0] m0_awaddr,  input  logic [3:0] m0_awid,   input  logic [7:0] m0_awlen,
  input  logic [2:0]  m0_awsize,  input  logic [1:0] m0_awburst,input  logic       m0_awlock,
  input  logic [3:0]  m0_awcache, input  logic [2:0] m0_awprot, input  logic [3:0] m0_awqos,
  input  logic [3:0]  m0_awregion,
  input  logic        m0_wvalid,  output logic m0_wready,
  input  logic [31:0] m0_wdata,   input  logic [3:0] m0_wstrb,  input  logic       m0_wlast,
  output logic        m0_bvalid,  input  logic m0_bready,
  output logic [3:0]  m0_bid,     output logic [1:0] m0_bresp,
  input  logic        m0_arvalid, output logic m0_arready,
  input  logic [31:0] m0_araddr,  input  logic [3:0] m0_arid,   input  logic [7:0] m0_arlen,
  input  logic [2:0]  m0_arsize,  input  logic [1:0] m0_arburst,input  logic       m0_arlock,
  input  logic [3:0]  m0_arcache, input  logic [2:0] m0_arprot, input  logic [3:0] m0_arqos,
  input  logic [3:0]  m0_arregion,
  output logic        m0_rvalid,  input  logic m0_rready,
  output logic [31:0] m0_rdata,   output logic [3:0] m0_rid,
  output logic [1:0]  m0_rresp,   output logic       m0_rlast,

  // ---------------- master 1 (cache/prot/qos/region/lock are tied off) ----------------
  input  logic        m1_awvalid, output logic m1_awready,
  input  logic [31:0] m1_awaddr,  input  logic [3:0] m1_awid,   input  logic [7:0] m1_awlen,
  input  logic [2:0]  m1_awsize,  input  logic [1:0] m1_awburst,
  input  logic        m1_wvalid,  output logic m1_wready,
  input  logic [31:0] m1_wdata,   input  logic [3:0] m1_wstrb,  input  logic       m1_wlast,
  output logic        m1_bvalid,  input  logic m1_bready,
  output logic [3:0]  m1_bid,     output logic [1:0] m1_bresp,
  input  logic        m1_arvalid, output logic m1_arready,
  input  logic [31:0] m1_araddr,  input  logic [3:0] m1_arid,   input  logic [7:0] m1_arlen,
  input  logic [2:0]  m1_arsize,  input  logic [1:0] m1_arburst,
  output logic        m1_rvalid,  input  logic m1_rready,
  output logic [31:0] m1_rdata,   output logic [3:0] m1_rid,
  output logic [1:0]  m1_rresp,   output logic       m1_rlast,

  // ---------------- slave side (drives the Chisel debug_host port) ----------------
  output logic        s_awvalid,  input  logic s_awready,
  output logic [31:0] s_awaddr,   output logic [3:0] s_awid,    output logic [7:0] s_awlen,
  output logic [2:0]  s_awsize,   output logic [1:0] s_awburst, output logic       s_awlock,
  output logic [3:0]  s_awcache,  output logic [2:0] s_awprot,  output logic [3:0] s_awqos,
  output logic [3:0]  s_awregion,
  output logic        s_wvalid,   input  logic s_wready,
  output logic [31:0] s_wdata,    output logic [3:0] s_wstrb,   output logic       s_wlast,
  input  logic        s_bvalid,   output logic s_bready,
  input  logic [3:0]  s_bid,      input  logic [1:0] s_bresp,
  output logic        s_arvalid,  input  logic s_arready,
  output logic [31:0] s_araddr,   output logic [3:0] s_arid,    output logic [7:0] s_arlen,
  output logic [2:0]  s_arsize,   output logic [1:0] s_arburst, output logic       s_arlock,
  output logic [3:0]  s_arcache,  output logic [2:0] s_arprot,  output logic [3:0] s_arqos,
  output logic [3:0]  s_arregion,
  input  logic        s_rvalid,   output logic s_rready,
  input  logic [31:0] s_rdata,    input  logic [3:0] s_rid,
  input  logic [1:0]  s_rresp,    input  logic       s_rlast
);

  logic       owner;                    // 0 = m0, 1 = m1
  logic [7:0] wr_out, rd_out;           // outstanding AW / AR

  wire m0_req = m0_awvalid | m0_wvalid | m0_arvalid;
  wire m1_req = m1_awvalid | m1_wvalid | m1_arvalid;
  wire other_req = owner ? m0_req : m1_req;
  wire owner_w_v  = owner ? m1_wvalid : m0_wvalid;
  wire owner_aw_v = owner ? m1_awvalid : m0_awvalid;
  wire owner_ar_v = owner ? m1_arvalid : m0_arvalid;
  wire owner_idle = (wr_out == 8'd0) && (rd_out == 8'd0) && !owner_w_v;

  // New AW / AR of the owner are held off while the other master waits.
  //  * Never hold off while the owner is already presenting W data: a master
  //    that sends W before (or together with) its AW would otherwise deadlock.
  //  * `fresh` is set at every hand-over and cleared by the new owner's first
  //    accepted AW/AR; without it two waiting masters block each other and the
  //    ownership toggles every cycle (livelock).
  logic fresh;
  wire blk = other_req & ~owner_w_v & ~fresh;

  // ---- request mux ----
  assign s_awvalid  = (owner ? m1_awvalid : m0_awvalid) & ~blk;
  assign s_awaddr   = owner ? m1_awaddr   : m0_awaddr;
  assign s_awid     = owner ? m1_awid     : m0_awid;
  assign s_awlen    = owner ? m1_awlen    : m0_awlen;
  assign s_awsize   = owner ? m1_awsize   : m0_awsize;
  assign s_awburst  = owner ? m1_awburst  : m0_awburst;
  assign s_awlock   = owner ? 1'b0        : m0_awlock;
  assign s_awcache  = owner ? 4'b0        : m0_awcache;
  assign s_awprot   = owner ? 3'b0        : m0_awprot;
  assign s_awqos    = owner ? 4'b0        : m0_awqos;
  assign s_awregion = owner ? 4'b0        : m0_awregion;
  assign m0_awready = s_awready & ~owner & ~blk;
  assign m1_awready = s_awready &  owner & ~blk;

  assign s_wvalid = owner ? m1_wvalid : m0_wvalid;
  assign s_wdata  = owner ? m1_wdata  : m0_wdata;
  assign s_wstrb  = owner ? m1_wstrb  : m0_wstrb;
  assign s_wlast  = owner ? m1_wlast  : m0_wlast;
  assign m0_wready = s_wready & ~owner;
  assign m1_wready = s_wready &  owner;

  assign s_arvalid  = (owner ? m1_arvalid : m0_arvalid) & ~blk;
  assign s_araddr   = owner ? m1_araddr   : m0_araddr;
  assign s_arid     = owner ? m1_arid     : m0_arid;
  assign s_arlen    = owner ? m1_arlen    : m0_arlen;
  assign s_arsize   = owner ? m1_arsize   : m0_arsize;
  assign s_arburst  = owner ? m1_arburst  : m0_arburst;
  assign s_arlock   = owner ? 1'b0        : m0_arlock;
  assign s_arcache  = owner ? 4'b0        : m0_arcache;
  assign s_arprot   = owner ? 3'b0        : m0_arprot;
  assign s_arqos    = owner ? 4'b0        : m0_arqos;
  assign s_arregion = owner ? 4'b0        : m0_arregion;
  assign m0_arready = s_arready & ~owner & ~blk;
  assign m1_arready = s_arready &  owner & ~blk;

  // ---- response routing ----
  assign m0_bvalid = s_bvalid & ~owner;
  assign m1_bvalid = s_bvalid &  owner;
  assign m0_bid = s_bid;   assign m1_bid = s_bid;
  assign m0_bresp = s_bresp; assign m1_bresp = s_bresp;
  assign s_bready = owner ? m1_bready : m0_bready;

  assign m0_rvalid = s_rvalid & ~owner;
  assign m1_rvalid = s_rvalid &  owner;
  assign m0_rdata = s_rdata; assign m1_rdata = s_rdata;
  assign m0_rid   = s_rid;   assign m1_rid   = s_rid;
  assign m0_rresp = s_rresp; assign m1_rresp = s_rresp;
  assign m0_rlast = s_rlast; assign m1_rlast = s_rlast;
  assign s_rready = owner ? m1_rready : m0_rready;

  // ---- ownership / outstanding tracking ----
  wire aw_hs = s_awvalid && s_awready;
  wire b_hs  = s_bvalid  && s_bready;
  wire ar_hs = s_arvalid && s_arready;
  wire r_hs  = s_rvalid  && s_rready && s_rlast;

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      owner  <= 1'b0;
      fresh  <= 1'b0;
      wr_out <= 8'd0;
      rd_out <= 8'd0;
    end else begin
      wr_out <= wr_out + {7'b0, aw_hs} - {7'b0, b_hs};
      rd_out <= rd_out + {7'b0, ar_hs} - {7'b0, r_hs};
      // Hand over only when (a) nothing is outstanding, (b) no AW/AR is being accepted in
      // THIS cycle (the counters above update at the end of the cycle, so they would
      // not show it yet), and (c) a fresh owner is not still waiting for its first
      // request to be accepted.
      if (owner_idle && other_req && !aw_hs && !ar_hs && !(fresh && (owner_aw_v || owner_ar_v))) begin
        owner <= ~owner;
        fresh <= 1'b1;
      end else if (aw_hs || ar_hs) begin
        fresh <= 1'b0;
      end
    end
  end

endmodule
