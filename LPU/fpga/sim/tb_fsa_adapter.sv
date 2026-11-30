`timescale 1ns / 1ps
//
// tb_fsa_adapter.sv -- same GEMM recipe as tb_fsa_gemm_multitile.sv, but the FSA's four DMA
// channels now go through fsa_axi_adapter into a 32-bit AXI4 slave memory that has random
// latency / back-pressure (+LAT=<max wait cycles> +SEED=<n>).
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
module tb_fsa_adapter;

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
  logic        irq_raw;      // FSA io_irq (level, before the adapter's write-complete gate)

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
    .io_irq(irq_raw),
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
  // fsa_axi_adapter  ->  AXI4 32-bit slave memory with random latency / back-pressure
  // ---------------------------------------------------------------------------
  logic [7:0] mem [0:(1<<20)-1];

  logic        a_awvalid, a_awready, a_wvalid, a_wready, a_wlast, a_bvalid, a_bready;
  logic        a_arvalid, a_arready, a_rvalid, a_rready, a_rlast;
  logic [3:0]  a_awid, a_bid, a_arid, a_rid;
  logic [31:0] a_awaddr, a_araddr, a_wdata, a_rdata;
  logic [7:0]  a_awlen, a_arlen;
  logic [2:0]  a_awsize, a_arsize;
  logic [1:0]  a_awburst, a_arburst, a_bresp, a_rresp;
  logic [3:0]  a_wstrb;
  logic        adapter_err;
  // adapter master (x_*), PS master (p_*), arbitrated slave port (a_*)
  logic        x_awvalid, x_awready, x_wvalid, x_wready, x_wlast, x_bvalid, x_bready;
  logic        x_arvalid, x_arready, x_rvalid, x_rready, x_rlast;
  logic [3:0]  x_awid, x_bid, x_arid, x_rid, x_wstrb;
  logic [31:0] x_awaddr, x_araddr, x_wdata, x_rdata;
  logic [7:0]  x_awlen, x_arlen;
  logic [2:0]  x_awsize, x_arsize;
  logic [1:0]  x_awburst, x_arburst, x_bresp, x_rresp;
  logic        p_awvalid, p_awready, p_wvalid, p_wready, p_wlast, p_bvalid, p_bready;
  logic        p_arvalid, p_arready, p_rvalid, p_rready, p_rlast;
  logic [3:0]  p_awid, p_bid, p_arid, p_rid, p_wstrb;
  logic [31:0] p_awaddr, p_araddr, p_wdata, p_rdata;
  logic [7:0]  p_awlen, p_arlen;
  logic [2:0]  p_awsize, p_arsize;
  logic [1:0]  p_awburst, p_arburst, p_bresp, p_rresp;
  logic [3:0]  a_unused4;

  logic [3:0][31:0] ad_araddr, ad_awaddr;
  logic [3:0][7:0]  ad_arlen, ad_awlen;
  logic [3:0][63:0] ad_rdata, ad_wdata;
  for (genvar ch = 0; ch < 4; ch++) begin : g_pack
    assign ad_araddr[ch] = d_araddr[ch];  assign ad_arlen[ch] = d_arlen[ch];
    assign ad_awaddr[ch] = d_awaddr[ch];  assign ad_awlen[ch] = d_awlen[ch];
    assign ad_wdata[ch]  = d_wdata[ch];
    assign d_rdata[ch]   = ad_rdata[ch];
  end

  fsa_axi_adapter u_adapter (
    .clk(clk), .rst_n(rst_n),
    .f_arvalid(d_arvalid), .f_arready(d_arready), .f_araddr(ad_araddr), .f_arlen(ad_arlen),
    .f_rvalid(d_rvalid), .f_rready(d_rready), .f_rdata(ad_rdata), .f_rlast(d_rlast),
    .f_awvalid(d_awvalid), .f_awready(d_awready), .f_awaddr(ad_awaddr), .f_awlen(ad_awlen),
    .f_wvalid(d_wvalid), .f_wready(d_wready), .f_wdata(ad_wdata), .f_wlast(d_wlast),
    .f_irq_i(irq_raw), .f_irq_o(io_irq), .err_o(adapter_err),
    .m_awid(x_awid), .m_awaddr(x_awaddr), .m_awlen(x_awlen), .m_awsize(x_awsize), .m_awburst(x_awburst),
    .m_awvalid(x_awvalid), .m_awready(x_awready),
    .m_wdata(x_wdata), .m_wstrb(x_wstrb), .m_wlast(x_wlast), .m_wvalid(x_wvalid), .m_wready(x_wready),
    .m_bid(x_bid), .m_bresp(x_bresp), .m_bvalid(x_bvalid), .m_bready(x_bready),
    .m_arid(x_arid), .m_araddr(x_araddr), .m_arlen(x_arlen), .m_arsize(x_arsize), .m_arburst(x_arburst),
    .m_arvalid(x_arvalid), .m_arready(x_arready),
    .m_rid(x_rid), .m_rdata(x_rdata), .m_rresp(x_rresp), .m_rlast(x_rlast), .m_rvalid(x_rvalid), .m_rready(x_rready)
  );


  axi4_arb2 u_arb (
    .clk(clk), .rst_n(rst_n),
    .m0_awvalid(p_awvalid), .m0_awready(p_awready), .m0_awaddr(p_awaddr), .m0_awid(p_awid), .m0_awlen(p_awlen),
    .m0_awsize(p_awsize), .m0_awburst(p_awburst), .m0_awlock(1'b0), .m0_awcache(4'b0), .m0_awprot(3'b0), .m0_awqos(4'b0), .m0_awregion(4'b0),
    .m0_wvalid(p_wvalid), .m0_wready(p_wready), .m0_wdata(p_wdata), .m0_wstrb(p_wstrb), .m0_wlast(p_wlast),
    .m0_bvalid(p_bvalid), .m0_bready(p_bready), .m0_bid(p_bid), .m0_bresp(p_bresp),
    .m0_arvalid(p_arvalid), .m0_arready(p_arready), .m0_araddr(p_araddr), .m0_arid(p_arid), .m0_arlen(p_arlen),
    .m0_arsize(p_arsize), .m0_arburst(p_arburst), .m0_arlock(1'b0), .m0_arcache(4'b0), .m0_arprot(3'b0), .m0_arqos(4'b0), .m0_arregion(4'b0),
    .m0_rvalid(p_rvalid), .m0_rready(p_rready), .m0_rdata(p_rdata), .m0_rid(p_rid), .m0_rresp(p_rresp), .m0_rlast(p_rlast),
    .m1_awvalid(x_awvalid), .m1_awready(x_awready), .m1_awaddr(x_awaddr), .m1_awid(x_awid), .m1_awlen(x_awlen),
    .m1_awsize(x_awsize), .m1_awburst(x_awburst),
    .m1_wvalid(x_wvalid), .m1_wready(x_wready), .m1_wdata(x_wdata), .m1_wstrb(x_wstrb), .m1_wlast(x_wlast),
    .m1_bvalid(x_bvalid), .m1_bready(x_bready), .m1_bid(x_bid), .m1_bresp(x_bresp),
    .m1_arvalid(x_arvalid), .m1_arready(x_arready), .m1_araddr(x_araddr), .m1_arid(x_arid), .m1_arlen(x_arlen),
    .m1_arsize(x_arsize), .m1_arburst(x_arburst),
    .m1_rvalid(x_rvalid), .m1_rready(x_rready), .m1_rdata(x_rdata), .m1_rid(x_rid), .m1_rresp(x_rresp), .m1_rlast(x_rlast),
    .s_awvalid(a_awvalid), .s_awready(a_awready), .s_awaddr(a_awaddr), .s_awid(a_awid), .s_awlen(a_awlen),
    .s_awsize(a_awsize), .s_awburst(a_awburst), .s_awlock(), .s_awcache(), .s_awprot(), .s_awqos(), .s_awregion(),
    .s_wvalid(a_wvalid), .s_wready(a_wready), .s_wdata(a_wdata), .s_wstrb(a_wstrb), .s_wlast(a_wlast),
    .s_bvalid(a_bvalid), .s_bready(a_bready), .s_bid(a_bid), .s_bresp(a_bresp),
    .s_arvalid(a_arvalid), .s_arready(a_arready), .s_araddr(a_araddr), .s_arid(a_arid), .s_arlen(a_arlen),
    .s_arsize(a_arsize), .s_arburst(a_arburst), .s_arlock(), .s_arcache(), .s_arprot(), .s_arqos(), .s_arregion(),
    .s_rvalid(a_rvalid), .s_rready(a_rready), .s_rdata(a_rdata), .s_rid(a_rid), .s_rresp(a_rresp), .s_rlast(a_rlast)
  );

  // ---------------------------------------------------------------------------
  // PS-like master (m0): random bursts in a private region, with read-back checking.
  // Runs concurrently with the FSA when +PS=<iterations> is given.
  // ---------------------------------------------------------------------------
  int ps_iters, ps_errors, ps_done, ps_ops;
  logic [7:0] ps_shadow [0:1023];
  bit         ps_known  [0:1023];
  localparam logic [31:0] PS_BASE = 32'h2007_0000;       // mem index 0x70000.. (not used by the FSA)

  initial begin
    p_awvalid = 0; p_wvalid = 0; p_bready = 0; p_arvalid = 0; p_rready = 0;
    p_awaddr = 0; p_awid = 0; p_awlen = 0; p_awsize = 3'd2; p_awburst = 2'b01;
    p_araddr = 0; p_arid = 0; p_arlen = 0; p_arsize = 3'd2; p_arburst = 2'b01;
    p_wdata = 0; p_wstrb = 4'hF; p_wlast = 0;
    ps_errors = 0; ps_done = 0; ps_ops = 0;
    for (int i = 0; i < 1024; i++) begin ps_known[i] = 0; ps_shadow[i] = 0; end
    if (!$value$plusargs("PS=%d", ps_iters)) ps_iters = 0;
    wait (rst_n === 1'b1);
    repeat (50) @(posedge clk);
    for (int it = 0; it < ps_iters; it++) begin
      int len, off, id;
      bit wr;
      wr  = ($urandom_range(2,0) != 0);
      len = $urandom_range(7,0) + 1;            // beats
      off = $urandom_range(200,0) * 4;          // byte offset (4B aligned), < 1 KB incl. burst
      id  = $urandom_range(7,0);
      repeat ($urandom_range(30,0)) @(posedge clk);
      if (wr) begin
        // AW and first W together (like a Zynq HPM master)
        @(posedge clk);
        p_awvalid <= 1; p_awaddr <= PS_BASE + off; p_awid <= id; p_awlen <= len-1;
        for (int b = 0; b < len; b++) begin
          logic [31:0] d;
          d = $urandom();
          p_wvalid <= 1; p_wdata <= d; p_wlast <= (b == len-1);
          fork
            begin : wait_w
              do @(posedge clk); while (!p_wready);
            end
            begin : wait_aw
              if (b == 0) begin do @(posedge clk); while (!p_awready); p_awvalid <= 0; end
            end
          join
          for (int k = 0; k < 4; k++) begin ps_shadow[off+b*4+k] = d[8*k +: 8]; ps_known[off+b*4+k] = 1; end
        end
        p_wvalid <= 0; p_wlast <= 0; p_bready <= 1;
        do @(posedge clk); while (!p_bvalid);
        p_bready <= 0;
        if (p_bid !== id[3:0]) begin ps_errors++; $display("PS: bid %0d != %0d", p_bid, id); end
        if (p_bresp !== 2'b00) begin ps_errors++; $display("PS: bresp %0d", p_bresp); end
      end else begin
        @(posedge clk);
        p_arvalid <= 1; p_araddr <= PS_BASE + off; p_arid <= id; p_arlen <= len-1; p_rready <= 1;
        do @(posedge clk); while (!p_arready);
        p_arvalid <= 0;
        for (int b = 0; b < len; b++) begin
          do @(posedge clk); while (!p_rvalid);
          for (int k = 0; k < 4; k++)
            if (ps_known[off+b*4+k] && p_rdata[8*k +: 8] !== ps_shadow[off+b*4+k]) begin
              ps_errors++; $display("PS: read mismatch off=%0d beat=%0d byte=%0d got=%02x exp=%02x", off, b, k, p_rdata[8*k +: 8], ps_shadow[off+b*4+k]);
            end
          if (p_rid !== id[3:0]) begin ps_errors++; $display("PS: rid mismatch"); end
          if (p_rlast !== (b == len-1)) begin ps_errors++; $display("PS: rlast mismatch beat %0d/%0d", b, len); end
        end
        p_rready <= 0;
      end
      ps_ops++;
    end
    ps_done = 1;
  end


  // optional handshake trace of the arbitrated port (+PSDBG=1)
  int psdbg;
  initial if (!$value$plusargs("PSDBG=%d", psdbg)) psdbg = 0;
  always @(posedge clk) if (psdbg && rst_n) begin
    if (p_awvalid && p_awready) $display("[%0t] PS  AW id=%0d len=%0d addr=%08x owner=%0d", $time, p_awid, p_awlen, p_awaddr, u_arb.owner);
    if (p_arvalid && p_arready) $display("[%0t] PS  AR id=%0d len=%0d addr=%08x owner=%0d", $time, p_arid, p_arlen, p_araddr, u_arb.owner);
    if (p_rvalid && p_rready)   $display("[%0t] PS  R  id=%0d last=%0d", $time, p_rid, p_rlast);
    if (p_bvalid && p_bready)   $display("[%0t] PS  B  id=%0d", $time, p_bid);
    if (a_arvalid && a_arready) $display("[%0t]  S  AR id=%0d len=%0d owner=%0d rd_out=%0d", $time, a_arid, a_arlen, u_arb.owner, u_arb.rd_out);
    if (a_rvalid && a_rready && a_rlast) $display("[%0t]  S  R last id=%0d owner=%0d", $time, a_rid, u_arb.owner);
  end

  int lat_max;                 // +LAT: max random wait (cycles) on every ready / data beat
  int ooo;                     // +OOO=1: return read data out of order across ids
  int rd_id_out [16];          // outstanding requests per AXI id (TL-UL source must be unique)
  int wr_id_out [16];
  initial begin
    if (!$value$plusargs("OOO=%d", ooo)) ooo = 0;
    for (int i = 0; i < 16; i++) begin rd_id_out[i] = 0; wr_id_out[i] = 0; end
  end
  always @(posedge clk) if (rst_n) begin
    if (a_arvalid && a_arready) begin
      if (u_arb.owner == 1 && a_arlen != 0) $error("slave: adapter issued a read burst (len=%0d); only single beats are safe", a_arlen);
      if (rd_id_out[a_arid] != 0 || wr_id_out[a_arid] != 0) $error("slave: AR id %0d already outstanding (TL source clash)", a_arid);
      rd_id_out[a_arid] = rd_id_out[a_arid] + 1;
    end
    if (a_rvalid && a_rready && a_rlast) rd_id_out[a_rid] = rd_id_out[a_rid] - 1;
    if (a_awvalid && a_awready) begin
      if (u_arb.owner == 1 && a_awlen != 0) $error("slave: adapter issued a write burst (len=%0d); only single beats are safe", a_awlen);
      if (rd_id_out[a_awid] != 0 || wr_id_out[a_awid] != 0) $error("slave: AW id %0d already outstanding (TL source clash)", a_awid);
      wr_id_out[a_awid] = wr_id_out[a_awid] + 1;
    end
    if (a_bvalid && a_bready) wr_id_out[a_bid] = wr_id_out[a_bid] - 1;
  end
  int seed;
  initial begin
    if (!$value$plusargs("LAT=%d", lat_max)) lat_max = 0;
    if (!$value$plusargs("SEED=%d", seed)) seed = 1;
  end

  function automatic int rnd_wait();
    if (lat_max == 0) rnd_wait = 0;
    else rnd_wait = $urandom_range(lat_max, 0);
  endfunction

  // ---- read side ----
  typedef struct { logic [3:0] id; logic [31:0] addr; int len; } rq_t;
  rq_t rq[$];
  int  ar_cool, r_cool;
  int  rbeat;
  bit  r_active;
  rq_t r_cur;
  int  n_rd_beats, n_wr_beats, n_rd_req, n_wr_req;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      a_arready <= 0; a_rvalid <= 0; a_rlast <= 0; a_rdata <= 0; a_rid <= 0; a_rresp <= 0;
      rq.delete(); ar_cool = 0; r_cool = 0; r_active = 0; rbeat = 0;
      n_rd_beats = 0; n_rd_req = 0;
    end else begin
      // AR accept with random back-pressure
      if (a_arvalid && a_arready) begin
        rq_t t; t.id = a_arid; t.addr = a_araddr; t.len = a_arlen + 1;
        if (a_arsize != 3'd2 || a_arburst != 2'b01) $error("slave: unexpected AR size/burst");
        rq.push_back(t); n_rd_req++;
        ar_cool = rnd_wait();
        a_arready <= 0;
      end else if (!a_arready) begin
        if (ar_cool > 0) ar_cool--; else a_arready <= 1;
      end
      // R data
      if (a_rvalid && a_rready) begin
        a_rvalid <= 0; a_rlast <= 0;
        rbeat++; n_rd_beats++;
        if (rbeat == r_cur.len) r_active = 0;
        r_cool = rnd_wait();
      end else if (!a_rvalid) begin
        if (r_cool > 0) r_cool--;
        else if (!r_active && rq.size() > 0) begin
          if (ooo != 0 && rq.size() > 1) begin
            int pick; pick = $urandom_range(rq.size()-1, 0);
            r_cur = rq[pick]; rq.delete(pick);
          end else r_cur = rq.pop_front();
          r_active = 1; rbeat = 0; r_cool = rnd_wait();
        end else if (r_active) begin
          logic [19:0] i;
          i = r_cur.addr[19:0] + rbeat*4;
          a_rvalid <= 1; a_rid <= r_cur.id; a_rresp <= 0;
          a_rdata  <= {mem[i+3], mem[i+2], mem[i+1], mem[i]};
          a_rlast  <= (rbeat == r_cur.len - 1);
        end
      end
    end
  end

  // ---- write side ----
  typedef struct { logic [3:0] id; logic [31:0] addr; int len; } wq_t;
  wq_t awq[$];
  logic [3:0] bq[$];
  int  aw_cool, w_cool, b_cool, wbeat;
  bit  w_active;
  wq_t w_cur;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      a_awready <= 0; a_wready <= 0; a_bvalid <= 0; a_bid <= 0; a_bresp <= 0;
      awq.delete(); bq.delete(); aw_cool = 0; w_cool = 0; b_cool = 0; w_active = 0; wbeat = 0;
      n_wr_beats = 0; n_wr_req = 0;
    end else begin
      if (a_awvalid && a_awready) begin
        wq_t t; t.id = a_awid; t.addr = a_awaddr; t.len = a_awlen + 1;
        if (a_awsize != 3'd2 || a_awburst != 2'b01) $error("slave: unexpected AW size/burst");
        awq.push_back(t); n_wr_req++;
        aw_cool = rnd_wait(); a_awready <= 0;
      end else if (!a_awready) begin
        if (aw_cool > 0) aw_cool--; else a_awready <= 1;
      end

      // W accept (only when an AW is known)
      if (a_wvalid && a_wready) begin
        logic [19:0] i;
        i = w_cur.addr[19:0] + wbeat*4;
        for (int b = 0; b < 4; b++) if (a_wstrb[b]) mem[i+b] = a_wdata[8*b +: 8];
        wbeat++; n_wr_beats++;
        if (a_wlast != (wbeat == w_cur.len)) $error("slave: wlast mismatch (beat %0d of %0d)", wbeat, w_cur.len);
        if (wbeat == w_cur.len) begin w_active = 0; bq.push_back(w_cur.id); end
        w_cool = rnd_wait(); a_wready <= 0;
      end else if (!a_wready) begin
        if (w_cool > 0) w_cool--;
        else begin
          if (!w_active && awq.size() > 0) begin w_cur = awq.pop_front(); w_active = 1; wbeat = 0; end
          if (w_active) a_wready <= 1;
        end
      end

      // B
      if (a_bvalid && a_bready) begin a_bvalid <= 0; b_cool = rnd_wait(); end
      else if (!a_bvalid) begin
        if (b_cool > 0) b_cool--;
        else if (bq.size() > 0) begin a_bvalid <= 1; a_bid <= bq.pop_front(); a_bresp <= 0; end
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
  int nkt, st_dly, g_fl, ls_fl, post_dly, raw_irq;
  wire irq_sel = raw_irq ? irq_raw : io_irq;   // +RAWIRQ=1: negative control, bypass the adapter's write-complete gate

  task automatic wait_irq(input int timeout_ns, input string tag);
    bit to;
    begin
      to = 0;
      fork : irqw
        begin wait (irq_sel == 1'b1); disable irqw; end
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
    if (!$value$plusargs("POST=%d", post_dly)) post_dly = 200;
    if (!$value$plusargs("RAWIRQ=%d", raw_irq)) raw_irq = 0;
    if (nkt < 1) nkt = 1;
    if (nkt > NKT_MAX) nkt = NKT_MAX;
    $display("=== adapter GEMM: NKT=%0d STDLY=%0d GFL=%0d LSFL=%0d ===", nkt, st_dly, g_fl, ls_fl);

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
      begin wait (irq_sel == 1'b0); disable wlow; end
      begin #1000; disable wlow; end
    join
    push_dma_s(4'h1, 1'b1, 6'd0, 5'h1, C_ADDR, 10'd32, 32'd32, 9'd8, 2, 1'b0, 0, 1'b1, 1);
    push_fence(1, 1, 1);
    wait_irq(2_000_000, "phase 2 (store)");
    repeat (post_dly) @(posedge clk);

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
      if (ps_iters > 0) begin wait (ps_done); $display("PS RESULT: %0s (%0d ops, %0d errors)", ps_errors == 0 ? "PASS" : "FAIL", ps_ops, ps_errors); end
      $display("RESULT NKT=%0d LAT=%0d : %s (%0d mismatches / 64)  rd_req=%0d rd_beats=%0d wr_req=%0d wr_beats=%0d adapter_err=%0d",
               nkt, lat_max, (bad == 0 && !adapter_err) ? "PASS" : "FAIL", bad, n_rd_req, n_rd_beats, n_wr_req, n_wr_beats, adapter_err);
    end
    $finish;
  end

endmodule
