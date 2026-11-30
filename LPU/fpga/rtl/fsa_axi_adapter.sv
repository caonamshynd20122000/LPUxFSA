// fsa_axi_adapter.sv
//
// Adapts the EIGHT bare AXI4 DMA channels of AXI4FSA (64-bit data, no id/size/
// burst/strobe, no B handshake) into ONE full AXI4 master with 32-bit data,
// suitable for the Chisel subsystem's `debug_host` port (Axi2TLUL, 32-bit).
//
//   * Channels: 8 channels (matches AXI4FSA auto_dma_out_0..7).
//   * Beat Width: 64-bit data width per beat (matches AXI4FSA [63:0]).
//   * Serialization: Each 64-bit beat is split into TWO single-beat 32-bit
//     transfers (+0, +4 bytes), advancing +8 bytes per beat.
//   * Read Assembly: 2 collected 32-bit words form one 64-bit beat {w1, w0}.

module fsa_axi_adapter #(
  parameter int WDEPTH     = 32,   // write-data FIFO depth per channel, in 64-bit beats (power of 2)
  parameter int RD_ID_BASE = 2,
  parameter int N_RD_ID    = 8,
  parameter int WR_ID_BASE = 10,
  parameter int N_WR_ID    = 6
) (
  input  logic        clk,
  input  logic        rst_n,

  // ---------------- FSA side (8 channels, 64-bit) ----------------
  input  logic [7:0]         f_arvalid,
  output logic [7:0]         f_arready,
  input  logic [7:0][31:0]   f_araddr,
  input  logic [7:0][7:0]    f_arlen,
  output logic [7:0]         f_rvalid,
  input  logic [7:0]         f_rready,
  output logic [7:0][63:0]   f_rdata,
  output logic [7:0]         f_rlast,
  input  logic [7:0]         f_awvalid,
  output logic [7:0]         f_awready,
  input  logic [7:0][31:0]   f_awaddr,
  input  logic [7:0][7:0]    f_awlen,
  input  logic [7:0]         f_wvalid,
  output logic [7:0]         f_wready,
  input  logic [7:0][63:0]   f_wdata,
  input  logic [7:0]         f_wlast,

  input  logic        f_irq_i,
  output logic        f_irq_o,
  output logic        err_o,          // sticky: any non-OKAY response seen

  // ---------------- downstream AXI4 master (32-bit, single-beat) ----------------
  output logic [3:0]  m_awid,
  output logic [31:0] m_awaddr,
  output logic [7:0]  m_awlen,
  output logic [2:0]  m_awsize,
  output logic [1:0]  m_awburst,
  output logic        m_awvalid,
  input  logic        m_awready,
  output logic [31:0] m_wdata,
  output logic [3:0]  m_wstrb,
  output logic        m_wlast,
  output logic        m_wvalid,
  input  logic        m_wready,
  input  logic [3:0]  m_bid,
  input  logic [1:0]  m_bresp,
  input  logic        m_bvalid,
  output logic        m_bready,
  output logic [3:0]  m_arid,
  output logic [31:0] m_araddr,
  output logic [7:0]  m_arlen,
  output logic [2:0]  m_arsize,
  output logic [1:0]  m_arburst,
  output logic        m_arvalid,
  input  logic        m_arready,
  input  logic [3:0]  m_rid,
  input  logic [31:0] m_rdata,
  input  logic [1:0]  m_rresp,
  input  logic        m_rlast,
  input  logic        m_rvalid,
  output logic        m_rready
);

  localparam int MAXB = 16;                // max 64-bit beats per read request (128 bytes)
  localparam int MAXW = 2 * MAXB;          // 32-bit words per read request (32 words)
  localparam int WPTR = $clog2(WDEPTH);

  assign m_awsize  = 3'd2;      // 4 bytes
  assign m_awburst = 2'b01;     // INCR
  assign m_awlen   = 8'd0;      // single beat
  assign m_arsize  = 3'd2;
  assign m_arburst = 2'b01;
  assign m_arlen   = 8'd0;
  assign m_wstrb   = 4'hF;
  assign m_wlast   = 1'b1;
  assign m_bready  = 1'b1;
  assign m_rready  = 1'b1;      // every word has its own buffer slot

  logic err_q;
  assign err_o = err_q;

  // ==========================================================================
  // Read path (8 Channels, 64-bit Beats)
  // ==========================================================================
  logic [7:0]        rd_busy;            // request accepted, last R beat not yet delivered
  logic [7:0][31:0]  rd_addr;
  logic [7:0][7:0]   rd_len;             // 64-bit beats - 1
  logic [7:0][5:0]   rd_nxt;             // next 32-bit word index to issue (0..32)
  logic [7:0][4:0]   rd_dp;              // next 64-bit beat to deliver (0..16)
  logic [2:0]        ar_ptr;             // 3-bit pointer for 8 channels

  (* ram_style = "distributed" *) logic [31:0]       rw_data  [8][MAXW];
  logic [MAXW-1:0]   rw_valid [8];

  logic [N_RD_ID-1:0]        rd_id_busy;
  logic [2:0]                rid_ch   [N_RD_ID]; // 3-bit channel ID
  logic [4:0]                rid_word [N_RD_ID]; // 5-bit word index (0..31)

  logic [7:0]         ro_valid;
  logic [7:0][63:0]   ro_data;
  logic [7:0]         ro_last;

  assign f_arready = ~rd_busy;
  assign f_rvalid  = ro_valid;
  assign f_rdata   = ro_data;
  assign f_rlast   = ro_last;

  // channels that still have words to issue (each 64-bit beat has 2 32-bit words)
  logic [7:0] rd_pend;
  always_comb begin
    for (int c = 0; c < 8; c++)
      rd_pend[c] = rd_busy[c] && (int'(rd_nxt[c]) < 2 * (int'(rd_len[c]) + 1));
  end

  // free read id
  logic                       rid_free_v;
  logic [$clog2(N_RD_ID)-1:0] rid_free;
  always_comb begin
    rid_free_v = 1'b0;
    rid_free   = '0;
    for (int i = 0; i < N_RD_ID; i++) begin
      if (!rid_free_v && !rd_id_busy[i]) begin rid_free_v = 1'b1; rid_free = i[$clog2(N_RD_ID)-1:0]; end
    end
  end

  // round-robin selection of the next channel to issue a word for (8 channels)
  logic       ar_sel_v;
  logic [2:0] ar_sel;
  always_comb begin
    ar_sel_v = 1'b0;
    ar_sel   = 3'd0;
    for (int k = 0; k < 8; k++) begin
      logic [2:0] idx;
      idx = ar_ptr + 3'(k);
      if (!ar_sel_v && rd_pend[idx]) begin
        ar_sel_v = 1'b1;
        ar_sel   = idx;
      end
    end
  end

  wire [$clog2(N_RD_ID)-1:0] r_idx = $clog2(N_RD_ID)'(m_rid - 4'(RD_ID_BASE));
  wire                       r_ok  = (int'(m_rid) >= RD_ID_BASE) && (int'(m_rid) < RD_ID_BASE + N_RD_ID);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      rd_busy    <= '0;
      rd_nxt     <= '0;
      rd_dp      <= '0;
      ar_ptr     <= '0;
      m_arvalid  <= 1'b0;
      m_araddr   <= '0;
      m_arid     <= '0;
      rd_id_busy <= '0;
      ro_valid   <= '0;
      ro_last    <= '0;
      ro_data    <= '0;
      rd_addr    <= '0;
      rd_len     <= '0;
      for (int c = 0; c < 8; c++) rw_valid[c] <= '0;
    end else begin
      // ---- accept AR from the FSA ----
      for (int c = 0; c < 8; c++) begin
        if (f_arvalid[c] && f_arready[c]) begin
          rd_busy[c]  <= 1'b1;
          rd_addr[c]  <= f_araddr[c];
          rd_len[c]   <= f_arlen[c];
          rd_nxt[c]   <= '0;
          rd_dp[c]    <= '0;
          rw_valid[c] <= '0;
        end
      end

      // ---- issue one single-beat read downstream ----
      if (m_arvalid) begin
        if (m_arready) m_arvalid <= 1'b0;
      end else if (ar_sel_v && rid_free_v) begin
        m_arvalid              <= 1'b1;
        m_araddr               <= rd_addr[ar_sel] + 32'(rd_nxt[ar_sel]) * 32'd4;
        m_arid                 <= 4'(RD_ID_BASE) + 4'(rid_free);
        rid_ch[rid_free]       <= ar_sel;
        rid_word[rid_free]     <= rd_nxt[ar_sel][4:0];
        rd_id_busy[rid_free]   <= 1'b1;
        rd_nxt[ar_sel]         <= rd_nxt[ar_sel] + 6'd1;
        ar_ptr                 <= ar_sel + 3'd1;
      end

      // ---- collect R words (any order across ids) ----
      if (m_rvalid && r_ok) begin
        rw_data[rid_ch[r_idx]][rid_word[r_idx]]  <= m_rdata;
        rw_valid[rid_ch[r_idx]][rid_word[r_idx]] <= 1'b1;
        rd_id_busy[r_idx]                        <= 1'b0;
      end

      // ---- build in-order 64-bit beats (2 words) and deliver to the FSA ----
      for (int c = 0; c < 8; c++) begin
        int dp_w;
        dp_w = 2 * int'(rd_dp[c]);

        if (ro_valid[c] && f_rready[c]) begin
          ro_valid[c] <= 1'b0;
          if (ro_last[c]) rd_busy[c] <= 1'b0;
        end else if (!ro_valid[c] && rd_busy[c]
                     && (int'(rd_dp[c]) <= int'(rd_len[c]))
                     && (dp_w + 1 < MAXW)
                     && rw_valid[c][dp_w] && rw_valid[c][dp_w + 1]) begin
          ro_data[c]  <= {rw_data[c][dp_w + 1], rw_data[c][dp_w]};
          ro_last[c]  <= (int'(rd_dp[c]) == int'(rd_len[c]));
          ro_valid[c] <= 1'b1;
          rd_dp[c]    <= rd_dp[c] + 5'd1;
        end
      end
    end
  end

  // ==========================================================================
  // Write path (8 Channels, 64-bit Beats)
  // ==========================================================================
  logic [3:0][31:0] awq_addr [8];
  logic [3:0][7:0]  awq_len  [8];
  logic [2:0]       awq_cnt  [8];
  logic [1:0]       awq_rp   [8];
  logic [1:0]       awq_wp   [8];

  (* ram_style = "distributed" *) logic [63:0]      wq_data  [8][WDEPTH];
  logic [WPTR:0]    wq_cnt   [8];
  logic [WPTR-1:0]  wq_rp    [8];
  logic [WPTR-1:0]  wq_wp    [8];
  logic [7:0]       wq_bursts[8];

  for (genvar c = 0; c < 8; c++) begin : g_fifo_flags
    assign f_awready[c] = (awq_cnt[c] != 3'd4);
    assign f_wready[c]  = (wq_cnt[c] != (WPTR+1)'(WDEPTH));
  end

  typedef enum logic [1:0] {W_IDLE, W_ISSUE, W_WAIT} wstate_t;
  wstate_t     wst;
  logic [2:0]  w_ch;                  // 3-bit channel index
  logic [2:0]  w_ptr;                 // round-robin pointer
  logic        w_sub;                 // 0..1: sub-word index of the current 64-bit beat
  logic [31:0] w_base;                // address of the current 64-bit beat
  logic [8:0]  w_beats_left;          // 64-bit beats still to send
  logic        w_aw_pend, w_w_pend;   // current word: AW / W not yet accepted

  logic [N_WR_ID-1:0] wr_id_busy;
  logic [7:0]         wr_resp_pending;

  logic                       wid_free_v;
  logic [$clog2(N_WR_ID)-1:0] wid_free;
  always_comb begin
    wid_free_v = 1'b0;
    wid_free   = '0;
    for (int i = 0; i < N_WR_ID; i++) begin
      if (!wid_free_v && !wr_id_busy[i]) begin wid_free_v = 1'b1; wid_free = i[$clog2(N_WR_ID)-1:0]; end
    end
  end

  // pick next channel with a ready-to-send burst (8 channels)
  logic       w_sel_v;
  logic [2:0] w_sel;
  always_comb begin
    w_sel_v = 1'b0;
    w_sel   = 3'd0;
    for (int k = 0; k < 8; k++) begin
      logic [2:0] idx;
      idx = w_ptr + 3'(k);
      if (!w_sel_v && awq_cnt[idx] != 3'd0 && wq_bursts[idx] != 8'd0) begin
        w_sel_v = 1'b1;
        w_sel   = idx;
      end
    end
  end

  wire [63:0]  w_head = wq_data[w_ch][wq_rp[w_ch]];
  wire         w_word_done = !w_aw_pend && !w_w_pend;
  wire [$clog2(N_WR_ID)-1:0] b_idx = $clog2(N_WR_ID)'(m_bid - 4'(WR_ID_BASE));
  wire                       b_ok  = (int'(m_bid) >= WR_ID_BASE) && (int'(m_bid) < WR_ID_BASE + N_WR_ID);

  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (int c = 0; c < 8; c++) begin
        awq_cnt[c] <= '0; awq_rp[c] <= '0; awq_wp[c] <= '0;
        wq_cnt[c]  <= '0; wq_rp[c]  <= '0; wq_wp[c]  <= '0;
        wq_bursts[c] <= '0;
      end
      wst             <= W_IDLE;
      w_ch            <= '0;
      w_ptr           <= '0;
      w_sub           <= 1'b0;
      w_base          <= '0;
      w_beats_left    <= '0;
      w_aw_pend       <= 1'b0;
      w_w_pend        <= 1'b0;
      wr_id_busy      <= '0;
      wr_resp_pending <= '0;
      m_awvalid       <= 1'b0;
      m_awaddr        <= '0;
      m_awid          <= '0;
      m_wvalid        <= 1'b0;
      m_wdata         <= '0;
      err_q           <= 1'b0;
    end else begin
      // ---- accept AW / W from the FSA ----
      for (int c = 0; c < 8; c++) begin
        logic aw_push, w_push, aw_pop, w_pop, burst_done;
        aw_push    = f_awvalid[c] && f_awready[c];
        w_push     = f_wvalid[c]  && f_wready[c];
        aw_pop     = (wst == W_IDLE) && w_sel_v && (w_sel == 3'(c));
        // a 64-bit beat leaves the FIFO when its 2nd word (w_sub == 1) has been accepted downstream
        w_pop      = (wst == W_WAIT) && w_word_done && (w_sub == 1'b1) && (w_ch == 3'(c));
        burst_done = w_pop && (w_beats_left == 9'd1);

        if (aw_push) begin
          awq_addr[c][awq_wp[c]] <= f_awaddr[c];
          awq_len[c][awq_wp[c]]  <= f_awlen[c];
          awq_wp[c]              <= awq_wp[c] + 2'd1;
        end
        if (aw_pop) awq_rp[c] <= awq_rp[c] + 2'd1;
        awq_cnt[c] <= awq_cnt[c] + {2'b0, aw_push} - {2'b0, aw_pop};

        if (w_push) begin
          wq_data[c][wq_wp[c]] <= f_wdata[c];
          wq_wp[c]             <= wq_wp[c] + 1'b1;
        end
        if (w_pop) wq_rp[c] <= wq_rp[c] + 1'b1;
        wq_cnt[c] <= wq_cnt[c] + {{WPTR{1'b0}}, w_push} - {{WPTR{1'b0}}, w_pop};

        wq_bursts[c] <= wq_bursts[c] + {7'b0, (w_push && f_wlast[c])} - {7'b0, burst_done};
      end

      // ---- downstream AW / W handshakes ----
      if (m_awvalid && m_awready) begin
        m_awvalid       <= 1'b0;
        w_aw_pend       <= 1'b0;
        wr_resp_pending <= wr_resp_pending + 8'd1;
      end
      if (m_wvalid && m_wready) begin
        m_wvalid  <= 1'b0;
        w_w_pend  <= 1'b0;
      end

      // ---- write FSM (splits 64-bit into 2x 32-bit words) ----
      case (wst)
        W_IDLE: begin
          if (w_sel_v) begin
            w_ch         <= w_sel;
            w_ptr        <= w_sel + 3'd1;
            w_base       <= awq_addr[w_sel][awq_rp[w_sel]];
            w_beats_left <= {1'b0, awq_len[w_sel][awq_rp[w_sel]]} + 9'd1;
            w_sub        <= 1'b0;
            wst          <= W_ISSUE;
          end
        end
        W_ISSUE: begin
          if (wid_free_v) begin
            m_awvalid             <= 1'b1;
            m_awaddr              <= w_base + {29'd0, w_sub, 2'b00}; // +0, +4
            m_awid                <= 4'(WR_ID_BASE) + 4'(wid_free);
            m_wvalid              <= 1'b1;
            m_wdata               <= w_sub ? w_head[63:32] : w_head[31:0];
            wr_id_busy[wid_free]  <= 1'b1;
            w_aw_pend             <= 1'b1;
            w_w_pend              <= 1'b1;
            wst                   <= W_WAIT;
          end
        end
        W_WAIT: begin
          if (w_word_done) begin
            if (!w_sub) begin
              w_sub <= 1'b1;
              wst   <= W_ISSUE;
            end else begin
              w_sub        <= 1'b0;
              w_base       <= w_base + 32'd8; // advance to next 64-bit beat
              w_beats_left <= w_beats_left - 9'd1;
              wst          <= (w_beats_left == 9'd1) ? W_IDLE : W_ISSUE;
            end
          end
        end
        default: wst <= W_IDLE;
      endcase

      // ---- B responses: free the id, check status ----
      if (m_bvalid && m_bready) begin
        if (b_ok) wr_id_busy[b_idx] <= 1'b0;
        wr_resp_pending <= wr_resp_pending - 8'd1 + {7'b0, (m_awvalid && m_awready)};
        if (m_bresp != 2'b00) err_q <= 1'b1;
      end
      if (m_rvalid && m_rready && m_rresp != 2'b00) err_q <= 1'b1;
    end
  end

  // ==========================================================================
  // IRQ gate (8 Channels)
  // ==========================================================================
  logic wr_idle;
  always_comb begin
    wr_idle = (wst == W_IDLE) && (wr_resp_pending == 8'd0) && !m_awvalid && !m_wvalid;
    for (int c = 0; c < 8; c++) begin
      if (awq_cnt[c] != 3'd0 || wq_cnt[c] != '0) wr_idle = 1'b0;
    end
  end

  assign f_irq_o = f_irq_i & wr_idle & ~(|rd_busy);

`ifndef SYNTHESIS
  // checks (simulation only)
  always @(posedge clk) if (rst_n) begin
    for (int c = 0; c < 8; c++) begin
      if (f_arvalid[c] && f_arready[c]) begin
        if (f_araddr[c][2:0] != 3'b000) $error("fsa_axi_adapter: ch%0d AR addr %08x not 8B aligned", c, f_araddr[c]);
        if (int'(f_arlen[c]) + 1 > MAXB) $error("fsa_axi_adapter: ch%0d AR burst %0d beats > MAXB", c, int'(f_arlen[c]) + 1);
      end
      if (f_awvalid[c] && f_awready[c]) begin
        if (f_awaddr[c][2:0] != 3'b000) $error("fsa_axi_adapter: ch%0d AW addr %08x not 8B aligned", c, f_awaddr[c]);
        if (int'(f_awlen[c]) + 1 > WDEPTH) $error("fsa_axi_adapter: ch%0d AW burst %0d beats > WDEPTH", c, int'(f_awlen[c]) + 1);
      end
    end
    if (m_rvalid && !r_ok) $error("fsa_axi_adapter: unexpected R id %0d", m_rid);
    if (m_bvalid && !b_ok) $error("fsa_axi_adapter: unexpected B id %0d", m_bid);
  end
`endif

endmodule
