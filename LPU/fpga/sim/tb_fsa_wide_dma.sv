// tb_fsa_wide_dma.sv — Step 1 comprehensive unit & AXI4 protocol stress testbench for fsa_wide_dma:
//   - Continuous AXI4 stability assertions on ALL 4x DDR4 + 1x SRAM master ports (VALID=1 && READY=0
//     must never drop VALID or change ID/ADDR/LEN/SIZE/BURST/DATA/STRB/LAST).
//   - TEST 1: 8-channel staggered DDR4 reads  (arlen=3)  with random backpressure (stresses ar_lock).
//   - TEST 2: 8-channel staggered DDR4 writes (awlen=3)  with random backpressure (stresses aw_lock + w_ord_fifo).
//   - TEST 3: 8-channel staggered SRAM reads  (arlen=3 & arlen=0) with random backpressure (stresses rd_lock).
//   - TEST 4: 8-channel concurrent SRAM writes (awlen=15, 128B) with random backpressure + wr_pending IRQ gating.
//   - TEST 5: Single-beat SRAM write (awlen=0, even & odd addr[3]) where WLAST fires BEFORE AWREADY
//             (directly tests WTX_DATA -> WTX_AW -> WTX_IDLE fix & byte-strobe integrity).
`timescale 1ns/1ps

module tb_fsa_wide_dma;
  logic clk = 1'b0;
  always #5 clk = ~clk;

  logic rst_n;

  logic [7:0]       f_arvalid, f_arready, f_rvalid, f_rready, f_rlast;
  logic [7:0][31:0] f_araddr;
  logic [7:0][7:0]  f_arlen;
  logic [7:0][63:0] f_rdata;
  logic [7:0]       f_awvalid, f_awready, f_wvalid, f_wready, f_wlast;
  logic [7:0][31:0] f_awaddr;
  logic [7:0][7:0]  f_awlen;
  logic [7:0][63:0] f_wdata;

  logic f_irq_i, f_irq_o, wr_busy_o;

  logic [3:0]       m_ddr_awvalid, m_ddr_awready, m_ddr_wvalid, m_ddr_wready, m_ddr_wlast;
  logic [3:0][3:0]  m_ddr_awid, m_ddr_bid, m_ddr_arid, m_ddr_rid;
  logic [3:0][31:0] m_ddr_awaddr, m_ddr_araddr;
  logic [3:0][7:0]  m_ddr_awlen, m_ddr_wstrb, m_ddr_arlen;
  logic [3:0][2:0]  m_ddr_awsize, m_ddr_arsize;
  logic [3:0][1:0]  m_ddr_awburst, m_ddr_bresp, m_ddr_arburst, m_ddr_rresp;
  logic [3:0][63:0] m_ddr_wdata, m_ddr_rdata;
  logic [3:0]       m_ddr_bvalid, m_ddr_bready, m_ddr_arvalid, m_ddr_arready, m_ddr_rvalid, m_ddr_rready, m_ddr_rlast;

  logic             m_sram_awvalid, m_sram_awready, m_sram_wvalid, m_sram_wready, m_sram_wlast;
  logic [3:0]       m_sram_awid, m_sram_bid, m_sram_arid, m_sram_rid;
  logic [31:0]      m_sram_awaddr, m_sram_araddr;
  logic [7:0]       m_sram_awlen, m_sram_arlen;
  logic [2:0]       m_sram_awsize, m_sram_arsize;
  logic [1:0]       m_sram_awburst, m_sram_bresp, m_sram_arburst, m_sram_rresp;
  logic [127:0]     m_sram_wdata, m_sram_rdata;
  logic [15:0]      m_sram_wstrb;
  logic             m_sram_bvalid, m_sram_bready, m_sram_arvalid, m_sram_arready, m_sram_rvalid, m_sram_rready, m_sram_rlast;

  fsa_wide_dma dut (.*);

  int errors = 0;
  int ddr_axi_err  [0:3];
  int ddr_axi_chk  [0:3];
  int sram_axi_err = 0;
  int sram_axi_chk = 0;

  function automatic int total_axi_checks();
    return sram_axi_chk + ddr_axi_chk[0] + ddr_axi_chk[1] + ddr_axi_chk[2] + ddr_axi_chk[3];
  endfunction

  function automatic int total_errors();
    return errors + sram_axi_err + ddr_axi_err[0] + ddr_axi_err[1] + ddr_axi_err[2] + ddr_axi_err[3];
  endfunction

  // Deterministic LFSR for reproducible random backpressure
  logic [31:0] lfsr;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) lfsr <= 32'hACE1_1337;
    else        lfsr <= {lfsr[30:0], lfsr[31] ^ lfsr[21] ^ lfsr[1] ^ lfsr[0]};
  end

  logic bp_enable       = 1'b0;
  logic hold_sram_b     = 1'b0;
  logic force_sram_aw0  = 1'b0; // For TEST 5: hold m_sram_awready=0 while m_sram_wready=1

  // =========================================================================
  // Continuous AXI4 Protocol Stability Assertions (ALL 4 DDR4 + 1 SRAM ports)
  // =========================================================================
  genvar ap;
  generate
    for (ap = 0; ap < 4; ap++) begin : gen_ddr_axi_chk
      logic        prev_arvalid, prev_awvalid, prev_wvalid;
      logic [3:0]  prev_arid, prev_awid;
      logic [31:0] prev_araddr, prev_awaddr;
      logic [7:0]  prev_arlen, prev_awlen, prev_wstrb;
      logic [2:0]  prev_arsize, prev_awsize;
      logic [1:0]  prev_arburst, prev_awburst;
      logic [63:0] prev_wdata;
      logic        prev_wlast;

      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          prev_arvalid <= 1'b0; prev_awvalid <= 1'b0; prev_wvalid <= 1'b0;
          ddr_axi_err[ap] <= 0; ddr_axi_chk[ap] <= 0;
        end else begin
          // AR check
          if (prev_arvalid) begin
            ddr_axi_chk[ap] = ddr_axi_chk[ap] + 1;
            if (!m_ddr_arvalid[ap] || m_ddr_arid[ap] !== prev_arid || m_ddr_araddr[ap] !== prev_araddr ||
                m_ddr_arlen[ap] !== prev_arlen || m_ddr_arsize[ap] !== prev_arsize || m_ddr_arburst[ap] !== prev_arburst) begin
              $display("[%0t] AXI4 PROTOCOL VIOLATION on m_ddr[%0d] AR while READY=0!", $time, ap);
              $display("  prev: valid=1 id=%0d addr=%08x len=%0d | now: valid=%0b id=%0d addr=%08x len=%0d",
                       prev_arid, prev_araddr, prev_arlen, m_ddr_arvalid[ap], m_ddr_arid[ap], m_ddr_araddr[ap], m_ddr_arlen[ap]);
              ddr_axi_err[ap] = ddr_axi_err[ap] + 1;
            end
          end
          prev_arvalid <= m_ddr_arvalid[ap] && !m_ddr_arready[ap];
          prev_arid    <= m_ddr_arid[ap];
          prev_araddr  <= m_ddr_araddr[ap];
          prev_arlen   <= m_ddr_arlen[ap];
          prev_arsize  <= m_ddr_arsize[ap];
          prev_arburst <= m_ddr_arburst[ap];

          // AW check
          if (prev_awvalid) begin
            ddr_axi_chk[ap] = ddr_axi_chk[ap] + 1;
            if (!m_ddr_awvalid[ap] || m_ddr_awid[ap] !== prev_awid || m_ddr_awaddr[ap] !== prev_awaddr ||
                m_ddr_awlen[ap] !== prev_awlen || m_ddr_awsize[ap] !== prev_awsize || m_ddr_awburst[ap] !== prev_awburst) begin
              $display("[%0t] AXI4 PROTOCOL VIOLATION on m_ddr[%0d] AW while READY=0!", $time, ap);
              $display("  prev: valid=1 id=%0d addr=%08x len=%0d | now: valid=%0b id=%0d addr=%08x len=%0d",
                       prev_awid, prev_awaddr, prev_awlen, m_ddr_awvalid[ap], m_ddr_awid[ap], m_ddr_awaddr[ap], m_ddr_awlen[ap]);
              ddr_axi_err[ap] = ddr_axi_err[ap] + 1;
            end
          end
          prev_awvalid <= m_ddr_awvalid[ap] && !m_ddr_awready[ap];
          prev_awid    <= m_ddr_awid[ap];
          prev_awaddr  <= m_ddr_awaddr[ap];
          prev_awlen   <= m_ddr_awlen[ap];
          prev_awsize  <= m_ddr_awsize[ap];
          prev_awburst <= m_ddr_awburst[ap];

          // W check
          if (prev_wvalid) begin
            ddr_axi_chk[ap] = ddr_axi_chk[ap] + 1;
            if (!m_ddr_wvalid[ap] || m_ddr_wdata[ap] !== prev_wdata || m_ddr_wstrb[ap] !== prev_wstrb || m_ddr_wlast[ap] !== prev_wlast) begin
              $display("[%0t] AXI4 PROTOCOL VIOLATION on m_ddr[%0d] W while READY=0!", $time, ap);
              ddr_axi_err[ap] = ddr_axi_err[ap] + 1;
            end
          end
          prev_wvalid <= m_ddr_wvalid[ap] && !m_ddr_wready[ap];
          prev_wdata  <= m_ddr_wdata[ap];
          prev_wstrb  <= m_ddr_wstrb[ap];
          prev_wlast  <= m_ddr_wlast[ap];
        end
      end
    end
  endgenerate

  // SRAM master port AXI4 stability assertions
  logic         s_prev_arvalid, s_prev_awvalid, s_prev_wvalid;
  logic [3:0]   s_prev_arid, s_prev_awid;
  logic [31:0]  s_prev_araddr, s_prev_awaddr;
  logic [7:0]   s_prev_arlen, s_prev_awlen;
  logic [2:0]   s_prev_arsize, s_prev_awsize;
  logic [1:0]   s_prev_arburst, s_prev_awburst;
  logic [127:0] s_prev_wdata;
  logic [15:0]  s_prev_wstrb;
  logic         s_prev_wlast;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      s_prev_arvalid <= 1'b0; s_prev_awvalid <= 1'b0; s_prev_wvalid <= 1'b0;
      sram_axi_err <= 0; sram_axi_chk <= 0;
    end else begin
      if (s_prev_arvalid) begin
        sram_axi_chk = sram_axi_chk + 1;
        if (!m_sram_arvalid || m_sram_arid !== s_prev_arid || m_sram_araddr !== s_prev_araddr ||
            m_sram_arlen !== s_prev_arlen || m_sram_arsize !== s_prev_arsize || m_sram_arburst !== s_prev_arburst) begin
          $display("[%0t] AXI4 PROTOCOL VIOLATION on m_sram AR while READY=0!", $time);
          $display("  prev: id=%0d addr=%08x len=%0d | now: valid=%0b id=%0d addr=%08x len=%0d",
                   s_prev_arid, s_prev_araddr, s_prev_arlen, m_sram_arvalid, m_sram_arid, m_sram_araddr, m_sram_arlen);
          sram_axi_err = sram_axi_err + 1;
        end
      end
      s_prev_arvalid <= m_sram_arvalid && !m_sram_arready;
      s_prev_arid    <= m_sram_arid;
      s_prev_araddr  <= m_sram_araddr;
      s_prev_arlen   <= m_sram_arlen;
      s_prev_arsize  <= m_sram_arsize;
      s_prev_arburst <= m_sram_arburst;

      if (s_prev_awvalid) begin
        sram_axi_chk = sram_axi_chk + 1;
        if (!m_sram_awvalid || m_sram_awid !== s_prev_awid || m_sram_awaddr !== s_prev_awaddr ||
            m_sram_awlen !== s_prev_awlen || m_sram_awsize !== s_prev_awsize || m_sram_awburst !== s_prev_awburst) begin
          $display("[%0t] AXI4 PROTOCOL VIOLATION on m_sram AW while READY=0!", $time);
          $display("  prev: id=%0d addr=%08x len=%0d | now: valid=%0b id=%0d addr=%08x len=%0d",
                   s_prev_awid, s_prev_awaddr, s_prev_awlen, m_sram_awvalid, m_sram_awid, m_sram_awaddr, m_sram_awlen);
          sram_axi_err = sram_axi_err + 1;
        end
      end
      s_prev_awvalid <= m_sram_awvalid && !m_sram_awready;
      s_prev_awid    <= m_sram_awid;
      s_prev_awaddr  <= m_sram_awaddr;
      s_prev_awlen   <= m_sram_awlen;
      s_prev_awsize  <= m_sram_awsize;
      s_prev_awburst <= m_sram_awburst;

      if (s_prev_wvalid) begin
        sram_axi_chk = sram_axi_chk + 1;
        if (!m_sram_wvalid || m_sram_wdata !== s_prev_wdata || m_sram_wstrb !== s_prev_wstrb || m_sram_wlast !== s_prev_wlast) begin
          $display("[%0t] AXI4 PROTOCOL VIOLATION on m_sram W while READY=0!", $time);
          sram_axi_err = sram_axi_err + 1;
        end
      end
      s_prev_wvalid <= m_sram_wvalid && !m_sram_wready;
      s_prev_wdata  <= m_sram_wdata;
      s_prev_wstrb  <= m_sram_wstrb;
      s_prev_wlast  <= m_sram_wlast;
    end
  end

  // =========================================================================
  // Memory Responders: 4x 64-bit DDR4 + 1x 128-bit SRAM (with random stalls)
  // =========================================================================
  logic [63:0]  ddr_mem  [0:4095];
  logic [127:0] sram_mem [0:4095];

  genvar p;
  generate
    for (p = 0; p < 4; p++) begin : gen_ddr_slave
      logic        rd_act;
      logic [3:0]  rd_id;
      logic [31:0] rd_addr;
      logic [7:0]  rd_rem;

      logic        wr_act;
      logic [3:0]  wr_id;
      logic [31:0] wr_addr;

      wire bp_ar = !bp_enable || (lfsr[p*4 + 0] && lfsr[p*4 + 1]); // ~25% ready when bp_enable
      wire bp_r  = !bp_enable || lfsr[p*4 + 2];
      wire bp_aw = !bp_enable || (lfsr[p*4 + 3] && lfsr[p*4 + 0]);
      wire bp_w  = !bp_enable || lfsr[p*4 + 1];

      assign m_ddr_arready[p] = !rd_act && bp_ar;
      assign m_ddr_rvalid[p]  = rd_act && bp_r;
      assign m_ddr_rid[p]     = rd_id;
      assign m_ddr_rresp[p]   = 2'b00;
      assign m_ddr_rlast[p]   = rd_act && (rd_rem == 8'd0);
      assign m_ddr_rdata[p]   = ddr_mem[rd_addr[14:3]];

      assign m_ddr_awready[p] = !wr_act && !m_ddr_bvalid[p] && bp_aw;
      assign m_ddr_wready[p]  = wr_act && bp_w;

      always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
          rd_act  <= 1'b0; rd_id <= 4'd0; rd_addr <= 32'd0; rd_rem <= 8'd0;
          wr_act  <= 1'b0; wr_id <= 4'd0; wr_addr <= 32'd0;
          m_ddr_bvalid[p] <= 1'b0; m_ddr_bid[p] <= 4'd0; m_ddr_bresp[p] <= 2'b00;
        end else begin
          if (m_ddr_arvalid[p] && m_ddr_arready[p]) begin
            rd_act  <= 1'b1;
            rd_id   <= m_ddr_arid[p];
            rd_addr <= m_ddr_araddr[p];
            rd_rem  <= m_ddr_arlen[p];
          end else if (m_ddr_rvalid[p] && m_ddr_rready[p]) begin
            if (rd_rem == 8'd0) rd_act <= 1'b0;
            else begin
              rd_rem  <= rd_rem - 8'd1;
              rd_addr <= rd_addr + 32'd8;
            end
          end

          if (m_ddr_awvalid[p] && m_ddr_awready[p]) begin
            wr_act  <= 1'b1;
            wr_id   <= m_ddr_awid[p];
            wr_addr <= m_ddr_awaddr[p];
          end
          if (m_ddr_wvalid[p] && m_ddr_wready[p]) begin
            ddr_mem[wr_addr[14:3]] <= m_ddr_wdata[p];
            wr_addr <= wr_addr + 32'd8;
            if (m_ddr_wlast[p]) begin
              wr_act <= 1'b0;
              m_ddr_bvalid[p] <= 1'b1;
              m_ddr_bid[p]    <= wr_id;
            end
          end
          if (m_ddr_bvalid[p] && m_ddr_bready[p]) m_ddr_bvalid[p] <= 1'b0;
        end
      end
    end
  endgenerate

  // SRAM 128-bit responder with independent AW and W queues (models Axi2TLUL!)
  logic        sram_rd_act;
  logic [3:0]  sram_rd_id;
  logic [31:0] sram_rd_addr;
  logic [7:0]  sram_rd_rem;

  // Independent AW / W capture (allows W beat to arrive BEFORE AW handshake!)
  logic        sram_aw_got, sram_w_got;
  logic [3:0]  sram_aw_id_q;
  logic [31:0] sram_aw_addr_q;
  logic [7:0]  sram_aw_len_q;
  logic [127:0] sram_w_buf_data [0:7];
  logic [15:0]  sram_w_buf_strb [0:7];
  logic [3:0]   sram_w_cnt;
  logic        sram_b_pend;
  logic [3:0]  sram_b_pend_id;

  wire s_bp_ar = !bp_enable || (lfsr[20] && lfsr[21]);
  wire s_bp_r  = !bp_enable || lfsr[22];
  wire s_bp_aw = !force_sram_aw0 && (!bp_enable || (lfsr[23] && lfsr[24]));
  wire s_bp_w  = force_sram_aw0  || (!bp_enable || lfsr[25]);

  assign m_sram_arready = !sram_rd_act && s_bp_ar;
  assign m_sram_rvalid  = sram_rd_act && s_bp_r;
  assign m_sram_rid     = sram_rd_id;
  assign m_sram_rresp   = 2'b00;
  assign m_sram_rlast   = sram_rd_act && (sram_rd_rem == 8'd0);
  assign m_sram_rdata   = sram_mem[sram_rd_addr[15:4]];

  assign m_sram_awready = !sram_aw_got && !sram_b_pend && s_bp_aw;
  assign m_sram_wready  = !sram_w_got  && !sram_b_pend && s_bp_w;
  assign m_sram_bvalid  = sram_b_pend && !hold_sram_b;
  assign m_sram_bid     = sram_b_pend_id;
  assign m_sram_bresp   = 2'b00;

  wire sram_aw_now     = m_sram_awvalid && m_sram_awready;
  wire sram_w_now      = m_sram_wvalid  && m_sram_wready;
  wire sram_w_last_now = sram_w_now     && m_sram_wlast;
  wire sram_commit     = (sram_aw_got || sram_aw_now) && (sram_w_got || sram_w_last_now);
  wire [31:0] sram_c_base = sram_aw_now ? m_sram_awaddr : sram_aw_addr_q;
  wire [7:0]  sram_c_len  = sram_aw_now ? m_sram_awlen  : sram_aw_len_q;
  wire [3:0]  sram_c_id   = sram_aw_now ? m_sram_awid   : sram_aw_id_q;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      sram_rd_act <= 1'b0; sram_rd_id <= 4'd0; sram_rd_addr <= 32'd0; sram_rd_rem <= 8'd0;
      sram_aw_got <= 1'b0; sram_w_got <= 1'b0; sram_w_cnt <= 4'd0;
      sram_aw_id_q <= 4'd0; sram_aw_addr_q <= 32'd0; sram_aw_len_q <= 8'd0;
      sram_b_pend <= 1'b0; sram_b_pend_id <= 4'd0;
    end else begin
      if (m_sram_arvalid && m_sram_arready) begin
        sram_rd_act  <= 1'b1;
        sram_rd_id   <= m_sram_arid;
        sram_rd_addr <= m_sram_araddr;
        sram_rd_rem  <= m_sram_arlen;
      end else if (m_sram_rvalid && m_sram_rready) begin
        if (sram_rd_rem == 8'd0) sram_rd_act <= 1'b0;
        else begin
          sram_rd_rem  <= sram_rd_rem - 8'd1;
          sram_rd_addr <= sram_rd_addr + 32'd16;
        end
      end

      if (sram_aw_now) begin
        sram_aw_got    <= 1'b1;
        sram_aw_id_q   <= m_sram_awid;
        sram_aw_addr_q <= m_sram_awaddr;
        sram_aw_len_q  <= m_sram_awlen;
      end
      if (sram_w_now) begin
        sram_w_buf_data[sram_w_cnt[2:0]] <= m_sram_wdata;
        sram_w_buf_strb[sram_w_cnt[2:0]] <= m_sram_wstrb;
        sram_w_cnt <= sram_w_cnt + 4'd1;
        if (m_sram_wlast) sram_w_got <= 1'b1;
      end

      // Commit when both AW and full W burst have arrived
      if (sram_commit) begin
        for (int k = 0; k < 8; k++) begin
          if (k <= sram_c_len) begin
            for (int b = 0; b < 16; b++) begin
              if (sram_w_now && (k[3:0] == sram_w_cnt)) begin
                if (m_sram_wstrb[b]) sram_mem[sram_c_base[15:4] + k[11:0]][8*b +: 8] <= m_sram_wdata[8*b +: 8];
              end else begin
                if (sram_w_buf_strb[k][b]) sram_mem[sram_c_base[15:4] + k[11:0]][8*b +: 8] <= sram_w_buf_data[k][8*b +: 8];
              end
            end
          end
        end
        sram_aw_got    <= 1'b0;
        sram_w_got     <= 1'b0;
        sram_w_cnt     <= 4'd0;
        sram_b_pend    <= 1'b1;
        sram_b_pend_id <= sram_c_id;
      end

      if (m_sram_bvalid && m_sram_bready) sram_b_pend <= 1'b0;
    end
  end

  // =========================================================================
  // Test Stimulus
  // =========================================================================
  initial begin
    rst_n = 1'b0;
    f_irq_i = 1'b0;
    f_arvalid = '0; f_araddr = '0; f_arlen = '0; f_rready = 8'hFF;
    f_awvalid = '0; f_awaddr = '0; f_awlen = '0;
    f_wvalid  = '0; f_wdata  = '0; f_wlast = '0;

    for (int i = 0; i < 4096; i++) begin
      ddr_mem[i]  = 64'hDD00_0000_0000_0000 | 64'(i);
      sram_mem[i] = {64'hAA00_0000_0000_0000 | 64'(i), 64'h5500_0000_0000_0000 | 64'(i)};
    end

    repeat (5) @(posedge clk);
    rst_n = 1'b1;
    repeat (2) @(posedge clk);

    // -----------------------------------------------------------------------
    // TEST 1: 8-channel staggered DDR4 reads (arlen=3) + random backpressure
    // Stagger odd channels first, then even channels 1 cycle later while READY=0!
    // -----------------------------------------------------------------------
    $display("[TEST 1] 8-ch staggered DDR4 reads (arlen=3) with random backpressure");
    bp_enable = 1'b1;
    fork
      begin
        // Assert odd channels first (ch 1,3,5,7), then even channels (0,2,4,6) 1 cycle later
        automatic logic [7:0] ar_done = 8'b0;
        automatic int cyc = 0;
        for (int c = 0; c < 8; c++) begin
          if ((c & 1) == 1) begin
            f_arvalid[c] <= 1'b1;
            f_araddr[c]  <= 32'hC000_0000 + (c * 32'h100);
            f_arlen[c]   <= 8'd3;
          end
        end
        while (ar_done != 8'hFF) begin
          @(posedge clk);
          for (int c = 0; c < 8; c++) begin
            if (f_arvalid[c] && f_arready[c]) begin
              ar_done[c]   = 1'b1;
              f_arvalid[c] <= 1'b0;
            end
          end
          if (cyc == 0) begin
            for (int c = 0; c < 8; c++) begin
              if ((c & 1) == 0) begin
                f_arvalid[c] <= 1'b1;
                f_araddr[c]  <= 32'hC000_0000 + (c * 32'h100);
                f_arlen[c]   <= 8'd3;
              end
            end
          end
          cyc++;
        end
      end
      begin
        automatic int r_cnt[8] = '{default: 0};
        automatic logic [7:0] r_done = 8'b0;
        while (r_done != 8'hFF) begin
          @(posedge clk);
          for (int c = 0; c < 8; c++) begin
            if (f_rvalid[c] && f_rready[c]) begin
              logic [63:0] exp_d;
              exp_d = ddr_mem[(c * 32 + r_cnt[c])];
              if (f_rdata[c] !== exp_d || f_rlast[c] !== (r_cnt[c] == 3)) begin
                $display("FAIL T1 ch%0d beat%0d: got %016x (last=%b) exp %016x", c, r_cnt[c], f_rdata[c], f_rlast[c], exp_d);
                errors++;
              end
              r_cnt[c]++;
              if (f_rlast[c]) r_done[c] = 1'b1;
            end
          end
        end
      end
    join
    $display("[TEST 1] Done (errors=%0d, axi_checks=%0d)", total_errors(), total_axi_checks());

    // -----------------------------------------------------------------------
    // TEST 2: 8-channel staggered DDR4 writes (awlen=3) + random backpressure
    // -----------------------------------------------------------------------
    $display("[TEST 2] 8-ch staggered DDR4 writes (awlen=3) with random backpressure");
    fork
      begin
        automatic logic [7:0] aw_done = 8'b0;
        automatic int cyc = 0;
        for (int c = 0; c < 8; c++) begin
          if ((c & 1) == 1) begin
            f_awvalid[c] <= 1'b1;
            f_awaddr[c]  <= 32'hC000_1000 + (c * 32'h100);
            f_awlen[c]   <= 8'd3;
          end
        end
        while (aw_done != 8'hFF) begin
          @(posedge clk);
          for (int c = 0; c < 8; c++) begin
            if (f_awvalid[c] && f_awready[c]) begin
              aw_done[c]   = 1'b1;
              f_awvalid[c] <= 1'b0;
            end
          end
          if (cyc == 0) begin
            for (int c = 0; c < 8; c++) begin
              if ((c & 1) == 0) begin
                f_awvalid[c] <= 1'b1;
                f_awaddr[c]  <= 32'hC000_1000 + (c * 32'h100);
                f_awlen[c]   <= 8'd3;
              end
            end
          end
          cyc++;
        end
      end
      begin
        automatic int w_cnt[8] = '{default: 0};
        automatic logic [7:0] w_done = 8'b0;
        for (int c = 0; c < 8; c++) begin
          f_wvalid[c] <= 1'b1;
          f_wdata[c]  <= {32'hCAFE_0000 | c[31:0], 32'd0};
          f_wlast[c]  <= 1'b0;
        end
        while (w_done != 8'hFF) begin
          @(posedge clk);
          for (int c = 0; c < 8; c++) begin
            if (f_wvalid[c] && f_wready[c]) begin
              if (w_cnt[c] == 3) begin
                w_done[c]   = 1'b1;
                f_wvalid[c] <= 1'b0;
                f_wlast[c]  <= 1'b0;
              end else begin
                w_cnt[c]++;
                f_wdata[c] <= {32'hCAFE_0000 | c[31:0], w_cnt[c][31:0]};
                f_wlast[c] <= (w_cnt[c] == 3);
              end
            end
          end
        end
      end
    join
    begin
      automatic int wc = 0;
      while (wr_busy_o && wc < 500) begin @(posedge clk); wc++; end
      if (wr_busy_o) begin $display("FAIL T2 wr_busy stuck high"); errors++; end
    end
    for (int c = 0; c < 8; c++) begin
      for (int b = 0; b < 4; b++) begin
        logic [63:0] got, exp;
        got = ddr_mem[512 + c * 32 + b];
        exp = {32'hCAFE_0000 | c[31:0], b[31:0]};
        if (got !== exp) begin
          $display("FAIL T2 DDR4 verify ch%0d beat%0d: got %016x exp %016x", c, b, got, exp);
          errors++;
        end
      end
    end
    $display("[TEST 2] Done (errors=%0d, axi_checks=%0d)", total_errors(), total_axi_checks());

    // -----------------------------------------------------------------------
    // TEST 3: 8-channel staggered SRAM reads (arlen=3) + random backpressure
    // -----------------------------------------------------------------------
    $display("[TEST 3] 8-ch staggered SRAM reads (arlen=3) with random backpressure");
    fork
      begin
        automatic logic [7:0] ar_done = 8'b0;
        automatic int cyc = 0;
        for (int c = 4; c < 8; c++) begin
          f_arvalid[c] <= 1'b1;
          f_araddr[c]  <= 32'h2006_0000 + (c * 32'h100);
          f_arlen[c]   <= 8'd3;
        end
        while (ar_done != 8'hFF) begin
          @(posedge clk);
          for (int c = 0; c < 8; c++) begin
            if (f_arvalid[c] && f_arready[c]) begin
              ar_done[c]   = 1'b1;
              f_arvalid[c] <= 1'b0;
            end
          end
          if (cyc == 0) begin
            for (int c = 0; c < 4; c++) begin
              f_arvalid[c] <= 1'b1;
              f_araddr[c]  <= 32'h2006_0000 + (c * 32'h100);
              f_arlen[c]   <= 8'd3;
            end
          end
          cyc++;
        end
      end
      begin
        automatic int r_cnt[8] = '{default: 0};
        automatic logic [7:0] r_done = 8'b0;
        while (r_done != 8'hFF) begin
          @(posedge clk);
          for (int c = 0; c < 8; c++) begin
            if (f_rvalid[c] && f_rready[c]) begin
              int idx128;
              logic [63:0] exp_d;
              idx128 = (c * 16) + (r_cnt[c] >> 1);
              exp_d = (r_cnt[c][0]) ? sram_mem[idx128][127:64] : sram_mem[idx128][63:0];
              if (f_rdata[c] !== exp_d || f_rlast[c] !== (r_cnt[c] == 3)) begin
                $display("FAIL T3 ch%0d beat%0d: got %016x (last=%b) exp %016x", c, r_cnt[c], f_rdata[c], f_rlast[c], exp_d);
                errors++;
              end
              r_cnt[c]++;
              if (f_rlast[c]) r_done[c] = 1'b1;
            end
          end
        end
      end
    join
    $display("[TEST 3] Done (errors=%0d, axi_checks=%0d)", total_errors(), total_axi_checks());

    // -----------------------------------------------------------------------
    // TEST 4: 8-channel concurrent SRAM writes (awlen=15, 128B) + IRQ gating
    // -----------------------------------------------------------------------
    $display("[TEST 4] 8-ch concurrent SRAM writes (awlen=15) + random BP + wr_pending IRQ gating");
    hold_sram_b = 1'b1;
    f_irq_i     = 1'b1;
    for (int c = 0; c < 8; c++) begin
      f_awvalid[c] <= 1'b1;
      f_awaddr[c]  <= 32'h2008_0000 + (c * 32'h100);
      f_awlen[c]   <= 8'd15;
    end
    fork
      begin
        automatic logic [7:0] aw_done = 8'b0;
        while (aw_done != 8'hFF) begin
          @(posedge clk);
          for (int c = 0; c < 8; c++) begin
            if (f_awvalid[c] && f_awready[c]) begin
              aw_done[c]   = 1'b1;
              f_awvalid[c] <= 1'b0;
            end
          end
        end
      end
      begin
        automatic int w_cnt[8] = '{default: 0};
        automatic logic [7:0] w_done = 8'b0;
        for (int c = 0; c < 8; c++) begin
          f_wvalid[c] <= 1'b1;
          f_wdata[c]  <= {32'hBEEF_0000 | c[31:0], 32'd0};
          f_wlast[c]  <= 1'b0;
        end
        while (w_done != 8'hFF) begin
          @(posedge clk);
          for (int c = 0; c < 8; c++) begin
            if (f_wvalid[c] && f_wready[c]) begin
              if (w_cnt[c] == 15) begin
                w_done[c]   = 1'b1;
                f_wvalid[c] <= 1'b0;
                f_wlast[c]  <= 1'b0;
              end else begin
                w_cnt[c]++;
                f_wdata[c] <= {32'hBEEF_0000 | c[31:0], w_cnt[c][31:0]};
                f_wlast[c] <= (w_cnt[c] == 15);
              end
            end
          end
        end
      end
    join

    repeat (5) @(posedge clk);
    if (wr_busy_o !== 1'b1 || f_irq_o !== 1'b0) begin
      $display("FAIL T4 IRQ gating: wr_busy_o=%b f_irq_o=%b (expected 1, 0)", wr_busy_o, f_irq_o);
      errors++;
    end
    hold_sram_b = 1'b0;
    begin
      automatic int wait_cyc = 0;
      while (wr_busy_o && wait_cyc < 2000) begin @(posedge clk); wait_cyc++; end
    end
    if (wr_busy_o !== 1'b0 || f_irq_o !== 1'b1) begin
      $display("FAIL T4 post-BVALID: wr_busy_o=%b f_irq_o=%b (expected 0, 1)", wr_busy_o, f_irq_o);
      errors++;
    end
    f_irq_i = 1'b0;

    for (int c = 0; c < 8; c++) begin
      for (int b = 0; b < 8; b++) begin
        logic [127:0] got, exp;
        got = sram_mem[c * 16 + b];
        exp = {{32'hBEEF_0000 | c[31:0], (2*b + 1)}, {32'hBEEF_0000 | c[31:0], (2*b)}};
        if (got !== exp) begin
          $display("FAIL T4 SRAM verify ch%0d beat%0d: got %032x exp %032x", c, b, got, exp);
          errors++;
        end
      end
    end
    $display("[TEST 4] Done (errors=%0d, axi_checks=%0d)", total_errors(), total_axi_checks());

    // -----------------------------------------------------------------------
    // TEST 5: Single-beat SRAM write (awlen=0) where WLAST fires BEFORE AWREADY!
    // Directly tests bug #3 fix (WTX_DATA -> WTX_AW -> WTX_IDLE) + half-word strb.
    // -----------------------------------------------------------------------
    $display("[TEST 5] Single-beat SRAM write (awlen=0) with WLAST before AWREADY (even & odd)");
    bp_enable = 1'b0;
    sram_mem[256] = 128'h1111_2222_3333_4444_5555_6666_7777_8888;
    sram_mem[257] = 128'hAAAA_BBBB_CCCC_DDDD_EEEE_FFFF_0000_1234;

    // 5a: Even 8-byte write (addr[3] = 0 -> low 64 bits) with m_sram_awready=0 for 10 cycles
    force_sram_aw0 = 1'b1;
    @(posedge clk);
    f_awvalid[2] <= 1'b1; f_awaddr[2] <= 32'h2008_1000; f_awlen[2] <= 8'd0;
    f_wvalid[2]  <= 1'b1; f_wdata[2]  <= 64'hDEAD_C0DE_1122_3344; f_wlast[2] <= 1'b1;
    fork
      begin do @(posedge clk); while (!f_awready[2]); f_awvalid[2] <= 1'b0; end
      begin do @(posedge clk); while (!f_wready[2]);  f_wvalid[2]  <= 1'b0; f_wlast[2] <= 1'b0; end
    join
    // Wait until W has fired on m_sram while AW is still held at READY=0
    begin
      automatic int wc = 0;
      while (!sram_w_got && wc < 50) begin @(posedge clk); wc++; end
      if (!sram_w_got) begin $display("FAIL T5a: W did not fire before AWREADY"); errors++; end
    end
    repeat (8) begin
      @(posedge clk);
      if (!m_sram_awvalid || m_sram_wvalid) begin
        $display("FAIL T5a WTX_AW state: awvalid=%b wvalid=%b (expected 1, 0)", m_sram_awvalid, m_sram_wvalid);
        errors++;
      end
    end
    force_sram_aw0 = 1'b0;
    begin
      automatic int wc = 0;
      while (wr_busy_o && wc < 100) begin @(posedge clk); wc++; end
      if (wr_busy_o) begin $display("FAIL T5a: wr_busy stuck high after AWREADY released"); errors++; end
    end
    if (sram_mem[256] !== 128'h1111_2222_3333_4444_DEAD_C0DE_1122_3344) begin
      $display("FAIL T5a data: got %032x", sram_mem[256]);
      errors++;
    end

    // 5b: Odd 8-byte write (addr[3] = 1 -> high 64 bits) with m_sram_awready=0 for 10 cycles
    force_sram_aw0 = 1'b1;
    @(posedge clk);
    f_awvalid[5] <= 1'b1; f_awaddr[5] <= 32'h2008_1018; f_awlen[5] <= 8'd0;
    f_wvalid[5]  <= 1'b1; f_wdata[5]  <= 64'hFEED_FACE_5566_7788; f_wlast[5] <= 1'b1;
    fork
      begin do @(posedge clk); while (!f_awready[5]); f_awvalid[5] <= 1'b0; end
      begin do @(posedge clk); while (!f_wready[5]);  f_wvalid[5]  <= 1'b0; f_wlast[5] <= 1'b0; end
    join
    begin
      automatic int wc = 0;
      while (!sram_w_got && wc < 50) begin @(posedge clk); wc++; end
      if (!sram_w_got) begin $display("FAIL T5b: W did not fire before AWREADY"); errors++; end
    end
    repeat (8) begin
      @(posedge clk);
      if (!m_sram_awvalid || m_sram_wvalid) begin
        $display("FAIL T5b WTX_AW state: awvalid=%b wvalid=%b (expected 1, 0)", m_sram_awvalid, m_sram_wvalid);
        errors++;
      end
    end
    force_sram_aw0 = 1'b0;
    begin
      automatic int wc = 0;
      while (wr_busy_o && wc < 100) begin @(posedge clk); wc++; end
      if (wr_busy_o) begin $display("FAIL T5b: wr_busy stuck high after AWREADY released"); errors++; end
    end
    if (sram_mem[257] !== 128'hFEED_FACE_5566_7788_EEEE_FFFF_0000_1234) begin
      $display("FAIL T5b data: got %032x", sram_mem[257]);
      errors++;
    end
    $display("[TEST 5] Done (errors=%0d, axi_checks=%0d)", total_errors(), total_axi_checks());

    if (total_errors() == 0 && total_axi_checks() > 0)
      $display("ALL STEP 1 FSA_WIDE_DMA TESTS PASSED! (total AXI4 stability checks=%0d)", total_axi_checks());
    else
      $display("FAILED with %0d errors (axi_checks=%0d)", total_errors(), total_axi_checks());
    $finish;
  end
endmodule
