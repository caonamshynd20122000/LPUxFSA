// fsa_ktile_sequencer.sv — WP1 (v107_wp1)
// Inline Hardware K-Tile Micro-Sequencer on the 32-bit AXI4 control bus
// between i_tlul_axi4_bridge (s_axi_*) and AXI4FSA i_fsa (m_axi_*).
//
// Address Map (within 0x3000_0000 aperture, decoded on addr[7:2]):
//   0x00 .. 0x30 : 0-cycle passthrough to AXI4FSA when seq_active == 0 (100%
//                  backwards compatible with v106 binaries & FlashAttention).
//                  While seq_active/go_pending == 1, s_axi_awready/arready = 0
//                  for 0x00..0x30 to prevent stale state reads or bus clashes.
//   0x34         : SEQ_W_BASE   (R/W) 32-bit DDR4 base address of weight tensor
//   0x38         : SEQ_A_BASE   (R/W) a_spad_base (M=1) or a_tiled_base SRAM (M=32)
//   0x3C         : SEQ_CFG      (R/W)
//                    [1:0]   mode        : 0=M1_S4_P2 (4-slot), 1=M1_S3_P2 (3-slot),
//                                          2=M32_GEMM (2-slot W + 2-slot A)
//                    [11:4]  k_tiles     : >= 2 (e.g. 24 or 96)
//                    [19:12] batch_n     : 1..32 consecutive N-tiles
//                    [27:20] acc_row0    : starting AccRAM row (default 0)
//                    [28]    auto_store_c: 1 = emit Fence(0) + DMA_ST_SRAM -> SEQ_OUT_BASE
//                    [29]    auto_stop   : 1 = emit Fence(1) = 32'h1C00_0000
//                    [30]    auto_start  : 1 = write 0x04 = 1 before pushing words
//   0x40         : SEQ_OUT_BASE (R/W) 32-bit SRAM destination address for Store C
//   0x44         : SEQ_GO (W: bit[0]=1 triggers launch) /
//                  SEQ_STATUS (R: {11'd0, seq_state[3:0], seq_words_pushed[15:0], seq_busy};
//                              readable at ANY time, including while seq_active == 1)
//   0x48         : SEQ_MAGIC    (R)   constant 32'h53455107 ("SEQ\x07")
//
// Emitted 32-bit instruction stream is 100% bit-exact with:
//   - Mode 0: fsa_v330_batch_push_ntile_s4() in LPU/sw/systolic/fsa_driver.h
//   - Mode 1: fsa_v330_batch_push_ntile_s3() in LPU/sw/systolic/fsa_driver.h
//   - Mode 2: fsa_v330_launch_gemm_m32()     in LPU/sw/systolic/fsa_driver.h

`timescale 1ns/1ps

module fsa_ktile_sequencer (
  input  logic        clk_i,
  input  logic        rst_ni,

  // Upstream 32-bit AXI4 Slave (from i_tlul_axi4_bridge)
  input  logic        s_axi_awvalid,
  output logic        s_axi_awready,
  input  logic [31:0] s_axi_awaddr,
  input  logic [3:0]  s_axi_awid,
  input  logic [7:0]  s_axi_awlen,
  input  logic [2:0]  s_axi_awsize,
  input  logic [1:0]  s_axi_awburst,

  input  logic        s_axi_wvalid,
  output logic        s_axi_wready,
  input  logic [31:0] s_axi_wdata,
  input  logic [3:0]  s_axi_wstrb,
  input  logic        s_axi_wlast,

  output logic        s_axi_bvalid,
  input  logic        s_axi_bready,
  output logic [3:0]  s_axi_bid,
  output logic [1:0]  s_axi_bresp,

  input  logic        s_axi_arvalid,
  output logic        s_axi_arready,
  input  logic [31:0] s_axi_araddr,
  input  logic [3:0]  s_axi_arid,
  input  logic [7:0]  s_axi_arlen,
  input  logic [2:0]  s_axi_arsize,
  input  logic [1:0]  s_axi_arburst,

  output logic        s_axi_rvalid,
  input  logic        s_axi_rready,
  output logic [31:0] s_axi_rdata,
  output logic [3:0]  s_axi_rid,
  output logic [1:0]  s_axi_rresp,
  output logic        s_axi_rlast,

  // Downstream 32-bit AXI4 Master (to AXI4FSA i_fsa auto_config_in_*)
  output logic        m_axi_awvalid,
  input  logic        m_axi_awready,
  output logic [15:0] m_axi_awaddr,
  output logic        m_axi_awid,

  output logic        m_axi_wvalid,
  input  logic        m_axi_wready,
  output logic [31:0] m_axi_wdata,
  output logic [3:0]  m_axi_wstrb,

  input  logic        m_axi_bvalid,
  output logic        m_axi_bready,

  output logic        m_axi_arvalid,
  input  logic        m_axi_arready,
  output logic [15:0] m_axi_araddr,
  output logic        m_axi_arid,
  output logic [2:0]  m_axi_arsize,

  input  logic        m_axi_rvalid,
  output logic        m_axi_rready,
  input  logic [31:0] m_axi_rdata
);

  // Tie off unused AXI4 burst metadata cleanly for lint
  logic _unused_ok;
  assign _unused_ok = &{1'b0,
    s_axi_awaddr[31:16], s_axi_awaddr[1:0],
    s_axi_awid[3:1], s_axi_awlen, s_axi_awsize, s_axi_awburst,
    s_axi_wlast,
    s_axi_araddr[31:16], s_axi_araddr[1:0],
    s_axi_arid[3:1], s_axi_arlen, s_axi_arburst
  };

  localparam logic [31:0] SEQ_MAGIC_VAL = 32'h53455107; // "SEQ\x07"

  // CSR word offsets (addr[7:2])
  localparam logic [5:0] OFF_W_BASE   = 6'h0D; // 0x34
  localparam logic [5:0] OFF_A_BASE   = 6'h0E; // 0x38
  localparam logic [5:0] OFF_CFG      = 6'h0F; // 0x3C
  localparam logic [5:0] OFF_OUT_BASE = 6'h10; // 0x40
  localparam logic [5:0] OFF_GO_STAT  = 6'h11; // 0x44
  localparam logic [5:0] OFF_MAGIC    = 6'h12; // 0x48

  // FSM states (4-bit visible in SEQ_STATUS[20:17])
  typedef enum logic [3:0] {
    ST_IDLE     = 4'd0,
    ST_WAIT_PT  = 4'd1,
    ST_START    = 4'd2,
    ST_PROLOGUE = 4'd3,
    ST_KLOOP    = 4'd4,
    ST_EPILOGUE = 4'd5,
    ST_FENCE0   = 4'd6,
    ST_STORE_C  = 4'd7,
    ST_STOP     = 4'd8,
    ST_WAIT_B   = 4'd9
  } seq_state_e;

  seq_state_e seq_state_q;
  logic       seq_active_q;
  logic       go_pending_q;
  logic [15:0] seq_words_pushed_q;

  // Software-visible CSR registers
  logic [31:0] csr_w_base_q;
  logic [31:0] csr_a_base_q;
  logic [31:0] csr_cfg_q;
  logic [31:0] csr_out_base_q;

  // Latched execution snapshot (captured on SEQ_GO)
  logic [1:0]  cfg_mode_q;
  logic [7:0]  cfg_k_tiles_q;
  logic [7:0]  cfg_batch_n_q;
  logic [7:0]  cfg_acc_row0_q;
  logic        cfg_auto_store_c_q;
  logic        cfg_auto_stop_q;
  logic        cfg_auto_start_q;
  logic [6:0]  cfg_w_lo_q;
  logic [6:0]  cfg_a_lo_q;
  logic [24:0] cfg_a_hi0_q;
  logic [19:0] cfg_a_spad0_q;
  logic [31:0] cfg_out_base_q;

  // Running datapath counters
  logic [7:0]  nt_idx_q;       // 0 .. batch_n - 1
  logic [7:0]  k_idx_q;        // 0 .. k_tiles - 1
  logic [3:0]  sub_idx_q;      // word index within current phase (0..13)
  logic [1:0]  slot_cmp_q;     // compute slot (0..3 for M0, 0..2 for M1)
  logic [1:0]  slot_pf_q;      // prefetch slot (0..3 for M0, 0..2 for M1)
  logic [24:0] w_hi_q;         // current weight addr >> 7 (steps +8 per K-tile)
  logic [24:0] a_hi_q;         // current SRAM A addr >> 7 (Mode 2, steps +8 per K-tile)
  logic [19:0] a_spad_q;       // current SPAD A row (Mode 0/1, steps +1 per K-tile)
  logic [7:0]  acc_row_q;      // current AccRAM row (acc_row0 + nt_idx)

  // Pending response trackers for strict B/R isolation
  logic [3:0]  pt_b_pending_q;
  logic [3:0]  pt_r_pending_q;
  logic [4:0]  seq_b_pending_q;
  logic [3:0]  pt_bid_q;
  logic [3:0]  pt_rid_q;

  // Internal CSR response registers
  logic        csr_bvalid_q;
  logic [3:0]  csr_bid_q;
  logic        csr_rvalid_q;
  logic [3:0]  csr_rid_q;
  logic [31:0] csr_rdata_q;

  // Independent AW/W handshake tracking for sequencer downstream writes
  logic        seq_aw_done_q;
  logic        seq_w_done_q;

  // -------------------------------------------------------------------------
  // Address decode
  // -------------------------------------------------------------------------
  wire [5:0] aw_word = s_axi_awaddr[7:2];
  wire [5:0] ar_word = s_axi_araddr[7:2];

  wire is_csr_aw_addr = (aw_word >= OFF_W_BASE) && (aw_word <= OFF_MAGIC);
  wire is_csr_ar_addr = (ar_word >= OFF_W_BASE) && (ar_word <= OFF_MAGIC);

  // Note: gate is_csr_aw with s_axi_awvalid so W-after-AW (bridge S_WR_W state
  // where awvalid=0, awaddr=0) always routes cleanly as passthrough.
  wire is_csr_aw = s_axi_awvalid && is_csr_aw_addr;
  wire is_csr_ar = s_axi_arvalid && is_csr_ar_addr;

  wire seq_busy  = seq_active_q || go_pending_q;

  // -------------------------------------------------------------------------
  // Upstream CSR vs Passthrough handshake control
  // -------------------------------------------------------------------------
  // Internal CSR write: accept AW+W atomically when idle (not busy) and no pending B.
  wire csr_wr_can_accept = !seq_busy && !csr_bvalid_q && (pt_b_pending_q == 4'd0);
  wire csr_wr_fire       = is_csr_aw && s_axi_wvalid && csr_wr_can_accept;

  // Internal CSR read: ALWAYS allowed (even while seq_active == 1!) once pt_r_pending == 0.
  wire csr_rd_can_accept = !csr_rvalid_q && (pt_r_pending_q == 4'd0);
  wire csr_rd_fire       = is_csr_ar && csr_rd_can_accept;

  // Passthrough enable (0-cycle path when sequencer is idle and no internal CSR rsp active)
  wire pt_wr_en = !seq_busy && !csr_bvalid_q && !is_csr_aw;
  wire pt_rd_en = !seq_busy && !csr_rvalid_q && !is_csr_ar;

  // Upstream AW / W ready
  always_comb begin
    if (is_csr_aw) begin
      // Wait for both AWVALID and WVALID before handshaking CSR write atomically
      s_axi_awready = csr_wr_can_accept && s_axi_wvalid;
      s_axi_wready  = csr_wr_can_accept && s_axi_awvalid;
    end else if (pt_wr_en) begin
      s_axi_awready = m_axi_awready;
      s_axi_wready  = m_axi_wready;
    end else begin
      // Blocked when seq_busy == 1 (0x00..0x30) or csr_bvalid_q == 1
      s_axi_awready = 1'b0;
      s_axi_wready  = 1'b0;
    end
  end

  // Upstream AR ready
  always_comb begin
    if (is_csr_ar) begin
      s_axi_arready = csr_rd_can_accept;
    end else if (pt_rd_en) begin
      s_axi_arready = m_axi_arready;
    end else begin
      // Blocked when seq_busy == 1 (0x00..0x30) or csr_rvalid_q == 1
      s_axi_arready = 1'b0;
    end
  end

  // Upstream B response channel (strictly isolated from sequencer B responses!)
  always_comb begin
    if (csr_bvalid_q) begin
      s_axi_bvalid = 1'b1;
      s_axi_bid    = csr_bid_q;
      s_axi_bresp  = 2'b00;
    end else if (!seq_active_q) begin
      s_axi_bvalid = m_axi_bvalid;
      s_axi_bid    = pt_bid_q;
      s_axi_bresp  = 2'b00;
    end else begin
      s_axi_bvalid = 1'b0;
      s_axi_bid    = 4'd0;
      s_axi_bresp  = 2'b00;
    end
  end

  // Upstream R response channel (strictly isolated from sequencer!)
  always_comb begin
    if (csr_rvalid_q) begin
      s_axi_rvalid = 1'b1;
      s_axi_rdata  = csr_rdata_q;
      s_axi_rid    = csr_rid_q;
      s_axi_rresp  = 2'b00;
      s_axi_rlast  = 1'b1;
    end else if (!seq_active_q) begin
      s_axi_rvalid = m_axi_rvalid;
      s_axi_rdata  = m_axi_rdata;
      s_axi_rid    = pt_rid_q;
      s_axi_rresp  = 2'b00;
      s_axi_rlast  = 1'b1;
    end else begin
      s_axi_rvalid = 1'b0;
      s_axi_rdata  = 32'd0;
      s_axi_rid    = 4'd0;
      s_axi_rresp  = 2'b00;
      s_axi_rlast  = 1'b1;
    end
  end

  // Passthrough fire events (for pending B/R tracking)
  wire pt_aw_fire = pt_wr_en && s_axi_awvalid && m_axi_awready;
  wire pt_b_fire  = !seq_active_q && !csr_bvalid_q && m_axi_bvalid && s_axi_bready;
  wire pt_ar_fire = pt_rd_en && s_axi_arvalid && m_axi_arready;
  wire pt_r_fire  = !seq_active_q && !csr_rvalid_q && m_axi_rvalid && s_axi_rready;

  // -------------------------------------------------------------------------
  // Sequencer Word Emitter (Combinational next-word generation)
  // -------------------------------------------------------------------------
  logic        seq_emit_valid;
  logic [15:0] seq_emit_addr;
  logic [31:0] seq_emit_data;

  // Common bit-packed words matching fsa_driver.h
  wire [31:0] lw_w2   = {cfg_w_lo_q, 25'h0008020};
  wire [31:0] la_w2   = {cfg_a_lo_q, 25'h0008020};
  wire [31:0] a_w1    = {a_spad_q, 12'h010};
  wire [31:0] acc_w2  = {12'd0, acc_row_q, 5'd0, (k_idx_q == 8'd0), 6'd0};

  // Mode 0/1 slot encodings (slot 0..3 -> sem 0,2,4,6 -> <<25; spad 0,32,64,96 -> <<17)
  wire [31:0] ld_w0_pf  = 32'h40890100 | ({29'd0, slot_pf_q,  1'b0} << 24);
  wire [31:0] ld_w1_pf  = 32'h00000080 | ({30'd0, slot_pf_q}        << 17);
  wire [31:0] sh_w0_cmp = 32'h20984800 | ({29'd0, slot_cmp_q, 1'b0} << 24);
  wire [31:0] sh_w1_cmp = 32'h0001FF80 | ({30'd0, slot_cmp_q}       << 17);

  // Mode 2 parity encodings (k_idx_q[0] = compute slot p, ~k_idx_q[0] = prefetch slot np)
  wire        m2_p      = k_idx_q[0];
  wire        m2_np     = ~k_idx_q[0];
  wire [31:0] m2_ldw_w0 = m2_np ? 32'h42890100 : 32'h40890100;
  wire [31:0] m2_ldw_w1 = m2_np ? 32'h00020080 : 32'h00000080;
  wire [31:0] m2_lda_w0 = m2_np ? 32'h44890100 : 32'h41890100;
  wire [31:0] m2_lda_w1 = m2_np ? 32'h00060080 : 32'h00040080;
  wire [31:0] m2_ls_w0  = m2_p  ? 32'h22980000 : 32'h20980000;
  wire [31:0] m2_ls_w1  = m2_p  ? 32'h0003FF80 : 32'h0001FF80;
  wire [31:0] m2_gm_w0  = m2_p  ? 32'h24982800 : 32'h21982800;
  wire [31:0] m2_gm_w1  = m2_p  ? 32'h00060090 : 32'h00040090;
  wire [31:0] m2_gm_w2  = {12'd0, cfg_acc_row0_q, 5'd1, (k_idx_q == 8'd0), 6'd0}; // stride=+1, zero=(k==0)

  // Store C words (repeat = 32 for Mode 2, batch_n for Mode 0/1)
  wire [8:0]  st_repeat = (cfg_mode_q == 2'd2) ? 9'd32 : {1'b0, cfg_batch_n_q};
  wire [31:0] st_w0     = 32'h43081000 | {20'd0, st_repeat, 3'd0};
  wire [31:0] st_w1     = {12'd0, cfg_acc_row0_q, 12'h0C0};
  wire [31:0] st_w2     = {cfg_out_base_q[6:0], 25'h0020080};
  wire [31:0] st_w3     = {7'd0, cfg_out_base_q[31:7]};

  always_comb begin
    seq_emit_valid = 1'b0;
    seq_emit_addr  = 16'h0000;
    seq_emit_data  = 32'h00000000;

    case (seq_state_q)
      ST_START: begin
        seq_emit_valid = 1'b1;
        seq_emit_addr  = 16'h0004; // FSA_REG_START
        seq_emit_data  = 32'h00000001;
      end

      ST_PROLOGUE: begin
        seq_emit_valid = 1'b1;
        seq_emit_addr  = 16'h0000;
        if (cfg_mode_q != 2'd2) begin
          // Mode 0 / Mode 1: prefetch k=0 -> slot 0 (sub 0..3), k=1 -> slot 1 (sub 4..7)
          case (sub_idx_q)
            4'd0: seq_emit_data = 32'h40890100;
            4'd1: seq_emit_data = 32'h00000080;
            4'd2: seq_emit_data = lw_w2;
            4'd3: seq_emit_data = {7'd0, w_hi_q};
            4'd4: seq_emit_data = 32'h42890100;
            4'd5: seq_emit_data = 32'h00020080;
            4'd6: seq_emit_data = lw_w2;
            4'd7: seq_emit_data = {7'd0, w_hi_q};
            default: seq_emit_data = 32'd0;
          endcase
        end else begin
          // Mode 2 (M32): prefetch k=0 W -> slot 0 (sub 0..3) and A -> slot 0 (sub 4..7)
          case (sub_idx_q)
            4'd0: seq_emit_data = 32'h40890100;
            4'd1: seq_emit_data = 32'h00000080;
            4'd2: seq_emit_data = lw_w2;
            4'd3: seq_emit_data = {7'd0, w_hi_q};
            4'd4: seq_emit_data = 32'h41890100;
            4'd5: seq_emit_data = 32'h00040080;
            4'd6: seq_emit_data = la_w2;
            4'd7: seq_emit_data = {7'd0, a_hi_q};
            default: seq_emit_data = 32'd0;
          endcase
        end
      end

      ST_KLOOP: begin
        seq_emit_valid = 1'b1;
        seq_emit_addr  = 16'h0000;
        if (cfg_mode_q != 2'd2) begin
          // Mode 0 / Mode 1: 10 words per K-tile: LD_W(pf) [0..3] + SH(cmp) [4..6] + SWAP [7..9]
          case (sub_idx_q)
            4'd0: seq_emit_data = ld_w0_pf;
            4'd1: seq_emit_data = ld_w1_pf;
            4'd2: seq_emit_data = lw_w2;
            4'd3: seq_emit_data = {7'd0, w_hi_q};
            4'd4: seq_emit_data = sh_w0_cmp;
            4'd5: seq_emit_data = sh_w1_cmp;
            4'd6: seq_emit_data = 32'h00000000;
            4'd7: seq_emit_data = 32'h21005000;
            4'd8: seq_emit_data = a_w1;
            4'd9: seq_emit_data = acc_w2;
            default: seq_emit_data = 32'd0;
          endcase
        end else begin
          // Mode 2 (M32): 14 words per K-tile: LD_W(np)[0..3] + LD_A(np)[4..7] + LS(p)[8..10] + GEMM(p)[11..13]
          case (sub_idx_q)
            4'd0:  seq_emit_data = m2_ldw_w0;
            4'd1:  seq_emit_data = m2_ldw_w1;
            4'd2:  seq_emit_data = lw_w2;
            4'd3:  seq_emit_data = {7'd0, w_hi_q};
            4'd4:  seq_emit_data = m2_lda_w0;
            4'd5:  seq_emit_data = m2_lda_w1;
            4'd6:  seq_emit_data = la_w2;
            4'd7:  seq_emit_data = {7'd0, a_hi_q};
            4'd8:  seq_emit_data = m2_ls_w0;
            4'd9:  seq_emit_data = m2_ls_w1;
            4'd10: seq_emit_data = 32'h00000000;
            4'd11: seq_emit_data = m2_gm_w0;
            4'd12: seq_emit_data = m2_gm_w1;
            4'd13: seq_emit_data = m2_gm_w2;
            default: seq_emit_data = 32'd0;
          endcase
        end
      end

      ST_EPILOGUE: begin
        seq_emit_valid = 1'b1;
        seq_emit_addr  = 16'h0000;
        if (cfg_mode_q != 2'd2) begin
          // Mode 0 / Mode 1: last 2 K-tiles (6 words each: SH(cmp) [0..2] + SWAP [3..5])
          case (sub_idx_q)
            4'd0: seq_emit_data = sh_w0_cmp;
            4'd1: seq_emit_data = sh_w1_cmp;
            4'd2: seq_emit_data = 32'h00000000;
            4'd3: seq_emit_data = 32'h21005000;
            4'd4: seq_emit_data = a_w1;
            4'd5: seq_emit_data = acc_w2;
            default: seq_emit_data = 32'd0;
          endcase
        end else begin
          // Mode 2 (M32): last 1 K-tile (6 words: LS(p) [0..2] + GEMM(p) [3..5])
          case (sub_idx_q)
            4'd0: seq_emit_data = m2_ls_w0;
            4'd1: seq_emit_data = m2_ls_w1;
            4'd2: seq_emit_data = 32'h00000000;
            4'd3: seq_emit_data = m2_gm_w0;
            4'd4: seq_emit_data = m2_gm_w1;
            4'd5: seq_emit_data = m2_gm_w2;
            default: seq_emit_data = 32'd0;
          endcase
        end
      end

      ST_FENCE0: begin
        seq_emit_valid = 1'b1;
        seq_emit_addr  = 16'h0000;
        seq_emit_data  = 32'h18000000; // Fence(stop=0, dma=1, matrix=1)
      end

      ST_STORE_C: begin
        seq_emit_valid = 1'b1;
        seq_emit_addr  = 16'h0000;
        case (sub_idx_q)
          4'd0: seq_emit_data = st_w0;
          4'd1: seq_emit_data = st_w1;
          4'd2: seq_emit_data = st_w2;
          4'd3: seq_emit_data = st_w3;
          default: seq_emit_data = 32'd0;
        endcase
      end

      ST_STOP: begin
        seq_emit_valid = 1'b1;
        seq_emit_addr  = 16'h0000;
        seq_emit_data  = 32'h1C000000; // Fence(stop=1, dma=1, matrix=1)
      end

      default: begin
        seq_emit_valid = 1'b0;
        seq_emit_addr  = 16'h0000;
        seq_emit_data  = 32'h00000000;
      end
    endcase
  end

  // -------------------------------------------------------------------------
  // Downstream AXI4 Master MUX (Sequencer vs 0-cycle Passthrough)
  // -------------------------------------------------------------------------
  wire seq_m_awvalid = seq_active_q && seq_emit_valid && !seq_aw_done_q;
  wire seq_m_wvalid  = seq_active_q && seq_emit_valid && !seq_w_done_q;

  always_comb begin
    if (seq_active_q) begin
      m_axi_awvalid = seq_m_awvalid;
      m_axi_awaddr  = seq_emit_addr;
      m_axi_awid    = 1'b0;

      m_axi_wvalid  = seq_m_wvalid;
      m_axi_wdata   = seq_emit_data;
      m_axi_wstrb   = 4'hF;

      m_axi_bready  = 1'b1; // Continuously drain AXI4FSA Queue2_RegMapperOutput

      m_axi_arvalid = 1'b0;
      m_axi_araddr  = 16'h0000;
      m_axi_arid    = 1'b0;
      m_axi_arsize  = 3'd2;
      m_axi_rready  = 1'b0;
    end else begin
      m_axi_awvalid = pt_wr_en ? s_axi_awvalid : 1'b0;
      m_axi_awaddr  = s_axi_awaddr[15:0];
      m_axi_awid    = s_axi_awid[0];

      m_axi_wvalid  = pt_wr_en ? s_axi_wvalid  : 1'b0;
      m_axi_wdata   = s_axi_wdata;
      m_axi_wstrb   = s_axi_wstrb;

      m_axi_bready  = (!csr_bvalid_q) ? s_axi_bready : 1'b0;

      m_axi_arvalid = pt_rd_en ? s_axi_arvalid : 1'b0;
      m_axi_araddr  = s_axi_araddr[15:0];
      m_axi_arid    = s_axi_arid[0];
      m_axi_arsize  = s_axi_arsize;

      m_axi_rready  = (!csr_rvalid_q) ? s_axi_rready : 1'b0;
    end
  end

  // Sequencer beat completion & B response fire
  wire seq_aw_fire   = seq_m_awvalid && m_axi_awready;
  wire seq_w_fire    = seq_m_wvalid  && m_axi_wready;
  wire seq_beat_done = seq_active_q && seq_emit_valid &&
                       (seq_aw_done_q || seq_aw_fire) &&
                       (seq_w_done_q  || seq_w_fire);
  wire seq_b_fire    = seq_active_q && m_axi_bvalid; // m_axi_bready == 1'b1 when seq_active_q

  // Helper: next slot (mod 4 for Mode 0, mod 3 for Mode 1)
  function automatic logic [1:0] next_slot(input logic [1:0] s, input logic [1:0] mode);
    if (mode == 2'd1) begin
      return (s == 2'd2) ? 2'd0 : (s + 2'd1);
    end else begin
      return s + 2'd1; // wraps 3 -> 0 naturally
    end
  endfunction

  // CSR read mux
  logic [31:0] csr_rd_mux;
  always_comb begin
    case (ar_word)
      OFF_W_BASE:   csr_rd_mux = csr_w_base_q;
      OFF_A_BASE:   csr_rd_mux = csr_a_base_q;
      OFF_CFG:      csr_rd_mux = csr_cfg_q;
      OFF_OUT_BASE: csr_rd_mux = csr_out_base_q;
      OFF_GO_STAT:  csr_rd_mux = {11'd0, seq_state_q, seq_words_pushed_q, seq_busy};
      OFF_MAGIC:    csr_rd_mux = SEQ_MAGIC_VAL;
      default:      csr_rd_mux = 32'd0;
    endcase
  end

  // Helper: transition after finishing all batch_n N-tiles
  seq_state_e post_tiles_next_state;
  always_comb begin
    if (cfg_auto_store_c_q)    post_tiles_next_state = ST_FENCE0;
    else if (cfg_auto_stop_q)  post_tiles_next_state = ST_STOP;
    else                       post_tiles_next_state = ST_WAIT_B;
  end

  // -------------------------------------------------------------------------
  // Sequential Logic: CSRs, Pending Trackers, and Sequencer FSM
  // -------------------------------------------------------------------------
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      seq_state_q        <= ST_IDLE;
      seq_active_q       <= 1'b0;
      go_pending_q       <= 1'b0;
      seq_words_pushed_q <= 16'd0;

      csr_w_base_q       <= 32'd0;
      csr_a_base_q       <= 32'd0;
      csr_cfg_q          <= 32'd0;
      csr_out_base_q     <= 32'd0;

      cfg_mode_q         <= 2'd0;
      cfg_k_tiles_q      <= 8'd0;
      cfg_batch_n_q      <= 8'd0;
      cfg_acc_row0_q     <= 8'd0;
      cfg_auto_store_c_q <= 1'b0;
      cfg_auto_stop_q    <= 1'b0;
      cfg_auto_start_q   <= 1'b0;
      cfg_w_lo_q         <= 7'd0;
      cfg_a_lo_q         <= 7'd0;
      cfg_a_hi0_q        <= 25'd0;
      cfg_a_spad0_q      <= 20'd0;
      cfg_out_base_q     <= 32'd0;

      nt_idx_q           <= 8'd0;
      k_idx_q            <= 8'd0;
      sub_idx_q          <= 4'd0;
      slot_cmp_q         <= 2'd0;
      slot_pf_q          <= 2'd2;
      w_hi_q             <= 25'd0;
      a_hi_q             <= 25'd0;
      a_spad_q           <= 20'd0;
      acc_row_q          <= 8'd0;

      pt_b_pending_q     <= 4'd0;
      pt_r_pending_q     <= 4'd0;
      seq_b_pending_q    <= 5'd0;
      pt_bid_q           <= 4'd0;
      pt_rid_q           <= 4'd0;

      csr_bvalid_q       <= 1'b0;
      csr_bid_q          <= 4'd0;
      csr_rvalid_q       <= 1'b0;
      csr_rid_q          <= 4'd0;
      csr_rdata_q        <= 32'd0;

      seq_aw_done_q      <= 1'b0;
      seq_w_done_q       <= 1'b0;
    end else begin
      // ---------------------------------------------------------------------
      // 1. Passthrough pending B/R counters & saved IDs
      // ---------------------------------------------------------------------
      pt_b_pending_q <= pt_b_pending_q + {3'd0, pt_aw_fire} - {3'd0, pt_b_fire};
      pt_r_pending_q <= pt_r_pending_q + {3'd0, pt_ar_fire} - {3'd0, pt_r_fire};
      if (pt_aw_fire) pt_bid_q <= s_axi_awid;
      if (pt_ar_fire) pt_rid_q <= s_axi_arid;

      // ---------------------------------------------------------------------
      // 2. Sequencer pending B counter
      // ---------------------------------------------------------------------
      seq_b_pending_q <= seq_b_pending_q + {4'd0, seq_beat_done} - {4'd0, seq_b_fire};

      // ---------------------------------------------------------------------
      // 3. Internal CSR B/R response handshake
      // ---------------------------------------------------------------------
      if (csr_bvalid_q && s_axi_bready) begin
        csr_bvalid_q <= 1'b0;
      end
      if (csr_rvalid_q && s_axi_rready) begin
        csr_rvalid_q <= 1'b0;
      end

      if (csr_rd_fire) begin
        csr_rvalid_q <= 1'b1;
        csr_rid_q    <= s_axi_arid;
        csr_rdata_q  <= csr_rd_mux;
      end

      if (csr_wr_fire) begin
        csr_bvalid_q <= 1'b1;
        csr_bid_q    <= s_axi_awid;

        case (aw_word)
          OFF_W_BASE: begin
            if (s_axi_wstrb[0]) csr_w_base_q[ 7: 0] <= s_axi_wdata[ 7: 0];
            if (s_axi_wstrb[1]) csr_w_base_q[15: 8] <= s_axi_wdata[15: 8];
            if (s_axi_wstrb[2]) csr_w_base_q[23:16] <= s_axi_wdata[23:16];
            if (s_axi_wstrb[3]) csr_w_base_q[31:24] <= s_axi_wdata[31:24];
          end
          OFF_A_BASE: begin
            if (s_axi_wstrb[0]) csr_a_base_q[ 7: 0] <= s_axi_wdata[ 7: 0];
            if (s_axi_wstrb[1]) csr_a_base_q[15: 8] <= s_axi_wdata[15: 8];
            if (s_axi_wstrb[2]) csr_a_base_q[23:16] <= s_axi_wdata[23:16];
            if (s_axi_wstrb[3]) csr_a_base_q[31:24] <= s_axi_wdata[31:24];
          end
          OFF_CFG: begin
            if (s_axi_wstrb[0]) csr_cfg_q[ 7: 0] <= s_axi_wdata[ 7: 0];
            if (s_axi_wstrb[1]) csr_cfg_q[15: 8] <= s_axi_wdata[15: 8];
            if (s_axi_wstrb[2]) csr_cfg_q[23:16] <= s_axi_wdata[23:16];
            if (s_axi_wstrb[3]) csr_cfg_q[31:24] <= s_axi_wdata[31:24];
          end
          OFF_OUT_BASE: begin
            if (s_axi_wstrb[0]) csr_out_base_q[ 7: 0] <= s_axi_wdata[ 7: 0];
            if (s_axi_wstrb[1]) csr_out_base_q[15: 8] <= s_axi_wdata[15: 8];
            if (s_axi_wstrb[2]) csr_out_base_q[23:16] <= s_axi_wdata[23:16];
            if (s_axi_wstrb[3]) csr_out_base_q[31:24] <= s_axi_wdata[31:24];
          end
          OFF_GO_STAT: begin
            if (s_axi_wstrb[0] && s_axi_wdata[0]) begin
              // Snapshot CSRs and arm sequencer
              cfg_mode_q         <= csr_cfg_q[1:0];
              cfg_k_tiles_q      <= (csr_cfg_q[11:4] < 8'd2) ? 8'd2 : csr_cfg_q[11:4];
              cfg_batch_n_q      <= (csr_cfg_q[19:12] == 8'd0) ? 8'd1 : csr_cfg_q[19:12];
              cfg_acc_row0_q     <= csr_cfg_q[27:20];
              cfg_auto_store_c_q <= csr_cfg_q[28];
              cfg_auto_stop_q    <= csr_cfg_q[29];
              cfg_auto_start_q   <= csr_cfg_q[30];
              cfg_w_lo_q         <= csr_w_base_q[6:0];
              cfg_a_lo_q         <= csr_a_base_q[6:0];
              cfg_a_hi0_q        <= csr_a_base_q[31:7];
              cfg_a_spad0_q      <= csr_a_base_q[19:0];
              cfg_out_base_q     <= csr_out_base_q;

              w_hi_q             <= csr_w_base_q[31:7];
              a_hi_q             <= csr_a_base_q[31:7];
              a_spad_q           <= csr_a_base_q[19:0];
              acc_row_q          <= csr_cfg_q[27:20];
              nt_idx_q           <= 8'd0;
              k_idx_q            <= 8'd0;
              sub_idx_q          <= 4'd0;
              slot_cmp_q         <= 2'd0;
              slot_pf_q          <= 2'd2;
              seq_words_pushed_q <= 16'd0;
              seq_aw_done_q      <= 1'b0;
              seq_w_done_q       <= 1'b0;

              go_pending_q       <= 1'b1;
              seq_state_q        <= ST_WAIT_PT;
            end
          end
          default: ;
        endcase
      end

      // ---------------------------------------------------------------------
      // 4. Sequencer AW/W partial-handshake tracking
      // ---------------------------------------------------------------------
      if (seq_active_q && seq_emit_valid) begin
        if (seq_beat_done) begin
          seq_aw_done_q <= 1'b0;
          seq_w_done_q  <= 1'b0;
          if (seq_state_q != ST_START) begin
            seq_words_pushed_q <= seq_words_pushed_q + 16'd1;
          end
        end else begin
          if (seq_aw_fire) seq_aw_done_q <= 1'b1;
          if (seq_w_fire)  seq_w_done_q  <= 1'b1;
        end
      end

      // ---------------------------------------------------------------------
      // 5. Sequencer Main FSM
      // ---------------------------------------------------------------------
      case (seq_state_q)
        ST_IDLE: ;

        ST_WAIT_PT: begin
          // Wait until ALL passthrough B/R responses have drained before taking the bus
          if (go_pending_q && (pt_b_pending_q == 4'd0) && (pt_r_pending_q == 4'd0)) begin
            go_pending_q <= 1'b0;
            seq_active_q <= 1'b1;
            sub_idx_q    <= 4'd0;
            if (cfg_auto_start_q) seq_state_q <= ST_START;
            else                  seq_state_q <= ST_PROLOGUE;
          end
        end

        ST_START: begin
          if (seq_beat_done) begin
            sub_idx_q   <= 4'd0;
            seq_state_q <= ST_PROLOGUE;
          end
        end

        ST_PROLOGUE: begin
          if (seq_beat_done) begin
            if (cfg_mode_q != 2'd2) begin
              // Mode 0 / 1: 8 words (sub 0..7); w_hi += 8 on sub 3 and sub 7
              if (sub_idx_q == 4'd3) begin
                w_hi_q    <= w_hi_q + 25'd8;
                sub_idx_q <= 4'd4;
              end else if (sub_idx_q == 4'd7) begin
                w_hi_q     <= w_hi_q + 25'd8;
                sub_idx_q  <= 4'd0;
                k_idx_q    <= 8'd0;
                slot_cmp_q <= 2'd0;
                slot_pf_q  <= 2'd2;
                if (cfg_k_tiles_q == 8'd2) seq_state_q <= ST_EPILOGUE;
                else                       seq_state_q <= ST_KLOOP;
              end else begin
                sub_idx_q <= sub_idx_q + 4'd1;
              end
            end else begin
              // Mode 2 (M32): 8 words (sub 0..3 LD_W0, sub 4..7 LD_A0)
              if (sub_idx_q == 4'd3) begin
                w_hi_q    <= w_hi_q + 25'd8;
                sub_idx_q <= 4'd4;
              end else if (sub_idx_q == 4'd7) begin
                a_hi_q      <= a_hi_q + 25'd8;
                sub_idx_q   <= 4'd0;
                k_idx_q     <= 8'd0;
                seq_state_q <= ST_KLOOP;
              end else begin
                sub_idx_q <= sub_idx_q + 4'd1;
              end
            end
          end
        end

        ST_KLOOP: begin
          if (seq_beat_done) begin
            if (cfg_mode_q != 2'd2) begin
              // Mode 0 / 1: 10 words per K-tile (sub 0..9)
              if (sub_idx_q == 4'd3) begin
                w_hi_q    <= w_hi_q + 25'd8;
                sub_idx_q <= 4'd4;
              end else if (sub_idx_q == 4'd9) begin
                sub_idx_q  <= 4'd0;
                a_spad_q   <= a_spad_q + 20'd1;
                slot_cmp_q <= next_slot(slot_cmp_q, cfg_mode_q);
                slot_pf_q  <= next_slot(slot_pf_q,  cfg_mode_q);
                k_idx_q    <= k_idx_q + 8'd1;
                if (k_idx_q == (cfg_k_tiles_q - 8'd3)) begin
                  seq_state_q <= ST_EPILOGUE;
                end
              end else begin
                sub_idx_q <= sub_idx_q + 4'd1;
              end
            end else begin
              // Mode 2 (M32): 14 words per K-tile (sub 0..13)
              if (sub_idx_q == 4'd3) begin
                w_hi_q    <= w_hi_q + 25'd8;
                sub_idx_q <= 4'd4;
              end else if (sub_idx_q == 4'd7) begin
                a_hi_q    <= a_hi_q + 25'd8;
                sub_idx_q <= 4'd8;
              end else if (sub_idx_q == 4'd13) begin
                sub_idx_q <= 4'd0;
                k_idx_q   <= k_idx_q + 8'd1;
                if (k_idx_q == (cfg_k_tiles_q - 8'd2)) begin
                  seq_state_q <= ST_EPILOGUE;
                end
              end else begin
                sub_idx_q <= sub_idx_q + 4'd1;
              end
            end
          end
        end

        ST_EPILOGUE: begin
          if (seq_beat_done) begin
            if (sub_idx_q == 4'd5) begin
              sub_idx_q <= 4'd0;
              if (k_idx_q == (cfg_k_tiles_q - 8'd1)) begin
                // Finished this N-tile!
                if (nt_idx_q == (cfg_batch_n_q - 8'd1)) begin
                  seq_state_q <= post_tiles_next_state;
                end else begin
                  // Advance to next consecutive N-tile (w_hi_q is ALREADY at next N-tile!)
                  nt_idx_q    <= nt_idx_q + 8'd1;
                  acc_row_q   <= acc_row_q + 8'd1;
                  a_spad_q    <= cfg_a_spad0_q;
                  a_hi_q      <= cfg_a_hi0_q;
                  k_idx_q     <= 8'd0;
                  slot_cmp_q  <= 2'd0;
                  slot_pf_q   <= 2'd2;
                  seq_state_q <= ST_PROLOGUE;
                end
              end else begin
                // Mode 0/1: second-to-last K-tile -> last K-tile
                k_idx_q    <= k_idx_q + 8'd1;
                a_spad_q   <= a_spad_q + 20'd1;
                slot_cmp_q <= next_slot(slot_cmp_q, cfg_mode_q);
              end
            end else begin
              sub_idx_q <= sub_idx_q + 4'd1;
            end
          end
        end

        ST_FENCE0: begin
          if (seq_beat_done) begin
            sub_idx_q   <= 4'd0;
            seq_state_q <= ST_STORE_C;
          end
        end

        ST_STORE_C: begin
          if (seq_beat_done) begin
            if (sub_idx_q == 4'd3) begin
              sub_idx_q <= 4'd0;
              if (cfg_auto_stop_q) seq_state_q <= ST_STOP;
              else                 seq_state_q <= ST_WAIT_B;
            end else begin
              sub_idx_q <= sub_idx_q + 4'd1;
            end
          end
        end

        ST_STOP: begin
          if (seq_beat_done) begin
            sub_idx_q   <= 4'd0;
            seq_state_q <= ST_WAIT_B;
          end
        end

        ST_WAIT_B: begin
          // Deassert seq_active ONLY when seq_b_pending_q has already reached 0
          // (breaks m_axi_bvalid -> FSM combinational path and guarantees 0 B-leak)
          if (seq_b_pending_q == 5'd0) begin
            seq_active_q <= 1'b0;
            seq_state_q  <= ST_IDLE;
          end
        end

        default: begin
          seq_active_q <= 1'b0;
          seq_state_q  <= ST_IDLE;
        end
      endcase
    end
  end

endmodule
