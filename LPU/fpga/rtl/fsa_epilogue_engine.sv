`timescale 1ns/1ps
// =============================================================================
// fsa_epilogue_engine.sv -- [Beta] - Hephaestus (v108_beta_hephaestus)
//
// 4-Lane Parallel FP32 Hardware Epilogue & LayerNorm Engine attached directly
// to the 128-bit On-Chip SRAM port (io_fsa_sram_axi via axi4_arb2_128).
//
// Reuses CVFPU blocks already compiled into LPUChiselSubsystemHighmem.sv:
//   - 4x fpnew_fma          (FP32, NumPipeRegs=2, DISTRIBUTED, RNE)
//   - 4x fpnew_cast_multi   (FP32 <-> INT16/INT32, NumPipeRegs=1, BEFORE)
//   - 1x fpnew_divsqrt_th_32 (FP32 DIV/SQRT, NumPipeRegs=1, AFTER)
//   - 2x Dual-Port BRAM18K  (257x64-bit Pade [9/8] Symmetric GELU LUT)
//   - 12 KB Local Param BRAM (768x128-bit: up to 3072 FP32 bias or 3072 gamma+beta)
//
// MMIO Window (0x3000_0100 .. 0x3000_02FF, plus 0x3000_1000..0x3000_1FFF Param Window):
//   0x100 EPI_MAGIC       (RO)  : 32'h4550_4908 ("EPI\x08")
//   0x104 EPI_CTRL        (RW)  : [0]START(W1P) [3:1]MODE [4]USE_BIAS [5]OUT_I8_KTILED
//                                 [6]ACCUM_MAXABS [7]AUTO_REQUANT [8]BIAS_PRELOAD
//                                 [9]BIAS_IS_FP32 [10]CALC_LN_STATS [11]LN_USE_PRESTAT
//                                 [12]PER_ROW_GAIN [13]USE_ROW_DST [14]OUT_I8_DIRECT
//   0x108 EPI_STATUS      (RO)  : {BEATS_DONE[15:0], 8'd0, FSM_STATE[3:0], 1'b0, ERR, DONE, BUSY}
//   0x10C EPI_SRC_A       (RW)  : SRAM base addr A (0x200x_xxx0, 16B aligned)
//   0x110 EPI_SRC_B       (RW)  : SRAM base addr B (bias or ln_gamma_i16)
//   0x114 EPI_SRC_C       (RW)  : SRAM base addr C (res_old or ln_beta_i16)
//   0x118 EPI_DST         (RW)  : SRAM dest addr (linear or K-tiled base)
//   0x11C EPI_DIM         (RW)  : [15:0]LEN (mult of 4, <=4096), [23:16]ROWS (1..32), [31:24]ROW_START
//   0x120 EPI_STRIDE      (RW)  : [15:0]SRC_ROW_STRIDE, [31:16]DST_ROW_STRIDE
//   0x124 EPI_GAIN        (RW)  : FP32 gain / inv_scale / inv_d (reset 1.0f)
//   0x128 EPI_BGAIN       (RW)  : FP32 bgain / inv_256 (reset 1/256.0f)
//   0x12C EPI_MAX_ABS     (RW)  : FP32 max_abs (Modes 0,1,4)
//   0x130 EPI_OUT_SCALE   (RO)  : FP32 sc = max_abs/127.0f (Mode 4 AUTO_REQUANT)
//   0x134 EPI_PERF_CYC    (RO)  : Hardware cycle counter (START -> DONE)
//   0x138 EPI_SUM_F32     (RW)  : FP32 Sum(x) (Mode 2 CALC_LN_STATS / Mode 4 LN_USE_PRESTAT)
//   0x13C EPI_SUMSQ_F32   (RW)  : FP32 Sum(x^2)
//   0x140 EPI_LN_SCRATCH  (RW)  : SRAM 3 KB temp buffer for Mode 4 AUTO_REQUANT
//   0x144 EPI_ERR_FLAGS   (RW1C): [0]ADDR_OOB [1]WR_WHILE_BUSY [2]BAD_DIM [3]AXI_RESP_ERR
//   0x180..0x1FC EPI_ROW_MAX[0..31]  (RW): Per-row FP32 max_abs (ROWS=1..32)
//   0x200..0x27C EPI_ROW_GAIN[0..31] (RW): Per-row FP32 gain (GPT2_DYNAMIC_ACT_SCALE)
//   0x280..0x2FC EPI_ROW_DST[0..31]  (RW): Per-row SRAM dst addr (scattered V_f / FC1_f)
//   0x1000..0x1FFF Local Param Window (RW when idle): direct CPU write/read to first 4 KB of Param BRAM
//
// Arithmetic exactness (0 ULP vs RV32IMF GCC -O3 gpt2_mdsl_126_v107_wp1_fpga.elf):
//   - Mode 0: fmadd(itof(a), gain, bias_f) [+ optional clamp/RMM INT8 for Q/K]
//   - Mode 1: x = fmadd(itof(a), gain, bias_f); u = min(|x|*64, 256); idx = rtz(u);
//             frac = u - itof(idx); tail = fmadd(frac, slp, val); g = max(x,0) + tail
//   - Mode 2: t = fmadd(itof(a), gain, res_old); v = fmadd(bias_raw, bgain, t) [+ stats]
//   - Mode 3: clamp(x * inv_scale, -128, +127) -> f2i(RMM) -> linear or K-tiled 128b pack
//   - Mode 4: Pass1(sum,sumsq) -> Scalar(mean, var=fmsub(sumsq,inv_d,mean^2), sqrt, div)
//             -> Pass2(y = fmadd(x - mean, itof(gamma)*scale_g, itof(beta)*inv_256))
//             [+ optional AUTO_REQUANT -> sc, inv_sc, Mode 3 linear/K-tiled]
// =============================================================================

module fsa_epilogue_engine #(
  parameter int CSR_ADDR_W  = 32,
  parameter int CSR_DATA_W  = 32,
  parameter int CSR_ID_W    = 4,
  parameter int SRAM_ADDR_W = 32,
  parameter int SRAM_DATA_W = 128,
  parameter int SRAM_STRB_W = SRAM_DATA_W / 8,
  parameter int SRAM_ID_W   = 4
) (
  input  logic                   clk_i,
  input  logic                   rst_ni,

  // ---------------- AXI4 32-bit Control Slave (from i_axi_sys_demux m1) -----
  input  logic                   s_axi_awvalid,
  output logic                   s_axi_awready,
  input  logic [CSR_ADDR_W-1:0]  s_axi_awaddr,
  input  logic [CSR_ID_W-1:0]    s_axi_awid,
  input  logic [7:0]             s_axi_awlen,
  input  logic [2:0]             s_axi_awsize,
  input  logic [1:0]             s_axi_awburst,
  input  logic                   s_axi_wvalid,
  output logic                   s_axi_wready,
  input  logic [CSR_DATA_W-1:0]  s_axi_wdata,
  input  logic [3:0]             s_axi_wstrb,
  input  logic                   s_axi_wlast,
  output logic                   s_axi_bvalid,
  input  logic                   s_axi_bready,
  output logic [CSR_ID_W-1:0]    s_axi_bid,
  output logic [1:0]             s_axi_bresp,
  input  logic                   s_axi_arvalid,
  output logic                   s_axi_arready,
  input  logic [CSR_ADDR_W-1:0]  s_axi_araddr,
  input  logic [CSR_ID_W-1:0]    s_axi_arid,
  input  logic [7:0]             s_axi_arlen,
  input  logic [2:0]             s_axi_arsize,
  input  logic [1:0]             s_axi_arburst,
  output logic                   s_axi_rvalid,
  input  logic                   s_axi_rready,
  output logic [CSR_DATA_W-1:0]  s_axi_rdata,
  output logic [CSR_ID_W-1:0]    s_axi_rid,
  output logic [1:0]             s_axi_rresp,
  output logic                   s_axi_rlast,

  // ---------------- AXI4 128-bit SRAM Master (to i_fsa_sram_arb m1) ---------
  output logic                   m_sram_awvalid,
  input  logic                   m_sram_awready,
  output logic [SRAM_ADDR_W-1:0] m_sram_awaddr,
  output logic [SRAM_ID_W-1:0]   m_sram_awid,
  output logic [7:0]             m_sram_awlen,
  output logic [2:0]             m_sram_awsize,
  output logic [1:0]             m_sram_awburst,
  output logic                   m_sram_wvalid,
  input  logic                   m_sram_wready,
  output logic [SRAM_DATA_W-1:0] m_sram_wdata,
  output logic [SRAM_STRB_W-1:0] m_sram_wstrb,
  output logic                   m_sram_wlast,
  input  logic                   m_sram_bvalid,
  output logic                   m_sram_bready,
  input  logic [SRAM_ID_W-1:0]   m_sram_bid,
  input  logic [1:0]             m_sram_bresp,
  output logic                   m_sram_arvalid,
  input  logic                   m_sram_arready,
  output logic [SRAM_ADDR_W-1:0] m_sram_araddr,
  output logic [SRAM_ID_W-1:0]   m_sram_arid,
  output logic [7:0]             m_sram_arlen,
  output logic [2:0]             m_sram_arsize,
  output logic [1:0]             m_sram_arburst,
  input  logic                   m_sram_rvalid,
  output logic                   m_sram_rready,
  input  logic [SRAM_DATA_W-1:0] m_sram_rdata,
  input  logic [SRAM_ID_W-1:0]   m_sram_rid,
  input  logic [1:0]             m_sram_rresp,
  input  logic                   m_sram_rlast
);

  // ===========================================================================
  // Constants & GELU LUT ROM
  // ===========================================================================
  localparam logic [31:0] EPI_MAGIC_VAL  = 32'h4550_4908; // "EPI\x08"

  localparam logic [31:0] FP32_ZERO      = 32'h0000_0000;
  localparam logic [31:0] FP32_ONE       = 32'h3F80_0000;
  localparam logic [31:0] FP32_64        = 32'h4280_0000;
  localparam logic [31:0] FP32_256       = 32'h4380_0000;
  localparam logic [31:0] FP32_POS_127   = 32'h42FE_0000;
  localparam logic [31:0] FP32_NEG_128   = 32'hC300_0000;
  localparam logic [31:0] FP32_INV_127   = 32'h3C01_0204;
  localparam logic [31:0] FP32_INV_256   = 32'h3B80_0000;
  localparam logic [31:0] FP32_EPS_1E5   = 32'h3727_C5AC;

  localparam logic [2:0] MODE_DEQUANT_BIAS = 3'd0;
  localparam logic [2:0] MODE_GELU         = 3'd1;
  localparam logic [2:0] MODE_RESIDUAL     = 3'd2;
  localparam logic [2:0] MODE_REQUANT      = 3'd3;
  localparam logic [2:0] MODE_LAYERNORM    = 3'd4;

  // CVFPU format masks: FP32 only (bit 0 in [0:4]), INT16 & INT32 (bits 1,2 in [0:3])
  localparam fpnew_pkg::fmt_logic_t  CAST_FP_FMT  = 5'b10000;
  localparam fpnew_pkg::ifmt_logic_t CAST_INT_FMT = 4'b0110;

  `include "fsa_epilogue_gelu_lut.vh"

  // Unused AXI4 control burst attributes (bridge emits single-beat INCR)
  wire _unused_ok = &{1'b0, s_axi_awlen, s_axi_awsize, s_axi_awburst, s_axi_wlast,
                      s_axi_arlen, s_axi_arsize, s_axi_arburst, m_sram_bid, m_sram_rlast};

  // ===========================================================================
  // Pure Combinational IEEE-754 FP32 Helpers (0 ULP matching RV32F fmin/fmax/fabs)
  // ===========================================================================
  function automatic logic fp32_is_nan(input logic [31:0] a);
    return (a[30:23] == 8'hFF) && (a[22:0] != 23'd0);
  endfunction

  function automatic logic fp32_lt(input logic [31:0] a, input logic [31:0] b);
    if ((a[30:0] == 31'd0) && (b[30:0] == 31'd0)) return 1'b0;
    if (a[31] != b[31]) return a[31];
    if (!a[31])         return (a[30:0] < b[30:0]);
    else                return (a[30:0] > b[30:0]);
  endfunction

  function automatic logic [31:0] fp32_min(input logic [31:0] a, input logic [31:0] b);
    if (fp32_is_nan(a)) return b;
    if (fp32_is_nan(b)) return a;
    if ((a[30:0] == 31'd0) && (b[30:0] == 31'd0))
      return (a[31] || b[31]) ? 32'h8000_0000 : 32'h0000_0000;
    return fp32_lt(a, b) ? a : b;
  endfunction

  function automatic logic [31:0] fp32_max(input logic [31:0] a, input logic [31:0] b);
    if (fp32_is_nan(a)) return b;
    if (fp32_is_nan(b)) return a;
    if ((a[30:0] == 31'd0) && (b[30:0] == 31'd0))
      return (a[31] && b[31]) ? 32'h8000_0000 : 32'h0000_0000;
    return fp32_lt(a, b) ? b : a;
  endfunction

  function automatic logic [31:0] fp32_max_abs(input logic [31:0] cur_ma, input logic [31:0] x);
    logic [31:0] ax;
    if (fp32_is_nan(x)) return cur_ma;
    ax = {1'b0, x[30:0]};
    return (ax > cur_ma) ? ax : cur_ma;
  endfunction

  function automatic logic [31:0] fp32_clamp_i8(input logic [31:0] v);
    return fp32_max(fp32_min(v, FP32_POS_127), FP32_NEG_128);
  endfunction

  function automatic logic addr_valid_sram(input logic [31:0] a);
    return (a[31:20] == 12'h200) && (a[3:0] == 4'h0);
  endfunction

  // ===========================================================================
  // CSR Registers & Latched Active Configuration
  // ===========================================================================
  logic [31:0] csr_ctrl_q;
  logic [31:0] csr_src_a_q;
  logic [31:0] csr_src_b_q;
  logic [31:0] csr_src_c_q;
  logic [31:0] csr_dst_q;
  logic [31:0] csr_dim_q;
  logic [31:0] csr_stride_q;
  logic [31:0] csr_gain_q;
  logic [31:0] csr_bgain_q;
  logic [31:0] csr_max_abs_q;
  logic [31:0] csr_out_scale_q;
  logic [31:0] csr_perf_cyc_q;
  logic [31:0] csr_sum_f32_q;
  logic [31:0] csr_sumsq_f32_q;
  logic [31:0] csr_ln_scratch_q;
  logic [3:0]  csr_err_flags_q;

  logic [31:0] row_max_q  [0:31];
  logic [31:0] row_gain_q [0:31];
  logic [31:0] row_dst_q  [0:31];

  // Latched configuration upon START
  logic [2:0]  cfg_mode_q;
  logic        cfg_use_bias_q;
  logic        cfg_out_i8_ktiled_q;
  logic        cfg_accum_maxabs_q;
  logic        cfg_auto_requant_q;
  logic        cfg_bias_preload_q;
  logic        cfg_bias_is_fp32_q;
  logic        cfg_calc_ln_stats_q;
  logic        cfg_ln_use_prestat_q;
  logic        cfg_per_row_gain_q;
  logic        cfg_use_row_dst_q;
  logic        cfg_out_i8_direct_q;

  logic [31:0] cfg_src_a_q;
  logic [31:0] cfg_src_b_q;
  logic [31:0] cfg_src_c_q;
  logic [31:0] cfg_dst_q;
  logic [31:0] cfg_ln_scratch_q;
  logic [15:0] cfg_len_q;
  logic [7:0]  cfg_rows_q;
  logic [7:0]  cfg_row_start_q;
  logic [15:0] cfg_src_stride_q;
  logic [15:0] cfg_dst_stride_q;
  logic [31:0] cfg_gain_q;
  logic [31:0] cfg_bgain_q;

  logic        busy_q;
  logic        done_q;
  logic [15:0] beats_done_q;

  // ===========================================================================
  // 12 KB Local Param BRAM (768 x 128-bit = 3072 FP32 or 3072 gamma + 3072 beta)
  // ===========================================================================
  (* ram_style = "block" *) logic [127:0] param_ram [0:767];
  logic        param_wr_en;
  logic [9:0]  param_wr_addr;
  logic [127:0] param_wr_data;
  logic [15:0] param_wr_strb;
  logic [9:0]  param_rd_addr;
  logic [127:0] param_rd_data_q;

  always_ff @(posedge clk_i) begin
    if (param_wr_en) begin
      for (int b = 0; b < 16; b++) begin
        if (param_wr_strb[b]) begin
          param_ram[param_wr_addr][b*8 +: 8] <= param_wr_data[b*8 +: 8];
        end
      end
    end
    param_rd_data_q <= param_ram[param_rd_addr];
  end

  // ===========================================================================
  // Master FSM States (status code matches spec Section 2: 0..7)
  // ===========================================================================
  typedef enum logic [3:0] {
    MS_IDLE          = 4'd0,
    MS_LD_PARAM      = 4'd1, // DMA preload SRC_B (and SRC_C beta in Mode 4)
    MS_PASS1         = 4'd2, // Mode 4 Pass 1: sum & sumsq
    MS_LN_SCALAR     = 4'd3, // Mode 4 scalar: mean, var, sqrt, inv_std, scale_g
    MS_MAIN_RUN      = 4'd4, // Modes 0,1,2,3 OR Mode 4 Pass 2
    MS_LN_WAIT_WR    = 4'd5, // Drain Pass 2 scratch writes + compute sc & inv_sc
    MS_REQUANT       = 4'd6, // Mode 4 Auto-Requant pass (scratch -> DST)
    MS_DRAIN         = 4'd7, // Wait all AXI B responses -> DONE
    MS_ERR           = 4'd8
  } master_state_e;

  master_state_e ms_q;

  logic [3:0] fsm_status_code;
  always_comb begin
    unique case (ms_q)
      MS_IDLE:       fsm_status_code = 4'd0;
      MS_LD_PARAM:   fsm_status_code = 4'd1;
      MS_PASS1:      fsm_status_code = 4'd2;
      MS_LN_SCALAR:  fsm_status_code = 4'd3;
      MS_MAIN_RUN:   fsm_status_code = 4'd4;
      MS_LN_WAIT_WR: fsm_status_code = 4'd5;
      MS_REQUANT:    fsm_status_code = 4'd5;
      MS_DRAIN:      fsm_status_code = 4'd6;
      default:       fsm_status_code = 4'd7;
    endcase
  end

  // ===========================================================================
  // AXI4 32-bit CSR Slave Interface (Single-cycle R/W, handles 0x1000 Param BRAM)
  // ===========================================================================
  logic            csr_aw_hold_q;
  logic [CSR_ADDR_W-1:0] csr_aw_addr_q;
  logic [CSR_ID_W-1:0]   csr_aw_id_q;
  logic            csr_bvalid_q;
  logic [CSR_ID_W-1:0]   csr_bid_q;

  logic            csr_rvalid_q;
  logic [31:0]     csr_rdata_q;
  logic [CSR_ID_W-1:0]   csr_rid_q;
  logic            csr_param_rd_pend_q;
  logic [1:0]      csr_param_rd_lane_q;
  logic [CSR_ID_W-1:0]   csr_param_rd_id_q;

  // Accept AW+W atomically or AW then W (matches tlul128_to_axi4_32bit_bridge)
  assign s_axi_awready = !csr_aw_hold_q && !csr_bvalid_q;
  assign s_axi_wready  = !csr_bvalid_q && (csr_aw_hold_q || s_axi_awvalid);
  assign s_axi_bvalid  = csr_bvalid_q;
  assign s_axi_bid     = csr_bid_q;
  assign s_axi_bresp   = 2'b00;

  assign s_axi_arready = !csr_rvalid_q && !csr_param_rd_pend_q;
  assign s_axi_rvalid  = csr_rvalid_q;
  assign s_axi_rdata   = csr_rdata_q;
  assign s_axi_rid     = csr_rid_q;
  assign s_axi_rresp   = 2'b00;
  assign s_axi_rlast   = 1'b1;

  wire csr_wr_fire = s_axi_wvalid && s_axi_wready;
  wire [CSR_ADDR_W-1:0] csr_wr_addr = csr_aw_hold_q ? csr_aw_addr_q : s_axi_awaddr;
  wire [CSR_ID_W-1:0]   csr_wr_id   = csr_aw_hold_q ? csr_aw_id_q   : s_axi_awid;
  wire csr_rd_fire = s_axi_arvalid && s_axi_arready;

  // CPU direct param window access (0x1000..0x1FFF -> param_ram[0..255], 4 KB)
  wire csr_wr_is_param = csr_wr_fire && csr_wr_addr[12] && !busy_q;
  wire csr_rd_is_param = csr_rd_fire && s_axi_araddr[12] && !busy_q;

  // Combinational read mux for CSR space (0x100..0x2FC)
  logic [31:0] csr_rd_comb;
  always_comb begin
    csr_rd_comb = 32'd0;
    if (s_axi_araddr[12:8] == 5'd1) begin
      if (s_axi_araddr[7]) begin
        csr_rd_comb = row_max_q[s_axi_araddr[6:2]];
      end else begin
        unique case (s_axi_araddr[6:2])
          5'h00: csr_rd_comb = EPI_MAGIC_VAL;
          5'h01: csr_rd_comb = {csr_ctrl_q[31:1], 1'b0}; // START reads as 0
          5'h02: csr_rd_comb = {beats_done_q, 8'd0, fsm_status_code, 1'b0, (|csr_err_flags_q), done_q, busy_q};
          5'h03: csr_rd_comb = csr_src_a_q;
          5'h04: csr_rd_comb = csr_src_b_q;
          5'h05: csr_rd_comb = csr_src_c_q;
          5'h06: csr_rd_comb = csr_dst_q;
          5'h07: csr_rd_comb = csr_dim_q;
          5'h08: csr_rd_comb = csr_stride_q;
          5'h09: csr_rd_comb = csr_gain_q;
          5'h0A: csr_rd_comb = csr_bgain_q;
          5'h0B: csr_rd_comb = csr_max_abs_q;
          5'h0C: csr_rd_comb = csr_out_scale_q;
          5'h0D: csr_rd_comb = csr_perf_cyc_q;
          5'h0E: csr_rd_comb = csr_sum_f32_q;
          5'h0F: csr_rd_comb = csr_sumsq_f32_q;
          5'h10: csr_rd_comb = csr_ln_scratch_q;
          5'h11: csr_rd_comb = {28'd0, csr_err_flags_q};
          default: csr_rd_comb = 32'd0;
        endcase
      end
    end else if (s_axi_araddr[12:8] == 5'd2) begin
      if (!s_axi_araddr[7]) begin
        csr_rd_comb = row_gain_q[s_axi_araddr[6:2]];
      end else begin
        csr_rd_comb = row_dst_q[s_axi_araddr[6:2]];
      end
    end
  end

  // ===========================================================================
  // Start-Time Validation (Combinational on CSR registers when START=1 written)
  // ===========================================================================
  wire start_pulse = csr_wr_fire && !busy_q && (csr_wr_addr[12:8] == 5'd1) &&
                     !csr_wr_addr[7] && (csr_wr_addr[6:2] == 5'h01) && s_axi_wdata[0];

  wire [2:0]  st_mode           = s_axi_wdata[3:1];
  wire        st_use_bias       = s_axi_wdata[4];
  wire        st_out_i8_ktiled  = s_axi_wdata[5];
  wire        st_auto_requant   = s_axi_wdata[7];
  wire        st_bias_preload   = s_axi_wdata[8];
  wire        st_use_row_dst    = s_axi_wdata[13];
  wire        st_out_i8_direct  = s_axi_wdata[14];
  wire [15:0] st_len            = csr_dim_q[15:0];
  wire [7:0]  st_rows           = csr_dim_q[23:16];
  wire [15:0] st_src_stride     = csr_stride_q[15:0];
  wire [15:0] st_dst_stride     = csr_stride_q[31:16];

  logic st_bad_dim;
  logic st_addr_oob;
  always_comb begin
    st_bad_dim  = 1'b0;
    st_addr_oob = 1'b0;

    if ((st_len == 16'd0) || (st_len[1:0] != 2'b00) || (st_len > 16'd4096) ||
        (st_rows == 8'd0) || (st_rows > 8'd32) || (st_mode > 3'd4)) begin
      st_bad_dim = 1'b1;
    end
    if ((st_mode <= MODE_RESIDUAL) && st_use_bias && (st_len > 16'd3072)) begin
      st_bad_dim = 1'b1;
    end
    if ((st_mode == MODE_LAYERNORM) && (st_len > 16'd3072)) begin
      st_bad_dim = 1'b1;
    end
    if (((st_mode == MODE_REQUANT) || ((st_mode == MODE_LAYERNORM) && st_auto_requant)) &&
        st_out_i8_ktiled && (st_len[4:0] != 5'd0)) begin
      st_bad_dim = 1'b1;
    end
    if ((st_mode == MODE_DEQUANT_BIAS) && st_out_i8_direct && (st_len[3:0] != 4'd0)) begin
      st_bad_dim = 1'b1;
    end

    if (!addr_valid_sram(csr_src_a_q)) st_addr_oob = 1'b1;
    if (((st_mode <= MODE_RESIDUAL) && st_use_bias && st_bias_preload) ||
        ((st_mode == MODE_LAYERNORM) && st_bias_preload)) begin
      if (!addr_valid_sram(csr_src_b_q)) st_addr_oob = 1'b1;
    end
    if ((st_mode == MODE_RESIDUAL) || ((st_mode == MODE_LAYERNORM) && st_bias_preload)) begin
      if (!addr_valid_sram(csr_src_c_q)) st_addr_oob = 1'b1;
    end
    if ((st_mode == MODE_LAYERNORM) && st_auto_requant) begin
      if (!addr_valid_sram(csr_ln_scratch_q)) st_addr_oob = 1'b1;
    end
    if (st_use_row_dst && !st_out_i8_ktiled && (st_mode != MODE_LAYERNORM)) begin
      for (int r = 0; r < 32; r++) begin
        if (r < int'(st_rows)) begin
          if (!addr_valid_sram(row_dst_q[r])) st_addr_oob = 1'b1;
        end
      end
    end else begin
      if (!addr_valid_sram(csr_dst_q)) st_addr_oob = 1'b1;
    end
    if (st_rows > 8'd1) begin
      if (st_src_stride[3:0] != 4'h0) st_addr_oob = 1'b1;
      if (!st_out_i8_ktiled && !st_use_row_dst && (st_dst_stride[3:0] != 4'h0)) st_addr_oob = 1'b1;
    end
  end

  // ===========================================================================
  // 4-Lane Shared CVFPU Compute Fabric (4x FMA + 4x Cast + 1x DivSqrt)
  // ===========================================================================
  logic [3:0]                  fma_in_valid;
  logic [3:0]                  fma_in_ready;
  logic [3:0][2:0][31:0]       fma_operands;
  fpnew_pkg::operation_e [3:0] fma_op;
  logic [3:0]                  fma_op_mod;
  logic [3:0]                  fma_out_valid;
  logic [3:0][31:0]            fma_result;

  logic [3:0]                   cast_in_valid;
  logic [3:0]                   cast_in_ready;
  logic [3:0][31:0]             cast_operand;
  fpnew_pkg::operation_e  [3:0] cast_op;
  fpnew_pkg::roundmode_e  [3:0] cast_rnd;
  fpnew_pkg::int_format_e [3:0] cast_ifmt;
  logic [3:0]                   cast_out_valid;
  logic [3:0][31:0]             cast_result;

  logic                  ds_in_valid;
  logic                  ds_in_ready;
  logic [1:0][31:0]      ds_operands;
  fpnew_pkg::operation_e ds_op;
  logic                  ds_out_valid;
  logic [31:0]           ds_result;

  genvar g;
  generate
    for (g = 0; g < 4; g++) begin : gen_fp_lanes
      fpnew_fma #(
        .FpFormat    ( fpnew_pkg::FP32        ),
        .NumPipeRegs ( 2                      ),
        .PipeConfig  ( fpnew_pkg::DISTRIBUTED ),
        .TagType     ( logic                  ),
        .AuxType     ( logic                  )
      ) u_fma (
        .clk_i             ( clk_i           ),
        .rst_ni            ( rst_ni          ),
        .operands_i        ( fma_operands[g] ),
        .is_boxed_i        ( 3'b111          ),
        .rnd_mode_i        ( fpnew_pkg::RNE  ),
        .op_i              ( fma_op[g]       ),
        .op_mod_i          ( fma_op_mod[g]   ),
        .tag_i             ( 1'b0            ),
        .mask_i            ( 1'b1            ),
        .aux_i             ( 1'b0            ),
        .in_valid_i        ( fma_in_valid[g] ),
        .in_ready_o        ( fma_in_ready[g] ),
        .flush_i           ( 1'b0            ),
        .result_o          ( fma_result[g]   ),
        .status_o          ( /* unused */    ),
        .extension_bit_o   ( /* unused */    ),
        .tag_o             ( /* unused */    ),
        .mask_o            ( /* unused */    ),
        .aux_o             ( /* unused */    ),
        .out_valid_o       ( fma_out_valid[g]),
        .out_ready_i       ( 1'b1            ),
        .busy_o            ( /* unused */    ),
        .reg_ena_i         ( 2'b00           ),
        .early_out_valid_o ( /* unused */    )
      );

      fpnew_cast_multi #(
        .FpFmtConfig  ( CAST_FP_FMT      ),
        .IntFmtConfig ( CAST_INT_FMT     ),
        .NumPipeRegs  ( 1                ),
        .PipeConfig   ( fpnew_pkg::BEFORE),
        .TagType      ( logic            ),
        .AuxType      ( logic            )
      ) u_cast (
        .clk_i             ( clk_i            ),
        .rst_ni            ( rst_ni           ),
        .operands_i        ( cast_operand[g]  ),
        .is_boxed_i        ( 5'b11111         ),
        .rnd_mode_i        ( cast_rnd[g]      ),
        .op_i              ( cast_op[g]       ),
        .op_mod_i          ( 1'b0             ), // signed INT16/INT32
        .src_fmt_i         ( fpnew_pkg::FP32  ),
        .dst_fmt_i         ( fpnew_pkg::FP32  ),
        .int_fmt_i         ( cast_ifmt[g]     ),
        .tag_i             ( 1'b0             ),
        .mask_i            ( 1'b1             ),
        .aux_i             ( 1'b0             ),
        .in_valid_i        ( cast_in_valid[g] ),
        .in_ready_o        ( cast_in_ready[g] ),
        .flush_i           ( 1'b0             ),
        .result_o          ( cast_result[g]   ),
        .status_o          ( /* unused */     ),
        .extension_bit_o   ( /* unused */     ),
        .tag_o             ( /* unused */     ),
        .mask_o            ( /* unused */     ),
        .aux_o             ( /* unused */     ),
        .out_valid_o       ( cast_out_valid[g]),
        .out_ready_i       ( 1'b1             ),
        .busy_o            ( /* unused */     ),
        .reg_ena_i         ( 1'b0             ),
        .early_out_valid_o ( /* unused */     )
      );
    end
  endgenerate

  fpnew_divsqrt_th_32 #(
    .NumPipeRegs ( 1               ),
    .PipeConfig  ( fpnew_pkg::AFTER),
    .TagType     ( logic           ),
    .AuxType     ( logic           )
  ) u_divsqrt (
    .clk_i             ( clk_i          ),
    .rst_ni            ( rst_ni         ),
    .operands_i        ( ds_operands    ),
    .is_boxed_i        ( 10'h3FF        ),
    .rnd_mode_i        ( fpnew_pkg::RNE ),
    .op_i              ( ds_op          ),
    .tag_i             ( 1'b0           ),
    .mask_i            ( 1'b1           ),
    .aux_i             ( 1'b0           ),
    .in_valid_i        ( ds_in_valid    ),
    .in_ready_o        ( ds_in_ready    ),
    .flush_i           ( 1'b0           ),
    .result_o          ( ds_result      ),
    .status_o          ( /* unused */   ),
    .extension_bit_o   ( /* unused */   ),
    .tag_o             ( /* unused */   ),
    .mask_o            ( /* unused */   ),
    .aux_o             ( /* unused */   ),
    .out_valid_o       ( ds_out_valid   ),
    .out_ready_i       ( 1'b1           ),
    .busy_o            ( /* unused */   ),
    .reg_ena_i         ( 1'b0           ),
    .early_out_valid_o ( /* unused */   )
  );

  // Synchronous 4-lane GELU LUT lookup (Vivado maps to 2x Dual-Port BRAM18K)
  logic        gelu_rd_en;
  logic [8:0]  gelu_rd_idx [0:3];
  logic [63:0] gelu_rd_q   [0:3];

  always_ff @(posedge clk_i) begin
    if (gelu_rd_en) begin
      gelu_rd_q[0] <= GELU_LUT_ROM[gelu_rd_idx[0]];
      gelu_rd_q[1] <= GELU_LUT_ROM[gelu_rd_idx[1]];
      gelu_rd_q[2] <= GELU_LUT_ROM[gelu_rd_idx[2]];
      gelu_rd_q[3] <= GELU_LUT_ROM[gelu_rd_idx[3]];
    end
  end

  // ===========================================================================
  // Decoupled 16-Deep AXI4 Read FIFOs (Stream A: ARID=0, Stream C: ARID=1)
  // ===========================================================================
  logic [127:0] rfa_mem [0:15];
  logic [4:0]   rfa_wr_ptr_q, rfa_rd_ptr_q;
  logic [4:0]   rfa_inflight_q;
  wire  [4:0]   rfa_count = rfa_wr_ptr_q - rfa_rd_ptr_q;
  wire  [4:0]   rfa_free  = 5'd16 - rfa_count - rfa_inflight_q;
  wire          rfa_empty = (rfa_count == 5'd0);
  wire  [127:0] rfa_dout  = rfa_mem[rfa_rd_ptr_q[3:0]];
  logic         rfa_pop;

  logic [127:0] rfc_mem [0:15];
  logic [4:0]   rfc_wr_ptr_q, rfc_rd_ptr_q;
  logic [4:0]   rfc_inflight_q;
  wire  [4:0]   rfc_count = rfc_wr_ptr_q - rfc_rd_ptr_q;
  wire  [4:0]   rfc_free  = 5'd16 - rfc_count - rfc_inflight_q;
  wire          rfc_empty = (rfc_count == 5'd0);
  wire  [127:0] rfc_dout  = rfc_mem[rfc_rd_ptr_q[3:0]];
  logic         rfc_pop;

  // Read DMA Request Generator (burst <= 8 beats -> ARLEN <= 7)
  logic        rd_a_active_q, rd_c_active_q;
  logic [31:0] rd_a_addr_q,   rd_c_addr_q;
  logic [10:0] rd_a_rem_q,    rd_c_rem_q;     // beats remaining in current row/phase
  logic        rd_rr_q;                       // alternate A and C cleanly in Mode 2

  wire [3:0] rd_a_burst_beats = (rd_a_rem_q >= 11'd8) ? 4'd8 : rd_a_rem_q[3:0];
  wire [3:0] rd_c_burst_beats = (rd_c_rem_q >= 11'd8) ? 4'd8 : rd_c_rem_q[3:0];
  wire rd_a_can_issue = rd_a_active_q && (rd_a_rem_q != 11'd0) && (rfa_free >= {1'b0, rd_a_burst_beats});
  wire rd_c_can_issue = rd_c_active_q && (rd_c_rem_q != 11'd0) && (rfc_free >= {1'b0, rd_c_burst_beats});

  logic rd_sel_c;
  always_comb begin
    if (rd_a_can_issue && rd_c_can_issue) rd_sel_c = rd_rr_q;
    else if (rd_c_can_issue)              rd_sel_c = 1'b1;
    else                                  rd_sel_c = 1'b0;
  end

  wire [3:0] rd_a_arlen4 = (rd_a_burst_beats != 4'd0) ? (rd_a_burst_beats - 4'd1) : 4'd0;
  wire [3:0] rd_c_arlen4 = (rd_c_burst_beats != 4'd0) ? (rd_c_burst_beats - 4'd1) : 4'd0;

  assign m_sram_arvalid = rd_a_can_issue || rd_c_can_issue;
  assign m_sram_araddr  = rd_sel_c ? rd_c_addr_q : rd_a_addr_q;
  assign m_sram_arid    = rd_sel_c ? 4'd1        : 4'd0;
  assign m_sram_arlen   = rd_sel_c ? {4'd0, rd_c_arlen4}
                                   : {4'd0, rd_a_arlen4};
  assign m_sram_arsize  = 3'b100; // 16 bytes/beat
  assign m_sram_arburst = 2'b01;  // INCR
  assign m_sram_rready  = 1'b1;   // FIFO space pre-reserved before AR

  wire sram_ar_hs = m_sram_arvalid && m_sram_arready;
  wire sram_r_hs  = m_sram_rvalid  && m_sram_rready;
  wire rfa_push   = sram_r_hs && (m_sram_rid == 4'd0);
  wire rfc_push   = sram_r_hs && (m_sram_rid != 4'd0);

  // ===========================================================================
  // Decoupled 16-Deep AXI4 Write Data FIFO + 8-Deep Write Command FIFO (AWLEN<=7)
  // ===========================================================================
  logic [127:0] wf_data_mem [0:15];
  logic [15:0]  wf_strb_mem [0:15];
  logic [4:0]   wf_wr_ptr_q, wf_rd_ptr_q;
  wire  [4:0]   wf_count = wf_wr_ptr_q - wf_rd_ptr_q;
  wire  [4:0]   wf_free  = 5'd16 - wf_count;
  wire          wf_empty = (wf_count == 5'd0);

  logic [31:0]  wc_addr_mem [0:7];
  logic [2:0]   wc_len_mem  [0:7];
  logic [3:0]   wc_wr_ptr_q, wc_rd_ptr_q;
  wire  [3:0]   wc_count = wc_wr_ptr_q - wc_rd_ptr_q;
  wire          wc_full  = (wc_count == 4'd8);
  wire          wc_empty = (wc_count == 4'd0);

  logic         wf_push;
  logic [127:0] wf_push_data;
  logic [15:0]  wf_push_strb;
  logic         wc_push;
  logic [31:0]  wc_push_addr;
  logic [2:0]   wc_push_len;

  // AXI Write TX FSM
  logic        wtx_active_q;
  logic        wtx_aw_done_q;
  logic [31:0] wtx_addr_q;
  logic [2:0]  wtx_len_q;
  logic [2:0]  wtx_beat_q;
  logic [7:0]  wr_out_q;

  assign m_sram_awvalid = wtx_active_q && !wtx_aw_done_q;
  assign m_sram_awaddr  = wtx_addr_q;
  assign m_sram_awid    = 4'd0;
  assign m_sram_awlen   = {5'd0, wtx_len_q};
  assign m_sram_awsize  = 3'b100; // 16 bytes/beat
  assign m_sram_awburst = 2'b01;  // INCR

  assign m_sram_wvalid  = wtx_active_q && !wf_empty;
  assign m_sram_wdata   = wf_data_mem[wf_rd_ptr_q[3:0]];
  assign m_sram_wstrb   = wf_strb_mem[wf_rd_ptr_q[3:0]];
  assign m_sram_wlast   = (wtx_beat_q == wtx_len_q);
  assign m_sram_bready  = 1'b1;

  wire sram_aw_hs = m_sram_awvalid && m_sram_awready;
  wire sram_w_hs  = m_sram_wvalid  && m_sram_wready;
  wire sram_b_hs  = m_sram_bvalid  && m_sram_bready;

  wire wr_all_drained = wc_empty && !wtx_active_q && (wr_out_q == 8'd0);

  // ===========================================================================
  // Row / Phase Progress & 4-Beat Wave Interleaved Compute Datapath
  // ===========================================================================
  logic [4:0]  cur_row_q;       // 0 .. cfg_rows_q-1
  logic [10:0] total_beats_q;   // LEN / 4 (1 .. 1024)
  logic [10:0] beat_idx_q;      // next beat index to consume from Read FIFO
  logic [1:0]  ld_subphase_q;   // 0=SRC_B (bias/gamma), 1=SRC_C (beta in Mode 4)
  logic [9:0]  ld_wr_idx_q;     // param_ram write address during ST_LD_PARAM

  // Mode 4 Scalar state
  logic [3:0]  ln_sc_step_q;
  logic [31:0] ln_mean_q;
  logic [31:0] ln_mean2_q;
  logic [31:0] ln_var_q;
  logic [31:0] ln_denom_q;
  logic [31:0] ln_inv_std_q;
  logic [31:0] ln_scale_g_q;
  logic [31:0] ln_inv_sc_q;
  logic [31:0] active_sum_q;
  logic [31:0] active_sumsq_q;

  // Active per-row parameters
  logic [31:0] cur_row_gain_w;
  logic [31:0] cur_row_dst_w;
  always_comb begin
    if (ms_q == MS_REQUANT) begin
      cur_row_gain_w = ln_inv_sc_q;
    end else if (cfg_per_row_gain_q) begin
      cur_row_gain_w = row_gain_q[cur_row_q];
    end else begin
      cur_row_gain_w = cfg_gain_q;
    end

    if ((ms_q == MS_MAIN_RUN) && (cfg_mode_q == MODE_LAYERNORM) && cfg_auto_requant_q) begin
      cur_row_dst_w = cfg_ln_scratch_q;
    end else if (cfg_use_row_dst_q && !cfg_out_i8_ktiled_q && (cfg_mode_q != MODE_LAYERNORM)) begin
      cur_row_dst_w = row_dst_q[cur_row_q];
    end else begin
      cur_row_dst_w = cfg_dst_q + ({16'd0, cfg_dst_stride_q} * {27'd0, cur_row_q});
    end
  end

  // Write burst coalescer state (per row/phase)
  logic [31:0] wb_base_addr_q;
  logic [3:0]  wb_cnt_q;        // 0..8 beats buffered for current linear burst
  logic [127:0] i8_pack_buf_q;
  logic [1:0]  i8_pack_idx_q;   // 0..3 sub-beats (4 bytes each -> 16 bytes)
  logic [9:0]  ktile_k_q;       // K-tile index (0..95)
  logic        ktile_half_q;    // 0 = first 16B beat, 1 = second 16B beat

  // Wave micro-engine (processes up to 4 beats interleaved through single 4-lane CVFPU!)
  typedef enum logic [4:0] {
    WS_IDLE           = 5'd0,
    WS_GRAB           = 5'd1,  // Pop 1..4 beats from Read FIFO (+ param_ram fetch)
    WS_PARAM_WAIT     = 5'd2,  // 1-cycle sync BRAM latency for last grabbed beat
    // Micro-op stages (each issues s=0..wave_cnt-1 back-to-back into pipelined CVFPU)
    WS_I2F_A          = 5'd3,  // cast: I2F(INT32) on w_a -> w_a
    WS_DEQ_FMA        = 5'd4,  // fma : M0/M1 fmadd(a,gain,b)/mul; M2 fmadd(a,gain,c)
    WS_RES_BIAS       = 5'd5,  // fma : M2 fmadd(b,bgain,t) or add(t,b)
    WS_GELU_MUL64     = 5'd6,  // fma : M1 u_raw = mul(|x|, 64.0f), save pos
    WS_GELU_F2I       = 5'd7,  // cast: M1 idx = f2i_rtz(min(u_raw, 256.0f))
    WS_GELU_I2F_LUT   = 5'd8,  // cast: M1 idx_f = i2f(idx) + sync BRAM GELU_LUT[idx]
    WS_GELU_SUB       = 5'd9,  // fma : M1 frac = sub(u, idx_f)
    WS_GELU_TAIL      = 5'd10, // fma : M1 tail = fmadd(frac, slp, val)
    WS_GELU_ADD       = 5'd11, // fma : M1 g = add(pos, tail)
    WS_REQ_MUL        = 5'd12, // fma : M3/AutoReq v = mul(a, inv_scale)
    WS_F2I_RMM        = 5'd13, // cast: clamp[-128,127] -> f2i_rmm(c) -> 4x int8
    // Stats reduction stages (exact 0 ULP tree per beat for Mode 2 CALC_LN_STATS & Mode 4 Pass 1)
    WS_STAT_S1        = 5'd14, // fma : [0]=v0+v1, [1]=v2+v3, [2]=v1*v1, [3]=v3*v3
    WS_STAT_S2        = 5'd15, // fma : [0]=s01+s23, [1]=fma(v0,v0,p1), [2]=fma(v2,v2,p3)
    WS_STAT_S3        = 5'd16, // fma : [0]=sum+s_beat, [1]=q01+q23
    WS_STAT_S4        = 5'd17, // fma : [0]=sumsq+q_beat
    // Mode 4 Pass 2 stages
    WS_LN_I2F_G       = 5'd18, // cast: I2F(INT16) gamma -> w_b
    WS_LN_I2F_B       = 5'd19, // cast: I2F(INT16) beta  -> w_c
    WS_LN_MUL_G       = 5'd20, // fma : g_sc = mul(gamma_f, scale_g)
    WS_LN_MUL_B       = 5'd21, // fma : b_sc = mul(beta_f, inv_256)
    WS_LN_SUB_M       = 5'd22, // fma : xm   = sub(x, mean)
    WS_LN_FMA_Y       = 5'd23, // fma : y    = fmadd(xm, g_sc, b_sc)
    // LD_PARAM bias conversion
    WS_LDP_I2F        = 5'd24, // cast: I2F(INT32) bias -> w_a
    WS_LDP_MUL        = 5'd25, // fma : mul(bias_f, bgain) -> w_a (Modes 0,1 only)
    WS_LDP_STORE      = 5'd26, // Write wave_cnt entries into param_ram
    // Emit results into Write FIFO + update max_abs
    WS_EMIT           = 5'd27
  } wave_state_e;

  wave_state_e ws_q;

  // 4-slot wave register file (each slot = 4 x 32-bit lanes)
  logic [2:0]  wave_cnt_q;      // 1..4 beats in current wave
  logic [2:0]  w_iss_q;         // issue pointer (0..wave_cnt_q)
  logic [2:0]  w_cap_q;         // capture pointer (0..wave_cnt_q)
  logic        w_need_c_q;      // current phase reads Stream C (Mode 2)
  logic        w_need_param_q;  // current phase reads param_ram
  logic [10:0] w_base_beat_q;   // beat index of slot 0
  logic [1:0]  w_stat_slot_q;   // sequential slot index 0..wave_cnt-1 during exact stats reduction

  logic [3:0][31:0] w_a_q    [0:3]; // primary data / running result
  logic [3:0][31:0] w_b_q    [0:3]; // bias / gamma / gelu val
  logic [3:0][31:0] w_c_q    [0:3]; // res_old / beta / gelu u
  logic [3:0][31:0] w_d_q    [0:3]; // gelu pos (preserved) / stat temp
  logic [3:0][31:0] w_slp_q  [0:3]; // gelu LUT slope (separate from u in w_c_q)
  logic [31:0]      w_i8_q   [0:3]; // 4 packed int8 bytes per slot

  // Param RAM port arbitration (CPU idle window vs DMA preload vs Pass 2 / Mode 0,1,2 read)
  logic        eng_param_wr_en;
  logic [9:0]  eng_param_wr_addr;
  logic [127:0] eng_param_wr_data;
  logic [9:0]  eng_param_rd_addr;

  always_comb begin
    if (csr_wr_is_param) begin
      param_wr_en   = 1'b1;
      param_wr_addr = {2'b00, csr_wr_addr[11:4]};
      param_wr_data = {4{s_axi_wdata}};
      param_wr_strb = 16'd0;
      param_wr_strb[csr_wr_addr[3:2]*4 +: 4] = s_axi_wstrb;
    end else begin
      param_wr_en   = eng_param_wr_en;
      param_wr_addr = eng_param_wr_addr;
      param_wr_data = eng_param_wr_data;
      param_wr_strb = 16'hFFFF;
    end

    if (csr_rd_is_param) begin
      param_rd_addr = {2'b00, s_axi_araddr[11:4]};
    end else begin
      param_rd_addr = eng_param_rd_addr;
    end
  end

  // Helper: unpack 4 x int16 from 64-bit half of 128-bit param word (sign-extended to 32b)
  function automatic logic [3:0][31:0] unpack_4xi16(input logic [127:0] word128, input logic hi_half);
    logic [63:0] h;
    logic [3:0][31:0] res;
    h = hi_half ? word128[127:64] : word128[63:0];
    for (int i = 0; i < 4; i++) begin
      res[i] = {{16{h[i*16 + 15]}}, h[i*16 +: 16]};
    end
    return res;
  endfunction

  // ===========================================================================
  // Combinational Control of CVFPU Inputs, Read FIFO Pop, Write FIFO Push, LUT
  // ===========================================================================
  logic mode_emits_i8;
  assign mode_emits_i8 = ((ms_q == MS_MAIN_RUN) && (cfg_mode_q == MODE_REQUANT)) ||
                         ((ms_q == MS_MAIN_RUN) && (cfg_mode_q == MODE_DEQUANT_BIAS) && cfg_out_i8_direct_q) ||
                         (ms_q == MS_REQUANT);

  logic mode_is_ktiled;
  assign mode_is_ktiled = (((ms_q == MS_MAIN_RUN) && (cfg_mode_q == MODE_REQUANT)) || (ms_q == MS_REQUANT)) &&
                          cfg_out_i8_ktiled_q;

  logic mode_updates_maxabs;
  assign mode_updates_maxabs = (ms_q == MS_MAIN_RUN) && (
                               ((cfg_mode_q == MODE_DEQUANT_BIAS) && !cfg_out_i8_direct_q) ||
                               (cfg_mode_q == MODE_GELU) ||
                               (cfg_mode_q == MODE_LAYERNORM));

  // Sub-slot indices for grab/param fetch
  logic [10:0] grab_beat_idx;
  assign grab_beat_idx = w_base_beat_q + {8'd0, w_iss_q};

  logic grab_ready;
  always_comb begin
    grab_ready = !rfa_empty && (!w_need_c_q || !rfc_empty);
  end

  // Param RAM read address: Mode 4 gamma during WS_GRAB, beta during WS_LN_I2F_G; bias for Modes 0/1/2
  logic [10:0] ln_beta_beat;
  assign ln_beta_beat = w_base_beat_q + {8'd0, w_iss_q};
  always_comb begin
    if ((ms_q == MS_MAIN_RUN) && (cfg_mode_q == MODE_LAYERNORM)) begin
      if (ws_q == WS_GRAB) begin
        eng_param_rd_addr = {1'b0, grab_beat_idx[9:1]};
      end else begin
        eng_param_rd_addr = 10'd384 + {1'b0, ln_beta_beat[9:1]};
      end
    end else begin
      eng_param_rd_addr = grab_beat_idx[9:0];
    end
  end

  // Drive CVFPU inputs purely combinationally from (ms_q, ws_q, ln_sc_step_q, w_iss_q)
  logic [1:0] iss_s;
  assign iss_s = w_iss_q[1:0];
  wire        iss_active = (w_iss_q < wave_cnt_q);

  always_comb begin
    // Defaults
    for (int i = 0; i < 4; i++) begin
      fma_in_valid[i]  = 1'b0;
      fma_operands[i]  = '0;
      fma_op[i]        = fpnew_pkg::FMADD;
      fma_op_mod[i]    = 1'b0;

      cast_in_valid[i] = 1'b0;
      cast_operand[i]  = 32'd0;
      cast_op[i]       = fpnew_pkg::I2F;
      cast_rnd[i]      = fpnew_pkg::RNE;
      cast_ifmt[i]     = fpnew_pkg::INT32;

      gelu_rd_idx[i]   = 9'd0;
    end
    gelu_rd_en  = 1'b0;

    ds_in_valid = 1'b0;
    ds_operands = '0;
    ds_op       = fpnew_pkg::SQRT;

    // -------------------------------------------------------------------------
    // Scalar LayerNorm / Auto-Requant ops (lane 0 of u_fma + u_divsqrt)
    // -------------------------------------------------------------------------
    if (ms_q == MS_LN_SCALAR) begin
      unique case (ln_sc_step_q)
        4'd0: begin // mean = sum_f * inv_d
          fma_in_valid[0]    = 1'b1;
          fma_op[0]          = fpnew_pkg::MUL;
          fma_operands[0][0] = active_sum_q;
          fma_operands[0][1] = cfg_gain_q; // inv_d
        end
        4'd2: begin // mean2 = mean * mean
          fma_in_valid[0]    = 1'b1;
          fma_op[0]          = fpnew_pkg::MUL;
          fma_operands[0][0] = ln_mean_q;
          fma_operands[0][1] = ln_mean_q;
        end
        4'd4: begin // var_raw = fmsub(sumsq_f, inv_d, mean2)  (0 ULP matching 0x29e8!)
          fma_in_valid[0]    = 1'b1;
          fma_op[0]          = fpnew_pkg::FMADD;
          fma_op_mod[0]      = 1'b1; // FMSUB
          fma_operands[0][0] = active_sumsq_q;
          fma_operands[0][1] = cfg_gain_q; // inv_d
          fma_operands[0][2] = ln_mean2_q;
        end
        4'd6: begin // var_eps = add(var, 1e-5f)
          fma_in_valid[0]    = 1'b1;
          fma_op[0]          = fpnew_pkg::ADD;
          fma_operands[0][1] = ln_var_q;
          fma_operands[0][2] = FP32_EPS_1E5;
        end
        4'd8: begin // denom = sqrt(var_eps)
          ds_in_valid    = 1'b1;
          ds_op          = fpnew_pkg::SQRT;
          ds_operands[0] = ln_var_q; // holds var_eps
        end
        4'd10: begin // inv_std = div(1.0f, denom)
          ds_in_valid    = 1'b1;
          ds_op          = fpnew_pkg::DIV;
          ds_operands[0] = FP32_ONE;
          ds_operands[1] = ln_denom_q;
        end
        4'd12: begin // scale_g = mul(inv_std, inv_256)
          fma_in_valid[0]    = 1'b1;
          fma_op[0]          = fpnew_pkg::MUL;
          fma_operands[0][0] = ln_inv_std_q;
          fma_operands[0][1] = cfg_bgain_q; // inv_256
        end
        default: ;
      endcase
    end else if (ms_q == MS_LN_WAIT_WR) begin
      unique case (ln_sc_step_q)
        4'd1: begin // sc = mul(row_max[cur_row], 1/127.0f)
          fma_in_valid[0]    = 1'b1;
          fma_op[0]          = fpnew_pkg::MUL;
          fma_operands[0][0] = row_max_q[cur_row_q];
          fma_operands[0][1] = FP32_INV_127;
        end
        4'd3: begin // inv_sc = div(1.0f, sc)
          ds_in_valid    = 1'b1;
          ds_op          = fpnew_pkg::DIV;
          ds_operands[0] = FP32_ONE;
          ds_operands[1] = csr_out_scale_q;
        end
        default: ;
      endcase
    end else begin
      // -----------------------------------------------------------------------
      // Wave 4-Lane Vector Micro-Ops
      // -----------------------------------------------------------------------
      unique case (ws_q)
        WS_I2F_A,
        WS_LDP_I2F: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              cast_in_valid[i] = 1'b1;
              cast_operand[i]  = w_a_q[iss_s][i];
              cast_op[i]       = fpnew_pkg::I2F;
              cast_rnd[i]      = fpnew_pkg::RNE;
              cast_ifmt[i]     = fpnew_pkg::INT32;
            end
          end
        end

        WS_LDP_MUL: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::MUL;
              fma_operands[i][0] = w_a_q[iss_s][i];
              fma_operands[i][1] = cfg_bgain_q;
            end
          end
        end

        WS_DEQ_FMA: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i]    = 1'b1;
              fma_operands[i][0] = w_a_q[iss_s][i];
              fma_operands[i][1] = cur_row_gain_w;
              if (cfg_mode_q == MODE_RESIDUAL) begin
                // Mode 2: t = fmadd(acc_f, gain, res_old)  (0 ULP matching 0x1638!)
                fma_op[i]          = fpnew_pkg::FMADD;
                fma_operands[i][2] = w_c_q[iss_s][i];
              end else if (cfg_use_bias_q) begin
                // Mode 0/1: x = fmadd(acc_f, gain, bias_f) (0 ULP matching 0x14d8!)
                fma_op[i]          = fpnew_pkg::FMADD;
                fma_operands[i][2] = w_b_q[iss_s][i];
              end else begin
                fma_op[i]          = fpnew_pkg::MUL;
              end
            end
          end
        end

        WS_RES_BIAS: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i] = 1'b1;
              if (cfg_bias_is_fp32_q) begin
                fma_op[i]          = fpnew_pkg::ADD;
                fma_operands[i][1] = w_a_q[iss_s][i];
                fma_operands[i][2] = w_b_q[iss_s][i];
              end else begin
                // Mode 2: v = fmadd(bias_raw_f, bgain, t) (0 ULP matching 0x164c!)
                fma_op[i]          = fpnew_pkg::FMADD;
                fma_operands[i][0] = w_b_q[iss_s][i];
                fma_operands[i][1] = cfg_bgain_q;
                fma_operands[i][2] = w_a_q[iss_s][i];
              end
            end
          end
        end

        WS_GELU_MUL64: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::MUL;
              fma_operands[i][0] = {1'b0, w_a_q[iss_s][i][30:0]}; // fabs(x)
              fma_operands[i][1] = FP32_64;
            end
          end
        end

        WS_GELU_F2I: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              cast_in_valid[i] = 1'b1;
              cast_operand[i]  = w_c_q[iss_s][i]; // u = min(u_raw, 256.0f)
              cast_op[i]       = fpnew_pkg::F2I;
              cast_rnd[i]      = fpnew_pkg::RTZ;  // fcvt.w.s rtz
              cast_ifmt[i]     = fpnew_pkg::INT32;
            end
          end
        end

        WS_GELU_I2F_LUT: begin
          if (iss_active) begin
            gelu_rd_en = 1'b1;
            for (int i = 0; i < 4; i++) begin
              cast_in_valid[i] = 1'b1;
              cast_operand[i]  = w_a_q[iss_s][i]; // idx (0..256)
              cast_op[i]       = fpnew_pkg::I2F;
              cast_rnd[i]      = fpnew_pkg::RNE;
              cast_ifmt[i]     = fpnew_pkg::INT32;
              gelu_rd_idx[i]   = w_a_q[iss_s][i][8:0];
            end
          end
        end

        WS_GELU_SUB: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::ADD;
              fma_op_mod[i]      = 1'b1; // SUB: u - idx_f
              fma_operands[i][1] = w_c_q[iss_s][i];
              fma_operands[i][2] = w_a_q[iss_s][i];
            end
          end
        end

        WS_GELU_TAIL: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              // tail = fmadd(frac, slp, val) (0 ULP matching 0x1598..0x15ac!)
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::FMADD;
              fma_operands[i][0] = w_a_q[iss_s][i];   // frac
              fma_operands[i][1] = w_slp_q[iss_s][i]; // slp
              fma_operands[i][2] = w_b_q[iss_s][i];   // val
            end
          end
        end

        WS_GELU_ADD: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              // g = add(pos, tail) (0 ULP matching 0x15b0..0x15c0!)
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::ADD;
              fma_operands[i][1] = w_a_q[iss_s][i]; // tail
              fma_operands[i][2] = w_d_q[iss_s][i]; // pos
            end
          end
        end

        WS_REQ_MUL: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::MUL;
              fma_operands[i][0] = w_a_q[iss_s][i];
              fma_operands[i][1] = cur_row_gain_w;
            end
          end
        end

        WS_F2I_RMM: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              cast_in_valid[i] = 1'b1;
              cast_operand[i]  = fp32_clamp_i8(w_a_q[iss_s][i]);
              cast_op[i]       = fpnew_pkg::F2I;
              cast_rnd[i]      = fpnew_pkg::RMM; // round-to-nearest ties-away!
              cast_ifmt[i]     = fpnew_pkg::INT32;
            end
          end
        end

        // Exact per-beat reduction tree matching dyn_tile_res_stats_bf (0x1674..0x16bc)
        WS_STAT_S1: begin
          if (w_iss_q == 3'd0) begin
            // [0]=v0+v1, [1]=v2+v3, [2]=v1*v1, [3]=v3*v3
            fma_in_valid       = 4'b1111;
            fma_op[0]          = fpnew_pkg::ADD;
            fma_operands[0][1] = w_a_q[w_stat_slot_q][0];
            fma_operands[0][2] = w_a_q[w_stat_slot_q][1];

            fma_op[1]          = fpnew_pkg::ADD;
            fma_operands[1][1] = w_a_q[w_stat_slot_q][2];
            fma_operands[1][2] = w_a_q[w_stat_slot_q][3];

            fma_op[2]          = fpnew_pkg::MUL;
            fma_operands[2][0] = w_a_q[w_stat_slot_q][1];
            fma_operands[2][1] = w_a_q[w_stat_slot_q][1];

            fma_op[3]          = fpnew_pkg::MUL;
            fma_operands[3][0] = w_a_q[w_stat_slot_q][3];
            fma_operands[3][1] = w_a_q[w_stat_slot_q][3];
          end
        end

        WS_STAT_S2: begin
          if (w_iss_q == 3'd0) begin
            // [0]=s01+s23, [1]=fma(v0,v0,p1), [2]=fma(v2,v2,p3)
            fma_in_valid       = 4'b0111;
            fma_op[0]          = fpnew_pkg::ADD;
            fma_operands[0][1] = w_d_q[0][0]; // s01
            fma_operands[0][2] = w_d_q[0][1]; // s23

            fma_op[1]          = fpnew_pkg::FMADD;
            fma_operands[1][0] = w_a_q[w_stat_slot_q][0];
            fma_operands[1][1] = w_a_q[w_stat_slot_q][0];
            fma_operands[1][2] = w_d_q[0][2]; // p1

            fma_op[2]          = fpnew_pkg::FMADD;
            fma_operands[2][0] = w_a_q[w_stat_slot_q][2];
            fma_operands[2][1] = w_a_q[w_stat_slot_q][2];
            fma_operands[2][2] = w_d_q[0][3]; // p3
          end
        end

        WS_STAT_S3: begin
          if (w_iss_q == 3'd0) begin
            // [0]=sum+s_beat, [1]=q01+q23
            fma_in_valid       = 4'b0011;
            fma_op[0]          = fpnew_pkg::ADD;
            fma_operands[0][1] = active_sum_q;
            fma_operands[0][2] = w_d_q[0][0]; // s_beat

            fma_op[1]          = fpnew_pkg::ADD;
            fma_operands[1][1] = w_d_q[0][2]; // q23
            fma_operands[1][2] = w_d_q[0][1]; // q01
          end
        end

        WS_STAT_S4: begin
          if (w_iss_q == 3'd0) begin
            // [0]=sumsq+q_beat
            fma_in_valid       = 4'b0001;
            fma_op[0]          = fpnew_pkg::ADD;
            fma_operands[0][1] = active_sumsq_q;
            fma_operands[0][2] = w_d_q[0][1]; // q_beat
          end
        end

        // Mode 4 Pass 2
        WS_LN_I2F_G: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              cast_in_valid[i] = 1'b1;
              cast_operand[i]  = w_b_q[iss_s][i]; // sign-extended int16 gamma
              cast_op[i]       = fpnew_pkg::I2F;
              cast_rnd[i]      = fpnew_pkg::RNE;
              cast_ifmt[i]     = fpnew_pkg::INT32;
            end
          end
        end

        WS_LN_I2F_B: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              cast_in_valid[i] = 1'b1;
              cast_operand[i]  = w_c_q[iss_s][i]; // sign-extended int16 beta
              cast_op[i]       = fpnew_pkg::I2F;
              cast_rnd[i]      = fpnew_pkg::RNE;
              cast_ifmt[i]     = fpnew_pkg::INT32;
            end
          end
        end

        WS_LN_MUL_G: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::MUL;
              fma_operands[i][0] = w_b_q[iss_s][i]; // gamma_f
              fma_operands[i][1] = ln_scale_g_q;
            end
          end
        end

        WS_LN_MUL_B: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::MUL;
              fma_operands[i][0] = w_c_q[iss_s][i]; // beta_f
              fma_operands[i][1] = cfg_bgain_q;     // inv_256
            end
          end
        end

        WS_LN_SUB_M: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::ADD;
              fma_op_mod[i]      = 1'b1; // x - mean
              fma_operands[i][1] = w_a_q[iss_s][i];
              fma_operands[i][2] = ln_mean_q;
            end
          end
        end

        WS_LN_FMA_Y: begin
          if (iss_active) begin
            for (int i = 0; i < 4; i++) begin
              // y = fmadd(xm, g_sc, b_sc) (0 ULP matching 0x2ab4..0x2ac4!)
              fma_in_valid[i]    = 1'b1;
              fma_op[i]          = fpnew_pkg::FMADD;
              fma_operands[i][0] = w_a_q[iss_s][i]; // xm
              fma_operands[i][1] = w_b_q[iss_s][i]; // g_sc
              fma_operands[i][2] = w_c_q[iss_s][i]; // b_sc
            end
          end
        end

        default: ;
      endcase
    end
  end

  // Read FIFO pop strobe (only during WS_GRAB when data available)
  always_comb begin
    rfa_pop = 1'b0;
    rfc_pop = 1'b0;
    if ((ws_q == WS_GRAB) && iss_active && grab_ready) begin
      rfa_pop = 1'b1;
      rfc_pop = w_need_c_q;
    end
  end

  // Local Param BRAM write during WS_LDP_STORE
  always_comb begin
    eng_param_wr_en   = 1'b0;
    eng_param_wr_addr = ld_wr_idx_q;
    eng_param_wr_data = 128'd0;
    if ((ws_q == WS_LDP_STORE) && (w_iss_q < wave_cnt_q)) begin
      eng_param_wr_en   = 1'b1;
      eng_param_wr_addr = ld_wr_idx_q;
      eng_param_wr_data = {w_a_q[iss_s][3], w_a_q[iss_s][2], w_a_q[iss_s][1], w_a_q[iss_s][0]};
    end
  end

  // Emit into Write Data/Command FIFOs during WS_EMIT
  wire emit_is_last_beat_of_row = (w_base_beat_q + {8'd0, w_iss_q} + 11'd1 == total_beats_q);
  wire emit_can_push = (wf_free >= 5'd1) && !wc_full;

  always_comb begin
    wf_push      = 1'b0;
    wf_push_data = 128'd0;
    wf_push_strb = 16'hFFFF;
    wc_push      = 1'b0;
    wc_push_addr = wb_base_addr_q;
    wc_push_len  = 3'd0;

    if ((ws_q == WS_EMIT) && (w_iss_q < wave_cnt_q) && emit_can_push) begin
      if (mode_emits_i8) begin
        // Pack 4 x 4 bytes (4 beats) -> 1 x 128-bit beat (also supports partial tail beat on linear INT8)
        if ((i8_pack_idx_q == 2'd3) || (!mode_is_ktiled && emit_is_last_beat_of_row)) begin
          wf_push = 1'b1;
          unique case (i8_pack_idx_q)
            2'd0: begin
              wf_push_data = {96'd0, w_i8_q[iss_s]};
              wf_push_strb = 16'h000F;
            end
            2'd1: begin
              wf_push_data = {64'd0, w_i8_q[iss_s], i8_pack_buf_q[31:0]};
              wf_push_strb = 16'h00FF;
            end
            2'd2: begin
              wf_push_data = {32'd0, w_i8_q[iss_s], i8_pack_buf_q[63:0]};
              wf_push_strb = 16'h0FFF;
            end
            default: begin
              wf_push_data = {w_i8_q[iss_s], i8_pack_buf_q[95:0]};
              wf_push_strb = 16'hFFFF;
            end
          endcase
          if (mode_is_ktiled) begin
            // K-tiled: emit 2-beat burst (AWLEN=1, 32 B) every 2nd 128b beat
            if (ktile_half_q == 1'b1) begin
              logic [4:0] m_row;
              m_row        = cfg_row_start_q[4:0] + cur_row_q;
              wc_push      = 1'b1;
              wc_push_addr = cfg_dst_q + {12'd0, ktile_k_q, 10'd0} + {22'd0, m_row, 5'd0};
              wc_push_len  = 3'd1; // 2 beats = 32 bytes
            end
          end else begin
            // Linear INT8: flush burst at 8 beats or end of row
            if ((wb_cnt_q == 4'd7) || emit_is_last_beat_of_row) begin
              wc_push      = 1'b1;
              wc_push_addr = wb_base_addr_q;
              wc_push_len  = wb_cnt_q[2:0];
            end
          end
        end
      end else begin
        // FP32 output (128-bit = 4 FP32 per beat)
        wf_push      = 1'b1;
        wf_push_data = {w_a_q[iss_s][3], w_a_q[iss_s][2], w_a_q[iss_s][1], w_a_q[iss_s][0]};
        wf_push_strb = 16'hFFFF;
        if ((wb_cnt_q == 4'd7) || emit_is_last_beat_of_row) begin
          wc_push      = 1'b1;
          wc_push_addr = wb_base_addr_q;
          wc_push_len  = wb_cnt_q[2:0];
        end
      end
    end
  end

  // ===========================================================================
  // Helper task-like functions for clean row setup
  // ===========================================================================
  logic        param_rd_valid_q;
  logic [1:0]  param_rd_slot_q;
  logic        param_rd_is_beta_q;
  logic        param_rd_hi_half_q;

  // ===========================================================================
  // Sequential Logic: CSRs, FIFOs, AXI Engines, Master FSM & Wave Micro-FSM
  // ===========================================================================
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      csr_ctrl_q          <= 32'd0;
      csr_src_a_q         <= 32'd0;
      csr_src_b_q         <= 32'd0;
      csr_src_c_q         <= 32'd0;
      csr_dst_q           <= 32'd0;
      csr_dim_q           <= 32'd0;
      csr_stride_q        <= 32'd0;
      csr_gain_q          <= FP32_ONE;
      csr_bgain_q         <= FP32_INV_256;
      csr_max_abs_q       <= FP32_ZERO;
      csr_out_scale_q     <= FP32_ONE;
      csr_perf_cyc_q      <= 32'd0;
      csr_sum_f32_q       <= FP32_ZERO;
      csr_sumsq_f32_q     <= FP32_ZERO;
      csr_ln_scratch_q    <= 32'd0;
      csr_err_flags_q     <= 4'd0;
      for (int r = 0; r < 32; r++) begin
        row_max_q[r]  <= FP32_ZERO;
        row_gain_q[r] <= FP32_ONE;
        row_dst_q[r]  <= 32'd0;
      end

      cfg_mode_q           <= 3'd0;
      cfg_use_bias_q       <= 1'b0;
      cfg_out_i8_ktiled_q  <= 1'b0;
      cfg_accum_maxabs_q   <= 1'b0;
      cfg_auto_requant_q   <= 1'b0;
      cfg_bias_preload_q   <= 1'b0;
      cfg_bias_is_fp32_q   <= 1'b0;
      cfg_calc_ln_stats_q  <= 1'b0;
      cfg_ln_use_prestat_q <= 1'b0;
      cfg_per_row_gain_q   <= 1'b0;
      cfg_use_row_dst_q    <= 1'b0;
      cfg_out_i8_direct_q  <= 1'b0;
      cfg_src_a_q          <= 32'd0;
      cfg_src_b_q          <= 32'd0;
      cfg_src_c_q          <= 32'd0;
      cfg_dst_q            <= 32'd0;
      cfg_ln_scratch_q     <= 32'd0;
      cfg_len_q            <= 16'd0;
      cfg_rows_q           <= 8'd0;
      cfg_row_start_q      <= 8'd0;
      cfg_src_stride_q     <= 16'd0;
      cfg_dst_stride_q     <= 16'd0;
      cfg_gain_q           <= FP32_ONE;
      cfg_bgain_q          <= FP32_INV_256;

      busy_q               <= 1'b0;
      done_q               <= 1'b0;
      beats_done_q         <= 16'd0;
      ms_q                 <= MS_IDLE;
      ws_q                 <= WS_IDLE;

      csr_aw_hold_q        <= 1'b0;
      csr_aw_addr_q        <= '0;
      csr_aw_id_q          <= '0;
      csr_bvalid_q         <= 1'b0;
      csr_bid_q            <= '0;
      csr_rvalid_q         <= 1'b0;
      csr_rdata_q          <= 32'd0;
      csr_rid_q            <= '0;
      csr_param_rd_pend_q  <= 1'b0;
      csr_param_rd_lane_q  <= 2'd0;
      csr_param_rd_id_q    <= '0;

      rfa_wr_ptr_q         <= 5'd0;
      rfa_rd_ptr_q         <= 5'd0;
      rfa_inflight_q       <= 5'd0;
      rfc_wr_ptr_q         <= 5'd0;
      rfc_rd_ptr_q         <= 5'd0;
      rfc_inflight_q       <= 5'd0;
      rd_a_active_q        <= 1'b0;
      rd_c_active_q        <= 1'b0;
      rd_a_addr_q          <= 32'd0;
      rd_c_addr_q          <= 32'd0;
      rd_a_rem_q           <= 11'd0;
      rd_c_rem_q           <= 11'd0;
      rd_rr_q              <= 1'b0;

      wf_wr_ptr_q          <= 5'd0;
      wf_rd_ptr_q          <= 5'd0;
      wc_wr_ptr_q          <= 4'd0;
      wc_rd_ptr_q          <= 4'd0;
      wtx_active_q         <= 1'b0;
      wtx_aw_done_q        <= 1'b0;
      wtx_addr_q           <= 32'd0;
      wtx_len_q            <= 3'd0;
      wtx_beat_q           <= 3'd0;
      wr_out_q             <= 8'd0;

      cur_row_q            <= 5'd0;
      total_beats_q        <= 11'd0;
      beat_idx_q           <= 11'd0;
      ld_subphase_q        <= 2'd0;
      ld_wr_idx_q          <= 10'd0;
      ln_sc_step_q         <= 4'd0;
      ln_mean_q            <= FP32_ZERO;
      ln_mean2_q           <= FP32_ZERO;
      ln_var_q             <= FP32_ZERO;
      ln_denom_q           <= FP32_ONE;
      ln_inv_std_q         <= FP32_ONE;
      ln_scale_g_q         <= FP32_ONE;
      ln_inv_sc_q          <= FP32_ONE;
      active_sum_q         <= FP32_ZERO;
      active_sumsq_q       <= FP32_ZERO;

      wb_base_addr_q       <= 32'd0;
      wb_cnt_q             <= 4'd0;
      i8_pack_buf_q        <= 128'd0;
      i8_pack_idx_q        <= 2'd0;
      ktile_k_q            <= 10'd0;
      ktile_half_q         <= 1'b0;

      wave_cnt_q           <= 3'd0;
      w_iss_q              <= 3'd0;
      w_cap_q              <= 3'd0;
      w_need_c_q           <= 1'b0;
      w_need_param_q       <= 1'b0;
      w_base_beat_q        <= 11'd0;
      w_stat_slot_q        <= 2'd0;
      param_rd_valid_q     <= 1'b0;
      param_rd_slot_q      <= 2'd0;
      param_rd_is_beta_q   <= 1'b0;
      param_rd_hi_half_q   <= 1'b0;

      for (int s = 0; s < 4; s++) begin
        w_a_q[s]   <= '0;
        w_b_q[s]   <= '0;
        w_c_q[s]   <= '0;
        w_d_q[s]   <= '0;
        w_slp_q[s] <= '0;
        w_i8_q[s]  <= 32'd0;
      end
    end else begin
      // -----------------------------------------------------------------------
      // 1. AXI4 CSR Handshake & Register Writes
      // -----------------------------------------------------------------------
      if (s_axi_awvalid && s_axi_awready && !csr_wr_fire) begin
        csr_aw_hold_q <= 1'b1;
        csr_aw_addr_q <= s_axi_awaddr;
        csr_aw_id_q   <= s_axi_awid;
      end
      if (csr_wr_fire) begin
        csr_aw_hold_q <= 1'b0;
        csr_bvalid_q  <= 1'b1;
        csr_bid_q     <= csr_wr_id;

        if (csr_wr_addr[12]) begin
          if (busy_q) csr_err_flags_q[1] <= 1'b1;
        end else if (csr_wr_addr[12:8] == 5'd1) begin
          if (!csr_wr_addr[7] && (csr_wr_addr[6:2] == 5'h11)) begin
            // EPI_ERR_FLAGS (RW1C) always allowed even while busy
            csr_err_flags_q <= csr_err_flags_q & ~s_axi_wdata[3:0];
          end else if (busy_q) begin
            csr_err_flags_q[1] <= 1'b1; // WR_WHILE_BUSY
          end else if (csr_wr_addr[7]) begin
            row_max_q[csr_wr_addr[6:2]] <= s_axi_wdata;
          end else begin
            unique case (csr_wr_addr[6:2])
              5'h01: csr_ctrl_q       <= {s_axi_wdata[31:1], 1'b0};
              5'h03: csr_src_a_q      <= s_axi_wdata;
              5'h04: csr_src_b_q      <= s_axi_wdata;
              5'h05: csr_src_c_q      <= s_axi_wdata;
              5'h06: csr_dst_q        <= s_axi_wdata;
              5'h07: csr_dim_q        <= s_axi_wdata;
              5'h08: csr_stride_q     <= s_axi_wdata;
              5'h09: csr_gain_q       <= s_axi_wdata;
              5'h0A: csr_bgain_q      <= s_axi_wdata;
              5'h0B: csr_max_abs_q    <= s_axi_wdata;
              5'h0E: csr_sum_f32_q    <= s_axi_wdata;
              5'h0F: csr_sumsq_f32_q  <= s_axi_wdata;
              5'h10: csr_ln_scratch_q <= s_axi_wdata;
              default: ;
            endcase
          end
        end else if (csr_wr_addr[12:8] == 5'd2) begin
          if (busy_q) begin
            csr_err_flags_q[1] <= 1'b1;
          end else if (!csr_wr_addr[7]) begin
            row_gain_q[csr_wr_addr[6:2]] <= s_axi_wdata;
          end else begin
            row_dst_q[csr_wr_addr[6:2]]  <= s_axi_wdata;
          end
        end
      end else if (csr_bvalid_q && s_axi_bready) begin
        csr_bvalid_q <= 1'b0;
      end

      if (csr_param_rd_pend_q) begin
        csr_param_rd_pend_q <= 1'b0;
        csr_rvalid_q        <= 1'b1;
        csr_rid_q           <= csr_param_rd_id_q;
        csr_rdata_q         <= param_rd_data_q[csr_param_rd_lane_q*32 +: 32];
      end else if (csr_rd_fire) begin
        if (s_axi_araddr[12] && !busy_q) begin
          csr_param_rd_pend_q <= 1'b1;
          csr_param_rd_lane_q <= s_axi_araddr[3:2];
          csr_param_rd_id_q   <= s_axi_arid;
        end else begin
          csr_rvalid_q <= 1'b1;
          csr_rid_q    <= s_axi_arid;
          csr_rdata_q  <= s_axi_araddr[12] ? 32'd0 : csr_rd_comb;
        end
      end else if (csr_rvalid_q && s_axi_rready) begin
        csr_rvalid_q <= 1'b0;
      end

      // -----------------------------------------------------------------------
      // 2. Perf Cycle Counter
      // -----------------------------------------------------------------------
      if (busy_q) begin
        csr_perf_cyc_q <= csr_perf_cyc_q + 32'd1;
      end

      // -----------------------------------------------------------------------
      // 3. AXI4 128-bit Read FIFO & Request Engine
      // -----------------------------------------------------------------------
      if (sram_ar_hs) begin
        if (rd_sel_c) begin
          rd_c_addr_q    <= rd_c_addr_q + {24'd0, rd_c_burst_beats, 4'd0};
          rd_c_rem_q     <= rd_c_rem_q  - {7'd0,  rd_c_burst_beats};
          rd_rr_q        <= 1'b0;
        end else begin
          rd_a_addr_q    <= rd_a_addr_q + {24'd0, rd_a_burst_beats, 4'd0};
          rd_a_rem_q     <= rd_a_rem_q  - {7'd0,  rd_a_burst_beats};
          rd_rr_q        <= 1'b1;
        end
      end

      rfa_inflight_q <= rfa_inflight_q
                        + ((sram_ar_hs && !rd_sel_c) ? {1'b0, rd_a_burst_beats} : 5'd0)
                        - (rfa_push ? 5'd1 : 5'd0);
      rfc_inflight_q <= rfc_inflight_q
                        + ((sram_ar_hs &&  rd_sel_c) ? {1'b0, rd_c_burst_beats} : 5'd0)
                        - (rfc_push ? 5'd1 : 5'd0);

      if (rfa_push) begin
        rfa_mem[rfa_wr_ptr_q[3:0]] <= m_sram_rdata;
        rfa_wr_ptr_q               <= rfa_wr_ptr_q + 5'd1;
      end
      if (rfa_pop) begin
        rfa_rd_ptr_q <= rfa_rd_ptr_q + 5'd1;
      end
      if (rfc_push) begin
        rfc_mem[rfc_wr_ptr_q[3:0]] <= m_sram_rdata;
        rfc_wr_ptr_q               <= rfc_wr_ptr_q + 5'd1;
      end
      if (rfc_pop) begin
        rfc_rd_ptr_q <= rfc_rd_ptr_q + 5'd1;
      end
      if (sram_r_hs && (m_sram_rresp != 2'b00)) begin
        csr_err_flags_q[3] <= 1'b1;
      end

      // -----------------------------------------------------------------------
      // 4. AXI4 128-bit Write FIFO & TX Engine
      // -----------------------------------------------------------------------
      if (wf_push) begin
        wf_data_mem[wf_wr_ptr_q[3:0]] <= wf_push_data;
        wf_strb_mem[wf_wr_ptr_q[3:0]] <= wf_push_strb;
        wf_wr_ptr_q                   <= wf_wr_ptr_q + 5'd1;
      end
      if (wc_push) begin
        wc_addr_mem[wc_wr_ptr_q[2:0]] <= wc_push_addr;
        wc_len_mem[wc_wr_ptr_q[2:0]]  <= wc_push_len;
        wc_wr_ptr_q                   <= wc_wr_ptr_q + 4'd1;
      end

      if (!wtx_active_q && !wc_empty) begin
        wtx_active_q  <= 1'b1;
        wtx_aw_done_q <= 1'b0;
        wtx_addr_q    <= wc_addr_mem[wc_rd_ptr_q[2:0]];
        wtx_len_q     <= wc_len_mem[wc_rd_ptr_q[2:0]];
        wtx_beat_q    <= 3'd0;
        wc_rd_ptr_q   <= wc_rd_ptr_q + 4'd1;
      end else if (wtx_active_q) begin
        if (sram_aw_hs) wtx_aw_done_q <= 1'b1;
        if (sram_w_hs) begin
          wf_rd_ptr_q  <= wf_rd_ptr_q + 5'd1;
          beats_done_q <= beats_done_q + 16'd1;
          if (wtx_beat_q == wtx_len_q) begin
            wtx_active_q  <= 1'b0;
            wtx_aw_done_q <= 1'b0;
          end else begin
            wtx_beat_q <= wtx_beat_q + 3'd1;
          end
        end
      end

      wr_out_q <= wr_out_q + {7'd0, sram_aw_hs} - {7'd0, sram_b_hs};
      if (sram_b_hs && (m_sram_bresp != 2'b00)) begin
        csr_err_flags_q[3] <= 1'b1;
      end

      // -----------------------------------------------------------------------
      // 5. Synchronous Param RAM Read Capture (1-cycle BRAM latency)
      // -----------------------------------------------------------------------
      param_rd_valid_q <= 1'b0;
      if (param_rd_valid_q) begin
        if ((ms_q == MS_MAIN_RUN) && (cfg_mode_q == MODE_LAYERNORM)) begin
          if (param_rd_is_beta_q) begin
            w_c_q[param_rd_slot_q] <= unpack_4xi16(param_rd_data_q, param_rd_hi_half_q);
          end else begin
            w_b_q[param_rd_slot_q] <= unpack_4xi16(param_rd_data_q, param_rd_hi_half_q);
          end
        end else begin
          w_b_q[param_rd_slot_q][0] <= param_rd_data_q[ 31:  0];
          w_b_q[param_rd_slot_q][1] <= param_rd_data_q[ 63: 32];
          w_b_q[param_rd_slot_q][2] <= param_rd_data_q[ 95: 64];
          w_b_q[param_rd_slot_q][3] <= param_rd_data_q[127: 96];
        end
      end

      // -----------------------------------------------------------------------
      // 6. Master FSM + Wave Micro-Engine
      // -----------------------------------------------------------------------
      unique case (ms_q)
        MS_IDLE: begin
          if (start_pulse) begin
            if (st_bad_dim || st_addr_oob) begin
              if (st_addr_oob) csr_err_flags_q[0] <= 1'b1;
              if (st_bad_dim)  csr_err_flags_q[2] <= 1'b1;
              done_q <= 1'b0;
              ms_q   <= MS_ERR;
            end else begin
              // Latch configuration
              cfg_mode_q           <= s_axi_wdata[3:1];
              cfg_use_bias_q       <= s_axi_wdata[4];
              cfg_out_i8_ktiled_q  <= s_axi_wdata[5];
              cfg_accum_maxabs_q   <= s_axi_wdata[6];
              cfg_auto_requant_q   <= s_axi_wdata[7];
              cfg_bias_preload_q   <= s_axi_wdata[8];
              cfg_bias_is_fp32_q   <= s_axi_wdata[9];
              cfg_calc_ln_stats_q  <= s_axi_wdata[10];
              cfg_ln_use_prestat_q <= s_axi_wdata[11];
              cfg_per_row_gain_q   <= s_axi_wdata[12];
              cfg_use_row_dst_q    <= s_axi_wdata[13];
              cfg_out_i8_direct_q  <= s_axi_wdata[14];

              cfg_src_a_q          <= csr_src_a_q;
              cfg_src_b_q          <= csr_src_b_q;
              cfg_src_c_q          <= csr_src_c_q;
              cfg_dst_q            <= csr_dst_q;
              cfg_ln_scratch_q     <= csr_ln_scratch_q;
              cfg_len_q            <= st_len;
              cfg_rows_q           <= st_rows;
              cfg_row_start_q      <= csr_dim_q[31:24];
              cfg_src_stride_q     <= st_src_stride;
              cfg_dst_stride_q     <= st_dst_stride;
              cfg_gain_q           <= csr_gain_q;
              cfg_bgain_q          <= csr_bgain_q;

              busy_q               <= 1'b1;
              done_q               <= 1'b0;
              beats_done_q         <= 16'd0;
              csr_perf_cyc_q       <= 32'd0;
              cur_row_q            <= 5'd0;
              beat_idx_q           <= 11'd0;
              total_beats_q        <= st_len[12:2]; // LEN / 4

              // Reset FIFOs cleanly
              rfa_wr_ptr_q         <= 5'd0;
              rfa_rd_ptr_q         <= 5'd0;
              rfc_wr_ptr_q         <= 5'd0;
              rfc_rd_ptr_q         <= 5'd0;
              wf_wr_ptr_q          <= 5'd0;
              wf_rd_ptr_q          <= 5'd0;
              wc_wr_ptr_q          <= 4'd0;
              wc_rd_ptr_q          <= 4'd0;

              // Reset max_abs / stats if ACCUM_MAXABS == 0
              if (!s_axi_wdata[6]) begin
                csr_max_abs_q <= FP32_ZERO;
                for (int r = 0; r < 32; r++) begin
                  if (r < int'(st_rows)) row_max_q[r] <= FP32_ZERO;
                end
                if ((st_mode == MODE_RESIDUAL) && s_axi_wdata[10]) begin
                  csr_sum_f32_q   <= FP32_ZERO;
                  csr_sumsq_f32_q <= FP32_ZERO;
                  active_sum_q    <= FP32_ZERO;
                  active_sumsq_q  <= FP32_ZERO;
                end
              end else begin
                active_sum_q   <= csr_sum_f32_q;
                active_sumsq_q <= csr_sumsq_f32_q;
              end

              // Decide entry state
              if (((st_mode <= MODE_RESIDUAL) && st_use_bias && st_bias_preload) ||
                  ((st_mode == MODE_LAYERNORM) && st_bias_preload)) begin
                ms_q          <= MS_LD_PARAM;
                ld_subphase_q <= 2'd0;
                ld_wr_idx_q   <= 10'd0;
                rd_a_active_q <= 1'b1;
                rd_c_active_q <= 1'b0;
                rd_a_addr_q   <= csr_src_b_q;
                begin
                  logic [12:0] ln_p_beats;
                  ln_p_beats    = (st_len[12:0] + 13'd7) >> 3;
                  rd_a_rem_q    <= (st_mode == MODE_LAYERNORM) ? ln_p_beats[10:0] : st_len[12:2];
                  total_beats_q <= (st_mode == MODE_LAYERNORM) ? ln_p_beats[10:0] : st_len[12:2];
                end
                ws_q          <= WS_IDLE;
              end else if (st_mode == MODE_LAYERNORM) begin
                if (s_axi_wdata[11] && (st_rows == 8'd1)) begin // LN_USE_PRESTAT
                  active_sum_q   <= csr_sum_f32_q;
                  active_sumsq_q <= csr_sumsq_f32_q;
                  ln_sc_step_q   <= 4'd0;
                  ms_q           <= MS_LN_SCALAR;
                end else begin
                  active_sum_q   <= FP32_ZERO;
                  active_sumsq_q <= FP32_ZERO;
                  rd_a_active_q  <= 1'b1;
                  rd_c_active_q  <= 1'b0;
                  rd_a_addr_q    <= csr_src_a_q;
                  rd_a_rem_q     <= st_len[12:2];
                  ms_q           <= MS_PASS1;
                  ws_q           <= WS_IDLE;
                end
              end else begin
                // Modes 0, 1, 2, 3 direct launch
                ms_q           <= MS_MAIN_RUN;
                rd_a_active_q  <= 1'b1;
                rd_a_addr_q    <= csr_src_a_q;
                rd_a_rem_q     <= st_len[12:2];
                rd_c_active_q  <= (st_mode == MODE_RESIDUAL);
                rd_c_addr_q    <= csr_src_c_q;
                rd_c_rem_q     <= (st_mode == MODE_RESIDUAL) ? st_len[12:2] : 11'd0;
                wb_base_addr_q <= (st_use_row_dst && !st_out_i8_ktiled) ? row_dst_q[0] : csr_dst_q;
                wb_cnt_q       <= 4'd0;
                i8_pack_idx_q  <= 2'd0;
                ktile_k_q      <= 10'd0;
                ktile_half_q   <= 1'b0;
                ws_q           <= WS_IDLE;
              end
            end
          end
        end

        MS_ERR: begin
          ms_q <= MS_IDLE;
        end

        // ---------------------------------------------------------------------
        // MS_LD_PARAM: Preload bias (Modes 0,1,2) or gamma+beta (Mode 4)
        // ---------------------------------------------------------------------
        MS_LD_PARAM: begin
          if (ws_q == WS_IDLE) begin
            if (beat_idx_q == total_beats_q) begin
              // Sub-phase complete
              if ((cfg_mode_q == MODE_LAYERNORM) && (ld_subphase_q == 2'd0)) begin
                // Now load beta_i16 into param_ram[384..]
                ld_subphase_q <= 2'd1;
                ld_wr_idx_q   <= 10'd384;
                beat_idx_q    <= 11'd0;
                rd_a_active_q <= 1'b1;
                rd_a_addr_q   <= cfg_src_c_q;
                rd_a_rem_q    <= total_beats_q;
              end else begin
                // Param preload finished -> transition to actual compute phase
                rd_a_active_q <= 1'b1;
                rd_a_addr_q   <= cfg_src_a_q;
                rd_a_rem_q    <= cfg_len_q[12:2];
                total_beats_q <= cfg_len_q[12:2];
                beat_idx_q    <= 11'd0;
                cur_row_q     <= 5'd0;
                if (cfg_mode_q == MODE_LAYERNORM) begin
                  if (cfg_ln_use_prestat_q && (cfg_rows_q == 8'd1)) begin
                    rd_a_active_q  <= 1'b0;
                    active_sum_q   <= csr_sum_f32_q;
                    active_sumsq_q <= csr_sumsq_f32_q;
                    ln_sc_step_q   <= 4'd0;
                    ms_q           <= MS_LN_SCALAR;
                  end else begin
                    active_sum_q   <= FP32_ZERO;
                    active_sumsq_q <= FP32_ZERO;
                    ms_q           <= MS_PASS1;
                  end
                end else begin
                  rd_c_active_q  <= (cfg_mode_q == MODE_RESIDUAL);
                  rd_c_addr_q    <= cfg_src_c_q;
                  rd_c_rem_q     <= (cfg_mode_q == MODE_RESIDUAL) ? cfg_len_q[12:2] : 11'd0;
                  wb_base_addr_q <= (cfg_use_row_dst_q && !cfg_out_i8_ktiled_q) ? row_dst_q[0] : cfg_dst_q;
                  wb_cnt_q       <= 4'd0;
                  i8_pack_idx_q  <= 2'd0;
                  ktile_k_q      <= 10'd0;
                  ktile_half_q   <= 1'b0;
                  ms_q           <= MS_MAIN_RUN;
                end
              end
            end else begin
              // Start next wave of 1..4 beats
              logic [10:0] rem;
              rem            = total_beats_q - beat_idx_q;
              wave_cnt_q     <= (rem >= 11'd4) ? 3'd4 : rem[2:0];
              w_base_beat_q  <= beat_idx_q;
              w_iss_q        <= 3'd0;
              w_cap_q        <= 3'd0;
              w_need_c_q     <= 1'b0;
              w_need_param_q <= 1'b0;
              ws_q           <= WS_GRAB;
            end
          end
        end

        // ---------------------------------------------------------------------
        // MS_PASS1: Mode 4 LayerNorm Pass 1 (sum, sumsq)
        // ---------------------------------------------------------------------
        MS_PASS1: begin
          if (ws_q == WS_IDLE) begin
            if (beat_idx_q == total_beats_q) begin
              csr_sum_f32_q   <= active_sum_q;
              csr_sumsq_f32_q <= active_sumsq_q;
              ln_sc_step_q    <= 4'd0;
              rd_a_active_q   <= 1'b0;
              ms_q            <= MS_LN_SCALAR;
            end else begin
              logic [10:0] rem;
              rem            = total_beats_q - beat_idx_q;
              wave_cnt_q     <= (rem >= 11'd4) ? 3'd4 : rem[2:0];
              w_base_beat_q  <= beat_idx_q;
              w_iss_q        <= 3'd0;
              w_cap_q        <= 3'd0;
              w_need_c_q     <= 1'b0;
              w_need_param_q <= 1'b0;
              ws_q           <= WS_GRAB;
            end
          end
        end

        // ---------------------------------------------------------------------
        // MS_LN_SCALAR: Scalar mean / var / sqrt / inv_std / scale_g
        // ---------------------------------------------------------------------
        MS_LN_SCALAR: begin
          unique case (ln_sc_step_q)
            4'd0: if (fma_in_ready[0]) ln_sc_step_q <= 4'd1;
            4'd1: if (fma_out_valid[0]) begin ln_mean_q <= fma_result[0]; ln_sc_step_q <= 4'd2; end
            4'd2: if (fma_in_ready[0]) ln_sc_step_q <= 4'd3;
            4'd3: if (fma_out_valid[0]) begin ln_mean2_q <= fma_result[0]; ln_sc_step_q <= 4'd4; end
            4'd4: if (fma_in_ready[0]) ln_sc_step_q <= 4'd5;
            4'd5: if (fma_out_valid[0]) begin
              ln_var_q     <= fma_result[0][31] ? FP32_ZERO : fma_result[0];
              ln_sc_step_q <= 4'd6;
            end
            4'd6: if (fma_in_ready[0]) ln_sc_step_q <= 4'd7;
            4'd7: if (fma_out_valid[0]) begin ln_var_q <= fma_result[0]; ln_sc_step_q <= 4'd8; end
            4'd8: if (ds_in_ready) ln_sc_step_q <= 4'd9;
            4'd9: if (ds_out_valid) begin ln_denom_q <= ds_result; ln_sc_step_q <= 4'd10; end
            4'd10: if (ds_in_ready) ln_sc_step_q <= 4'd11;
            4'd11: if (ds_out_valid) begin ln_inv_std_q <= ds_result; ln_sc_step_q <= 4'd12; end
            4'd12: if (fma_in_ready[0]) ln_sc_step_q <= 4'd13;
            4'd13: if (fma_out_valid[0]) begin
              ln_scale_g_q       <= fma_result[0];
              // Launch Pass 2 for cur_row_q
              row_max_q[cur_row_q] <= FP32_ZERO;
              if (!cfg_accum_maxabs_q) csr_max_abs_q <= FP32_ZERO;
              beat_idx_q         <= 11'd0;
              total_beats_q      <= cfg_len_q[12:2];
              rd_a_active_q      <= 1'b1;
              rd_c_active_q      <= 1'b0;
              rd_a_addr_q        <= cfg_src_a_q + ({16'd0, cfg_src_stride_q} * {27'd0, cur_row_q});
              rd_a_rem_q         <= cfg_len_q[12:2];
              wb_base_addr_q     <= cfg_auto_requant_q ? cfg_ln_scratch_q
                                                       : (cfg_dst_q + ({16'd0, cfg_dst_stride_q} * {27'd0, cur_row_q}));
              wb_cnt_q           <= 4'd0;
              i8_pack_idx_q      <= 2'd0;
              ms_q               <= MS_MAIN_RUN;
              ws_q               <= WS_IDLE;
            end
            default: ln_sc_step_q <= 4'd0;
          endcase
        end

        // ---------------------------------------------------------------------
        // MS_MAIN_RUN: Modes 0, 1, 2, 3 OR Mode 4 Pass 2
        // ---------------------------------------------------------------------
        MS_MAIN_RUN: begin
          if (ws_q == WS_IDLE) begin
            if (beat_idx_q == total_beats_q) begin
              // Current row completed!
              if ((cfg_mode_q == MODE_RESIDUAL) && cfg_calc_ln_stats_q && (cfg_rows_q == 8'd1)) begin
                csr_sum_f32_q   <= active_sum_q;
                csr_sumsq_f32_q <= active_sumsq_q;
              end

              if ((cfg_mode_q == MODE_LAYERNORM) && cfg_auto_requant_q) begin
                // Drain scratch writes, compute sc = max_abs/127, inv_sc = 1/sc, then MS_REQUANT
                rd_a_active_q <= 1'b0;
                ln_sc_step_q  <= 4'd0;
                ms_q          <= MS_LN_WAIT_WR;
              end else if ({3'd0, cur_row_q} + 8'd1 < cfg_rows_q) begin
                // Advance to next row
                logic [4:0] next_row;
                next_row   = cur_row_q + 5'd1;
                cur_row_q  <= next_row;
                beat_idx_q <= 11'd0;
                if (cfg_mode_q == MODE_LAYERNORM) begin
                  active_sum_q   <= FP32_ZERO;
                  active_sumsq_q <= FP32_ZERO;
                  rd_a_active_q  <= 1'b1;
                  rd_a_addr_q    <= cfg_src_a_q + ({16'd0, cfg_src_stride_q} * {27'd0, next_row});
                  rd_a_rem_q     <= cfg_len_q[12:2];
                  ms_q           <= MS_PASS1;
                end else begin
                  rd_a_active_q  <= 1'b1;
                  rd_a_addr_q    <= cfg_src_a_q + ({16'd0, cfg_src_stride_q} * {27'd0, next_row});
                  rd_a_rem_q     <= cfg_len_q[12:2];
                  rd_c_active_q  <= (cfg_mode_q == MODE_RESIDUAL);
                  rd_c_addr_q    <= cfg_src_c_q + ({16'd0, cfg_dst_stride_q} * {27'd0, next_row});
                  rd_c_rem_q     <= (cfg_mode_q == MODE_RESIDUAL) ? cfg_len_q[12:2] : 11'd0;
                  wb_base_addr_q <= (cfg_use_row_dst_q && !cfg_out_i8_ktiled_q)
                                    ? row_dst_q[next_row]
                                    : (cfg_dst_q + ({16'd0, cfg_dst_stride_q} * {27'd0, next_row}));
                  wb_cnt_q       <= 4'd0;
                  i8_pack_idx_q  <= 2'd0;
                  ktile_k_q      <= 10'd0;
                  ktile_half_q   <= 1'b0;
                end
              end else begin
                rd_a_active_q <= 1'b0;
                rd_c_active_q <= 1'b0;
                ms_q          <= MS_DRAIN;
              end
            end else begin
              logic [10:0] rem;
              rem            = total_beats_q - beat_idx_q;
              wave_cnt_q     <= (rem >= 11'd4) ? 3'd4 : rem[2:0];
              w_base_beat_q  <= beat_idx_q;
              w_iss_q        <= 3'd0;
              w_cap_q        <= 3'd0;
              w_need_c_q     <= (cfg_mode_q == MODE_RESIDUAL);
              w_need_param_q <= ((cfg_mode_q <= MODE_RESIDUAL) && cfg_use_bias_q) ||
                                (cfg_mode_q == MODE_LAYERNORM);
              ws_q           <= WS_GRAB;
            end
          end
        end

        // ---------------------------------------------------------------------
        // MS_LN_WAIT_WR: Drain Pass 2 scratch writes -> sc & inv_sc -> MS_REQUANT
        // ---------------------------------------------------------------------
        MS_LN_WAIT_WR: begin
          unique case (ln_sc_step_q)
            4'd0: if (wr_all_drained) ln_sc_step_q <= 4'd1;
            4'd1: if (fma_in_ready[0]) ln_sc_step_q <= 4'd2;
            4'd2: if (fma_out_valid[0]) begin
              // if (!(sc > 0.0f)) sc = 1.0f;
              logic [31:0] sc_val;
              sc_val          = (fma_result[0][31] || (fma_result[0][30:0] == 31'd0))
                                ? FP32_ONE : fma_result[0];
              csr_out_scale_q <= sc_val;
              ln_sc_step_q    <= 4'd3;
            end
            4'd3: if (ds_in_ready) ln_sc_step_q <= 4'd4;
            4'd4: if (ds_out_valid) begin
              ln_inv_sc_q    <= ds_result;
              beat_idx_q     <= 11'd0;
              total_beats_q  <= cfg_len_q[12:2];
              rd_a_active_q  <= 1'b1;
              rd_c_active_q  <= 1'b0;
              rd_a_addr_q    <= cfg_ln_scratch_q;
              rd_a_rem_q     <= cfg_len_q[12:2];
              wb_base_addr_q <= cfg_dst_q + ({16'd0, cfg_dst_stride_q} * {27'd0, cur_row_q});
              wb_cnt_q       <= 4'd0;
              i8_pack_idx_q  <= 2'd0;
              ktile_k_q      <= 10'd0;
              ktile_half_q   <= 1'b0;
              ms_q           <= MS_REQUANT;
              ws_q           <= WS_IDLE;
            end
            default: ln_sc_step_q <= 4'd0;
          endcase
        end

        // ---------------------------------------------------------------------
        // MS_REQUANT: Mode 4 Auto-Requant pass (EPI_LN_SCRATCH -> EPI_DST)
        // ---------------------------------------------------------------------
        MS_REQUANT: begin
          if (ws_q == WS_IDLE) begin
            if (beat_idx_q == total_beats_q) begin
              if ({3'd0, cur_row_q} + 8'd1 < cfg_rows_q) begin
                logic [4:0] next_row;
                next_row       = cur_row_q + 5'd1;
                cur_row_q      <= next_row;
                beat_idx_q     <= 11'd0;
                active_sum_q   <= FP32_ZERO;
                active_sumsq_q <= FP32_ZERO;
                rd_a_active_q  <= 1'b1;
                rd_a_addr_q    <= cfg_src_a_q + ({16'd0, cfg_src_stride_q} * {27'd0, next_row});
                rd_a_rem_q     <= cfg_len_q[12:2];
                ms_q           <= MS_PASS1;
              end else begin
                rd_a_active_q <= 1'b0;
                ms_q          <= MS_DRAIN;
              end
            end else begin
              logic [10:0] rem;
              rem            = total_beats_q - beat_idx_q;
              wave_cnt_q     <= (rem >= 11'd4) ? 3'd4 : rem[2:0];
              w_base_beat_q  <= beat_idx_q;
              w_iss_q        <= 3'd0;
              w_cap_q        <= 3'd0;
              w_need_c_q     <= 1'b0;
              w_need_param_q <= 1'b0;
              ws_q           <= WS_GRAB;
            end
          end
        end

        // ---------------------------------------------------------------------
        // MS_DRAIN: Wait strictly for all AXI Write B responses before DONE=1
        // ---------------------------------------------------------------------
        MS_DRAIN: begin
          if (wr_all_drained) begin
            busy_q <= 1'b0;
            done_q <= 1'b1;
            ms_q   <= MS_IDLE;
          end
        end

        default: ms_q <= MS_IDLE;
      endcase

      // =======================================================================
      // Wave Micro-FSM Execution (runs during MS_LD_PARAM / PASS1 / MAIN / REQ)
      // =======================================================================
      unique case (ws_q)
        WS_IDLE: ;

        WS_GRAB: begin
          if (iss_active && grab_ready) begin
            w_a_q[iss_s][0] <= rfa_dout[ 31:  0];
            w_a_q[iss_s][1] <= rfa_dout[ 63: 32];
            w_a_q[iss_s][2] <= rfa_dout[ 95: 64];
            w_a_q[iss_s][3] <= rfa_dout[127: 96];
            if (w_need_c_q) begin
              w_c_q[iss_s][0] <= rfc_dout[ 31:  0];
              w_c_q[iss_s][1] <= rfc_dout[ 63: 32];
              w_c_q[iss_s][2] <= rfc_dout[ 95: 64];
              w_c_q[iss_s][3] <= rfc_dout[127: 96];
            end
            if (w_need_param_q) begin
              param_rd_valid_q   <= 1'b1;
              param_rd_slot_q    <= iss_s;
              param_rd_is_beta_q <= 1'b0;
              param_rd_hi_half_q <= grab_beat_idx[0];
            end
            w_iss_q <= w_iss_q + 3'd1;

            if (w_iss_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              if (w_need_param_q) begin
                ws_q <= WS_PARAM_WAIT;
              end else if (ms_q == MS_LD_PARAM) begin
                if ((cfg_mode_q == MODE_LAYERNORM) || cfg_bias_is_fp32_q) begin
                  ws_q <= WS_LDP_STORE;
                end else begin
                  ws_q <= WS_LDP_I2F;
                end
              end else if (ms_q == MS_PASS1) begin
                w_stat_slot_q <= 2'd0;
                ws_q          <= WS_STAT_S1;
              end else if ((ms_q == MS_REQUANT) || (cfg_mode_q == MODE_REQUANT)) begin
                ws_q <= WS_REQ_MUL;
              end else begin
                ws_q <= WS_I2F_A;
              end
            end
          end
        end

        WS_PARAM_WAIT: begin
          // 1 cycle for last synchronous param_ram read to land in w_b_q
          w_iss_q <= 3'd0;
          w_cap_q <= 3'd0;
          if (cfg_mode_q == MODE_LAYERNORM) begin
            ws_q <= WS_LN_I2F_G;
          end else begin
            ws_q <= WS_I2F_A;
          end
        end

        // --- LD_PARAM int32 bias -> FP32 (and *bgain for Modes 0,1) ---
        WS_LDP_I2F: begin
          if (iss_active && (&cast_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&cast_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= cast_result[i];
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              // Mode 2 stores bias_raw_f (no *bgain); Modes 0/1 pre-multiply by bgain!
              ws_q <= (cfg_mode_q == MODE_RESIDUAL) ? WS_LDP_STORE : WS_LDP_MUL;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_LDP_MUL: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= fma_result[i];
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_LDP_STORE;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_LDP_STORE: begin
          ld_wr_idx_q <= ld_wr_idx_q + 10'd1;
          if (w_iss_q + 3'd1 == wave_cnt_q) begin
            beat_idx_q <= beat_idx_q + {8'd0, wave_cnt_q};
            ws_q       <= WS_IDLE;
          end else begin
            w_iss_q <= w_iss_q + 3'd1;
          end
        end

        // --- Modes 0, 1, 2 common I2F(SRC_A) -> Dequant/FMA ---
        WS_I2F_A: begin
          if (iss_active && (&cast_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&cast_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= cast_result[i];
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_DEQ_FMA;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_DEQ_FMA: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= fma_result[i];
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              if (cfg_mode_q == MODE_DEQUANT_BIAS) begin
                ws_q <= cfg_out_i8_direct_q ? WS_F2I_RMM : WS_EMIT;
              end else if (cfg_mode_q == MODE_GELU) begin
                ws_q <= WS_GELU_MUL64;
              end else begin // MODE_RESIDUAL
                if (cfg_use_bias_q) begin
                  ws_q <= WS_RES_BIAS;
                end else if (cfg_calc_ln_stats_q && (cfg_rows_q == 8'd1)) begin
                  w_stat_slot_q <= 2'd0;
                  ws_q          <= WS_STAT_S1;
                end else begin
                  ws_q <= WS_EMIT;
                end
              end
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_RES_BIAS: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= fma_result[i];
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              if (cfg_calc_ln_stats_q && (cfg_rows_q == 8'd1)) begin
                w_stat_slot_q <= 2'd0;
                ws_q          <= WS_STAT_S1;
              end else begin
                ws_q <= WS_EMIT;
              end
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        // --- Mode 1: Exact Symmetric Pade [9/8] GELU LUT Pipeline ---
        WS_GELU_MUL64: begin
          if (iss_active && (&fma_in_ready)) begin
            // Save pos = max(x, 0.0f) in w_d_q while issuing |x|*64.0f
            for (int i = 0; i < 4; i++) begin
              w_d_q[iss_s][i] <= fp32_max(w_a_q[iss_s][i], FP32_ZERO);
            end
            w_iss_q <= w_iss_q + 3'd1;
          end
          if (&fma_out_valid) begin
            // Save u = min(u_raw, 256.0f) in w_c_q
            for (int i = 0; i < 4; i++) begin
              w_c_q[w_cap_q[1:0]][i] <= fp32_min(fma_result[i], FP32_256);
            end
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_GELU_F2I;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_GELU_F2I: begin
          if (iss_active && (&cast_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&cast_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= cast_result[i]; // idx
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_GELU_I2F_LUT;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_GELU_I2F_LUT: begin
          // cast_multi has 1-cycle latency, matching synchronous 1-cycle gelu_rd_q!
          if (iss_active && (&cast_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&cast_out_valid) begin
            for (int i = 0; i < 4; i++) begin
              w_a_q[w_cap_q[1:0]][i]   <= cast_result[i];      // idx_f
              w_b_q[w_cap_q[1:0]][i]   <= gelu_rd_q[i][31:0];  // LUT[idx].val
              w_slp_q[w_cap_q[1:0]][i] <= gelu_rd_q[i][63:32]; // LUT[idx].slp
            end
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_GELU_SUB;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_GELU_SUB: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) begin
              w_a_q[w_cap_q[1:0]][i] <= fma_result[i]; // frac
            end
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_GELU_TAIL;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_GELU_TAIL: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= fma_result[i]; // tail
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_GELU_ADD;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_GELU_ADD: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= fma_result[i]; // g
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_EMIT;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        // --- Mode 3 / Auto-Requant / Mode 0 OUT_I8_DIRECT ---
        WS_REQ_MUL: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= fma_result[i];
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_F2I_RMM;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_F2I_RMM: begin
          if (iss_active && (&cast_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&cast_out_valid) begin
            w_i8_q[w_cap_q[1:0]] <= {cast_result[3][7:0], cast_result[2][7:0],
                                     cast_result[1][7:0], cast_result[0][7:0]};
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_EMIT;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        // --- Exact 0 ULP Stats Reduction (Mode 2 CALC_LN_STATS & Mode 4 Pass 1) ---
        WS_STAT_S1: begin
          if ((w_iss_q == 3'd0) && (&fma_in_ready)) w_iss_q <= 3'd1;
          if (&fma_out_valid) begin
            w_d_q[0][0] <= fma_result[0]; // s01
            w_d_q[0][1] <= fma_result[1]; // s23
            w_d_q[0][2] <= fma_result[2]; // p1
            w_d_q[0][3] <= fma_result[3]; // p3
            w_iss_q     <= 3'd0;
            ws_q        <= WS_STAT_S2;
          end
        end

        WS_STAT_S2: begin
          if ((w_iss_q == 3'd0) && (&fma_in_ready[2:0])) w_iss_q <= 3'd1;
          if (&fma_out_valid[2:0]) begin
            w_d_q[0][0] <= fma_result[0]; // s_beat
            w_d_q[0][1] <= fma_result[1]; // q01
            w_d_q[0][2] <= fma_result[2]; // q23
            w_iss_q     <= 3'd0;
            ws_q        <= WS_STAT_S3;
          end
        end

        WS_STAT_S3: begin
          if ((w_iss_q == 3'd0) && (&fma_in_ready[1:0])) w_iss_q <= 3'd1;
          if (&fma_out_valid[1:0]) begin
            active_sum_q <= fma_result[0]; // sum += s_beat
            w_d_q[0][1]  <= fma_result[1]; // q_beat
            w_iss_q      <= 3'd0;
            ws_q         <= WS_STAT_S4;
          end
        end

        WS_STAT_S4: begin
          if ((w_iss_q == 3'd0) && fma_in_ready[0]) w_iss_q <= 3'd1;
          if (fma_out_valid[0]) begin
            active_sumsq_q <= fma_result[0]; // sumsq += q_beat
            w_iss_q        <= 3'd0;
            if ({1'b0, w_stat_slot_q} + 3'd1 == wave_cnt_q) begin
              if (ms_q == MS_PASS1) begin
                beat_idx_q <= beat_idx_q + {8'd0, wave_cnt_q};
                ws_q       <= WS_IDLE;
              end else begin
                ws_q <= WS_EMIT; // Mode 2 now emits w_a_q[0..wave_cnt-1]
              end
            end else begin
              w_stat_slot_q <= w_stat_slot_q + 2'd1;
              ws_q          <= WS_STAT_S1;
            end
          end
        end

        // --- Mode 4 Pass 2: Convert gamma/beta -> scale -> (x-mean)*g_sc + b_sc ---
        WS_LN_I2F_G: begin
          if (iss_active && (&cast_in_ready)) begin
            // Piggyback synchronous param_ram read of beta_i16 for slot iss_s!
            param_rd_valid_q   <= 1'b1;
            param_rd_slot_q    <= iss_s;
            param_rd_is_beta_q <= 1'b1;
            param_rd_hi_half_q <= ln_beta_beat[0];
            w_iss_q            <= w_iss_q + 3'd1;
          end
          if (&cast_out_valid) begin
            for (int i = 0; i < 4; i++) w_b_q[w_cap_q[1:0]][i] <= cast_result[i]; // gamma_f
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_LN_I2F_B;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_LN_I2F_B: begin
          if (iss_active && (&cast_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&cast_out_valid) begin
            for (int i = 0; i < 4; i++) w_c_q[w_cap_q[1:0]][i] <= cast_result[i]; // beta_f
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_LN_MUL_G;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_LN_MUL_G: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_b_q[w_cap_q[1:0]][i] <= fma_result[i]; // g_sc
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_LN_MUL_B;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_LN_MUL_B: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_c_q[w_cap_q[1:0]][i] <= fma_result[i]; // b_sc
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_LN_SUB_M;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_LN_SUB_M: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= fma_result[i]; // x - mean
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_LN_FMA_Y;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        WS_LN_FMA_Y: begin
          if (iss_active && (&fma_in_ready)) w_iss_q <= w_iss_q + 3'd1;
          if (&fma_out_valid) begin
            for (int i = 0; i < 4; i++) w_a_q[w_cap_q[1:0]][i] <= fma_result[i]; // y
            if (w_cap_q + 3'd1 == wave_cnt_q) begin
              w_iss_q <= 3'd0;
              w_cap_q <= 3'd0;
              ws_q    <= WS_EMIT;
            end else begin
              w_cap_q <= w_cap_q + 3'd1;
            end
          end
        end

        // --- Emit Wave Results into Write FIFO + Update max_abs ---
        WS_EMIT: begin
          if (iss_active && emit_can_push) begin
            // Update row_max_q[cur_row_q] & csr_max_abs_q for FP32 Modes 0, 1, 4
            if (mode_updates_maxabs) begin
              logic [31:0] m01, m23, m_beat, new_rma, new_gma;
              m01     = fp32_max_abs(fp32_max_abs(FP32_ZERO, w_a_q[iss_s][0]), w_a_q[iss_s][1]);
              m23     = fp32_max_abs(fp32_max_abs(FP32_ZERO, w_a_q[iss_s][2]), w_a_q[iss_s][3]);
              m_beat  = (m01 > m23) ? m01 : m23;
              new_rma = (m_beat > row_max_q[cur_row_q]) ? m_beat : row_max_q[cur_row_q];
              new_gma = (m_beat > csr_max_abs_q)        ? m_beat : csr_max_abs_q;
              row_max_q[cur_row_q] <= new_rma;
              csr_max_abs_q        <= new_gma;
            end

            // Update write coalescer / INT8 packer pointers
            if (mode_emits_i8) begin
              i8_pack_buf_q[i8_pack_idx_q*32 +: 32] <= w_i8_q[iss_s];
              if (emit_is_last_beat_of_row) begin
                i8_pack_idx_q <= 2'd0;
              end else begin
                i8_pack_idx_q <= i8_pack_idx_q + 2'd1;
              end
              if ((i8_pack_idx_q == 2'd3) || (!mode_is_ktiled && emit_is_last_beat_of_row)) begin
                if (mode_is_ktiled) begin
                  if (ktile_half_q == 1'b1) begin
                    ktile_half_q <= 1'b0;
                    ktile_k_q    <= ktile_k_q + 10'd1;
                  end else begin
                    ktile_half_q <= 1'b1;
                  end
                end else begin
                  if ((wb_cnt_q == 4'd7) || emit_is_last_beat_of_row) begin
                    wb_base_addr_q <= wb_base_addr_q + {24'd0, (wb_cnt_q + 4'd1), 4'd0};
                    wb_cnt_q       <= 4'd0;
                  end else begin
                    wb_cnt_q <= wb_cnt_q + 4'd1;
                  end
                end
              end
            end else begin
              if ((wb_cnt_q == 4'd7) || emit_is_last_beat_of_row) begin
                wb_base_addr_q <= wb_base_addr_q + {24'd0, (wb_cnt_q + 4'd1), 4'd0};
                wb_cnt_q       <= 4'd0;
              end else begin
                wb_cnt_q <= wb_cnt_q + 4'd1;
              end
            end

            if (w_iss_q + 3'd1 == wave_cnt_q) begin
              beat_idx_q <= beat_idx_q + {8'd0, wave_cnt_q};
              ws_q       <= WS_IDLE;
            end else begin
              w_iss_q <= w_iss_q + 3'd1;
            end
          end
        end

        default: ws_q <= WS_IDLE;
      endcase
    end
  end

endmodule
