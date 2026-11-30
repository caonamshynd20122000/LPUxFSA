// Copyright 2024 Google LLC
//
// Module: AXISystolicWrapper — Weight-Stationary (WS)
// Description:
//   AXI4 subordinate wrapper around the 32×32 weight-stationary systolic array.
//   Exposes a memory-mapped register/buffer interface for SoC integration.
//
//   Compute sequence (all automatic after writing CTRL.start):
//     1. LOAD_WEIGHTS (32 cycles + 1 settle): SystolicController one-hot
//        asserts load_weight_row[i]; WeightSramFetcher registers
//        sram[tile_idx*N+i][*], and the wrapper delays the array load enable by
//        one cycle so PE weight_regs load from registered data.
//     2. COMPUTE      (97 cycles): diagonal-skew activation feed from
//        IfmapSramFeeder; all N output rows computed in parallel.
//        C[m][j] captured to OutputSramDrainer at t=2N+m (one row/cycle).
//     3. DRAIN / DONE (2 cycles): done asserted; irq_o fires if intr_en.
//
// AXI4 interface:
//   32-bit data, 32-bit address, 4-bit ID, INCR bursts.
//   Signal naming: standard ARM/Xilinx s_axi_* convention.
//   Reset: rst is SYNCHRONOUS active-high (sampled on posedge clk).
//
// Weight SRAM interface (ws_axi_*):
//   Second AXI4 write-only slave port routed to WeightSramFetcher.
//   DMA writes K-strip tiles to 0x31000000 via this port before setting
//   WEIGHT_TILE CSR and asserting start.  No compute-FSM gate on awready.
//
// Ifmap SRAM interface (if_axi_*):
//   Third AXI4 write-only slave port routed to IfmapSramFeeder.
//   CPU/DMA writes the 1 KB activation tile to 0x32000000 before asserting
//   start.  No compute-FSM gate on awready.
//
// Output SRAM interface (os_axi_*):
//   Fourth AXI4 read-only slave port routed to OutputSramDrainer.
//   CPU or DMA reads 4 KB INT32 result matrix from 0x33000000 after
//   STATUS.done is set.  Replaces output_buf[N][N] FF array (Phase C).
//
// Memory map (byte offsets from BASE_ADDR = 0x30000000):
//
//   0x000  CTRL   (RW)
//     [2]    start       - write 1 to start; self-clears after one cycle
//     [3]    intr_en     - 1 = enable done interrupt
//     [4]    sw_reset    - write 1 to reset FSM; self-clears
//     [1:0]  (reserved, reads 0)
//
//   0x004  STATUS (RO)
//     [2:0]  state       - ctrl_state_e current FSM state
//     [3]    done        - computation done; write 1 to clear (W1C)
//     [4]    busy        - 1 when state != IDLE
//
//   0x008  WEIGHT_TILE (RW)
//     [15:0] tile_idx    - selects which 1 KB tile WeightSramFetcher streams
//                          during ST_LOAD_WEIGHTS.  Set before each CTRL.start.
//                          Persists across sw_reset.
//
//   0x800–0xBFF  INPUT_BUF (deprecated, silently ignored — Phase B)
//     Writes to this range are accepted (no SLVERR) but discarded.
//     Use IfmapSramFeeder device at 0x32000000 (if_axi_* port) instead.
//
//   0xC00–0x1BFF OUTPUT_BUF (deprecated, reads return SLVERR — Phase C)
//     Writes silently ignored; reads return SLVERR.
//     Use OutputSramDrainer device at 0x33000000 (os_axi_* port) instead.
//
//   Weight SRAM device (BASE=0x31000000, 64 KB): second AXI slave port ws_axi_*.
//     Tile t, row r, byte c: address BASE + t*1024 + r*32 + c.
//
//   Ifmap SRAM device (BASE=0x32000000, 1 KB): third AXI slave port if_axi_*.
//     Row r, byte c: address BASE + r*32 + c.
//
//   Output SRAM device (BASE=0x33000000, 4 KB): fourth AXI slave port os_axi_*.
//     Row m, col j: address BASE + (m*32 + j)*4.
//
// Interrupt:
//   irq_o is level-high when intr_en && STATUS.done.
//   Clear by writing 1 to STATUS[3].

`ifndef AXI_SYSTOLIC_WRAPPER_SV
`define AXI_SYSTOLIC_WRAPPER_SV

`include "systolic_pkg.sv"
`include "systolic_array_32x32.sv"
`include "systolic_controller.sv"
`include "weight_sram_fetcher.sv"
`include "ifmap_sram_feeder.sv"
`include "output_sram_drainer.sv"
`include "weight_stream_engine.sv"

/* verilator lint_off DECLFILENAME */
module AXISystolicWrapper
  import systolic_pkg::*;
#(
  parameter int N            = ARRAY_SIZE,   // 32
  parameter int DW           = DATA_WIDTH,   // 8
  parameter int AW_ACC       = ACC_WIDTH,    // 32
  parameter int AXI_ADDR_W   = 32,
  parameter int AXI_DATA_W   = 32,
  parameter int AXI_ID_W     = 4,
  parameter int AXI_STRB_W   = AXI_DATA_W / 8,  // 4
  // R6 weight-stream engine AXI read master (to ddr4_smc via the SoC mux): 256-bit.
  parameter int STR_AXI_ADDR_W = 32,
  parameter int STR_AXI_DATA_W = 256,
  parameter int STR_AXI_ID_W   = 4,
  parameter logic [AXI_ADDR_W-1:0] BASE_ADDR = 32'h3000_0000
) (
  input  logic                      clk,
  input  logic                      rst,

  // -------------------------------------------------------------------------
  // AXI4 Slave Interface — main port (CTRL/STATUS/WEIGHT_TILE/INPUT_BUF/OUTPUT_BUF)
  // -------------------------------------------------------------------------

  // Write address channel
  input  logic                      s_axi_awvalid,
  output logic                      s_axi_awready,
  input  logic [AXI_ADDR_W-1:0]     s_axi_awaddr,
  input  logic [AXI_ID_W-1:0]       s_axi_awid,
  input  logic [7:0]                s_axi_awlen,
  input  logic [2:0]                s_axi_awsize,
  input  logic [1:0]                s_axi_awburst,

  // Write data channel
  input  logic                      s_axi_wvalid,
  output logic                      s_axi_wready,
  // Phase B: INPUT_BUF removed; only CTRL/STATUS/WEIGHT_TILE use wdata[15:0].
  // Upper bits accepted from master but not used by this module.
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic [AXI_DATA_W-1:0]     s_axi_wdata,
  input  logic [AXI_STRB_W-1:0]     s_axi_wstrb,
  /* verilator lint_on UNUSEDSIGNAL */
  input  logic                      s_axi_wlast,

  // Write response channel
  output logic                      s_axi_bvalid,
  input  logic                      s_axi_bready,
  output logic [AXI_ID_W-1:0]       s_axi_bid,
  output logic [1:0]                s_axi_bresp,

  // Read address channel
  input  logic                      s_axi_arvalid,
  output logic                      s_axi_arready,
  input  logic [AXI_ADDR_W-1:0]     s_axi_araddr,
  input  logic [AXI_ID_W-1:0]       s_axi_arid,
  input  logic [7:0]                s_axi_arlen,
  input  logic [2:0]                s_axi_arsize,
  input  logic [1:0]                s_axi_arburst,

  // Read data channel
  output logic                      s_axi_rvalid,
  input  logic                      s_axi_rready,
  output logic [AXI_DATA_W-1:0]     s_axi_rdata,
  output logic [AXI_ID_W-1:0]       s_axi_rid,
  output logic                      s_axi_rlast,
  output logic [1:0]                s_axi_rresp,

  // -------------------------------------------------------------------------
  // AXI4 Write-Only Slave — Weight SRAM port (routed to WeightSramFetcher)
  // Connected from SoC crossbar device "weight_sram" at 0x31000000.
  // awready has NO compute-FSM gate; DMA may prefetch tiles at any time.
  // -------------------------------------------------------------------------
  input  logic                      ws_axi_awvalid,
  output logic                      ws_axi_awready,
  input  logic [AXI_ADDR_W-1:0]     ws_axi_awaddr,
  input  logic [AXI_ID_W-1:0]       ws_axi_awid,
  input  logic [7:0]                ws_axi_awlen,
  input  logic [2:0]                ws_axi_awsize,
  input  logic [1:0]                ws_axi_awburst,

  input  logic                      ws_axi_wvalid,
  output logic                      ws_axi_wready,
  input  logic [AXI_DATA_W-1:0]     ws_axi_wdata,
  input  logic [AXI_STRB_W-1:0]     ws_axi_wstrb,
  input  logic                      ws_axi_wlast,

  output logic                      ws_axi_bvalid,
  input  logic                      ws_axi_bready,
  output logic [AXI_ID_W-1:0]       ws_axi_bid,
  output logic [1:0]                ws_axi_bresp,

  // -------------------------------------------------------------------------
  // AXI4 Write-Only Slave — Ifmap SRAM port (routed to IfmapSramFeeder)
  // Connected from SoC crossbar device "ifmap_sram" at 0x32000000.
  // awready has NO compute-FSM gate; CPU/DMA may load activations at any time.
  // -------------------------------------------------------------------------
  input  logic                      if_axi_awvalid,
  output logic                      if_axi_awready,
  input  logic [AXI_ADDR_W-1:0]     if_axi_awaddr,
  input  logic [AXI_ID_W-1:0]       if_axi_awid,
  input  logic [7:0]                if_axi_awlen,
  input  logic [2:0]                if_axi_awsize,
  input  logic [1:0]                if_axi_awburst,

  input  logic                      if_axi_wvalid,
  output logic                      if_axi_wready,
  input  logic [AXI_DATA_W-1:0]     if_axi_wdata,
  input  logic [AXI_STRB_W-1:0]     if_axi_wstrb,
  input  logic                      if_axi_wlast,

  output logic                      if_axi_bvalid,
  input  logic                      if_axi_bready,
  output logic [AXI_ID_W-1:0]       if_axi_bid,
  output logic [1:0]                if_axi_bresp,

  // -------------------------------------------------------------------------
  // AXI4 Read-Only Slave — Output SRAM port (routed to OutputSramDrainer)
  // Connected from SoC crossbar device "output_sram" at 0x33000000.
  // CPU or DMA reads 4 KB INT32 result matrix after STATUS.done.
  // -------------------------------------------------------------------------
  input  logic                      os_axi_arvalid,
  output logic                      os_axi_arready,
  input  logic [AXI_ADDR_W-1:0]     os_axi_araddr,
  input  logic [AXI_ID_W-1:0]       os_axi_arid,
  input  logic [7:0]                os_axi_arlen,
  input  logic [2:0]                os_axi_arsize,
  input  logic [1:0]                os_axi_arburst,

  output logic                      os_axi_rvalid,
  input  logic                      os_axi_rready,
  output logic [AXI_DATA_W-1:0]    os_axi_rdata,
  output logic [AXI_ID_W-1:0]      os_axi_rid,
  output logic [1:0]                os_axi_rresp,
  output logic                      os_axi_rlast,

  // Interrupt
  output logic                      irq_o,

  // R6: weight_stream_engine AXI4 read master (256-bit) — the SoC muxes this onto
  // ddr4_npu_axi (ddr4_axi_mux) so the streamer reads PL-DDR4 at ~GB/s.  Programmed
  // via the systolic CSR space (STR_* offsets); writes WEIGHT_SRAM internally.
  output logic [STR_AXI_ID_W-1:0]   str_arid,
  output logic [STR_AXI_ADDR_W-1:0] str_araddr,
  output logic [7:0]                str_arlen,
  output logic [2:0]                str_arsize,
  output logic [1:0]                str_arburst,
  output logic                      str_arvalid,
  input  logic                      str_arready,
  input  logic [STR_AXI_DATA_W-1:0] str_rdata,
  input  logic [1:0]                str_rresp,
  input  logic                      str_rlast,
  input  logic                      str_rvalid,
  output logic                      str_rready,
  output logic                      str_busy        // R6: read-bus owner select for ddr4_axi_mux
);

  // =========================================================================
  // Address decode constants (relative byte offsets from BASE_ADDR)
  // =========================================================================
  localparam logic [AXI_ADDR_W-1:0] OFFSET_CTRL        = 32'h000;
  localparam logic [AXI_ADDR_W-1:0] OFFSET_STATUS      = 32'h004;
  localparam logic [AXI_ADDR_W-1:0] OFFSET_WEIGHT_TILE = 32'h008;  // tile_idx CSR (Phase A)
  // R6 weight-stream engine CSRs (program a DDR4->WEIGHT_SRAM burst copy).
  localparam logic [AXI_ADDR_W-1:0] OFFSET_STR_SRC     = 32'h010;  // DDR4 byte addr
  localparam logic [AXI_ADDR_W-1:0] OFFSET_STR_DST     = 32'h014;  // WEIGHT_SRAM byte offset
  localparam logic [AXI_ADDR_W-1:0] OFFSET_STR_LEN     = 32'h018;  // bytes (mult. of 512)
  localparam logic [AXI_ADDR_W-1:0] OFFSET_STR_CTRL    = 32'h01C;  // W bit0 = start pulse
  localparam logic [AXI_ADDR_W-1:0] OFFSET_STR_STATUS  = 32'h020;  // R bit0=busy bit1=done bit2=err
  // R4 auto-sequence: number of K-tiles the controller walks per start (M=1).
  localparam logic [AXI_ADDR_W-1:0] OFFSET_NUM_KTILES  = 32'h028;  // RW [KT_W-1:0]
  // R1 read-out requant CSRs (OutputSramDrainer applies on the AXI read path).
  localparam logic [AXI_ADDR_W-1:0] OFFSET_REQUANT_MULT = 32'h030; // RW Q0.31 multiplier
  localparam logic [AXI_ADDR_W-1:0] OFFSET_REQUANT_CFG  = 32'h034; // RW [0]=en [13:8]=shift(signed)
  // R1+bias (Phase A): per-column bias seed regfile (auto-incrementing load port).
  localparam logic [AXI_ADDR_W-1:0] OFFSET_BIAS_DATA = 32'h038; // W: bias_mem[idx++]=wdata (INT32)
  localparam logic [AXI_ADDR_W-1:0] OFFSET_BIAS_CFG  = 32'h03C; // W [0]=bias_en [1]=reset wr idx
  // OFFSET_INPUT_BASE/END removed (Phase B): INPUT_BUF replaced by IfmapSramFeeder.
  // OFFSET_OUTPUT_BASE/END kept for write-path readonly check (Phase C: reads return SLVERR).
  localparam logic [AXI_ADDR_W-1:0] OFFSET_OUTPUT_BASE = 32'hC00;
  localparam logic [AXI_ADDR_W-1:0] OFFSET_OUTPUT_END  = 32'h1BFF;

  // =========================================================================
  // Control registers
  // =========================================================================
  logic             reg_intr_en;
  logic             reg_start;
  logic             reg_sw_reset;
  logic             reg_done;              // sticky done flag (W1C)
  logic [15:0]      reg_weight_tile_idx;   // tile selection for WeightSramFetcher
  logic             reg_accumulate;        // R3: CTRL bit5 — drainer K-tile accumulate (held level)
  logic             reg_auto_seq;          // R4: CTRL bit6 — controller K-tile auto-sequence (held)
  logic [KT_W-1:0]  reg_num_ktiles;        // R4: K-tile count for auto-sequence
  logic             reg_rq_en;             // R1: read-out requant enable
  logic signed [31:0] reg_rq_mult;         // R1: Q0.31 requant multiplier
  logic signed [5:0]  reg_rq_shift;        // R1: signed requant shift
  logic               reg_bias_en;         // R1+bias: seed first K-tile with bias
  logic [AW_ACC-1:0]  reg_bias_mem [N];    // R1+bias: per-column INT32 bias (this N-tile)
  localparam int      BIAS_IDX_W = $clog2(N);
  logic [BIAS_IDX_W-1:0] bias_wr_idx;      // R1+bias: auto-increment load index (0..N-1)

  // R4 controller K-tile outputs + effective (auto-seq vs CPU) selects.
  logic [KT_W-1:0]  ctrl_ktile_idx;
  logic             ctrl_ktile_first;
  logic [15:0]      eff_weight_tile_idx;   // WeightSramFetcher tile select
  logic             eff_accumulate;        // OutputSramDrainer accumulate
  assign eff_weight_tile_idx = reg_auto_seq
                             ? {{(16-KT_W){1'b0}}, ctrl_ktile_idx}
                             : reg_weight_tile_idx;
  // In auto-seq: every tile after the first accumulates (~ktile_first).  The
  // CTRL accumulate bit (reg_accumulate) additionally forces tile 0 to
  // accumulate too — the driver sets it on chunks 2..n of a K-strip that spans
  // more K-tiles than one ifmap pass (>MAX_KTILES_M1), so partial sums carry
  // across chunks into the same N-tile drain.  Chunk 1 leaves it 0 (overwrite).
  assign eff_accumulate      = reg_auto_seq ? (~ctrl_ktile_first | reg_accumulate)
                                            : reg_accumulate;

  // R6 weight-stream engine CSR registers + internal wiring.
  logic [31:0]      reg_str_src;           // DDR4 byte address
  logic [31:0]      reg_str_dst;           // WEIGHT_SRAM byte offset
  logic [31:0]      reg_str_len;           // bytes to copy
  logic             reg_str_start;         // 1-cycle pulse
  logic             reg_str_done;          // sticky done (set on engine done, cleared on start)
  logic             str_busy_w;            // engine busy (live)
  logic             str_done_w;            // engine done pulse (live)
  logic             str_err_w;             // engine error (sticky in engine)
  logic             str_ws_we;             // streamer -> WeightSramFetcher wide write
  logic [STR_AXI_ADDR_W-1:0] str_ws_addr;
  logic [STR_AXI_DATA_W-1:0] str_ws_wdata;

  // sync_rst: combined synchronous reset — hardware rst OR one-cycle sw_reset pulse.
  // Applied to all FSMs, counters, and status so sw_reset cleanly re-initialises
  // the wrapper without a full power-on reset.  input_buf content and
  // reg_weight_tile_idx persist across sw_reset.
  logic sync_rst;
  assign sync_rst = rst | reg_sw_reset;

  // =========================================================================
  // Data buffers
  // =========================================================================
  // input_buf  removed (Phase B): activations live in IfmapSramFeeder SRAM.
  // output_buf removed (Phase C): results live in OutputSramDrainer SRAM.

  // =========================================================================
  // Controller signals
  // =========================================================================
  logic [N-1:0]     load_weight_row;
  logic [N-1:0]     array_load_weight_row;
  ctrl_state_e      state_out;
  logic             done_pulse;

  // =========================================================================
  // Array signals
  // =========================================================================
  logic [DW-1:0]     arr_weight_row_data [N];
  logic [DW-1:0]     arr_row_data_in     [N];
  logic [AW_ACC-1:0] arr_results         [N];  // bottom row of array

  // =========================================================================
  // Compute step counter (k_ctr): advances 0..COMPUTE_CYCLES-1 (0..96) during
  // ST_COMPUTE only.
  //
  // Diagonal-skew dataflow (see systolic_pkg.sv for full description):
  //   At cycle t, PE row i receives A[t - 2*i][i] when 0 ≤ (t-2i) < N.
  //   C[m][j] is valid at arr_results[j] when k_ctr_q = 2*N + m (cycles 64..95).
  //   The counter holds at COMPUTE_CYCLES-1 = 96 until the FSM exits ST_COMPUTE.
  // =========================================================================
  logic [COMPUTE_CTR_W-1:0] k_ctr_q, k_ctr_d;

  always_ff @(posedge clk) begin
    if (sync_rst) k_ctr_q <= '0;
    else          k_ctr_q <= k_ctr_d;
  end

  always_comb begin
    k_ctr_d = k_ctr_q;
    if (state_out == ST_COMPUTE) begin
      if (k_ctr_q < COMPUTE_CTR_W'(COMPUTE_CYCLES - 1)) begin
        k_ctr_d = k_ctr_q + 1'b1;
      end
      // else hold at COMPUTE_CYCLES-1; FSM will leave ST_COMPUTE this cycle
    end else begin
      k_ctr_d = '0;
    end
  end

  // =========================================================================
  // Controller instantiation
  // =========================================================================
  SystolicController #(.N(N)) ctrl_inst (
    .clk            (clk),
    .rst            (rst | reg_sw_reset),
    .start          (reg_start),
    .auto_seq       (reg_auto_seq),       // R4: K-tile auto-sequence
    .num_ktiles     (reg_num_ktiles),
    .ktile_idx      (ctrl_ktile_idx),
    .ktile_first    (ctrl_ktile_first),
    .load_weight_row(load_weight_row),
    .state_out      (state_out),
    .done           (done_pulse)
  );

  // WeightSramFetcher uses a registered read output for FPGA timing.  Delay the
  // PE load strobes by one cycle so each row consumes the corresponding SRAM
  // read data.  The controller's final LOAD settle cycle absorbs row N-1.
  always_ff @(posedge clk) begin
    if (rst | reg_sw_reset) array_load_weight_row <= '0;
    else                    array_load_weight_row <= load_weight_row;
  end

  // =========================================================================
  // Array instantiation
  // =========================================================================
  SystolicArray32x32 #(.N(N), .DW(DW), .AW(AW_ACC)) array_inst (
    .clk             (clk),
    .rst             (rst | reg_sw_reset),
    .load_weight_row (array_load_weight_row),
    .weight_row_data (arr_weight_row_data),
    .row_data_in     (arr_row_data_in),
    .results         (arr_results)
  );

  // =========================================================================
  // WeightSramFetcher instantiation
  //
  // Replaces the weight_buf register-file and its one-hot mux.
  //
  // During ST_LOAD_WEIGHTS, SystolicController one-hot asserts load_weight_row[i]
  // for row i.  WeightSramFetcher registers sram[{tile_idx[5:0], i[4:0]}][*];
  // array_load_weight_row delays the PE load strobe to match that read latency.
  //
  // ws_axi_* is the second AXI slave port at the module boundary.
  // The SoC crossbar connects "weight_sram" (0x31000000, 64 KB) to this port.
  //
  // Hard rst is passed (not sync_rst) so SRAM contents survive sw_reset,
  // matching the original note: "weight_buf persists across sw_reset".
  // =========================================================================
  WeightSramFetcher #(
    .N         (N),
    .DW        (DW),
    .NUM_TILES (WEIGHT_SRAM_NUM_TILES),
    .BASE_ADDR (WEIGHT_SRAM_BASE)
  ) wsf_inst (
    .clk             (clk),
    .rst             (rst),               // hard reset only; sw_reset preserves SRAM
    .s_axi_awvalid   (ws_axi_awvalid),
    .s_axi_awready   (ws_axi_awready),
    .s_axi_awaddr    (ws_axi_awaddr),
    .s_axi_awid      (ws_axi_awid),
    .s_axi_awlen     (ws_axi_awlen),
    .s_axi_awsize    (ws_axi_awsize),
    .s_axi_awburst   (ws_axi_awburst),
    .s_axi_wvalid    (ws_axi_wvalid),
    .s_axi_wready    (ws_axi_wready),
    .s_axi_wdata     (ws_axi_wdata),
    .s_axi_wstrb     (ws_axi_wstrb),
    .s_axi_wlast     (ws_axi_wlast),
    .s_axi_bvalid    (ws_axi_bvalid),
    .s_axi_bready    (ws_axi_bready),
    .s_axi_bid       (ws_axi_bid),
    .s_axi_bresp     (ws_axi_bresp),
    .tile_idx        (eff_weight_tile_idx),   // R4: auto-seq drives this from ctrl_ktile_idx
    .load_weight_row (load_weight_row),
    .weight_row_data (arr_weight_row_data),
    // R6: wide weight-stream write port — driven by the internal weight_stream_engine
    .ws_stream_we    (str_ws_we),
    .ws_stream_addr  (str_ws_addr),
    .ws_stream_wdata (str_ws_wdata)
  );

  // =========================================================================
  // R6: weight_stream_engine — DDR4 -> WEIGHT_SRAM burst copy at ~GB/s.
  // CSR-programmed (STR_* offsets above); AXI read master exits via str_* ports
  // (SoC muxes onto ddr4_npu_axi); writes WEIGHT_SRAM via the wide port above.
  // =========================================================================
  weight_stream_engine #(
    .AXI_ADDR_W      (STR_AXI_ADDR_W),
    .AXI_DATA_W      (STR_AXI_DATA_W),
    .AXI_ID_W        (STR_AXI_ID_W)
  ) wse_inst (
    .clk             (clk),
    .rst             (rst),               // hard reset only (not sw_reset)
    .cfg_src_addr    (reg_str_src),
    .cfg_dst_addr    (reg_str_dst),
    .cfg_len_bytes   (reg_str_len),
    .cfg_start       (reg_str_start),
    .busy            (str_busy_w),
    .done            (str_done_w),
    .err             (str_err_w),
    .m_axi_arid      (str_arid),
    .m_axi_araddr    (str_araddr),
    .m_axi_arlen     (str_arlen),
    .m_axi_arsize    (str_arsize),
    .m_axi_arburst   (str_arburst),
    .m_axi_arvalid   (str_arvalid),
    .m_axi_arready   (str_arready),
    .m_axi_rdata     (str_rdata),
    .m_axi_rresp     (str_rresp),
    .m_axi_rlast     (str_rlast),
    .m_axi_rvalid    (str_rvalid),
    .m_axi_rready    (str_rready),
    .ws_we           (str_ws_we),
    .ws_waddr        (str_ws_addr),
    .ws_wdata        (str_ws_wdata)
  );
  assign str_busy = str_busy_w;   // read-bus owner select for the SoC ddr4_axi_mux

  // =========================================================================
  // IfmapSramFeeder instantiation
  //
  // Replaces the input_buf register-file and its diagonal-skew mux (Phase B).
  //
  // During ST_COMPUTE, IfmapSramFeeder presents:
  //   arr_row_data_in[i] = sram[k_ctr_q - 2*i][i]  when 0 ≤ (k_ctr_q-2*i) < N
  //   arr_row_data_in[i] = 0                         otherwise
  // This is the same diagonal-skew formula previously computed from input_buf.
  //
  // if_axi_* is the third AXI slave port at the module boundary.
  // The SoC crossbar connects "ifmap_sram" (0x32000000, 1 KB) to this port.
  //
  // Hard rst is passed (not sync_rst) so SRAM contents survive sw_reset —
  // consistent with WeightSramFetcher's design decision.
  // =========================================================================
  IfmapSramFeeder #(
    .N        (N),
    .DW       (DW),
    .BASE_ADDR(IFMAP_SRAM_BASE)
  ) iff_inst (
    .clk            (clk),
    .rst            (rst),              // hard reset only; sw_reset preserves SRAM
    .s_axi_awvalid  (if_axi_awvalid),
    .s_axi_awready  (if_axi_awready),
    .s_axi_awaddr   (if_axi_awaddr),
    .s_axi_awid     (if_axi_awid),
    .s_axi_awlen    (if_axi_awlen),
    .s_axi_awsize   (if_axi_awsize),
    .s_axi_awburst  (if_axi_awburst),
    .s_axi_wvalid   (if_axi_wvalid),
    .s_axi_wready   (if_axi_wready),
    .s_axi_wdata    (if_axi_wdata),
    .s_axi_wstrb    (if_axi_wstrb),
    .s_axi_wlast    (if_axi_wlast),
    .s_axi_bvalid   (if_axi_bvalid),
    .s_axi_bready   (if_axi_bready),
    .s_axi_bid      (if_axi_bid),
    .s_axi_bresp    (if_axi_bresp),
    .k_ctr          (k_ctr_q),
    .compute_active (state_out == ST_COMPUTE),
    .m1_mode        (reg_auto_seq),          // R4: packed M=1 feed
    .ktile_sel      (ctrl_ktile_idx),
    .row_data_out   (arr_row_data_in)
  );

  // =========================================================================
  // Output SRAM capture (Phase C: OutputSramDrainer replaces output_buf)
  //
  // Diagonal-skew: C[m][j] appears at arr_results[j] at k_ctr_q = 2*N + m.
  //   m = 0..N-1 → capture at k_ctr_q = 64, 65, ..., 95 (one row per cycle).
  // capture_row_idx = k_ctr_q - 2*N, valid when k_ctr_q in [2N, 3N-1].
  //
  // Hard rst is passed (not sync_rst) so SRAM contents survive sw_reset —
  // consistent with WeightSramFetcher and IfmapSramFeeder design decisions.
  // =========================================================================
  logic                   is_capture_cycle;
  logic [$clog2(N)-1:0]   capture_row_idx;

  assign is_capture_cycle = (state_out == ST_COMPUTE) &&
                            (k_ctr_q >= COMPUTE_CTR_W'(2 * N)) &&
                            (k_ctr_q <  COMPUTE_CTR_W'(3 * N));
  assign capture_row_idx  = $clog2(N)'(k_ctr_q - COMPUTE_CTR_W'(2 * N));

  // R1+bias (Phase A): fold the per-column bias into the FIRST K-tile's captured
  // partial HERE in the wrapper (not inside the drainer) — keeps the congested
  // drainer byte-identical to the routable v101 and avoids a wide bias bus crossing
  // into it.  Added on the first K-tile only (!eff_accumulate); later K-tiles
  // accumulate the running sum (bias already folded in on tile 0).
  // bias_en=0 -> capture_data_biased == arr_results (byte-identical).
  logic [AW_ACC-1:0] capture_data_biased [N];
  always_comb begin
    for (int j = 0; j < N; j++) begin
      capture_data_biased[j] = (reg_bias_en && !eff_accumulate)
                             ? (arr_results[j] + reg_bias_mem[j])
                             : arr_results[j];
    end
  end

  OutputSramDrainer #(
    .N        (N),
    .DW_ACC   (AW_ACC),
    .BASE_ADDR(OUTPUT_SRAM_BASE)
  ) osd_inst (
    .clk          (clk),
    .rst          (rst),               // hard reset only; sw_reset preserves SRAM
    .capture_en   (is_capture_cycle),
    .capture_row  (capture_row_idx),
    .capture_data (capture_data_biased),  // R1+bias (Phase A): arr_results + per-col bias (1st K-tile)
    .accumulate   (eff_accumulate),    // R3/R4: auto-seq drives accumulate=~ktile_first
    .rq_en        (reg_rq_en),         // R1: read-out requant (CSR-gated, default off)
    .rq_mult      (reg_rq_mult),
    .rq_shift     (reg_rq_shift),
    .s_axi_arvalid(os_axi_arvalid),
    .s_axi_arready(os_axi_arready),
    .s_axi_araddr (os_axi_araddr),
    .s_axi_arid   (os_axi_arid),
    .s_axi_arlen  (os_axi_arlen),
    .s_axi_arsize (os_axi_arsize),
    .s_axi_arburst(os_axi_arburst),
    .s_axi_rvalid (os_axi_rvalid),
    .s_axi_rready (os_axi_rready),
    .s_axi_rdata  (os_axi_rdata),
    .s_axi_rid    (os_axi_rid),
    .s_axi_rresp  (os_axi_rresp),
    .s_axi_rlast  (os_axi_rlast)
  );

  // =========================================================================
  // Done / interrupt
  // =========================================================================
  always_ff @(posedge clk) begin
    if (sync_rst) begin
      reg_done <= 1'b0;
    end else if (done_pulse) begin
      reg_done <= 1'b1;
    end else if (wr_status_w1c) begin
      reg_done <= 1'b0;
    end
  end

  assign irq_o = reg_intr_en & reg_done;

  // =========================================================================
  // AXI Write Channel — Decoupled AW/W design
  //
  // AW and W channels are accepted independently per the AXI4 specification:
  //   • AW channel: captured into aw_buf_* registers whenever the buffer is
  //     empty (aw_buf_valid_q == 0) and no BRESP is outstanding.
  //   • W channel: accepted in W_DATA state, entered as soon as aw_buf_valid_q
  //     is set.  This allows the AW address to arrive after the first W beat
  //     starts on a pipelined interconnect.
  //
  // Limitation: W-before-AW (write data arriving before the write address) is
  // not supported.  This is acceptable for the in-order RISC-V TLUL master in
  // this SoC, which never issues W before AW.
  //
  // awready gate: requires state_out == ST_IDLE to prevent INPUT_BUF writes
  // from corrupting an in-progress computation.
  //
  // States: W_IDLE → W_DATA → W_RESP → W_IDLE
  // =========================================================================
  typedef enum logic [1:0] {
    W_IDLE = 2'b00,
    W_DATA = 2'b01,
    W_RESP = 2'b10
  } wstate_e;

  // AW buffer — independent of the W FSM state
  logic                   aw_buf_valid_q;
  logic [AXI_ADDR_W-1:0]  aw_buf_addr_q;
  logic [AXI_ID_W-1:0]    aw_buf_id_q;
  logic [7:0]              aw_buf_len_q;
  logic [2:0]              aw_buf_size_q;
  logic                    aw_buf_bad_burst_q;  // 1 = unsupported burst type (non-INCR)
  logic                    aw_buf_bad_size_q;   // 1 = wrong transfer size for 32-bit bus

  // Expected AxSIZE for a 32-bit (4-byte) AXI data bus: 2^2 = 4 bytes → size = 2
  localparam logic [2:0] AXI_EXPECTED_SIZE = 3'(AXI_STRB_W >> 1);  // = 3'b010

  // W FSM state and beat-tracking registers
  wstate_e               wstate_q, wstate_d;
  logic [AXI_ADDR_W-1:0] waddr_q,  waddr_d;
  logic [7:0]             wlen_q,   wlen_d;
  logic                   wr_readonly_q;  // any beat targeted a read-only region

  logic wr_is_ctrl, wr_is_readonly;

  // awready: accept a new AW whenever the buffer is empty, no BRESP pending,
  // and systolic FSM is idle.  CTRL.start writes are only meaningful from IDLE;
  // the gate prevents spurious start/reset while computation is in progress.
  assign s_axi_awready = !aw_buf_valid_q && (wstate_q != W_RESP) && (state_out == ST_IDLE);

  // AW buffer acceptance (always_ff, independent of W FSM)
  always_ff @(posedge clk) begin
    if (sync_rst) begin
      aw_buf_valid_q     <= 1'b0;
      aw_buf_addr_q      <= '0;
      aw_buf_id_q        <= '0;
      aw_buf_len_q       <= '0;
      aw_buf_size_q      <= '0;
      aw_buf_bad_burst_q <= 1'b0;
      aw_buf_bad_size_q  <= 1'b0;
    end else begin
      if (s_axi_awvalid && s_axi_awready) begin
        aw_buf_valid_q     <= 1'b1;
        aw_buf_addr_q      <= s_axi_awaddr;
        aw_buf_id_q        <= s_axi_awid;
        aw_buf_len_q       <= s_axi_awlen;
        aw_buf_size_q      <= s_axi_awsize;
        aw_buf_bad_burst_q <= (s_axi_awburst != 2'b01);
        aw_buf_bad_size_q  <= (s_axi_awsize != AXI_EXPECTED_SIZE);
      end else if (wstate_q == W_RESP && s_axi_bvalid && s_axi_bready) begin
        aw_buf_valid_q <= 1'b0;  // transaction complete; release buffer
      end
    end
  end

  // W FSM sequential
  always_ff @(posedge clk) begin
    if (sync_rst) begin
      wstate_q      <= W_IDLE;
      waddr_q       <= '0;
      wlen_q        <= '0;
      wr_readonly_q <= 1'b0;
    end else begin
      wstate_q <= wstate_d;
      waddr_q  <= waddr_d;
      wlen_q   <= wlen_d;
      // Set read-only violation flag on any bad write beat; clear at AW accept.
      if (s_axi_awvalid && s_axi_awready) begin
        wr_readonly_q <= 1'b0;
      end else if (w_fire && wr_is_readonly) begin
        wr_readonly_q <= 1'b1;
      end
    end
  end

  // W FSM combinational
  always_comb begin
    wstate_d = wstate_q;
    waddr_d  = waddr_q;
    wlen_d   = wlen_q;

    s_axi_wready = 1'b0;
    s_axi_bvalid = 1'b0;
    s_axi_bid    = aw_buf_id_q;
    s_axi_bresp  = 2'b00;

    unique case (wstate_q)
      // Transition to W_DATA as soon as an AW address has been buffered.
      W_IDLE: begin
        if (aw_buf_valid_q) begin
          waddr_d  = aw_buf_addr_q;
          wlen_d   = aw_buf_len_q;
          wstate_d = W_DATA;
        end
      end

      W_DATA: begin
        s_axi_wready = 1'b1;
        if (s_axi_wvalid) begin
          if (s_axi_wlast || wlen_q == 8'h00) begin
            wstate_d = W_RESP;
          end else begin
            wlen_d  = wlen_q - 1'b1;
            waddr_d = waddr_q + (AXI_ADDR_W'(1) << aw_buf_size_q);
          end
        end
      end

      W_RESP: begin
        s_axi_bvalid = 1'b1;
        // SLVERR on read-only violation, unsupported burst type, or wrong transfer size
        s_axi_bresp  = (wr_readonly_q || aw_buf_bad_burst_q || aw_buf_bad_size_q) ? 2'b10 : 2'b00;
        if (s_axi_bready) begin
          wstate_d = W_IDLE;
        end
      end

      default: wstate_d = W_IDLE;
    endcase
  end

  logic wr_status_w1c;
  assign wr_status_w1c = w_fire && (woffset == OFFSET_STATUS) &&
                         s_axi_wstrb[0] && s_axi_wdata[3];

  // =========================================================================
  // Register and buffer writes
  // =========================================================================
  logic [AXI_ADDR_W-1:0] woffset;
  assign woffset = waddr_q - BASE_ADDR;

  logic w_fire;
  assign w_fire = (wstate_q == W_DATA) && s_axi_wvalid;

  always_comb begin
    wr_is_ctrl     = (woffset == OFFSET_CTRL);
    // Writes to OUTPUT_BUF are read-only violations → SLVERR.
    // STATUS supports W1C (bit 3 clears done), so it is NOT read-only.
    // Writes to 0x400–0x7FF (former WEIGHT_BUF) and 0x800–0xBFF (former
    // INPUT_BUF, Phase B removed) are silently ignored (accepted, no SLVERR).
    wr_is_readonly = (woffset >= OFFSET_OUTPUT_BASE) && (woffset <= OFFSET_OUTPUT_END);
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      reg_intr_en         <= 1'b0;
      reg_start           <= 1'b0;
      reg_sw_reset        <= 1'b0;
      reg_weight_tile_idx <= 16'b0;
      reg_accumulate      <= 1'b0;
      reg_auto_seq        <= 1'b0;
      reg_num_ktiles      <= KT_W'(1);
      reg_rq_en           <= 1'b0;          // R1: requant off by default (legacy INT32 read)
      reg_rq_mult         <= 32'sb0;
      reg_rq_shift        <= 6'sb0;
      reg_bias_en         <= 1'b0;          // R1+bias: seed off by default (byte-identical)
      bias_wr_idx         <= '0;
      reg_str_src         <= 32'b0;
      reg_str_dst         <= 32'b0;
      reg_str_len         <= 32'b0;
      reg_str_start       <= 1'b0;
      reg_str_done        <= 1'b0;
    end else begin
      reg_start     <= 1'b0;
      reg_sw_reset  <= 1'b0;
      reg_str_start <= 1'b0;                  // R6: start is a 1-cycle pulse
      if (str_done_w) reg_str_done <= 1'b1;   // R6: sticky done (CPU polls it)
      // sw_reset clears intr_en so ISRs don't fire unexpectedly after re-init.
      // reg_weight_tile_idx intentionally persists across sw_reset.
      if (reg_sw_reset) reg_intr_en <= 1'b0;

      if (w_fire) begin
        if (wr_is_ctrl) begin
          if (s_axi_wstrb[0]) begin
            reg_start      <= s_axi_wdata[2];
            reg_intr_en    <= s_axi_wdata[3];
            reg_sw_reset   <= s_axi_wdata[4];
            reg_accumulate <= s_axi_wdata[5];   // R3: held until next CTRL write
            reg_auto_seq   <= s_axi_wdata[6];   // R4: held until next CTRL write
          end
        end

        // R4 NUM_KTILES CSR: K-tile count for auto-sequence (low byte covers
        // KT_W<=8; second lane future-proofs wider counts).
        if (woffset == OFFSET_NUM_KTILES) begin
          if (s_axi_wstrb[0]) reg_num_ktiles <= KT_W'(s_axi_wdata[KT_W-1:0]);
        end

        // WEIGHT_TILE CSR: sets tile_idx for WeightSramFetcher streaming.
        // Byte-lane write: strb[0] → bits [7:0], strb[1] → bits [15:8].
        if (woffset == OFFSET_WEIGHT_TILE) begin
          if (s_axi_wstrb[0]) reg_weight_tile_idx[7:0]  <= s_axi_wdata[7:0];
          if (s_axi_wstrb[1]) reg_weight_tile_idx[15:8] <= s_axi_wdata[15:8];
        end

        // R6 weight-stream engine CSRs (full 32-bit byte-lane writes).
        if (woffset == OFFSET_STR_SRC) begin
          if (s_axi_wstrb[0]) reg_str_src[7:0]   <= s_axi_wdata[7:0];
          if (s_axi_wstrb[1]) reg_str_src[15:8]  <= s_axi_wdata[15:8];
          if (s_axi_wstrb[2]) reg_str_src[23:16] <= s_axi_wdata[23:16];
          if (s_axi_wstrb[3]) reg_str_src[31:24] <= s_axi_wdata[31:24];
        end
        if (woffset == OFFSET_STR_DST) begin
          if (s_axi_wstrb[0]) reg_str_dst[7:0]   <= s_axi_wdata[7:0];
          if (s_axi_wstrb[1]) reg_str_dst[15:8]  <= s_axi_wdata[15:8];
          if (s_axi_wstrb[2]) reg_str_dst[23:16] <= s_axi_wdata[23:16];
          if (s_axi_wstrb[3]) reg_str_dst[31:24] <= s_axi_wdata[31:24];
        end
        if (woffset == OFFSET_STR_LEN) begin
          if (s_axi_wstrb[0]) reg_str_len[7:0]   <= s_axi_wdata[7:0];
          if (s_axi_wstrb[1]) reg_str_len[15:8]  <= s_axi_wdata[15:8];
          if (s_axi_wstrb[2]) reg_str_len[23:16] <= s_axi_wdata[23:16];
          if (s_axi_wstrb[3]) reg_str_len[31:24] <= s_axi_wdata[31:24];
        end
        if (woffset == OFFSET_STR_CTRL) begin
          if (s_axi_wstrb[0]) begin
            reg_str_start <= s_axi_wdata[0];           // start pulse
            if (s_axi_wdata[0]) reg_str_done <= 1'b0;  // (re)start clears sticky done
          end
        end

        // R1 requant CSRs.  MULT: full 32-bit Q0.31 multiplier (byte-lane).
        if (woffset == OFFSET_REQUANT_MULT) begin
          if (s_axi_wstrb[0]) reg_rq_mult[7:0]   <= s_axi_wdata[7:0];
          if (s_axi_wstrb[1]) reg_rq_mult[15:8]  <= s_axi_wdata[15:8];
          if (s_axi_wstrb[2]) reg_rq_mult[23:16] <= s_axi_wdata[23:16];
          if (s_axi_wstrb[3]) reg_rq_mult[31:24] <= s_axi_wdata[31:24];
        end
        // CFG: bit0 = enable, bits[13:8] = signed shift (held until next write).
        if (woffset == OFFSET_REQUANT_CFG) begin
          if (s_axi_wstrb[0]) reg_rq_en    <= s_axi_wdata[0];
          if (s_axi_wstrb[1]) reg_rq_shift <= s_axi_wdata[13:8];
        end

        // R1+bias (Phase A): per-column bias seed regfile.  BIAS_DATA is an
        // auto-incrementing INT32 load port (stream this N-tile's columns in
        // order); BIAS_CFG bit0=bias_en, bit1=reset the write index to 0.
        if (woffset == OFFSET_BIAS_DATA) begin
          reg_bias_mem[bias_wr_idx] <= s_axi_wdata;
          if (bias_wr_idx < BIAS_IDX_W'(N-1)) bias_wr_idx <= bias_wr_idx + BIAS_IDX_W'(1);
        end
        if (woffset == OFFSET_BIAS_CFG) begin
          if (s_axi_wstrb[0])                   reg_bias_en <= s_axi_wdata[0];
          if (s_axi_wstrb[0] && s_axi_wdata[1]) bias_wr_idx <= '0;
        end

        // INPUT_BUF writes (Phase B): silently discarded.
        // Software should write to IfmapSramFeeder at 0x32000000 instead.
      end
    end
  end

  // =========================================================================
  // AXI Read FSM (s_axi_* primary port — CTRL/STATUS/WEIGHT_TILE only)
  //
  // Phase C: OUTPUT_BUF (0xC00–0x1BFF) removed from this port; reads
  // to that range now return SLVERR.  Results are served by OutputSramDrainer
  // on the dedicated os_axi_* port at 0x33000000.
  // =========================================================================
  typedef enum logic [1:0] {
    R_IDLE = 2'b00,
    R_ADDR = 2'b01,  // pipeline cycle: rdata_reg captures rd_data_mux
    R_DATA = 2'b10
  } rstate_e;

  rstate_e               rstate_q, rstate_d;
  logic [AXI_ADDR_W-1:0] raddr_q,  raddr_d;
  logic [AXI_ID_W-1:0]   rid_q,    rid_d;
  logic [7:0]             rlen_q,   rlen_d;
  logic [7:0]             rbeat_q,  rbeat_d;
  logic [2:0]             rsize_q,  rsize_d;
  logic                   rd_bad_burst_q;
  logic                   rd_bad_size_q;

  // Pipeline registers: latched in R_ADDR, presented in R_DATA.
  logic [AXI_DATA_W-1:0] rdata_reg;
  logic [1:0]             rresp_reg;

  always_ff @(posedge clk) begin
    if (sync_rst) begin
      rstate_q       <= R_IDLE;
      raddr_q        <= '0;
      rid_q          <= '0;
      rlen_q         <= '0;
      rbeat_q        <= '0;
      rsize_q        <= '0;
      rd_bad_burst_q <= 1'b0;
      rd_bad_size_q  <= 1'b0;
      rdata_reg      <= '0;
      rresp_reg      <= '0;
    end else begin
      rstate_q <= rstate_d;
      raddr_q  <= raddr_d;
      rid_q    <= rid_d;
      rlen_q   <= rlen_d;
      rbeat_q  <= rbeat_d;
      rsize_q  <= rsize_d;
      if (rstate_q == R_IDLE && s_axi_arvalid) begin
        rd_bad_burst_q <= (s_axi_arburst != 2'b01);
        rd_bad_size_q  <= (s_axi_arsize  != AXI_EXPECTED_SIZE);
      end
      if (rstate_q == R_ADDR) begin
        rdata_reg <= rd_data_mux;
        rresp_reg <= (rd_is_illegal || rd_bad_burst_q || rd_bad_size_q) ? 2'b10 : 2'b00;
      end
      if (rstate_q == R_DATA && s_axi_rready && rbeat_q != rlen_q) begin
        rdata_reg <= rd_data_mux_nxt;
      end
    end
  end

  // Read data mux — CTRL / STATUS / WEIGHT_TILE only (OUTPUT_BUF removed Phase C)
  logic [AXI_ADDR_W-1:0] roffset;
  assign roffset = raddr_q - BASE_ADDR;

  // Illegal: anything that is not CTRL, STATUS, or WEIGHT_TILE.
  // OUTPUT_BUF (0xC00–0x1BFF) intentionally included — reads return SLVERR.
  logic rd_is_illegal;
  always_comb begin
    rd_is_illegal = ~((roffset == OFFSET_CTRL)        ||
                      (roffset == OFFSET_STATUS)       ||
                      (roffset == OFFSET_WEIGHT_TILE)  ||
                      (roffset == OFFSET_STR_SRC)      ||
                      (roffset == OFFSET_STR_DST)      ||
                      (roffset == OFFSET_STR_LEN)      ||
                      (roffset == OFFSET_STR_STATUS)   ||
                      (roffset == OFFSET_NUM_KTILES));
  end

  logic [AXI_DATA_W-1:0] rd_data_mux;
  always_comb begin
    rd_data_mux = '0;
    if (roffset == OFFSET_CTRL) begin
      rd_data_mux = {25'h0, reg_auto_seq, reg_accumulate, reg_sw_reset, reg_intr_en, reg_start, 2'b00};
    end else if (roffset == OFFSET_STATUS) begin
      rd_data_mux = {27'h0, (state_out != ST_IDLE), reg_done, 3'(state_out)};
    end else if (roffset == OFFSET_WEIGHT_TILE) begin
      rd_data_mux = {16'h0, reg_weight_tile_idx};
    end else if (roffset == OFFSET_NUM_KTILES) begin
      rd_data_mux = {{(AXI_DATA_W-KT_W){1'b0}}, reg_num_ktiles};
    end else if (roffset == OFFSET_STR_SRC) begin
      rd_data_mux = reg_str_src;
    end else if (roffset == OFFSET_STR_DST) begin
      rd_data_mux = reg_str_dst;
    end else if (roffset == OFFSET_STR_LEN) begin
      rd_data_mux = reg_str_len;
    end else if (roffset == OFFSET_STR_STATUS) begin
      rd_data_mux = {29'h0, str_err_w, reg_str_done, str_busy_w};
    end
  end

  // Next-beat pre-fetch for burst reads (stays in R_DATA without R_ADDR bubble)
  logic [AXI_ADDR_W-1:0]  raddr_nxt_w;
  logic [AXI_ADDR_W-1:0]  roffset_nxt_w;
  logic [AXI_DATA_W-1:0]  rd_data_mux_nxt;

  assign raddr_nxt_w   = raddr_q + (AXI_ADDR_W'(1) << rsize_q);
  assign roffset_nxt_w = raddr_nxt_w - BASE_ADDR;

  always_comb begin
    rd_data_mux_nxt = '0;
    if (roffset_nxt_w == OFFSET_CTRL) begin
      rd_data_mux_nxt = {25'h0, reg_auto_seq, reg_accumulate, reg_sw_reset, reg_intr_en, reg_start, 2'b00};
    end else if (roffset_nxt_w == OFFSET_STATUS) begin
      rd_data_mux_nxt = {27'h0, (state_out != ST_IDLE), reg_done, 3'(state_out)};
    end else if (roffset_nxt_w == OFFSET_WEIGHT_TILE) begin
      rd_data_mux_nxt = {16'h0, reg_weight_tile_idx};
    end else if (roffset_nxt_w == OFFSET_NUM_KTILES) begin
      rd_data_mux_nxt = {{(AXI_DATA_W-KT_W){1'b0}}, reg_num_ktiles};
    end else if (roffset_nxt_w == OFFSET_STR_SRC) begin
      rd_data_mux_nxt = reg_str_src;
    end else if (roffset_nxt_w == OFFSET_STR_DST) begin
      rd_data_mux_nxt = reg_str_dst;
    end else if (roffset_nxt_w == OFFSET_STR_LEN) begin
      rd_data_mux_nxt = reg_str_len;
    end else if (roffset_nxt_w == OFFSET_STR_STATUS) begin
      rd_data_mux_nxt = {29'h0, str_err_w, reg_str_done, str_busy_w};
    end
  end

  // Read FSM:
  //   R_IDLE → R_ADDR: accept AR, register first beat's address
  //   R_ADDR → R_DATA: one pipeline cycle; rdata_reg/rresp_reg latched
  //   R_DATA → R_IDLE (last beat) or stay R_DATA (burst: next beat pre-fetched)
  always_comb begin
    rstate_d      = rstate_q;
    raddr_d       = raddr_q;
    rid_d         = rid_q;
    rlen_d        = rlen_q;
    rbeat_d       = rbeat_q;
    rsize_d       = rsize_q;

    s_axi_arready = 1'b0;
    s_axi_rvalid  = 1'b0;
    s_axi_rdata   = rdata_reg;
    s_axi_rid     = rid_q;
    s_axi_rlast   = 1'b0;
    s_axi_rresp   = rresp_reg;

    unique case (rstate_q)
      R_IDLE: begin
        s_axi_arready = 1'b1;
        if (s_axi_arvalid) begin
          raddr_d  = s_axi_araddr;
          rid_d    = s_axi_arid;
          rlen_d   = s_axi_arlen;
          rbeat_d  = '0;
          rsize_d  = s_axi_arsize;
          rstate_d = R_ADDR;  // one pipeline cycle to latch data
        end
      end

      R_ADDR: begin
        // Wait one cycle: rdata_reg latched from rd_data_mux by always_ff
        rstate_d = R_DATA;
      end

      R_DATA: begin
        s_axi_rvalid = 1'b1;
        s_axi_rdata  = rdata_reg;
        s_axi_rid    = rid_q;
        s_axi_rlast  = (rbeat_q == rlen_q);
        s_axi_rresp  = rresp_reg;

        if (s_axi_rready) begin
          if (rbeat_q == rlen_q) begin
            rstate_d = R_IDLE;
          end else begin
            rbeat_d  = rbeat_q + 1'b1;
            raddr_d  = raddr_nxt_w;   // pre-computed next address
            rstate_d = R_DATA;        // stay in R_DATA; rdata_reg already pre-fetched
          end
        end
      end

      default: rstate_d = R_IDLE;
    endcase
  end

endmodule : AXISystolicWrapper
/* verilator lint_on DECLFILENAME */

`endif  // AXI_SYSTOLIC_WRAPPER_SV
