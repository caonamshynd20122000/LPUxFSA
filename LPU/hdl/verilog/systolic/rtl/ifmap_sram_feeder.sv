// Module: IfmapSramFeeder — on-chip 1 KB activation tile SRAM
// Description:
//   1 KB on-chip ifmap tile SRAM with two interfaces:
//     1. AXI4 burst-write port: CPU/DMA fills one N×N INT8 activation tile at
//        any time, independent of the systolic compute FSM (awready has no FSM
//        gate — writes are always accepted).
//     2. Combinational diagonal-skew read port: during ST_COMPUTE, drives
//        arr_row_data_in directly from SRAM using the same address formula as
//        the input_buf mux it replaces in AXISystolicWrapper:
//          row_data_out[i] = sram[k_ctr - 2*i][i]  when 0 ≤ (k_ctr - 2*i) < N
//          row_data_out[i] = 0                       otherwise
//        This replicates the diagonal-skew dataflow from systolic_pkg.sv § ST_COMPUTE.
//
// SRAM layout (byte offset from BASE_ADDR):
//   [9:5]  row   (0..N-1 = 0..31)  — activation row index (k_ctr - 2*i)
//   [4:0]  col   (0..N-1 = 0..31)  — PE row index i
//   Total: N × N × 1 = 1 KB
//
// AXI4 interface (write-only):
//   32-bit data, 32-bit address, 4-bit ID, INCR bursts.
//   Reset: rst is SYNCHRONOUS active-high.
//          SRAM contents are NOT reset on rst (matches FPGA BRAM behaviour).
//
// Synthesis note:
//   Declared as a plain logic array with synchronous write and combinational
//   read.  For small N synthesis tools infer LUT-RAM (distributed RAM).
//   For production FPGA targets with BRAM, register row_data_out (add 1-cycle
//   latency) and advance diagonal-skew index in wrapper by one cycle.

`ifndef IFMAP_SRAM_FEEDER_SV
`define IFMAP_SRAM_FEEDER_SV

`include "systolic_pkg.sv"

/* verilator lint_off DECLFILENAME */
module IfmapSramFeeder
  import systolic_pkg::*;
#(
  parameter int N          = ARRAY_SIZE,              // 32
  parameter int DW         = DATA_WIDTH,              // 8
  parameter int AXI_ADDR_W = 32,
  parameter int AXI_DATA_W = 32,
  parameter int AXI_ID_W   = 4,
  parameter int AXI_STRB_W = AXI_DATA_W / 8,         // 4
  parameter logic [AXI_ADDR_W-1:0] BASE_ADDR = IFMAP_SRAM_BASE  // 32'h3200_0000
) (
  input  logic clk,
  input  logic rst,

  // -------------------------------------------------------------------------
  // AXI4 Write Slave — CPU/DMA fills activation tile (no compute-FSM gate)
  // -------------------------------------------------------------------------
  input  logic                     s_axi_awvalid,
  output logic                     s_axi_awready,
  input  logic [AXI_ADDR_W-1:0]   s_axi_awaddr,
  input  logic [AXI_ID_W-1:0]     s_axi_awid,
  input  logic [7:0]               s_axi_awlen,
  input  logic [2:0]               s_axi_awsize,
  input  logic [1:0]               s_axi_awburst,

  input  logic                     s_axi_wvalid,
  output logic                     s_axi_wready,
  input  logic [AXI_DATA_W-1:0]   s_axi_wdata,
  input  logic [AXI_STRB_W-1:0]   s_axi_wstrb,
  input  logic                     s_axi_wlast,

  output logic                     s_axi_bvalid,
  input  logic                     s_axi_bready,
  output logic [AXI_ID_W-1:0]     s_axi_bid,
  output logic [1:0]               s_axi_bresp,

  // -------------------------------------------------------------------------
  // Diagonal-skew Read Port — driven by AXISystolicWrapper during ST_COMPUTE
  // -------------------------------------------------------------------------
  // k_ctr: compute cycle counter 0..COMPUTE_CYCLES-1 (0..96 for N=32).
  //   Same k_ctr_q from the wrapper that formerly indexed input_buf.
  input  logic [COMPUTE_CTR_W-1:0] k_ctr,

  // compute_active: high when state_out == ST_COMPUTE.
  //   When low, row_data_out is forced to zero.
  input  logic                      compute_active,

  // R4 auto-sequence (M=1): when m1_mode=1, the 1 KB SRAM is read as a packed
  // [K-tile][N] activation store (one 32-byte vector per K-tile), and only the
  // m=0 wavefront is fed: PE row i gets sram[ktile_sel][i] at k_ctr == 2*i.
  // This is the M=1 simplification of the diagonal skew.
  // m1_mode=0 ⇒ the full 32×32 diagonal-skew
  // read (unchanged).  The write path is identical in both modes: byte offset
  // tk*N + i maps to sram[tk][i] (row=high 5 bits, col=low 5 bits as before).
  input  logic                      m1_mode,
  // ktile_sel is KT_W bits (count width 0..MAX_KTILES_M1) but indexes only
  // N=MAX_KTILES_M1 SRAM rows, so the top bit is unused (value guaranteed < N).
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic [KT_W-1:0]           ktile_sel,
  /* verilator lint_on UNUSEDSIGNAL */

  // Streaming output: diagonal-skew mux from sram[k_ctr - 2*i][i].
  // Feeds directly into SystolicArray row_data_in port.
  output logic [DW-1:0]             row_data_out [N]
);

  // =========================================================================
  // SRAM geometry (one 1 KB tile)
  // =========================================================================
  localparam int ROW_IDX_W = $clog2(N);  // 5 bits for 0..31 (N must be power-of-2)

  // Expected AXI transfer size for a 32-bit (4-byte) data bus: 2^2 = 4 bytes → size = 2
  localparam logic [2:0] AXI_EXPECTED_SIZE = 3'(AXI_STRB_W >> 1);  // 3'b010

  // =========================================================================
  // Ifmap SRAM: sram[row][col] — row = activation row, col = PE row index i
  //
  // Addressing: sram[woffset[9:5]][{woffset[4:2], byte_lane}]
  //   row address = woffset[9:5]  (0..N-1)
  //   col address = {woffset[4:2], 2'(b)}  (word*4 + byte_lane = 0..N-1)
  //
  // Synthesis: synchronous write, combinational read → inferred as LUT-RAM.
  // For BRAM targets: add (* ram_style = "block" *) attribute and register
  // row_data_out one cycle, adjusting wrapper skew timing accordingly.
  // =========================================================================
  // R4 congestion fix: this 1 KB array has N=32 COMBINATIONAL read ports (one per
  // PE row, the diagonal-skew/auto-seq feed). "block" forces BRAM, which for a
  // 32-port async read replicates a centralised macro and routes long nets to all
  // PE rows — the level-6 hotspot that blocked v93 routing. "distributed" (LUTRAM)
  // lets the storage place near the consuming PEs with short local reads.
  // Functionally identical (sync write, async read) — pure place/route change.
  (* ram_style = "distributed" *) logic [DW-1:0] sram [0:N-1][0:N-1];  // [row][col]

  // =========================================================================
  // AXI Write Channel — decoupled AW/W design (mirrors WeightSramFetcher)
  //
  // awready: NO compute-FSM gate.  CPU/DMA may load a new activation tile at
  // any time, including while the systolic array is in LOAD/COMPUTE/DRAIN.
  // States: W_IDLE → W_DATA → W_RESP
  // =========================================================================
  typedef enum logic [1:0] {
    W_IDLE = 2'b00,
    W_DATA = 2'b01,
    W_RESP = 2'b10
  } wstate_e;

  logic                   aw_buf_valid_q;
  logic [AXI_ADDR_W-1:0]  aw_buf_addr_q;
  logic [AXI_ID_W-1:0]    aw_buf_id_q;
  logic [7:0]              aw_buf_len_q;
  logic [2:0]              aw_buf_size_q;
  logic                    aw_buf_bad_burst_q;  // 1 = non-INCR burst (unsupported)
  logic                    aw_buf_bad_size_q;   // 1 = wrong transfer size

  wstate_e               wstate_q, wstate_d;
  logic [AXI_ADDR_W-1:0] waddr_q, waddr_d;
  logic [7:0]             wlen_q,  wlen_d;

  // awready: accept AW whenever the buffer is empty and no BRESP is pending.
  assign s_axi_awready = !aw_buf_valid_q && (wstate_q != W_RESP);

  // AW buffer acceptance (independent of W FSM)
  always_ff @(posedge clk) begin
    if (rst) begin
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
        aw_buf_valid_q <= 1'b0;
      end
    end
  end

  // W FSM sequential
  always_ff @(posedge clk) begin
    if (rst) begin
      wstate_q <= W_IDLE;
      waddr_q  <= '0;
      wlen_q   <= '0;
    end else begin
      wstate_q <= wstate_d;
      waddr_q  <= waddr_d;
      wlen_q   <= wlen_d;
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
        s_axi_bresp  = (aw_buf_bad_burst_q || aw_buf_bad_size_q) ? 2'b10 : 2'b00;
        if (s_axi_bready) begin
          wstate_d = W_IDLE;
        end
      end

      default: wstate_d = W_IDLE;
    endcase
  end

  // =========================================================================
  // SRAM write path
  //
  // Address decode (byte offset from BASE_ADDR):
  //   woffset[9:5]  = row within tile     (0..N-1 = 0..31)
  //   woffset[4:2]  = word within row     (0..N/4-1 = 0..7)
  //   byte lane b   : col = {woffset[4:2], 2'(b)} = word*4 + byte_lane
  //
  // Bits [31:10] and [1:0] are architecturally unused (1 KB window, 4-byte aligned).
  // =========================================================================
  logic                   w_fire;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [AXI_ADDR_W-1:0]  woffset;
  /* verilator lint_on UNUSEDSIGNAL */

  assign w_fire  = (wstate_q == W_DATA) && s_axi_wvalid;
  assign woffset = waddr_q - BASE_ADDR;

  // Blocking assignments to block-local variables are required to compute
  // intermediate addresses from woffset before the non-blocking SRAM write.
  // The pragma suppresses Verilator's BLKSEQ warning for this pattern.
  /* verilator lint_off BLKSEQ */
  always_ff @(posedge clk) begin
    if (w_fire) begin
      begin : sram_wr
        logic [ROW_IDX_W-1:0] sram_row;
        sram_row = ROW_IDX_W'(woffset[9:5]);  // activation row 0..31
        for (int b = 0; b < AXI_STRB_W; b++) begin
          if (s_axi_wstrb[b]) begin
            begin : sram_col_wr
              logic [ROW_IDX_W-1:0] sram_col;
              sram_col = ROW_IDX_W'({woffset[4:2], 2'(b)});  // word*4 + byte_lane
              sram[sram_row][sram_col] <= s_axi_wdata[b*8 +: 8];
            end
          end
        end
      end
    end
  end
  /* verilator lint_on BLKSEQ */

  // =========================================================================
  // Diagonal-skew read mux
  //
  // Replicates the input_buf diagonal-skew in AXISystolicWrapper:
  //   At compute cycle k (k_ctr), PE row i receives sram[k - 2*i][i]
  //   when 0 ≤ (k - 2*i) < N; otherwise drives 0.
  //
  // k_ctr ranges 0..COMPUTE_CYCLES-1 (0..96 for N=32).
  // 2*i ranges 0..2*(N-1) = 0..62; (k - 2*i) is valid 0..N-1.
  // Cast to ROW_IDX_W bits after bounds check: no wrap needed when valid.
  // =========================================================================
  // R4 congestion fix: compute the effective activation-row index + valid flag
  // per PE row, then issue ONE shared sram read.  The earlier two-branch form
  // (separate sram reads for m1 vs diagonal-skew) synthesised as TWO parallel
  // 32-port read fabrics over this 32×32 array and over-congested routing
  // (v93#1: 90k unrouted signals).  Sharing the read port halves that fabric
  // back to the v92 (single-pattern) level; the row-index mux is a few LUTs/row.
  //   M=1 (m1_mode):  PE row i reads K-tile ktile_sel's value i at k_ctr==2*i
  //                   (only the m=0 wavefront; m=1..N-1 outputs are 0, unused).
  //   M>1:            diagonal-skew sram[k_ctr-2*i][i] when 0 ≤ k_ctr-2*i < N.
  // compute_active is folded into rd_valid (not an outer `if`) so the loop always
  // runs and arow/rd_valid are assigned on every path — avoids a (false) LATCH
  // warning on these unrolled-loop block-locals under the cosim Verilator flags.
  always_comb begin
    row_data_out = '{default: '0};
    for (int i = 0; i < N; i++) begin
      logic [ROW_IDX_W-1:0] arow;
      logic                 rd_valid;
      if (m1_mode) begin
        rd_valid = compute_active && (k_ctr == COMPUTE_CTR_W'(2 * i));
        arow     = ROW_IDX_W'(ktile_sel);
      end else begin
        rd_valid = compute_active && (k_ctr >= COMPUTE_CTR_W'(2 * i) &&
                                      k_ctr <  COMPUTE_CTR_W'(2 * i + N));
        arow     = ROW_IDX_W'(k_ctr - COMPUTE_CTR_W'(2 * i));
      end
      if (rd_valid) row_data_out[i] = sram[arow][i];
    end
  end

endmodule : IfmapSramFeeder
/* verilator lint_on DECLFILENAME */

`endif  // IFMAP_SRAM_FEEDER_SV
