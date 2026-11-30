// Module: OutputSramDrainer — Phase C on-chip 4 KB result tile SRAM
// Description:
//   4 KB on-chip output tile SRAM with two interfaces:
//     1. Synchronous drain write port: AXISystolicWrapper drives one result row
//        (N INT32 values) per cycle during the capture phase
//        (k_ctr ∈ [2*N, 3*N-1] in ST_COMPUTE, one row per cycle).
//        Replaces the 32×32 INT32 output_buf[N][N] FF array — saves 32,768
//        flip-flop bits for N=32 (32× larger saving than Phase A/B combined).
//     2. AXI4 read-only slave port: CPU or DMA reads the N×N INT32 result
//        matrix after polling STATUS.done.  Supports INCR bursts up to
//        arlen=255 per transaction.
//
// SRAM layout (byte offset from BASE_ADDR):
//   [11:7]  row  (0..N-1 = 0..31)  — result row index m
//   [6:2]   col  (0..N-1 = 0..31)  — PE column index j
//   [1:0]   byte lane (always 2'b00; INT32 results are 4-byte aligned)
//   Total: N × N × 4 = 4 KB for N=32
//
// AXI4 interface (read-only, no write slave):
//   32-bit data, 32-bit address, 4-bit ID, INCR bursts only.
//   Reset: rst is SYNCHRONOUS active-high; clears the read FSM.
//          SRAM contents are NOT reset on rst (matches FPGA BRAM behaviour).
//   Out-of-range reads: return rdata=0, rresp=SLVERR.
//   Non-INCR burst / wrong transfer size: rresp=SLVERR for entire burst.
//
// Synthesis note:
//   The output SRAM infers as BLOCK RAM.  Every read of `sram` is REGISTERED
//   (into sram_rd_q) — there is NO combinational read path through the array.
//   That is what lets Vivado pack it into BRAM.  The R3 K-tile accumulate is a
//   PIPELINED read-modify-write (registered read @T, add+write @T+1); an earlier
//   single-cycle COMBINATIONAL RMW forced `sram` into a 32,768-FF register array
//   plus a giant read mux, which congested the systolic region into an unroutable
//   design (v97 route_design failure).  The registered-read pipeline keeps the
//   accumulator in BRAM (≈2 KFF of pipeline registers, no read-mux blowup).

`ifndef OUTPUT_SRAM_DRAINER_SV
`define OUTPUT_SRAM_DRAINER_SV

`include "systolic_pkg.sv"

/* verilator lint_off DECLFILENAME */
module OutputSramDrainer
  import systolic_pkg::*;
#(
  parameter int N          = ARRAY_SIZE,               // 32
  parameter int DW_ACC     = ACC_WIDTH,                // 32 (INT32 accumulators)
  parameter int AXI_ADDR_W = 32,
  parameter int AXI_DATA_W = 32,
  parameter int AXI_ID_W   = 4,
  parameter logic [AXI_ADDR_W-1:0] BASE_ADDR = OUTPUT_SRAM_BASE  // 32'h3300_0000
) (
  input  logic clk,
  input  logic rst,

  // -------------------------------------------------------------------------
  // Drain write port — driven by AXISystolicWrapper each capture cycle.
  //
  // At k_ctr = 2*N + m (m = 0..N-1), AXISystolicWrapper asserts capture_en
  // for one cycle with capture_row=m and capture_data=arr_results[j∈0..N-1].
  // All N INT32 values for row m are written simultaneously.
  // -------------------------------------------------------------------------
  input  logic                      capture_en,        // one-cycle pulse per result row
  input  logic [$clog2(N)-1:0]      capture_row,       // row index 0..N-1
  input  logic [DW_ACC-1:0]         capture_data [N],  // arr_results[j] for all j
  // R3: K-tile accumulate (M up to N). accumulate=0 -> store partial (first K-tile);
  // accumulate=1 -> add this K-tile's partial to the running per-row/col sum already
  // in the output SRAM (pipelined read-modify-write).  Lets the array accumulate
  // K-tile partials in hardware (CPU never read-adds) and the output drains once per
  // K-strip, for ALL N rows — i.e. up to M=N batched tokens per weight-load.
  input  logic                      accumulate,

  // -------------------------------------------------------------------------
  // R1: optional INT32 -> INT8 requant applied on the AXI READ-OUT path
  // (CSR-gated; default off).  Lets the array fold the per-tensor requant into
  // the drain so firmware skips its scalar requant pass.  SRAM still stores the
  // raw INT32 partials, so K-tile accumulation is unchanged and rq_en=0 is
  // bit-identical to the legacy INT32 read.  Convention matches the firmware
  // gpt2_apply_qmul_i32 (gemmlowp SRDHM + rounding shift + INT8 clamp):
  //   x   = acc << max(rq_shift,0)
  //   hi  = (x*rq_mult + 2^30) >> 31              (SaturatingRoundingDoublingHighMul)
  //   y   = rounding_shift_right(hi, max(-rq_shift,0))
  //   out = clamp(y, -128, 127)  sign-extended into the 32-bit read beat.
  input  logic                      rq_en,         // 1 = requant reads to INT8
  input  logic signed [31:0]        rq_mult,       // Q0.31 multiplier
  input  logic signed [5:0]         rq_shift,      // signed: <=0 right by -shift; >0 left

  // -------------------------------------------------------------------------
  // AXI4 Read-Only Slave — CPU or DMA reads result matrix after STATUS.done
  // -------------------------------------------------------------------------
  input  logic                      s_axi_arvalid,
  output logic                      s_axi_arready,
  input  logic [AXI_ADDR_W-1:0]    s_axi_araddr,
  input  logic [AXI_ID_W-1:0]      s_axi_arid,
  input  logic [7:0]                s_axi_arlen,
  input  logic [2:0]                s_axi_arsize,
  input  logic [1:0]                s_axi_arburst,

  output logic                      s_axi_rvalid,
  input  logic                      s_axi_rready,
  output logic [AXI_DATA_W-1:0]    s_axi_rdata,
  output logic [AXI_ID_W-1:0]      s_axi_rid,
  output logic [1:0]                s_axi_rresp,
  output logic                      s_axi_rlast
);

  // =========================================================================
  // SRAM geometry
  // =========================================================================
  localparam int ROW_IDX_W = $clog2(N);  // 5 bits for 0..31 (N must be power-of-2)

  // Expected AxSIZE for a 32-bit (4-byte) AXI data bus: 2^2 = 4 bytes → size = 2
  localparam logic [2:0] AXI_EXPECTED_SIZE = 3'(4 >> 1);  // 3'b010

  // =========================================================================
  // AXI read address decode (combinational from raddr_q, declared in the FSM).
  // Provides rd_row/rd_col for both the shared read port and the col select.
  // =========================================================================
  logic [AXI_ADDR_W-1:0] raddr_q;        // current AXI read address (FSM, below)
  logic [7:0]            rsize_q;         // latched AxSIZE (FSM, below)

  /* verilator lint_off UNUSEDSIGNAL */  // roffset[1:0] unused (4-byte aligned)
  logic [AXI_ADDR_W-1:0] roffset;
  /* verilator lint_on UNUSEDSIGNAL */
  assign roffset = raddr_q - BASE_ADDR;

  logic                  rd_out_of_range;
  logic [ROW_IDX_W-1:0]  rd_row, rd_col;
  assign rd_out_of_range = |roffset[AXI_ADDR_W-1:12];
  assign rd_row          = ROW_IDX_W'(roffset[11:7]);
  assign rd_col          = ROW_IDX_W'(roffset[6:2]);

  // Next-beat address — used to detect an AXI burst crossing a row boundary.
  logic [AXI_ADDR_W-1:0] raddr_nxt_w;
  /* verilator lint_off UNUSEDSIGNAL */
  logic [AXI_ADDR_W-1:0] roffset_nxt_w;
  /* verilator lint_on UNUSEDSIGNAL */
  logic [ROW_IDX_W-1:0]  rd_row_nxt;
  assign raddr_nxt_w   = raddr_q + (AXI_ADDR_W'(1) << rsize_q);
  assign roffset_nxt_w = raddr_nxt_w - BASE_ADDR;
  assign rd_row_nxt    = ROW_IDX_W'(roffset_nxt_w[11:7]);

  // =========================================================================
  // Output SRAM (inferred BLOCK RAM).  Each ROW is packed into ONE wide word
  // (N*DW_ACC bits) so the array is 2D (32 deep × 1024 wide), NOT a 3D bit array
  // — a per-[col] sram[N][N] of 32-bit scalars trips Synth 8-11357 (3D-RAM) and
  // falls back to 32,768 registers + a giant read mux, congesting the systolic
  // region into an unroutable design.  All reads are registered (sram_rd_q).
  // =========================================================================
  (* ram_style = "block" *) logic [N*DW_ACC-1:0] sram [0:N-1];  // [row] -> packed cols

  // -------------------------------------------------------------------------
  // Shared registered read port.  RMW K-tile read takes priority during capture;
  // the AXI read uses the current-beat row otherwise.  Capture and AXI never
  // overlap (the CPU/DMA reads only after STATUS.done, when no capture is in
  // flight), so a single registered read port serves both.  Per-column values
  // are extracted by slicing sram_rd_q[col*DW_ACC +: DW_ACC].
  // -------------------------------------------------------------------------
  logic [ROW_IDX_W-1:0] sram_rd_addr;
  assign sram_rd_addr = capture_en ? capture_row : rd_row;

  logic [N*DW_ACC-1:0] sram_rd_q;     // registered full-row read (BRAM read port)
  always_ff @(posedge clk) begin
    sram_rd_q <= sram[sram_rd_addr];
  end

  // -------------------------------------------------------------------------
  // R1: per-column INT32 -> INT8 requant for the AXI read-out. Computed
  // combinationally, then registered ONCE (R_REQ -> rdata_q) so it sits between
  // flip-flops and stays off the os_axi_rdata output path. v98 put
  // mux+DSP+shift+clamp+fabric-routing all on one path (WNS=-0.460); registering
  // rdata_q at the module output removes the long fabric-routing portion from
  // the requant path. Single-stage keeps the footprint near v98 — the 2-stage
  // v99 added ~97 FFs and went unroutable at ~91% device congestion. Bit-exact
  // to gpt2_apply_qmul_i32 / gpt2_satrdhm_i32 / gpt2_rounding_shift_right_i32.
  // -------------------------------------------------------------------------
  function automatic logic [DW_ACC-1:0] requant_col(input logic [DW_ACC-1:0] acc_u);
    logic signed [31:0] acc, x, hi32, rsr, clamped, rnd;
    logic signed [63:0] prod;
    int                 shift_i, left, right;
    acc     = $signed(acc_u);
    shift_i = int'(rq_shift);                              // sign-extend to 32-bit
    left    = (shift_i > 0) ? shift_i : 0;
    right   = (shift_i > 0) ? 0 : -shift_i;
    x       = acc <<< left;                                 // 32-bit modular left shift
    prod    = $signed(x) * $signed(rq_mult);               // 64-bit signed product
    hi32    = 32'((prod + 64'sd1073741824) >>> 31);        // SRDHM: (x*mult + 2^30) >> 31
    if (right == 0) begin
      rsr = hi32;
    end else begin
      rnd = 32'sd1 <<< (right - 1);                         // rounding_shift_right
      rsr = (hi32 >= 0) ? ((hi32 + rnd) >>> right)
                        : -(((-hi32) + rnd) >>> right);
    end
    if      (rsr > 32'sd127)    clamped = 32'sd127;         // INT8 clamp
    else if (rsr < -(32'sd128)) clamped = -(32'sd128);
    else                        clamped = rsr;
    return clamped[DW_ACC-1:0];                             // sign-extended INT8 lane
  endfunction

  // Selected read-out column, optionally requantized (registered in R_REQ).
  logic [DW_ACC-1:0] rd_col_raw, rd_col_out;
  assign rd_col_raw = sram_rd_q[rd_col*DW_ACC +: DW_ACC];
  assign rd_col_out = rq_en ? requant_col(rd_col_raw) : rd_col_raw;

  // -------------------------------------------------------------------------
  // Drain write — PIPELINED BRAM read-modify-write (R3 K-tile accumulate).
  //   Stage 1 (capture cycle T): register the inputs and issue the read of
  //     sram[capture_row] (-> sram_rd_q at T+1, via sram_rd_addr above).
  //   Stage 2 (T+1): add the prior partial (sram_rd_q) to this K-tile's partial
  //     and write it back to sram[cap_row_q].
  //
  //   accumulate=0 (first K-tile)  -> store this K-tile's partial.
  //   accumulate=1 (later K-tiles) -> add to the running per-row sum in BRAM.
  //
  // No same-cycle read-during-write hazard: at T+1 the read port targets the NEXT
  // row (capture_row@T+1) while the write port targets the PREVIOUS row
  // (cap_row_q == capture_row@T) — always distinct (rows captured 0,1,2,… one per
  // cycle); the same row recurs only ~132 cycles later (next K-tile, settled).
  // M=1 stays correct: rows 1..N-1 are unused garbage under m1_mode and never read
  // back by the driver, so accumulating them is harmless.
  // -------------------------------------------------------------------------
  logic                 cap_en_q;
  logic [ROW_IDX_W-1:0] cap_row_q;
  logic                 accum_q;
  logic [DW_ACC-1:0]    cap_data_q [N];
  always_ff @(posedge clk) begin
    cap_en_q  <= capture_en;
    cap_row_q <= capture_row;
    accum_q   <= accumulate;
    for (int j = 0; j < N; j++) cap_data_q[j] <= capture_data[j];
  end
  logic [N*DW_ACC-1:0] wdata_comb;
  always_comb begin
    for (int j = 0; j < N; j++) begin
      wdata_comb[j*DW_ACC +: DW_ACC] =
          accum_q ? (sram_rd_q[j*DW_ACC +: DW_ACC] + cap_data_q[j]) : cap_data_q[j];
    end
  end
  always_ff @(posedge clk) begin
    if (cap_en_q) sram[cap_row_q] <= wdata_comb;   // full-row (1024b) write -> BRAM
  end

  // =========================================================================
  // AXI4 Read-Only Channel — R_IDLE → R_ADDR → R_REQ → R_DATA FSM.
  //
  // R_IDLE : accept AR; latch address/id/len/size; → R_ADDR.
  // R_ADDR : registered-read latency cycle (sram_rd_q ← sram[rd_row]); → R_REQ.
  // R_REQ  : R1 pipeline cycle — register the (optionally requantized) selected
  //          column into rdata_q, keeping requant_col() off os_axi_rdata; → R_DATA.
  // R_DATA : drive rvalid; rdata = rdata_q (registered).  On rready: last beat →
  //          R_IDLE; same-row next beat → R_REQ (re-requant the next column);
  //          next beat in a new row → R_ADDR (re-read the row).
  // =========================================================================
  typedef enum logic [1:0] {
    R_IDLE = 2'b00,
    R_ADDR = 2'b01,
    R_REQ  = 2'b10,
    R_DATA = 2'b11
  } rstate_e;

  rstate_e               rstate_q, rstate_d;
  logic [AXI_ADDR_W-1:0] raddr_d;
  logic [AXI_ID_W-1:0]   rid_q,    rid_d;
  logic [7:0]             rlen_q,   rlen_d;
  logic [7:0]             rbeat_q,  rbeat_d;
  logic [7:0]             rsize_d;
  logic                   rd_bad_burst_q;  // non-INCR burst (unsupported)
  logic                   rd_bad_size_q;   // wrong transfer size for 32-bit bus

  always_ff @(posedge clk) begin
    if (rst) begin
      rstate_q       <= R_IDLE;
      raddr_q        <= '0;
      rid_q          <= '0;
      rlen_q         <= '0;
      rbeat_q        <= '0;
      rsize_q        <= '0;
      rd_bad_burst_q <= 1'b0;
      rd_bad_size_q  <= 1'b0;
    end else begin
      rstate_q <= rstate_d;
      raddr_q  <= raddr_d;
      rid_q    <= rid_d;
      rlen_q   <= rlen_d;
      rbeat_q  <= rbeat_d;
      rsize_q  <= rsize_d;
      // Latch burst type and transfer size on new AR transaction
      if (rstate_q == R_IDLE && s_axi_arvalid) begin
        rd_bad_burst_q <= (s_axi_arburst != 2'b01);
        rd_bad_size_q  <= (s_axi_arsize  != AXI_EXPECTED_SIZE);
      end
    end
  end

  // -------------------------------------------------------------------------
  // R1 requant pipeline register (loaded in R_REQ): holds the (optionally
  // requantized) selected column presented in R_DATA, keeping requant_col()'s
  // mux+DSP+shift+clamp off the os_axi_rdata combinational output path. Single
  // stage (vs the 2-stage v99) to keep the footprint routable at ~91% congestion.
  // -------------------------------------------------------------------------
  logic [DW_ACC-1:0] rdata_q;
  always_ff @(posedge clk) begin
    if (rst)                    rdata_q <= '0;
    else if (rstate_q == R_REQ) rdata_q <= rd_out_of_range ? '0 : rd_col_out;
  end

  // =========================================================================
  // Read FSM combinational
  // =========================================================================
  always_comb begin
    rstate_d      = rstate_q;
    raddr_d       = raddr_q;
    rid_d         = rid_q;
    rlen_d        = rlen_q;
    rbeat_d       = rbeat_q;
    rsize_d       = rsize_q;

    s_axi_arready = 1'b0;
    s_axi_rvalid  = 1'b0;
    s_axi_rdata   = rdata_q;
    s_axi_rid     = rid_q;
    s_axi_rlast   = 1'b0;
    s_axi_rresp   = (rd_out_of_range || rd_bad_burst_q || rd_bad_size_q) ? 2'b10 : 2'b00;

    unique case (rstate_q)
      R_IDLE: begin
        s_axi_arready = 1'b1;
        if (s_axi_arvalid) begin
          raddr_d  = s_axi_araddr;
          rid_d    = s_axi_arid;
          rlen_d   = s_axi_arlen;
          rbeat_d  = '0;
          rsize_d  = {5'b0, s_axi_arsize};
          rstate_d = R_ADDR;
        end
      end

      R_ADDR: begin
        // Registered-read latency cycle: sram_rd_q ← sram[rd_row].
        rstate_d = R_REQ;
      end

      R_REQ: begin
        // R1 pipeline: rdata_q ← (requant of) sram_rd_q[rd_col] (registered above).
        rstate_d = R_DATA;
      end

      R_DATA: begin
        s_axi_rvalid = 1'b1;
        s_axi_rdata  = rdata_q;
        s_axi_rid    = rid_q;
        s_axi_rlast  = (rbeat_q == rlen_q);
        s_axi_rresp  = (rd_out_of_range || rd_bad_burst_q || rd_bad_size_q) ? 2'b10 : 2'b00;

        if (s_axi_rready) begin
          if (rbeat_q == rlen_q) begin
            rstate_d = R_IDLE;
          end else begin
            rbeat_d  = rbeat_q + 1'b1;
            raddr_d  = raddr_nxt_w;
            // New row → re-read (R_ADDR); same row → re-requant the next column
            // (R_REQ): sram_rd_q is held, only the column advances.
            rstate_d = (rd_row_nxt != rd_row) ? R_ADDR : R_REQ;
          end
        end
      end

      default: rstate_d = R_IDLE;
    endcase
  end

endmodule : OutputSramDrainer
/* verilator lint_on DECLFILENAME */

`endif  // OUTPUT_SRAM_DRAINER_SV
