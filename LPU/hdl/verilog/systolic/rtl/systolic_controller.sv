// Copyright 2024 Google LLC
//
// Module: SystolicController — Weight-Stationary
// Description:
//   FSM controller for the 32×32 weight-stationary systolic array.
//   Sequences weight loading, computation (diagonal-skew), and done signalling.
//
// State machine: IDLE → LOAD_WEIGHTS → COMPUTE → DRAIN → DONE → IDLE
//
//   IDLE:         Waits for `start` pulse.
//
//   LOAD_WEIGHTS: Sequences through rows 0..N-1, asserting load_weight_row[i]
//                 for one cycle each.  Weight data is presented by the wrapper.
//                 Duration: N+1 cycles (load_ctr counts 0..N; exits when ctr == N).
//
//   COMPUTE:      Diagonal-skew dataflow (commit da0b66d; see systolic_pkg for full
//                 description).  The wrapper feeds row i with A[t-2i][i] (valid when
//                 0 ≤ t-2i < N); all rows compute in parallel.
//                 C[m][j] is captured by the wrapper at k_ctr = 2*N+m (cycles 64..95).
//                 Duration: COMPUTE_CYCLES = 3*N+1 = 97 cycles (N=32).
//
//   DRAIN:        Results fully captured in output_buf.  Asserts `done` for one cycle.
//
//   DONE:         Asserts `done` for one additional cycle, then returns to IDLE.
//
// Timing summary (32×32):
//   LOAD_WEIGHTS :  33 cycles (N+1)
//   COMPUTE      :  97 cycles (3*N+1)
//   DRAIN+DONE   :   2 cycles
//   Total        : 132 cycles per matrix multiply (was 2084 with row-broadcast)
//
// Interface:
//   clk, rst            - clock and synchronous active-high reset
//   start               - single-cycle pulse to begin
//   load_weight_row[N]  - one-hot row enable for weight loading
//   state_out           - current FSM state (for AXI STATUS register)
//   done                - asserted for two cycles (DRAIN + DONE) when results valid

`ifndef SYSTOLIC_CONTROLLER_SV
`define SYSTOLIC_CONTROLLER_SV

`include "systolic_pkg.sv"

/* verilator lint_off DECLFILENAME */
module SystolicController
  import systolic_pkg::*;
#(
  parameter int N = ARRAY_SIZE  // 32
) (
  input  logic              clk,
  input  logic              rst,

  // Handshake
  input  logic              start,

  // R4 auto-sequence (M=1): when auto_seq=1, after each tile's COMPUTE the FSM
  // re-enters ST_LOAD_WEIGHTS for the next K-tile (incrementing ktile_idx) until
  // num_ktiles tiles are done, then DRAIN/DONE once.  auto_seq=0 ⇒ single matmul
  // (byte-identical to the pre-R4 behaviour).  num_ktiles is a count (>=1).
  input  logic              auto_seq,
  input  logic [KT_W-1:0]   num_ktiles,
  output logic [KT_W-1:0]   ktile_idx,        // current K-tile (0-based)
  output logic              ktile_first,      // ktile_idx == 0 (drives accumulate=~first)

  // Array control outputs
  output logic [N-1:0]      load_weight_row,  // one-hot weight-row select

  // Status
  output ctrl_state_e       state_out,
  output logic              done
);

  // ---------------------------------------------------------------------------
  // State and counters
  // ---------------------------------------------------------------------------
  ctrl_state_e state_q, state_d;

  logic [LOAD_CTR_W-1:0]    load_ctr_q,    load_ctr_d;
  logic [COMPUTE_CTR_W-1:0] compute_ctr_q, compute_ctr_d;
  logic [KT_W-1:0]          ktile_q,       ktile_d;   // R4: current K-tile index

  // ---------------------------------------------------------------------------
  // Sequential
  // ---------------------------------------------------------------------------
  always_ff @(posedge clk) begin
    if (rst) begin
      state_q       <= ST_IDLE;
      load_ctr_q    <= '0;
      compute_ctr_q <= '0;
      ktile_q       <= '0;
    end else begin
      state_q       <= state_d;
      load_ctr_q    <= load_ctr_d;
      compute_ctr_q <= compute_ctr_d;
      ktile_q       <= ktile_d;
    end
  end

  // ---------------------------------------------------------------------------
  // Combinational: next-state and output logic
  // ---------------------------------------------------------------------------
  always_comb begin
    // Defaults: hold state/counters, no outputs
    state_d       = state_q;
    load_ctr_d    = load_ctr_q;
    compute_ctr_d = compute_ctr_q;
    ktile_d       = ktile_q;

    load_weight_row = '0;
    done            = 1'b0;

    unique case (state_q)
      // -----------------------------------------------------------------------
      ST_IDLE: begin
        load_ctr_d    = '0;
        compute_ctr_d = '0;
        ktile_d       = '0;            // R4: start the K-tile walk at tile 0
        if (start) begin
          state_d = ST_LOAD_WEIGHTS;
        end
      end

      // -----------------------------------------------------------------------
      ST_LOAD_WEIGHTS: begin
        // Rows 0..N-1 are loaded on cycles when load_ctr_q < N (one-hot row select).
        // Cycle N is a settle cycle; on that cycle we transition to ST_COMPUTE.
        // Total: N+1 cycles (load_ctr counts 0..N), matching LOAD_CTR_W.
        if (load_ctr_q == LOAD_CTR_W'(N)) begin
          load_ctr_d    = '0;
          compute_ctr_d = '0;
          state_d       = ST_COMPUTE;
        end else begin
          load_weight_row[load_ctr_q[$clog2(N)-1:0]] = 1'b1;
          load_ctr_d = load_ctr_q + 1'b1;
        end
      end

      // -----------------------------------------------------------------------
      ST_COMPUTE: begin
        compute_ctr_d = compute_ctr_q + 1'b1;

        // 3*N+1 = 97 cycles (0..96); wrapper captures C[m][j] at
        // k_ctr = 2*N+m using the diagonal-skew feed (commit da0b66d).
        if (compute_ctr_q == COMPUTE_CTR_W'(COMPUTE_CYCLES - 1)) begin
          compute_ctr_d = '0;
          // R4: in auto-sequence mode, loop back for the next K-tile (no DRAIN/
          // DONE/IRQ yet) until the last tile; otherwise finish.  Using
          // (ktile_q+1 < num_ktiles) avoids an underflow when num_ktiles<=1, so
          // num_ktiles 0 or 1 cleanly does a single tile.  load_ctr_q is already
          // 0 here (reset at the LOAD→COMPUTE transition), so the next
          // ST_LOAD_WEIGHTS restarts cleanly.
          if (auto_seq && ((ktile_q + KT_W'(1)) < num_ktiles)) begin
            ktile_d = ktile_q + KT_W'(1);
            state_d = ST_LOAD_WEIGHTS;
          end else begin
            state_d = ST_DRAIN;
          end
        end
      end

      // -----------------------------------------------------------------------
      ST_DRAIN: begin
        done    = 1'b1;
        state_d = ST_DONE;
      end

      // -----------------------------------------------------------------------
      ST_DONE: begin
        done    = 1'b1;
        state_d = ST_IDLE;
      end

      // -----------------------------------------------------------------------
      default: begin
        state_d = ST_IDLE;
      end
    endcase
  end

  // ---------------------------------------------------------------------------
  // Status output
  // ---------------------------------------------------------------------------
  assign state_out   = state_q;
  assign ktile_idx   = ktile_q;            // R4: current K-tile (drives tile_idx/ktile_sel)
  assign ktile_first = (ktile_q == '0);    // R4: accumulate = ~ktile_first

endmodule : SystolicController

`endif  // SYSTOLIC_CONTROLLER_SV
