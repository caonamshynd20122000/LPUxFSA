// Copyright 2024 Google LLC
//
// Package: systolic_pkg
// Description:
//   Shared parameters, types, and enumerations for the 32×32 systolic array.
//   All RTL modules in hdl/verilog/systolic/ import this package.
//
// Architecture — Weight-Stationary (WS) diagonal-skew dataflow:
//
//   ST_LOAD_WEIGHTS (N+1 cycles, counter 0..N):
//     load_ctr sequences rows 0..N-1; row N exits the state.
//     Weights B[i][j] are loaded into PE(i,j).weight_reg.
//
//   ST_COMPUTE (3*N+1 cycles, counter 0..3*N):
//     Diagonal-skew input feed — row i receives activation for output-row
//     m = (t - 2*i), valid when 0 ≤ m < N:
//       arr_row_data_in[i] = A[t - 2*i][i]  if 0 ≤ (t-2i) < N, else 0.
//
//     Alignment proof: A[m][i] enters PE[i][j] at t = m + 2*i. The 2-cycle
//     PE vertical pipeline propagates acc_out[k-1][j] to PE[k][j].acc_in
//     in exactly 2 cycles, so PE[k][j] receives the partial sum from row k-1
//     with the same output-row index m at time m + 2*k.  After all N rows:
//       pe_acc_out[N-1][j](t) = Σ_{i=0}^{N-1} B[i][j] × A[m][i] = C[m][j]
//     at t = m + 2*N.  Outputs appear 1 per cycle: C[0] at t=2N, C[1] at
//     t=2N+1, …, C[N-1] at t=3N-1.
//
//   ST_DRAIN (1 cycle): results fully captured; done pulse asserted.
//   ST_DONE  (1 cycle): done held for one additional cycle, then IDLE.
//
//   Total latency: (N+1) + (3*N+1) + 2 cycles.
//   For N=32: 33 + 97 + 2 = 132 cycles per matrix multiply (vs 2084 before).
//   MAC utilisation: N³ / (3N × N²) = 1/3 ≈ 33% (up from 1.6%).

`ifndef SYSTOLIC_PKG_SV
`define SYSTOLIC_PKG_SV

package systolic_pkg;

  // ---------------------------------------------------------------------------
  // Array geometry
  // ---------------------------------------------------------------------------
  parameter int ARRAY_SIZE = 32;
  parameter int DATA_WIDTH = 8;
  parameter int ACC_WIDTH  = 32;

  // ---------------------------------------------------------------------------
  // Controller FSM states
  // ---------------------------------------------------------------------------
  typedef enum logic [2:0] {
    ST_IDLE         = 3'b000,
    ST_LOAD_WEIGHTS = 3'b001,
    ST_COMPUTE      = 3'b010,
    ST_DRAIN        = 3'b011,
    ST_DONE         = 3'b100
  } ctrl_state_e;

  // ---------------------------------------------------------------------------
  // Derived counter widths
  //   LOAD:    counts 0..ARRAY_SIZE (N+1 values) → $clog2(N+1) = 6 bits
  //   COMPUTE: runs 3*N+1 cycles (0..3*N) with diagonal-skew dataflow
  //            → needs $clog2(3*N+1) = $clog2(97) = 7 bits for N=32
  // ---------------------------------------------------------------------------
  parameter int LOAD_CTR_W     = $clog2(ARRAY_SIZE + 1);           // 6 bits for 0..32
  // COMPUTE runs 3*N + 1 cycles with diagonal-skew dataflow:
  //   Cycle 0..3*N-1: feed skewed activations; capture C[m] at t = 2*N+m.
  //   One extra cycle (t=3*N) holds before transitioning to ST_DRAIN.
  //   For N=32: 3*32 + 1 = 97 cycles (counter range 0..96).
  parameter int COMPUTE_CYCLES = 3 * ARRAY_SIZE + 1;               // 97 for N=32
  parameter int COMPUTE_CTR_W  = $clog2(COMPUTE_CYCLES);            // 7 bits for 0..96

  // ---------------------------------------------------------------------------
  // Weight SRAM parameters (Phase A: WeightSramFetcher)
  //   64 tiles × 1 KB per tile = 64 KB total on-chip weight SRAM.
  //   WEIGHT_SRAM_BASE is the separate crossbar device address (D6).
  // ---------------------------------------------------------------------------
  // 32 tiles (32 KB). Was 64; halved for R4/v93 — the auto-sequence K-strip chunk
  // is bounded by the 1 KB ifmap (MAX_KTILES_M1 = 32), so 32 weight tiles is the
  // most ever resident at once. Halving the WEIGHT_SRAM frees ~16 BRAM columns,
  // giving the placer room to spread the dense 32×32-array region (the v93
  // routing-congestion hotspot). Driver WEIGHT_SRAM_TILES (systolic_driver.h)
  // MUST match. Non-auto K-strips just take more chunks (correct, accumulates).
  parameter int          WEIGHT_SRAM_NUM_TILES = 32;
  parameter logic [31:0] WEIGHT_SRAM_BASE      = 32'h3100_0000;

  // ---------------------------------------------------------------------------
  // Ifmap SRAM parameters (Phase B: IfmapSramFeeder)
  //   1 KB on-chip activation tile SRAM (N × N × 1 byte).
  //   IFMAP_SRAM_BASE is the separate crossbar device address (D7).
  // ---------------------------------------------------------------------------
  parameter logic [31:0] IFMAP_SRAM_BASE = 32'h3200_0000;

  // ---------------------------------------------------------------------------
  // R4 auto-sequence (M=1): the controller walks all K-tiles of an N-tile in
  // hardware and raises ONE done/IRQ at the end.  For M=1 the ifmap packs one
  // 32-byte activation vector per K-tile, so the 1 KB IfmapSramFeeder holds up
  // to MAX_KTILES_M1 = 32 K-tiles per pass.  KT_W holds a count 0..MAX (and an
  // index 0..MAX-1).
  // ---------------------------------------------------------------------------
  parameter int MAX_KTILES_M1 = 32;
  parameter int KT_W          = $clog2(MAX_KTILES_M1 + 1);   // 6 bits (0..32)

  // ---------------------------------------------------------------------------
  // Output SRAM parameters (Phase C: OutputSramDrainer)
  //   4 KB on-chip result tile SRAM (N × N × 4 bytes, INT32).
  //   OUTPUT_SRAM_BASE is the separate crossbar device address (D8).
  //   Replaces output_buf[N][N] FF array (saves 32,768 FFs for N=32).
  // ---------------------------------------------------------------------------
  parameter logic [31:0] OUTPUT_SRAM_BASE = 32'h3300_0000;

endpackage : systolic_pkg

`endif  // SYSTOLIC_PKG_SV
