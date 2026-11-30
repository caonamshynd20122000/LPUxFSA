// Copyright 2024 Google LLC
//
// Module: SystolicArray32x32 — Weight-Stationary, Row-Broadcast Dataflow
// Description:
//   32×32 grid of Weight-Stationary PE instances.  The array performs
//   INT8×INT8 → INT32 matrix-multiply using a row-broadcast dataflow — a
//   deliberate architectural variant of the classical wavefront systolic array:
//
//     LOAD phase:  load_weight_row[i] pulses for one cycle per row i.
//                  All PEs in row i latch weight_row_data[j] into weight_reg.
//
//     COMPUTE phase: The caller presents A[m][*] on row_data_in for 2*N cycles
//                  (one sub-round per output row m).  All PEs in every row i
//                  receive the same activation row_data_in[i] simultaneously
//                  (broadcast, not pipelined right-to-left).  Partial sums
//                  accumulate top→bottom through the registered 2-stage PE
//                  pipeline; after 2*N cycles the bottom-row outputs are:
//                    results[j] = Σ_i weight_reg[i][j] × A[m][i] = C[m][j]
//
// Activation dataflow — intentional broadcast design:
//   Classical systolic arrays propagate activations horizontally through
//   registered PE passthrough ports, creating a diagonal wavefront.  This
//   module uses direct broadcast (row_data_in[i] → all PE[i][j] simultaneously)
//   instead.  Trade-offs:
//     • Simpler control: no diagonal input skewing needed in the wrapper.
//     • Correct for simulation (Verilator): functional, verified by cocotb.
//     • Timing/fanout: a broadcast net driving 32 PE inputs has higher fanout
//       than a local chain.  Synthesis for real silicon or FPGA would add
//       buffer trees; a pipelined/systolic activation path with input skewing
//       would be preferred for production timing closure.
//   For this verification model the broadcast is the correct choice.
//
// Interface:
//   clk, rst            - clock and synchronous active-high reset
//   load_weight_row[N]  - one-hot row select; all PEs in row i latch weights
//   weight_row_data[N]  - N×8-bit weight data for the selected row
//   row_data_in[N]      - N×8-bit activations, broadcast to all columns in
//                         each row (pre-indexed to A[m][*] by wrapper)
//   results[N]          - N×32-bit registered bottom-row partial sums;
//                         valid 2*N cycles after row_data_in is stable

`ifndef SYSTOLIC_ARRAY_32X32_SV
`define SYSTOLIC_ARRAY_32X32_SV

`include "systolic_pkg.sv"
`include "pe.sv"

/* verilator lint_off DECLFILENAME */
module SystolicArray32x32
  import systolic_pkg::*;
#(
  parameter int N  = ARRAY_SIZE,  // 32
  parameter int DW = DATA_WIDTH,  // 8
  parameter int AW = ACC_WIDTH    // 32
) (
  input  logic                          clk,
  input  logic                          rst,

  // Weight loading
  input  logic [N-1:0]                  load_weight_row,
  input  logic [DW-1:0]                 weight_row_data [N],

  // Left-edge row activations (broadcast by caller each compute step)
  input  logic [DW-1:0]                 row_data_in     [N],

  // Bottom-row result outputs (registered; valid 2*N cycles after row_data_in stable)
  output logic [AW-1:0]                 results         [N]
);

  // ---------------------------------------------------------------------------
  // PE interconnect wires — [row][col]
  // ---------------------------------------------------------------------------
  logic [DW-1:0] pe_data_in   [N][N];
  /* verilator lint_off UNUSEDSIGNAL */
  logic [DW-1:0] pe_data_out  [N][N];
  logic [DW-1:0] pe_weight_out[N][N];
  /* verilator lint_on UNUSEDSIGNAL */
  logic [DW-1:0] pe_weight_in [N][N];
  logic [AW-1:0] pe_acc_in    [N][N];
  logic [AW-1:0] pe_acc_out   [N][N];
  logic          pe_load_wt   [N][N];

  // ---------------------------------------------------------------------------
  // PE array instantiation
  // ---------------------------------------------------------------------------
  genvar gi, gj;
  generate
    for (gi = 0; gi < N; gi++) begin : row_gen
      for (gj = 0; gj < N; gj++) begin : col_gen
        PE #(.DW(DW), .AW(AW)) pe_inst (
          .clk        (clk),
          .rst        (rst),
          .load_weight(pe_load_wt   [gi][gj]),
          .data_in    (pe_data_in   [gi][gj]),
          .weight_in  (pe_weight_in [gi][gj]),
          .acc_in     (pe_acc_in    [gi][gj]),
          .data_out   (pe_data_out  [gi][gj]),
          .weight_out (pe_weight_out[gi][gj]),
          .acc_out    (pe_acc_out   [gi][gj])
        );
      end
    end
  endgenerate

  // ---------------------------------------------------------------------------
  // load_weight: broadcast to all columns in the selected row
  // ---------------------------------------------------------------------------
  always_comb begin
    for (int i = 0; i < N; i++) begin
      for (int j = 0; j < N; j++) begin
        pe_load_wt[i][j] = load_weight_row[i];
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Data (activation): broadcast row_data_in[i] directly to all columns.
  // In this parallel-broadcast WS dataflow, every PE in row i sees the same
  // activation A[m][i] simultaneously — no horizontal pipeline delay.
  // pe_data_out is still driven (PE internal register) but unused for routing.
  // ---------------------------------------------------------------------------
  always_comb begin
    for (int i = 0; i < N; i++) begin
      for (int j = 0; j < N; j++) begin
        pe_data_in[i][j] = row_data_in[i];
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Weight input routing:
  //   During load (load_weight_row[i] high): weight_row_data[j] drives row i.
  //   Otherwise: drive '0 (don't-care; PEs use latched weight_reg during
  //   compute, not weight_in).  The weight_out passthrough chain is not used
  //   in this WS broadcast dataflow.
  // ---------------------------------------------------------------------------
  always_comb begin
    for (int i = 0; i < N; i++) begin
      for (int j = 0; j < N; j++) begin
        if (load_weight_row[i]) begin
          pe_weight_in[i][j] = weight_row_data[j];
        end else begin
          pe_weight_in[i][j] = '0;
        end
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Accumulator routing: partial sum flows top → bottom.
  // Top boundary is zero; each PE adds its contribution.
  // ---------------------------------------------------------------------------
  always_comb begin
    for (int i = 0; i < N; i++) begin
      for (int j = 0; j < N; j++) begin
        if (i == 0) begin
          pe_acc_in[i][j] = '0;
        end else begin
          pe_acc_in[i][j] = pe_acc_out[i-1][j];
        end
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Results: expose bottom-row acc_out.  Valid combinationally each step.
  // ---------------------------------------------------------------------------
  always_comb begin
    for (int j = 0; j < N; j++) begin
      results[j] = pe_acc_out[N-1][j];
    end
  end

endmodule : SystolicArray32x32

`endif  // SYSTOLIC_ARRAY_32X32_SV
