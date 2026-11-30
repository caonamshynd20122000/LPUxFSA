// Copyright 2024 Google LLC
//
// Module: PE (Processing Element) — Weight-Stationary
// Description:
//   Single processing element for the 32×32 systolic array.
//   Computes INT8×INT8 → INT32 MAC in weight-stationary dataflow.
//
// Interface:
//   clk         - posedge clock
//   rst         - synchronous active-high reset
//   load_weight - latch weight_in → weight_reg
//   data_in     - 8-bit input activation (from left neighbour or row boundary)
//   weight_in   - 8-bit weight (from weight_row_data bus during load)
//   acc_in      - 32-bit incoming partial sum (from PE above)
//   data_out    - 8-bit data passthrough (to right neighbour)
//   weight_out  - 8-bit registered weight passthrough (to bottom neighbour);
//                 advances weight_in by 1 cycle only when load_weight=1,
//                 holds its last value otherwise (no toggling during compute).
//   acc_out     - 32-bit outgoing partial sum (to PE below)
//
// Dataflow (Weight-Stationary) — fully registered 2-stage pipeline per PE:
//   LOAD:    weight_reg <= weight_in  (one cycle per row, triggered by load_weight)
//            weight_out <= weight_in  (gated by load_weight: ripples load down column)
//   COMPUTE: two fully registered pipeline stages:
//     Stage 1 (FF): product_s1 <= signed(weight_reg) × signed(data_in)  [INT8×INT8→INT16]
//                   data_s1    <= data_in   (1-cycle delay to align with product_s1)
//                   acc_s1     <= acc_in    (1-cycle delay to align with product_s1)
//     Stage 2 (FF): acc_out  <= acc_s1 + sign_extend(product_s1)        [INT32 registered]
//                   data_out <= data_s1                                  [registered passthrough]
//   All inter-PE signals (data_out, acc_out, weight_out) are driven by flip-flops.
//   Per-PE critical path: 8×8 multiply (stage 1) or 32-bit add (stage 2) — not both.
//   Total PE latency: 2 clock cycles.

`ifndef PE_SV
`define PE_SV

`include "systolic_pkg.sv"

/* verilator lint_off DECLFILENAME */
module PE
  import systolic_pkg::*;
#(
  parameter int DW = DATA_WIDTH,  // 8
  parameter int AW = ACC_WIDTH    // 32
) (
  input  logic              clk,
  input  logic              rst,

  // Weight load control
  input  logic              load_weight,  // latch weight_in → weight_reg

  // Data path
  input  logic [DW-1:0]     data_in,
  input  logic [DW-1:0]     weight_in,
  input  logic [AW-1:0]     acc_in,

  output logic [DW-1:0]     data_out,
  output logic [DW-1:0]     weight_out,
  output logic [AW-1:0]     acc_out
);

  // ---------------------------------------------------------------------------
  // Stage 1 (FF): weight register + INT8×INT8 multiply + input alignment
  // Critical path: 8-bit signed multiplier.
  // data_in and acc_in are registered here so they arrive at stage 2
  // in the same cycle as product_s1.
  // ---------------------------------------------------------------------------
  logic [DW-1:0]          weight_reg;
  logic signed [DW*2-1:0] product_s1;  // 16-bit signed INT8×INT8 result
  logic [DW-1:0]          data_s1;     // data_in delayed 1 cycle
  logic [AW-1:0]          acc_s1;      // acc_in delayed 1 cycle

  always_ff @(posedge clk) begin
    if (rst) begin
      weight_reg <= '0;
      product_s1 <= '0;
      data_s1    <= '0;
      acc_s1     <= '0;
      weight_out <= '0;
    end else begin
      if (load_weight) begin
        weight_reg <= weight_in;
        weight_out <= weight_in;  // ripple to next PE only during load
      end
      product_s1 <= $signed(weight_reg) * $signed(data_in);
      data_s1    <= data_in;
      acc_s1     <= acc_in;
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 2 (FF): accumulate + register compute outputs
  // Critical path: 32-bit adder.
  // data_out and acc_out are driven by flip-flops, eliminating combinational
  // ripple chains across rows and columns.
  // ---------------------------------------------------------------------------
  always_ff @(posedge clk) begin
    if (rst) begin
      data_out <= '0;
      acc_out  <= '0;
    end else begin
      data_out <= data_s1;
      acc_out  <= acc_s1 + {{(AW - DW*2){product_s1[DW*2-1]}}, product_s1};
    end
  end

endmodule : PE

`endif  // PE_SV
