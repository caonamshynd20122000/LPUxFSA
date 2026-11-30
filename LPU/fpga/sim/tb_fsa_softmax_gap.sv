`timescale 1ns / 1ps
//
// tb_fsa_softmax_gap.sv -- shows what the generated FSA32X32Int8 hardware does (and does not do) for attention.
//
// DUTs: Accumulator (32 x Int32AccUnit) and Int8MacUnit from hdl/verilog/fsa/.  Nothing here depends on a number format
// that the INT8 design has not defined yet: a softmax needs
//   (A) exp(x) >= 0 and non-decreasing in x            -> checked on the exp stages (EXP_S1 then EXP_S2),
//   (B) an INT32 -> INT8 conversion that keeps order   -> checked on Int8MacUnit.out_elemType (truncation fails it),
//   (C) reciprocal(x) decreasing in x                  -> checked on the RECIPROCAL command.
// Run with fpga/scripts/run_fsa_softmax_gap_test.sh.  Result on the current INT8 design: all three FAIL.  It should PASS once
// exp2 / reciprocal / conversion are implemented.  (Not run against the FP16 design: its port widths differ.)
module tb_fsa_softmax_gap;
  logic clock = 1'b0;
  logic reset = 1'b1;
  always #5 clock = ~clock;

  logic        ctrl_valid = 1'b0;
  logic [2:0]  ctrl_cmd   = 3'd0;
  logic signed [31:0] sa_in   [32];
  logic signed [31:0] sram_in [32];
  wire  signed [31:0] sram_out[32];

  // AccumulatorCmd: EXP_S1=0 EXP_S2=1 ACC_SA=2 ACC=3 SET_SCALE=4 RECIPROCAL=5 ACC_SA_DIRECT=6
  localparam [2:0] EXP_S1 = 3'd0, EXP_S2 = 3'd1, ACC = 3'd3, SET_SCALE = 3'd4, RECIPROCAL = 3'd5;

  Accumulator dut (
    .clock(clock),
    .reset(reset),
    .io_ctrl_in_valid(ctrl_valid),
    .io_ctrl_in_bits_cmd(ctrl_cmd),
    .io_sa_in_0(sa_in[0]),
    .io_sa_in_1(sa_in[1]),
    .io_sa_in_2(sa_in[2]),
    .io_sa_in_3(sa_in[3]),
    .io_sa_in_4(sa_in[4]),
    .io_sa_in_5(sa_in[5]),
    .io_sa_in_6(sa_in[6]),
    .io_sa_in_7(sa_in[7]),
    .io_sa_in_8(sa_in[8]),
    .io_sa_in_9(sa_in[9]),
    .io_sa_in_10(sa_in[10]),
    .io_sa_in_11(sa_in[11]),
    .io_sa_in_12(sa_in[12]),
    .io_sa_in_13(sa_in[13]),
    .io_sa_in_14(sa_in[14]),
    .io_sa_in_15(sa_in[15]),
    .io_sa_in_16(sa_in[16]),
    .io_sa_in_17(sa_in[17]),
    .io_sa_in_18(sa_in[18]),
    .io_sa_in_19(sa_in[19]),
    .io_sa_in_20(sa_in[20]),
    .io_sa_in_21(sa_in[21]),
    .io_sa_in_22(sa_in[22]),
    .io_sa_in_23(sa_in[23]),
    .io_sa_in_24(sa_in[24]),
    .io_sa_in_25(sa_in[25]),
    .io_sa_in_26(sa_in[26]),
    .io_sa_in_27(sa_in[27]),
    .io_sa_in_28(sa_in[28]),
    .io_sa_in_29(sa_in[29]),
    .io_sa_in_30(sa_in[30]),
    .io_sa_in_31(sa_in[31]),
    .io_sram_in_0(sram_in[0]),
    .io_sram_in_1(sram_in[1]),
    .io_sram_in_2(sram_in[2]),
    .io_sram_in_3(sram_in[3]),
    .io_sram_in_4(sram_in[4]),
    .io_sram_in_5(sram_in[5]),
    .io_sram_in_6(sram_in[6]),
    .io_sram_in_7(sram_in[7]),
    .io_sram_in_8(sram_in[8]),
    .io_sram_in_9(sram_in[9]),
    .io_sram_in_10(sram_in[10]),
    .io_sram_in_11(sram_in[11]),
    .io_sram_in_12(sram_in[12]),
    .io_sram_in_13(sram_in[13]),
    .io_sram_in_14(sram_in[14]),
    .io_sram_in_15(sram_in[15]),
    .io_sram_in_16(sram_in[16]),
    .io_sram_in_17(sram_in[17]),
    .io_sram_in_18(sram_in[18]),
    .io_sram_in_19(sram_in[19]),
    .io_sram_in_20(sram_in[20]),
    .io_sram_in_21(sram_in[21]),
    .io_sram_in_22(sram_in[22]),
    .io_sram_in_23(sram_in[23]),
    .io_sram_in_24(sram_in[24]),
    .io_sram_in_25(sram_in[25]),
    .io_sram_in_26(sram_in[26]),
    .io_sram_in_27(sram_in[27]),
    .io_sram_in_28(sram_in[28]),
    .io_sram_in_29(sram_in[29]),
    .io_sram_in_30(sram_in[30]),
    .io_sram_in_31(sram_in[31]),
    .io_sram_out_0(sram_out[0]),
    .io_sram_out_1(sram_out[1]),
    .io_sram_out_2(sram_out[2]),
    .io_sram_out_3(sram_out[3]),
    .io_sram_out_4(sram_out[4]),
    .io_sram_out_5(sram_out[5]),
    .io_sram_out_6(sram_out[6]),
    .io_sram_out_7(sram_out[7]),
    .io_sram_out_8(sram_out[8]),
    .io_sram_out_9(sram_out[9]),
    .io_sram_out_10(sram_out[10]),
    .io_sram_out_11(sram_out[11]),
    .io_sram_out_12(sram_out[12]),
    .io_sram_out_13(sram_out[13]),
    .io_sram_out_14(sram_out[14]),
    .io_sram_out_15(sram_out[15]),
    .io_sram_out_16(sram_out[16]),
    .io_sram_out_17(sram_out[17]),
    .io_sram_out_18(sram_out[18]),
    .io_sram_out_19(sram_out[19]),
    .io_sram_out_20(sram_out[20]),
    .io_sram_out_21(sram_out[21]),
    .io_sram_out_22(sram_out[22]),
    .io_sram_out_23(sram_out[23]),
    .io_sram_out_24(sram_out[24]),
    .io_sram_out_25(sram_out[25]),
    .io_sram_out_26(sram_out[26]),
    .io_sram_out_27(sram_out[27]),
    .io_sram_out_28(sram_out[28]),
    .io_sram_out_29(sram_out[29]),
    .io_sram_out_30(sram_out[30]),
    .io_sram_out_31(sram_out[31])
  );

  // Int8MacUnit: out_elemType is what the PE stores back as the 8-bit element
  logic signed [7:0]  mac_a = 8'sd0, mac_b = 8'sd0;
  logic signed [31:0] mac_c = 32'sd0;
  wire  signed [31:0] mac_acc;
  wire  signed [7:0]  mac_elem;
  Int8MacUnit mac (.io_in_a(mac_a), .io_in_b(mac_b), .io_in_c(mac_c), .io_out_accType(mac_acc), .io_out_elemType(mac_elem));

  task automatic drive(input bit valid, input [2:0] cmd, input signed [31:0] sa, input signed [31:0] sr);
    @(negedge clock);
    ctrl_valid = valid; ctrl_cmd = cmd;
    for (int i = 0; i < 32; i++) begin sa_in[i] = sa; sram_in[i] = sr; end
  endtask

  // read the scale register through the ACC command: out = scale * sram_in(=1) + 0
  task automatic read_scale(output signed [31:0] y);
    drive(1'b0, ACC, 32'sd0, 32'sd1);
    #1 y = sram_out[0];
  endtask

  int fails;
  initial begin
    for (int i = 0; i < 32; i++) begin sa_in[i] = 0; sram_in[i] = 0; end
    repeat (3) @(negedge clock);
    reset = 1'b0;

    // ---------------- (A) exp stages ----------------
    $display("(A) exp stages: EXP_S1 (scale <- x * log2e/sqrt(dk)) then EXP_S2 (scale <- pow2(scale)); sram_in = 1 (neutral)");
    begin
      logic signed [31:0] y [-8:8];
      bit neg, nonmono;
      neg = 0; nonmono = 0;
      for (int x = -8; x <= 8; x++) begin
        logic signed [31:0] r;
        drive(1'b1, EXP_S1, x, 32'sd0);
        drive(1'b1, EXP_S2, x, 32'sd1);
        read_scale(r);
        y[x] = r;
        $display("    x=%0d  ->  stored value %0d", x, r);
        if (r < 0) neg = 1;
        if (x > -8 && y[x] < y[x-1]) nonmono = 1;
      end
      if (neg || nonmono || !(y[8] > y[-8])) begin
        fails++;
        $display("(A) FAIL: exp(x) must be >= 0 and non-decreasing (negative values: %0d, decreasing step: %0d, y(8)>y(-8): %0d)", neg, nonmono, (y[8] > y[-8]));
        $display("    observed y(x) == x: the EXP_S2 stage is a plain multiply-add (Int32AccUnit has no EXP2 mode)");
      end else $display("(A) PASS");
    end

    // ---------------- (B) INT32 -> INT8 conversion ----------------
    $display("(B) Int8MacUnit: out_elemType vs out_accType (conversion must keep order)");
    begin
      int vals [10];
      logic signed [7:0] e [10];
      bit broke;
      broke = 0;
      vals = '{-300, -128, -1, 0, 100, 127, 128, 200, 300, 1000};
      for (int i = 0; i < 10; i++) begin
        mac_c = vals[i]; #1;
        e[i] = mac_elem;
        $display("    acc=%0d  ->  elem=%0d", mac_acc, mac_elem);
        if (i > 0 && e[i] < e[i-1]) broke = 1;
      end
      if (broke) begin
        fails++;
        $display("(B) FAIL: a larger INT32 score becomes a smaller INT8 element (low 8 bits are kept, no saturation or scaling)");
      end else $display("(B) PASS");
    end

    // ---------------- (C) reciprocal ----------------
    $display("(C) RECIPROCAL: SET_SCALE(v) then RECIPROCAL; result must decrease as v grows");
    begin
      logic signed [31:0] r2, r8;
      // v = 2
      drive(1'b1, SET_SCALE, 32'sd0, 32'sd2);
      drive(1'b1, RECIPROCAL, 32'sd0, 32'sd1);
      drive(1'b1, ACC, 32'sd0, 32'sd1);        // the update lands when reciprocal_out_valid is high
      drive(1'b1, ACC, 32'sd0, 32'sd1);
      read_scale(r2);
      // v = 8
      drive(1'b1, SET_SCALE, 32'sd0, 32'sd8);
      drive(1'b1, RECIPROCAL, 32'sd0, 32'sd1);
      drive(1'b1, ACC, 32'sd0, 32'sd1);
      drive(1'b1, ACC, 32'sd0, 32'sd1);
      read_scale(r8);
      $display("    v=2 -> %0d    v=8 -> %0d", r2, r8);
      if (!(r8 < r2)) begin
        fails++;
        $display("(C) FAIL: reciprocal(8) is not smaller than reciprocal(2); the INT8 design has no divider");
      end else $display("(C) PASS");
    end

    $display("RESULT %s (%0d of 3 properties failed)", fails == 0 ? "PASS" : "FAIL", fails);
    $finish;
  end
endmodule
