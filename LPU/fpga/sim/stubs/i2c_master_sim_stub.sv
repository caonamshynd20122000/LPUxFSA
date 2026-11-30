// Simulation stub: the staged i2c_master is not xsim-compatible (use-before-declaration)
// and is irrelevant to the FSA memory-path test.
module i2c_master
  import i2c_master_pkg::*;
  import tlul_pkg::*;
  import lpu_tlul_pkg_32::*;
#(parameter int FifoDepth = 4) (
    input clk_i, input rst_ni,
    input lpu_tlul_pkg_32::tl_h2d_t tl_i,
    output lpu_tlul_pkg_32::tl_d2h_t tl_o,
    input scl_i, output logic scl_o, scl_en_o,
    input sda_i, output logic sda_o, sda_en_o,
    output logic intr_o, input logic intg_error_i);
  always_comb begin
    tl_o = '0; tl_o.a_ready = 1'b1;
    scl_o = 1'b1; scl_en_o = 1'b0; sda_o = 1'b1; sda_en_o = 1'b0; intr_o = 1'b0;
  end
endmodule
