module chip_nexus(
    input clk_p_i, input clk_n_i, input rst_ni,
    output logic io_halted
);
    assign io_halted = 1'b1;
endmodule
