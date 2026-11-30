//Copyright 1986-2022 Xilinx, Inc. All Rights Reserved.
//Copyright 2022-2024 Advanced Micro Devices, Inc. All Rights Reserved.
//--------------------------------------------------------------------------------
//Tool Version: Vivado v.2024.2 (lin64) Build 5239630 Fri Nov 08 22:34:34 MST 2024
//Date        : Fri May  1 07:01:35 2026
//Host        : lpu-dev running 64-bit Debian GNU/Linux 12 (bookworm)
//Command     : generate_target zynq_ps_subsystem_wrapper.bd
//Design      : zynq_ps_subsystem_wrapper
//Purpose     : IP block netlist
//--------------------------------------------------------------------------------
`timescale 1 ps / 1 ps

module zynq_ps_subsystem_wrapper
   (fclk_clk0,
    pl_resetn0);
  output fclk_clk0;
  output pl_resetn0;

  wire fclk_clk0;
  wire pl_resetn0;

  zynq_ps_subsystem zynq_ps_subsystem_i
       (.fclk_clk0(fclk_clk0),
        .pl_resetn0(pl_resetn0));
endmodule
