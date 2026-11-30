// 32-bit parameterized SRAM for the main SoC SRAM (0x20000000).
// Uses the original fpga/ip/sram/Sram.sv interface before that module was
// repurposed to match the Chisel SRAM128 BlackBox (NUM_ENTRIES / 128-bit ports).
// lpu_soc.sv instantiates this as i_sram with Width=32, Depth=131072.
module SramFpga
    #(parameter int Width = 32,
      parameter int Depth = 1024)
    (input clk_i,
     input rst_i,
     input req_i,
     input we_i,
     input [$clog2(Depth) - 1 : 0] addr_i,
     input [Width - 1 : 0] wdata_i,
     input [Width / 8 - 1 : 0] wmask_i,
     output logic [Width - 1 : 0] rdata_o,
     output logic rvalid_o);

  (* ram_style = "block" *) logic [Width - 1 : 0] mem[Depth - 1 : 0];

  always_ff @(posedge clk_i) begin
    if (req_i & we_i) begin
      for (int i = 0; i < Width / 8; i++) begin
        if (wmask_i[i]) begin
          mem[addr_i][i * 8 +: 8] <= wdata_i[i * 8 +: 8];
        end
      end
    end
  end

  always_ff @(posedge clk_i) begin
    if (rst_i) begin
      rvalid_o <= 1'b0;
      rdata_o  <= '0;
    end else begin
      rvalid_o <= req_i & ~we_i;
      if (req_i & ~we_i) begin
        rdata_o <= mem[addr_i];
      end
    end
  end

  localparam MemInitFile = "";
`include "prim_util_memload.svh"
endmodule
