// SRAM model with fully synchronous read for BRAM inference on Xilinx UltraScale+
// 128-bit fixed-width interface matching the Chisel SRAM128 BlackBox
// (hdl/chisel/src/lpu/Interfaces.scala SRAM128 / SramBlock desiredName="Sram")
module Sram
    #(parameter int NUM_ENTRIES = 1024,
      // GLOBAL_BASE_ADDR is unused internally but required: LPUChiselSubsystemHighmem.sv
      // passes it as a named override (e.g. .GLOBAL_BASE_ADDR(0)) and Vivado will error if absent.
      parameter int GLOBAL_BASE_ADDR = 0)
    (input          clock,
     input          enable,
     input          write,
     input  [$clog2(NUM_ENTRIES) - 1 : 0] addr,
     input  [127:0] wdata,
     input  [15:0]  wmask,
     output logic [127:0] rdata,
     output logic         rvalid);

  (* ram_style = "block" *) logic [127:0] mem[NUM_ENTRIES - 1 : 0];

  always_ff @(posedge clock) begin
    if (enable & write) begin
      for (int i = 0; i < 16; i++) begin
        if (wmask[i]) begin
          mem[addr][i * 8 +: 8] <= wdata[i * 8 +: 8];
        end
      end
    end
  end

  always_ff @(posedge clock) begin
    rvalid <= enable & ~write;
    if (enable & ~write) begin
      rdata <= mem[addr];
    end
  end

endmodule
