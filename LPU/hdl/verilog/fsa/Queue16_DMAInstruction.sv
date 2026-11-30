// Queue16_DMAInstruction.sv — WP1 (v107_wp1)
// Drop-in 16-entry replacement for Queue2_DMAInstruction in AXI4FSA.sv.
// Preserves the exact 37-port interface, 102-bit payload packing, and Chisel
// Queue(entries = 16, pipe = true) combinational ready semantics while using
// Xilinx distributed RAM (LUTRAM) for 0-cycle read latency and 0 BRAM cost.

`timescale 1ns/1ps

module Queue16_DMAInstruction (
  input         clock,
  input         reset,
  output        io_enq_ready,
  input         io_enq_valid,
  input  [6:0]  io_enq_bits_mem__pad_addr_msb,
  input  [31:0] io_enq_bits_mem_addr,
  input  [14:0] io_enq_bits_mem_stride2,
  input  [9:0]  io_enq_bits_mem_size,
  input  [11:0] io_enq_bits_sram__pad_addr_msb,
  input  [7:0]  io_enq_bits_sram_addr,
  input  [4:0]  io_enq_bits_sram_stride,
  input         io_enq_bits_sram_isAccum,
  input  [5:0]  io_enq_bits_sram_mem_stride1,
  input  [2:0]  io_enq_bits_header_instType,
  input  [4:0]  io_enq_bits_header_semId,
  input         io_enq_bits_header_acquireValid,
  input  [2:0]  io_enq_bits_header_acquireSemValue,
  input         io_enq_bits_header_releaseValid,
  input  [2:0]  io_enq_bits_header_releaseSemValue,
  input  [3:0]  io_enq_bits_header_func,
  input  [8:0]  io_enq_bits_header_repeat,
  input  [2:0]  io_enq_bits_header__pad,
  input         io_deq_ready,
  output        io_deq_valid,
  output [31:0] io_deq_bits_mem_addr,
  output [14:0] io_deq_bits_mem_stride2,
  output [9:0]  io_deq_bits_mem_size,
  output [7:0]  io_deq_bits_sram_addr,
  output [4:0]  io_deq_bits_sram_stride,
  output [5:0]  io_deq_bits_sram_mem_stride1,
  output [4:0]  io_deq_bits_header_semId,
  output        io_deq_bits_header_acquireValid,
  output [2:0]  io_deq_bits_header_acquireSemValue,
  output        io_deq_bits_header_releaseValid,
  output [2:0]  io_deq_bits_header_releaseSemValue,
  output [3:0]  io_deq_bits_header_func,
  output [8:0]  io_deq_bits_header_repeat
);

  // Tie off unused Chisel-dropped padding inputs cleanly for lint cleanliness
  wire _unused_ok = &{1'b0,
    io_enq_bits_mem__pad_addr_msb,
    io_enq_bits_sram__pad_addr_msb,
    io_enq_bits_sram_isAccum,
    io_enq_bits_header_instType,
    io_enq_bits_header__pad
  };

  // 16 x 102-bit circular buffer in Distributed RAM (LUTRAM)
  (* ram_style = "distributed" *) reg [101:0] ram [0:15];

  reg [3:0] enq_ptr;
  reg [3:0] deq_ptr;
  reg       maybe_full;

  wire ptr_match  = (enq_ptr == deq_ptr);
  wire empty      = ptr_match & ~maybe_full;
  wire full       = ptr_match &  maybe_full;

  // pipe = true: allow simultaneous enqueue when full if dequeue fires in same cycle
  wire enq_ready_int = io_deq_ready | ~full;
  wire do_enq        = enq_ready_int & io_enq_valid;
  wire do_deq        = io_deq_ready & ~empty;

  wire [101:0] enq_data = {
    io_enq_bits_header_repeat,          // [101:93]  9b
    io_enq_bits_header_func,            // [ 92:89]  4b
    io_enq_bits_header_releaseSemValue, // [ 88:86]  3b
    io_enq_bits_header_releaseValid,    // [ 85]     1b
    io_enq_bits_header_acquireSemValue, // [ 84:82]  3b
    io_enq_bits_header_acquireValid,    // [ 81]     1b
    io_enq_bits_header_semId,           // [ 80:76]  5b
    io_enq_bits_sram_mem_stride1,       // [ 75:70]  6b
    io_enq_bits_sram_stride,            // [ 69:65]  5b
    io_enq_bits_sram_addr,              // [ 64:57]  8b
    io_enq_bits_mem_size,               // [ 56:47] 10b
    io_enq_bits_mem_stride2,            // [ 46:32] 15b
    io_enq_bits_mem_addr                // [ 31: 0] 32b
  };

  always @(posedge clock) begin
    if (reset) begin
      enq_ptr    <= 4'd0;
      deq_ptr    <= 4'd0;
      maybe_full <= 1'b0;
    end else begin
      if (do_enq) begin
        ram[enq_ptr] <= enq_data;
        enq_ptr      <= enq_ptr + 4'd1;
      end
      if (do_deq) begin
        deq_ptr <= deq_ptr + 4'd1;
      end
      if (do_enq != do_deq) begin
        maybe_full <= do_enq;
      end
    end
  end

  wire [101:0] deq_data = ram[deq_ptr];

  assign io_enq_ready                       = enq_ready_int;
  assign io_deq_valid                       = ~empty;
  assign io_deq_bits_mem_addr               = deq_data[31:0];
  assign io_deq_bits_mem_stride2            = deq_data[46:32];
  assign io_deq_bits_mem_size               = deq_data[56:47];
  assign io_deq_bits_sram_addr              = deq_data[64:57];
  assign io_deq_bits_sram_stride            = deq_data[69:65];
  assign io_deq_bits_sram_mem_stride1       = deq_data[75:70];
  assign io_deq_bits_header_semId           = deq_data[80:76];
  assign io_deq_bits_header_acquireValid    = deq_data[81];
  assign io_deq_bits_header_acquireSemValue = deq_data[84:82];
  assign io_deq_bits_header_releaseValid    = deq_data[85];
  assign io_deq_bits_header_releaseSemValue = deq_data[88:86];
  assign io_deq_bits_header_func            = deq_data[92:89];
  assign io_deq_bits_header_repeat          = deq_data[101:93];

endmodule
