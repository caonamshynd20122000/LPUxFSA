// Module: WeightSramFetcher — Phase A Sauria-style on-chip weight SRAM
// Description:
//   64 KB on-chip weight tile SRAM with two interfaces:
//     1. AXI4 burst-write port: DMA (or CPU) fills weight tiles at any time,
//        independent of the systolic compute FSM (no awready gate on
//        the compute state — weight SRAM writes are always accepted).
//     2. Registered streaming read port: during ST_LOAD_WEIGHTS, the
//        SystolicController one-hot asserts load_weight_row[i]; this module
//        captures row i of the currently selected tile on weight_row_data for
//        use by the array on the following cycle.
//        Replaces the weight_buf register-file mux in AXISystolicWrapper.
//
// SRAM layout (byte offset from BASE_ADDR):
//   [15:10]  tile index      (0..NUM_TILES-1 = 0..63)
//   [9:5]    row within tile (0..N-1 = 0..31)
//   [4:0]    column byte     (0..N-1 = 0..31)
//
//   Tile size: N × N × DW/8 = 32 × 32 × 1 = 1 KB per tile.
//   Total SRAM: NUM_TILES × 1 KB = 64 KB.
//
// SW usage (one K-strip per N-tile in the tiling loop):
//   1. DMA entire K-strip (tiles_k consecutive tiles) to BASE_ADDR.
//      K-strip for tj occupies BASE_ADDR + 0 .. BASE_ADDR + tiles_k*1024-1.
//   2. Before each K-tile: write tile_idx CSR (SYSTOLIC_WEIGHT_TILE 0x30000008)
//      with the tile index tk.  WeightSramFetcher streams sram[tk][row].
//   3. Assert CTRL.start — systolic LOAD phase reads the selected tile.
//
// AXI4 interface (write-only):
//   32-bit data, 32-bit address, 4-bit ID, INCR bursts.
//   Reset: rst is SYNCHRONOUS active-high.
//          SRAM contents are NOT reset on rst (matches FPGA BRAM behaviour and
//          mirrors the design decision for weight_buf in AXISystolicWrapper).
//
// Synthesis note:
//   Declared as a plain logic array with synchronous write and registered read.
//   The one-cycle read latency is absorbed by AXISystolicWrapper delaying the
//   array's load_weight_row.  SystolicController already has a final LOAD settle
//   cycle, so this does not change the 132-cycle tile schedule.

`ifndef WEIGHT_SRAM_FETCHER_SV
`define WEIGHT_SRAM_FETCHER_SV

`include "systolic_pkg.sv"

/* verilator lint_off DECLFILENAME */
module WeightSramFetcher
  import systolic_pkg::*;
#(
  parameter int N          = ARRAY_SIZE,              // 32
  parameter int DW         = DATA_WIDTH,              // 8
  parameter int NUM_TILES  = WEIGHT_SRAM_NUM_TILES,   // 64
  parameter int AXI_ADDR_W = 32,
  parameter int AXI_DATA_W = 32,
  parameter int AXI_ID_W   = 4,
  parameter int AXI_STRB_W = AXI_DATA_W / 8,         // 4
  parameter logic [AXI_ADDR_W-1:0] BASE_ADDR = WEIGHT_SRAM_BASE  // 32'h3100_0000
) (
  input  logic clk,
  input  logic rst,

  // -------------------------------------------------------------------------
  // AXI4 Write Slave — DMA/CPU fills weight tiles (no compute-FSM gate)
  // -------------------------------------------------------------------------
  input  logic                     s_axi_awvalid,
  output logic                     s_axi_awready,
  input  logic [AXI_ADDR_W-1:0]   s_axi_awaddr,
  input  logic [AXI_ID_W-1:0]     s_axi_awid,
  input  logic [7:0]              s_axi_awlen,
  input  logic [2:0]              s_axi_awsize,
  input  logic [1:0]              s_axi_awburst,

  input  logic                     s_axi_wvalid,
  output logic                     s_axi_wready,
  input  logic [AXI_DATA_W-1:0]   s_axi_wdata,
  input  logic [AXI_STRB_W-1:0]  s_axi_wstrb,
  input  logic                     s_axi_wlast,

  output logic                     s_axi_bvalid,
  input  logic                     s_axi_bready,
  output logic [AXI_ID_W-1:0]     s_axi_bid,
  output logic [1:0]              s_axi_bresp,

  // -------------------------------------------------------------------------
  // Streaming Interface — driven by AXISystolicWrapper during ST_LOAD_WEIGHTS
  // -------------------------------------------------------------------------
  // tile_idx: 16-bit CSR written by SW before each K-tile compute start.
  //   Selects which 1 KB tile is streamed to the systolic array.
  //   Upper bits [15:TILE_IDX_W] are carried for forward-compatibility but unused.
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic [15:0]             tile_idx,
  /* verilator lint_on UNUSEDSIGNAL */

  // load_weight_row[i]=1 when SystolicController is loading row i into PE
  // weight_regs (guaranteed one-hot; asserted for exactly one row per cycle
  // during ST_LOAD_WEIGHTS).
  input  logic [N-1:0]           load_weight_row,

  // Streaming output: registered row read of sram[tile_idx * N + i][*].
  output logic [DW-1:0]          weight_row_data [N],

  // -------------------------------------------------------------------------
  // R6: wide 256-bit write port — driven by weight_stream_engine to fill a full
  // row (all N columns) per cycle at ~GB/s, bypassing the 32-bit AXI write path.
  // Shares each column BRAM's single write port (muxed with the AXI write;
  // streamer has priority while ws_stream_we — they don't overlap in the flow).
  // ws_stream_addr is a byte offset into WEIGHT_SRAM; row = addr[SRAM bits].
  // -------------------------------------------------------------------------
  input  logic                    ws_stream_we,
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic [AXI_ADDR_W-1:0]   ws_stream_addr,     // byte offset; only [15:5] (row) used
  /* verilator lint_on UNUSEDSIGNAL */
  input  logic [N*DW-1:0]         ws_stream_wdata     // 256-bit = one full row
);

  // =========================================================================
  // SRAM geometry
  // =========================================================================
  localparam int SRAM_DEPTH  = NUM_TILES * N;           // 2048 rows  (N=32, tiles=64)
  localparam int SRAM_ADDR_W = $clog2(SRAM_DEPTH);     // 11 bits for 0..2047
  localparam int TILE_IDX_W  = $clog2(NUM_TILES);       // 6 bits  for 0..63
  localparam int ROW_IDX_W   = $clog2(N);               // 5 bits  for 0..31 (N must be power-of-2)

  // Expected AXI transfer size for a 32-bit (4-byte) data bus: 2^2 = 4 bytes → size = 2
  localparam logic [2:0] AXI_EXPECTED_SIZE = 3'(AXI_STRB_W >> 1);  // 3'b010

  // =========================================================================
  // Weight SRAM — N separate 1D column BRAMs (RAMB18 per column on FPGA)
  //
  // col_rdata[g] captures gen_col[g].data[rd_addr] when a load row is active.
  // rd_addr is computed outside the generate block from load_weight_row/tile_idx.
  // The output holds its most recent loaded row through the controller's LOAD
  // settle cycle so the delayed array load enable can consume row N-1.
  //
  // w_fire / woffset are forward-referenced from the write-path section below.
  // =========================================================================
  logic [DW-1:0]          col_rdata [0:N-1];   // per-column BRAM read outputs
  logic [SRAM_ADDR_W-1:0] rd_addr;              // read address (combinational)
  logic                   rd_active;

  genvar g_col;
  generate
    for (g_col = 0; g_col < N; g_col++) begin : gen_col
      (* ram_style = "block" *) logic [DW-1:0] data [0:SRAM_DEPTH-1];

      always_ff @(posedge clk) begin
        if (ws_stream_we) begin
          // R6 wide write: byte g_col of the 256-bit row -> column g_col
          // (same byte->column mapping as the AXI path's {woffset[4:2],b}=col).
          data[SRAM_ADDR_W'(ws_stream_addr[15:5])] <= ws_stream_wdata[g_col*DW +: DW];
        end else if (w_fire) begin
          for (int b = 0; b < AXI_STRB_W; b++) begin
            if (s_axi_wstrb[b] &&
                ({woffset[4:2], 2'(b)} == ROW_IDX_W'(g_col))) begin
              data[SRAM_ADDR_W'(woffset[15:5])] <= s_axi_wdata[b*8 +: 8];
            end
          end
        end
      end

      always_ff @(posedge clk) begin
        if (rst) begin
          col_rdata[g_col] <= '0;
        end else if (rd_active) begin
          col_rdata[g_col] <= data[rd_addr];
        end
      end
    end
  endgenerate

  // =========================================================================
  // AXI Write Channel — decoupled AW/W design (matches AXISystolicWrapper)
  //
  // awready: NO compute-FSM gate.  DMA may prefetch tiles at any time,
  // including while the systolic array is in LOAD/COMPUTE/DRAIN.
  // States: W_IDLE → W_DATA → W_RESP
  // =========================================================================
  typedef enum logic [1:0] {
    W_IDLE = 2'b00,
    W_DATA = 2'b01,
    W_RESP = 2'b10
  } wstate_e;

  logic                   aw_buf_valid_q;
  logic [AXI_ADDR_W-1:0]  aw_buf_addr_q;
  logic [AXI_ID_W-1:0]    aw_buf_id_q;
  logic [7:0]              aw_buf_len_q;
  logic [2:0]              aw_buf_size_q;
  logic                    aw_buf_bad_burst_q;  // 1 = non-INCR burst (unsupported)
  logic                    aw_buf_bad_size_q;   // 1 = wrong transfer size

  wstate_e               wstate_q, wstate_d;
  logic [AXI_ADDR_W-1:0] waddr_q, waddr_d;
  logic [7:0]             wlen_q,  wlen_d;

  // awready: accept AW whenever the buffer is empty and no BRESP is pending.
  assign s_axi_awready = !aw_buf_valid_q && (wstate_q != W_RESP);

  // AW buffer acceptance (independent of W FSM)
  always_ff @(posedge clk) begin
    if (rst) begin
      aw_buf_valid_q     <= 1'b0;
      aw_buf_addr_q      <= '0;
      aw_buf_id_q        <= '0;
      aw_buf_len_q       <= '0;
      aw_buf_size_q      <= '0;
      aw_buf_bad_burst_q <= 1'b0;
      aw_buf_bad_size_q  <= 1'b0;
    end else begin
      if (s_axi_awvalid && s_axi_awready) begin
        aw_buf_valid_q     <= 1'b1;
        aw_buf_addr_q      <= s_axi_awaddr;
        aw_buf_id_q        <= s_axi_awid;
        aw_buf_len_q       <= s_axi_awlen;
        aw_buf_size_q      <= s_axi_awsize;
        aw_buf_bad_burst_q <= (s_axi_awburst != 2'b01);
        aw_buf_bad_size_q  <= (s_axi_awsize != AXI_EXPECTED_SIZE);
      end else if (wstate_q == W_RESP && s_axi_bvalid && s_axi_bready) begin
        aw_buf_valid_q <= 1'b0;
      end
    end
  end

  // W FSM sequential
  always_ff @(posedge clk) begin
    if (rst) begin
      wstate_q <= W_IDLE;
      waddr_q  <= '0;
      wlen_q   <= '0;
    end else begin
      wstate_q <= wstate_d;
      waddr_q  <= waddr_d;
      wlen_q   <= wlen_d;
    end
  end

  // W FSM combinational
  always_comb begin
    wstate_d = wstate_q;
    waddr_d  = waddr_q;
    wlen_d   = wlen_q;

    s_axi_wready = 1'b0;
    s_axi_bvalid = 1'b0;
    s_axi_bid    = aw_buf_id_q;
    s_axi_bresp  = 2'b00;

    unique case (wstate_q)
      W_IDLE: begin
        if (aw_buf_valid_q) begin
          waddr_d  = aw_buf_addr_q;
          wlen_d   = aw_buf_len_q;
          wstate_d = W_DATA;
        end
      end

      W_DATA: begin
        s_axi_wready = 1'b1;
        if (s_axi_wvalid) begin
          if (s_axi_wlast || wlen_q == 8'h00) begin
            wstate_d = W_RESP;
          end else begin
            wlen_d  = wlen_q - 1'b1;
            waddr_d = waddr_q + (AXI_ADDR_W'(1) << aw_buf_size_q);
          end
        end
      end

      W_RESP: begin
        s_axi_bvalid = 1'b1;
        s_axi_bresp  = (aw_buf_bad_burst_q || aw_buf_bad_size_q) ? 2'b10 : 2'b00;
        if (s_axi_bready) begin
          wstate_d = W_IDLE;
        end
      end

      default: wstate_d = W_IDLE;
    endcase
  end

  // =========================================================================
  // SRAM write path
  //
  // Address decode (byte offset from BASE_ADDR):
  //   woffset[15:10] = tile index          (0..NUM_TILES-1 = 0..63)
  //   woffset[9:5]   = row within tile     (0..N-1 = 0..31)
  //   woffset[4:2]   = word within row     (0..N/4-1 = 0..7)
  //   byte lane b    : col = {woffset[4:2], 2'(b)} = word*4 + byte_lane
  //
  // SRAM row address = woffset[15:5] = {tile[5:0], row_in_tile[4:0]}.
  // Since N=32=2^5: tile*N = {tile, 5'b0}, so the concatenation is exact.
  // =========================================================================
  logic                   w_fire;
  // woffset: bits [15:5] address row; [4:2] address word-in-row.
  // Bits [31:16] and [1:0] are architecturally unused (64 KB window, 4-byte aligned).
  /* verilator lint_off UNUSEDSIGNAL */
  logic [AXI_ADDR_W-1:0]  woffset;
  /* verilator lint_on UNUSEDSIGNAL */

  assign w_fire  = (wstate_q == W_DATA) && s_axi_wvalid;
  assign woffset = waddr_q - BASE_ADDR;


  // =========================================================================
  // Registered read path
  //
  // rd_addr: one-hot mux of {tile_idx, row_i} driven by load_weight_row.
  // col_rdata[j] is always driven from gen_col[j].data[rd_addr] (see generate).
  // weight_row_data holds the registered row data for the delayed array load.
  // =========================================================================
  assign rd_active = |load_weight_row;

  always_comb begin
    rd_addr = '0;
    for (int i = 0; i < N; i++) begin
      if (load_weight_row[i])
        rd_addr = SRAM_ADDR_W'({tile_idx[TILE_IDX_W-1:0], ROW_IDX_W'(i)});
    end
  end

  assign weight_row_data = col_rdata;

endmodule : WeightSramFetcher
/* verilator lint_on DECLFILENAME */

`endif  // WEIGHT_SRAM_FETCHER_SV
