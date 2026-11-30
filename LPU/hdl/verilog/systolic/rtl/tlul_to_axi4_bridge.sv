// Module: TlulToAxi4Bridge
// Description:
//   TLUL-to-AXI4 bridge with burst aggregation (M1).
//   Buffers consecutive TLUL writes and emits a single AXI4 INCR burst.
//   Posted-write D-ACK keeps CPU pipeline full during AXI burst.
//   Flush on: buffer full, address gap, read arrival, 1-cycle idle timeout.
//
// Parameters:
//   AXI_DATA_W — AXI data width (must equal TLUL TL_DW, default 32)
//   AXI_ADDR_W — AXI address width (must equal TLUL TL_AW, default 32)
//   AXI_ID_W   — AXI ID width; lower AXI_ID_W bits of TLUL source used
//   TL_AIW     — TLUL source ID width (top_pkg::TL_AIW = 8)
//   TL_SZW     — TLUL size field width (top_pkg::TL_SZW = 2)
//   TL_DBW     — TLUL byte-enable width = AXI_DATA_W/8 (default 4)
//   BURST_DEPTH - Max number of beats in a single AXI burst (default 256)

`ifndef TLUL_TO_AXI4_BRIDGE_SV
`define TLUL_TO_AXI4_BRIDGE_SV

/* verilator lint_off DECLFILENAME */
module TlulToAxi4Bridge #(
  parameter int AXI_DATA_W  = 32,
  parameter int AXI_ADDR_W  = 32,
  parameter int AXI_ID_W    = 4,
  parameter int TL_AIW      = 8,
  parameter int TL_SZW      = 2,
  parameter int TL_DBW      = 4,
  parameter int BURST_DEPTH = 256
) (
  input  logic                    clk_i,
  input  logic                    rst_ni,    // active-low synchronous reset

  // -------------------------------------------------------------------------
  // TLUL A channel  (crossbar → bridge, i.e. host→device direction)
  // -------------------------------------------------------------------------
  input  logic                    tl_a_valid,
  output logic                    tl_a_ready,
  input  logic [2:0]              tl_a_opcode,   // PutFull=0, PutPartial=1, Get=4
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic [2:0]              tl_a_param,    // always 0 for TLUL-UL; unused
  /* verilator lint_on UNUSEDSIGNAL */
  input  logic [TL_SZW-1:0]      tl_a_size,
  input  logic [TL_AIW-1:0]      tl_a_source,
  input  logic [AXI_ADDR_W-1:0]  tl_a_address,
  input  logic [TL_DBW-1:0]      tl_a_mask,
  input  logic [AXI_DATA_W-1:0]  tl_a_data,

  // -------------------------------------------------------------------------
  // TLUL D channel  (bridge → crossbar, i.e. device→host direction)
  // -------------------------------------------------------------------------
  output logic                    tl_d_valid,
  input  logic                    tl_d_ready,
  output logic [2:0]              tl_d_opcode,   // AccessAck=0, AccessAckData=1
  output logic [TL_SZW-1:0]      tl_d_size,
  output logic [TL_AIW-1:0]      tl_d_source,
  output logic [AXI_DATA_W-1:0]  tl_d_data,
  output logic                    tl_d_error,

  // -------------------------------------------------------------------------
  // AXI4 master interface (drives AXISystolicWrapper s_axi_* slave ports)
  // -------------------------------------------------------------------------
  // Write address channel
  output logic                    m_axi_awvalid,
  input  logic                    m_axi_awready,
  output logic [AXI_ADDR_W-1:0]  m_axi_awaddr,
  output logic [AXI_ID_W-1:0]    m_axi_awid,
  output logic [7:0]              m_axi_awlen,
  output logic [2:0]              m_axi_awsize,
  output logic [1:0]              m_axi_awburst,

  // Write data channel
  output logic                    m_axi_wvalid,
  input  logic                    m_axi_wready,
  output logic [AXI_DATA_W-1:0]  m_axi_wdata,
  output logic [TL_DBW-1:0]      m_axi_wstrb,
  output logic                    m_axi_wlast,

  // Write response channel
  input  logic                    m_axi_bvalid,
  output logic                    m_axi_bready,
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic [AXI_ID_W-1:0]    m_axi_bid,
  input  logic [1:0]              m_axi_bresp,
  /* verilator lint_on UNUSEDSIGNAL */

  // Read address channel
  output logic                    m_axi_arvalid,
  input  logic                    m_axi_arready,
  output logic [AXI_ADDR_W-1:0]  m_axi_araddr,
  output logic [AXI_ID_W-1:0]    m_axi_arid,
  output logic [7:0]              m_axi_arlen,
  output logic [2:0]              m_axi_arsize,
  output logic [1:0]              m_axi_arburst,

  // Read data channel
  input  logic                    m_axi_rvalid,
  output logic                    m_axi_rready,
  input  logic [AXI_DATA_W-1:0]  m_axi_rdata,
  /* verilator lint_off UNUSEDSIGNAL */
  input  logic [AXI_ID_W-1:0]    m_axi_rid,
  input  logic                    m_axi_rlast,
  input  logic [1:0]              m_axi_rresp
  /* verilator lint_on UNUSEDSIGNAL */
);

  // TLUL opcode constants
  localparam logic [2:0] TL_OP_PUT_FULL    = 3'h0;
  localparam logic [2:0] TL_OP_PUT_PARTIAL = 3'h1;
  localparam logic [2:0] TL_OP_GET         = 3'h4;

  localparam logic [2:0] TL_D_ACCESS_ACK      = 3'h0;
  localparam logic [2:0] TL_D_ACCESS_ACK_DATA = 3'h1;

  // FSM States
  typedef enum logic [2:0] {
    S_IDLE      = 3'd0,
    S_D_ACK     = 3'd1,
    S_BURST_AW  = 3'd2,
    S_BURST_W   = 3'd3,
    S_WR_RESP   = 3'd4,
    S_RD_ADDR   = 3'd5,
    S_RD_DATA   = 3'd6,
    S_RD_ACK    = 3'd7
  } state_e;

  state_e state_q, state_d;

  // Write buffer
  logic [AXI_DATA_W-1:0] wbuf_data [0:BURST_DEPTH-1];
  logic [TL_DBW-1:0]     wbuf_strb [0:BURST_DEPTH-1];

  // Registers
  localparam int BufCntW = $clog2(BURST_DEPTH+1);
  localparam int BeatW   = $clog2(BURST_DEPTH);
  localparam int TimerW  = 8; // 255 cycles -> 8 bits
  logic [BufCntW-1:0]    buf_cnt_q, buf_cnt_d;
  logic [BeatW-1:0]      beat_q,    beat_d;
  logic [TimerW-1:0]     timer_q,   timer_d;
  logic [AXI_ADDR_W-1:0] awaddr_q,  awaddr_d;
  logic [AXI_ADDR_W-1:0] last_addr_q, last_addr_d;
  logic [TL_AIW-1:0]     wr_src_q, wr_src_d;
  logic [TL_SZW-1:0]     wr_size_q, wr_size_d;
  logic [AXI_ADDR_W-1:0] rd_addr_q, rd_addr_d;
  logic [TL_AIW-1:0]     rd_src_q, rd_src_d;
  logic [TL_SZW-1:0]     rd_size_q, rd_size_d;
  logic [AXI_DATA_W-1:0] rdata_q, rdata_d;

  // Buffer write control
  logic wbuf_en;

  always_ff @(posedge clk_i) begin
    if (!rst_ni) begin
      state_q     <= S_IDLE;
      buf_cnt_q   <= '0;
      beat_q      <= '0;
      timer_q     <= '0;
      awaddr_q    <= '0;
      last_addr_q <= '0;
      wr_src_q    <= '0;
      wr_size_q   <= '0;
      rd_addr_q   <= '0;
      rd_src_q    <= '0;
      rd_size_q   <= '0;
      rdata_q     <= '0;
    end else begin
      state_q     <= state_d;
      buf_cnt_q   <= buf_cnt_d;
      beat_q      <= beat_d;
      timer_q     <= timer_d;
      awaddr_q    <= awaddr_d;
      last_addr_q <= last_addr_d;
      wr_src_q    <= wr_src_d;
      wr_size_q   <= wr_size_d;
      rd_addr_q   <= rd_addr_d;
      rd_src_q    <= rd_src_d;
      rd_size_q   <= rd_size_d;
      rdata_q     <= rdata_d;
    end
  end

  // Write buffer array update
  always_ff @(posedge clk_i) begin
    if (wbuf_en) begin
      wbuf_data[beat_d] <= tl_a_data;
      wbuf_strb[beat_d] <= tl_a_mask;
    end
  end

  always_comb begin
    logic is_write_op;
    logic is_consec;
    logic flush;

    // Default assignments for outputs
    tl_a_ready  = 1'b0;
    tl_d_valid  = 1'b0;
    tl_d_opcode = TL_D_ACCESS_ACK;
    tl_d_size   = (state_q == S_RD_ACK) ? rd_size_q : wr_size_q;
    tl_d_source = (state_q == S_RD_ACK) ? rd_src_q  : wr_src_q;
    tl_d_data   = rdata_q;
    tl_d_error  = 1'b0;

    m_axi_awvalid = 1'b0;
    m_axi_awaddr  = awaddr_q;
    m_axi_awid    = AXI_ID_W'(wr_src_q);
    m_axi_awlen   = 8'(buf_cnt_q - BufCntW'(1));
    m_axi_awsize  = {1'b0, wr_size_q};
    m_axi_awburst = 2'b01;

    m_axi_wvalid  = 1'b0;
    m_axi_wdata   = wbuf_data[beat_q];
    m_axi_wstrb   = wbuf_strb[beat_q];
    m_axi_wlast   = (beat_q == BeatW'(buf_cnt_q - BufCntW'(1)));

    m_axi_bready  = 1'b0;

    m_axi_arvalid = 1'b0;
    m_axi_araddr  = rd_addr_q;
    m_axi_arid    = AXI_ID_W'(rd_src_q);
    m_axi_arlen   = 8'h00;
    m_axi_arsize  = {1'b0, rd_size_q};
    m_axi_arburst = 2'b01;

    m_axi_rready  = 1'b0;

    // State machine internal signals
    state_d     = state_q;
    buf_cnt_d   = buf_cnt_q;
    beat_d      = beat_q;
    timer_d     = timer_q;
    awaddr_d    = awaddr_q;
    last_addr_d = last_addr_q;
    wr_src_d    = wr_src_q;
    wr_size_d   = wr_size_q;
    rd_addr_d   = rd_addr_q;
    rd_src_d    = rd_src_q;
    rd_size_d   = rd_size_q;
    rdata_d     = rdata_q;
    wbuf_en     = 1'b0;
    flush       = 1'b0;

    // Determine operation type and consecutiveness for flush logic
    is_write_op = (tl_a_opcode == TL_OP_PUT_FULL || tl_a_opcode == TL_OP_PUT_PARTIAL);
    is_consec   = (tl_a_address == (last_addr_q + AXI_ADDR_W'(4)));

    unique case (state_q)
      S_IDLE: begin
        if (buf_cnt_q > 0) begin
          // Calculate flush condition
          flush = !tl_a_valid                             // Flush if idle for 1 cycle
               || (tl_a_valid && !is_write_op)            // Flush if new transaction is not a write
               || (tl_a_valid && is_write_op && !is_consec) // Flush if new write is not consecutive
               || (buf_cnt_q == BufCntW'(BURST_DEPTH));   // Flush if buffer is full

          if (flush) begin
            tl_a_ready = 1'b0;
            beat_d     = '0;
            state_d    = S_BURST_AW;
          end else begin
            tl_a_ready = 1'b1; // Ready to accept new TLUL writes
            if (tl_a_valid && is_write_op) begin
              wbuf_en     = 1'b1;
              beat_d      = BeatW'(buf_cnt_q);
              buf_cnt_d   = buf_cnt_q + BufCntW'(1);
              timer_d     = '0; // Reset idle timer
              last_addr_d = tl_a_address;
              wr_src_d    = tl_a_source;
              wr_size_d   = tl_a_size;
              state_d     = S_D_ACK;
            end else begin
              timer_d = timer_q + TimerW'(1); // Increment idle timer
            end
          end
        end else begin // buf_cnt_q == 0
          tl_a_ready = 1'b1; // Ready to accept new TLUL writes
          timer_d    = '0;
          if (tl_a_valid) begin
            if (is_write_op) begin
              wbuf_en     = 1'b1;
              beat_d      = '0;
              buf_cnt_d   = BufCntW'(1);
              awaddr_d    = tl_a_address; // Capture base address of burst
              last_addr_d = tl_a_address;
              wr_src_d    = tl_a_source;
              wr_size_d   = tl_a_size;
              state_d     = S_D_ACK;
            end else if (tl_a_opcode == TL_OP_GET) begin
              rd_addr_d   = tl_a_address;
              rd_src_d    = tl_a_source;
              rd_size_d   = tl_a_size;
              state_d     = S_RD_ADDR;
            end
          end
        end
      end

      S_D_ACK: begin
        tl_d_valid  = 1'b1;
        tl_d_opcode = TL_D_ACCESS_ACK;
        if (tl_d_ready) begin
          state_d = S_IDLE;
        end
      end

      S_BURST_AW: begin
        m_axi_awvalid = 1'b1;
        if (m_axi_awready) begin
          state_d = S_BURST_W;
        end
      end

      S_BURST_W: begin
        m_axi_wvalid = 1'b1;
        if (m_axi_wready) begin
          if (m_axi_wlast) begin
            buf_cnt_d = '0;
            beat_d    = '0;
            state_d   = S_WR_RESP;
          end else begin
            beat_d    = beat_q + BeatW'(1);
          end
        end
      end

      S_WR_RESP: begin
        m_axi_bready = 1'b1;
        if (m_axi_bvalid) begin
          state_d = S_IDLE;
        end
      end

      S_RD_ADDR: begin
        m_axi_arvalid = 1'b1;
        if (m_axi_arready) begin
          state_d = S_RD_DATA;
        end
      end

      S_RD_DATA: begin
        m_axi_rready = 1'b1;
        if (m_axi_rvalid) begin
          rdata_d = m_axi_rdata;
          state_d = S_RD_ACK;
        end
      end

      S_RD_ACK: begin
        tl_d_valid  = 1'b1;
        tl_d_opcode = TL_D_ACCESS_ACK_DATA;
        if (tl_d_ready) begin
          state_d = S_IDLE;
        end
      end

      default: state_d = S_IDLE;
    endcase
  end

endmodule : TlulToAxi4Bridge

`endif  // TLUL_TO_AXI4_BRIDGE_SV
