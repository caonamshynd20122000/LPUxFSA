// weight_stream_engine.sv
//
// R6 — Dedicated DDR4 -> WEIGHT_SRAM streaming engine.
//
// Purpose: copy weights from PL-DDR4 to WEIGHT_SRAM at ~GB/s, bypassing the per-beat
// TL-UL host socket that pins the DmaEngine path to ~22 MB/s (R5 finding: the socket
// serializes ddr4<->weight_sram device switches and writes are single-outstanding).
//
// This block is a NATIVE multi-outstanding 256-bit AXI read master that streams INCR
// bursts from DDR4 (up to K in flight to hide latency) and writes each 256-bit beat
// directly into WEIGHT_SRAM (32 B/cycle).  Programmed by CSR (src/dst/len/start).
//
// v70-safety: single ARID => in-order R (no reorder) ; K <= the SmartConnect/MIG
//   NUM_READ_OUTSTANDING (8) => no fabric back-pressure deadlock ; MIG only.
// FSM style: typedef enum, all drives inside always_comb case, no synth attrs (v80).
//
// CSR/AXI integration (mux onto ddr4_npu_axi, wide WEIGHT_SRAM write port) is R6.2/R6.4;
// this module is standalone + cocotb-validated first (R6.1).

`ifndef WEIGHT_STREAM_ENGINE_SV
`define WEIGHT_STREAM_ENGINE_SV

module weight_stream_engine #(
    parameter int AXI_ADDR_W = 32,
    parameter int AXI_DATA_W = 256,         // 256-bit ddr4_smc data path (32 B/beat)
    parameter int AXI_ID_W   = 4,
    parameter int BURST_BEATS = 16,         // 256-bit beats per AXI INCR burst -> 512 B
    parameter int MAX_OUTSTANDING = 4       // K bursts in flight (<= MIG NUM_READ_OUTSTANDING=8)
) (
    input  logic                      clk,
    input  logic                      rst,            // synchronous active-high

    // ── CSR / control ────────────────────────────────────────────────────────
    input  logic [AXI_ADDR_W-1:0]     cfg_src_addr,   // DDR4 byte address (burst-aligned)
    input  logic [31:0]               cfg_dst_addr,   // WEIGHT_SRAM byte offset (32 B-aligned)
    input  logic [31:0]               cfg_len_bytes,  // multiple of BURST_BEATS*32
    input  logic                      cfg_start,      // 1-cycle pulse: latch cfg + go
    output logic                      busy,           // high while streaming
    output logic                      done,           // high when last beat written (until next start)
    output logic                      err,            // sticky: any R response error

    // ── AXI4 read master (to ddr4_smc) ───────────────────────────────────────
    output logic [AXI_ID_W-1:0]       m_axi_arid,
    output logic [AXI_ADDR_W-1:0]     m_axi_araddr,
    output logic [7:0]                m_axi_arlen,
    output logic [2:0]                m_axi_arsize,
    output logic [1:0]                m_axi_arburst,
    output logic                      m_axi_arvalid,
    input  logic                      m_axi_arready,
    input  logic [AXI_DATA_W-1:0]     m_axi_rdata,
    input  logic [1:0]                m_axi_rresp,
    input  logic                      m_axi_rlast,
    input  logic                      m_axi_rvalid,
    output logic                      m_axi_rready,

    // ── WEIGHT_SRAM wide write port (to weight_sram_fetcher BRAM) ─────────────
    output logic                      ws_we,          // 1-cycle write strobe
    output logic [31:0]               ws_waddr,       // byte address of the 256-bit word
    output logic [AXI_DATA_W-1:0]     ws_wdata
);

  localparam int BURST_BYTES = BURST_BEATS * (AXI_DATA_W/8);   // 512 for 16x256-bit
  localparam logic [7:0] BURST_ARLEN = 8'(BURST_BEATS - 1);
  // arsize = log2(bytes/beat) = log2(32) = 5 for a 256-bit beat
  localparam logic [2:0] BURST_ARSIZE = 3'(($clog2(AXI_DATA_W/8)));
  localparam int OUTW = $clog2(MAX_OUTSTANDING + 1);

  typedef enum logic [1:0] { S_IDLE, S_STREAM, S_DONE } state_e;
  state_e state_q, state_d;

  logic [AXI_ADDR_W-1:0] src_q;            // burst base = cfg_src_addr
  logic [31:0]           dst_q;            // WEIGHT_SRAM base byte offset
  logic [31:0]           len_q;            // total bytes to move
  logic [31:0]           issued_q;         // bytes whose AR has been accepted
  logic [31:0]           written_q;        // bytes written to WEIGHT_SRAM
  logic [OUTW-1:0]       bursts_q;         // read bursts in flight (AR accepted, rlast pending)
  logic                  err_q;

  // Can issue another AR: streaming, more to issue, and under the outstanding cap.
  wire can_issue = (state_q == S_STREAM) &&
                   (issued_q < len_q) &&
                   (bursts_q < MAX_OUTSTANDING[OUTW-1:0]);
  wire ar_fire   = m_axi_arvalid && m_axi_arready;
  wire r_fire    = m_axi_rvalid  && m_axi_rready;

  // ── Combinational outputs / next-state (all drives here, v80 style) ─────────
  always_comb begin
    state_d       = state_q;
    m_axi_arvalid = 1'b0;
    m_axi_araddr  = '0;
    m_axi_rready  = 1'b0;
    ws_we         = 1'b0;
    ws_waddr      = '0;
    ws_wdata      = m_axi_rdata;

    unique case (state_q)
      S_IDLE: begin
        if (cfg_start && (cfg_len_bytes != 32'd0)) begin
          state_d = S_STREAM;
        end
      end

      S_STREAM: begin
        // Issue read bursts up to the outstanding cap.
        m_axi_arvalid = can_issue;
        m_axi_araddr  = src_q + issued_q;
        // Always ready to accept R beats — the WEIGHT_SRAM write port takes one
        // 256-bit word per cycle, matching the R beat rate (no back-pressure).
        m_axi_rready  = 1'b1;
        if (r_fire) begin
          ws_we    = 1'b1;
          ws_waddr = dst_q + written_q;     // byte address of this 256-bit word
        end
        // Completion: last byte written.
        if (r_fire && ((written_q + (AXI_DATA_W/8)) == len_q)) begin
          state_d = S_DONE;
        end
      end

      S_DONE: begin
        state_d = S_IDLE;
      end

      default: state_d = S_IDLE;
    endcase
  end

  assign m_axi_arid    = '0;                 // single ARID -> in-order R, no reorder
  assign m_axi_arlen   = BURST_ARLEN;
  assign m_axi_arsize  = BURST_ARSIZE;
  assign m_axi_arburst = 2'b01;              // INCR
  assign busy          = (state_q == S_STREAM);
  assign done          = (state_q == S_DONE);
  assign err           = err_q;

  // ── Sequential state ────────────────────────────────────────────────────────
  always_ff @(posedge clk) begin
    if (rst) begin
      state_q   <= S_IDLE;
      src_q     <= '0;
      dst_q     <= '0;
      len_q     <= '0;
      issued_q  <= '0;
      written_q <= '0;
      bursts_q  <= '0;
      err_q     <= 1'b0;
    end else begin
      state_q <= state_d;

      // Latch config on start.
      if (state_q == S_IDLE && cfg_start && (cfg_len_bytes != 32'd0)) begin
        src_q     <= cfg_src_addr;
        dst_q     <= cfg_dst_addr;
        len_q     <= cfg_len_bytes;
        issued_q  <= '0;
        written_q <= '0;
        bursts_q  <= '0;
        err_q     <= 1'b0;
      end

      // AR accepted: advance issue pointer; one more burst in flight.
      // R last beat: one fewer burst in flight.  Both can occur same cycle.
      if (state_q == S_STREAM) begin
        if (ar_fire) issued_q <= issued_q + BURST_BYTES[31:0];
        if (r_fire) begin
          written_q <= written_q + (AXI_DATA_W/8);
          err_q     <= err_q | (m_axi_rresp != 2'b00);
        end
        bursts_q <= bursts_q
                    + (ar_fire ? OUTW'(1) : OUTW'(0))
                    - ((r_fire && m_axi_rlast) ? OUTW'(1) : OUTW'(0));
      end
    end
  end

endmodule

`endif  // WEIGHT_STREAM_ENGINE_SV
