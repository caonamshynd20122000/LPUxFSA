// tlul128_to_axi4_32bit_bridge.sv
//
// Hand-verified 128-bit TLUL → 32-bit AXI4 bridge that replaces the chisel
// TlulWidthBridge for the four systolic external slaves (systolic CTRL,
// weight_sram, ifmap_sram, output_sram).
//
// v70: written to bypass a chisel WidthBridge response-routing bug confirmed
// by xsdb PS read timeout (doc/FINDINGS_DMA_RESPONSE_ROUTING_BUG.md). The
// chisel WidthBridge dropped/zeroed read responses for sub-128-bit slaves
// despite the AXI side returning correct data. v69 simplified the bridge to
// single-outstanding but the bug persisted, ruling out per-source-id state.
//
// Strategy: single-outstanding state machine.
//   - Wide read (size=4):  issue 4 sequential AXI4 ARs at addr+0,+4,+8,+12;
//                          aggregate 4 R responses into 128-bit lane.
//   - Narrow read (size=2): issue 1 AXI4 AR at addr; place response data in
//                           slot derived from address[3:2] of the 128-bit lane.
//   - Wide write (size=4): issue 4 sequential AXI4 AW+W at addr+0,+4,+8,+12;
//                          one TLUL AccessAck after 4 B responses.
//   - Narrow write (size=2): issue 1 AXI4 AW+W at addr with appropriate strobe.
//
// All TLUL response data is placed into the correct slot of the 128-bit lane
// based on either the address LSBs (narrow) or beat index (wide). Other
// slots are 0. The DMA's host source ID is preserved exactly on response.

module tlul128_to_axi4_32bit_bridge #(
    parameter int AXI_DATA_W  = 32,
    parameter int AXI_ADDR_W  = 32,
    parameter int AXI_ID_W    = 4,
    parameter int TL_AIW      = 10,
    parameter int TL_SZW      = 4,
    parameter int TL_DBW      = 16    // host mask is 16 bits (for 128-bit data)
) (
    input  logic clk_i,
    input  logic rst_ni,   // active-low reset

    // 128-bit TLUL slave (from chisel xbar's external_devices port)
    input  logic                  tl_a_valid,
    output logic                  tl_a_ready,
    input  logic [2:0]            tl_a_opcode,
    input  logic [2:0]            tl_a_param,
    input  logic [TL_SZW-1:0]     tl_a_size,
    input  logic [TL_AIW-1:0]     tl_a_source,
    input  logic [AXI_ADDR_W-1:0] tl_a_address,
    input  logic [TL_DBW-1:0]     tl_a_mask,
    input  logic [127:0]          tl_a_data,
    output logic                  tl_d_valid,
    input  logic                  tl_d_ready,
    output logic [2:0]            tl_d_opcode,
    output logic [2:0]            tl_d_param,
    output logic [TL_SZW-1:0]     tl_d_size,
    output logic [TL_AIW-1:0]     tl_d_source,
    output logic                  tl_d_sink,
    output logic [127:0]          tl_d_data,
    output logic                  tl_d_error,

    // 32-bit AXI4 master (to existing TlulToAxi4Bridge-style slave)
    output logic [AXI_ID_W-1:0]   m_axi_awid,
    output logic [AXI_ADDR_W-1:0] m_axi_awaddr,
    output logic [7:0]            m_axi_awlen,
    output logic [2:0]            m_axi_awsize,
    output logic [1:0]            m_axi_awburst,
    output logic                  m_axi_awvalid,
    input  logic                  m_axi_awready,

    output logic [AXI_DATA_W-1:0] m_axi_wdata,
    output logic [(AXI_DATA_W/8)-1:0] m_axi_wstrb,
    output logic                  m_axi_wlast,
    output logic                  m_axi_wvalid,
    input  logic                  m_axi_wready,

    input  logic [AXI_ID_W-1:0]   m_axi_bid,
    input  logic [1:0]            m_axi_bresp,
    input  logic                  m_axi_bvalid,
    output logic                  m_axi_bready,

    output logic [AXI_ID_W-1:0]   m_axi_arid,
    output logic [AXI_ADDR_W-1:0] m_axi_araddr,
    output logic [7:0]            m_axi_arlen,
    output logic [2:0]            m_axi_arsize,
    output logic [1:0]            m_axi_arburst,
    output logic                  m_axi_arvalid,
    input  logic                  m_axi_arready,

    input  logic [AXI_ID_W-1:0]   m_axi_rid,
    input  logic [AXI_DATA_W-1:0] m_axi_rdata,
    input  logic [1:0]            m_axi_rresp,
    input  logic                  m_axi_rlast,
    input  logic                  m_axi_rvalid,
    output logic                  m_axi_rready
);

  // TLUL opcodes (must match opentitan tlul_pkg)
  localparam logic [2:0] TLUL_OP_GET           = 3'h4;
  localparam logic [2:0] TLUL_OP_PUT_FULL      = 3'h0;
  localparam logic [2:0] TLUL_OP_PUT_PARTIAL   = 3'h1;
  localparam logic [2:0] TLUL_OP_ACCESS_ACK    = 3'h0;
  localparam logic [2:0] TLUL_OP_ACCESS_ACKDATA = 3'h1;

  // State machine
  typedef enum logic [3:0] {
    S_IDLE       = 4'h0,
    S_RD_AR      = 4'h1,  // issue AR for current beat
    S_RD_R       = 4'h2,  // wait for R
    S_WR_AW      = 4'h3,  // issue AW for current beat
    S_WR_W       = 4'h4,  // issue W for current beat
    S_WR_B       = 4'h5,  // wait for B
    S_TL_D       = 4'h6   // issue TLUL D-channel response
  } state_e;

  state_e state_q, state_d;

  // Saved transaction info
  logic [2:0]            saved_opcode;
  logic [TL_SZW-1:0]     saved_size;
  logic [TL_AIW-1:0]     saved_source;
  logic [AXI_ADDR_W-1:0] saved_address;
  logic [TL_DBW-1:0]     saved_mask;
  logic [127:0]          saved_wdata;
  logic                  saved_is_write;
  logic                  saved_is_wide;   // size > 2 → 4 beats; else 1 beat
  logic [1:0]            beat_idx;        // 0..3 for wide; address[3:2] for narrow
  logic [1:0]            beats_total;     // 3 for wide, 0 for narrow (= 4 beats / 1 beat)
  logic [127:0]          rdata_q;
  logic                  error_q;

  // Combinational: is_wide if TLUL size > 2 (size=2 means 4 bytes, size=4 means 16 bytes)
  wire host_is_wide = (tl_a_size > 3'h2);
  wire host_is_write = (tl_a_opcode == TLUL_OP_PUT_FULL) || (tl_a_opcode == TLUL_OP_PUT_PARTIAL);

  // For narrow xfer, beat_idx derived from address[3:2]
  wire [1:0] narrow_beat_idx = tl_a_address[3:2];

  // AXI single-beat constants
  assign m_axi_awid    = '0;
  assign m_axi_awlen   = 8'h00;
  assign m_axi_awsize  = 3'h2;       // 4 bytes per beat
  assign m_axi_awburst = 2'b01;      // INCR
  assign m_axi_wlast   = 1'b1;
  assign m_axi_arid    = '0;
  assign m_axi_arlen   = 8'h00;
  assign m_axi_arsize  = 3'h2;       // 4 bytes per beat
  assign m_axi_arburst = 2'b01;      // INCR

  // Generate current beat address (saved base + beat_idx*4 for wide;
  // saved base for narrow since address already has the LSBs)
  wire [AXI_ADDR_W-1:0] beat_addr = saved_is_wide ?
    ((saved_address & ~{{(AXI_ADDR_W-4){1'b0}}, 4'hF}) + {{(AXI_ADDR_W-4){1'b0}}, beat_idx, 2'b00}) :
    saved_address;

  // For writes: extract 32-bit slice for current beat
  wire [31:0] beat_wdata = saved_wdata[beat_idx*32 +: 32];
  wire [3:0]  beat_wstrb = saved_mask[beat_idx*4 +: 4];

  // FSM defaults (overridden per state below)
  always_comb begin
    state_d = state_q;
    tl_a_ready    = 1'b0;
    tl_d_valid    = 1'b0;
    m_axi_awvalid = 1'b0;
    m_axi_awaddr  = '0;
    m_axi_wvalid  = 1'b0;
    m_axi_wdata   = '0;
    m_axi_wstrb   = 4'h0;
    m_axi_bready  = 1'b0;
    m_axi_arvalid = 1'b0;
    m_axi_araddr  = '0;
    m_axi_rready  = 1'b0;

    case (state_q)
      S_IDLE: begin
        tl_a_ready = 1'b1;
        if (tl_a_valid) begin
          if (host_is_write) state_d = S_WR_AW;
          else               state_d = S_RD_AR;
        end
      end

      S_RD_AR: begin
        m_axi_arvalid = 1'b1;
        m_axi_araddr  = beat_addr;
        if (m_axi_arready) begin
          state_d = S_RD_R;
        end
      end

      S_RD_R: begin
        m_axi_rready = 1'b1;
        if (m_axi_rvalid) begin
          // We don't transition until the next clock; data captured in seq always_ff
          if (saved_is_wide && beat_idx != 2'h3) begin
            state_d = S_RD_AR;  // issue next beat
          end else begin
            state_d = S_TL_D;
          end
        end
      end

      S_WR_AW: begin
        m_axi_awvalid = 1'b1;
        m_axi_awaddr  = beat_addr;
        m_axi_wvalid  = 1'b1;
        m_axi_wdata   = beat_wdata;
        m_axi_wstrb   = beat_wstrb;
        if (m_axi_awready && m_axi_wready) begin
          state_d = S_WR_B;
        end else if (m_axi_awready) begin
          state_d = S_WR_W;
        end
      end

      S_WR_W: begin
        m_axi_wvalid = 1'b1;
        m_axi_wdata  = beat_wdata;
        m_axi_wstrb  = beat_wstrb;
        if (m_axi_wready) begin
          state_d = S_WR_B;
        end
      end

      S_WR_B: begin
        m_axi_bready = 1'b1;
        if (m_axi_bvalid) begin
          if (saved_is_wide && beat_idx != 2'h3) begin
            state_d = S_WR_AW;  // issue next beat
          end else begin
            state_d = S_TL_D;
          end
        end
      end

      S_TL_D: begin
        tl_d_valid = 1'b1;
        if (tl_d_ready) begin
          state_d = S_IDLE;
        end
      end

      default: state_d = S_IDLE;
    endcase
  end

  // Sequential state + data accumulation
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q       <= S_IDLE;
      saved_opcode  <= 3'h0;
      saved_size    <= '0;
      saved_source  <= '0;
      saved_address <= '0;
      saved_mask    <= '0;
      saved_wdata   <= '0;
      saved_is_write<= 1'b0;
      saved_is_wide <= 1'b0;
      beat_idx      <= 2'h0;
      beats_total   <= 2'h0;
      rdata_q       <= '0;
      error_q       <= 1'b0;
    end else begin
      state_q <= state_d;

      // Capture transaction info on accepting TLUL A
      if (state_q == S_IDLE && tl_a_valid) begin
        saved_opcode  <= tl_a_opcode;
        saved_size    <= tl_a_size;
        saved_source  <= tl_a_source;
        saved_address <= tl_a_address;
        saved_mask    <= tl_a_mask;
        saved_wdata   <= tl_a_data;
        saved_is_write<= host_is_write;
        saved_is_wide <= host_is_wide;
        beat_idx      <= host_is_wide ? 2'h0 : narrow_beat_idx;
        beats_total   <= host_is_wide ? 2'h3 : 2'h0;
        rdata_q       <= '0;
        error_q       <= 1'b0;
      end

      // On reading an R beat, store into proper slot
      if (state_q == S_RD_R && m_axi_rvalid) begin
        rdata_q[beat_idx*32 +: 32] <= m_axi_rdata;
        error_q <= error_q | (m_axi_rresp != 2'b00);
        if (saved_is_wide && beat_idx != 2'h3) begin
          beat_idx <= beat_idx + 2'h1;
        end
      end

      // On B ack, advance beat for wide writes
      if (state_q == S_WR_B && m_axi_bvalid) begin
        error_q <= error_q | (m_axi_bresp != 2'b00);
        if (saved_is_wide && beat_idx != 2'h3) begin
          beat_idx <= beat_idx + 2'h1;
        end
      end

      // Clear on completing TLUL D
      if (state_q == S_TL_D && tl_d_ready) begin
        beat_idx <= 2'h0;
        error_q  <= 1'b0;
      end
    end
  end

  // TLUL D-channel response
  assign tl_d_opcode = saved_is_write ? TLUL_OP_ACCESS_ACK : TLUL_OP_ACCESS_ACKDATA;
  assign tl_d_param  = 3'h0;
  assign tl_d_size   = saved_size;
  assign tl_d_source = saved_source;
  assign tl_d_sink   = 1'b0;
  assign tl_d_data   = rdata_q;
  assign tl_d_error  = error_q;

endmodule
