// tlul128_to_axi4_256bit_bridge.sv
//
// Hand-verified 128-bit TLUL → 256-bit AXI4 bridge for the ddr4 device.
//
// Companion to tlul128_to_axi4_32bit_bridge.sv (used for systolic/ws/if/os
// at 32-bit AXI). This variant targets the BD ddr4_smc SmartConnect's
// 256-bit S00_AXI slave port, which downconverts to 128-bit for HPC0.
//
// Why a new bridge: the chisel-internal TlulWidthBridge + TLUL2Axi path used
// for ddr4 prior to v74 had a response-routing bug — DMA bursts and sustained
// CPU reads from PS DDR4 hung indefinitely (project_v73_dma_ddr4_bug_localized).
// The fix mirrors the v70 systolic precedent: expose ddr4 as a 128-bit external
// TLUL port from the chisel subsystem and convert TLUL → AXI4 outside chisel
// using this single-outstanding hand-verified SV bridge.
//
// Strategy: single-outstanding, single-beat AXI per TLUL transaction.
//   - TLUL max width (TL_DBW=16, 128-bit data) always fits in 1 of 2 lanes
//     of the 256-bit AXI beat.
//   - Lane selected by saved_address[4]: 0 → low 128 bits, 1 → high 128 bits.
//   - awsize/arsize tracks the TLUL transaction size (same encoding: log2 bytes).
//   - awlen=arlen=0 (one beat per AXI transaction).
//   - source ID is preserved exactly on the TLUL D-channel response.
//   - 16-bit TLUL mask is placed into the 32-bit AXI wstrb at the same byte
//     offset as the data, ensuring partial-write correctness.
//
// v76: PARALLEL COUNTER-WINDOW PATH (CRITICAL FIX)
//
// v75 instrumented the bridge with diagnostic counters readable at NPU
// 0xCFFFFF00..0xCFFFFFFF. But the v75 implementation gated CF reads on the
// FSM being in S_IDLE — when the bridge wedges mid-FSM (e.g., S_RD_R
// waiting forever for an R-channel response), CF reads back-pressure too
// and the diagnostic is unreadable.
//
// v76 fixes this: CF reads have a SEPARATE 1-deep response queue (cf_resp_*)
// that's independent of the main FSM. CF reads are accepted in ANY state
// (tl_a_ready = cf_accept || fsm_accept), and CF responses get D-channel
// PRIORITY over the FSM's S_TL_D output. The FSM's S_TL_D → S_IDLE
// transition is gated on `tl_d_ready && !cf_resp_pending_q` so a CF response
// doesn't accidentally ack a pending FSM response.
//
// Side benefit: prevents the DAP wedge that v75 hit, where any xsdb mrd of
// CF window post-DMA-hang back-pressured the entire chisel xbar.
//
// v80: REVERT PARALLEL CF PATH (state_q was killed by continuous-assign style)
//
// v79 isolated the actual bug. Live HW test on v79 bitstream:
//   xsdb> mrd 0x430000000  (NPU 0x30000000 = systolic CTRL via 32bit_bridge)
//     systolic_ctrl[0x30000000] = 0x00000000   ← SUCCESS, no timeout
// So the 32bit_bridge state_q DOES transition correctly under v79's
// one-hot encoding. But the 256bit_bridge state_q reads literal 0 (frozen).
//
// The ONLY structural difference: the 256bit_bridge has v76's "parallel CF
// path" (continuous assigns reading state_q OUTSIDE the always_comb):
//   wire fsm_accept = tl_a_valid && !host_is_cf_read && (state_q == S_IDLE);
//   assign tl_a_ready = cf_accept || fsm_accept;
//   wire fsm_d_valid_w = (state_q == S_TL_D);
//   assign tl_d_valid  = cf_resp_pending_q || fsm_d_valid_w;
//
// This continuous-assign style somehow makes Vivado synthesize state_q with
// its D input tied to constant zero (no clue why exactly — likely a corner
// case in the optimizer when always_comb + always_ff + continuous-assign all
// touch the same register). The 32bit_bridge has all signal drives INSIDE
// the always_comb case, no such issue.
//
// v80 fix: revert to v75-style. All output drives (tl_a_ready, tl_d_valid,
// tl_d_*) handled INSIDE the always_comb case statement. CF handling rolled
// back into the FSM via a S_IDLE shortcut to S_TL_D (gated on S_IDLE only,
// like v75). No parallel response queue, no continuous-assign state_q reads.
//
// Trade-off: CF reads only work when state_q == S_IDLE. If the bridge hangs
// mid-FSM (S_RD_AR waiting for arready, S_RD_R waiting for rvalid), CF reads
// back-pressure. We lose mid-hang counter readout. BUT state_q transitions
// correctly, so the cycles_in_* counters will report TRUE per-state cycle
// distribution — finally giving us a clean Branch 2B/2C/2D diagnosis.
//
// Magic stamp at CF[31] updated to 0xC0FFEE80.
//
// ─── HISTORICAL CONTEXT (kept for audit trail) ────────────────────────────
//
// v79: REVERT TO 32bit_bridge STYLE (FSM_EXTRACTION was NEVER the bug)
//
// v78 HW test definitively ruled out FSM_EXTRACTION. Vivado synth log:
//   [Synth 8-6159] Found Keep on FSM register 'state_q_reg' in module
//   'tlul128_to_axi4_256bit_bridge', re-encoding will not be performed
//
// So Vivado kept binary 0-6 encoding. Yet state_q was STILL frozen at IDLE
// (state_changes_q=86 but cycles_in_rd_ar=0). The combination of
// (* fsm_encoding="none" *) (* dont_touch="true" *) (* keep="true" *) was
// somehow preventing state_q from being clocked correctly.
//
// Meanwhile, tlul128_to_axi4_32bit_bridge.sv (used by v70 systolic, KNOWN
// WORKING) has NO ATTRIBUTES at all on state_q, uses typedef enum, and gets
// one-hot encoding from Vivado. It works fine.
//
// v79 reverts to that exact style: typedef enum + state_e state_q, state_d
// with no attributes. CF mux state_q readout may now return one-hot bits
// (not 0-6 decoded), but other counters (arvalid_edges, m_axi_ar, cycles_*)
// don't depend on that. The actual FSM operation should now be CORRECT.
//
// Magic stamp at CF[31] updated to 0xC0FFEE79 to distinguish from v77/v78.
//
// ─── HISTORICAL CONTEXT (kept for the audit trail) ────────────────────────
//
// v78: FSM_EXTRACTION DEFEAT (didn't work — bug was elsewhere)
//
// v77 HW test gave a DEFINITIVE diagnosis via DTCM-dumped counter table:
// state_changes_q=58 but cycles_in_rd_ar=0 AND arvalid_edges=0 AND
// cycles_in_idle ≈ 100%. The combinational state_d transitions correctly,
// but the registered state_q never reflects them — Vivado FSM_EXTRACTION
// re-encoded state_q despite (* fsm_encoding = "sequential" *) (* keep *).
//
// v78 applies belt-and-braces FSM_EXTRACTION defeats:
//   1. Refactor state_q/state_d from `typedef enum logic [2:0]` to plain
//      `logic [2:0]` with `localparam` constants. Eliminates the enum type
//      which may trigger Vivado's FSM heuristics.
//   2. Stronger attributes: (* fsm_encoding = "none" *) (* dont_touch = "true" *)
//      (* keep = "true" *) on state_q.
//   3. Globally disable FSM_EXTRACTION in synth strategy via
//      `STEPS.SYNTH_DESIGN.ARGS.MORE_OPTIONS "-fsm_extraction off"`
//      (set in build_v78.tcl).
//   4. CF mux: explicit cases for reserved indices 25-30 (v77 showed Vivado
//      mis-optimized the default-case path, returning 0 instead of the
//      DEADBEEF default for some indices, and 0 instead of 0xC0FFEE77 for
//      the magic stamp at [31]).
//
// v77: FSM ENCODING HARDENING + GRANULAR CYCLE COUNTERS (insufficient — see v78)
//
// v76 HW test revealed PHYSICALLY IMPOSSIBLE counter values: tl_a_xact=31
// but m_axi_ar=0 AND state_q=S_IDLE AND saved_address=0. No path in the
// FSM code produces this — `fsm_accept` requires state_q==S_IDLE and MUST
// advance state_d to S_RD_AR. Strongest hypothesis: Vivado's FSM_EXTRACTION
// re-encoded state_q (likely one-hot) such that the synthesized comparison
// `state_q == S_IDLE` doesn't match the actual encoded value at runtime.
//
// v77 fixes the diagnostic gap with three additions:
//   1. (* fsm_encoding="sequential" *) (* keep="true" *) on state_q to
//      force Vivado to preserve the 3-bit binary encoding 0-6.
//   2. Seven per-state cycle counters (cycles_in_*) — each increments every
//      cycle the FSM is in that state. Distinguishes "never entered state X"
//      (counter==0) from "stuck in state X" (counter grows linearly).
//   3. Edge-detection counters:
//      - arvalid_rising_count_q  — counts rising edges of m_axi_arvalid
//        (captures AR ASSERTIONS regardless of handshake; the existing
//        m_axi_ar_count_q only counts completed handshakes).
//      - state_changes_q         — counts cycles where state_d != state_q
//        (confirms the state register is being clocked at all).
//
// CF window expanded to 5-bit index (32 slots, 128 bytes 0xCFFFFF00..7F):
//   indices 0-15: unchanged (v76 layout)
//   indices 16-22: cycles_in_{idle,rd_ar,rd_r,wr_aw,wr_w,wr_b,tl_d}_q
//   index 23: arvalid_rising_count_q
//   index 24: state_changes_q
//   indices 25-30: 0xDEADBEE0..5 (v78 — explicit cases, v77 returned 0)
//   index 31: 0xC0FFEE78 — v78 magic version stamp (v77 was 0xC0FFEE77 and
//             returned 0 due to Vivado case-default optimization)

module tlul128_to_axi4_256bit_bridge #(
    parameter int AXI_DATA_W  = 256,
    parameter int AXI_ADDR_W  = 32,
    parameter int AXI_ID_W    = 4,
    parameter int TL_AIW      = 10,
    parameter int TL_SZW      = 4,
    parameter int TL_DBW      = 16    // host mask is 16 bits (for 128-bit TLUL data)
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

    // 256-bit AXI4 master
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
  localparam logic [2:0] TLUL_OP_GET            = 3'h4;
  localparam logic [2:0] TLUL_OP_PUT_FULL       = 3'h0;
  localparam logic [2:0] TLUL_OP_PUT_PARTIAL    = 3'h1;
  localparam logic [2:0] TLUL_OP_ACCESS_ACK     = 3'h0;
  localparam logic [2:0] TLUL_OP_ACCESS_ACKDATA = 3'h1;

  // Counter-shadow window decode (see header comment for layout)
  localparam logic [31:0] CF_BASE  = 32'hCFFFFF00;
  localparam logic [31:0] CF_LIMIT = 32'hCFFFFFFF;

  // State machine — single-outstanding, one AXI beat per TLUL request.
  // Only handles NON-CF transactions; CF reads bypass the FSM entirely.
  //
  // v79: REVERTED to typedef enum WITH NO ATTRIBUTES, mirroring the working
  // tlul128_to_axi4_32bit_bridge.sv. v78 HW test definitively ruled out
  // FSM_EXTRACTION as the bug (Vivado synth log: "Found Keep on FSM register
  // ... re-encoding will not be performed"). The combination of
  // (* fsm_encoding="none" *) (* dont_touch="true" *) (* keep="true" *)
  // was somehow preventing state_q from being clocked correctly (state_d
  // transitioned but state_q stayed frozen). Letting Vivado pick its
  // preferred encoding (likely one-hot, same as 32bit_bridge) restores
  // normal register semantics.
  //
  // Consequence: cf_mux's state_q[2:0] read may now return non-meaningful
  // bits if encoded one-hot. We accept that — the diagnostic counters
  // (arvalid_edges, m_axi_ar, cycles_in_*) don't depend on state_q's
  // decoded value, and m_axi_arvalid is driven from the case statement
  // which works correctly under whatever encoding Vivado picks.
  typedef enum logic [2:0] {
    S_IDLE  = 3'h0,
    S_RD_AR = 3'h1,  // issue AR
    S_RD_R  = 3'h2,  // wait for R, capture data
    S_WR_AW = 3'h3,  // issue AW
    S_WR_W  = 3'h4,  // issue W
    S_WR_B  = 3'h5,  // wait for B
    S_TL_D  = 3'h6   // issue TLUL D-channel response
  } state_e;

  state_e state_q, state_d;

  // Saved transaction info (FSM path only)
  logic [2:0]            saved_opcode;
  logic [TL_SZW-1:0]     saved_size;
  logic [TL_AIW-1:0]     saved_source;
  logic [AXI_ADDR_W-1:0] saved_address;
  logic [TL_DBW-1:0]     saved_mask;
  logic [127:0]          saved_wdata;
  logic                  saved_is_write;
  logic [127:0]          rdata_q;
  logic                  error_q;

  // v80: CF reads are handled by the FSM (CF accepted in S_IDLE, FSM jumps
  // directly to S_TL_D without doing AXI). saved_is_cf_read marks the current
  // transaction as a CF read so the D-channel returns the snapshotted counter
  // value (in rdata_q) instead of the AXI R-channel data.
  logic               saved_is_cf_read;

  // Diagnostic counters and snapshot registers
  logic [31:0] tl_a_xact_count_q;
  logic [31:0] tl_a_write_count_q;
  logic [31:0] m_axi_ar_count_q;
  logic [31:0] m_axi_r_count_q;
  logic [31:0] m_axi_aw_count_q;
  logic [31:0] m_axi_w_count_q;
  logic [31:0] m_axi_b_count_q;
  logic [31:0] tl_d_xact_count_q;
  logic [31:0] cf_read_count_q;
  logic [1:0]  last_rresp_q;
  logic [1:0]  last_bresp_q;

  // v77 per-state cycle counters (every cycle bridge is in that state)
  logic [31:0] cycles_in_idle_q;
  logic [31:0] cycles_in_rd_ar_q;
  logic [31:0] cycles_in_rd_r_q;
  logic [31:0] cycles_in_wr_aw_q;
  logic [31:0] cycles_in_wr_w_q;
  logic [31:0] cycles_in_wr_b_q;
  logic [31:0] cycles_in_tl_d_q;

  // v77 edge-detection counters
  logic        m_axi_arvalid_prev_q;       // previous-cycle arvalid (for edge)
  logic [31:0] arvalid_rising_count_q;     // rising edges of m_axi_arvalid
  logic [31:0] state_changes_q;            // cycles where state_d != state_q

  // Combinational classifier of incoming TLUL request
  wire host_is_write = (tl_a_opcode == TLUL_OP_PUT_FULL) ||
                       (tl_a_opcode == TLUL_OP_PUT_PARTIAL);

  wire host_is_cf_read = !host_is_write &&
                         (tl_a_address >= CF_BASE) &&
                         (tl_a_address <= CF_LIMIT);

  // CF mux value (combinational) — v77: 5-bit index (32 slots, 128 bytes)
  // Software accesses indices 0-31 at NPU 0xCFFFFF00..0xCFFFFF7C.
  logic [31:0] cf_mux_value;
  wire   [4:0] cf_word_idx = tl_a_address[6:2];
  always_comb begin
    case (cf_word_idx)
      5'd0:  cf_mux_value = tl_a_xact_count_q;
      5'd1:  cf_mux_value = tl_a_write_count_q;
      5'd2:  cf_mux_value = m_axi_ar_count_q;
      5'd3:  cf_mux_value = m_axi_r_count_q;
      5'd4:  cf_mux_value = m_axi_aw_count_q;
      5'd5:  cf_mux_value = m_axi_w_count_q;
      5'd6:  cf_mux_value = m_axi_b_count_q;
      5'd7:  cf_mux_value = tl_d_xact_count_q;
      5'd8:  cf_mux_value = cf_read_count_q;
      5'd9:  cf_mux_value = {29'b0, state_q[2:0]};
      5'd10: cf_mux_value = saved_address;
      5'd11: cf_mux_value = {12'b0, saved_size, saved_mask};
      5'd12: cf_mux_value = {30'b0, last_rresp_q};
      5'd13: cf_mux_value = {30'b0, last_bresp_q};
      5'd14: cf_mux_value = {22'b0, saved_source};
      5'd15: cf_mux_value = {31'b0, saved_is_write};
      // v77 additions
      5'd16: cf_mux_value = cycles_in_idle_q;
      5'd17: cf_mux_value = cycles_in_rd_ar_q;
      5'd18: cf_mux_value = cycles_in_rd_r_q;
      5'd19: cf_mux_value = cycles_in_wr_aw_q;
      5'd20: cf_mux_value = cycles_in_wr_w_q;
      5'd21: cf_mux_value = cycles_in_wr_b_q;
      5'd22: cf_mux_value = cycles_in_tl_d_q;
      5'd23: cf_mux_value = arvalid_rising_count_q;
      5'd24: cf_mux_value = state_changes_q;
      // v78: explicit cases for reserved indices. v77 HW test showed Vivado
      // mis-optimized the case statement — indices 25/26/27/29/30 returned 0
      // instead of the default DEADBEEF, and the magic stamp at [31] returned
      // 0 instead of 0xC0FFEE77. Making each case explicit avoids whatever
      // default-collapse optimization Vivado applied.
      5'd25: cf_mux_value = 32'hDEADBEE0;
      5'd26: cf_mux_value = 32'hDEADBEE1;
      5'd27: cf_mux_value = 32'hDEADBEE2;
      5'd28: cf_mux_value = 32'hDEADBEE3;
      5'd29: cf_mux_value = 32'hDEADBEE4;
      5'd30: cf_mux_value = 32'hDEADBEE5;
      5'd31: cf_mux_value = 32'hC0FFEE80;   // v80 magic stamp
      default: cf_mux_value = 32'hDEADBEEF;
    endcase
  end

  // ── v80: TLUL D-channel outputs (continuous assigns from REGISTERS only,
  //         no state_q references — mirrors 32bit_bridge style) ──────────
  // tl_d_valid is driven inside the always_comb case statement below
  // (S_TL_D state). All these are derived from saved_* registers.
  assign tl_d_opcode = saved_is_write ? TLUL_OP_ACCESS_ACK : TLUL_OP_ACCESS_ACKDATA;
  assign tl_d_param  = 3'h0;
  assign tl_d_size   = saved_size;
  assign tl_d_source = saved_source;
  assign tl_d_sink   = 1'b0;
  // tl_d_data is assigned below (after the R1 prefetch buffer is declared): CF reads
  // return rdata_q (snapshotted counter); non-CF reads return the requested pbuf chunk.
  assign tl_d_error  = error_q;

  // ── AXI constants ──────────────────────────────────────────────────────
  // R1 (burst-prefetch): reads use one INCR burst of BURST_BEATS 256-bit beats
  // cached in pbuf; writes stay single-beat.
  // BURST_BEATS must be a power of two and BURST_BEATS*32 B must be <= 4096; the
  // burst is aligned to its own size, so it never crosses an AXI 4 KB boundary.
  // 16 beats = 512 B/burst: the contiguous fillA K-strip stream then costs ~1 AR
  // per 32 consecutive 16 B DMA reads (vs 1-per-1 single-beat pre-R1 → 32x fewer
  // AR round-trips on the latency-bound read path, §L.2). Depth was reduced from
  // 64 (2 KB): the 64-deep pbuf LUTRAM + 64:1 read mux over-congested the design
  // (v89 WNS -0.699 → first-tile Phase-B DMA hung on board); 16 targets ~v87-like
  // WNS (-0.18, proven functional) while keeping most of the AR-reduction benefit.
  // 128 (4 KB) is the hard ceiling (AXI 4 KB rule). Single-outstanding unchanged
  // (one burst in flight, wait for rlast) → v70 stability preserved.
  localparam int          BURST_BEATS = 16;            // 256-bit beats per read burst (512 B)
  localparam logic [7:0]  BURST_ARLEN = BURST_BEATS-1; // AXI arlen = beats-1
  localparam int          BLK_AW      = $clog2(BURST_BEATS*32); // block byte-offset bits
  localparam int          BEAT_IDX_W  = $clog2(BURST_BEATS);    // R-beat counter width

  assign m_axi_awid    = '0;
  assign m_axi_awlen   = 8'h00;
  assign m_axi_awburst = 2'b01;          // INCR (irrelevant for single beat)
  assign m_axi_wlast   = 1'b1;
  assign m_axi_arid    = '0;
  assign m_axi_arlen   = BURST_ARLEN;    // R1: burst read
  assign m_axi_arburst = 2'b01;

  assign m_axi_awsize  = saved_size[2:0];
  assign m_axi_arsize  = 3'd5;           // R1: 32-byte (256-bit) beats for the burst

  // ── R1 prefetch buffer ──────────────────────────────────────────────────
  // One AXI burst cached as BURST_BEATS × 256-bit beats (one entry per AXI beat,
  // ONE write/cycle so it infers as 1-write/1-read distributed RAM — the older
  // 128-bit×2-chunks layout wrote two entries/cycle, an un-inferable RAM pattern
  // at depth 128). ram_style="distributed" forces LUTRAM (async read), not BRAM.
  // Consecutive DMA reads within the same block are served as hits (no AXI).
  (* ram_style = "distributed" *)
  logic [AXI_DATA_W-1:0] pbuf [0:BURST_BEATS-1];   // 256-bit beats
  logic [31:0]           pbuf_base;   // block-aligned base address of the cached block
  logic                  pbuf_valid;
  logic [BEAT_IDX_W-1:0] rbeat_q;     // burst R-beat counter (0..BURST_BEATS-1)

  // Hit: a non-CF read whose block (addr[31:BLK_AW]) is already cached.
  wire pbuf_hit = pbuf_valid && !host_is_write && !host_is_cf_read &&
                  (tl_a_address[31:BLK_AW] == pbuf_base[31:BLK_AW]);

  // R1: non-CF reads pick the 256-bit beat (addr[BLK_AW-1:5]), then the 128-bit
  // half (addr[4]); CF reads return the snapshotted counter.
  wire [AXI_DATA_W-1:0] pbuf_beat = pbuf[saved_address[BLK_AW-1:5]];
  assign tl_d_data = saved_is_cf_read ? rdata_q :
                     (saved_address[4] ? pbuf_beat[AXI_DATA_W-1:128] : pbuf_beat[127:0]);

  // Lane placement: saved_address[4] selects which 128-bit half of the 256-bit
  // AXI beat to use.
  wire lane_hi = saved_address[4];

  wire [AXI_DATA_W-1:0]   axi_wdata_pos = lane_hi ?
      { saved_wdata, 128'h0 } :
      { 128'h0, saved_wdata };
  wire [(AXI_DATA_W/8)-1:0] axi_wstrb_pos = lane_hi ?
      { saved_mask, 16'h0 } :
      { 16'h0, saved_mask };
  // (R1 removed the single-beat rdata_lane; reads now capture the full 256-bit
  //  burst beats into pbuf and serve the requested chunk in S_TL_D.)

  // ── FSM combinational outputs ─────────────────────────────────────────
  // v80: tl_a_ready and tl_d_valid are driven INSIDE the case statement
  // (mirrors the working 32bit_bridge style). The v76 continuous-assign
  // pattern from outside the always_comb broke state_q in Vivado synth.
  always_comb begin
    state_d       = state_q;
    tl_a_ready    = 1'b0;
    tl_d_valid    = 1'b0;
    m_axi_awvalid = 1'b0;
    m_axi_awaddr  = '0;
    m_axi_wvalid  = 1'b0;
    m_axi_wdata   = '0;
    m_axi_wstrb   = '0;
    m_axi_bready  = 1'b0;
    m_axi_arvalid = 1'b0;
    m_axi_araddr  = '0;
    m_axi_rready  = 1'b0;

    case (state_q)
      S_IDLE: begin
        tl_a_ready = 1'b1;
        if (tl_a_valid) begin
          // CF reads shortcut to S_TL_D — no AXI traffic; rdata_q has
          // already been loaded with cf_mux_value by always_ff capture.
          if (host_is_cf_read)    state_d = S_TL_D;
          else if (host_is_write) state_d = S_WR_AW;
          else if (pbuf_hit)      state_d = S_TL_D;   // R1: hit → serve from pbuf, no AXI
          else                    state_d = S_RD_AR;  // R1: miss → issue burst
        end
      end

      S_RD_AR: begin
        m_axi_arvalid = 1'b1;
        m_axi_araddr  = {saved_address[31:BLK_AW], {BLK_AW{1'b0}}};  // R1: block-aligned burst base
        if (m_axi_arready) begin
          state_d = S_RD_R;
        end
      end

      S_RD_R: begin
        m_axi_rready = 1'b1;
        if (m_axi_rvalid && m_axi_rlast) begin  // R1: hold until the last burst beat
          state_d = S_TL_D;
        end
      end

      S_WR_AW: begin
        m_axi_awvalid = 1'b1;
        m_axi_awaddr  = saved_address;
        if (m_axi_awready) begin
          state_d = S_WR_W;
        end
      end

      S_WR_W: begin
        m_axi_wvalid = 1'b1;
        m_axi_wdata  = axi_wdata_pos;
        m_axi_wstrb  = axi_wstrb_pos;
        if (m_axi_wready) begin
          state_d = S_WR_B;
        end
      end

      S_WR_B: begin
        m_axi_bready = 1'b1;
        if (m_axi_bvalid) begin
          state_d = S_TL_D;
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

  // ── Sequential: state + saved_* + CF queue + counters ──────────────────
  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      state_q            <= S_IDLE;
      saved_opcode       <= 3'h0;
      saved_size         <= '0;
      saved_source       <= '0;
      saved_address      <= '0;
      saved_mask         <= '0;
      saved_wdata        <= '0;
      saved_is_write     <= 1'b0;
      rdata_q            <= '0;
      error_q            <= 1'b0;
      saved_is_cf_read   <= 1'b0;
      pbuf_base          <= '0;       // R1 prefetch buffer
      pbuf_valid         <= 1'b0;
      rbeat_q            <= '0;
      tl_a_xact_count_q  <= '0;
      tl_a_write_count_q <= '0;
      m_axi_ar_count_q   <= '0;
      m_axi_r_count_q    <= '0;
      m_axi_aw_count_q   <= '0;
      m_axi_w_count_q    <= '0;
      m_axi_b_count_q    <= '0;
      tl_d_xact_count_q  <= '0;
      cf_read_count_q    <= '0;
      last_rresp_q       <= 2'b00;
      last_bresp_q       <= 2'b00;
      // v77 reset values
      cycles_in_idle_q       <= '0;
      cycles_in_rd_ar_q      <= '0;
      cycles_in_rd_r_q       <= '0;
      cycles_in_wr_aw_q      <= '0;
      cycles_in_wr_w_q       <= '0;
      cycles_in_wr_b_q       <= '0;
      cycles_in_tl_d_q       <= '0;
      m_axi_arvalid_prev_q   <= 1'b0;
      arvalid_rising_count_q <= '0;
      state_changes_q        <= '0;
    end else begin
      state_q <= state_d;

      // ── v77 per-state cycle counters ───────────────────────────────────
      // Each counts every clock the FSM is in that state. Distinguishes
      // "never entered state" from "stuck in state".
      case (state_q)
        S_IDLE:  cycles_in_idle_q  <= cycles_in_idle_q  + 32'd1;
        S_RD_AR: cycles_in_rd_ar_q <= cycles_in_rd_ar_q + 32'd1;
        S_RD_R:  cycles_in_rd_r_q  <= cycles_in_rd_r_q  + 32'd1;
        S_WR_AW: cycles_in_wr_aw_q <= cycles_in_wr_aw_q + 32'd1;
        S_WR_W:  cycles_in_wr_w_q  <= cycles_in_wr_w_q  + 32'd1;
        S_WR_B:  cycles_in_wr_b_q  <= cycles_in_wr_b_q  + 32'd1;
        S_TL_D:  cycles_in_tl_d_q  <= cycles_in_tl_d_q  + 32'd1;
        default: ;  // illegal state — don't count
      endcase

      // ── v77 arvalid rising-edge detection ──────────────────────────────
      // Records when m_axi_arvalid asserts (independent of arready). Lets us
      // see if arvalid is ever asserted at all (e.g., if FSM never enters
      // S_RD_AR, this stays 0).
      m_axi_arvalid_prev_q <= m_axi_arvalid;
      if (m_axi_arvalid && !m_axi_arvalid_prev_q) begin
        arvalid_rising_count_q <= arvalid_rising_count_q + 32'd1;
      end

      // ── v77 state-change counter ───────────────────────────────────────
      // Cycles where the next state differs from the current. If state_q is
      // frozen (synthesis bug), this stays 0; if cycling normally, it tracks
      // the number of FSM transitions.
      if (state_d != state_q) begin
        state_changes_q <= state_changes_q + 32'd1;
      end

      // ── v80: capture on TLUL A accept (S_IDLE && tl_a_valid) ───────────
      // Handles both CF reads and non-CF reads/writes. For CF reads, we
      // snapshot cf_mux_value into rdata_q (the D-channel response data
      // will return this combinational value when state hits S_TL_D).
      // For non-CF, rdata_q starts cleared and is filled by the R-channel
      // capture below.
      if (state_q == S_IDLE && tl_a_valid) begin
        saved_size       <= tl_a_size;
        saved_source     <= tl_a_source;
        saved_mask       <= tl_a_mask;
        saved_wdata      <= tl_a_data;
        saved_is_cf_read <= host_is_cf_read;
        error_q          <= 1'b0;
        rbeat_q          <= '0;     // R1: reset burst beat counter on accept
        // R1: a write into the currently-cached block invalidates it.
        if (host_is_write && pbuf_valid &&
            (tl_a_address[31:BLK_AW] == pbuf_base[31:BLK_AW])) begin
          pbuf_valid <= 1'b0;
        end

        if (host_is_cf_read) begin
          saved_opcode   <= TLUL_OP_GET;
          saved_is_write <= 1'b0;
          rdata_q        <= {96'b0, cf_mux_value};  // CF data ready immediately
        end else begin
          saved_opcode   <= tl_a_opcode;
          saved_address  <= tl_a_address;
          saved_is_write <= host_is_write;
          rdata_q        <= '0;
        end
      end

      // ── R1 burst capture: store each 256-bit R beat in one pbuf entry (ONE
      //    write/cycle → inferable 1W1R LUTRAM); last beat marks block valid. ──
      if (state_q == S_RD_R && m_axi_rvalid) begin
        pbuf[rbeat_q]         <= m_axi_rdata;            // one 256-bit beat
        rbeat_q               <= rbeat_q + BEAT_IDX_W'(1);
        error_q               <= error_q | (m_axi_rresp != 2'b00);
        last_rresp_q          <= m_axi_rresp;
        if (m_axi_rlast) begin
          pbuf_base  <= {saved_address[31:BLK_AW], {BLK_AW{1'b0}}};
          pbuf_valid <= 1'b1;
        end
      end

      // ── B-channel error capture ────────────────────────────────────────
      if (state_q == S_WR_B && m_axi_bvalid) begin
        error_q      <= error_q | (m_axi_bresp != 2'b00);
        last_bresp_q <= m_axi_bresp;
      end

      // Clear error on TLUL D handshake (transaction complete)
      if (state_q == S_TL_D && tl_d_ready) begin
        error_q <= 1'b0;
      end

      // ── Diagnostic counters ────────────────────────────────────────────
      // tl_a_xact counts every non-CF TLUL A accept; cf_read counts CF accepts.
      // Both happen when state_q == S_IDLE && tl_a_valid (since tl_a_ready
      // is only asserted there).
      if (state_q == S_IDLE && tl_a_valid) begin
        if (host_is_cf_read) begin
          cf_read_count_q <= cf_read_count_q + 32'd1;
        end else begin
          tl_a_xact_count_q <= tl_a_xact_count_q + 32'd1;
          if (host_is_write) begin
            tl_a_write_count_q <= tl_a_write_count_q + 32'd1;
          end
        end
      end

      if (m_axi_arvalid && m_axi_arready) m_axi_ar_count_q <= m_axi_ar_count_q + 32'd1;
      if (m_axi_rvalid  && m_axi_rready ) m_axi_r_count_q  <= m_axi_r_count_q  + 32'd1;
      if (m_axi_awvalid && m_axi_awready) m_axi_aw_count_q <= m_axi_aw_count_q + 32'd1;
      if (m_axi_wvalid  && m_axi_wready ) m_axi_w_count_q  <= m_axi_w_count_q  + 32'd1;
      if (m_axi_bvalid  && m_axi_bready ) m_axi_b_count_q  <= m_axi_b_count_q  + 32'd1;

      // tl_d ack counted for non-CF only (CF reads are diagnostics, not
      // "real" transactions to count for protocol stats).
      if (state_q == S_TL_D && tl_d_ready && !saved_is_cf_read) begin
        tl_d_xact_count_q <= tl_d_xact_count_q + 32'd1;
      end
    end
  end

  // ─── v81: ILA mark_debug instrumentation ───────────────────────────────────
  // Dedicated dbg_* nets mirror critical bridge signals. mark_debug + keep
  // attributes survive synthesis; Vivado picks them up via the post-synth
  // TCL hook in build_v81.tcl to auto-configure an ILA core. Lets us
  // capture FSM transitions and AXI handshakes during the DMA wedge
  // (where v80's CF window goes silent).
  (* mark_debug = "true", keep = "true" *) logic [2:0] dbg_state_q;
  (* mark_debug = "true", keep = "true" *) logic [2:0] dbg_state_d;
  (* mark_debug = "true", keep = "true" *) logic       dbg_m_axi_arvalid;
  (* mark_debug = "true", keep = "true" *) logic       dbg_m_axi_arready;
  (* mark_debug = "true", keep = "true" *) logic       dbg_m_axi_rvalid;
  (* mark_debug = "true", keep = "true" *) logic       dbg_m_axi_rready;
  (* mark_debug = "true", keep = "true" *) logic       dbg_m_axi_rlast;
  (* mark_debug = "true", keep = "true" *) logic       dbg_tl_a_valid;
  (* mark_debug = "true", keep = "true" *) logic       dbg_tl_a_ready;
  (* mark_debug = "true", keep = "true" *) logic       dbg_tl_d_valid;
  (* mark_debug = "true", keep = "true" *) logic       dbg_tl_d_ready;
  (* mark_debug = "true", keep = "true" *) logic       dbg_saved_is_write;
  (* mark_debug = "true", keep = "true" *) logic       dbg_saved_is_cf_read;
  (* mark_debug = "true", keep = "true" *) logic [15:0] dbg_saved_address_low;

  assign dbg_state_q           = state_q;
  assign dbg_state_d           = state_d;
  assign dbg_m_axi_arvalid     = m_axi_arvalid;
  assign dbg_m_axi_arready     = m_axi_arready;
  assign dbg_m_axi_rvalid      = m_axi_rvalid;
  assign dbg_m_axi_rready      = m_axi_rready;
  assign dbg_m_axi_rlast       = m_axi_rlast;
  assign dbg_tl_a_valid        = tl_a_valid;
  assign dbg_tl_a_ready        = tl_a_ready;
  assign dbg_tl_d_valid        = tl_d_valid;
  assign dbg_tl_d_ready        = tl_d_ready;
  assign dbg_saved_is_write    = saved_is_write;
  assign dbg_saved_is_cf_read  = saved_is_cf_read;
  assign dbg_saved_address_low = saved_address[15:0];

endmodule
