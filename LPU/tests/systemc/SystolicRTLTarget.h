#ifndef TESTS_SYSTEMC_SYSTOLIC_RTL_TARGET_H_
#define TESTS_SYSTEMC_SYSTOLIC_RTL_TARGET_H_

// SystolicRTLTarget — wraps the Verilated AXISystolicWrapper RTL model as a
// TLM-2 blocking-transport target compatible with the Xbar ISystolicTarget
// interface.
//
// Not a SystemC SC_MODULE; it is a plain C++ object.  b_transport() may call
// wait() because it is always invoked from the axi2tlm_bridge SC_THREAD
// context (blocking TLM-2.0 protocol).
//
// Clocking protocol (must be followed by the owner):
//   1. Call set_clock(clock.posedge_event()) once before sc_start().
//   2. Call tick() on every simulation posedge (e.g. from CoreMiniAxi_tb's
//      posedge() override).  tick() drives clk=1, eval(), clk=0, eval() so
//      that registered outputs are stable before b_transport() resumes after
//      wait(*clk_pos_event_).
//
// AXI handshake (single-beat INCR, awlen=0):
//   Write: AW + W asserted simultaneously; wait for awready + wready; then
//          wait for bvalid with bready asserted.
//   Read:  AR asserted; wait for arready; then wait for rvalid; capture rdata.
//
// Only 4-byte aligned 32-bit transactions are expected (RISC-V SW/LW MMIO).

#include <cstdint>
#include <cstdio>
#include <cstdlib>   // getenv — COSIM_VERBOSE gate for per-access [SRT] logging
#include <cstring>

#include <systemc>
#include <tlm>

#include "VAXISystolicWrapper.h"  // Verilated systolic RTL (from verilator_cc_library)
#include "tests/systemc/Xbar.h"

class SystolicRTLTarget : public Xbar::ISystolicTarget {
 public:
  SystolicRTLTarget() : rtl_("AXISystolicWrapper"), clk_pos_event_(nullptr) {
    // Apply synchronous reset before simulation starts.  The RTL's rst is
    // active-high and synchronous, so we need at least one rising edge with
    // rst=1 to clear all registers.
    rtl_.rst = 1;
    rtl_.clk = 0;  rtl_.eval();
    rtl_.clk = 1;  rtl_.eval();   // posedge — registers reset
    rtl_.clk = 0;  rtl_.eval();
    rtl_.clk = 1;  rtl_.eval();   // second cycle for clean settle
    rtl_.clk = 0;  rtl_.eval();
    rtl_.rst = 0;
    // Deassert all AXI inputs (primary port: CTRL/INPUT_BUF/OUTPUT_BUF)
    rtl_.s_axi_awvalid = 0; rtl_.s_axi_wvalid = 0;
    rtl_.s_axi_bready  = 0; rtl_.s_axi_arvalid = 0;
    rtl_.s_axi_rready  = 0;
    // Deassert weight SRAM AXI port (ws_axi_* — Phase A)
    rtl_.ws_axi_awvalid = 0; rtl_.ws_axi_wvalid = 0;
    rtl_.ws_axi_bready  = 0;
    // Deassert ifmap SRAM AXI port (if_axi_* — Phase B)
    rtl_.if_axi_awvalid = 0; rtl_.if_axi_wvalid = 0;
    rtl_.if_axi_bready  = 0;
    // Deassert output SRAM AXI read port (os_axi_* — Phase C)
    rtl_.os_axi_arvalid = 0;
    rtl_.os_axi_rready  = 0;
    rtl_.eval();
  }

  // Must be called before sc_start() with the posedge event of the testbench
  // clock (e.g. clock.posedge_event() from Sysc_tb).
  void set_clock(const sc_core::sc_event& ev) {
    clk_pos_event_ = &ev;
    selftest_();
  }

  // Called from CosimGpt2_tb::posedge() on every rising clock edge.
  // Advances the Verilated model by one full clock cycle (rising + falling).
  void tick() {
    rtl_.clk = 1; rtl_.eval();
    rtl_.clk = 0; rtl_.eval();
  }

  // ---------------------------------------------------------------------------
  // TLM-2.0 blocking transport (Xbar::ISystolicTarget override)
  // ---------------------------------------------------------------------------
  void b_transport(tlm::tlm_generic_payload& trans,
                   sc_core::sc_time& delay) override {
    // All accesses are 4-byte aligned word transactions (RV32 MMIO).
    const uint32_t abs_addr = static_cast<uint32_t>(trans.get_address());
    uint8_t* ptr = trans.get_data_ptr();
    const uint32_t len = trans.get_data_length();

    if (trans.is_write()) {
      uint32_t wdata = 0;
      memcpy(&wdata, ptr, (len < 4) ? len : 4);
      const uint8_t wstrb = (len >= 4) ? 0xFu : static_cast<uint8_t>((1u << len) - 1u);

      { static const bool v = std::getenv("COSIM_VERBOSE") != nullptr;
        if (v)
          fprintf(stderr, "[SRT] WRITE abs=0x%08x wdata=0x%08x wstrb=0x%x len=%u\n",
                  abs_addr, wdata, wstrb, len); }

      if (abs_addr >= 0x32000000u) {
        // Ifmap SRAM write (Phase B): drive if_axi_* ports
        // AW
        rtl_.if_axi_awvalid = 1;
        rtl_.if_axi_awaddr  = abs_addr;
        rtl_.if_axi_awid    = 0;
        rtl_.if_axi_awlen   = 0;
        rtl_.if_axi_awsize  = 2;
        rtl_.if_axi_awburst = 1;
        while (!rtl_.if_axi_awready) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);
        rtl_.if_axi_awvalid = 0;
        // W
        rtl_.if_axi_wvalid = 1;
        rtl_.if_axi_wdata  = wdata;
        rtl_.if_axi_wstrb  = wstrb;
        rtl_.if_axi_wlast  = 1;
        while (!rtl_.if_axi_wready) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);
        rtl_.if_axi_wvalid = 0;
        // B
        rtl_.if_axi_bready = 1;
        while (!rtl_.if_axi_bvalid) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);
        rtl_.if_axi_bready = 0;
      } else if (abs_addr >= 0x31000000u) {
        // Weight SRAM write (Phase A): drive ws_axi_* ports
        // AW
        rtl_.ws_axi_awvalid = 1;
        rtl_.ws_axi_awaddr  = abs_addr;
        rtl_.ws_axi_awid    = 0;
        rtl_.ws_axi_awlen   = 0;
        rtl_.ws_axi_awsize  = 2;
        rtl_.ws_axi_awburst = 1;
        while (!rtl_.ws_axi_awready) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);
        rtl_.ws_axi_awvalid = 0;
        // W
        rtl_.ws_axi_wvalid = 1;
        rtl_.ws_axi_wdata  = wdata;
        rtl_.ws_axi_wstrb  = wstrb;
        rtl_.ws_axi_wlast  = 1;
        while (!rtl_.ws_axi_wready) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);
        rtl_.ws_axi_wvalid = 0;
        // B
        rtl_.ws_axi_bready = 1;
        while (!rtl_.ws_axi_bvalid) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);
        rtl_.ws_axi_bready = 0;
      } else {
        // Primary port write (CTRL / STATUS / WEIGHT_TILE): s_axi_*
        // AW channel: assert awvalid, wait until awready (check BEFORE wait so the
        // tick() that fires WHILE awready=1 is the one that captures the handshake).
        rtl_.s_axi_awvalid = 1;
        rtl_.s_axi_awaddr  = abs_addr;
        rtl_.s_axi_awid    = 0;
        rtl_.s_axi_awlen   = 0;    // single beat
        rtl_.s_axi_awsize  = 2;    // 4 bytes
        rtl_.s_axi_awburst = 1;    // INCR
        while (!rtl_.s_axi_awready) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);     // posedge captures AW; wstate → W_DATA
        rtl_.s_axi_awvalid = 0;

        // W channel: wready is now 1 (W_DATA state); same pattern.
        rtl_.s_axi_wvalid  = 1;
        rtl_.s_axi_wdata   = wdata;
        rtl_.s_axi_wstrb   = wstrb;
        rtl_.s_axi_wlast   = 1;
        while (!rtl_.s_axi_wready) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);     // posedge captures W; wstate → W_RESP
        rtl_.s_axi_wvalid  = 0;

        // B channel: bvalid is combinatorial from W_RESP; same pattern.
        rtl_.s_axi_bready = 1;
        while (!rtl_.s_axi_bvalid) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);     // posedge accepts B; wstate → W_IDLE
        rtl_.s_axi_bready = 0;
      }

    } else {
      // Read
      if (abs_addr >= 0x33000000u) {
        // Output SRAM read (Phase C): drive os_axi_* port
        rtl_.os_axi_arvalid = 1;
        rtl_.os_axi_araddr  = abs_addr;
        rtl_.os_axi_arid    = 0;
        rtl_.os_axi_arlen   = 0;
        rtl_.os_axi_arsize  = 2;
        rtl_.os_axi_arburst = 1;
        rtl_.os_axi_rready  = 1;
        while (!rtl_.os_axi_arready) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);
        rtl_.os_axi_arvalid = 0;
        while (!rtl_.os_axi_rvalid) { wait(*clk_pos_event_); }
        uint32_t rdata = rtl_.os_axi_rdata;
        { static const bool v = std::getenv("COSIM_VERBOSE") != nullptr;
          if (v) fprintf(stderr, "[SRT] READ  abs=0x%08x rdata=0x%08x len=%u (os_axi)\n",
                         abs_addr, rdata, len); }
        memcpy(ptr, &rdata, (len < 4) ? len : 4);
        wait(*clk_pos_event_);
        rtl_.os_axi_rready = 0;
      } else {
        // Primary port read (CTRL/STATUS/WEIGHT_TILE): s_axi_*
        rtl_.s_axi_arvalid = 1;
        rtl_.s_axi_araddr  = abs_addr;
        rtl_.s_axi_arid    = 0;
        rtl_.s_axi_arlen   = 0;
        rtl_.s_axi_arsize  = 2;
        rtl_.s_axi_arburst = 1;
        rtl_.s_axi_rready  = 1;
        while (!rtl_.s_axi_arready) { wait(*clk_pos_event_); }
        wait(*clk_pos_event_);
        rtl_.s_axi_arvalid = 0;
        while (!rtl_.s_axi_rvalid) { wait(*clk_pos_event_); }
        uint32_t rdata = rtl_.s_axi_rdata;
        { static const bool v = std::getenv("COSIM_VERBOSE") != nullptr;
          if (v) fprintf(stderr, "[SRT] READ  abs=0x%08x rdata=0x%08x len=%u\n",
                         abs_addr, rdata, len); }
        memcpy(ptr, &rdata, (len < 4) ? len : 4);
        wait(*clk_pos_event_);
        rtl_.s_axi_rready = 0;
      }
    }

    trans.set_response_status(tlm::TLM_OK_RESPONSE);
  }

 private:
  // ---------------------------------------------------------------------------
  // Direct RTL helpers (no SystemC wait; use only before sc_start())
  // ---------------------------------------------------------------------------
  void raw_tick_() { rtl_.clk = 1; rtl_.eval(); rtl_.clk = 0; rtl_.eval(); }

  // Single-beat AXI write to primary port (direct, synchronous — no wait()).
  // Drives the 4-tick AW→W→B handshake manually on s_axi_*.
  void axi_write_direct_(uint32_t addr, uint32_t data, uint8_t strb = 0xFu) {
    // AW
    rtl_.s_axi_awvalid = 1; rtl_.s_axi_awaddr = addr;
    rtl_.s_axi_awid = 0; rtl_.s_axi_awlen = 0;
    rtl_.s_axi_awsize = 2; rtl_.s_axi_awburst = 1;
    rtl_.eval();
    while (!rtl_.s_axi_awready) raw_tick_();
    raw_tick_();  // captures AW
    rtl_.s_axi_awvalid = 0;
    // W
    rtl_.s_axi_wvalid = 1; rtl_.s_axi_wdata = data;
    rtl_.s_axi_wstrb = strb; rtl_.s_axi_wlast = 1;
    rtl_.eval();
    while (!rtl_.s_axi_wready) raw_tick_();
    raw_tick_();  // captures W
    rtl_.s_axi_wvalid = 0;
    // B
    rtl_.s_axi_bready = 1; rtl_.eval();
    while (!rtl_.s_axi_bvalid) raw_tick_();
    raw_tick_();  // accepts B
    rtl_.s_axi_bready = 0;
  }

  // Single-beat AXI write to ifmap SRAM port (direct, synchronous — no wait()).
  // Drives the AW→W→B handshake on if_axi_* (Phase B IfmapSramFeeder).
  void if_axi_write_direct_(uint32_t addr, uint32_t data, uint8_t strb = 0xFu) {
    // AW
    rtl_.if_axi_awvalid = 1; rtl_.if_axi_awaddr = addr;
    rtl_.if_axi_awid = 0; rtl_.if_axi_awlen = 0;
    rtl_.if_axi_awsize = 2; rtl_.if_axi_awburst = 1;
    rtl_.eval();
    while (!rtl_.if_axi_awready) raw_tick_();
    raw_tick_();
    rtl_.if_axi_awvalid = 0;
    // W
    rtl_.if_axi_wvalid = 1; rtl_.if_axi_wdata = data;
    rtl_.if_axi_wstrb = strb; rtl_.if_axi_wlast = 1;
    rtl_.eval();
    while (!rtl_.if_axi_wready) raw_tick_();
    raw_tick_();
    rtl_.if_axi_wvalid = 0;
    // B
    rtl_.if_axi_bready = 1; rtl_.eval();
    while (!rtl_.if_axi_bvalid) raw_tick_();
    raw_tick_();
    rtl_.if_axi_bready = 0;
  }

  // Single-beat AXI write to weight SRAM port (direct, synchronous — no wait()).
  // Drives the AW→W→B handshake on ws_axi_* (Phase A WeightSramFetcher).
  void ws_axi_write_direct_(uint32_t addr, uint32_t data, uint8_t strb = 0xFu) {
    // AW
    rtl_.ws_axi_awvalid = 1; rtl_.ws_axi_awaddr = addr;
    rtl_.ws_axi_awid = 0; rtl_.ws_axi_awlen = 0;
    rtl_.ws_axi_awsize = 2; rtl_.ws_axi_awburst = 1;
    rtl_.eval();
    while (!rtl_.ws_axi_awready) raw_tick_();
    raw_tick_();
    rtl_.ws_axi_awvalid = 0;
    // W
    rtl_.ws_axi_wvalid = 1; rtl_.ws_axi_wdata = data;
    rtl_.ws_axi_wstrb = strb; rtl_.ws_axi_wlast = 1;
    rtl_.eval();
    while (!rtl_.ws_axi_wready) raw_tick_();
    raw_tick_();
    rtl_.ws_axi_wvalid = 0;
    // B
    rtl_.ws_axi_bready = 1; rtl_.eval();
    while (!rtl_.ws_axi_bvalid) raw_tick_();
    raw_tick_();
    rtl_.ws_axi_bready = 0;
  }

  // Single-beat AXI read (direct, synchronous — no wait()).
  uint32_t axi_read_direct_(uint32_t addr) {
    rtl_.s_axi_arvalid = 1; rtl_.s_axi_araddr = addr;
    rtl_.s_axi_arid = 0; rtl_.s_axi_arlen = 0;
    rtl_.s_axi_arsize = 2; rtl_.s_axi_arburst = 1;
    rtl_.s_axi_rready = 1; rtl_.eval();
    while (!rtl_.s_axi_arready) raw_tick_();
    raw_tick_();  // captures AR
    rtl_.s_axi_arvalid = 0;
    while (!rtl_.s_axi_rvalid) raw_tick_();
    uint32_t rdata = rtl_.s_axi_rdata;
    raw_tick_();  // accepts R
    rtl_.s_axi_rready = 0;
    return rdata;
  }

  // Single-beat AXI read from OutputSramDrainer port (direct, synchronous).
  // Drives os_axi_* (Phase C read-only port at 0x33000000).
  uint32_t os_axi_read_direct_(uint32_t addr) {
    rtl_.os_axi_arvalid = 1; rtl_.os_axi_araddr = addr;
    rtl_.os_axi_arid = 0; rtl_.os_axi_arlen = 0;
    rtl_.os_axi_arsize = 2; rtl_.os_axi_arburst = 1;
    rtl_.os_axi_rready = 1; rtl_.eval();
    while (!rtl_.os_axi_arready) raw_tick_();
    raw_tick_();  // captures AR
    rtl_.os_axi_arvalid = 0;
    while (!rtl_.os_axi_rvalid) raw_tick_();
    uint32_t rdata = rtl_.os_axi_rdata;
    raw_tick_();  // accepts R
    rtl_.os_axi_rready = 0;
    return rdata;
  }

  // Single-element selftest helper: set w[0][0]=w_val, a[0][0]=a_val (rest 0),
  // run computation, return C[0][0].  All values in range [-128,127].
  // Zeroes both SRAMs before each run because neither WEIGHT_SRAM nor IFMAP_SRAM
  // is cleared on hard reset (BRAM semantics — residual data from prior runs).
  int32_t selftest_single_(int8_t w_val, int8_t a_val) {
    // Hard reset: clears FSM registers. SRAM contents NOT cleared (BRAM semantics).
    rtl_.rst = 1; raw_tick_(); raw_tick_(); rtl_.rst = 0; rtl_.eval();
    // Zero WEIGHT_SRAM tile 0 (256 words) — residual data from prior selftest_() run.
    for (uint32_t w = 0; w < 256u; w++)
      ws_axi_write_direct_(0x31000000u + w * 4u, 0u);
    // Zero IFMAP_SRAM (256 words) — residual data from prior selftest_() run.
    for (uint32_t w = 0; w < 256u; w++)
      if_axi_write_direct_(0x32000000u + w * 4u, 0u);
    // Write w_val to WEIGHT_SRAM tile 0 row 0 col 0 (byte lane 0 of word 0)
    ws_axi_write_direct_(0x31000000u, (uint32_t)((uint8_t)w_val), 0x1u);
    // Select tile 0 via WEIGHT_TILE CSR
    axi_write_direct_(0x30000008u, 0u);
    // Write a_val to ifmap_sram[0][0] (byte lane 0 of word 0)
    if_axi_write_direct_(0x32000000u, (uint32_t)((uint8_t)a_val), 0x1u);
    axi_write_direct_(0x30000000u, 0x04u);  // start
    for (int i = 0; i < 2094; i++) raw_tick_();
    uint32_t status = 0;
    for (int tries = 0; tries < 100 && !(status & 0x8u); tries++)
      status = axi_read_direct_(0x30000004u);
    // Phase C: results at OutputSramDrainer (os_axi_*, 0x33000000).
    uint32_t c = os_axi_read_direct_(0x33000000u);
    return static_cast<int32_t>(c);
  }

  // Self-test: all-ones 32×32 INT8 matrices → each output should be 32.
  // Runs before sc_start() using direct RTL manipulation (no SystemC wait).
  void selftest_() {
    // SW reset (clears FSM/input/output state; WEIGHT_SRAM preserved — matches RTL)
    axi_write_direct_(0x30000000u, 0x10u);
    raw_tick_(); raw_tick_();  // let sw_reset self-clear

    // Write 32×32 INT8 weight matrix W[i][j]=(i+j)%7-3 to WEIGHT_SRAM tile 0.
    // Phase A: weights go to WEIGHT_SRAM (0x31000000) via ws_axi_*, not WEIGHT_BUF.
    // Layout: tile 0 row i word jw → WEIGHT_SRAM_BASE + (i * 8 + jw) * 4
    for (int i = 0; i < 32; i++) {
      for (int jw = 0; jw < 8; jw++) {  // 8 words per row (32 bytes / 4)
        uint32_t word = 0;
        for (int b = 0; b < 4; b++) {
          int j = jw * 4 + b;
          int8_t v = (int8_t)(((i + j) % 7) - 3);
          word |= (uint32_t)((uint8_t)v) << (b * 8);
        }
        ws_axi_write_direct_(0x31000000u + (i * 8u + jw) * 4u, word);
      }
    }
    // Set WEIGHT_TILE CSR = 0 (select tile 0)
    axi_write_direct_(0x30000008u, 0u);
    // Write 32×32 INT8 input matrix A[i][j]=(i*3+j)%11-5 to IFMAP_SRAM (Phase B)
    for (int i = 0; i < 32; i++) {
      for (int jw = 0; jw < 8; jw++) {
        uint32_t word = 0;
        for (int b = 0; b < 4; b++) {
          int j = jw * 4 + b;
          int8_t v = (int8_t)(((i * 3 + j) % 11) - 5);
          word |= (uint32_t)((uint8_t)v) << (b * 8);
        }
        if_axi_write_direct_(0x32000000u + (i * 8u + jw) * 4u, word);
      }
    }

    // Start
    axi_write_direct_(0x30000000u, 0x04u);

    // Clock 2084+10 times (33 LOAD_WEIGHTS + 2049 COMPUTE + 2 DRAIN/DONE + slack)
    for (int i = 0; i < 2094; i++) raw_tick_();

    // Poll STATUS until done
    uint32_t status = 0;
    for (int tries = 0; tries < 100 && !(status & 0x8u); tries++) {
      status = axi_read_direct_(0x30000004u);
    }

    // Read C[0][0] — should be 3 for W[i][j]=(i+j)%7-3, A[i][j]=(i*3+j)%11-5
    // Phase C: results now at OutputSramDrainer (os_axi_*, 0x33000000).
    uint32_t c00 = os_axi_read_direct_(0x33000000u);
    uint32_t c01 = os_axi_read_direct_(0x33000004u);
    int32_t  c00s = static_cast<int32_t>(c00);
    int32_t  c01s = static_cast<int32_t>(c01);
    fprintf(stderr, "[SRT selftest] C[0][0]=%d (expected=3)  C[0][1]=%d (expected=-16)  status=0x%08x  %s\n",
            c00s, c01s, status, (c00s == 3 && c01s == -16) ? "OK" : "WRONG");

    // Single-element diagnostics: isolate which sign path is broken
    {
      int32_t r11   = selftest_single_( 1,  1);  // expect  1
      int32_t rn31  = selftest_single_(-3,  1);  // expect -3
      int32_t r1n5  = selftest_single_( 1, -5);  // expect -5
      int32_t rn3n5 = selftest_single_(-3, -5);  // expect 15
      fprintf(stderr, "[SRT single]  (1,1)=%d(exp 1)  (-3,1)=%d(exp -3)  (1,-5)=%d(exp -5)  (-3,-5)=%d(exp 15)\n",
              r11, rn31, r1n5, rn3n5);
    }

    // Reset RTL back to clean state for real simulation
    rtl_.rst = 1;
    raw_tick_(); raw_tick_();
    rtl_.rst = 0;
    rtl_.s_axi_awvalid  = 0; rtl_.s_axi_wvalid  = 0;
    rtl_.s_axi_bready   = 0; rtl_.s_axi_arvalid = 0;
    rtl_.s_axi_rready   = 0;
    rtl_.ws_axi_awvalid = 0; rtl_.ws_axi_wvalid = 0;
    rtl_.ws_axi_bready  = 0;
    rtl_.if_axi_awvalid = 0; rtl_.if_axi_wvalid = 0;
    rtl_.if_axi_bready  = 0;
    rtl_.os_axi_arvalid = 0;
    rtl_.os_axi_rready  = 0;
    rtl_.eval();
  }

  VAXISystolicWrapper       rtl_;
  const sc_core::sc_event*  clk_pos_event_;
};

#endif  // TESTS_SYSTEMC_SYSTOLIC_RTL_TARGET_H_
