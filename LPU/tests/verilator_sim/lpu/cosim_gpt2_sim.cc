// CPU + Systolic RTL co-simulation for gpt2_linear.c
//
// Combines:
//   - VCoreMiniHighmemAxi  — Verilated RISC-V CPU RTL (HIGHMEM layout)
//   - VAXISystolicWrapper  — Verilated systolic array RTL
//
// The CPU RTL drives real AXI MMIO transactions to the systolic wrapper via
// the SystemC TLM Xbar.  SystolicRTLTarget translates TLM b_transport() calls
// into AXI handshakes on the Verilated VAXISystolicWrapper model, advancing
// it one clock cycle per wait(posedge_event()) call.
//
// Build:
//   bazel build //tests/verilator_sim:cosim_gpt2_sim
//
// Run:
//   bazel build //sw/systolic:gpt2_linear
//   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_linear.elf" \
//             -not -path "*/sandbox*" | head -1)
//   bazel-bin/tests/verilator_sim/cosim_gpt2_sim --binary $ELF

#include <optional>
#include <string>
#include <thread>

#include "absl/flags/flag.h"
#include "absl/flags/parse.h"
#include "absl/flags/usage.h"
#include "absl/log/check.h"
#include "absl/log/initialize.h"
#include "absl/log/log.h"
#include "tests/systemc/DmaRTLTarget.h"
#include "tests/systemc/SystolicRTLTarget.h"
#include "tests/verilator_sim/lpu/core_mini_axi_tb.h"
#include "tests/verilator_sim/sysc_tb.h"

/* clang-format off */
#include <systemc.h>
/* clang-format on */

ABSL_FLAG(int, cycles, 500000000, "Simulation cycles (default 500 M for GPT-2 tiling)");
ABSL_FLAG(bool, trace, false, "Dump VCD trace");
ABSL_FLAG(std::string, binary, "", "RISC-V ELF binary to execute");
ABSL_FLAG(bool, debug_axi, false, "Enable AXI traffic debugging");
ABSL_FLAG(bool, instr_trace, false, "Log instructions to console");

// ---------------------------------------------------------------------------
// CosimGpt2_tb — CoreMiniAxi_tb extended with the systolic RTL model
// ---------------------------------------------------------------------------

struct CosimGpt2_tb : CoreMiniAxi_tb {
  SystolicRTLTarget srt_;
  // DmaRTLTarget is owned by CoreMiniAxi_tb (added in 8fa02c1); do not
  // re-declare here — the parent's drt_ is the only instance and it is
  // already wired into the xbar and clock-ticked.

  CosimGpt2_tb(sc_module_name n, int loops, bool random, bool debug_axi,
               bool instr_trace,
               std::optional<std::function<void()>> wfi_cb,
               std::optional<std::function<void()>> halted_cb)
      : CoreMiniAxi_tb(n, loops, random, debug_axi, instr_trace,
                       /*backdoor_load=*/false,
                       std::move(wfi_cb), std::move(halted_cb)) {
    // Wire systolic RTL into the TLM Xbar so 0x30000000 accesses hit real RTL.
    srt_.set_clock(clock.posedge_event());
    xbar().set_systolic_rtl(&srt_);
    // DMA RTL wiring is now handled by CoreMiniAxi_tb.
  }

 protected:
  // Every rising clock edge: advance CPU + DMA (in CoreMiniAxi_tb::posedge)
  // then advance the systolic RTL model.
  void posedge() override {
    CoreMiniAxi_tb::posedge();
    srt_.tick();
  }
};

// ---------------------------------------------------------------------------
// run() — analogous to core_mini_axi_sim.cc
// ---------------------------------------------------------------------------

static bool run(const char* name, const std::string& binary, int cycles,
                bool trace, bool debug_axi, bool instr_trace) {
  absl::Mutex halted_mtx;
  absl::CondVar halted_cv;

  CosimGpt2_tb tb(
      CoreMiniAxi_tb::kCoreMiniAxiModelName, cycles,
      /* random= */ false, debug_axi, instr_trace,
      /* wfi_cb= */ std::nullopt,
      /* halted_cb= */
      [&halted_mtx, &halted_cv]() {
        absl::MutexLock lock_(&halted_mtx);
        halted_cv.SignalAll();
      });

  if (trace) {
    tb.trace(tb.core());
  }

  std::thread sc_main_thread([&tb]() { tb.start(); });

  CHECK_OK(tb.LoadElfSync(binary));
  CHECK_OK(tb.ClockGateSync(false));
  CHECK_OK(tb.ResetAsync(false));

  {
    absl::MutexLock lock_(&halted_mtx);
    halted_cv.Wait(&halted_mtx);
  }

  if (!tb.io_fault && !tb.tohost_halt) {
    CHECK_OK(tb.CheckStatusSync());
  }

  sc_stop();
  sc_main_thread.join();
  return (!tb.io_fault && !(tb.tohost_halt && tb.tohost_val != 1));
}

// ---------------------------------------------------------------------------
// sc_main
// ---------------------------------------------------------------------------

extern "C" int sc_main(int argc, char** argv) {
  absl::InitializeLog();
  absl::SetProgramUsageMessage(
      "CPU + Systolic RTL co-simulation (gpt2_linear workload)");
  auto args = absl::ParseCommandLine(argc, argv);
  argc = args.size();
  argv = &args[0];

  if (absl::GetFlag(FLAGS_binary).empty()) {
    LOG(ERROR) << "--binary is required";
    return -1;
  }

  return run(Sysc_tb::get_name(argv[0]), absl::GetFlag(FLAGS_binary),
             absl::GetFlag(FLAGS_cycles), absl::GetFlag(FLAGS_trace),
             absl::GetFlag(FLAGS_debug_axi),
             absl::GetFlag(FLAGS_instr_trace))
             ? 0 : 1;
}
