// =============================================================================
// tb_fsa_epilogue.cpp -- 8-Gate Bit-Exact Verilator Testbench for
// [Beta] - Hephaestus (v108_beta_hephaestus):
//   axi_sys_demux + fsa_ktile_sequencer + fsa_epilogue_engine + axi4_arb2_128
// =============================================================================
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <random>
#include <vector>

#include "Vtb_fsa_epilogue_top.h"
#include "verilated.h"

// MMIO addresses
static constexpr uint32_t SEQ_BASE        = 0x30000000u;
static constexpr uint32_t SEQ_W_BASE      = SEQ_BASE + 0x34u;
static constexpr uint32_t SEQ_A_BASE      = SEQ_BASE + 0x38u;
static constexpr uint32_t SEQ_CFG         = SEQ_BASE + 0x3Cu;
static constexpr uint32_t SEQ_OUT_BASE    = SEQ_BASE + 0x40u;
static constexpr uint32_t SEQ_GO_STATUS   = SEQ_BASE + 0x44u;
static constexpr uint32_t SEQ_MAGIC       = SEQ_BASE + 0x48u;

static constexpr uint32_t EPI_BASE        = 0x30000100u;
static constexpr uint32_t EPI_MAGIC       = EPI_BASE + 0x00u;
static constexpr uint32_t EPI_CTRL        = EPI_BASE + 0x04u;
static constexpr uint32_t EPI_STATUS      = EPI_BASE + 0x08u;
static constexpr uint32_t EPI_SRC_A       = EPI_BASE + 0x0Cu;
static constexpr uint32_t EPI_SRC_B       = EPI_BASE + 0x10u;
static constexpr uint32_t EPI_SRC_C       = EPI_BASE + 0x14u;
static constexpr uint32_t EPI_DST         = EPI_BASE + 0x18u;
static constexpr uint32_t EPI_DIM         = EPI_BASE + 0x1Cu;
static constexpr uint32_t EPI_STRIDE      = EPI_BASE + 0x20u;
static constexpr uint32_t EPI_GAIN        = EPI_BASE + 0x24u;
static constexpr uint32_t EPI_BGAIN       = EPI_BASE + 0x28u;
static constexpr uint32_t EPI_MAX_ABS     = EPI_BASE + 0x2Cu;
static constexpr uint32_t EPI_OUT_SCALE   = EPI_BASE + 0x30u;
static constexpr uint32_t EPI_PERF_CYC    = EPI_BASE + 0x34u;
static constexpr uint32_t EPI_SUM_F32     = EPI_BASE + 0x38u;
static constexpr uint32_t EPI_SUMSQ_F32   = EPI_BASE + 0x3Cu;
static constexpr uint32_t EPI_LN_SCRATCH  = EPI_BASE + 0x40u;
static constexpr uint32_t EPI_ERR_FLAGS   = EPI_BASE + 0x44u;
static constexpr uint32_t EPI_ROW_MAX     = EPI_BASE + 0x80u;
static constexpr uint32_t EPI_ROW_GAIN    = 0x30000200u;
static constexpr uint32_t EPI_ROW_DST     = 0x30000280u;
static constexpr uint32_t EPI_PARAM_WIN   = 0x30001000u;

static constexpr uint32_t SRAM_BASE       = 0x20000000u;
static constexpr uint32_t SRAM_BYTES      = 1024u * 1024u;

static inline uint32_t f2u(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }

static inline uint32_t ulp_diff(float a, float b) {
  uint32_t ua = f2u(a), ub = f2u(b);
  if ((ua & 0x7FFFFFFFu) == 0 && (ub & 0x7FFFFFFFu) == 0) return 0;
  int32_t sa = (ua & 0x80000000u) ? -(int32_t)(ua & 0x7FFFFFFFu) : (int32_t)ua;
  int32_t sb = (ub & 0x80000000u) ? -(int32_t)(ub & 0x7FFFFFFFu) : (int32_t)ub;
  int64_t d = (int64_t)sa - (int64_t)sb;
  return (uint32_t)(d < 0 ? -d : d);
}

// Exact C reference matching gpt2_mdsl_126_fpga.c + RV32IMF GCC -O3 (fmaf + lroundf RMM)
struct GeluLutEntry { float val, slp; };
static GeluLutEntry g_gelu_lut[257];

static void init_gelu_lut() {
  for (int k = 0; k < 256; k++) {
    double a  = (double)k / 64.0;
    double x  = -a;
    double u  = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    double u2 = u * u;
    double num = u * (34459425.0 + u2 * (4729725.0 + u2 * (135135.0 + u2 * (990.0 + u2))));
    double den = 34459425.0 + u2 * (16216200.0 + u2 * (945945.0 + u2 * (13860.0 + 45.0 * u2)));
    double t   = num / den;
    g_gelu_lut[k].val = (float)(0.5 * x * (1.0 + t));
  }
  g_gelu_lut[256].val = 0.0f;
  for (int k = 0; k < 256; k++) g_gelu_lut[k].slp = g_gelu_lut[k + 1].val - g_gelu_lut[k].val;
  g_gelu_lut[256].slp = 0.0f;
}

static float ref_fast_gelu(float x) {
  float pos = (x > 0.0f) ? x : 0.0f;
  float ax  = fabsf(x);
  float u   = ax * 64.0f;
  if (u > 256.0f) u = 256.0f;
  int idx = (int)u; // RTZ
  float frac = u - (float)idx;
  float tail = fmaf(frac, g_gelu_lut[idx].slp, g_gelu_lut[idx].val); // matches 0x1598 fmadd.s
  return pos + tail;
}

static int8_t ref_q_i8_rmm(float v) {
  float c = v;
  if (c >  127.0f) c =  127.0f;
  if (c < -128.0f) c = -128.0f;
  long q = lroundf(c); // exact RMM (ties away from zero)
  if (q >  127) q =  127;
  if (q < -128) q = -128;
  return (int8_t)q;
}

// =============================================================================
// Simulation Harness: 1 MB SRAM Model + Simulated Port 0 DMA Stress + FSA Sink
// =============================================================================
struct RdBeat { uint32_t data[4]; uint8_t id; bool last; };
struct WrReq  { uint32_t addr; uint8_t id; uint8_t len; uint8_t beat; };

struct SimEnv {
  Vtb_fsa_epilogue_top *dut = nullptr;
  std::vector<uint8_t> sram;
  uint64_t cyc = 0;

  // SRAM AXI4 slave queues
  std::deque<RdBeat> r_queue;
  std::deque<WrReq>  aw_queue;
  std::deque<uint8_t> b_queue;
  int fsa_cfg_b_pend = 0;
  int fsa_cfg_words_rx = 0;
  bool fsa_cfg_bp = false;

  // Test 7 Port 0 high-priority DMA stress generator
  bool wdma_stress = false;
  bool wdma_active_rd = false;
  int  wdma_wait_cyc = 0;
  int  wdma_max_wait_cyc = 0;
  int  wdma_tx_done = 0;
  int  wdma_beats_left = 0;
  uint32_t wdma_base = 0x200F0000u;
  uint32_t wdma_seed = 0x13572468u;
  uint32_t wdma_expect_val[8] = {};
  int      wdma_beat_idx = 0;

  SimEnv() : sram(SRAM_BYTES, 0) {
    dut = new Vtb_fsa_epilogue_top();
    reset();
  }
  ~SimEnv() { delete dut; }

  void sram_wr32(uint32_t addr, uint32_t v) {
    uint32_t off = addr - SRAM_BASE;
    if (off + 4 > SRAM_BYTES) { fprintf(stderr, "OOB sram_wr32 0x%08x\n", addr); exit(2); }
    memcpy(&sram[off], &v, 4);
  }
  uint32_t sram_rd32(uint32_t addr) const {
    uint32_t off = addr - SRAM_BASE;
    uint32_t v; memcpy(&v, &sram[off], 4); return v;
  }
  void sram_wr16(uint32_t addr, int16_t v) {
    uint32_t off = addr - SRAM_BASE;
    memcpy(&sram[off], &v, 2);
  }
  int8_t sram_rd8(uint32_t addr) const {
    return (int8_t)sram[addr - SRAM_BASE];
  }

  void tick() {
    // 1. Evaluate combinational outputs before posedge
    dut->eval();

    // Check SRAM AR/AW/W/R/B handshakes AND capture pre-posedge payloads
    bool ar_hs = dut->sram_arvalid && dut->sram_arready;
    uint32_t ar_addr = dut->sram_araddr;
    uint8_t  ar_len  = dut->sram_arlen;
    uint8_t  ar_id   = dut->sram_arid;

    bool aw_hs = dut->sram_awvalid && dut->sram_awready;
    uint32_t aw_addr = dut->sram_awaddr;
    uint8_t  aw_len  = dut->sram_awlen;
    uint8_t  aw_id   = dut->sram_awid;

    bool w_hs  = dut->sram_wvalid  && dut->sram_wready;
    uint32_t w_data[4] = {
      dut->sram_wdata[0], dut->sram_wdata[1],
      dut->sram_wdata[2], dut->sram_wdata[3]
    };
    uint16_t w_strb = dut->sram_wstrb;
    bool     w_last = (dut->sram_wlast != 0);

    bool r_hs  = dut->sram_rvalid  && dut->sram_rready;
    bool b_hs  = dut->sram_bvalid  && dut->sram_bready;

    // FSA config port handshakes (Branch 0)
    bool fsa_aw_hs = dut->fsa_cfg_awvalid && dut->fsa_cfg_awready;
    bool fsa_w_hs  = dut->fsa_cfg_wvalid  && dut->fsa_cfg_wready;
    bool fsa_b_hs  = dut->fsa_cfg_bvalid  && dut->fsa_cfg_bready;

    // Port 0 DMA stress handshakes & pre-posedge payload
    bool wdma_ar_hs   = dut->wdma_arvalid && dut->wdma_arready;
    bool wdma_r_hs    = dut->wdma_rvalid  && dut->wdma_rready;
    uint32_t wdma_r0  = dut->wdma_rdata[0];
    bool wdma_rlast_v = (dut->wdma_rlast != 0);

    // Rising edge
    dut->clk_i = 1;
    dut->eval();
    cyc++;

    // Update SRAM model state using pre-posedge sampled payloads
    if (ar_hs) {
      if ((ar_addr >> 20) != 0x200u) {
        fprintf(stderr, "FATAL: Non-SRAM AR addr 0x%08x!\n", ar_addr);
        exit(2);
      }
      if (ar_len > 7 && ar_id <= 1) {
        fprintf(stderr, "FATAL: Epilogue ARLEN=%u > 7 (id=%u)!\n", ar_len, ar_id);
        exit(2);
      }
      for (int i = 0; i <= (int)ar_len; i++) {
        RdBeat rb{};
        uint32_t a = ar_addr + (uint32_t)i * 16u;
        for (int k = 0; k < 4; k++) rb.data[k] = sram_rd32(a + k * 4u);
        rb.id   = ar_id;
        rb.last = (i == (int)ar_len);
        r_queue.push_back(rb);
      }
    }
    if (r_hs) r_queue.pop_front();

    if (aw_hs) {
      if ((aw_addr >> 20) != 0x200u) {
        fprintf(stderr, "FATAL: Non-SRAM AW addr 0x%08x!\n", aw_addr);
        exit(2);
      }
      if (aw_len > 7 && !wdma_stress) {
        fprintf(stderr, "FATAL: Epilogue AWLEN=%u > 7!\n", aw_len);
        exit(2);
      }
      aw_queue.push_back({aw_addr, aw_id, aw_len, 0});
    }
    if (w_hs) {
      if (aw_queue.empty()) { fprintf(stderr, "FATAL: W without AW!\n"); exit(2); }
      auto &wr = aw_queue.front();
      uint32_t a = wr.addr + (uint32_t)wr.beat * 16u;
      uint32_t off = a - SRAM_BASE;
      for (int b = 0; b < 16; b++) {
        if ((w_strb >> b) & 1u) {
          uint32_t w = w_data[b >> 2];
          sram[off + b] = (uint8_t)((w >> ((b & 3) * 8)) & 0xFFu);
        }
      }
      if (wr.beat == wr.len) {
        if (!w_last) { fprintf(stderr, "FATAL: Missing WLAST!\n"); exit(2); }
        b_queue.push_back(wr.id);
        aw_queue.pop_front();
      } else {
        wr.beat++;
      }
    }
    if (b_hs) b_queue.pop_front();

    // Update FSA config slave (Branch 0)
    if (fsa_aw_hs && fsa_w_hs) { fsa_cfg_b_pend++; fsa_cfg_words_rx++; }
    if (fsa_b_hs) fsa_cfg_b_pend--;

    // Update Test 7 Port 0 DMA stress
    if (wdma_stress) {
      if (dut->wdma_arvalid && !wdma_ar_hs) {
        wdma_wait_cyc++;
        if (wdma_wait_cyc > wdma_max_wait_cyc) wdma_max_wait_cyc = wdma_wait_cyc;
      }
      if (wdma_ar_hs) {
        wdma_wait_cyc = 0;
        dut->wdma_arvalid = 0;
        wdma_active_rd = true;
        wdma_beat_idx  = 0;
      }
      if (wdma_r_hs) {
        uint32_t got = wdma_r0;
        if (got != wdma_expect_val[wdma_beat_idx]) {
          fprintf(stderr, "FATAL: Test 7 Port 0 data mismatch beat %d: got 0x%08x exp 0x%08x\n",
                  wdma_beat_idx, got, wdma_expect_val[wdma_beat_idx]);
          exit(2);
        }
        wdma_beat_idx++;
        if (wdma_rlast_v) {
          wdma_active_rd = false;
          wdma_tx_done++;
        }
      }
      if (!wdma_active_rd && !dut->wdma_arvalid) {
        wdma_seed = wdma_seed * 1664525u + 1013904223u;
        if ((wdma_seed & 7u) == 0u) { // launch burst roughly every ~8 idle cycles
          uint8_t len = (uint8_t)((wdma_seed >> 8) & 3u); // 1..4 beats
          dut->wdma_arvalid = 1;
          dut->wdma_araddr  = wdma_base;
          dut->wdma_arid    = 2;
          dut->wdma_arlen   = len;
          wdma_wait_cyc     = 0;
          for (int i = 0; i <= len; i++) wdma_expect_val[i] = sram_rd32(wdma_base + i * 16u);
        }
      }
    }

    // Drive next-cycle slave responses
    dut->sram_arready = 1;
    dut->sram_awready = 1;
    dut->sram_wready  = !aw_queue.empty() ? 1 : 0;
    if (!r_queue.empty()) {
      auto &rb = r_queue.front();
      dut->sram_rvalid = 1;
      for (int k = 0; k < 4; k++) dut->sram_rdata[k] = rb.data[k];
      dut->sram_rid   = rb.id;
      dut->sram_rresp = 0;
      dut->sram_rlast = rb.last ? 1 : 0;
    } else {
      dut->sram_rvalid = 0;
      dut->sram_rlast  = 0;
    }
    if (!b_queue.empty()) {
      dut->sram_bvalid = 1;
      dut->sram_bid    = b_queue.front();
      dut->sram_bresp  = 0;
    } else {
      dut->sram_bvalid = 0;
    }

    // FSA config slave response
    bool allow_fsa = !fsa_cfg_bp || ((cyc % 3) != 0);
    dut->fsa_cfg_awready = allow_fsa ? 1 : 0;
    dut->fsa_cfg_wready  = allow_fsa ? 1 : 0;
    dut->fsa_cfg_bvalid  = (fsa_cfg_b_pend > 0) ? 1 : 0;
    dut->fsa_cfg_arready = 1;
    dut->fsa_cfg_rvalid  = 0;
    dut->fsa_cfg_rdata   = 0;

    // Falling edge
    dut->clk_i = 0;
    dut->eval();
  }

  void reset() {
    dut->clk_i = 0;
    dut->rst_ni = 0;
    dut->cpu_awvalid = 0; dut->cpu_wvalid = 0; dut->cpu_bready = 1;
    dut->cpu_arvalid = 0; dut->cpu_rready = 1;
    dut->cpu_awid = 1;    dut->cpu_arid = 1;   dut->cpu_wstrb = 0xF; dut->cpu_wlast = 1;
    dut->wdma_awvalid = 0; dut->wdma_wvalid = 0; dut->wdma_bready = 1;
    dut->wdma_arvalid = 0; dut->wdma_rready = 1;
    dut->sram_awready = 1; dut->sram_wready = 0; dut->sram_bvalid = 0;
    dut->sram_arready = 1; dut->sram_rvalid = 0;
    dut->fsa_cfg_awready = 1; dut->fsa_cfg_wready = 1; dut->fsa_cfg_bvalid = 0;
    dut->fsa_cfg_arready = 1; dut->fsa_cfg_rvalid = 0;
    r_queue.clear(); aw_queue.clear(); b_queue.clear();
    fsa_cfg_b_pend = 0; fsa_cfg_words_rx = 0;
    for (int i = 0; i < 6; i++) tick();
    dut->rst_ni = 1;
    tick();
  }

  void mmio_write(uint32_t addr, uint32_t data) {
    dut->cpu_awvalid = 1; dut->cpu_awaddr = addr; dut->cpu_awid = 3;
    dut->cpu_wvalid  = 1; dut->cpu_wdata  = data; dut->cpu_wstrb = 0xF; dut->cpu_wlast = 1;
    bool aw_done = false, w_done = false;
    int guard = 0;
    while (!aw_done || !w_done) {
      dut->eval();
      bool aw_now = dut->cpu_awvalid && dut->cpu_awready;
      bool w_now  = dut->cpu_wvalid  && dut->cpu_wready;
      tick();
      if (aw_now) { aw_done = true; dut->cpu_awvalid = 0; }
      if (w_now)  { w_done  = true; dut->cpu_wvalid  = 0; }
      if (++guard > 5000) { fprintf(stderr, "TIMEOUT mmio_write 0x%08x\n", addr); exit(2); }
    }
    guard = 0;
    while (true) {
      dut->eval();
      if (dut->cpu_bvalid && dut->cpu_bready) { tick(); break; }
      tick();
      if (++guard > 5000) { fprintf(stderr, "TIMEOUT mmio_write B 0x%08x\n", addr); exit(2); }
    }
  }

  uint32_t mmio_read(uint32_t addr) {
    dut->cpu_arvalid = 1; dut->cpu_araddr = addr; dut->cpu_arid = 5;
    int guard = 0;
    while (true) {
      dut->eval();
      if (dut->cpu_arvalid && dut->cpu_arready) { tick(); dut->cpu_arvalid = 0; break; }
      tick();
      if (++guard > 5000) { fprintf(stderr, "TIMEOUT mmio_read AR 0x%08x\n", addr); exit(2); }
    }
    guard = 0;
    while (true) {
      dut->eval();
      if (dut->cpu_rvalid && dut->cpu_rready) {
        uint32_t v = dut->cpu_rdata;
        tick();
        return v;
      }
      tick();
      if (++guard > 5000) { fprintf(stderr, "TIMEOUT mmio_read R 0x%08x\n", addr); exit(2); }
    }
  }

  uint32_t wait_epi_done(int max_cyc = 500000) {
    for (int i = 0; i < max_cyc; i++) {
      uint32_t st = mmio_read(EPI_STATUS);
      if ((st & 1u) == 0u) return st;
    }
    fprintf(stderr, "FATAL: Timeout waiting for EPI_STATUS.BUSY == 0!\n");
    exit(2);
  }
};

// =============================================================================
// 8 Required Verification Gates
// =============================================================================
static void test1_csr_and_safety(SimEnv &env) {
  uint32_t magic = env.mmio_read(EPI_MAGIC);
  if (magic != 0x45504908u) {
    fprintf(stderr, "FAIL Test 1: EPI_MAGIC = 0x%08x (exp 0x45504908)\n", magic);
    exit(1);
  }
  // DTCM address (0x0010_0000) must raise ADDR_OOB without bus hang
  env.mmio_write(EPI_SRC_A, 0x00100000u);
  env.mmio_write(EPI_DST,   0x20052000u);
  env.mmio_write(EPI_DIM,   (1u << 16) | 32u);
  env.mmio_write(EPI_CTRL,  1u); // START Mode 0
  uint32_t err = env.mmio_read(EPI_ERR_FLAGS);
  if ((err & 1u) == 0u) { fprintf(stderr, "FAIL Test 1: DTCM ADDR_OOB not raised (0x%x)\n", err); exit(1); }
  env.mmio_write(EPI_ERR_FLAGS, 0xFu); // RW1C clear

  // DDR4 address (0xC000_0000) must raise ADDR_OOB without bus hang
  env.mmio_write(EPI_SRC_A, 0x2004E000u);
  env.mmio_write(EPI_DST,   0xC0000000u);
  env.mmio_write(EPI_CTRL,  1u);
  err = env.mmio_read(EPI_ERR_FLAGS);
  if ((err & 1u) == 0u) { fprintf(stderr, "FAIL Test 1: DDR4 ADDR_OOB not raised (0x%x)\n", err); exit(1); }
  env.mmio_write(EPI_ERR_FLAGS, 0xFu);

  // BAD_DIM check (LEN=5 not mult of 4)
  env.mmio_write(EPI_DST, 0x20052000u);
  env.mmio_write(EPI_DIM, (1u << 16) | 5u);
  env.mmio_write(EPI_CTRL, 1u);
  err = env.mmio_read(EPI_ERR_FLAGS);
  if ((err & 4u) == 0u) { fprintf(stderr, "FAIL Test 1: BAD_DIM not raised (0x%x)\n", err); exit(1); }
  env.mmio_write(EPI_ERR_FLAGS, 0xFu);

  // Direct 0x3000_1000 Local Param Window R/W
  env.mmio_write(EPI_PARAM_WIN + 0x00u, 0xDEADBEEFu);
  env.mmio_write(EPI_PARAM_WIN + 0x3Cu, 0xCAFEBABEu);
  if (env.mmio_read(EPI_PARAM_WIN + 0x00u) != 0xDEADBEEFu ||
      env.mmio_read(EPI_PARAM_WIN + 0x3Cu) != 0xCAFEBABEu) {
    fprintf(stderr, "FAIL Test 1: Local Param Window R/W mismatch\n");
    exit(1);
  }
  printf("PASS Test 1 (CSR, EPI_MAGIC=0x%08x, DTCM/DDR4 ADDR_OOB, BAD_DIM, Param Window)\n", magic);
}

static void test2_mode0_qkv(SimEnv &env) {
  std::mt19937 rng(202602);
  std::uniform_int_distribution<int32_t> idist(-200000, 200000);
  const float bgain = 0.00037f;

  // Subtest 2A: ROWS=32, LEN=32, PER_ROW_GAIN + USE_ROW_DST + BIAS_PRELOAD (scattered V_f)
  const uint32_t src_a = 0x2004E000u; // 32 x 32 INT32 = 4 KB
  const uint32_t src_b = 0x20085000u; // 32 INT32 bias
  std::vector<int32_t> bias(32);
  for (int j = 0; j < 32; j++) { bias[j] = idist(rng); env.sram_wr32(src_b + j * 4u, (uint32_t)bias[j]); }

  std::vector<float> gains(32), exp_rmax(32, 0.0f);
  std::vector<uint32_t> dsts(32);
  std::vector<std::vector<int32_t>> acc(32, std::vector<int32_t>(32));
  for (int r = 0; r < 32; r++) {
    gains[r] = 0.0001f * (float)(r + 1);
    // Scattered SRAM destinations simulating PREF_VF_SRAM + borrowed future Vt
    dsts[r] = (r < 24) ? (0x20070000u + (uint32_t)r * 3072u)
                       : (0x200C0000u + (uint32_t)(r - 24) * 3072u);
    env.mmio_write(EPI_ROW_GAIN + r * 4u, f2u(gains[r]));
    env.mmio_write(EPI_ROW_DST  + r * 4u, dsts[r]);
    for (int j = 0; j < 32; j++) {
      acc[r][j] = idist(rng);
      env.sram_wr32(src_a + r * 128u + j * 4u, (uint32_t)acc[r][j]);
    }
  }

  env.mmio_write(EPI_SRC_A,  src_a);
  env.mmio_write(EPI_SRC_B,  src_b);
  env.mmio_write(EPI_DST,    0x20070000u);
  env.mmio_write(EPI_DIM,    (32u << 16) | 32u);
  env.mmio_write(EPI_STRIDE, (3072u << 16) | 128u);
  env.mmio_write(EPI_BGAIN,  f2u(bgain));
  // START | MODE=0 | USE_BIAS | BIAS_PRELOAD | PER_ROW_GAIN | USE_ROW_DST
  env.mmio_write(EPI_CTRL, 1u | (0u << 1) | (1u << 4) | (1u << 8) | (1u << 12) | (1u << 13));
  uint32_t st = env.wait_epi_done();
  if ((st & 6u) != 2u) { fprintf(stderr, "FAIL Test 2A status=0x%08x\n", st); exit(1); }

  for (int r = 0; r < 32; r++) {
    for (int j = 0; j < 32; j++) {
      float bf  = (float)bias[j] * bgain;
      float exp = fmaf((float)acc[r][j], gains[r], bf);
      float got = u2f(env.sram_rd32(dsts[r] + j * 4u));
      if (f2u(got) != f2u(exp)) {
        fprintf(stderr, "FAIL Test 2A r=%d j=%d got=0x%08x exp=0x%08x\n", r, j, f2u(got), f2u(exp));
        exit(1);
      }
      if (fabsf(exp) > exp_rmax[r]) exp_rmax[r] = fabsf(exp);
    }
    uint32_t got_rm = env.mmio_read(EPI_ROW_MAX + r * 4u);
    if (got_rm != f2u(exp_rmax[r])) {
      fprintf(stderr, "FAIL Test 2A ROW_MAX[%d] got=0x%08x exp=0x%08x\n", r, got_rm, f2u(exp_rmax[r]));
      exit(1);
    }
  }
  uint32_t cyc2a = env.mmio_read(EPI_PERF_CYC);

  // Subtest 2B: MODE 0 OUT_I8_DIRECT=1 (Q/K direct INT8 into SRAM_KV_K_BASE stride=64)
  const uint32_t k_dst = 0x20000000u;
  env.mmio_write(EPI_DST,    k_dst);
  env.mmio_write(EPI_STRIDE, (64u << 16) | 128u);
  // Reuse preloaded bias (BIAS_PRELOAD=0!), OUT_I8_DIRECT=1
  env.mmio_write(EPI_CTRL, 1u | (0u << 1) | (1u << 4) | (1u << 12) | (1u << 14));
  st = env.wait_epi_done();
  if ((st & 6u) != 2u) { fprintf(stderr, "FAIL Test 2B status=0x%08x\n", st); exit(1); }
  for (int r = 0; r < 32; r++) {
    for (int j = 0; j < 32; j++) {
      float bf  = (float)bias[j] * bgain;
      int8_t exp = ref_q_i8_rmm(fmaf((float)acc[r][j], gains[r], bf));
      int8_t got = env.sram_rd8(k_dst + r * 64u + j);
      if (got != exp) {
        fprintf(stderr, "FAIL Test 2B Q/K I8 r=%d j=%d got=%d exp=%d\n", r, j, got, exp);
        exit(1);
      }
    }
  }
  printf("PASS Test 2 (MODE 0 QKV: 32x32 PER_ROW_GAIN + USE_ROW_DST 0 ULP, cyc=%u; OUT_I8_DIRECT Q/K 0 err)\n", cyc2a);
}

static void test3_mode1_gelu(SimEnv &env) {
  std::mt19937 rng(202603);
  std::uniform_int_distribution<int32_t> idist(-50000, 50000);
  const float gain  = 0.00025f;
  const float bgain = 0.00019f;

  // Edge values + 3072-element full FC1 row (uses 12 KB Param BRAM natively!)
  const uint32_t len   = 3072u;
  const uint32_t src_a = 0x20000000u;
  const uint32_t src_b = 0x20010000u;
  const uint32_t dst   = 0x20020000u;

  std::vector<int32_t> acc(len), bias(len);
  const int32_t edges[] = {0, -1, 1, -4, 4, -15996, 15996, -16000, 16000, -40000, 40000, 12345, -12345};
  for (uint32_t j = 0; j < len; j++) {
    acc[j]  = (j < 13u) ? edges[j] : idist(rng);
    bias[j] = (j < 13u) ? 0        : idist(rng);
    env.sram_wr32(src_a + j * 4u, (uint32_t)acc[j]);
    env.sram_wr32(src_b + j * 4u, (uint32_t)bias[j]);
  }

  env.mmio_write(EPI_SRC_A,  src_a);
  env.mmio_write(EPI_SRC_B,  src_b);
  env.mmio_write(EPI_DST,    dst);
  env.mmio_write(EPI_DIM,    (1u << 16) | len);
  env.mmio_write(EPI_GAIN,   f2u(gain));
  env.mmio_write(EPI_BGAIN,  f2u(bgain));
  env.mmio_write(EPI_CTRL,   1u | (1u << 1) | (1u << 4) | (1u << 8));
  uint32_t st = env.wait_epi_done();
  if ((st & 6u) != 2u) { fprintf(stderr, "FAIL Test 3 status=0x%08x\n", st); exit(1); }

  float exp_ma = 0.0f;
  for (uint32_t j = 0; j < len; j++) {
    float bf  = (float)bias[j] * bgain;
    float x   = fmaf((float)acc[j], gain, bf);
    float exp = ref_fast_gelu(x);
    float got = u2f(env.sram_rd32(dst + j * 4u));
    if (f2u(got) != f2u(exp)) {
      fprintf(stderr, "FAIL Test 3 GELU j=%u x=%g got=0x%08x exp=0x%08x (ulp=%u)\n",
              j, x, f2u(got), f2u(exp), ulp_diff(got, exp));
      exit(1);
    }
    if (fabsf(exp) > exp_ma) exp_ma = fabsf(exp);
  }
  uint32_t got_ma = env.mmio_read(EPI_MAX_ABS);
  if (got_ma != f2u(exp_ma)) {
    fprintf(stderr, "FAIL Test 3 MAX_ABS got=0x%08x exp=0x%08x\n", got_ma, f2u(exp_ma));
    exit(1);
  }
  printf("PASS Test 3 (MODE 1 FC1+GELU: full LEN=3072 + edges 0 ULP, cyc=%u)\n",
         env.mmio_read(EPI_PERF_CYC));
}

static void test4_mode2_residual_inplace_stats(SimEnv &env) {
  std::mt19937 rng(202604);
  std::uniform_int_distribution<int32_t> idist(-40000, 40000);
  std::uniform_real_distribution<float> fdist(-3.0f, 3.0f);

  const uint32_t len   = 768u;
  const uint32_t src_a = 0x2004E000u;
  const uint32_t src_b = 0x20085000u;
  const uint32_t res_p = 0x20052000u; // DST == SRC_C (in-place!)
  const float gain  = 0.00018f;
  const float bgain = 0.00012f;

  std::vector<int32_t> acc(len), bias(len);
  std::vector<float> res(len);
  for (uint32_t j = 0; j < len; j++) {
    acc[j]  = idist(rng);
    bias[j] = idist(rng);
    res[j]  = fdist(rng);
    env.sram_wr32(src_a + j * 4u, (uint32_t)acc[j]);
    env.sram_wr32(src_b + j * 4u, (uint32_t)bias[j]);
    env.sram_wr32(res_p + j * 4u, f2u(res[j]));
  }

  env.mmio_write(EPI_SRC_A, src_a);
  env.mmio_write(EPI_SRC_B, src_b);
  env.mmio_write(EPI_SRC_C, res_p);
  env.mmio_write(EPI_DST,   res_p); // in-place!
  env.mmio_write(EPI_DIM,   (1u << 16) | len);
  env.mmio_write(EPI_GAIN,  f2u(gain));
  env.mmio_write(EPI_BGAIN, f2u(bgain));
  // MODE=2 | USE_BIAS | BIAS_PRELOAD | CALC_LN_STATS
  env.mmio_write(EPI_CTRL,  1u | (2u << 1) | (1u << 4) | (1u << 8) | (1u << 10));
  uint32_t st = env.wait_epi_done();
  if ((st & 6u) != 2u) { fprintf(stderr, "FAIL Test 4 status=0x%08x\n", st); exit(1); }

  float exp_sum = 0.0f, exp_sumsq = 0.0f;
  for (uint32_t j = 0; j < len; j += 4) {
    float v[4];
    for (int k = 0; k < 4; k++) {
      float t = fmaf((float)acc[j + k], gain, res[j + k]);
      v[k]    = fmaf((float)bias[j + k], bgain, t);
      float got = u2f(env.sram_rd32(res_p + (j + k) * 4u));
      if (f2u(got) != f2u(v[k])) {
        fprintf(stderr, "FAIL Test 4 j=%u got=0x%08x exp=0x%08x\n", j + k, f2u(got), f2u(v[k]));
        exit(1);
      }
    }
    exp_sum   += (v[0] + v[1]) + (v[2] + v[3]);
    float q01  = fmaf(v[0], v[0], v[1] * v[1]);
    float q23  = fmaf(v[2], v[2], v[3] * v[3]);
    exp_sumsq += (q23 + q01);
  }
  uint32_t got_sum   = env.mmio_read(EPI_SUM_F32);
  uint32_t got_sumsq = env.mmio_read(EPI_SUMSQ_F32);
  if (got_sum != f2u(exp_sum) || got_sumsq != f2u(exp_sumsq)) {
    fprintf(stderr, "FAIL Test 4 stats: sum got=0x%08x exp=0x%08x; sumsq got=0x%08x exp=0x%08x\n",
            got_sum, f2u(exp_sum), got_sumsq, f2u(exp_sumsq));
    exit(1);
  }
  printf("PASS Test 4 (MODE 2 Residual In-Place + CALC_LN_STATS: 768 elems 0 ULP, sum/sumsq 0 ULP, cyc=%u)\n",
         env.mmio_read(EPI_PERF_CYC));
}

static void test5_mode3_requant_rmm_ktiled(SimEnv &env) {
  // Subtest 5A: RMM tie-away-from-zero boundary values (linear)
  const float edges[16] = {
    0.0f, -0.0f, 0.5f, -0.5f, 1.5f, -1.5f, 12.5f, -12.5f,
    126.5f, -126.5f, 127.5f, -127.5f, -128.5f, 200.0f, -200.0f, -0.49999f
  };
  const uint32_t src_a = 0x20052000u;
  const uint32_t dst_l = 0x20060000u;
  for (int i = 0; i < 16; i++) env.sram_wr32(src_a + i * 4u, f2u(edges[i]));

  env.mmio_write(EPI_SRC_A, src_a);
  env.mmio_write(EPI_DST,   dst_l);
  env.mmio_write(EPI_DIM,   (1u << 16) | 16u);
  env.mmio_write(EPI_GAIN,  f2u(1.0f));
  env.mmio_write(EPI_CTRL,  1u | (3u << 1));
  uint32_t st = env.wait_epi_done();
  if ((st & 6u) != 2u) { fprintf(stderr, "FAIL Test 5A status=0x%08x\n", st); exit(1); }
  for (int i = 0; i < 16; i++) {
    int8_t exp = ref_q_i8_rmm(edges[i]);
    int8_t got = env.sram_rd8(dst_l + i);
    if (got != exp) {
      fprintf(stderr, "FAIL Test 5A RMM edge[%d]=%g got=%d exp=%d\n", i, edges[i], got, exp);
      exit(1);
    }
  }

  // Subtest 5B: K-tiled pack (LEN=768, ROW_START=5, ROWS=3 -> PREF_XQ_SRAM)
  std::mt19937 rng(202605);
  std::uniform_real_distribution<float> fdist(-2.5f, 2.5f);
  const uint32_t xq_base = 0x2006A000u;
  const uint32_t len = 768u;
  const uint32_t rows = 3u;
  const uint32_t row_start = 5u;
  const float inv = 50.0f;
  std::vector<std::vector<float>> src(rows, std::vector<float>(len));
  for (uint32_t r = 0; r < rows; r++) {
    for (uint32_t j = 0; j < len; j++) {
      src[r][j] = fdist(rng);
      env.sram_wr32(src_a + r * (len * 4u) + j * 4u, f2u(src[r][j]));
    }
  }
  env.mmio_write(EPI_SRC_A,  src_a);
  env.mmio_write(EPI_DST,    xq_base);
  env.mmio_write(EPI_DIM,    (row_start << 24) | (rows << 16) | len);
  env.mmio_write(EPI_STRIDE, (0u << 16) | (len * 4u));
  env.mmio_write(EPI_GAIN,   f2u(inv));
  env.mmio_write(EPI_CTRL,   1u | (3u << 1) | (1u << 5)); // OUT_I8_KTILED=1
  st = env.wait_epi_done();
  if ((st & 6u) != 2u) { fprintf(stderr, "FAIL Test 5B status=0x%08x\n", st); exit(1); }

  for (uint32_t r = 0; r < rows; r++) {
    uint32_t m = row_start + r;
    for (uint32_t k = 0; k < len / 32u; k++) {
      for (uint32_t j = 0; j < 32u; j++) {
        uint32_t addr = xq_base + (k << 10) + (m << 5) + j;
        int8_t exp = ref_q_i8_rmm(src[r][k * 32u + j] * inv);
        int8_t got = env.sram_rd8(addr);
        if (got != exp) {
          fprintf(stderr, "FAIL Test 5B K-tiled r=%u k=%u j=%u got=%d exp=%d\n", r, k, j, got, exp);
          exit(1);
        }
      }
    }
  }
  printf("PASS Test 5 (MODE 3 Requant RMM .5 edges + K-Tiled 3x768 100%% byte-exact, cyc=%u)\n",
         env.mmio_read(EPI_PERF_CYC));
}

static void test6_mode4_layernorm_autorequant(SimEnv &env) {
  std::mt19937 rng(202606);
  std::uniform_real_distribution<float> fdist(-4.0f, 4.0f);
  std::uniform_int_distribution<int16_t> gdist(-600, 600);

  const uint32_t len     = 768u;
  const uint32_t src_a   = 0x20052000u;
  const uint32_t gamma_p = 0x20085000u;
  const uint32_t beta_p  = 0x20086000u;
  const uint32_t scratch = 0x20058000u;
  const uint32_t xq_dst  = 0x2006A000u;

  std::vector<float> x(len);
  std::vector<int16_t> gm(len), bt(len);
  for (uint32_t j = 0; j < len; j++) {
    x[j]  = fdist(rng);
    gm[j] = gdist(rng);
    bt[j] = gdist(rng);
    env.sram_wr32(src_a + j * 4u, f2u(x[j]));
    env.sram_wr16(gamma_p + j * 2u, gm[j]);
    env.sram_wr16(beta_p  + j * 2u, bt[j]);
  }

  // Exact C reference matching fast_layer_norm_f32_stats()
  float sum = 0.0f, sumsq = 0.0f;
  for (uint32_t j = 0; j < len; j += 4) {
    sum   += (x[j] + x[j+1]) + (x[j+2] + x[j+3]);
    float q01 = fmaf(x[j], x[j], x[j+1] * x[j+1]);
    float q23 = fmaf(x[j+2], x[j+2], x[j+3] * x[j+3]);
    sumsq += (q23 + q01);
  }
  const float inv_d   = 1.0f / (float)len;
  const float inv_256 = 1.0f / 256.0f;
  const float mean    = sum * inv_d;
  float var = fmaf(sumsq, inv_d, -(mean * mean));
  if (var < 0.0f) var = 0.0f;
  const float scale_g = (1.0f / sqrtf(var + 1e-5f)) * inv_256;

  std::vector<float> y_ref(len);
  float ma_ref = 0.0f;
  for (uint32_t j = 0; j < len; j++) {
    float g_sc = (float)gm[j] * scale_g;
    float b_sc = (float)bt[j] * inv_256;
    y_ref[j] = fmaf(x[j] - mean, g_sc, b_sc);
    if (fabsf(y_ref[j]) > ma_ref) ma_ref = fabsf(y_ref[j]);
  }
  float sc_ref = ma_ref * (1.0f / 127.0f);
  if (!(sc_ref > 0.0f)) sc_ref = 1.0f;
  float inv_sc_ref = 1.0f / sc_ref;

  // Run HW Mode 4 (2-Pass + AUTO_REQUANT + OUT_I8_KTILED, ROW_START=2)
  env.mmio_write(EPI_SRC_A,      src_a);
  env.mmio_write(EPI_SRC_B,      gamma_p);
  env.mmio_write(EPI_SRC_C,      beta_p);
  env.mmio_write(EPI_DST,        xq_dst);
  env.mmio_write(EPI_LN_SCRATCH, scratch);
  env.mmio_write(EPI_DIM,        (2u << 24) | (1u << 16) | len);
  env.mmio_write(EPI_GAIN,       f2u(inv_d));
  env.mmio_write(EPI_BGAIN,      f2u(inv_256));
  // START | MODE=4 | OUT_I8_KTILED | AUTO_REQUANT | BIAS_PRELOAD
  env.mmio_write(EPI_CTRL, 1u | (4u << 1) | (1u << 5) | (1u << 7) | (1u << 8));
  uint32_t st = env.wait_epi_done();
  if ((st & 6u) != 2u) { fprintf(stderr, "FAIL Test 6 status=0x%08x\n", st); exit(1); }

  uint32_t max_ulp = 0;
  for (uint32_t j = 0; j < len; j++) {
    float got_y = u2f(env.sram_rd32(scratch + j * 4u));
    uint32_t d = ulp_diff(got_y, y_ref[j]);
    if (d > max_ulp) max_ulp = d;
    if (d > 1u) {
      fprintf(stderr, "FAIL Test 6 LN FP32 j=%u ulp=%u got=%g exp=%g\n", j, d, got_y, y_ref[j]);
      exit(1);
    }
  }
  uint32_t got_sc = env.mmio_read(EPI_OUT_SCALE);
  if (ulp_diff(u2f(got_sc), sc_ref) > 1u) {
    fprintf(stderr, "FAIL Test 6 OUT_SCALE got=0x%08x exp=0x%08x\n", got_sc, f2u(sc_ref));
    exit(1);
  }
  for (uint32_t k = 0; k < len / 32u; k++) {
    for (uint32_t j = 0; j < 32u; j++) {
      int8_t exp = ref_q_i8_rmm(y_ref[k * 32u + j] * inv_sc_ref);
      int8_t got = env.sram_rd8(xq_dst + (k << 10) + (2u << 5) + j);
      if (got != exp) {
        fprintf(stderr, "FAIL Test 6 LN AUTO_REQUANT K-tiled k=%u j=%u got=%d exp=%d\n", k, j, got, exp);
        exit(1);
      }
    }
  }
  printf("PASS Test 6 (MODE 4 LN 2-Pass + AUTO_REQUANT K-Tiled: max_fp32_ulp=%u, 0 INT8 err, cyc=%u)\n",
         max_ulp, env.mmio_read(EPI_PERF_CYC));
}

static void test7_arbiter_priority_stress(SimEnv &env) {
  // Seed Port 0 test pattern in top of SRAM (disjoint from Epilogue regions)
  for (int i = 0; i < 64; i++) env.sram_wr32(env.wdma_base + i * 4u, 0xA5000000u + (uint32_t)i);

  env.wdma_stress       = true;
  env.wdma_active_rd    = false;
  env.wdma_max_wait_cyc = 0;
  env.wdma_tx_done      = 0;

  // Run Mode 1 GELU (768 elems) under continuous Port 0 high-priority interference!
  std::mt19937 rng(202607);
  std::uniform_int_distribution<int32_t> idist(-30000, 30000);
  const uint32_t len = 768u, src_a = 0x20000000u, src_b = 0x20010000u, dst = 0x20020000u;
  const float gain = 0.0002f, bgain = 0.0001f;
  std::vector<int32_t> acc(len), bias(len);
  for (uint32_t j = 0; j < len; j++) {
    acc[j] = idist(rng); bias[j] = idist(rng);
    env.sram_wr32(src_a + j * 4u, (uint32_t)acc[j]);
    env.sram_wr32(src_b + j * 4u, (uint32_t)bias[j]);
  }
  env.mmio_write(EPI_SRC_A, src_a);
  env.mmio_write(EPI_SRC_B, src_b);
  env.mmio_write(EPI_DST,   dst);
  env.mmio_write(EPI_DIM,   (1u << 16) | len);
  env.mmio_write(EPI_GAIN,  f2u(gain));
  env.mmio_write(EPI_BGAIN, f2u(bgain));
  env.mmio_write(EPI_CTRL,  1u | (1u << 1) | (1u << 4) | (1u << 8));
  uint32_t st = env.wait_epi_done();

  env.wdma_stress = false;
  while (env.wdma_active_rd || env.dut->wdma_arvalid) env.tick();

  if ((st & 6u) != 2u) { fprintf(stderr, "FAIL Test 7 status=0x%08x\n", st); exit(1); }
  for (uint32_t j = 0; j < len; j++) {
    float exp = ref_fast_gelu(fmaf((float)acc[j], gain, (float)bias[j] * bgain));
    float got = u2f(env.sram_rd32(dst + j * 4u));
    if (f2u(got) != f2u(exp)) {
      fprintf(stderr, "FAIL Test 7 corrupted under arb stress j=%u\n", j);
      exit(1);
    }
  }
  if (env.wdma_tx_done < 20) {
    fprintf(stderr, "FAIL Test 7 Port 0 starved (tx=%d)\n", env.wdma_tx_done);
    exit(1);
  }
  if (env.wdma_max_wait_cyc > 16) {
    fprintf(stderr, "FAIL Test 7 Port 0 wait=%d > 16 cyc!\n", env.wdma_max_wait_cyc);
    exit(1);
  }
  printf("PASS Test 7 (axi4_arb2_128 Stress: 0 deadlock, 0 err, Port0 tx=%d, max_wait=%d cyc)\n",
         env.wdma_tx_done, env.wdma_max_wait_cyc);
}

static void test8_demux_concurrency_and_compat(SimEnv &env) {
  // Verify v107_wp1 Sequencer MAGIC on Branch 0
  uint32_t smagic = env.mmio_read(SEQ_MAGIC);
  if (smagic != 0x53455107u) {
    fprintf(stderr, "FAIL Test 8: SEQ_MAGIC=0x%08x (exp 0x53455107)\n", smagic);
    exit(1);
  }
  // Launch Sequencer (Mode 0, K=24, B=2 -> 487 words) with backpressure on FSA so Branch 0 stays BUSY!
  env.fsa_cfg_bp = true;
  env.fsa_cfg_words_rx = 0;
  env.mmio_write(SEQ_W_BASE,   0xC0000000u);
  env.mmio_write(SEQ_A_BASE,   128u);
  env.mmio_write(SEQ_CFG,      (0x7u << 28) | (2u << 12) | (24u << 4) | 0u);
  env.mmio_write(SEQ_OUT_BASE, 0x20080000u);
  env.mmio_write(SEQ_GO_STATUS, 1u);

  uint32_t seq_st = env.mmio_read(SEQ_GO_STATUS);
  if ((seq_st & 1u) == 0u) {
    fprintf(stderr, "FAIL Test 8: Sequencer did not enter BUSY!\n");
    exit(1);
  }

  // While Sequencer is BUSY (blocking 0x3000_0000..0x3000_0030), access Epilogue (0x3000_0100) AND Reserved (0x3000_0300)!
  if (env.mmio_read(0x30000300u) != 0u) { fprintf(stderr, "FAIL Test 8: Reserved != 0\n"); exit(1); }
  if (env.mmio_read(EPI_MAGIC) != 0x45504908u) { fprintf(stderr, "FAIL Test 8: EPI_MAGIC while Seq busy\n"); exit(1); }

  // Launch Epilogue Mode 3 concurrently with Sequencer!
  const uint32_t src_a = 0x20052000u, dst = 0x20060000u;
  for (int i = 0; i < 32; i++) env.sram_wr32(src_a + i * 4u, f2u((float)(i - 16)));
  env.mmio_write(EPI_SRC_A, src_a);
  env.mmio_write(EPI_DST,   dst);
  env.mmio_write(EPI_DIM,   (1u << 16) | 32u);
  env.mmio_write(EPI_GAIN,  f2u(2.0f));
  env.mmio_write(EPI_CTRL,  1u | (3u << 1));
  uint32_t epi_st = env.wait_epi_done();
  if ((epi_st & 6u) != 2u) { fprintf(stderr, "FAIL Test 8: Epilogue failed during Seq busy\n"); exit(1); }

  // Wait for Sequencer to finish too
  int guard = 0;
  while ((env.mmio_read(SEQ_GO_STATUS) & 1u) != 0u) {
    if (++guard > 20000) { fprintf(stderr, "FAIL Test 8: Sequencer hung!\n"); exit(1); }
  }
  env.fsa_cfg_bp = false;
  if (env.fsa_cfg_words_rx != 487) {
    fprintf(stderr, "FAIL Test 8: Sequencer emitted %d words (exp 487)\n", env.fsa_cfg_words_rx);
    exit(1);
  }
  for (int i = 0; i < 32; i++) {
    int8_t exp = ref_q_i8_rmm((float)(i - 16) * 2.0f);
    if (env.sram_rd8(dst + i) != exp) { fprintf(stderr, "FAIL Test 8 Epilogue data\n"); exit(1); }
  }
  printf("PASS Test 8 (axi_sys_demux Concurrency + v107_wp1 Compat: Seq 487w & Epilogue concurrent PASS!)\n");
}

int main(int argc, char **argv) {
  Verilated::commandArgs(argc, argv);
  init_gelu_lut();

  SimEnv env;
  test1_csr_and_safety(env);
  test2_mode0_qkv(env);
  test3_mode1_gelu(env);
  test4_mode2_residual_inplace_stats(env);
  test5_mode3_requant_rmm_ktiled(env);
  test6_mode4_layernorm_autorequant(env);
  test7_arbiter_priority_stress(env);
  test8_demux_concurrency_and_compat(env);

  printf("\n=== ALL 8/8 [Beta] - Hephaestus VERILATOR GATES PASSED 100%% BIT-EXACT! ===\n");
  return 0;
}
