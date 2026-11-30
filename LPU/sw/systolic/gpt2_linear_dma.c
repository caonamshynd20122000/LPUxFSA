/*
 * gpt2_linear_dma.c -- systolic_wl_fc() integration test with use_dma=2.
 *
 * Same 8-case test matrix as gpt2_linear_wl.c, but initialises the
 * weight_loader with use_dma=2 so all data movement uses the DMA engine:
 *   SRAM → WEIGHT_SRAM          (DMA, fills Phase A weight tile)
 *   SRAM → IFMAP_SRAM           (DMA, fills Phase B input tile)
 *   OUTPUT_SRAM → SRAM          (DMA, drains Phase C result tile)
 *
 * COSIM SUPPORT
 * -------------
 * Runs in cosim_gpt2_sim.  All DMA-source/dest buffers are placed in main
 * SRAM (0x20300000) rather than DTCM.  The DMA TLM master port in cosim
 * cannot access CPU-internal DTCM; SRAM is reachable via Xbar.dma_socket().
 * FPGA: DTCM and SRAM are both DMA-accessible; SRAM placement is equivalent.
 *
 * PREREQUISITES
 * -------------
 *   1. CrossbarConfig.scala: "systolic" present in DMA connections (fixed).
 *   2. axi_systolic_wrapper.sv: s_axi_awready gated on state_out == ST_IDLE.
 *   3. Systolic STATUS register (0x30000004) readable by DMA engine.
 *
 * BUILD
 *   bazel build //sw/systolic:gpt2_linear_dma
 *
 * EXPECTED OUTPUT (cosim / FPGA)
 *   Test 1 (M= 1 K=32 N=32 1x1x1 P1): PASS  (32 / 32)
 *   Test 2 (M= 1 K=64 N=32 1x2x1 P1): PASS  (32 / 32)
 *   Test 3 (M= 1 K=32 N=64 1x1x2 P1): PASS  (64 / 64)
 *   Test 4 (M= 1 K=64 N=64 1x2x2 P1): PASS  (64 / 64)
 *   Test 5 (M= 1 K=64 N=64 1x2x2 P2): PASS  (64 / 64)
 *   Test 6 (M= 1 K=64 N=64 1x2x2 P3): PASS  (64 / 64)
 *   Test 7 (M=32 K=64 N=64 1x2x2 P1): PASS  (2048 / 2048)
 *   Test 8 (M=33 K=64 N=64 2x2x2 P1): PASS  (2112 / 2112)
 *   === ALL TESTS PASSED ===
 *
 * SIMULATOR-OBSERVABLE SYMBOLS
 *   heartbeat   -- phase marker: 0xAA=init, 0x01=loader init,
 *                  0xN0=test N starting, 0xN4=test N done, 0xFF=all done
 *   test_result -- 0=all pass, 1=one or more fail, -1=not yet set
 */

#include <stdint.h>
#include <stdio.h>

#include "weight_loader.h"

/* =========================================================================
 * Buffer dimensions -- sized for the largest test (M=33, K=64, N=64)
 * ========================================================================= */

#define MAX_K  64
#define MAX_N  64
#define MAX_M  33

/* =========================================================================
 * Buffers in main SRAM so DMA master can reach them in cosim (DTCM is
 * CPU-internal and unreachable via the TLM bus).  SRAM window: 512 KB at
 * 0x20000000.  Base at +64 KB (0x20010000); dma_sram_test.c uses 0x20001000.
 * Total footprint: ~38 KB, well within 512 KB.
 *
 * Layout (byte offsets from SRAM_DMA_BASE):
 *   +0x0000  w_rowmaj  (MAX_K*MAX_N = 4096 B)
 *   +0x1000  w_tiled   (MAX_K*MAX_N = 4096 B)
 *   +0x2000  a_buf     (MAX_M*MAX_K = 2112 B, padded to 0x1000)
 *   +0x3000  y_hw      (MAX_M*MAX_N*4 = 8448 B, padded to 0x2200)
 *   +0x5200  y_ref     (MAX_M*MAX_N*4 = 8448 B, padded to 0x2200)
 *   +0x7400  wl_stage0   (SYSTOLIC_N^2 = 1024 B, 32-byte aligned)
 *   +0x7800  wl_stage1   (1024 B, 32-byte aligned)
 *   +0x8000  wl_desc_sram (wl_dma_desc_t, 32 B, 32-byte aligned)
 *   +0x8020  a_tile_sram  (SYSTOLIC_N^2 = 1024 B, 4-byte aligned)  ← Phase B DMA src
 *   +0x8420  c_tile_sram  (SYSTOLIC_N^2 × 4 = 4096 B, 4-byte aligned) ← Phase C DMA dst
 * ========================================================================= */

#define SRAM_DMA_BASE  0x20010000u

static int8_t  * const w_rowmaj  = (int8_t  *)(SRAM_DMA_BASE + 0x0000u);
static int8_t  * const w_tiled   = (int8_t  *)(SRAM_DMA_BASE + 0x1000u);
static int8_t  * const a_buf     = (int8_t  *)(SRAM_DMA_BASE + 0x2000u);
static int32_t * const y_hw      = (int32_t *)(SRAM_DMA_BASE + 0x3000u);
static int32_t * const y_ref     = (int32_t *)(SRAM_DMA_BASE + 0x5200u);
static int8_t  * const wl_stage0 = (int8_t  *)(SRAM_DMA_BASE + 0x7400u);
static int8_t  * const wl_stage1 = (int8_t  *)(SRAM_DMA_BASE + 0x7800u);
/* DMA descriptor — must be in SRAM so DMA RTL can fetch it via TLM bus */
static wl_dma_desc_t * const wl_desc_sram =
    (wl_dma_desc_t *)(SRAM_DMA_BASE + 0x8000u);
/* DMA tile buffers — must be in SRAM so DMA master can read/write them.
 * Stack-allocated a_tile/c_tile in systolic_wl_fc live in DTCM which the
 * DMA TLM master cannot reach in cosim.  FPGA: not needed (DTCM accessible). */
static int8_t  * const a_tile_sram =
    (int8_t  *)(SRAM_DMA_BASE + 0x8020u);  /* 1 KB — Phase B DMA source */
static int32_t * const c_tile_sram =
    (int32_t *)(SRAM_DMA_BASE + 0x8420u);  /* 4 KB — Phase C DMA destination */
#ifdef WL_DMA_DIRECT_OUTPUT
/* WL_DMA_DIRECT_OUTPUT batched (M>1) drain: SYSTOLIC_N-entry descriptor chain
 * (32 × 32 B = 1024 B), 32-byte aligned, in SRAM so the DMA master can fetch it
 * (DTCM-resident statics are unreachable via the TLM bus in cosim).  Placed
 * after c_tile_sram (ends at +0x9420). */
static wl_dma_desc_t * const wl_desc_chain_sram =
    (wl_dma_desc_t *)(SRAM_DMA_BASE + 0x9420u);  /* 1 KB — Phase C DMA chain */
#endif

/* Simulator-observable status words */
volatile int32_t heartbeat   __attribute__((section(".data"), used)) = (int32_t)0xAA;
volatile int32_t test_result __attribute__((section(".data"), used)) = -1;

/* =========================================================================
 * CPU scalar reference: C[M][N] = A[M][K] x B[K][N], INT8 -> INT32
 * ========================================================================= */

static void scalar_matmul(const int8_t *a, const int8_t *b,
                           int32_t *c, int M, int K, int N)
{
    int m, k, n;
    for (m = 0; m < M; m++) {
        for (n = 0; n < N; n++) {
            int32_t acc = 0;
            for (k = 0; k < K; k++) {
                acc += (int32_t)a[m * K + k] * (int32_t)b[k * N + n];
            }
            c[m * N + n] = acc;
        }
    }
}

static void zero_buf(int32_t *buf, int count)
{
    int i;
    for (i = 0; i < count; i++) buf[i] = 0;
}

static int check_outputs(const int32_t *hw, const int32_t *ref,
                          int M, int N, const char *label)
{
    int m, n, errors = 0;
    for (m = 0; m < M; m++) {
        for (n = 0; n < N; n++) {
            int idx = m * N + n;
            if (hw[idx] != ref[idx]) {
                if (errors < 5)
                    printf("  MISMATCH [m=%d n=%d]: hw=%d ref=%d\n",
                           m, n, (int)hw[idx], (int)ref[idx]);
                errors++;
            }
        }
    }
    if (errors == 0) {
        printf("%s: PASS  (%d / %d)\n", label, M * N, M * N);
    } else {
        printf("%s: FAIL  (%d / %d)\n", label, M * N - errors, M * N);
    }
    return (errors == 0) ? 0 : 1;
}

typedef int8_t (*w_fn)(int k, int n);
typedef int8_t (*a_fn)(int m, int k);

static int8_t w_p1(int k, int n) { return (int8_t)(((k * 7 + n * 3) % 11) - 5); }
static int8_t a_p1(int m, int k) { (void)m; return (int8_t)((k % 7) - 3); }

static int8_t w_p2(int k, int n) { return (int8_t)(((k * 3 + n * 5) % 9) - 4); }
static int8_t a_p2(int m, int k) { (void)m; return (int8_t)((k % 5) - 2); }

static int8_t w_p3(int k, int n) { return (int8_t)(((k * 5 + n * 2) % 13) - 6); }
static int8_t a_p3(int m, int k) { return (int8_t)(((m * 5 + k * 3) % 13) - 6); }

static int run_test(const char *label, int M, int K, int N,
                    w_fn wfn, a_fn afn, int32_t phase)
{
    fc_layer_t layer;
    int k, n, m;

    heartbeat = phase;

    for (k = 0; k < K; k++)
        for (n = 0; n < N; n++)
            w_rowmaj[k * N + n] = wfn(k, n);

    for (m = 0; m < M; m++)
        for (k = 0; k < K; k++)
            a_buf[m * K + k] = afn(m, k);

    heartbeat = phase | 0x1;

    wl_pack_tiled(w_rowmaj, w_tiled, K, N);

    layer.ddr_base = (uint32_t)(uintptr_t)w_tiled;
    layer.K        = K;
    layer.N        = N;
    layer.scale    = 1.0f / 127.0f;

    heartbeat = phase | 0x2;

    scalar_matmul(a_buf, w_rowmaj, y_ref, M, K, N);

    heartbeat = phase | 0x3;

    /* v55 diagnostic: confirmed that the MMIO READ of SYSTOLIC_REG_STATUS hangs
     * on real FPGA (write completed, read never returns). v56: skip the
     * sw_reset entirely — on first boot, the systolic FSM is already in
     * ST_IDLE from POR reset, so the sw_reset is a nop on first test.
     * Goal: see whether the rest of the pipeline (DMA, wl_fc internals,
     * weight_sram/ifmap_sram/output_sram writes) progresses past this point. */
    printf("[%02x] SKIPPING systolic_sw_reset (v55 diagnostic showed STATUS read hangs)\n",
           (unsigned)(phase | 0x3));
    zero_buf(y_hw, M * N);
    printf("[%02x] wl_fc start (M=%d K=%d N=%d)\n",
           (unsigned)(phase | 0x3), M, K, N);
    systolic_wl_fc(&layer, a_buf, y_hw, M, K, N);
    printf("[%02x] wl_fc done\n", (unsigned)(phase | 0x4));

    heartbeat = phase | 0x4;

    return check_outputs(y_hw, y_ref, M, N, label);
}

int main(void)
{
    int total_fails = 0;

    printf("=== systolic_wl_fc DMA mode 2 integration test (FPGA) ===\n");
    printf("    staging: 0x%08x / 0x%08x\n\n",
           (unsigned)(uintptr_t)wl_stage0, (unsigned)(uintptr_t)wl_stage1);

    /* Initialise weight_loader with full DMA pipeline (use_dma=2).
     * Redirect DMA descriptor to SRAM — the DMA RTL fetches the descriptor
     * via its TLM master port, which cannot reach CPU-internal DTCM. */
    heartbeat = 0x01;
    weight_loader_set_desc_buf(wl_desc_sram);
#ifdef WL_DMA_DIRECT_OUTPUT
    weight_loader_set_desc_chain_buf(wl_desc_chain_sram);
#endif
    weight_loader_set_tile_bufs(a_tile_sram, c_tile_sram);
    weight_loader_init((uint32_t)(uintptr_t)wl_stage0,
                        (uint32_t)(uintptr_t)wl_stage1,
                        2 /* use_dma=2 */);

    total_fails += run_test(
        "Test 1 (M= 1 K=32 N=32 1x1x1 P1)", 1, 32, 32, w_p1, a_p1, 0x10);
    total_fails += run_test(
        "Test 2 (M= 1 K=64 N=32 1x2x1 P1)", 1, 64, 32, w_p1, a_p1, 0x20);
    total_fails += run_test(
        "Test 3 (M= 1 K=32 N=64 1x1x2 P1)", 1, 32, 64, w_p1, a_p1, 0x30);
    total_fails += run_test(
        "Test 4 (M= 1 K=64 N=64 1x2x2 P1)", 1, 64, 64, w_p1, a_p1, 0x40);
    total_fails += run_test(
        "Test 5 (M= 1 K=64 N=64 1x2x2 P2)", 1, 64, 64, w_p2, a_p2, 0x50);
    total_fails += run_test(
        "Test 6 (M= 1 K=64 N=64 1x2x2 P3)", 1, 64, 64, w_p3, a_p3, 0x60);
    total_fails += run_test(
        "Test 7 (M=32 K=64 N=64 1x2x2 P1)", 32, 64, 64, w_p1, a_p1, 0x70);
    total_fails += run_test(
        "Test 8 (M=33 K=64 N=64 2x2x2 P1)", 33, 64, 64, w_p1, a_p1, 0x80);

    printf("\n");
    if (total_fails == 0) {
        printf("=== ALL TESTS PASSED ===\n");
        test_result = 0;
    } else {
        printf("=== %d TEST(S) FAILED ===\n", total_fails);
        test_result = 1;
    }

    heartbeat = (int32_t)0xFF;

    /* v66 ILA-friendly post-test loop: re-run Test 1 forever so the ILA can
     * arm at any time and catch real DMA Phase C reads of OUTPUT_SRAM. The
     * v64 ROM finished too fast for the 10s Vivado arm sequence, leaving the
     * capture buffer in post-halt idle state (all probes 0). This loop keeps
     * the bus active indefinitely. UART has already printed the 8 test
     * results above, so functional verdict is preserved. */
    while (1) {
        run_test("LOOP T1 (M=1 K=32 N=32)", 1, 32, 32, w_p1, a_p1, 0x10);
    }
    /* Unreachable, but kept for compiler.
     * (Original SPI halt signal pathway — no longer triggered.) */
    asm volatile("wfi");
    while (1) asm volatile("nop");
    return (int)test_result;
}
