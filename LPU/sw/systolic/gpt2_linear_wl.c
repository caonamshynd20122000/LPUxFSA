/*
 * gpt2_linear_wl.c -- Comprehensive systolic_wl_fc() integration test.
 *
 * Run via cosim_gpt2_sim (real VAXISystolicWrapper RTL) to exercise the full
 * double-buffered tiling pipeline end-to-end.  Each test case compares every
 * output element from systolic_wl_fc() to a CPU scalar matmul reference.
 *
 * COVERAGE GOALS
 * --------------
 * Every branch of the systolic_wl_fc double-buffer loop must fire at least
 * once across the eight test cases:
 *
 *   Branch A -- "no prefetch ever":   1 tile total (tiles_n=1, tiles_k=1).
 *               The if(next_tj < tiles_n) guard is always false.
 *   Branch B -- "K-only prefetch":    tiles_k=2, tiles_n=1.
 *               Prefetch fires once; last tile skips.
 *   Branch C -- "N-carry wrap":       tiles_k=1, tiles_n=2.
 *               next_tk wraps to 0, next_tj advances.
 *   Branch D -- "K-wrap + N-advance": tiles_k=2, tiles_n=2 (4 tiles).
 *               Full two-level loop with both carry and wrap.
 *   Branch E -- "full M-tile":        M=32 (tiles_m=1, no zero-padding).
 *   Branch F -- "partial M-tile":     M=33 (tiles_m=2, row 32 zero-padded).
 *
 * TEST MATRIX
 * -----------
 *   #  M   K   N  tiles (m*k*n)  Pattern  Key branch
 *   1   1  32  32   1*1*1         P1       A -- 1 tile, no prefetch
 *   2   1  64  32   1*2*1         P1       B -- K-only prefetch
 *   3   1  32  64   1*1*2         P1       C -- N-carry wrap
 *   4   1  64  64   1*2*2         P1       D -- K-wrap + N-advance
 *   5   1  64  64   1*2*2         P2       D -- different weight pattern
 *   6   1  64  64   1*2*2         P3       D -- third weight pattern
 *   7  32  64  64   1*2*2         P1       E -- batched, full M-tile
 *   8  33  64  64   2*2*2         P1       F -- batched, partial M-tile
 *
 * WEIGHT / ACTIVATION PATTERNS (match gpt2_linear.c and weight_loader_test.c)
 *   P1: W[k][n] = ((k*7 + n*3) % 11) - 5   x[m][k] = (k % 7) - 3
 *   P2: W[k][n] = ((k*3 + n*5) %  9) - 4   x[m][k] = (k % 5) - 2
 *   P3: W[k][n] = ((k*5 + n*2) % 13) - 6   x[m][k] = ((m*5 + k*3) % 13) - 6
 *
 * MEMORY (64 KB DTCM)
 *   w_rowmaj + w_tiled : 2 x 64x64 INT8   = 8 KB
 *   a_buf              : 33 x 64 INT8      = 2 KB
 *   y_hw + y_ref       : 2 x 33x64 INT32  = 17 KB
 *   staging            : 2 x 1 KB         = 2 KB
 *   stack (systolic_wl_fc): 1 KB + 4 KB = 5 KB
 *   Total ~= 34 KB  (< 64 KB DTCM limit)
 *
 * BUILD
 *   bazel build //sw/systolic:gpt2_linear_wl
 *
 * RUN (cosim -- real systolic RTL)
 *   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
 *   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_linear_wl.elf" \
 *              -not -path "*sandbox*" | head -1)
 *   $SIM --binary $ELF
 *
 * EXPECTED OUTPUT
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
 * Static DTCM buffers
 * ========================================================================= */

static int8_t  w_rowmaj[MAX_K * MAX_N]
    __attribute__((section(".data"), aligned(4)));

static int8_t  w_tiled[MAX_K * MAX_N]
    __attribute__((section(".data"), aligned(4)));

static int8_t  a_buf[MAX_M * MAX_K]
    __attribute__((section(".data"), aligned(4)));

static int32_t y_hw[MAX_M * MAX_N]
    __attribute__((section(".data"), aligned(4)));

static int32_t y_ref[MAX_M * MAX_N]
    __attribute__((section(".data"), aligned(4)));

/* Ping-pong staging buffers -- 32-byte aligned per weight_loader spec */
static int8_t wl_stage0[SYSTOLIC_N * SYSTOLIC_N]
    __attribute__((section(".data"), aligned(32)));
static int8_t wl_stage1[SYSTOLIC_N * SYSTOLIC_N]
    __attribute__((section(".data"), aligned(32)));

/* R3 resident-input: whole-input pack buffer (a_all) -- exercises the M=1 pack
 * hoist in cosim. Sized for MAX_K (tiles_k*32 = K bytes for M=1). */
static int8_t wl_a_all[MAX_K]
    __attribute__((section(".data"), aligned(32)));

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

/* =========================================================================
 * zero_buf -- scalar word-zero (avoids any library path that may use RVV)
 * ========================================================================= */

static void zero_buf(int32_t *buf, int count)
{
    int i;
    for (i = 0; i < count; i++) buf[i] = 0;
}

/* =========================================================================
 * check_outputs -- compare hw vs ref; print up to 5 mismatches
 * Returns 0 on PASS, 1 on FAIL.
 * ========================================================================= */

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

/* =========================================================================
 * Weight / activation initialiser function types
 * ========================================================================= */

typedef int8_t (*w_fn)(int k, int n);
typedef int8_t (*a_fn)(int m, int k);

/* ---- Pattern P1: attn output proj pattern (matches gpt2_linear.c w1/x1) */
static int8_t w_p1(int k, int n) { return (int8_t)(((k * 7 + n * 3) % 11) - 5); }
static int8_t a_p1(int m, int k) { (void)m; return (int8_t)((k % 7) - 3); }

/* ---- Pattern P2: attn Q-proj pattern (matches gpt2_linear.c w2/x2) ------ */
static int8_t w_p2(int k, int n) { return (int8_t)(((k * 3 + n * 5) % 9) - 4); }
static int8_t a_p2(int m, int k) { (void)m; return (int8_t)((k % 5) - 2); }

/* ---- Pattern P3: m-dependent activation (stresses M-tile paths) --------- */
static int8_t w_p3(int k, int n) { return (int8_t)(((k * 5 + n * 2) % 13) - 6); }
static int8_t a_p3(int m, int k) { return (int8_t)(((m * 5 + k * 3) % 13) - 6); }

/* =========================================================================
 * run_test -- fill, pack, compute, verify one configuration
 *
 * @param label     Short description for the output line
 * @param M K N     Dimensions: K and N must be multiples of 32;
 *                  M <= MAX_M; K <= MAX_K; N <= MAX_N
 * @param wfn afn   Weight / activation initialisers
 * @param phase     Heartbeat phase base (upper nibble, e.g. 0x10 for test 1)
 * ========================================================================= */

static int run_test(const char *label, int M, int K, int N,
                    w_fn wfn, a_fn afn, int32_t phase)
{
    fc_layer_t layer;
    int k, n, m;

    heartbeat = phase;

    /* Fill w_rowmaj[K][N] */
    for (k = 0; k < K; k++)
        for (n = 0; n < N; n++)
            w_rowmaj[k * N + n] = wfn(k, n);

    /* Fill a_buf[M][K] */
    for (m = 0; m < M; m++)
        for (k = 0; k < K; k++)
            a_buf[m * K + k] = afn(m, k);

    heartbeat = phase | 0x1;

    /* Convert w_rowmaj -> tiled layout for weight_loader */
    wl_pack_tiled(w_rowmaj, w_tiled, K, N);

    /* Configure layer descriptor */
    layer.ddr_base = (uint32_t)(uintptr_t)w_tiled;
    layer.K        = K;
    layer.N        = N;
    layer.scale    = 1.0f / 127.0f;   /* nominal; output is INT32, not used */

    heartbeat = phase | 0x2;

    /* CPU scalar reference */
    scalar_matmul(a_buf, w_rowmaj, y_ref, M, K, N);

    heartbeat = phase | 0x3;

    /* Hardware: reset, zero output, then run systolic_wl_fc */
    systolic_sw_reset();
    zero_buf(y_hw, M * N);
    systolic_wl_fc(&layer, a_buf, y_hw, M, K, N);

    heartbeat = phase | 0x4;

    return check_outputs(y_hw, y_ref, M, N, label);
}

/* =========================================================================
 * main
 * ========================================================================= */

int main(void)
{
    int total_fails = 0;

    printf("=== systolic_wl_fc integration test (cosim_gpt2_sim) ===\n");
    printf("    staging: 0x%08x / 0x%08x\n\n",
           (unsigned)(uintptr_t)wl_stage0, (unsigned)(uintptr_t)wl_stage1);

    /* Initialise weight_loader with scalar fallback (no DMA in simulation) */
    heartbeat = 0x01;
    weight_loader_init((uint32_t)(uintptr_t)wl_stage0,
                        (uint32_t)(uintptr_t)wl_stage1,
                        0 /* use_dma=0 */);
    /* R3 resident-input: enable the M=1 pack hoist so cosim validates it. */
    weight_loader_set_aall_buf(wl_a_all);

    /*
     * Test 1 -- Branch A: 1 tile total; if(next_tj < tiles_n) never true.
     */
    total_fails += run_test(
        "Test 1 (M= 1 K=32 N=32 1x1x1 P1)", 1, 32, 32, w_p1, a_p1, 0x10);

    /*
     * Test 2 -- Branch B: K-only 2 tiles; prefetch fires once, skips on last.
     */
    total_fails += run_test(
        "Test 2 (M= 1 K=64 N=32 1x2x1 P1)", 1, 64, 32, w_p1, a_p1, 0x20);

    /*
     * Test 3 -- Branch C: N-carry; next_tk wraps to 0, next_tj advances to 1.
     */
    total_fails += run_test(
        "Test 3 (M= 1 K=32 N=64 1x1x2 P1)", 1, 32, 64, w_p1, a_p1, 0x30);

    /*
     * Test 4 -- Branch D: 4 tiles, K-wrap + N-advance, pattern P1.
     */
    total_fails += run_test(
        "Test 4 (M= 1 K=64 N=64 1x2x2 P1)", 1, 64, 64, w_p1, a_p1, 0x40);

    /*
     * Test 5 -- Branch D: same geometry, pattern P2 (accumulation aliasing guard).
     */
    total_fails += run_test(
        "Test 5 (M= 1 K=64 N=64 1x2x2 P2)", 1, 64, 64, w_p2, a_p2, 0x50);

    /*
     * Test 6 -- Branch D: same geometry, pattern P3 (m-dependent activation).
     * M=1 so a_p3(0, k) = ((0*5 + k*3) % 13) - 6.
     */
    total_fails += run_test(
        "Test 6 (M= 1 K=64 N=64 1x2x2 P3)", 1, 64, 64, w_p3, a_p3, 0x60);

    /*
     * Test 7 -- Branch E: M=32 (tiles_m=1, full M-tile, no zero-padding).
     * Every row of the 32-row input tile is valid; accumulate path full-width.
     */
    total_fails += run_test(
        "Test 7 (M=32 K=64 N=64 1x2x2 P1)", 32, 64, 64, w_p1, a_p1, 0x70);

    /*
     * Test 8 -- Branch F: M=33 (tiles_m=2, second M-tile has 1 valid row).
     * Exercises the `row < M` guard in wl__pack_input (zero-pads rows 1..31
     * of the second tile) and wl__accumulate (skips rows 1..31).
     */
    total_fails += run_test(
        "Test 8 (M=33 K=64 N=64 2x2x2 P1)", 33, 64, 64, w_p1, a_p1, 0x80);

    /* Summary */
    printf("\n");
    if (total_fails == 0) {
        printf("=== ALL TESTS PASSED ===\n");
        test_result = 0;
    } else {
        printf("=== %d TEST(S) FAILED ===\n", total_fails);
        test_result = 1;
    }

    heartbeat = (int32_t)0xFF;
    return (int)test_result;
}
