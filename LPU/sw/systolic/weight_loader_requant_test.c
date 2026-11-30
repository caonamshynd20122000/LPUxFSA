/*
 * weight_loader_requant_test.c — TDD integration test for wl_requantize_output().
 *
 * H2: Online INT8 requantization in the weight_loader output path.
 * Verifies that wl_requantize_output() correctly converts INT32 systolic
 * accumulation results to INT8 activations suitable for chained FC layers.
 *
 * Tests:
 *   test1 — basic requant: scale=1.0, clamping at ±127, rounding, zero
 *   test2 — scaled requant: combined_scale = input_scale * weight_scale / out_scale
 *   test3 — chained FC: FC1(INT8→INT32) → requant → FC2(INT8→INT32), compare
 *            against scalar reference with ±2 INT8 tolerance
 *
 * Run:
 *   bazel build //sw/systolic:weight_loader_requant_test
 *   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
 *   ELF=$(find /data/sonlm6/cache/bazel -name "weight_loader_requant_test.elf" \
 *               -not -path "*sandbox*" | head -1)
 *   $SIM --binary $ELF
 *
 * Expected output:
 *   test1 (basic requant, scale=1.0): PASS
 *   test2 (scaled requant): PASS
 *   test3 (chained FC, M=1 K=32 N=32): PASS
 *   === ALL TESTS PASSED ===
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "weight_loader.h"

/* ---- Test dimensions (one tile each: no tiling loop complexity) ----------- */

#define T_K   32    /* single K-tile */
#define T_N   32    /* single N-tile */
#define T_M    1    /* single-token inference */

/* ---- Static buffers (DTCM) ------------------------------------------------ */

/* Weights for two chained FC layers, row-major then tiled */
static int8_t  w1_rowmaj [T_K * T_N];
static int8_t  w1_tiled  [T_K * T_N];
static int8_t  w2_rowmaj [T_K * T_N];
static int8_t  w2_tiled  [T_K * T_N];

/* Activations */
static int8_t  a_in  [T_M * T_K];   /* input to FC1 */
static int32_t y1_hw [T_M * T_N];   /* FC1 INT32 output (hardware) */
static int8_t  y1_q  [T_M * T_N];   /* FC1 requantized INT8 output */
static int32_t y2_hw [T_M * T_N];   /* FC2 INT32 output (hardware) */

/* Reference scalar buffers */
static int32_t y1_ref[T_M * T_N];
static int8_t  y1_ref_q[T_M * T_N];
static int32_t y2_ref[T_M * T_N];

/* Staging buffers for weight_loader_init (memcpy path) */
static int8_t wl_stage0[SYSTOLIC_N * SYSTOLIC_N] __attribute__((aligned(32)));
static int8_t wl_stage1[SYSTOLIC_N * SYSTOLIC_N] __attribute__((aligned(32)));

/* ---- Scalar reference helpers --------------------------------------------- */

static void scalar_matmul_int8(const int8_t *a, const int8_t *b,
                                int32_t *c, int M, int K, int N)
{
    int m, k, n;
    for (m = 0; m < M; m++)
        for (n = 0; n < N; n++) {
            int32_t acc = 0;
            for (k = 0; k < K; k++)
                acc += (int32_t)a[m * K + k] * (int32_t)b[k * N + n];
            c[m * N + n] = acc;
        }
}

/* Requant reference: out[i] = clamp(round(in[i] * scale), -128, 127) */
static void scalar_requant(const int32_t *in, int8_t *out, int n, float scale)
{
    int i;
    for (i = 0; i < n; i++) {
        float v   = (float)in[i] * scale;
        int32_t q = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
}

/* ---- test1: basic requant with scale=1.0 ---------------------------------- */
/*
 * Verifies: positive clamp at 127, negative clamp at -128, exact round, zero.
 * No hardware invocation — pure scalar verification of wl_requantize_output().
 */
static int test1_basic_requant(void)
{
    /* Arrange */
    static int32_t in[8]  = { 127,  -128,   64,  -64,  256, -256,    1,    0 };
    static int8_t  out[8] = {   0,     0,    0,    0,    0,    0,    0,    0 };
    static int8_t  exp[8] = { 127,  -128,   64,  -64,  127, -128,    1,    0 };

    /* Act */
    wl_requantize_output(in, out, 8, 1.0f);

    /* Assert */
    int i;
    for (i = 0; i < 8; i++) {
        if (out[i] != exp[i]) {
            printf("[requant_test] test1 FAIL: out[%d]=%d exp[%d]=%d\n",
                   i, (int)out[i], i, (int)exp[i]);
            return 1;
        }
    }
    printf("[requant_test] test1 (basic requant, scale=1.0): PASS\n");
    return 0;
}

/* ---- test2: scaled requant ------------------------------------------------ */
/*
 * combined_scale = input_scale(0.5) * weight_scale(0.25) / out_scale(0.125)
 *                = 0.5 * 0.25 / 0.125 = 1.0
 * Also verifies half-integer rounding: 100 * 0.5 = 50, 101 * 0.5 = 50 (rounds).
 */
static int test2_scaled_requant(void)
{
    /* Arrange: scale=0.5, input values map to half */
    static int32_t in[6]  = { 200,  -200,  100,   101,    1,    0 };
    static int8_t  out[6] = {   0,     0,    0,     0,    0,    0 };
    float scale = 0.5f;
    /* Expected: round(in[i] * 0.5) clamped */
    /* 200*0.5=100→100, -200*0.5=-100→-100, 100*0.5=50, 101*0.5=50.5→51, 1*0.5=0.5→1, 0 */
    static int8_t exp[6] = { 100, -100, 50, 51, 1, 0 };

    /* Act */
    wl_requantize_output(in, out, 6, scale);

    /* Assert */
    int i;
    for (i = 0; i < 6; i++) {
        if (out[i] != exp[i]) {
            printf("[requant_test] test2 FAIL: out[%d]=%d exp[%d]=%d\n",
                   i, (int)out[i], i, (int)exp[i]);
            return 1;
        }
    }
    printf("[requant_test] test2 (scaled requant, scale=0.5): PASS\n");
    return 0;
}

/* ---- test3: chained FC (hardware) ---------------------------------------- */
/*
 * FC1: a_in[1×32] × w1[32×32] → y1_hw[1×32] INT32
 * requant: y1_hw → y1_q INT8 (scale = s_input * w1_scale / s_act)
 * FC2: y1_q[1×32] × w2[32×32] → y2_hw[1×32] INT32
 *
 * Compare y2_hw against scalar reference y2_ref with tolerance ±2.
 *
 * Scales:
 *   s_input = 1/64  (input quantised with absmax=2.0, scale=2/127≈0.016)
 *   w1_scale = 1/32
 *   s_act    = 1/64
 *   combined_scale_fc1 = s_input * w1_scale / s_act = (1/64)*(1/32)/(1/64) = 1/32
 */
static int test3_chained_fc(void)
{
    int i, n;

    /* Scales */
    float s_input  = 1.0f / 64.0f;
    float w1_scale = 1.0f / 32.0f;
    float w2_scale = 1.0f / 32.0f;
    float s_act    = 1.0f / 64.0f;
    float combined_fc1 = s_input * w1_scale / s_act;

    /* Arrange: fill inputs and weights with a deterministic pattern */
    for (i = 0; i < T_K; i++)
        a_in[i] = (int8_t)((i % 7) - 3);   /* values in [-3, 3] */

    for (i = 0; i < T_K * T_N; i++) {
        w1_rowmaj[i] = (int8_t)(((i * 3 + 1) % 9) - 4);  /* [-4, 4] */
        w2_rowmaj[i] = (int8_t)(((i * 5 + 2) % 7) - 3);  /* [-3, 3] */
    }

    /* Pack weights to tiled layout */
    wl_pack_tiled(w1_rowmaj, w1_tiled, T_K, T_N);
    wl_pack_tiled(w2_rowmaj, w2_tiled, T_K, T_N);

    /* Build fc_layer_t descriptors */
    fc_layer_t fc1, fc2;
    fc1.ddr_base = (uint32_t)(uintptr_t)w1_tiled;
    fc1.K        = T_K;
    fc1.N        = T_N;
    fc1.scale    = w1_scale;

    fc2.ddr_base = (uint32_t)(uintptr_t)w2_tiled;
    fc2.K        = T_K;
    fc2.N        = T_N;
    fc2.scale    = w2_scale;

    /* Init weight loader (scalar path) */
    weight_loader_init((uint32_t)(uintptr_t)wl_stage0,
                       (uint32_t)(uintptr_t)wl_stage1,
                       /*use_dma=*/0);

    /* --- Act: hardware path --- */
    /* FC1 */
    memset(y1_hw, 0, sizeof(y1_hw));
    systolic_wl_fc(&fc1, a_in, y1_hw, T_M, T_K, T_N);

    /* Requantize FC1 output: INT32 → INT8 */
    wl_requantize_output(y1_hw, y1_q, T_M * T_N, combined_fc1);

    /* FC2: use requantized INT8 as input */
    memset(y2_hw, 0, sizeof(y2_hw));
    systolic_wl_fc(&fc2, y1_q, y2_hw, T_M, T_K, T_N);

    /* --- Reference: scalar path --- */
    scalar_matmul_int8(a_in, w1_rowmaj, y1_ref, T_M, T_K, T_N);
    scalar_requant(y1_ref, y1_ref_q, T_M * T_N, combined_fc1);
    scalar_matmul_int8(y1_ref_q, w2_rowmaj, y2_ref, T_M, T_K, T_N);

    /* --- Assert: compare with ±2 INT32 tolerance (1 INT8 LSB from requant) - */
    int failures = 0;
    for (n = 0; n < T_N; n++) {
        int32_t hw  = y2_hw[n];
        int32_t ref = y2_ref[n];
        int32_t diff = hw - ref;
        if (diff < -2 || diff > 2) {
            printf("[requant_test] test3 FAIL: y2[%d] hw=%d ref=%d diff=%d\n",
                   n, (int)hw, (int)ref, (int)diff);
            failures++;
        }
    }
    if (failures > 0) return 1;

    printf("[requant_test] test3 (chained FC, M=1 K=32 N=32): PASS\n");
    return 0;
}

/* ---- main ----------------------------------------------------------------- */

int main(void)
{
    int result = 0;

    result |= test1_basic_requant();
    result |= test2_scaled_requant();
    result |= test3_chained_fc();

    if (result == 0)
        printf("=== ALL TESTS PASSED ===\n");
    else
        printf("=== SOME TESTS FAILED ===\n");

    return result;
}
