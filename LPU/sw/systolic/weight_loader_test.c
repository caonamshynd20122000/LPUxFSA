/*
 * weight_loader_test.c — Integration test for weight_loader.h.
 *
 * Verifies the double-buffered tiling loop (memcpy path, use_dma=0) against
 * a scalar CPU reference for two configurations:
 *
 *   Test 1: M=1, K=64, N=64 — single-token FC inference (4×4 = 16 tiles)
 *   Test 2: M=32, K=64, N=64 — batched FC inference (all M-tile paths)
 *
 * Both tests pack weights from row-major → tiled layout (wl_pack_tiled),
 * run weight_loader_fc(), and compare INT32 outputs to a CPU scalar reference.
 *
 * The staging buffers are static arrays (memcpy path, so any address works).
 * The tiled weight buffer lives in DTCM alongside the source weight matrix.
 *
 * Build and run:
 *   bazel build //sw/systolic:weight_loader_test
 *   bazel-bin/.../core_mini_highmem_axi_sim \
 *       --binary bazel-bin/sw/systolic/weight_loader_test.elf
 *
 * Expected output:
 *   Test 1 (M=1, K=64, N=64): PASS
 *   Test 2 (M=32, K=64, N=64): PASS
 *   === ALL TESTS PASSED ===
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "weight_loader.h"

/* ---- Test dimensions --------------------------------------------------- */

#define TEST_M1     1
#define TEST_M2    32
#define TEST_K     64
#define TEST_N     64

/* ---- Static buffers (DTCM) --------------------------------------------- */

/* Source weights in row-major B[K][N] */
static int8_t w_rowmaj[TEST_K * TEST_N];

/* Tiled layout destination (same size) */
static int8_t w_tiled[TEST_K * TEST_N];

/* Input activation matrices */
static int8_t a_m1[TEST_M1 * TEST_K];
static int8_t a_m2[TEST_M2 * TEST_K];

/* Hardware output buffers */
static int32_t y_hw_m1[TEST_M1 * TEST_N];
static int32_t y_hw_m2[TEST_M2 * TEST_N];

/* Reference (CPU scalar) output buffers */
static int32_t y_ref_m1[TEST_M1 * TEST_N];
static int32_t y_ref_m2[TEST_M2 * TEST_N];

/* DMA staging ping-pong buffers (memcpy path: any address, size ≥ 1024) */
static int8_t wl_stage0[SYSTOLIC_N * SYSTOLIC_N]
    __attribute__((aligned(32)));
static int8_t wl_stage1[SYSTOLIC_N * SYSTOLIC_N]
    __attribute__((aligned(32)));

/* ---- Scalar CPU reference ---------------------------------------------- */

/* Compute c[M][N] = a[M][K] × b[K][N], INT8 inputs → INT32 output */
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

/* ---- Test helpers ------------------------------------------------------ */

static int check_outputs(const int32_t *hw, const int32_t *ref,
                          int M, int N, const char *label)
{
    int m, n;
    int errors = 0;
    for (m = 0; m < M; m++) {
        for (n = 0; n < N; n++) {
            if (hw[m * N + n] != ref[m * N + n]) {
                if (errors < 5) {
                    printf("  MISMATCH [m=%d n=%d]: hw=%d ref=%d\n",
                           m, n, (int)hw[m * N + n], (int)ref[m * N + n]);
                }
                errors++;
            }
        }
    }
    if (errors == 0) {
        printf("%s: PASS  (%d / %d outputs correct)\n", label, M * N, M * N);
    } else {
        printf("%s: FAIL  (%d / %d outputs correct)\n",
               label, M * N - errors, M * N);
    }
    return (errors == 0) ? 0 : 1;
}

/* ---- Main ------------------------------------------------------------- */

int main(void)
{
    int k, n, m;
    int failures = 0;
    fc_layer_t layer;

    printf("weight_loader_test (memcpy path, use_dma=0)\n");
    printf("  K=%d  N=%d  staging@%p/%p\n\n",
           TEST_K, TEST_N, (void *)wl_stage0, (void *)wl_stage1);

    /* Initialise weight_loader with memcpy fallback */
    weight_loader_init((uint32_t)(uintptr_t)wl_stage0,
                        (uint32_t)(uintptr_t)wl_stage1,
                        0 /* use_dma=0 */);

    /* Fill weight matrix with deterministic pseudo-random values */
    for (k = 0; k < TEST_K; k++) {
        for (n = 0; n < TEST_N; n++) {
            w_rowmaj[k * TEST_N + n] = (int8_t)(((k * 7 + n * 3) % 11) - 5);
        }
    }

    /* Pack to tiled layout */
    wl_pack_tiled(w_rowmaj, w_tiled, TEST_K, TEST_N);

    /* Configure layer descriptor */
    layer.ddr_base = (uint32_t)(uintptr_t)w_tiled;
    layer.K        = TEST_K;
    layer.N        = TEST_N;
    layer.scale    = 1.0f / 127.0f;   /* nominal; not used in INT32 outputs */

    /* ================================================================== */
    /* Test 1: M=1 (single-token inference)                               */
    /* ================================================================== */

    for (k = 0; k < TEST_K; k++) {
        a_m1[k] = (int8_t)((k % 7) - 3);
    }
    memset(y_hw_m1, 0, sizeof(y_hw_m1));
    systolic_wl_fc(&layer, a_m1, y_hw_m1, TEST_M1, TEST_K, TEST_N);

    scalar_matmul(a_m1, w_rowmaj, y_ref_m1, TEST_M1, TEST_K, TEST_N);
    failures += check_outputs(y_hw_m1, y_ref_m1, TEST_M1, TEST_N,
                               "Test 1 (M=1,  K=64, N=64)");

    /* ================================================================== */
    /* Test 2: M=32 (batched inference)                                   */
    /* ================================================================== */

    for (m = 0; m < TEST_M2; m++) {
        for (k = 0; k < TEST_K; k++) {
            a_m2[m * TEST_K + k] = (int8_t)(((m * 5 + k * 3) % 13) - 6);
        }
    }
    memset(y_hw_m2, 0, sizeof(y_hw_m2));
    systolic_wl_fc(&layer, a_m2, y_hw_m2, TEST_M2, TEST_K, TEST_N);

    scalar_matmul(a_m2, w_rowmaj, y_ref_m2, TEST_M2, TEST_K, TEST_N);
    failures += check_outputs(y_hw_m2, y_ref_m2, TEST_M2, TEST_N,
                               "Test 2 (M=32, K=64, N=64)");

    /* ================================================================== */
    /* Summary                                                            */
    /* ================================================================== */

    printf("\n");
    if (failures == 0) {
        printf("=== ALL TESTS PASSED ===\n");
    } else {
        printf("=== %d TEST(S) FAILED ===\n", failures);
    }

    return failures;
}
