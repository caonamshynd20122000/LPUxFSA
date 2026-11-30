/*
 * Bare-metal integration test for the 32×32 systolic array driver.
 *
 * Requires hardware (or RTL simulation) with AXISystolicWrapper mapped at
 * SYSTOLIC_BASE = 0x30000000.
 *
 * Tests:
 *   1. 32×32 weight-stationary matmul against CPU reference
 *   2. systolic_fc_int8() tiled 64×96 FC (2 K-tiles × 3 N-tiles) against reference
 *
 * Deterministic input patterns (same across both tests for reproducibility):
 *   W[i][j] = (int8_t)((i + j)     % 7  - 3)   values in [-3, 3]
 *   A[i][j] = (int8_t)((i * 3 + j) % 11 - 5)   values in [-5, 5]
 *   a[k]    = (int8_t)(k            % 7  - 3)
 *   b[k][n] = (int8_t)((k * 3 + n) % 11 - 5)
 *
 * Simulator-observable variables (readable from ELF symbol table):
 *   heartbeat   — progress token (0xAA=init, 0x01=start, 0x11-0x1x=test1,
 *                                 0x21-0x2x=test2, 0xFF=done)
 *   test_result — final verdict: 0 = PASS, 1 = FAIL, -1 = not yet run
 */

#include <stdint.h>
#include <stdio.h>

#include "sw/systolic/systolic_driver.h"

/* Convenience aliases — avoid redefining N to prevent shadowing the `int N`
 * parameter inside systolic_driver.h inline functions. */
#define SZ    SYSTOLIC_N   /* 32 — array side length */
#define FC_K  64           /* FC accumulation depth  (2 × SZ) */
#define FC_N  96           /* FC output width        (3 × SZ) */

/* =========================================================================
 * DTCM-resident buffers (.data section, 4-byte aligned)
 * All large arrays are placed in .data explicitly so the linker script
 * allocates them in DTCM rather than on the stack.
 * ========================================================================= */

/* Test 1 — 32×32 matmul */
static int8_t  w_mat[SZ][SZ]
    __attribute__((section(".data"), aligned(4)));
static int8_t  a_mat[SZ][SZ]
    __attribute__((section(".data"), aligned(4)));
static int32_t c_hw[SZ][SZ]
    __attribute__((section(".data"), aligned(4)));
static int32_t c_ref[SZ][SZ]
    __attribute__((section(".data"), aligned(4)));

/* Test 2 — tiled FC */
static int8_t  fc_a[FC_K]
    __attribute__((section(".data"), aligned(4)));
static int8_t  fc_b[FC_K][FC_N]
    __attribute__((section(".data"), aligned(4)));
static int32_t fc_c[FC_N]
    __attribute__((section(".data"), aligned(4)));
static int32_t fc_ref[FC_N]
    __attribute__((section(".data"), aligned(4)));

/* Simulator-observable status */
int32_t heartbeat   __attribute__((section(".data"), used)) = 0xAA;
int32_t test_result __attribute__((section(".data"), used)) = -1;

/* =========================================================================
 * CPU reference implementations
 * ========================================================================= */

/*
 * cpu_matmul — reference INT8 matrix multiply.
 * C[M][Ncols] = A[M][K] × B[K][Ncols], all row-major flat layout.
 */
static void cpu_matmul(int M, int K, int Ncols,
                       const int8_t *a, const int8_t *b, int32_t *c)
{
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < Ncols; j++) {
            int32_t acc = 0;
            for (int k = 0; k < K; k++)
                acc += (int32_t)a[i * K + k] * (int32_t)b[k * Ncols + j];
            c[i * Ncols + j] = acc;
        }
    }
}

/*
 * cpu_fc — reference single-batch FC: c[n] = sum_k( a[k] * b[k * Ncols + n] ).
 */
static void cpu_fc(int K, int Ncols,
                   const int8_t *a, const int8_t *b, int32_t *c)
{
    for (int n = 0; n < Ncols; n++) {
        int32_t acc = 0;
        for (int k = 0; k < K; k++)
            acc += (int32_t)a[k] * (int32_t)b[k * Ncols + n];
        c[n] = acc;
    }
}

/* =========================================================================
 * Verification helper
 * ========================================================================= */

/*
 * verify_flat — compare hw[0..len-1] against ref[0..len-1].
 * Prints up to 4 mismatches and returns the total mismatch count.
 */
static int verify_flat(const int32_t *hw, const int32_t *ref,
                        int len, const char *name)
{
    int fails = 0;
    for (int i = 0; i < len; i++) {
        if (hw[i] != ref[i]) {
            if (fails < 4)
                printf("  MISMATCH %s[%d]: hw=%d ref=%d\n",
                       name, i, (int)hw[i], (int)ref[i]);
            fails++;
        }
    }
    return fails;
}

/* =========================================================================
 * Test 1: 32×32 weight-stationary matrix multiply
 * ========================================================================= */

static int test_matmul_32x32(void)
{
    printf("TEST 1: 32x32 matmul  W[i][j]=(i+j)%%7-3  A[i][j]=(i*3+j)%%11-5\n");
    heartbeat = 0x11;

    /* Deterministic fill */
    for (int i = 0; i < SZ; i++) {
        for (int j = 0; j < SZ; j++) {
            w_mat[i][j] = (int8_t)((i + j)     % 7  - 3);
            a_mat[i][j] = (int8_t)((i * 3 + j) % 11 - 5);
        }
    }

    /* CPU reference: C_ref = A × W */
    cpu_matmul(SZ, SZ, SZ,
               (const int8_t *)a_mat, (const int8_t *)w_mat,
               (int32_t *)c_ref);
    heartbeat = 0x12;

    /* Hardware */
    systolic_sw_reset();
    systolic_matmul_32x32((const int8_t *)a_mat, (const int8_t *)w_mat,
                           (int32_t *)c_hw);
    heartbeat = 0x13;

    int fails = verify_flat((const int32_t *)c_hw, (const int32_t *)c_ref,
                             SZ * SZ, "C32x32");
    printf("  %s  (%d / %d elements correct)\n",
           fails == 0 ? "PASS" : "FAIL", SZ * SZ - fails, SZ * SZ);
    return fails;
}

/* =========================================================================
 * Test 2: systolic_fc_int8 — tiled 64×96 FC (2 K-tiles × 3 N-tiles)
 *
 * systolic_fc_int8 allocates three 32×32 tile buffers on the stack:
 *   a_tile[32×32] INT8  = 1 KiB
 *   b_tile[32×32] INT8  = 1 KiB
 *   c_tile[32×32] INT32 = 4 KiB
 * Total stack: 6 KiB — ensured by stack_size_bytes = 16384 in BUILD.
 * ========================================================================= */

static int test_fc_tiled(void)
{
    printf("TEST 2: fc_int8  K=%d N=%d  (%d K-tiles x %d N-tiles)\n",
           FC_K, FC_N, FC_K / SZ, FC_N / SZ);
    heartbeat = 0x21;

    /* Deterministic fill — same pattern family as Test 1 */
    for (int k = 0; k < FC_K; k++)
        fc_a[k] = (int8_t)(k % 7 - 3);

    for (int k = 0; k < FC_K; k++)
        for (int n = 0; n < FC_N; n++)
            fc_b[k][n] = (int8_t)((k * 3 + n) % 11 - 5);

    /* CPU reference */
    cpu_fc(FC_K, FC_N, fc_a, (const int8_t *)fc_b, fc_ref);
    heartbeat = 0x22;

    /* Hardware — fc_c is zeroed internally by systolic_fc_int8 */
    systolic_sw_reset();
    systolic_fc_int8(FC_K, FC_N, fc_a, (const int8_t *)fc_b, fc_c);
    heartbeat = 0x23;

    int fails = verify_flat(fc_c, fc_ref, FC_N, "FC96");
    printf("  %s  (%d / %d elements correct)\n",
           fails == 0 ? "PASS" : "FAIL", FC_N - fails, FC_N);
    return fails;
}

/* =========================================================================
 * Main
 * ========================================================================= */

int main(void)
{
    printf("=== Systolic Array Driver Test ===\n");
    heartbeat = 0x01;

    int total_fails = 0;
    total_fails += test_matmul_32x32();
    total_fails += test_fc_tiled();

    if (total_fails == 0) {
        printf("=== ALL TESTS PASSED ===\n");
        test_result = 0;
    } else {
        printf("=== FAILED: %d total mismatch(es) ===\n", total_fails);
        test_result = 1;
    }

    heartbeat = 0xFF;
    return test_result;
}
