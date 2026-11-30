/*
 * vk_test.c — Bare-metal golden comparison for sw/opt/vector_kernels.h
 *
 * Tests all 4 INT8 kernels against Python-generated golden values.
 * Run on rvv_core_mini_highmem_axi_sim (RVV-enabled Verilator sim).
 *
 * Golden values generated from sw/ref/llm_ref.py using the same Padé/Taylor
 * polynomial approximations as vector_kernels_init_luts().
 *
 * Compile:  bazel build //sw/opt:vk_test
 * Simulate: rvv_core_mini_highmem_axi_sim --binary vk_test.elf
 */

#include <stdint.h>
#include <stdio.h>

#include "sw/opt/vector_kernels.h"

/* -------------------------------------------------------------------------
 * Golden values (N=16, scale = 1/127, generated from llm_ref.py math).
 * Input x[i] = i - 8  → INT8 range [-8, 7].
 * Tolerance: exact for gelu/radd/softmax; ±1 LSB for layer_norm.
 * --------------------------------------------------------------------- */
static const int8_t VK_IN[16] = {
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7
};
static const int8_t GOLDEN_GELU[16] = {
    -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, 4
};
static const int8_t GOLDEN_RADD[16] = {
     0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 0, 0, 0, 0, 0, 0
};
static const int8_t GOLDEN_LN[16] = {
    -128, -128, -128, -124, -96, -69, -41, -14,
      14,   41,   69,   96, 124, 127, 127, 127
};
static const int8_t GOLDEN_SM[16] = {
    7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8
};

/* Sim-observable result */
volatile int32_t test_result __attribute__((section(".data"), used)) = -1;

int main(void)
{
    static int8_t  out8[16];
    static int8_t  neg_in[16];
    static int16_t gamma16[16];
    static int16_t beta16[16];
    int i, fails = 0;

    printf("=== vector_kernels.h golden comparison (N=16, scale=1/127) ===\n");

    vector_kernels_init_luts(1.0f / 127.0f, 1.0f / 127.0f);

    /* --- gelu_int8 --- */
    gelu_int8(VK_IN, out8, 16);
    {
        int save = fails;
        for (i = 0; i < 16; i++) {
            if (out8[i] != GOLDEN_GELU[i]) {
                printf("  gelu[%d]: got %d  expected %d\n",
                       i, (int)out8[i], (int)GOLDEN_GELU[i]);
                fails++;
            }
        }
        printf("  gelu_int8:          %s\n", fails == save ? "PASS" : "FAIL");
    }

    /* --- residual_add_int8: a = VK_IN, b = -VK_IN → all zeros --- */
    for (i = 0; i < 16; i++) neg_in[i] = (int8_t)(-VK_IN[i]);
    residual_add_int8(VK_IN, neg_in, out8, 16);
    {
        int save = fails;
        for (i = 0; i < 16; i++) {
            if (out8[i] != GOLDEN_RADD[i]) {
                printf("  radd[%d]: got %d  expected %d\n",
                       i, (int)out8[i], (int)GOLDEN_RADD[i]);
                fails++;
            }
        }
        printf("  residual_add_int8:  %s\n", fails == save ? "PASS" : "FAIL");
    }

    /* --- layer_norm_int8: gamma=1.0 (128 Q8.7), beta=0, ±1 tol --- */
    for (i = 0; i < 16; i++) { gamma16[i] = 128; beta16[i] = 0; }
    layer_norm_int8(VK_IN, out8, 16, gamma16, beta16,
                    1.0f / 127.0f, 1.0f / 127.0f);
    {
        int save = fails;
        for (i = 0; i < 16; i++) {
            int diff = (int)out8[i] - (int)GOLDEN_LN[i];
            if (diff < -1 || diff > 1) {
                printf("  ln[%d]: got %d  expected %d\n",
                       i, (int)out8[i], (int)GOLDEN_LN[i]);
                fails++;
            }
        }
        printf("  layer_norm_int8:    %s\n", fails == save ? "PASS" : "FAIL");
    }

    /* --- softmax_int8: 1 row of 16 cols --- */
    softmax_int8(VK_IN, out8, 1, 16, 1.0f / 127.0f, 1.0f / 127.0f);
    {
        int save = fails;
        for (i = 0; i < 16; i++) {
            if (out8[i] != GOLDEN_SM[i]) {
                printf("  sm[%d]: got %d  expected %d\n",
                       i, (int)out8[i], (int)GOLDEN_SM[i]);
                fails++;
            }
        }
        printf("  softmax_int8:       %s\n", fails == save ? "PASS" : "FAIL");
    }

    if (fails == 0) {
        printf("\n=== ALL PASSED ===\n");
        test_result = 0;
    } else {
        printf("\n=== FAILED: %d mismatch(es) ===\n", fails);
        test_result = 1;
    }

    return (int)test_result;
}
