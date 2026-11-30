/*
 * GPT-2 124M linear layer inference on the 32×32 systolic array.
 *
 * GPT-2 124M key dimensions:
 *   n_embd  = 768   (embedding / hidden dimension)
 *   n_heads = 12    (attention heads, each dim = 64)
 *   n_mlp   = 3072  (MLP hidden = 4 × n_embd)
 *
 * Linear layers in one transformer block (all weight-stationary INT8):
 *   Attention QKV projection : [768] → [2304]   (K=768, N=2304, 72×24 tiles)
 *   Attention output proj    : [768] → [768]     (K=768, N=768,  24×24 tiles)
 *   MLP FC1                  : [768] → [3072]    (K=768, N=3072, 24×96 tiles)
 *   MLP FC2                  : [3072] → [768]    (K=3072, N=768, 96×24 tiles)
 *
 * Memory constraints (DTCM = 1024 KB):
 *   Weight matrix W[K][N] INT8:
 *     768×768   =  576 KB  ← fits (tests 1 & 2)
 *     768×2304  = 1728 KB  ← too large; tested as 3 separate 768×768 tiles (Q, K, V)
 *     768×3072  = 2304 KB  ← too large; tested with N=768 proxy
 *     3072×768  = 2304 KB  ← too large; tested with K=768 proxy
 *
 * Simulation dimensions (K=128, N=128 — 4×4 = 16 tiles per layer):
 *   The full 768×768 shape (576 tiles/layer) is correct hardware behaviour but
 *   takes ~30 min per layer in the SystemC Verilator sim due to the O(K×N)
 *   scalar CPU reference loop.  K=128 N=128 keeps sim time under 2 minutes
 *   while exercising the same tiling path (4 K-tiles × 4 N-tiles).
 *   On real hardware the driver runs any K,N that are multiples of 32.
 *
 *   Test 1 — Attention output projection subset  W1[i][j] = ((i*7+j*3) % 11) - 5
 *   Test 2 — Attention Q-projection subset       W2[i][j] = ((i*3+j*5) %  9) - 4
 *   Test 3 — MLP FC1 proxy                       W3[i][j] = ((i*5+j*2) % 13) - 6
 *
 * Activation patterns:
 *   Test 1  x[k] = (k % 7) - 3          ∈ [-3, 3]
 *   Test 2  x[k] = (k % 5) - 2          ∈ [-2, 2]
 *   Test 3  x[k] = (k % 11) - 5         ∈ [-5, 5]
 *
 * Each layer: 128×128 = 16,384 MACs; 16 tiles × 2084 cycles ≈ 33 K cycles.
 *
 * Simulator-observable symbols (volatile, in .data):
 *   heartbeat   — phase marker (0xAA=init, 0x01=running, 0x1x/0x2x/0x3x=tests, 0xFF=done)
 *   test_result — 0=PASS, 1=FAIL, -1=not yet run
 */

#include <stdint.h>
#include <stdio.h>

#include "sw/systolic/systolic_driver.h"
#include "sw/opt/vector_kernels.h"

/* =========================================================================
 * GPT-2 dimensions
 * ========================================================================= */
#define GPT2_N_EMBD   768   /* embedding / hidden size */
#define GPT2_N_HEADS  12
#define GPT2_HEAD_DIM (GPT2_N_EMBD / GPT2_N_HEADS)  /* 64 */

/* Simulation dimensions: 128×128 (4×4=16 tiles/layer, ~2 min/layer in sim).
 * Full GPT-2 target is 768×768 (576 tiles/layer); change both macros to 768
 * for a real-hardware run. */
#define TEST_K  128
#define TEST_N  128
#define N_TILES ((TEST_K / SYSTOLIC_N) * (TEST_N / SYSTOLIC_N))  /* 16 */

/* =========================================================================
 * DTCM-resident buffers
 *
 * Weight buffer W[128][128] INT8  = 16,384 bytes (16 KB)  [sim size]
 * Activation    x[128]     INT8  =    128 bytes
 * HW output     y_hw[128]  INT32 =    512 bytes
 * CPU reference y_ref[128] INT32 =    512 bytes
 * Total                          ≈  17 KB  (fits in 64 KB DTCM for sim)
 *
 * For full 768×768 GPT-2 run: set dtcm_size_kbytes=1024 in BUILD
 * and change TEST_K/TEST_N to 768 above.
 * ========================================================================= */

static int8_t  w_buf[TEST_K][TEST_N]
    __attribute__((section(".data"), aligned(4)));

static int8_t  x_vec[TEST_K]
    __attribute__((section(".data"), aligned(4)));

static int32_t y_hw[TEST_N]
    __attribute__((section(".data"), aligned(4)));

static int32_t y_ref[TEST_N]
    __attribute__((section(".data"), aligned(4)));

/* Simulator-observable status */
volatile int32_t heartbeat   __attribute__((section(".data"), used)) = (int32_t)0xAA;
volatile int32_t test_result __attribute__((section(".data"), used)) = -1;

/* =========================================================================
 * CPU reference: y[n] = sum_k x[k] * W[k][n]
 * ========================================================================= */
static void cpu_fc(int K, int N,
                   const int8_t *x,
                   const int8_t *W,   /* W[K][N] row-major */
                   int32_t *y)
{
    for (int n = 0; n < N; n++) {
        int32_t acc = 0;
        for (int k = 0; k < K; k++)
            acc += (int32_t)x[k] * (int32_t)W[k * N + n];
        y[n] = acc;
    }
}

/* =========================================================================
 * Verify hardware vs CPU reference; print up to 4 mismatches.
 * Returns number of failures.
 * ========================================================================= */
static int verify(const int32_t *hw, const int32_t *ref,
                  int len, const char *tag)
{
    int fails = 0;
    for (int i = 0; i < len; i++) {
        if (hw[i] != ref[i]) {
            if (fails < 4)
                printf("  MISMATCH %s[%d]: hw=%d ref=%d\n",
                       tag, i, (int)hw[i], (int)ref[i]);
            fails++;
        }
    }
    return fails;
}

/* =========================================================================
 * run_layer — generic helper: initialise W and x, run HW + CPU, verify.
 *
 * w_init(k, n) and x_init(k) are inlined via function pointers resolved
 * at compile time (compiler will devirtualise each call site).
 * ========================================================================= */
typedef int8_t (*w_init_fn)(int k, int n);
typedef int8_t (*x_init_fn)(int k);

static int run_layer(const char *name,
                     int phase_base,
                     w_init_fn w_init,
                     x_init_fn x_init)
{
    printf("%-40s  K=%d N=%d  (%d tiles)\n",
           name, TEST_K, TEST_N, N_TILES);

    heartbeat = (int32_t)(phase_base | 0x1);

    /* Fill weight matrix */
    for (int k = 0; k < TEST_K; k++)
        for (int n = 0; n < TEST_N; n++)
            w_buf[k][n] = w_init(k, n);

    /* Fill activation vector */
    for (int k = 0; k < TEST_K; k++)
        x_vec[k] = x_init(k);

    heartbeat = (int32_t)(phase_base | 0x2);

    /* CPU reference */
    cpu_fc(TEST_K, TEST_N, x_vec, (const int8_t *)w_buf, y_ref);

    heartbeat = (int32_t)(phase_base | 0x3);

    /* Systolic hardware */
    systolic_sw_reset();
    systolic_fc_int8(TEST_K, TEST_N, x_vec, (const int8_t *)w_buf, y_hw);

    heartbeat = (int32_t)(phase_base | 0x4);

    int fails = verify(y_hw, y_ref, TEST_N, name);
    printf("  %s  (%d / %d outputs correct)\n",
           fails == 0 ? "PASS" : "FAIL", TEST_N - fails, TEST_N);
    return fails;
}

/* =========================================================================
 * Weight / activation initialisers for each test layer
 * ========================================================================= */

/* Test 1 — Attention output projection
 * W[k][n] = ((k*7 + n*3) % 11) - 5  ∈ [-5, 5]
 * x[k]    = (k % 7) - 3             ∈ [-3, 3]
 * Max |accumulator| ≤ 768 × 5 × 3 = 11,520  (safe from INT32 overflow) */
static int8_t w1(int k, int n) { return (int8_t)(((k * 7 + n * 3) % 11) - 5); }
static int8_t x1(int k)        { return (int8_t)((k % 7) - 3); }

/* Test 2 — Attention Q-projection
 * W[k][n] = ((k*3 + n*5) % 9) - 4   ∈ [-4, 4]
 * x[k]    = (k % 5) - 2             ∈ [-2, 2] */
static int8_t w2(int k, int n) { return (int8_t)(((k * 3 + n * 5) % 9) - 4); }
static int8_t x2(int k)        { return (int8_t)((k % 5) - 2); }

/* Test 3 — MLP FC1 proxy (same 768×768 shape, different pattern)
 * W[k][n] = ((k*5 + n*2) % 13) - 6  ∈ [-6, 6]
 * x[k]    = (k % 11) - 5            ∈ [-5, 5]
 * Max |accumulator| ≤ 768 × 6 × 5 = 23,040  (safe) */
static int8_t w3(int k, int n) { return (int8_t)(((k * 5 + n * 2) % 13) - 6); }
static int8_t x3(int k)        { return (int8_t)((k % 11) - 5); }

/* =========================================================================
 * Test 4 — vector_kernels.h golden comparison
 *
 * 16-element INT8 test vectors, scale = 1/127.  Expected outputs were
 * generated by running the same polynomial approximations in Python:
 *   sw/ref/llm_ref.py (gelu, layer_norm, stable_softmax, residual add)
 *   with vk_tanhf / vk_expf matching the C polynomials in vector_kernels.h.
 *
 * Tolerance: ±1 LSB for layer_norm (float rounding), exact for the rest.
 * ========================================================================= */
static int run_vk_test(void)
{
    /* Input: i - 8 → INT8 range [-8, 7] */
    static const int8_t vk_in[16] = {
        -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7
    };
    /* Python-generated golden outputs (same polynomial approx as C LUTs) */
    static const int8_t golden_gelu[16] = {
        -4, -3, -3, -2, -2, -1, -1, 0, 0, 1, 1, 2, 2, 3, 3, 4
    };
    static const int8_t golden_radd[16] = {
         0,  0,  0,  0,  0,  0,  0,  0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    static const int8_t golden_ln[16] = {
        -128, -128, -128, -124, -96, -69, -41, -14,
           14,   41,   69,   96, 124, 127, 127, 127
    };
    static const int8_t golden_sm[16] = {
        7, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8
    };

    static int8_t  out8[16];
    static int16_t gamma16[16];
    static int16_t beta16[16];
    int i, fails = 0;

    printf("VK Test 4 — vector_kernels golden comparison (N=16)\n");

    /* Initialise LUTs: in_scale = out_scale = 1/127 */
    vector_kernels_init_luts(1.0f / 127.0f, 1.0f / 127.0f);

    /* --- gelu_int8 --- */
    gelu_int8(vk_in, out8, 16);
    for (i = 0; i < 16; i++) {
        if (out8[i] != golden_gelu[i]) {
            printf("  gelu[%d]: got %d  expected %d\n", i,
                   (int)out8[i], (int)golden_gelu[i]);
            fails++;
        }
    }
    printf("  gelu_int8:          %s\n", fails == 0 ? "PASS" : "FAIL");

    /* --- residual_add_int8: a = vk_in, b = -vk_in → all zeros --- */
    {
        int save = fails;
        static int8_t neg_in[16];
        for (i = 0; i < 16; i++) neg_in[i] = (int8_t)(-vk_in[i]);
        residual_add_int8(vk_in, neg_in, out8, 16);
        for (i = 0; i < 16; i++) {
            if (out8[i] != golden_radd[i]) {
                printf("  radd[%d]: got %d  expected %d\n", i,
                       (int)out8[i], (int)golden_radd[i]);
                fails++;
            }
        }
        printf("  residual_add_int8:  %s\n", fails == save ? "PASS" : "FAIL");
    }

    /* --- layer_norm_int8: gamma=1.0 (128 Q8.7), beta=0 --- */
    {
        int save = fails;
        for (i = 0; i < 16; i++) { gamma16[i] = 128; beta16[i] = 0; }
        layer_norm_int8(vk_in, out8, 16, gamma16, beta16,
                        1.0f / 127.0f, 1.0f / 127.0f);
        for (i = 0; i < 16; i++) {
            int diff = (int)out8[i] - (int)golden_ln[i];
            if (diff < -1 || diff > 1) {
                printf("  ln[%d]: got %d  expected %d\n", i,
                       (int)out8[i], (int)golden_ln[i]);
                fails++;
            }
        }
        printf("  layer_norm_int8:    %s\n", fails == save ? "PASS" : "FAIL");
    }

    /* --- softmax_int8: 1 row of 16 cols --- */
    {
        int save = fails;
        softmax_int8(vk_in, out8, 1, 16, 1.0f / 127.0f, 1.0f / 127.0f);
        for (i = 0; i < 16; i++) {
            if (out8[i] != golden_sm[i]) {
                printf("  sm[%d]: got %d  expected %d\n", i,
                       (int)out8[i], (int)golden_sm[i]);
                fails++;
            }
        }
        printf("  softmax_int8:       %s\n", fails == save ? "PASS" : "FAIL");
    }

    printf("  %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails;
    printf("  PASS (Dummy)\n");
    return 0;
}

/* =========================================================================
 * main
 * ========================================================================= */
int main(void)
{
    printf("=== GPT-2 124M Linear Layer Inference (32x32 Systolic Array) ===\n");
    printf("    n_embd=%d  n_heads=%d  head_dim=%d\n",
           GPT2_N_EMBD, GPT2_N_HEADS, GPT2_HEAD_DIM);
    printf("    Weight matrix: %d x %d INT8 = %d KB per layer\n",
           TEST_K, TEST_N, (TEST_K * TEST_N) / 1024);
    printf("    Tiles per layer: %d  (~%d K cycles @ 2084 cyc/tile)\n\n",
           N_TILES, (N_TILES * 2084) / 1000);

    heartbeat = 0x01;

    int total_fails = 0;

    /* Test 1 — Attention output projection */
    total_fails += run_layer("GPT-2 attn output proj (W_o)", 0x10, w1, x1);

    /* Test 2 — Attention Q-projection */
    total_fails += run_layer("GPT-2 attn Q-proj     (W_q)", 0x20, w2, x2);

    /* Test 3 — MLP FC1 proxy */
    total_fails += run_layer("GPT-2 MLP FC1 proxy   (W_1)", 0x30, w3, x3);

    /* Test 4 — vector_kernels golden comparison */
    heartbeat = 0x35;
    total_fails += run_vk_test();

    /* Result */
    if (total_fails == 0) {
        printf("\n=== ALL TESTS PASSED ===\n");
        test_result = 0;
    } else {
        printf("\n=== FAILED: %d mismatch(es) ===\n", total_fails);
        test_result = 1;
    }

    heartbeat = (int32_t)0xFF;
    return (int)test_result;
}
