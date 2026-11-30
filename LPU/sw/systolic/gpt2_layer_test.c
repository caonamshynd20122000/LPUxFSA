/*
 * gpt2_layer_test.c — TDD integration test for gpt2_layer.h
 *
 * Tests gpt2_layer_forward() on cosim_gpt2_sim with compact dimensions:
 *   d_model=32, n_head=1, d_head=32, d_ff=64, seq_len=1
 *
 * All four matmuls exercise the systolic array RTL.
 *
 * Test cases:
 *   1. Zero weights:      output must equal input ± 2 (residual bypass)
 *   2. Patterned weights: hardware vs scalar C reference within ± 2
 *   3. Validation errors: bad dims / seq_len > 1 return -1 and zero output
 *
 * Build and run:
 *   bazel build //sw/systolic:gpt2_layer_test
 *   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
 *   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_layer_test.elf" \
 *               -not -path "*sandbox*" | head -1)
 *   $SIM --binary $ELF
 *
 * Expected output:
 *   [gpt2_layer] test1 (zero weights,     seq=1, d=32): PASS
 *   [gpt2_layer] test2 (patterned weights, seq=1, d=32): PASS
 *   [gpt2_layer] test3 (validation errors,       d=32): PASS
 *   === ALL TESTS PASSED ===
 */

/* Reduce static scratch to fit DM=32, DFF=64 in 64 KB DTCM. */
#define GPT2_MAX_D_MODEL  128    /* covers 3×32=96 for QKV scratch */
#define GPT2_MAX_D_FF      64

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gpt2_layer.h"

/* ---- Test dimensions (all multiples of SYSTOLIC_N=32) ------------------- */
#define DM   32    /* d_model */
#define NH    1    /* n_head  */
#define DFF  64    /* d_ff    */

/* ---- Static weight data ------------------------------------------------- */
static int8_t  s_wqkv_rm  [DM * (DM * 3)];
static int8_t  s_wproj_rm [DM * DM];
static int8_t  s_wfc1_rm  [DM * DFF];
static int8_t  s_wfc2_rm  [DFF * DM];

static int8_t  s_wqkv_t   [DM * (DM * 3)];
static int8_t  s_wproj_t  [DM * DM];
static int8_t  s_wfc1_t   [DM * DFF];
static int8_t  s_wfc2_t   [DFF * DM];

/* LayerNorm parameters (gamma=1.0 → 256, beta=0) */
static int16_t s_ln1_g[DM], s_ln1_b[DM];
static int16_t s_ln2_g[DM], s_ln2_b[DM];

/* weight_loader staging */
static int8_t  s_stage0[1024] __attribute__((aligned(32)));
static int8_t  s_stage1[1024] __attribute__((aligned(32)));

/* I/O */
static int8_t  s_input  [DM];
static int8_t  s_hw_out [DM];
static int8_t  s_ref_out[DM];

/* =========================================================================
 * Scalar reference helpers
 * ========================================================================= */

static void ref_matmul_rm(const int8_t *A, const int8_t *B,
                           int32_t *C, int M, int K, int N)
{
    int m, k, n;
    for (m = 0; m < M; m++)
        for (n = 0; n < N; n++) {
            int32_t acc = 0;
            for (k = 0; k < K; k++)
                acc += (int32_t)A[m * K + k] * (int32_t)B[k * N + n];
            C[m * N + n] = acc;
        }
}

/*
 * ref_gpt2_layer_forward — scalar reference: same 12 steps as
 * gpt2_layer_forward() but uses scalar matmul instead of systolic.
 * Uses w_*.scale from the layer descriptor (single source of truth).
 */
static void ref_gpt2_layer_forward(
    const gpt2_layer_t *lay,
    const int8_t       *input,
    int8_t             *output,
    const int8_t *wqkv_rm, const int8_t *wproj_rm,
    const int8_t *wfc1_rm, const int8_t *wfc2_rm)
{
    int D  = lay->d_model;
    int DF = lay->d_ff;

    float s_in   = lay->scale_input;
    float s_act  = lay->scale_act;
    float s_qkv  = lay->w_qkv.scale;
    float s_proj = lay->w_proj.scale;
    float s_fc1  = lay->w_fc1.scale;
    float s_fc2  = lay->w_fc2.scale;

    static int8_t  r_ln1    [GPT2_MAX_D_MODEL];
    static int32_t r_qkv_i32[GPT2_MAX_D_MODEL * 3];
    static int8_t  r_qkv_i8 [GPT2_MAX_D_MODEL * 3];
    static int8_t  r_v      [GPT2_MAX_D_MODEL];
    static int32_t r_proj_i32[GPT2_MAX_D_MODEL];
    static int8_t  r_proj_i8 [GPT2_MAX_D_MODEL];
    static int8_t  r_res1   [GPT2_MAX_D_MODEL];
    static int8_t  r_ln2    [GPT2_MAX_D_MODEL];
    static int32_t r_fc1_i32[GPT2_MAX_D_FF];
    static int8_t  r_fc1_i8 [GPT2_MAX_D_FF];
    static int32_t r_fc2_i32[GPT2_MAX_D_MODEL];

    int i;

    gpt2__layer_norm(input, r_ln1, 1, D, lay->ln1_gamma, lay->ln1_beta,
                     s_in, s_act);

    ref_matmul_rm(r_ln1, wqkv_rm, r_qkv_i32, 1, D, D * 3);
    gpt2__requant(r_qkv_i32, r_qkv_i8, D * 3, s_act * s_qkv, s_act);

    for (i = 0; i < D; i++) r_v[i] = r_qkv_i8[2 * D + i];

    ref_matmul_rm(r_v, wproj_rm, r_proj_i32, 1, D, D);
    gpt2__requant(r_proj_i32, r_proj_i8, D, s_act * s_proj, s_act);

    gpt2__residual_add(input, r_proj_i8, r_res1, D, s_in, s_act, s_act);

    gpt2__layer_norm(r_res1, r_ln2, 1, D, lay->ln2_gamma, lay->ln2_beta,
                     s_act, s_act);

    ref_matmul_rm(r_ln2, wfc1_rm, r_fc1_i32, 1, D, DF);
    gpt2__requant(r_fc1_i32, r_fc1_i8, DF, s_act * s_fc1, s_act);
    gpt2__gelu(r_fc1_i8, r_fc1_i8, DF, s_act, s_act);

    ref_matmul_rm(r_fc1_i8, wfc2_rm, r_fc2_i32, 1, DF, D);
    gpt2__requant(r_fc2_i32, output, D, s_act * s_fc2, s_act);

    gpt2__residual_add(r_res1, output, output, D, s_act, s_act, s_act);
}

/* =========================================================================
 * Layer setup helper
 * ========================================================================= */

static void setup_layer(gpt2_layer_t *lay)
{
    int i;

    /* Zero the struct first so new fields (bias_qkv/proj/fc1/fc2) default to NULL.
     * These tests use no biases; the NULL check in gpt2_layer_forward skips them. */
    memset(lay, 0, sizeof(*lay));

    wl_pack_tiled(s_wqkv_rm,  s_wqkv_t,  DM, DM * 3);
    wl_pack_tiled(s_wproj_rm, s_wproj_t, DM, DM);
    wl_pack_tiled(s_wfc1_rm,  s_wfc1_t,  DM, DFF);
    wl_pack_tiled(s_wfc2_rm,  s_wfc2_t,  DFF, DM);

    /* w_*.scale is the single authoritative weight scale */
    lay->w_qkv.data  = s_wqkv_t;
    lay->w_qkv.rows  = DM; lay->w_qkv.cols  = DM * 3;
    lay->w_qkv.scale = 1.0f / 127.0f; lay->w_qkv.zero_point = 0;

    lay->w_proj.data  = s_wproj_t;
    lay->w_proj.rows  = DM; lay->w_proj.cols  = DM;
    lay->w_proj.scale = 1.0f / 127.0f; lay->w_proj.zero_point = 0;

    lay->w_fc1.data  = s_wfc1_t;
    lay->w_fc1.rows  = DM; lay->w_fc1.cols  = DFF;
    lay->w_fc1.scale = 1.0f / 127.0f; lay->w_fc1.zero_point = 0;

    lay->w_fc2.data  = s_wfc2_t;
    lay->w_fc2.rows  = DFF; lay->w_fc2.cols  = DM;
    lay->w_fc2.scale = 1.0f / 127.0f; lay->w_fc2.zero_point = 0;

    for (i = 0; i < DM; i++) {
        s_ln1_g[i] = 256; s_ln1_b[i] = 0;
        s_ln2_g[i] = 256; s_ln2_b[i] = 0;
    }
    lay->ln1_gamma = s_ln1_g; lay->ln1_beta = s_ln1_b;
    lay->ln2_gamma = s_ln2_g; lay->ln2_beta = s_ln2_b;

    lay->d_model     = DM;
    lay->n_head      = NH;
    lay->d_ff        = DFF;
    lay->scale_input = 1.0f / 127.0f;
    lay->scale_act   = 1.0f / 127.0f;
}

/* =========================================================================
 * Test 1: Zero weights — output must equal input (residual bypass)
 * ========================================================================= */
static int test1_zero_weights(void)
{
    gpt2_layer_t lay;
    int i, pass = 1;

    memset(s_wqkv_rm,  0, sizeof(s_wqkv_rm));
    memset(s_wproj_rm, 0, sizeof(s_wproj_rm));
    memset(s_wfc1_rm,  0, sizeof(s_wfc1_rm));
    memset(s_wfc2_rm,  0, sizeof(s_wfc2_rm));

    for (i = 0; i < DM; i++) s_input[i] = (int8_t)((i % 2) ? -1 : 1);

    setup_layer(&lay);
    if (gpt2_layer_forward(&lay, s_input, s_hw_out, 1) != 0) {
        printf("[gpt2_layer] test1 FAIL: unexpected error return\n");
        return 0;
    }

    for (i = 0; i < DM; i++) {
        int diff = (int)s_hw_out[i] - (int)s_input[i];
        if (diff < -2 || diff > 2) {
            printf("[gpt2_layer] test1 FAIL: hw[%d]=%d ref=%d diff=%d\n",
                   i, (int)s_hw_out[i], (int)s_input[i], diff);
            pass = 0;
        }
    }
    if (pass)
        printf("[gpt2_layer] test1 (zero weights,     seq=1, d=%d): PASS\n", DM);
    return pass;
}

/* =========================================================================
 * Test 2: Patterned weights — hardware vs scalar C reference within ± 2
 * ========================================================================= */
static int test2_patterned_weights(void)
{
    gpt2_layer_t lay;
    int i, pass = 1;

    for (i = 0; i < DM * DM * 3; i++) s_wqkv_rm[i]  = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * DM;     i++) s_wproj_rm[i]  = (int8_t)(i % 3 - 1);
    for (i = 0; i < DM * DFF;    i++) s_wfc1_rm[i]   = (int8_t)(i % 3 - 1);
    for (i = 0; i < DFF * DM;    i++) s_wfc2_rm[i]   = (int8_t)(i % 5 - 2);

    for (i = 0; i < DM; i++) s_input[i] = (int8_t)(i - DM / 2);

    setup_layer(&lay);
    if (gpt2_layer_forward(&lay, s_input, s_hw_out, 1) != 0) {
        printf("[gpt2_layer] test2 FAIL: unexpected error return\n");
        return 0;
    }

    ref_gpt2_layer_forward(&lay, s_input, s_ref_out,
                            s_wqkv_rm, s_wproj_rm, s_wfc1_rm, s_wfc2_rm);

    for (i = 0; i < DM; i++) {
        int diff = (int)s_hw_out[i] - (int)s_ref_out[i];
        if (diff < -2 || diff > 2) {
            printf("[gpt2_layer] test2 FAIL: hw[%d]=%d ref[%d]=%d diff=%d\n",
                   i, (int)s_hw_out[i], i, (int)s_ref_out[i], diff);
            pass = 0;
        }
    }
    if (pass)
        printf("[gpt2_layer] test2 (patterned weights, seq=1, d=%d): PASS\n", DM);
    return pass;
}

/* =========================================================================
 * Test 3: Validation errors — bad descriptors return -1 and zero output
 * ========================================================================= */
static int test3_validation(void)
{
    gpt2_layer_t lay;
    int pass = 1, ret, i;
    int8_t dummy_out[DM];

    memset(s_wqkv_rm, 0, sizeof(s_wqkv_rm));
    memset(s_wproj_rm, 0, sizeof(s_wproj_rm));
    memset(s_wfc1_rm, 0, sizeof(s_wfc1_rm));
    memset(s_wfc2_rm, 0, sizeof(s_wfc2_rm));
    for (i = 0; i < DM; i++) s_input[i] = 1;
    setup_layer(&lay);

    /* 3a: seq_len != 1 must return -1 and zero the output */
    memset(dummy_out, 0x5A, DM);
    ret = gpt2_layer_forward(&lay, s_input, dummy_out, 2);
    if (ret != -1) {
        printf("[gpt2_layer] test3a FAIL: seq_len=2 returned %d, want -1\n", ret);
        pass = 0;
    }
    for (i = 0; i < DM * 2; i++) {
        if (((uint8_t *)dummy_out)[i] != 0) {
            printf("[gpt2_layer] test3a FAIL: output not zeroed at byte %d\n", i);
            pass = 0;
            break;
        }
    }

    /* 3b: d_model not multiple of 32 must return -1 */
    lay.d_model = 17;
    memset(dummy_out, 0x5A, DM);
    ret = gpt2_layer_forward(&lay, s_input, dummy_out, 1);
    if (ret != -1) {
        printf("[gpt2_layer] test3b FAIL: d_model=17 returned %d, want -1\n", ret);
        pass = 0;
    }
    lay.d_model = DM;  /* restore */

    /* 3c: w_qkv.cols mismatch must return -1 */
    lay.w_qkv.cols = DM * 2;   /* wrong: should be DM * 3 */
    memset(dummy_out, 0x5A, DM);
    ret = gpt2_layer_forward(&lay, s_input, dummy_out, 1);
    if (ret != -1) {
        printf("[gpt2_layer] test3c FAIL: bad w_qkv.cols returned %d, want -1\n", ret);
        pass = 0;
    }
    lay.w_qkv.cols = DM * 3;   /* restore */

    /* 3d: d_model > GPT2_MAX_D_MODEL must return -1 */
    lay.d_model = GPT2_MAX_D_MODEL + 32;
    memset(dummy_out, 0x5A, DM);
    ret = gpt2_layer_forward(&lay, s_input, dummy_out, 1);
    if (ret != -1) {
        printf("[gpt2_layer] test3d FAIL: d_model overflow returned %d, want -1\n", ret);
        pass = 0;
    }
    lay.d_model = DM;  /* restore */

    if (pass)
        printf("[gpt2_layer] test3 (validation errors,       d=%d): PASS\n", DM);
    return pass;
}

/* =========================================================================
 * main
 * ========================================================================= */
int main(void)
{
    weight_loader_init((uint32_t)(uintptr_t)s_stage0,
                       (uint32_t)(uintptr_t)s_stage1, 0);

    int ok = 1;
    ok &= test1_zero_weights();
    ok &= test2_patterned_weights();
    ok &= test3_validation();

    if (ok)
        printf("=== ALL TESTS PASSED ===\n");
    else
        printf("=== TESTS FAILED ===\n");
    return ok ? 0 : 1;
}
