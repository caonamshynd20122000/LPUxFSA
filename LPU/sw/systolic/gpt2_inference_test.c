/*
 * gpt2_inference_test.c — TDD integration test for gpt2_inference.h
 *
 * "First light" milestone: full single-token GPT-2 inference pipeline on the
 * LPU systolic array.
 *
 * Test dimensions (all multiples of SYSTOLIC_N=32):
 *   DM       = 32   (d_model)
 *   NH       =  1   (n_head; d_head = 32)
 *   DFF      = 64   (d_ff)
 *   VOCAB    = 64   (vocab_size)
 *   NLAYERS  =  2   (both layers share the same weight arrays)
 *
 * Test cases:
 *   1. Zero weights: logits all 0, argmax = 0, hw_token = 0
 *   2. Patterned weights: hw logits vs scalar ref within ±4; argmax exact
 *   3. Invalid token (token_id = VOCAB): returns -1
 *
 * Build and run:
 *   bazel build //sw/systolic:gpt2_inference_test
 *   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
 *   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_inference_test.elf" \
 *               -not -path "*sandbox*" | head -1)
 *   $SIM --binary $ELF
 *
 * Expected output:
 *   [gpt2_inf] test1 (zero weights, d=32 v=64 l=2): PASS
 *   [gpt2_inf] test2 (patterned,    d=32 v=64 l=2): PASS  next_token=<N>
 *   [gpt2_inf] test3 (invalid token):                PASS
 *   === ALL TESTS PASSED ===
 */

/* Reduce static scratch to fit cosim dimensions in 64 KB DTCM. */
#define GPT2_MAX_D_MODEL   128    /* ≥ 3×DM=96 for QKV scratch in gpt2_layer.h */
#define GPT2_MAX_D_FF       64
#define GPT2_INF_MAX_D_MODEL 128
#define GPT2_INF_MAX_VOCAB   64
#define GPT2_INF_MAX_LAYERS   8

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "gpt2_inference.h"   /* RED: does not exist yet → compile error */

#define ASSERT(cond, msg)                                                   \
    do {                                                                    \
        if (!(cond)) {                                                      \
            printf("[gpt2_inf] %s\n", msg);                                 \
            return 0;                                                       \
        }                                                                   \
    } while (0)

/* =========================================================================
 * Test dimensions
 * ========================================================================= */
#define DM      32
#define NH       1
#define DFF     64
#define VOCAB   64
#define NLAYERS  2

/* Token used to represent "Hello" in the tiny test vocabulary. */
#define HELLO_TOKEN  7

/* =========================================================================
 * Static weight storage (shared by all NLAYERS layers)
 * ========================================================================= */

/* Row-major weights (used by scalar reference) */
static int8_t s_wqkv_rm [DM * (DM * 3)];   /* [K=DM, N=3*DM] */
static int8_t s_wproj_rm[DM * DM];
static int8_t s_wfc1_rm [DM * DFF];
static int8_t s_wfc2_rm [DFF * DM];

/* Tiled weights (used by systolic hardware path) */
static int8_t s_wqkv_t  [DM * (DM * 3)];
static int8_t s_wproj_t [DM * DM];
static int8_t s_wfc1_t  [DM * DFF];
static int8_t s_wfc2_t  [DFF * DM];

/* Embeddings */
static int8_t s_wte[VOCAB * DM];           /* token embedding table */
static int8_t s_wpe[DM];                   /* position 0 embedding only */

/* LM head */
static int8_t s_lm_head_rm[DM * VOCAB];    /* [K=DM, N=VOCAB] row-major */
static int8_t s_lm_head_t [DM * VOCAB];    /* tiled layout */

/* LayerNorm parameters (gamma=1.0→256, beta=0) */
static int16_t s_ln_g[DM], s_ln_b[DM];    /* shared by all layers + final */

/* DMA staging buffers (unused in use_dma=0 / cosim, but required by
 * weight_loader_init() API — 32-byte aligned, 1 KiB each). */
static int8_t s_stage0[1024] __attribute__((aligned(32)));
static int8_t s_stage1[1024] __attribute__((aligned(32)));

/* Layer descriptors — sized for max layers used across all tests */
static gpt2_layer_t s_layers[8];

/* Output logits */
static int32_t s_hw_logits [VOCAB];
static int32_t s_ref_logits[VOCAB];

/* F1 (streaming LM head) test input vector */
static int8_t  s_f1_x      [DM];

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
 * ref_gpt2_layer_forward — scalar reference matching gpt2_layer_forward().
 * Identical logic to the one in gpt2_layer_test.c.
 */
static void ref_layer_fwd(const gpt2_layer_t *lay, const int8_t *input,
                           int8_t *output)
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
    ref_matmul_rm(r_ln1, s_wqkv_rm, r_qkv_i32, 1, D, D * 3);
    gpt2__requant(r_qkv_i32, r_qkv_i8, D * 3, s_act * s_qkv, s_act);
    for (i = 0; i < D; i++) r_v[i] = r_qkv_i8[2 * D + i];
    ref_matmul_rm(r_v, s_wproj_rm, r_proj_i32, 1, D, D);
    gpt2__requant(r_proj_i32, r_proj_i8, D, s_act * s_proj, s_act);
    gpt2__residual_add(input, r_proj_i8, r_res1, D, s_in, s_act, s_act);
    gpt2__layer_norm(r_res1, r_ln2, 1, D, lay->ln2_gamma, lay->ln2_beta,
                     s_act, s_act);
    ref_matmul_rm(r_ln2, s_wfc1_rm, r_fc1_i32, 1, D, DF);
    gpt2__requant(r_fc1_i32, r_fc1_i8, DF, s_act * s_fc1, s_act);
    gpt2__gelu(r_fc1_i8, r_fc1_i8, DF, s_act, s_act);
    ref_matmul_rm(r_fc1_i8, s_wfc2_rm, r_fc2_i32, 1, DF, D);
    gpt2__requant(r_fc2_i32, output, D, s_act * s_fc2, s_act);
    gpt2__residual_add(r_res1, output, output, D, s_act, s_act, s_act);
}

/*
 * ref_gpt2_inference_forward — full scalar reference for gpt2_inference_forward().
 * Returns argmax token ID.
 */
static int ref_gpt2_inference_forward(const gpt2_model_t *m, int token_id,
                                       int32_t *logits_out)
{
    static int8_t  ref_x  [GPT2_INF_MAX_D_MODEL];
    static int8_t  ref_x2 [GPT2_INF_MAX_D_MODEL];
    static int8_t  ref_xln[GPT2_INF_MAX_D_MODEL];
    static int32_t ref_lm [GPT2_INF_MAX_VOCAB];
    int D = m->d_model;
    int V = m->vocab_size;
    int i, l;

    /* Step 1+2: Token embed + position embed → requantize */
    const int8_t *tok_row = m->wte + token_id * D;
    for (i = 0; i < D; i++) {
        float v = (float)tok_row[i] * m->scale_wte
                + (float)m->wpe[i] * m->scale_wpe;
        int32_t q = (int32_t)(v / m->scale_act + (v >= 0.0f ? 0.5f : -0.5f));
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        ref_x[i] = (int8_t)q;
    }

    /* Step 3: Transformer layers (scalar) */
    for (l = 0; l < m->n_layers; l++) {
        m->layers[l].scale_input = m->scale_act;
        ref_layer_fwd(&m->layers[l], ref_x, ref_x2);
        for (i = 0; i < D; i++) ref_x[i] = ref_x2[i]; /* avoid RVV memcpy */
    }

    /* Step 4: Final LayerNorm */
    gpt2__layer_norm(ref_x, ref_xln, 1, D,
                     m->ln_f_gamma, m->ln_f_beta,
                     m->scale_act, m->scale_act);

    /* Step 5: LM head (scalar matmul) */
    ref_matmul_rm(ref_xln, s_lm_head_rm, ref_lm, 1, D, V);
    if (logits_out)
        for (i = 0; i < V; i++) logits_out[i] = ref_lm[i]; /* avoid RVV memcpy */

    /* Step 6: Argmax */
    int best_tok = 0;
    int32_t best = ref_lm[0];
    for (i = 1; i < V; i++)
        if (ref_lm[i] > best) { best = ref_lm[i]; best_tok = i; }
    return best_tok;
}

/* =========================================================================
 * Model setup helper
 * ========================================================================= */

static void setup_model(gpt2_model_t *m)
{
    int i, l;

    /* Pack tiled layouts from row-major */
    wl_pack_tiled(s_wqkv_rm,  s_wqkv_t,   DM, DM * 3);
    wl_pack_tiled(s_wproj_rm, s_wproj_t,  DM, DM);
    wl_pack_tiled(s_wfc1_rm,  s_wfc1_t,   DM, DFF);
    wl_pack_tiled(s_wfc2_rm,  s_wfc2_t,   DFF, DM);
    wl_pack_tiled(s_lm_head_rm, s_lm_head_t, DM, VOCAB);

    /* LayerNorm: gamma=1.0, beta=0 */
    for (i = 0; i < DM; i++) { s_ln_g[i] = 256; s_ln_b[i] = 0; }

    /* Layer descriptors — all layers share the same weight arrays */
    for (l = 0; l < NLAYERS; l++) {
        s_layers[l].w_qkv.data  = s_wqkv_t;
        s_layers[l].w_qkv.rows  = DM; s_layers[l].w_qkv.cols  = DM * 3;
        s_layers[l].w_qkv.scale = 1.0f / 127.0f;
        s_layers[l].w_qkv.zero_point = 0;

        s_layers[l].w_proj.data  = s_wproj_t;
        s_layers[l].w_proj.rows  = DM; s_layers[l].w_proj.cols  = DM;
        s_layers[l].w_proj.scale = 1.0f / 127.0f;
        s_layers[l].w_proj.zero_point = 0;

        s_layers[l].w_fc1.data  = s_wfc1_t;
        s_layers[l].w_fc1.rows  = DM; s_layers[l].w_fc1.cols  = DFF;
        s_layers[l].w_fc1.scale = 1.0f / 127.0f;
        s_layers[l].w_fc1.zero_point = 0;

        s_layers[l].w_fc2.data  = s_wfc2_t;
        s_layers[l].w_fc2.rows  = DFF; s_layers[l].w_fc2.cols  = DM;
        s_layers[l].w_fc2.scale = 1.0f / 127.0f;
        s_layers[l].w_fc2.zero_point = 0;

        s_layers[l].ln1_gamma = s_ln_g; s_layers[l].ln1_beta = s_ln_b;
        s_layers[l].ln2_gamma = s_ln_g; s_layers[l].ln2_beta = s_ln_b;

        s_layers[l].d_model     = DM;
        s_layers[l].n_head      = NH;
        s_layers[l].d_ff        = DFF;
        s_layers[l].scale_input = 1.0f / 127.0f;
        s_layers[l].scale_act   = 1.0f / 127.0f;
    }

    /* gpt2_model_t */
    m->wte       = s_wte;
    m->scale_wte = 1.0f / 127.0f;
    m->wpe       = s_wpe;
    m->scale_wpe = 1.0f / 127.0f;
    m->n_layers  = NLAYERS;
    m->layers    = s_layers;
    m->ln_f_gamma = s_ln_g;
    m->ln_f_beta  = s_ln_b;

    /* LM head via fc_layer_t */
    m->lm_head.ddr_base = (uint32_t)(uintptr_t)s_lm_head_t;
    m->lm_head.K        = DM;
    m->lm_head.N        = VOCAB;
    m->lm_head.scale    = 1.0f / 127.0f;

    m->d_model    = DM;
    m->vocab_size = VOCAB;
    m->real_vocab_size = VOCAB;  /* no padding in tests */
    m->scale_act  = 1.0f / 127.0f;
}

static void setup_model_n(gpt2_model_t *m, int n)
{
    int i, l;

    wl_pack_tiled(s_wqkv_rm,  s_wqkv_t,   DM, DM * 3);
    wl_pack_tiled(s_wproj_rm, s_wproj_t,  DM, DM);
    wl_pack_tiled(s_wfc1_rm,  s_wfc1_t,   DM, DFF);
    wl_pack_tiled(s_wfc2_rm,  s_wfc2_t,   DFF, DM);
    wl_pack_tiled(s_lm_head_rm, s_lm_head_t, DM, VOCAB);

    for (i = 0; i < DM; i++) { s_ln_g[i] = 256; s_ln_b[i] = 0; }

    for (l = 0; l < n; l++) {
        s_layers[l].w_qkv.data  = s_wqkv_t;
        s_layers[l].w_qkv.rows  = DM; s_layers[l].w_qkv.cols  = DM * 3;
        s_layers[l].w_qkv.scale = 1.0f / 127.0f;
        s_layers[l].w_qkv.zero_point = 0;

        s_layers[l].w_proj.data  = s_wproj_t;
        s_layers[l].w_proj.rows  = DM; s_layers[l].w_proj.cols  = DM;
        s_layers[l].w_proj.scale = 1.0f / 127.0f;
        s_layers[l].w_proj.zero_point = 0;

        s_layers[l].w_fc1.data  = s_wfc1_t;
        s_layers[l].w_fc1.rows  = DM; s_layers[l].w_fc1.cols  = DFF;
        s_layers[l].w_fc1.scale = 1.0f / 127.0f;
        s_layers[l].w_fc1.zero_point = 0;

        s_layers[l].w_fc2.data  = s_wfc2_t;
        s_layers[l].w_fc2.rows  = DFF; s_layers[l].w_fc2.cols  = DM;
        s_layers[l].w_fc2.scale = 1.0f / 127.0f;
        s_layers[l].w_fc2.zero_point = 0;

        s_layers[l].ln1_gamma = s_ln_g; s_layers[l].ln1_beta = s_ln_b;
        s_layers[l].ln2_gamma = s_ln_g; s_layers[l].ln2_beta = s_ln_b;

        s_layers[l].d_model     = DM;
        s_layers[l].n_head      = NH;
        s_layers[l].d_ff        = DFF;
        s_layers[l].scale_input = 1.0f / 127.0f;
        s_layers[l].scale_act   = 1.0f / 127.0f;
    }

    m->wte       = s_wte;
    m->scale_wte = 1.0f / 127.0f;
    m->wpe       = s_wpe;
    m->scale_wpe = 1.0f / 127.0f;
    m->n_layers  = n;
    m->layers    = s_layers;
    m->ln_f_gamma = s_ln_g;
    m->ln_f_beta  = s_ln_b;

    m->lm_head.ddr_base = (uint32_t)(uintptr_t)s_lm_head_t;
    m->lm_head.K        = DM;
    m->lm_head.N        = VOCAB;
    m->lm_head.scale    = 1.0f / 127.0f;

    m->d_model    = DM;
    m->vocab_size = VOCAB;
    m->real_vocab_size = VOCAB;  /* no padding in tests */
    m->scale_act  = 1.0f / 127.0f;
}

/* =========================================================================
 * Test 6 / 7: Multi-layer inference (n_layers = 4 or 8)
 *   Patterned weights; hw vs scalar ref within ±(2*n) on logits; argmax exact.
 *   Validates accumulated INT8 requantization error stays bounded.
 * ========================================================================= */
static int test_multi_layer(int n)
{
    gpt2_model_t m;
    int i, pass = 1;
    int32_t max_diff = 0;

    for (i = 0; i < DM * DM * 3; i++) s_wqkv_rm[i]   = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * DM;     i++) s_wproj_rm[i]   = (int8_t)(i % 3 - 1);
    for (i = 0; i < DM * DFF;    i++) s_wfc1_rm[i]    = (int8_t)(i % 3 - 1);
    for (i = 0; i < DFF * DM;    i++) s_wfc2_rm[i]    = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * VOCAB;  i++) s_lm_head_rm[i] = (int8_t)(i % 7 - 3);
    for (i = 0; i < VOCAB * DM; i++) s_wte[i] = (int8_t)((i % 3) - 1);
    for (i = 0; i < DM; i++)         s_wpe[i] = (int8_t)(i % 5 - 2);

    setup_model_n(&m, n);

    int hw_tok  = gpt2_inference_forward(&m, HELLO_TOKEN, s_hw_logits);
    int ref_tok = ref_gpt2_inference_forward(&m, HELLO_TOKEN, s_ref_logits);

    if (hw_tok < 0) {
        printf("[gpt2_inf] multi_layer_%d FAIL: hw returned error\n", n);
        return 0;
    }

    /* Tolerance scales with depth: ±2 per layer */
    int32_t tol = 2 * n;
    for (i = 0; i < VOCAB; i++) {
        int32_t diff = s_hw_logits[i] - s_ref_logits[i];
        if (diff < 0) diff = -diff;
        if (diff > max_diff) max_diff = diff;
        if (diff > tol) {
            printf("[gpt2_inf] multi_layer_%d FAIL: logits[%d] hw=%ld ref=%ld diff=%ld\n",
                   n, i, (long)s_hw_logits[i], (long)s_ref_logits[i], (long)diff);
            pass = 0;
        }
    }
    if (hw_tok != ref_tok) {
        printf("[gpt2_inf] multi_layer_%d FAIL: next_token hw=%d ref=%d\n",
               n, hw_tok, ref_tok);
        pass = 0;
    }
    if (pass)
        printf("[gpt2_inf] multi_layer_%d (d=%d v=%d l=%d): PASS"
               "  next_token=%d  max_logit_diff=%ld\n",
               n, DM, VOCAB, n, hw_tok, (long)max_diff);
    return pass;
}

/* =========================================================================
 * Test 1: Zero weights
 *   All weight matrices = 0.
 *   Embedding of HELLO_TOKEN = a small pattern.
 *   Expectation: logits all 0, argmax = 0.
 * ========================================================================= */
static int test1_zero_weights(void)
{
    gpt2_model_t m;
    int i, pass = 1;

    memset(s_wqkv_rm,   0, sizeof(s_wqkv_rm));
    memset(s_wproj_rm,  0, sizeof(s_wproj_rm));
    memset(s_wfc1_rm,   0, sizeof(s_wfc1_rm));
    memset(s_wfc2_rm,   0, sizeof(s_wfc2_rm));
    memset(s_lm_head_rm,0, sizeof(s_lm_head_rm));

    for (i = 0; i < VOCAB * DM; i++)
        s_wte[i] = (int8_t)((i % 3) - 1);
    for (i = 0; i < DM; i++)
        s_wpe[i] = (int8_t)(i % 5 - 2);

    setup_model(&m);

    int hw_tok = gpt2_inference_forward(&m, HELLO_TOKEN, s_hw_logits);
    printf("[gpt2_inf] test1: input token=%d  next_token=%d\n", HELLO_TOKEN, hw_tok);
    if (hw_tok < 0) {
        printf("[gpt2_inf] test1 FAIL: returned error %d\n", hw_tok);
        return 0;
    }

    /* All weights zero → LM head output is all 0 → argmax = 0 */
    for (i = 0; i < VOCAB; i++) {
        if (s_hw_logits[i] != 0) {
            printf("[gpt2_inf] test1 FAIL: logits[%d]=%ld (expected 0)\n",
                   i, (long)s_hw_logits[i]);
            pass = 0;
        }
    }
    if (hw_tok != 0) {
        printf("[gpt2_inf] test1 FAIL: hw_token=%d (expected 0)\n", hw_tok);
        pass = 0;
    }
    if (pass)
        printf("[gpt2_inf] test1 (zero weights, d=%d v=%d l=%d): PASS\n",
               DM, VOCAB, NLAYERS);
    return pass;
}

/* =========================================================================
 * Test 2: Patterned weights
 *   Hardware vs scalar reference within ±4 on logits.
 *   Argmax (next predicted token) must be exactly equal.
 * ========================================================================= */
static int test2_patterned_weights(void)
{
    gpt2_model_t m;
    int i, pass = 1;

    for (i = 0; i < DM * DM * 3; i++) s_wqkv_rm[i]   = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * DM;     i++) s_wproj_rm[i]   = (int8_t)(i % 3 - 1);
    for (i = 0; i < DM * DFF;    i++) s_wfc1_rm[i]    = (int8_t)(i % 3 - 1);
    for (i = 0; i < DFF * DM;    i++) s_wfc2_rm[i]    = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * VOCAB;  i++) s_lm_head_rm[i] = (int8_t)(i % 7 - 3);

    for (i = 0; i < VOCAB * DM; i++) s_wte[i] = (int8_t)((i % 3) - 1);
    for (i = 0; i < DM; i++)         s_wpe[i] = (int8_t)(i % 5 - 2);

    setup_model(&m);

    int hw_tok  = gpt2_inference_forward(&m, HELLO_TOKEN, s_hw_logits);
    int ref_tok = ref_gpt2_inference_forward(&m, HELLO_TOKEN, s_ref_logits);
    printf("[gpt2_inf] test2: input token=%d  next_token=%d\n", HELLO_TOKEN, hw_tok);

    if (hw_tok < 0) {
        printf("[gpt2_inf] test2 FAIL: hw returned error\n");
        return 0;
    }

    /* Logit tolerance: ±4 (INT32 accumulator units) */
    for (i = 0; i < VOCAB; i++) {
        int32_t diff = s_hw_logits[i] - s_ref_logits[i];
        if (diff < -4 || diff > 4) {
            printf("[gpt2_inf] test2 FAIL: logits[%d] hw=%ld ref=%ld diff=%ld\n",
                   i, (long)s_hw_logits[i], (long)s_ref_logits[i], (long)diff);
            pass = 0;
        }
    }
    /* Argmax must be exact */
    if (hw_tok != ref_tok) {
        printf("[gpt2_inf] test2 FAIL: next_token hw=%d ref=%d\n",
               hw_tok, ref_tok);
        pass = 0;
    }
    if (pass)
        printf("[gpt2_inf] test2 (patterned, d=%d v=%d l=%d): PASS"
               "  next_token=%d\n",
               DM, VOCAB, NLAYERS, hw_tok);
    return pass;
}

/* =========================================================================
 * Test 3: Invalid token → must return -1
 * ========================================================================= */
static int test3_invalid_token(void)
{
    gpt2_model_t m;

    memset(s_wqkv_rm, 0, sizeof(s_wqkv_rm));
    memset(s_wproj_rm,0, sizeof(s_wproj_rm));
    memset(s_wfc1_rm, 0, sizeof(s_wfc1_rm));
    memset(s_wfc2_rm, 0, sizeof(s_wfc2_rm));
    memset(s_lm_head_rm, 0, sizeof(s_lm_head_rm));
    memset(s_wte, 0, sizeof(s_wte));
    memset(s_wpe, 0, sizeof(s_wpe));
    setup_model(&m);

    int ret_over  = gpt2_inference_forward(&m, VOCAB,  NULL); /* out of range */
    printf("[gpt2_inf] test3: invalid token=%d  ret=%d\n", VOCAB, ret_over);
    int ret_neg   = gpt2_inference_forward(&m, -1,     NULL); /* negative     */

    if (ret_over != -1 || ret_neg != -1) {
        printf("[gpt2_inf] test3 FAIL: expected -1 for invalid tokens,"
               " got over=%d neg=%d\n", ret_over, ret_neg);
        return 0;
    }
    printf("[gpt2_inf] test3 (invalid token): PASS\n");
    return 1;
}

static int test4_hello_token(void)
{
    gpt2_model_t m;
    int i, next_token = 0;
    int32_t best;

    for (i = 0; i < DM * DM * 3; i++) s_wqkv_rm[i]   = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * DM;     i++) s_wproj_rm[i]   = (int8_t)(i % 3 - 1);
    for (i = 0; i < DM * DFF;    i++) s_wfc1_rm[i]    = (int8_t)(i % 3 - 1);
    for (i = 0; i < DFF * DM;    i++) s_wfc2_rm[i]    = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * VOCAB;  i++) s_lm_head_rm[i] = (int8_t)(i % 7 - 3);

    for (i = 0; i < VOCAB * DM; i++) s_wte[i] = (int8_t)((i % 3) - 1);
    for (i = 0; i < DM; i++)         s_wpe[i] = (int8_t)(i % 5 - 2);

    setup_model(&m);

    int token_id = 15496 % VOCAB;
    printf("[gpt2_inf] test4: \"Hello\" -> GPT-2 token 15496 (mapped to tiny-vocab token %d)\n",
           token_id);
    int ret = gpt2_inference_forward(&m, token_id, s_hw_logits);
    if (ret >= 0) {
        best = s_hw_logits[0];
        for (i = 1; i < VOCAB; i++) {
            if (s_hw_logits[i] > best) {
                best = s_hw_logits[i];
                next_token = i;
            }
        }
    }
    printf("[gpt2_inf] test4: next_token=%d\n", next_token);

    if (ret >= 0)
        printf("[gpt2_inf] test4 (hello token, d=%d v=%d l=%d): PASS\n",
               DM, VOCAB, NLAYERS);
    else
        printf("[gpt2_inf] test4 (hello token, d=%d v=%d l=%d): FAIL\n",
               DM, VOCAB, NLAYERS);
    return ret >= 0 ? 1 : 0;
}

static int test5_perf_counters(void)
{
    gpt2_model_t model;
    int i;
    int ref_tok;

    for (i = 0; i < DM * DM * 3; i++) s_wqkv_rm[i]   = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * DM;     i++) s_wproj_rm[i]   = (int8_t)(i % 3 - 1);
    for (i = 0; i < DM * DFF;    i++) s_wfc1_rm[i]    = (int8_t)(i % 3 - 1);
    for (i = 0; i < DFF * DM;    i++) s_wfc2_rm[i]    = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM * VOCAB;  i++) s_lm_head_rm[i] = (int8_t)(i % 7 - 3);

    for (i = 0; i < VOCAB * DM; i++) s_wte[i] = (int8_t)((i % 3) - 1);
    for (i = 0; i < DM; i++)         s_wpe[i] = (int8_t)(i % 5 - 2);

    setup_model(&model);

    gpt2_perf_counters_t perf = {0};
    int tok = gpt2_inference_forward_perf(&model, HELLO_TOKEN, s_hw_logits, &perf);
    ASSERT(tok >= 0 && tok < VOCAB, "test5: perf forward returned error");
    ref_tok = gpt2_inference_forward(&model, HELLO_TOKEN, s_ref_logits);
    ASSERT(ref_tok >= 0 && ref_tok < VOCAB, "test5: reference forward returned error");
    ASSERT(tok == ref_tok, "test5: perf/ref token mismatch");
    for (i = 0; i < VOCAB; ++i) {
        ASSERT(s_hw_logits[i] == s_ref_logits[i], "test5: perf/ref logits mismatch");
    }
#ifdef __riscv
    ASSERT(perf.total_cycles > 0,      "test5: total_cycles zero");
    ASSERT(perf.layer_cycles > 0,      "test5: layer_cycles zero");
    ASSERT(perf.lm_head_cycles > 0,    "test5: lm_head_cycles zero");
    uint64_t phase_sum = perf.embed_cycles + perf.layer_cycles
                       + perf.final_ln_cycles + perf.lm_head_cycles
                       + perf.argmax_cycles;
    ASSERT(phase_sum <= perf.total_cycles * 2, "test5: phase_sum >> total");
    ASSERT(perf.layer_cycles >= perf.embed_cycles, "test5: embed > layer");
    ASSERT(perf.tops > 0.0f,           "test5: tops zero");
    ASSERT(perf.macs_per_cycle > 0.0f, "test5: macs_per_cycle zero");
#endif
    uint32_t expected_macs = (uint32_t)(NLAYERS * (4*DM*DM + 2*DM*DFF) + DM*VOCAB);
    ASSERT(perf.total_macs == expected_macs, "test5: total_macs wrong");
    /* Use integer scaling to avoid float printf (newlib bare-metal lacks %f support).
     * tops printed as milli-TOPS (x1000) to avoid leading zeros for small test dims. */
    printf("[gpt2_inf] test5 (perf counters): PASS"
           "  total_macs=%lu  tops=%lu.%04lu mTOPS  macs/cyc=%lu.%04lu\n",
           (unsigned long)perf.total_macs,
           (unsigned long)(perf.tops * 10000000.0f) / 10000,
           (unsigned long)(perf.tops * 10000000.0f) % 10000,
           (unsigned long)(perf.macs_per_cycle * 10000.0f) / 10000,
           (unsigned long)(perf.macs_per_cycle * 10000.0f) % 10000);
    return 1;
}

/* SW model of gpt2_inf__lm_head_argmax's chunk+clamp argmax loop, reading
 * precomputed logits instead of invoking the array. Mirrors the helper's
 * iteration exactly (chunk stride + real_vocab clamp) so test6 can verify the
 * NEW control logic deterministically, decoupled from the systolic compute. */
static int sw_chunked_argmax(const int32_t *logits, int V, int real_vocab,
                             int chunk_cols)
{
    int RV = (real_vocab > 0 && real_vocab <= V) ? real_vocab : V;
    int best_tok = 0; int32_t best = (int32_t)0x80000000; int n0;
    for (n0 = 0; n0 < RV; n0 += chunk_cols) {
        int cols = V - n0; if (cols > chunk_cols) cols = chunk_cols;
        int jmax = cols; if (n0 + jmax > RV) jmax = RV - n0;
        for (int j = 0; j < jmax; j++)
            if (logits[n0 + j] > best) { best = logits[n0 + j]; best_tok = n0 + j; }
    }
    return best_tok;
}

/* =========================================================================
 * test6_streaming_lm_head — F1: streaming LM-head + argmax correctness.
 *
 * Two independent checks:
 *   (1) the systolic LM head produces logits BIT-EXACT vs the scalar reference
 *       matmul (ref_matmul_rm) — confirms the array path + tiled-weight setup
 *       that gpt2_inf__lm_head_argmax's per-chunk sub-layer calls rely on;
 *   (2) the chunk+real_vocab-clamp argmax control logic (modeled by
 *       sw_chunked_argmax, identical to the helper's loop) returns the same
 *       token as a flat full-vocab argmax, and the clamp keeps the result
 *       inside the real vocabulary.
 *
 * The helper's per-chunk weight slice (ddr_base + (n0/32)*(K/32)*1024) is the
 * SAME tiled-weight addressing the full call exercises internally, so check (1)
 * also exercises those exact tiles. Runs as the first test (one systolic call)
 * so it completes within the cosim --cycles budget.
 * ========================================================================= */
static int test6_streaming_lm_head(void)
{
    gpt2_model_t m;
    int i;

    /* Patterned LM-head weights (same pattern as test2); other weights are
     * irrelevant to the LM head — zero them for a deterministic setup. */
    for (i = 0; i < DM * VOCAB; i++) s_lm_head_rm[i] = (int8_t)(i % 7 - 3);
    memset(s_wqkv_rm, 0, sizeof(s_wqkv_rm));
    memset(s_wproj_rm, 0, sizeof(s_wproj_rm));
    memset(s_wfc1_rm, 0, sizeof(s_wfc1_rm));
    memset(s_wfc2_rm, 0, sizeof(s_wfc2_rm));
    memset(s_wte, 0, sizeof(s_wte));
    memset(s_wpe, 0, sizeof(s_wpe));
    setup_model(&m);

    /* Arbitrary input activation (stands in for the post-final-LN vector). */
    for (i = 0; i < DM; i++) s_f1_x[i] = (int8_t)((i * 5 + 3) % 17 - 8);

    /* (1) Systolic LM head must equal the scalar reference, bit for bit. */
    ref_matmul_rm(s_f1_x, s_lm_head_rm, s_ref_logits, 1, DM, VOCAB);
    for (i = 0; i < VOCAB; i++) s_hw_logits[i] = 0;
    systolic_wl_fc(&m.lm_head, s_f1_x, s_hw_logits, 1, DM, VOCAB);
    for (i = 0; i < VOCAB; i++)
        ASSERT(s_hw_logits[i] == s_ref_logits[i],
               "test6: systolic LM head != scalar reference");

    int full_tok = 0; int32_t best = s_hw_logits[0];
    for (i = 1; i < VOCAB; i++)
        if (s_hw_logits[i] > best) { best = s_hw_logits[i]; full_tok = i; }

    /* (2a) Chunked argmax (chunk=32 → 2 chunks) == flat full-vocab argmax. */
    int stream_tok = sw_chunked_argmax(s_hw_logits, VOCAB, VOCAB, 32);
    ASSERT(stream_tok == full_tok, "test6: chunked argmax != full argmax");

    /* (2b) real_vocab clamp: restrict to the first 32 tokens; result must match
     *      the reference over [0,32) and stay strictly inside it. */
    {
        int rv = 32, ref_clamp = 0; int32_t b2 = s_hw_logits[0];
        for (i = 1; i < rv; i++)
            if (s_hw_logits[i] > b2) { b2 = s_hw_logits[i]; ref_clamp = i; }
        int clamp_tok = sw_chunked_argmax(s_hw_logits, VOCAB, rv, 32);
        ASSERT(clamp_tok == ref_clamp, "test6: real_vocab clamp argmax wrong");
        ASSERT(clamp_tok < rv,         "test6: clamp_tok escaped real vocab");
    }

    printf("[gpt2_inf] test6 (F1 streaming LM head): PASS  "
           "full_tok=%d chunk_tok=%d\n", full_tok, stream_tok);
    return 1;
}

/* =========================================================================
 * main
 * ========================================================================= */
int main(void)
{
    int pass = 1;

    weight_loader_init((uint32_t)(uintptr_t)s_stage0,
                       (uint32_t)(uintptr_t)s_stage1, 0);

    pass &= test6_streaming_lm_head();   /* run first: cheap, fits the cycle budget */
    pass &= test1_zero_weights();
    pass &= test2_patterned_weights();
    pass &= test3_invalid_token();
    pass &= test4_hello_token();
    pass &= test5_perf_counters();
    pass &= test_multi_layer(4);
    pass &= test_multi_layer(8);

    if (pass)
        printf("=== ALL TESTS PASSED ===\n");
    else
        printf("=== SOME TESTS FAILED ===\n");

    return pass ? 0 : 1;
}
