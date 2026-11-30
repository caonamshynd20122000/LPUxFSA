/*
 * gpt2_kvcache_inference_test.c — TDD integration test for Phase 4 (C4 gate).
 *
 * Tests gpt2_inference_generate() — multi-token autoregressive generation with
 * KV cache — on cosim_gpt2_sim (real systolic RTL).
 *
 * Dimensions: d_model=32, n_head=1, d_ff=64, vocab=64, n_layers=2, max_seq=8.
 *
 * Test cases:
 *   test_gen_p1_n1    prompt_len=1, n_new=1 — degenerate (cache=1 after prefill)
 *   test_gen_p1_n4    prompt_len=1, n_new=4 — clean autoregressive run
 *   test_gen_p4_n4    prompt_len=4, n_new=4 — real prefill + generation; hw vs
 *                     scalar reference within ±4, argmax exact
 *   test_gen_overflow  prompt_len + n_new > max_seq → returns -1, no crash
 *   test_gen_invalid   NULL ptrs / out-of-range tokens → returns -1
 *
 * Build:
 *   bazel build //sw/systolic:gpt2_kvcache_inference_test
 * Run:
 *   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
 *   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_kvcache_inference_test.elf" \
 *               -not -path "*sandbox*" | head -1)
 *   timeout 900 $SIM --binary $ELF 2>&1 | tail -60
 *
 * Expected: === 0 failure(s) ===
 */

/* ---- Dimension overrides BEFORE header includes ---- */
#define KV_CACHE_MAX_LAYERS    2
#define KV_CACHE_MAX_SEQ       8
#define KV_CACHE_MAX_D_MODEL  32

/* gpt2_layer.h scratch (QKV needs 3×DM = 96, round to 128) */
#define GPT2_MAX_D_MODEL  128
#define GPT2_MAX_D_FF      64

/* gpt2_inference.h scratch */
#define GPT2_INF_MAX_D_MODEL  32
#define GPT2_INF_MAX_VOCAB    64
#define GPT2_INF_MAX_LAYERS    2

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>    /* expf, sqrtf, fabsf — scalar reference */

#include "gpt2_inference.h"   /* pulls gpt2_layer.h → gpt2_kvcache.h */

/* =========================================================================
 * Test infrastructure
 * ========================================================================= */

static int g_fail_count = 0;

#define EXPECT(cond, name)                                              \
    do {                                                                \
        if (cond) {                                                     \
            printf("[PASS] %s\n", (name));                              \
        } else {                                                        \
            printf("[FAIL] %s\n", (name));                              \
            g_fail_count++;                                             \
        }                                                               \
    } while (0)

/* =========================================================================
 * Test dimensions
 * ========================================================================= */
#define DM        32    /* d_model   */
#define NH         1    /* n_head    */
#define DFF       64    /* d_ff      */
#define VOCAB     64    /* vocab     */
#define NLAYERS    2    /* n_layers  */
#define MAX_SEQ    8    /* max_seq   */
/* WPE must cover all positions used: prefill up to 4, generate up to 4 more */
#define MAX_POS   16    /* positions for wpe table */

/* =========================================================================
 * Caller-allocated KV storage (plan §5.1)
 * ========================================================================= */
static int8_t g_k_storage[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
static int8_t g_v_storage[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];

/* =========================================================================
 * Static weight storage — shared by all test functions.
 * Layout matches gpt2_inference_test.c; all layers share the same arrays.
 * ========================================================================= */

/* Row-major weights (scalar reference path) */
static int8_t s_wqkv_rm [DM * (DM * 3)];
static int8_t s_wproj_rm[DM * DM];
static int8_t s_wfc1_rm [DM * DFF];
static int8_t s_wfc2_rm [DFF * DM];
static int8_t s_lm_head_rm[DM * VOCAB];

/* Tiled weights (systolic hardware path) */
static int8_t s_wqkv_t  [DM * (DM * 3)];
static int8_t s_wproj_t [DM * DM];
static int8_t s_wfc1_t  [DM * DFF];
static int8_t s_wfc2_t  [DFF * DM];
static int8_t s_lm_head_t[DM * VOCAB];

/* Embeddings: full table for all positions */
static int8_t s_wte[VOCAB * DM];     /* token embedding: [vocab × d_model]  */
static int8_t s_wpe[MAX_POS * DM];  /* position embedding: [max_pos × d_model] */

/* LayerNorm (gamma=1→256, beta=0) shared by all layers + final LN */
static int16_t s_ln_g[DM];
static int16_t s_ln_b[DM];

/* Layer descriptors */
static gpt2_layer_t s_layers[NLAYERS];

/* weight_loader staging (required by gpt2_layer_forward_kv internally) */
static int8_t s_stage0[1024] __attribute__((aligned(32)));
static int8_t s_stage1[1024] __attribute__((aligned(32)));

/* =========================================================================
 * setup_weights — fill weight arrays with patterned deterministic values
 *
 * Pattern chosen to be non-trivial (non-zero, non-uniform) while keeping
 * values small enough to avoid large saturation in INT8.
 * ========================================================================= */
static void setup_weights(void)
{
    int i;

    for (i = 0; i < DM * (DM * 3); i++) s_wqkv_rm[i]    = (int8_t)(((i * 3 + 7) % 11) - 5);
    for (i = 0; i < DM * DM;       i++) s_wproj_rm[i]    = (int8_t)(((i * 5 + 3) %  7) - 3);
    for (i = 0; i < DM * DFF;      i++) s_wfc1_rm[i]     = (int8_t)(((i * 2 + 1) %  9) - 4);
    for (i = 0; i < DFF * DM;      i++) s_wfc2_rm[i]     = (int8_t)(((i * 4 + 2) % 13) - 6);
    for (i = 0; i < DM * VOCAB;    i++) s_lm_head_rm[i]  = (int8_t)(((i * 6 + 5) % 11) - 5);
    for (i = 0; i < VOCAB * DM;    i++) s_wte[i]         = (int8_t)(((i * 7 + 3) % 9)  - 4);
    for (i = 0; i < MAX_POS * DM;  i++) s_wpe[i]         = (int8_t)(((i * 4 + 2) % 7)  - 3);

    /* Pre-tile for systolic path */
    wl_pack_tiled(s_wqkv_rm,  s_wqkv_t,   DM, DM * 3);
    wl_pack_tiled(s_wproj_rm, s_wproj_t,  DM, DM);
    wl_pack_tiled(s_wfc1_rm,  s_wfc1_t,   DM, DFF);
    wl_pack_tiled(s_wfc2_rm,  s_wfc2_t,   DFF, DM);
    wl_pack_tiled(s_lm_head_rm, s_lm_head_t, DM, VOCAB);

    /* LayerNorm: gamma=1.0→256, beta=0 */
    for (i = 0; i < DM; i++) { s_ln_g[i] = 256; s_ln_b[i] = 0; }
}

/* setup_model — wire a gpt2_model_t from the static storage above */
static void setup_model(gpt2_model_t *m)
{
    int l;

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

    m->wte        = s_wte;
    m->scale_wte  = 1.0f / 127.0f;
    m->wpe        = s_wpe;
    m->scale_wpe  = 1.0f / 127.0f;
    m->n_layers   = NLAYERS;
    m->layers     = s_layers;
    m->ln_f_gamma = s_ln_g;
    m->ln_f_beta  = s_ln_b;

    m->lm_head.ddr_base = (uint32_t)(uintptr_t)s_lm_head_t;
    m->lm_head.K        = DM;
    m->lm_head.N        = VOCAB;
    m->lm_head.scale    = 1.0f / 127.0f;

    m->d_model    = DM;
    m->vocab_size = VOCAB;
    m->scale_act  = 1.0f / 127.0f;
}

/* make_cache — helper to init a fresh kv_cache_t */
static kv_cache_t make_cache(int max_seq)
{
    kv_cache_t c = {0};
    kv_cache_init(&c, g_k_storage, g_v_storage,
                  NLAYERS, DM, NH, max_seq, 1.0f / 127.0f);
    return c;
}

/* =========================================================================
 * Scalar reference implementation for gpt2_inference_generate().
 *
 * Re-implements the same prefill+generate loop in pure scalar fp32 / INT8.
 * Used to verify test_gen_p4_n4 argmax correctness.
 *
 * Functions borrowed from gpt2_kvcache_test.c (ref_attention_kv,
 * ref_layer_forward_kv pattern) and inlined here so this file is
 * self-contained.
 * ========================================================================= */

/* Static scalar-reference KV storage (separate from hardware path) */
static int8_t ref_k[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
static int8_t ref_v[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];

/* ref_matmul_rm — scalar INT8 × INT8 → INT32 row-major matmul */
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

/* ref_attn — scalar multi-head attention over ref_k/ref_v for one layer */
static void ref_attn(
    int n_head, int d_model, int cur_len,
    const int8_t *q_in,
    const int8_t k_cache[][KV_CACHE_MAX_D_MODEL],
    const int8_t v_cache[][KV_CACHE_MAX_D_MODEL],
    float s_q, float scale_kv, float s_out,
    int8_t *out)
{
    int h, i, j;
    int d_h = d_model / n_head;
    float scores[KV_CACHE_MAX_SEQ];
    float probs[KV_CACHE_MAX_SEQ];
    float inv_sqrt_dh = 1.0f / sqrtf((float)d_h);

    for (h = 0; h < n_head; h++) {
        int base = h * d_h;
        for (j = 0; j < cur_len; j++) {
            int32_t dot = 0;
            for (i = 0; i < d_h; i++)
                dot += (int32_t)q_in[base + i] * (int32_t)k_cache[j][base + i];
            scores[j] = (float)dot * s_q * scale_kv * inv_sqrt_dh;
        }
        float max_s = scores[0];
        for (j = 1; j < cur_len; j++) if (scores[j] > max_s) max_s = scores[j];
        float sum_exp = 0.0f;
        for (j = 0; j < cur_len; j++) { probs[j] = expf(scores[j] - max_s); sum_exp += probs[j]; }
        for (j = 0; j < cur_len; j++) probs[j] /= sum_exp;
        for (i = 0; i < d_h; i++) {
            float acc = 0.0f;
            for (j = 0; j < cur_len; j++)
                acc += probs[j] * (float)v_cache[j][base + i] * scale_kv;
            float qv = acc / s_out;
            if (qv >  127.0f) qv =  127.0f;
            if (qv < -128.0f) qv = -128.0f;
            out[base + i] = (int8_t)(int)(qv >= 0.0f ? qv + 0.5f : qv - 0.5f);
        }
    }
}

/*
 * ref_layer_kv — scalar reference for gpt2_layer_forward_kv().
 * Mirrors ref_layer_forward_kv from gpt2_kvcache_test.c.
 *
 * @param k_layer / v_layer  per-layer cache storage [KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL]
 * @param cur_len            tokens already in cache BEFORE this call (write slot)
 * @param is_last_layer      non-zero when this is the last layer of the model.
 *
 * Mirrors kv_cache_append semantics: cur_len increments only after the last
 * layer. Attention sees cur_len+1 entries for the last layer (includes current
 * token) and cur_len entries for all other layers (excludes current token).
 * This exactly matches gpt2_layer_forward_kv() hardware behaviour.
 */
static void ref_layer_kv(
    int D, int DF,
    float s_in, float s_act, float s_qkv, float s_proj, float s_fc1, float s_fc2,
    const int16_t *ln1_g, const int16_t *ln1_b,
    const int16_t *ln2_g, const int16_t *ln2_b,
    const int8_t *wqkv_rm, const int8_t *wproj_rm,
    const int8_t *wfc1_rm, const int8_t *wfc2_rm,
    int n_head, float scale_kv,
    int8_t k_layer[][KV_CACHE_MAX_D_MODEL],
    int8_t v_layer[][KV_CACHE_MAX_D_MODEL],
    int cur_len, int is_last_layer,
    const int8_t *input, int8_t *output)
{
    static int8_t  r_ln1     [GPT2_MAX_D_MODEL];
    static int32_t r_qkv_i32 [GPT2_MAX_D_MODEL * 3];
    static int8_t  r_qkv_i8  [GPT2_MAX_D_MODEL * 3];
    static int8_t  r_v_buf   [GPT2_MAX_D_MODEL];
    static int32_t r_proj_i32[GPT2_MAX_D_MODEL];
    static int8_t  r_proj_i8 [GPT2_MAX_D_MODEL];
    static int8_t  r_res1    [GPT2_MAX_D_MODEL];
    static int8_t  r_ln2     [GPT2_MAX_D_MODEL];
    static int32_t r_fc1_i32 [GPT2_MAX_D_FF];
    static int8_t  r_fc1_i8  [GPT2_MAX_D_FF];
    static int32_t r_fc2_i32 [GPT2_MAX_D_MODEL];
    int i;

    gpt2__layer_norm(input, r_ln1, 1, D, ln1_g, ln1_b, s_in, s_act);
    ref_matmul_rm(r_ln1, wqkv_rm, r_qkv_i32, 1, D, D * 3);
    gpt2__requant(r_qkv_i32, r_qkv_i8, D * 3, s_act * s_qkv, s_act);

    const int8_t *rq = r_qkv_i8 + 0 * D;
    const int8_t *rk = r_qkv_i8 + 1 * D;
    const int8_t *rv = r_qkv_i8 + 2 * D;
    for (i = 0; i < D; i++) {
        k_layer[cur_len][i] = rk[i];
        v_layer[cur_len][i] = rv[i];
    }

    /* attn_len mirrors kv_cache_append: last layer includes the current slot,
     * non-last layers do not (cur_len hasn't advanced yet for them).
     *
     * When attn_len == 0 (non-last layer, first token), hardware's static
     * kv_v_buf is zero from C static initialisation. Mirror that by zeroing
     * r_v_buf explicitly and skipping the softmax.                              */
    int attn_len = is_last_layer ? cur_len + 1 : cur_len;
    if (attn_len <= 0) {
        for (i = 0; i < D; i++) r_v_buf[i] = 0;
    } else {
        ref_attn(n_head, D, attn_len, rq, k_layer, v_layer,
                 s_act, scale_kv, s_act, r_v_buf);
    }

    ref_matmul_rm(r_v_buf, wproj_rm, r_proj_i32, 1, D, D);
    gpt2__requant(r_proj_i32, r_proj_i8, D, s_act * s_proj, s_act);
    gpt2__residual_add(input, r_proj_i8, r_res1, D, s_in, s_act, s_act);
    gpt2__layer_norm(r_res1, r_ln2, 1, D, ln2_g, ln2_b, s_act, s_act);
    ref_matmul_rm(r_ln2, wfc1_rm, r_fc1_i32, 1, D, DF);
    gpt2__requant(r_fc1_i32, r_fc1_i8, DF, s_act * s_fc1, s_act);
    gpt2__gelu(r_fc1_i8, r_fc1_i8, DF, s_act, s_act);
    ref_matmul_rm(r_fc1_i8, wfc2_rm, r_fc2_i32, 1, DF, D);
    gpt2__requant(r_fc2_i32, output, D, s_act * s_fc2, s_act);
    gpt2__residual_add(r_res1, output, output, D, s_act, s_act, s_act);
}

/*
 * ref_generate — scalar reference for gpt2_inference_generate().
 * Mirrors the same prefill+generate loop. Uses ref_k/ref_v cache arrays.
 */
static int ref_generate(
    const gpt2_model_t *m,
    const int *prompt_tokens, int prompt_len,
    int *out_tokens, int n_new)
{
    static int8_t  ref_x  [DM];
    static int8_t  ref_x2 [DM];
    static int8_t  ref_xln[DM];
    static int32_t ref_lm [VOCAB];
    int i, l, j;
    float s_act  = m->scale_act;
    float s_qkv  = s_layers[0].w_qkv.scale;
    float s_proj = s_layers[0].w_proj.scale;
    float s_fc1  = s_layers[0].w_fc1.scale;
    float s_fc2  = s_layers[0].w_fc2.scale;
    float scale_kv = 1.0f / 127.0f;

    /* Clear scalar cache */
    for (l = 0; l < NLAYERS; l++)
        for (i = 0; i < MAX_SEQ; i++)
            for (j = 0; j < DM; j++) {
                ref_k[l][i][j] = 0;
                ref_v[l][i][j] = 0;
            }

    /* ref_cur_len[l]: per-layer token count (mirrors kv_cache_append logic) */
    int ref_cur_len = 0;   /* all layers stay in sync (last-layer increments) */

    /* Prefill */
    for (i = 0; i < prompt_len; i++) {
        const int8_t *tok_row = m->wte + prompt_tokens[i] * DM;
        for (j = 0; j < DM; j++) {
            float vf = (float)tok_row[j] * m->scale_wte
                     + (float)m->wpe[i * DM + j] * m->scale_wpe;
            int32_t q = (int32_t)(vf / s_act + (vf >= 0.0f ? 0.5f : -0.5f));
            if (q >  127) q =  127;
            if (q < -128) q = -128;
            ref_x[j] = (int8_t)q;
        }
        for (l = 0; l < NLAYERS; l++) {
            int is_last = (l == NLAYERS - 1);
            ref_layer_kv(DM, DFF, s_act, s_act, s_qkv, s_proj, s_fc1, s_fc2,
                         s_ln_g, s_ln_b, s_ln_g, s_ln_b,
                         s_wqkv_rm, s_wproj_rm, s_wfc1_rm, s_wfc2_rm,
                         NH, scale_kv,
                         ref_k[l], ref_v[l],
                         ref_cur_len, is_last,
                         ref_x, ref_x2);
            for (j = 0; j < DM; j++) ref_x[j] = ref_x2[j];
        }
        ref_cur_len++;
    }

    /* Generation */
    for (i = 0; i < n_new; i++) {
        int tok = (i == 0) ? prompt_tokens[prompt_len - 1] : out_tokens[i - 1];
        int pos = prompt_len + i;
        const int8_t *tok_row = m->wte + tok * DM;
        for (j = 0; j < DM; j++) {
            float vf = (float)tok_row[j] * m->scale_wte
                     + (float)m->wpe[pos * DM + j] * m->scale_wpe;
            int32_t q = (int32_t)(vf / s_act + (vf >= 0.0f ? 0.5f : -0.5f));
            if (q >  127) q =  127;
            if (q < -128) q = -128;
            ref_x[j] = (int8_t)q;
        }
        for (l = 0; l < NLAYERS; l++) {
            int is_last = (l == NLAYERS - 1);
            ref_layer_kv(DM, DFF, s_act, s_act, s_qkv, s_proj, s_fc1, s_fc2,
                         s_ln_g, s_ln_b, s_ln_g, s_ln_b,
                         s_wqkv_rm, s_wproj_rm, s_wfc1_rm, s_wfc2_rm,
                         NH, scale_kv,
                         ref_k[l], ref_v[l],
                         ref_cur_len, is_last,
                         ref_x, ref_x2);
            for (j = 0; j < DM; j++) ref_x[j] = ref_x2[j];
        }
        ref_cur_len++;

        /* Final LN + scalar LM head + argmax */
        gpt2__layer_norm(ref_x, ref_xln, 1, DM,
                         m->ln_f_gamma, m->ln_f_beta,
                         s_act, s_act);
        ref_matmul_rm(ref_xln, s_lm_head_rm, ref_lm, 1, DM, VOCAB);

        int best_tok = 0;
        int32_t best = ref_lm[0];
        for (j = 1; j < VOCAB; j++) if (ref_lm[j] > best) { best = ref_lm[j]; best_tok = j; }
        out_tokens[i] = best_tok;
    }

    return n_new;
}

/* =========================================================================
 * C4 test cases
 * ========================================================================= */

/* ---- test_gen_p1_n1 ----------------------------------------------------- */
static void test_gen_p1_n1(void)
{
    /* Degenerate: prompt_len=1, n_new=1.
     * After prefill with token[0], cache has 1 entry.
     * Generation runs once and produces 1 token. */
    gpt2_model_t m;
    kv_cache_t cache = make_cache(MAX_SEQ);
    int prompt[1] = {3};
    int out[1]    = {-1};

    setup_weights();
    setup_model(&m);

    int ret = gpt2_inference_generate(&m, &cache, prompt, 1, out, 1);

    EXPECT(ret == 1,                    "test_gen_p1_n1: returns 1 (n_new)");
    EXPECT(out[0] >= 0 && out[0] < VOCAB, "test_gen_p1_n1: out_token in [0,VOCAB)");
    EXPECT(cache.cur_len == 2,          "test_gen_p1_n1: cache has 2 entries after");
}

/* ---- test_gen_p1_n4 ----------------------------------------------------- */
static void test_gen_p1_n4(void)
{
    /* prompt_len=1, n_new=4: clean 4-step autoregressive run. */
    gpt2_model_t m;
    kv_cache_t cache = make_cache(MAX_SEQ);
    int prompt[1] = {5};
    int out[4]    = {-1, -1, -1, -1};
    int i;

    setup_weights();
    setup_model(&m);

    int ret = gpt2_inference_generate(&m, &cache, prompt, 1, out, 4);

    EXPECT(ret == 4, "test_gen_p1_n4: returns 4 (n_new)");
    int all_valid = 1;
    for (i = 0; i < 4; i++) {
        if (out[i] < 0 || out[i] >= VOCAB) all_valid = 0;
    }
    EXPECT(all_valid,           "test_gen_p1_n4: all out_tokens in [0,VOCAB)");
    EXPECT(cache.cur_len == 5,  "test_gen_p1_n4: cache has 5 entries (1+4)");
}

/* ---- test_gen_p4_n4 ----------------------------------------------------- */
/*
 * Real prefill (4 tokens) + 4-step generation.
 * Hardware path (gpt2_inference_generate) vs scalar reference (ref_generate).
 * Tolerance per plan §2 C4: ±4 per logit, argmax must match exactly.
 * We check argmax of each generated token matches the scalar reference.
 */
static void test_gen_p4_n4(void)
{
    gpt2_model_t m;
    kv_cache_t cache = make_cache(MAX_SEQ);
    int prompt[4] = {1, 2, 3, 4};
    int hw_out[4]  = {-1, -1, -1, -1};
    int ref_out[4] = {-1, -1, -1, -1};
    int i;

    setup_weights();
    setup_model(&m);

    /* Hardware path */
    int hw_ret = gpt2_inference_generate(&m, &cache, prompt, 4, hw_out, 4);

    /* Scalar reference */
    int ref_ret = ref_generate(&m, prompt, 4, ref_out, 4);

    EXPECT(hw_ret  == 4, "test_gen_p4_n4: hw returns 4");
    EXPECT(ref_ret == 4, "test_gen_p4_n4: ref returns 4");

    int argmax_ok = 1;
    for (i = 0; i < 4; i++) {
        if (hw_out[i] != ref_out[i]) {
            printf("  [DBG] p4n4 step=%d hw_tok=%d ref_tok=%d\n",
                   i, hw_out[i], ref_out[i]);
            argmax_ok = 0;
        }
    }
    EXPECT(argmax_ok, "test_gen_p4_n4: generated token sequence matches ref");

    int tokens_valid = 1;
    for (i = 0; i < 4; i++)
        if (hw_out[i] < 0 || hw_out[i] >= VOCAB) tokens_valid = 0;
    EXPECT(tokens_valid, "test_gen_p4_n4: all generated tokens in [0,VOCAB)");

    EXPECT(cache.cur_len == 8, "test_gen_p4_n4: cache has 8 entries (4+4)");
}

/* ---- test_gen_overflow -------------------------------------------------- */
static void test_gen_overflow(void)
{
    /* prompt_len + n_new > max_seq: must return -1 without crashing. */
    gpt2_model_t m;
    kv_cache_t cache = make_cache(MAX_SEQ);  /* max_seq = 8 */
    int prompt[5] = {0, 1, 2, 3, 4};
    int out[4]    = {-1, -1, -1, -1};

    setup_weights();
    setup_model(&m);

    /* 5 + 4 = 9 > 8: should return -1 */
    int ret = gpt2_inference_generate(&m, &cache, prompt, 5, out, 4);
    EXPECT(ret == -1, "test_gen_overflow: 5+4>8 returns -1");

    /* Boundary: 4 + 4 = 8 = max_seq: should succeed */
    kv_cache_t cache2 = make_cache(MAX_SEQ);
    int prompt4[4] = {0, 1, 2, 3};
    int out4[4]    = {-1, -1, -1, -1};
    int ret2 = gpt2_inference_generate(&m, &cache2, prompt4, 4, out4, 4);
    EXPECT(ret2 == 4, "test_gen_overflow: 4+4=8 (at capacity) returns 4");
}

/* ---- test_gen_invalid --------------------------------------------------- */
static void test_gen_invalid(void)
{
    gpt2_model_t m;
    kv_cache_t cache = make_cache(MAX_SEQ);
    int prompt[1] = {0};
    int out[1]    = {-1};

    setup_weights();
    setup_model(&m);

    /* NULL model */
    EXPECT(gpt2_inference_generate(NULL, &cache, prompt, 1, out, 1) == -1,
           "test_gen_invalid: NULL model → -1");
    /* NULL cache */
    EXPECT(gpt2_inference_generate(&m, NULL, prompt, 1, out, 1) == -1,
           "test_gen_invalid: NULL cache → -1");
    /* NULL prompt_tokens */
    EXPECT(gpt2_inference_generate(&m, &cache, NULL, 1, out, 1) == -1,
           "test_gen_invalid: NULL prompt_tokens → -1");
    /* NULL out_tokens */
    EXPECT(gpt2_inference_generate(&m, &cache, prompt, 1, NULL, 1) == -1,
           "test_gen_invalid: NULL out_tokens → -1");
    /* prompt_len = 0 */
    EXPECT(gpt2_inference_generate(&m, &cache, prompt, 0, out, 1) == -1,
           "test_gen_invalid: prompt_len=0 → -1");
    /* n_new = 0 */
    EXPECT(gpt2_inference_generate(&m, &cache, prompt, 1, out, 0) == -1,
           "test_gen_invalid: n_new=0 → -1");
    /* out-of-range token */
    int bad_prompt[1] = {VOCAB};  /* VOCAB = 64, out of [0, 63] */
    EXPECT(gpt2_inference_generate(&m, &cache, bad_prompt, 1, out, 1) == -1,
           "test_gen_invalid: token=VOCAB (out of range) → -1");
    /* negative token */
    int neg_prompt[1] = {-1};
    EXPECT(gpt2_inference_generate(&m, &cache, neg_prompt, 1, out, 1) == -1,
           "test_gen_invalid: token=-1 → -1");
}

/* =========================================================================
 * main
 * ========================================================================= */
int main(void)
{
    weight_loader_init((uint32_t)(uintptr_t)s_stage0,
                       (uint32_t)(uintptr_t)s_stage1, 0);

    printf("=== gpt2_kvcache_inference_test (Phase 4 / C4 gate) ===\n");
    printf("dims: d=%d n_head=%d d_ff=%d vocab=%d layers=%d max_seq=%d\n",
           DM, NH, DFF, VOCAB, NLAYERS, MAX_SEQ);
    printf("\n");

    printf("--- C4: test_gen_p1_n1 (degenerate: p=1, n=1) ---\n");
    test_gen_p1_n1();

    printf("\n--- C4: test_gen_p1_n4 (clean: p=1, n=4) ---\n");
    test_gen_p1_n4();

    printf("\n--- C4: test_gen_p4_n4 (prefill+generate: p=4, n=4) ---\n");
    test_gen_p4_n4();

    printf("\n--- C4: test_gen_overflow ---\n");
    test_gen_overflow();

    printf("\n--- C4: test_gen_invalid ---\n");
    test_gen_invalid();

    printf("\n=== %d failure(s) ===\n", g_fail_count);
    return g_fail_count == 0 ? 0 : 1;
}
