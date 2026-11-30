/*
 * gpt2_kvcache_test.c — TDD tests for KV cache Phases 1, 2, and 3.
 *
 * Phase 1 tests (C1 gate):
 *   test_cache_init       — fields set correctly, cur_len == 0
 *   test_cache_append_one — append one K/V vector, readback matches
 *   test_cache_append_full — fill to max_seq, next append returns -1
 *   test_cache_reset       — cur_len resets to 0 after reset
 *
 * Phase 2 tests (C2 gate):
 *   test_attn_len1          — softmax([·])=1.0; out ≈ V * scale_kv/s_out
 *   test_attn_len_uniform_k — all K identical → uniform softmax → out = mean V
 *   test_attn_vs_scalar_ref — n_head ∈ {1,2,4}, len ∈ {2,8,32}; ±2 INT8
 *
 * Phase 3 tests (C3 gate):
 *   test_layer_kv_4_tokens  — 4 sequential tokens through gpt2_layer_forward_kv;
 *                             compare to scalar reference; ±4 INT8 tolerance
 *
 * Run:
 *   bazel build //sw/systolic:gpt2_kvcache_test
 *   SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
 *   ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_kvcache_test.elf" \
 *               -not -path "*sandbox*" | head -1)
 *   $SIM --binary $ELF
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>   /* expf, sqrtf, fabsf — needed for C2/C3 scalar reference */

/* Compact dimensions for cosim (matches KV_CACHE_PLAN.md §8 budget).
 * KV_CACHE_MAX_SEQ bumped to 32 to support test_attn_vs_scalar_ref (len=32).
 * Storage cost: 1 layer × 32 seq × 32 d_model × 2 (K+V) = 2 KB — well within
 * the 64 KB DTCM budget. */
#define KV_CACHE_MAX_LAYERS   1
#define KV_CACHE_MAX_SEQ      32
#define KV_CACHE_MAX_D_MODEL  32

/* gpt2_layer.h buffer overrides — match Phase 3 dims (d=32, d_ff=64).
 * GPT2_MAX_D_MODEL must cover 3×32=96 for QKV scratch; use 128 as in
 * gpt2_layer_test.c. */
#define GPT2_MAX_D_MODEL  128
#define GPT2_MAX_D_FF      64

/* gpt2_kvcache.h is included transitively by gpt2_layer.h (which now
 * #includes it). We include gpt2_layer.h here for gpt2_layer_forward_kv(). */
#include "gpt2_layer.h"

static int g_fail_count = 0;

#define EXPECT(cond, name)                                                  \
    do {                                                                    \
        if (cond) {                                                         \
            printf("[PASS] %s\n", (name));                                  \
        } else {                                                            \
            printf("[FAIL] %s\n", (name));                                  \
            g_fail_count++;                                                 \
        }                                                                   \
    } while (0)

/* Caller-allocated storage — matches KV_CACHE_PLAN.md §5.1 pattern. */
static int8_t k_storage[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
static int8_t v_storage[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];

/* ---- C1: test_cache_init ------------------------------------------------ */
static void test_cache_init(void)
{
    /* Arrange — zero-init so compiler sees defined values before EXPECT reads */
    kv_cache_t c = {0};
    const int n_layers = 1;
    const int d_model  = 32;
    const int n_head   = 1;
    const int max_seq  = 8;
    const float scale  = 0.1f;

    /* Act */
    int ret = kv_cache_init(&c, k_storage, v_storage,
                            n_layers, d_model, n_head, max_seq, scale);

    /* Assert */
    EXPECT(ret == 0,          "test_cache_init: kv_cache_init returns 0");
    EXPECT(c.n_layers == 1,   "test_cache_init: n_layers set");
    EXPECT(c.d_model  == 32,  "test_cache_init: d_model set");
    EXPECT(c.n_head   == 1,   "test_cache_init: n_head set");
    EXPECT(c.max_seq  == 8,   "test_cache_init: max_seq set");
    EXPECT(c.cur_len  == 0,   "test_cache_init: cur_len == 0");
    EXPECT(c.k == k_storage,  "test_cache_init: k pointer set");
    EXPECT(c.v == v_storage,  "test_cache_init: v pointer set");
    EXPECT(c.scale_kv == scale, "test_cache_init: scale_kv set");
}

/* ---- C1: test_cache_append_one ----------------------------------------- */
static void test_cache_append_one(void)
{
    /* Arrange */
    kv_cache_t c = {0};
    kv_cache_init(&c, k_storage, v_storage, 1, 32, 1, 8, 0.1f);

    int8_t k_vec[32];
    int8_t v_vec[32];
    int i;
    for (i = 0; i < 32; i++) {
        k_vec[i] = (int8_t)(i + 1);   /* 1,2,...,32 */
        v_vec[i] = (int8_t)(-(i + 1)); /* -1,-2,...,-32 */
    }

    /* Act — layer 0, first append; n_layers==1 so cur_len increments */
    int ret = kv_cache_append(&c, 0, k_vec, v_vec);

    /* Assert */
    EXPECT(ret == 0,         "test_cache_append_one: returns 0 on success");
    EXPECT(c.cur_len == 1,   "test_cache_append_one: cur_len incremented to 1");

    /* Verify readback: k_storage[layer=0][slot=0][i] */
    int k_ok = 1, v_ok = 1;
    for (i = 0; i < 32; i++) {
        if (k_storage[0][0][i] != k_vec[i]) k_ok = 0;
        if (v_storage[0][0][i] != v_vec[i]) v_ok = 0;
    }
    EXPECT(k_ok, "test_cache_append_one: K bytes written correctly");
    EXPECT(v_ok, "test_cache_append_one: V bytes written correctly");
}

/* ---- C1: test_cache_append_full ---------------------------------------- */
static void test_cache_append_full(void)
{
    /* Arrange */
    kv_cache_t c = {0};
    kv_cache_init(&c, k_storage, v_storage, 1, 32, 1, 8, 0.1f);

    int8_t k_vec[32];
    int8_t v_vec[32];
    int i, j;

    /* Act — fill all 8 slots (n_layers==1 so each append increments cur_len) */
    int all_ok = 1;
    for (j = 0; j < 8; j++) {
        for (i = 0; i < 32; i++) {
            k_vec[i] = (int8_t)(j * 10 + i);
            v_vec[i] = (int8_t)(-(j * 10 + i));
        }
        int ret = kv_cache_append(&c, 0, k_vec, v_vec);
        if (ret != 0) all_ok = 0;
    }

    EXPECT(all_ok,          "test_cache_append_full: all 8 appends return 0");
    EXPECT(c.cur_len == 8,  "test_cache_append_full: cur_len == max_seq after filling");

    /* One more append must fail */
    int8_t dummy[32];
    for (i = 0; i < 32; i++) dummy[i] = 0;
    int overflow_ret = kv_cache_append(&c, 0, dummy, dummy);
    EXPECT(overflow_ret == -1, "test_cache_append_full: overflow append returns -1");
    EXPECT(c.cur_len == 8,     "test_cache_append_full: cur_len unchanged after overflow");
}

/* ---- C1: test_cache_reset ---------------------------------------------- */
static void test_cache_reset(void)
{
    /* Arrange — fill the cache first */
    kv_cache_t c = {0};
    kv_cache_init(&c, k_storage, v_storage, 1, 32, 1, 8, 0.1f);

    int8_t vec[32];
    int i;
    for (i = 0; i < 32; i++) vec[i] = (int8_t)i;
    int j;
    for (j = 0; j < 8; j++) {
        kv_cache_append(&c, 0, vec, vec);
    }
    EXPECT(c.cur_len == 8, "test_cache_reset: pre-condition: cur_len == 8");

    /* Act */
    kv_cache_reset(&c);

    /* Assert */
    EXPECT(c.cur_len == 0, "test_cache_reset: cur_len == 0 after reset");

    /* Post-reset: a fresh append should succeed again */
    int ret = kv_cache_append(&c, 0, vec, vec);
    EXPECT(ret == 0,       "test_cache_reset: append succeeds after reset");
    EXPECT(c.cur_len == 1, "test_cache_reset: cur_len == 1 after one post-reset append");
}

/* =========================================================================
 * C2 gate tests — scalar attention kernel
 * =========================================================================
 *
 * Inline fp32 scalar reference for test_attn_vs_scalar_ref.
 * Implements the same algorithm as gpt2__attention_kv:
 *   scores[j] = (Σ_i q[h*d_h+i] * K[j][h*d_h+i]) * s_q * scale_kv / sqrt(d_h)
 *   probs      = softmax(scores)  [max-shift stable]
 *   acc[i]     = Σ_j probs[j] * V[j][h*d_h+i] * scale_kv
 *   out[h*d_h+i] = clamp(round(acc / s_out), -128, 127)
 *
 * This reference uses float throughout (no INT8 intermediate precision loss).
 * Kept ≤60 lines per plan §6 Phase 2.
 */
static void ref_attention_kv(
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

    for (h = 0; h < n_head; h++) {
        int base = h * d_h;
        float inv_sqrt_dh = 1.0f / sqrtf((float)d_h);

        /* Compute scores */
        for (j = 0; j < cur_len; j++) {
            int32_t dot = 0;
            for (i = 0; i < d_h; i++) {
                dot += (int32_t)q_in[base + i] * (int32_t)k_cache[j][base + i];
            }
            scores[j] = (float)dot * s_q * scale_kv * inv_sqrt_dh;
        }

        /* Softmax with max-shift stability */
        float max_s = scores[0];
        for (j = 1; j < cur_len; j++) {
            if (scores[j] > max_s) max_s = scores[j];
        }
        float sum_exp = 0.0f;
        for (j = 0; j < cur_len; j++) {
            probs[j] = expf(scores[j] - max_s);
            sum_exp += probs[j];
        }
        for (j = 0; j < cur_len; j++) {
            probs[j] /= sum_exp;
        }

        /* Weighted sum of V */
        for (i = 0; i < d_h; i++) {
            float acc = 0.0f;
            for (j = 0; j < cur_len; j++) {
                acc += probs[j] * (float)v_cache[j][base + i] * scale_kv;
            }
            float q_val = acc / s_out;
            if (q_val >  127.0f) q_val =  127.0f;
            if (q_val < -128.0f) q_val = -128.0f;
            out[base + i] = (int8_t)(int)(q_val >= 0.0f ? q_val + 0.5f : q_val - 0.5f);
        }
    }
}

/* ---- C2: test_attn_len1 ------------------------------------------------- */
static void test_attn_len1(void)
{
    /* cur_len=1: softmax([score]) = 1.0, so out ≈ V[0] * scale_kv / s_out. */
    kv_cache_t c = {0};
    kv_cache_init(&c, k_storage, v_storage, 1, 32, 1, 32, 0.125f);

    /* Arrange: fill K/V slot 0 with known pattern */
    int8_t k_vec[32], v_vec[32];
    int i;
    for (i = 0; i < 32; i++) {
        k_vec[i] = (int8_t)(i);      /* 0..31 */
        v_vec[i] = (int8_t)(i * 2);  /* 0,2,4..62 */
    }
    kv_cache_append(&c, 0, k_vec, v_vec);
    /* cur_len is now 1 */

    /* Q: all 1s */
    int8_t q_in[32];
    for (i = 0; i < 32; i++) q_in[i] = 1;

    float s_q  = 0.125f;
    float s_out = 0.125f;

    int8_t hw_out[32];
    for (i = 0; i < 32; i++) hw_out[i] = 0;
    gpt2__attention_kv(&c, 0, q_in, hw_out, s_q, s_out);

    /* Reference: out[i] = clamp(round(V[0][i] * scale_kv / s_out), -128, 127) */
    int ok = 1;
    for (i = 0; i < 32; i++) {
        float expected_f = (float)v_vec[i] * c.scale_kv / s_out;
        if (expected_f >  127.0f) expected_f =  127.0f;
        if (expected_f < -128.0f) expected_f = -128.0f;
        int8_t expected = (int8_t)(int)(expected_f >= 0.0f
                                        ? expected_f + 0.5f
                                        : expected_f - 0.5f);
        int diff = (int)hw_out[i] - (int)expected;
        if (diff < -2 || diff > 2) {
            printf("  [DBG] len1 i=%d hw=%d ref=%d\n", i, (int)hw_out[i], (int)expected);
            ok = 0;
        }
    }
    EXPECT(ok, "test_attn_len1: out within ±2 of V*scale_kv/s_out");
}

/* ---- C2: test_attn_len_uniform_k ---------------------------------------- */
static void test_attn_len_uniform_k(void)
{
    /* All K rows identical → uniform softmax → out = mean(V) * scale_kv / s_out */
    kv_cache_t c = {0};
    kv_cache_init(&c, k_storage, v_storage, 1, 32, 1, 32, 0.125f);

    const int cur_len = 4;
    int8_t k_same[32], v_rows[4][32];
    int i, j;
    for (i = 0; i < 32; i++) k_same[i] = (int8_t)(i & 0x0F);  /* 0..15 repeating */

    /* V rows: row j fills with value j+1 */
    for (j = 0; j < cur_len; j++) {
        for (i = 0; i < 32; i++) v_rows[j][i] = (int8_t)(j + 1);
        kv_cache_append(&c, 0, k_same, v_rows[j]);
    }
    /* cur_len == 4 */

    int8_t q_in[32];
    for (i = 0; i < 32; i++) q_in[i] = 1;

    float s_q  = 0.125f;
    float s_out = 0.125f;

    int8_t hw_out[32];
    for (i = 0; i < 32; i++) hw_out[i] = 0;
    gpt2__attention_kv(&c, 0, q_in, hw_out, s_q, s_out);

    /* Reference: mean(V) per position = (1+2+3+4)/4 = 2.5 for every element.
     * out[i] = clamp(round(2.5 * scale_kv / s_out), -128, 127)
     *        = clamp(round(2.5 * 1.0), ...) = 3  (since scale_kv == s_out) */
    float mean_v = 2.5f;
    float expected_f = mean_v * c.scale_kv / s_out;
    int8_t expected = (int8_t)(int)(expected_f >= 0.0f
                                    ? expected_f + 0.5f
                                    : expected_f - 0.5f);
    int ok = 1;
    for (i = 0; i < 32; i++) {
        int diff = (int)hw_out[i] - (int)expected;
        if (diff < -2 || diff > 2) {
            printf("  [DBG] uniform_k i=%d hw=%d ref=%d\n", i, (int)hw_out[i], (int)expected);
            ok = 0;
        }
    }
    EXPECT(ok, "test_attn_len_uniform_k: uniform K → mean(V) output within ±2");
}

/* ---- C2: test_attn_vs_scalar_ref ---------------------------------------- */
static void test_attn_vs_scalar_ref(void)
{
    /* Sweep n_head ∈ {1,2,4} × cur_len ∈ {2,8,32}.
     * For each (n_head, cur_len) combo: populate Q, K_cache, V_cache with a
     * deterministic pattern, run gpt2__attention_kv, run ref_attention_kv,
     * assert per-byte abs diff ≤ 2.
     *
     * Pattern: K[j][i] = (int8_t)((j*7 + i*3 + 1) & 0x3F) - 32
     *          V[j][i] = (int8_t)((j*5 + i*2 + 2) & 0x3F) - 32
     *          Q[i]    = (int8_t)((i*4 + 1) & 0x3F) - 32
     * All values fit in int8; avoids extreme saturation.
     */
    const int n_heads[3] = {1, 2, 4};
    const int lens[3]    = {2, 8, 32};
    const int d_model    = 32;
    const float s_q      = 0.125f;
    const float s_kv     = 0.125f;
    const float s_out    = 0.125f;

    int pass_all = 1;
    int nh_idx, len_idx;

    /* Scratch buffers for ref: static so they don't blow the stack */
    static int8_t ref_k_cache[KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
    static int8_t ref_v_cache[KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
    static int8_t ref_out[KV_CACHE_MAX_D_MODEL];
    static int8_t hw_out[KV_CACHE_MAX_D_MODEL];
    static int8_t q_in[KV_CACHE_MAX_D_MODEL];

    for (nh_idx = 0; nh_idx < 3; nh_idx++) {
        int n_head = n_heads[nh_idx];
        for (len_idx = 0; len_idx < 3; len_idx++) {
            int cur_len = lens[len_idx];
            int i, j;

            /* Re-init cache for each combo */
            kv_cache_t c = {0};
            kv_cache_init(&c, k_storage, v_storage, 1, d_model, n_head, 32, s_kv);

            /* Populate Q, K, V with deterministic pattern */
            for (i = 0; i < d_model; i++) {
                q_in[i] = (int8_t)(((i * 4 + 1) & 0x3F) - 32);
            }
            for (j = 0; j < cur_len; j++) {
                int8_t k_tmp[KV_CACHE_MAX_D_MODEL];
                int8_t v_tmp[KV_CACHE_MAX_D_MODEL];
                for (i = 0; i < d_model; i++) {
                    k_tmp[i] = (int8_t)(((j * 7 + i * 3 + 1) & 0x3F) - 32);
                    v_tmp[i] = (int8_t)(((j * 5 + i * 2 + 2) & 0x3F) - 32);
                    ref_k_cache[j][i] = k_tmp[i];
                    ref_v_cache[j][i] = v_tmp[i];
                }
                kv_cache_append(&c, 0, k_tmp, v_tmp);
            }

            /* Run hardware path */
            for (i = 0; i < d_model; i++) hw_out[i] = 0;
            gpt2__attention_kv(&c, 0, q_in, hw_out, s_q, s_out);

            /* Run scalar fp32 reference */
            for (i = 0; i < d_model; i++) ref_out[i] = 0;
            ref_attention_kv(n_head, d_model, cur_len,
                             q_in, ref_k_cache, ref_v_cache,
                             s_q, s_kv, s_out, ref_out);

            /* Compare — ±2 tolerance for INT8 rounding */
            int case_ok = 1;
            for (i = 0; i < d_model; i++) {
                int diff = (int)hw_out[i] - (int)ref_out[i];
                if (diff < -2 || diff > 2) {
                    printf("  [DBG] nhead=%d len=%d i=%d hw=%d ref=%d\n",
                           n_head, cur_len, i, (int)hw_out[i], (int)ref_out[i]);
                    case_ok = 0;
                }
            }
            if (!case_ok) pass_all = 0;
        }
    }
    EXPECT(pass_all, "test_attn_vs_scalar_ref: all 9 (n_head,len) combos within ±2");
}

/* =========================================================================
 * C3 gate tests — single-layer multi-token forward with KV cache
 * =========================================================================
 *
 * Dimensions: d_model=32, n_head=1, d_ff=64 (all multiples of SYSTOLIC_N=32).
 *
 * test_layer_kv_4_tokens:
 *   Build a gpt2_layer_t with patterned INT8 weights. Call
 *   gpt2_layer_forward_kv() 4 times with different input vectors, comparing
 *   each token's output to a scalar (pure fp32, no systolic) reference
 *   that runs the same pipeline. Tolerance: ±4 INT8 per byte (plan §2 C3).
 */

#define C3_DM   32   /* d_model */
#define C3_NH    1   /* n_head  */
#define C3_DFF  64   /* d_ff    */

/* Weight storage (row-major and tiled) for the 4 matrices. */
static int8_t c3_wqkv_rm [C3_DM * (C3_DM * 3)];
static int8_t c3_wqkv_t  [C3_DM * (C3_DM * 3)];
static int8_t c3_wproj_rm [C3_DM * C3_DM];
static int8_t c3_wproj_t  [C3_DM * C3_DM];
static int8_t c3_wfc1_rm  [C3_DM * C3_DFF];
static int8_t c3_wfc1_t   [C3_DM * C3_DFF];
static int8_t c3_wfc2_rm  [C3_DFF * C3_DM];
static int8_t c3_wfc2_t   [C3_DFF * C3_DM];

/* LayerNorm parameters (gamma=1.0→256, beta=0). */
static int16_t c3_ln1_g[C3_DM], c3_ln1_b[C3_DM];
static int16_t c3_ln2_g[C3_DM], c3_ln2_b[C3_DM];

/* weight_loader staging (matches gpt2_layer_test.c pattern). */
static int8_t c3_stage0[1024] __attribute__((aligned(32)));
static int8_t c3_stage1[1024] __attribute__((aligned(32)));

/* KV storage: 1 layer × 32 slots × 32 d_model (shared arrays with C1/C2
 * tests above — safe because each test re-inits the cache before use). */

/* ---- Scalar reference helpers (fp32, no systolic) ---------------------- */

static void c3_matmul_rm(const int8_t *A, const int8_t *B,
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
 * ref_layer_forward_kv — scalar reference for gpt2_layer_forward_kv().
 *
 * 12-step pipeline identical to gpt2_layer_forward_kv() but uses scalar
 * matmul instead of the systolic array. Attention uses ref_attention_kv()
 * with the provided scalar KV cache arrays (ref_k, ref_v), which are
 * updated inside this function (caller provides cur_len as the slot to write).
 *
 * ≤80 lines per plan §6 Phase 3.
 */
static void ref_layer_forward_kv(
    int D, int DF,
    float s_in, float s_act, float s_qkv, float s_proj, float s_fc1, float s_fc2,
    const int16_t *ln1_g, const int16_t *ln1_b,
    const int16_t *ln2_g, const int16_t *ln2_b,
    const int8_t *wqkv_rm, const int8_t *wproj_rm,
    const int8_t *wfc1_rm, const int8_t *wfc2_rm,
    int n_head, float scale_kv,
    int8_t ref_k[][KV_CACHE_MAX_D_MODEL],
    int8_t ref_v[][KV_CACHE_MAX_D_MODEL],
    int cur_len,           /* slot to write K/V; after write, cur_len+1 for attn */
    const int8_t *input, int8_t *output)
{
    static int8_t  r_ln1    [GPT2_MAX_D_MODEL];
    static int32_t r_qkv_i32[GPT2_MAX_D_MODEL * 3];
    static int8_t  r_qkv_i8 [GPT2_MAX_D_MODEL * 3];
    static int8_t  r_v_buf  [GPT2_MAX_D_MODEL];
    static int32_t r_proj_i32[GPT2_MAX_D_MODEL];
    static int8_t  r_proj_i8 [GPT2_MAX_D_MODEL];
    static int8_t  r_res1   [GPT2_MAX_D_MODEL];
    static int8_t  r_ln2    [GPT2_MAX_D_MODEL];
    static int32_t r_fc1_i32[GPT2_MAX_D_FF];
    static int8_t  r_fc1_i8 [GPT2_MAX_D_FF];
    static int32_t r_fc2_i32[GPT2_MAX_D_MODEL];
    int i;

    /* Step 1: LayerNorm1 */
    gpt2__layer_norm(input, r_ln1, 1, D, ln1_g, ln1_b, s_in, s_act);

    /* Step 2: QKV projection */
    c3_matmul_rm(r_ln1, wqkv_rm, r_qkv_i32, 1, D, D * 3);
    gpt2__requant(r_qkv_i32, r_qkv_i8, D * 3, s_act * s_qkv, s_act);

    /* Step 3: split Q/K/V and store K, V into scalar cache */
    const int8_t *rq = r_qkv_i8 + 0 * D;
    const int8_t *rk = r_qkv_i8 + 1 * D;
    const int8_t *rv = r_qkv_i8 + 2 * D;
    for (i = 0; i < D; i++) {
        ref_k[cur_len][i] = rk[i];
        ref_v[cur_len][i] = rv[i];
    }

    /* Steps 4–6: scalar attention over cur_len+1 tokens */
    ref_attention_kv(n_head, D, cur_len + 1, rq, ref_k, ref_v,
                     s_act, scale_kv, s_act, r_v_buf);

    /* Step 7: output projection */
    c3_matmul_rm(r_v_buf, wproj_rm, r_proj_i32, 1, D, D);
    gpt2__requant(r_proj_i32, r_proj_i8, D, s_act * s_proj, s_act);

    /* Step 8: residual add */
    gpt2__residual_add(input, r_proj_i8, r_res1, D, s_in, s_act, s_act);

    /* Step 9: LayerNorm2 */
    gpt2__layer_norm(r_res1, r_ln2, 1, D, ln2_g, ln2_b, s_act, s_act);

    /* Steps 10–11: FFN */
    c3_matmul_rm(r_ln2, wfc1_rm, r_fc1_i32, 1, D, DF);
    gpt2__requant(r_fc1_i32, r_fc1_i8, DF, s_act * s_fc1, s_act);
    gpt2__gelu(r_fc1_i8, r_fc1_i8, DF, s_act, s_act);
    c3_matmul_rm(r_fc1_i8, wfc2_rm, r_fc2_i32, 1, DF, D);
    gpt2__requant(r_fc2_i32, output, D, s_act * s_fc2, s_act);

    /* Step 12: residual add */
    gpt2__residual_add(r_res1, output, output, D, s_act, s_act, s_act);
}

/* ---- C3: test_layer_kv_4_tokens ---------------------------------------- */
static void test_layer_kv_4_tokens(void)
{
    /* --- Build weight matrices with deterministic per-(row,col) pattern --- */
    int i, j;
    for (i = 0; i < C3_DM * (C3_DM * 3); i++)
        c3_wqkv_rm[i]  = (int8_t)(((i * 3 + 7) % 11) - 5);
    for (i = 0; i < C3_DM * C3_DM; i++)
        c3_wproj_rm[i] = (int8_t)(((i * 5 + 3) %  7) - 3);
    for (i = 0; i < C3_DM * C3_DFF; i++)
        c3_wfc1_rm[i]  = (int8_t)(((i * 2 + 1) %  9) - 4);
    for (i = 0; i < C3_DFF * C3_DM; i++)
        c3_wfc2_rm[i]  = (int8_t)(((i * 4 + 2) % 13) - 6);

    /* Pre-tile all matrices */
    wl_pack_tiled(c3_wqkv_rm,  c3_wqkv_t,  C3_DM, C3_DM * 3);
    wl_pack_tiled(c3_wproj_rm, c3_wproj_t, C3_DM, C3_DM);
    wl_pack_tiled(c3_wfc1_rm,  c3_wfc1_t,  C3_DM, C3_DFF);
    wl_pack_tiled(c3_wfc2_rm,  c3_wfc2_t,  C3_DFF, C3_DM);

    /* LayerNorm: gamma=1.0 (256 in Q8.8), beta=0 */
    for (i = 0; i < C3_DM; i++) {
        c3_ln1_g[i] = 256; c3_ln1_b[i] = 0;
        c3_ln2_g[i] = 256; c3_ln2_b[i] = 0;
    }

    /* Build gpt2_layer_t */
    gpt2_layer_t lay;
    lay.w_qkv.data  = c3_wqkv_t;
    lay.w_qkv.rows  = C3_DM; lay.w_qkv.cols  = C3_DM * 3;
    lay.w_qkv.scale = 1.0f / 127.0f; lay.w_qkv.zero_point = 0;

    lay.w_proj.data  = c3_wproj_t;
    lay.w_proj.rows  = C3_DM; lay.w_proj.cols  = C3_DM;
    lay.w_proj.scale = 1.0f / 127.0f; lay.w_proj.zero_point = 0;

    lay.w_fc1.data  = c3_wfc1_t;
    lay.w_fc1.rows  = C3_DM; lay.w_fc1.cols  = C3_DFF;
    lay.w_fc1.scale = 1.0f / 127.0f; lay.w_fc1.zero_point = 0;

    lay.w_fc2.data  = c3_wfc2_t;
    lay.w_fc2.rows  = C3_DFF; lay.w_fc2.cols  = C3_DM;
    lay.w_fc2.scale = 1.0f / 127.0f; lay.w_fc2.zero_point = 0;

    lay.ln1_gamma = c3_ln1_g; lay.ln1_beta = c3_ln1_b;
    lay.ln2_gamma = c3_ln2_g; lay.ln2_beta = c3_ln2_b;

    lay.d_model     = C3_DM;
    lay.n_head      = C3_NH;
    lay.d_ff        = C3_DFF;
    lay.scale_input = 1.0f / 127.0f;
    lay.scale_act   = 1.0f / 127.0f;

    /* --- Init hardware KV cache --- */
    kv_cache_t cache;
    kv_cache_init(&cache, k_storage, v_storage, 1, C3_DM, C3_NH, 8, 1.0f / 127.0f);

    /* --- Init parallel scalar KV cache (for reference) --- */
    static int8_t ref_k[KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
    static int8_t ref_v[KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];

    /* Input vectors for 4 tokens (simple deterministic patterns) */
    static int8_t inputs[4][C3_DM];
    for (j = 0; j < 4; j++)
        for (i = 0; i < C3_DM; i++)
            inputs[j][i] = (int8_t)(((j * 13 + i * 3 + 1) & 0x3F) - 32);

    static int8_t hw_out [C3_DM];
    static int8_t ref_out[C3_DM];

    float s_act  = lay.scale_act;
    float s_qkv  = lay.w_qkv.scale;
    float s_proj = lay.w_proj.scale;
    float s_fc1  = lay.w_fc1.scale;
    float s_fc2  = lay.w_fc2.scale;

    int all_pass = 1;

    for (j = 0; j < 4; j++) {
        const int8_t *in = inputs[j];

        /* Hardware path */
        int ret = gpt2_layer_forward_kv(&lay, &cache, 0, in, hw_out);
        if (ret != 0) {
            printf("  [DBG] C3 token %d: gpt2_layer_forward_kv returned %d\n",
                   j, ret);
            all_pass = 0;
            continue;
        }

        /* Scalar reference — cur_len is j (before this token's K/V appended) */
        ref_layer_forward_kv(
            C3_DM, C3_DFF,
            lay.scale_input, s_act, s_qkv, s_proj, s_fc1, s_fc2,
            c3_ln1_g, c3_ln1_b, c3_ln2_g, c3_ln2_b,
            c3_wqkv_rm, c3_wproj_rm, c3_wfc1_rm, c3_wfc2_rm,
            C3_NH, cache.scale_kv,
            ref_k, ref_v, j,
            in, ref_out);

        /* Compare hw vs ref, ±4 tolerance */
        int tok_pass = 1;
        for (i = 0; i < C3_DM; i++) {
            int diff = (int)hw_out[i] - (int)ref_out[i];
            if (diff < -4 || diff > 4) {
                printf("  [DBG] C3 token=%d i=%d hw=%d ref=%d diff=%d\n",
                       j, i, (int)hw_out[i], (int)ref_out[i], diff);
                tok_pass = 0;
            }
        }
        if (!tok_pass) all_pass = 0;
    }

    /* After 4 tokens, cache must have cur_len == 4 */
    if (cache.cur_len != 4) {
        printf("  [DBG] C3: cache.cur_len=%d, expected 4\n", cache.cur_len);
        all_pass = 0;
    }

    EXPECT(all_pass,
           "test_layer_kv_4_tokens: 4-token KV-layer hw vs scalar ref within ±4");
}

int main(void)
{
    /* Initialise weight_loader staging buffers (required by gpt2_layer_forward_kv
     * which calls systolic_wl_fc internally). use_dma=0 for cosim. */
    weight_loader_init((uint32_t)(uintptr_t)c3_stage0,
                       (uint32_t)(uintptr_t)c3_stage1, 0);

    printf("=== gpt2_kvcache_test ===\n");
    printf("Phases: 1+2+3 (C1 + C2 + C3 gates)\n");
    printf("\n");

    /* C1 gate — cache primitives */
    test_cache_init();
    test_cache_append_one();
    test_cache_append_full();
    test_cache_reset();

    printf("\n--- C2 gate: scalar attention kernel ---\n");

    /* C2 gate — attention kernel */
    test_attn_len1();
    test_attn_len_uniform_k();
    test_attn_vs_scalar_ref();

    printf("\n--- C3 gate: single-layer multi-token forward ---\n");

    /* C3 gate — layer with KV cache path */
    test_layer_kv_4_tokens();

    printf("\n=== %d failure(s) ===\n", g_fail_count);
    return g_fail_count == 0 ? 0 : 1;
}
