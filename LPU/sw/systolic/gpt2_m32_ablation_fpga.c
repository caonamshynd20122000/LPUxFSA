/*
 * gpt2_m32_ablation_fpga.c -- M3.2 3-Pass Attention Ablation on VCU118:
 *   All 3 passes execute ALL 49 GEMMs on real FSA 32x32 INT8 hardware with
 *   dynamic per-token CPU non-linear ops, changing ONLY Attention:
 *     Pass A  : Real FSA FlashAttention d=64 (Q,K step 1.0; V adaptive scale)
 *     Pass C1 : Full CPU Float32 Attention (Q_f, K_f, V_f, expf) -> isolates GEMM INT8
 *     Pass C2 : Simulated FSA with programmable CSR ATTN_SCALE (Q,K full INT8;
 *               keeps exact 16-piece PWL exp2, P8, 2^24/L, V adaptive scale)
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef LPU_FSA
#define LPU_FSA 1
#endif
#ifndef GPT2_DYNAMIC_ACT_SCALE
#define GPT2_DYNAMIC_ACT_SCALE 1
#endif

#include "fsa_fc.h"
#include "gpt2_inference.h"
#include "gpt2_weights.h"

#define PROMPT_LEN       5
#define GEN_N_NEW        4
#define MAX_POS_F32      8  /* pos = 0..7 fits 12*8*768*4 = 288 KB exact */
#define FSA_N_LAYERS     12
#define FSA_N_HEAD       12
#define FSA_D_HEAD       64
#define FSA_D_MODEL      768
#define FSA_D_FF         3072

static const int g_prompt[PROMPT_LEN] = { 464, 3139, 286, 4881, 318 };

/* 1 MiB SRAM Map (0x20000000 .. 0x200FFFFF) -- ZERO OVERLAP */
#define SRAM_KV_K_BASE    0x20000000u /* 288 KB: K_cache INT8 (A/C2) OR Kf_cache F32 (C1) */
#define MIRROR_BASE       0x20050000u /*   4 KB: Vivado readback mirror */
#define SRAM_Q_TILE       0x20078000u /*   2 KB: Attention Q_tile (Pass A) */
#define SRAM_OT_TILE      0x2007A000u /*   8 KB: Attention O_t (Pass A) */
#define SRAM_CACHE_BASE   0x20081000u /* 220 KB: Overflow Bias Cache (~218 KB max) */
#define SRAM_KV_VT_BASE   0x200B8000u /* 288 KB: Vt_cache INT8 (A/C2) OR Vf_cache F32 (C1) */

#define DTCM_CACHE_WORDS  48000u      /* 192 KB -> ~16 KB safe margin below 256 KB */

static gpt2_layer_t g_layers[FSA_N_LAYERS];
static gpt2_model_t g_model;
static uint32_t     g_dtcm_param_cache[DTCM_CACHE_WORDS];
static float        g_k_scale[FSA_N_LAYERS];
static float        g_v_scale[FSA_N_LAYERS];

/* DTCM activation & float QKV buffers (all prefixed g_ -> zero shadowing, 4B-aligned) */
static int8_t g_x0[FSA_D_MODEL]   __attribute__((aligned(4)));
static int8_t g_x1[FSA_D_MODEL]   __attribute__((aligned(4)));
static int8_t g_ln[FSA_D_MODEL]   __attribute__((aligned(4)));
static int8_t g_q[FSA_D_MODEL]    __attribute__((aligned(4)));
static int8_t g_k[FSA_D_MODEL]    __attribute__((aligned(4)));
static int8_t g_v[FSA_D_MODEL]    __attribute__((aligned(4)));
static int8_t g_attn[FSA_D_MODEL] __attribute__((aligned(4)));
static int8_t g_proj[FSA_D_MODEL] __attribute__((aligned(4)));
static int8_t g_res1[FSA_D_MODEL] __attribute__((aligned(4)));
static int8_t g_fc1[FSA_D_FF]     __attribute__((aligned(4)));
static float  g_qf[FSA_D_MODEL];
static float  g_kf[FSA_D_MODEL];
static float  g_vf[FSA_D_MODEL];

typedef struct {
    int     best_tok;
    int32_t best_score;
    int32_t score_3139;
    int32_t score_717;
} lm_probe_t;

static inline int8_t q_i8_round(float v) {
    int32_t q = (int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    if (q >  127) q =  127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

static void *cache_copy_u32(uint32_t **dtcm_cur, uint32_t *dtcm_end,
                            uint32_t **sram_cur, const void *src, size_t nbytes) {
    if (!src || nbytes == 0) return NULL;
    size_t nwords = (nbytes + 3u) >> 2;
    uint32_t *dst;
    if ((size_t)(dtcm_end - *dtcm_cur) >= nwords) {
        dst = *dtcm_cur;
        *dtcm_cur += nwords;
    } else {
        dst = *sram_cur;
        *sram_cur += nwords;
    }
    const uint32_t *s = (const uint32_t *)src;
    for (size_t i = 0; i < nwords; i++) dst[i] = s[i];
    return (void *)dst;
}

static void gpt2_cache_params_to_dtcm(gpt2_model_t *m) {
    uint32_t *dp   = g_dtcm_param_cache;
    uint32_t *dend = g_dtcm_param_cache + DTCM_CACHE_WORDS;
    uint32_t *sp   = (uint32_t *)(uintptr_t)SRAM_CACHE_BASE;
    size_t D = (size_t)m->d_model;

    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        L->ln1_gamma = (int16_t *)cache_copy_u32(&dp, dend, &sp, L->ln1_gamma, D * sizeof(int16_t));
        L->ln1_beta  = (int16_t *)cache_copy_u32(&dp, dend, &sp, L->ln1_beta,  D * sizeof(int16_t));
        L->ln2_gamma = (int16_t *)cache_copy_u32(&dp, dend, &sp, L->ln2_gamma, D * sizeof(int16_t));
        L->ln2_beta  = (int16_t *)cache_copy_u32(&dp, dend, &sp, L->ln2_beta,  D * sizeof(int16_t));
    }
    m->ln_f_gamma = (int16_t *)cache_copy_u32(&dp, dend, &sp, m->ln_f_gamma, D * sizeof(int16_t));
    m->ln_f_beta  = (int16_t *)cache_copy_u32(&dp, dend, &sp, m->ln_f_beta,  D * sizeof(int16_t));

    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        size_t DFF = (size_t)L->d_ff;
        L->bias_qkv  = (const int32_t *)cache_copy_u32(&dp, dend, &sp, L->bias_qkv,  3u * D * sizeof(int32_t));
        L->bias_proj = (const int32_t *)cache_copy_u32(&dp, dend, &sp, L->bias_proj,      D * sizeof(int32_t));
        L->bias_fc1  = (const int32_t *)cache_copy_u32(&dp, dend, &sp, L->bias_fc1,     DFF * sizeof(int32_t));
    }
    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        L->bias_fc2  = (const int32_t *)cache_copy_u32(&dp, dend, &sp, L->bias_fc2,       D * sizeof(int32_t));
    }
}

/* =========================================================================
 * FSA GEMM Helpers (Ping-Pong Store C)
 * ========================================================================= */
static inline void tile_to_f32(uint32_t buf_addr, float *dst_f, const int32_t *bias_tile,
                               float gain, float bgain, float *maxabs_io) {
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    float ma = maxabs_io ? *maxabs_io : 0.0f;
    for (int j = 0; j < 32; j++) {
        float r = (float)(int32_t)src[j] * gain + (bias_tile ? (float)bias_tile[j] * bgain : 0.0f);
        dst_f[j] = r;
        if (maxabs_io) {
            float a = (r < 0.0f) ? -r : r;
            if (a > ma) ma = a;
        }
    }
    if (maxabs_io) *maxabs_io = ma;
}

static inline int preload_a_m1(const int8_t *in_i8, int K) {
    uint32_t k_tiles = (uint32_t)(K / FSA_N);
    fsa_fc__copy(FSA_SRAM_PTR(FSA_FC_A_SRAM), (const volatile void *)in_i8, (size_t)K);
    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, 64u, 1, FSA_FC_A_SRAM,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, (uint16_t)k_tiles,
                   fsa_sem_bits(1, 0, 0, 1, 0));
    fsa_push_fence(1, 1, 1);
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return -1;
    }
    return 0;
}

static float fsa_wl_fc_dyn(const fc_layer_t *fc, const int8_t *in_i8, int8_t *out_i8,
                           int K, int N, const int32_t *bias,
                           float sc_in, float sc_act_static) {
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles = (uint32_t)(N / FSA_N);
    const float gain  = sc_in * fc->scale;
    const float bgain = sc_act_static * fc->scale;
    float maxabs = 0.0f;

    if (preload_a_m1(in_i8, K) != 0) return 1.0f;
    const uint32_t nt_stride = k_tiles * (uint32_t)(FSA_N * FSA_N);
    fsa__opt2_launch_ntile(fc->ddr_base, k_tiles, FSA_OUT_BUF0);
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) { fsa_fc_status = FSA_FC_ERR_TIMEOUT; return 1.0f; }
        fsa_drain_cycles(32u);
        fsa__opt2_launch_ntile(fc->ddr_base + nt * nt_stride, k_tiles, FSA_OUT_BUF0 + ((nt & 1u) << 10));
        uint32_t col = (nt - 1u) << 5;
        tile_to_f32(FSA_OUT_BUF0 + (((nt - 1u) & 1u) << 10),
                    gpt2__dyn_scratch + col, bias ? (bias + col) : NULL, gain, bgain, &maxabs);
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) { fsa_fc_status = FSA_FC_ERR_TIMEOUT; return 1.0f; }
    fsa_drain_cycles(32u);
    {
        uint32_t last = n_tiles - 1u;
        uint32_t col  = last << 5;
        tile_to_f32(FSA_OUT_BUF0 + ((last & 1u) << 10),
                    gpt2__dyn_scratch + col, bias ? (bias + col) : NULL, gain, bgain, &maxabs);
    }
    float sc_out = maxabs / 127.0f;
    if (!(sc_out > 0.0f)) sc_out = 1.0f;
    float inv = 1.0f / sc_out;
    for (int i = 0; i < N; i++) out_i8[i] = q_i8_round(gpt2__dyn_scratch[i] * inv);
    return sc_out;
}

/* Unified QKV on real FSA -> full float32 g_qf[768], g_kf[768], g_vf[768] */
static void fsa_wl_fc_qkv_f32(const fc_layer_t *fc, const int8_t *in_i8,
                              int K, int D, const int32_t *bias,
                              float sc_in, float sc_act_static) {
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t d_tiles = (uint32_t)(D / FSA_N);
    const uint32_t n_tiles = 3u * d_tiles;
    const float gain  = sc_in * fc->scale;
    const float bgain = sc_act_static * fc->scale;

    if (preload_a_m1(in_i8, K) != 0) return;
    const uint32_t nt_stride = k_tiles * (uint32_t)(FSA_N * FSA_N);
    fsa__opt2_launch_ntile(fc->ddr_base, k_tiles, FSA_OUT_BUF0);
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) { fsa_fc_status = FSA_FC_ERR_TIMEOUT; return; }
        fsa_drain_cycles(32u);
        fsa__opt2_launch_ntile(fc->ddr_base + nt * nt_stride, k_tiles, FSA_OUT_BUF0 + ((nt & 1u) << 10));
        uint32_t p = nt - 1u, col = p << 5;
        uint32_t pbuf = FSA_OUT_BUF0 + ((p & 1u) << 10);
        const int32_t *bptr = bias ? (bias + col) : NULL;
        if (p < d_tiles)            tile_to_f32(pbuf, g_qf + col,                     bptr, gain, bgain, NULL);
        else if (p < 2u * d_tiles)  tile_to_f32(pbuf, g_kf + (col - (uint32_t)D),     bptr, gain, bgain, NULL);
        else                        tile_to_f32(pbuf, g_vf + (col - 2u * (uint32_t)D), bptr, gain, bgain, NULL);
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) { fsa_fc_status = FSA_FC_ERR_TIMEOUT; return; }
    fsa_drain_cycles(32u);
    {
        uint32_t p = n_tiles - 1u, col = p << 5;
        tile_to_f32(FSA_OUT_BUF0 + ((p & 1u) << 10), g_vf + (col - 2u * (uint32_t)D),
                    bias ? (bias + col) : NULL, gain, bgain, NULL);
    }
}

/* Streaming LM Head on real FSA + probes scores for token 3139 (' capital') and 717 (' first') */
static int fsa_wl_fc_argmax_probe(const fc_layer_t *layer, const int8_t *input,
                                  int K, int N, int real_vocab, lm_probe_t *pr) {
    const int RV = (real_vocab > 0 && real_vocab <= N) ? real_vocab : N;
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t active_tiles = (uint32_t)((RV + (int)FSA_N - 1) / (int)FSA_N);
    const uint32_t nt_stride = k_tiles * (uint32_t)(FSA_N * FSA_N);
    int best_tok = 0;
    int32_t best = (int32_t)0x80000000;
    int32_t s3139 = 0, s717 = 0;

    if (preload_a_m1(input, K) != 0) return -1;
    fsa__opt2_launch_ntile(layer->ddr_base, k_tiles, FSA_OUT_BUF0);
    for (uint32_t nt = 1u; nt < active_tiles; nt++) {
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) { fsa_fc_status = FSA_FC_ERR_TIMEOUT; return -1; }
        fsa_drain_cycles(32u);
        fsa__opt2_launch_ntile(layer->ddr_base + nt * nt_stride, k_tiles, FSA_OUT_BUF0 + ((nt & 1u) << 10));
        uint32_t p = nt - 1u;
        int col = (int)(p << 5);
        int jmax = (col + 32 <= RV) ? 32 : (RV - col);
        const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)(FSA_OUT_BUF0 + ((p & 1u) << 10));
        for (int j = 0; j < jmax; j++) {
            int32_t v = (int32_t)src[j];
            int tid = col + j;
            if (tid == 3139) s3139 = v;
            if (tid == 717)  s717  = v;
            if (v > best) { best = v; best_tok = tid; }
        }
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) { fsa_fc_status = FSA_FC_ERR_TIMEOUT; return -1; }
    fsa_drain_cycles(32u);
    {
        uint32_t p = active_tiles - 1u;
        int col = (int)(p << 5);
        int jmax = (col + 32 <= RV) ? 32 : (RV - col);
        const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)(FSA_OUT_BUF0 + ((p & 1u) << 10));
        for (int j = 0; j < jmax; j++) {
            int32_t v = (int32_t)src[j];
            int tid = col + j;
            if (tid == 3139) s3139 = v;
            if (tid == 717)  s717  = v;
            if (v > best) { best = v; best_tok = tid; }
        }
    }
    if (pr) {
        pr->best_tok   = best_tok;
        pr->best_score = best;
        pr->score_3139 = s3139;
        pr->score_717  = s717;
    }
    return best_tok;
}

/* =========================================================================
 * Adaptive Per-Layer Quantize Helpers for K_cache & Vt_cache
 * ========================================================================= */
static float vec_maxabs(const float *x, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) {
        float a = (x[i] < 0.0f) ? -x[i] : x[i];
        if (a > m) m = a;
    }
    return m;
}

static float quant_adaptive_v(int l, int pos, const float *vf, int8_t *v_out) {
    float ma = vec_maxabs(vf, FSA_D_MODEL);
    if (pos == 0) {
        float m = ma * 1.5f;
        if (m < 0.25f) m = 0.25f;
        g_v_scale[l] = m / 127.0f;
    } else if (ma > g_v_scale[l] * 127.0f) {
        float nsv = (ma * 1.25f) / 127.0f;
        float ratio = g_v_scale[l] / nsv;
        for (int h = 0; h < FSA_N_HEAD; h++) {
            volatile int8_t *vt = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + (uint32_t)(l * FSA_N_HEAD + h) * 2048u);
            for (int d = 0; d < FSA_D_HEAD; d++) {
                volatile int8_t *row = vt + (d << 5);
                for (int k = 0; k < pos; k++) row[k] = q_i8_round((float)row[k] * ratio);
            }
        }
        g_v_scale[l] = nsv;
    }
    float inv = 1.0f / g_v_scale[l];
    for (int i = 0; i < FSA_D_MODEL; i++) v_out[i] = q_i8_round(vf[i] * inv);
    return g_v_scale[l];
}

static float quant_adaptive_k(int l, int pos, const float *kf, int8_t *k_out) {
    float ma = vec_maxabs(kf, FSA_D_MODEL);
    if (pos == 0) {
        float m = ma * 1.5f;
        if (m < 0.25f) m = 0.25f;
        g_k_scale[l] = m / 127.0f;
    } else if (ma > g_k_scale[l] * 127.0f) {
        float nsk = (ma * 1.25f) / 127.0f;
        float ratio = g_k_scale[l] / nsk;
        for (int h = 0; h < FSA_N_HEAD; h++) {
            volatile int8_t *kc = (volatile int8_t *)(uintptr_t)(SRAM_KV_K_BASE + (uint32_t)(l * FSA_N_HEAD + h) * 2048u);
            for (int k = 0; k < pos; k++) {
                volatile int8_t *row = kc + k * FSA_D_HEAD;
                for (int d = 0; d < FSA_D_HEAD; d++) row[d] = q_i8_round((float)row[d] * ratio);
            }
        }
        g_k_scale[l] = nsk;
    }
    float inv = 1.0f / g_k_scale[l];
    for (int i = 0; i < FSA_D_MODEL; i++) k_out[i] = q_i8_round(kf[i] * inv);
    return g_k_scale[l];
}

static inline void kv_append_int8(int l, int pos, const int8_t *k_vec, const int8_t *v_vec) {
    const uint32_t *k32 = (const uint32_t *)k_vec;
    for (int h = 0; h < FSA_N_HEAD; h++) {
        uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        volatile uint32_t *kd = (volatile uint32_t *)(uintptr_t)(SRAM_KV_K_BASE + hoff + (uint32_t)pos * 64u);
        const uint32_t *ks = k32 + h * 16;
        for (int w = 0; w < 16; w++) kd[w] = ks[w];
        volatile int8_t *vd = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + hoff + (uint32_t)pos);
        const int8_t *vs = v_vec + h * FSA_D_HEAD;
        for (int d = 0; d < FSA_D_HEAD; d++) vd[d << 5] = vs[d];
    }
}

/* =========================================================================
 * Mode 0 (Pass A): Real FSA FlashAttention d=64 (Q,K step 1.0)
 * ========================================================================= */
static float attn_pass_a_fsa(int l, int pos) {
    for (int i = 0; i < FSA_D_MODEL; i++) {
        g_q[i] = q_i8_round(g_qf[i]);
        g_k[i] = q_i8_round(g_kf[i]);
    }
    float sc_v = quant_adaptive_v(l, pos, g_vf, g_v);
    kv_append_int8(l, pos, g_k, g_v);

    const uint32_t *q32 = (const uint32_t *)g_q;
    volatile uint32_t *q_dst = (volatile uint32_t *)(uintptr_t)(SRAM_Q_TILE + (uint32_t)pos * 64u);
    const volatile int32_t *ot = (const volatile int32_t *)(uintptr_t)SRAM_OT_TILE;
    for (int h = 0; h < FSA_N_HEAD; h++) {
        const uint32_t *qs = q32 + h * 16;
        for (int w = 0; w < 16; w++) q_dst[w] = qs[w];
        __asm__ volatile("fence rw, rw" ::: "memory");
        uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        int rc = fsa_attention_d64(SRAM_Q_TILE, 64u,
                                   SRAM_KV_K_BASE + hoff, 64u,
                                   SRAM_KV_VT_BASE + hoff,
                                   SRAM_OT_TILE, 1, FSA_FC_SPINS);
        if (rc != 0) { fsa_fc_status = 4; return sc_v; }
        int8_t *dst = g_attn + h * FSA_D_HEAD;
        for (int d = 0; d < FSA_D_HEAD; d++) {
            int32_t val = ot[(d << 5) + pos];
            if (val >  127) val =  127;
            if (val < -128) val = -128;
            dst[d] = (int8_t)val;
        }
    }
    return sc_v;
}

/* =========================================================================
 * Mode 1 (Pass C1): Full CPU Float32 Attention (isolates GEMM INT8 weights)
 * ========================================================================= */
static float attn_pass_c1_f32(int l, int pos) {
    float *kf_base = (float *)(uintptr_t)SRAM_KV_K_BASE  + (size_t)(l * MAX_POS_F32) * FSA_D_MODEL;
    float *vf_base = (float *)(uintptr_t)SRAM_KV_VT_BASE + (size_t)(l * MAX_POS_F32) * FSA_D_MODEL;
    float *k_dst = kf_base + (size_t)pos * FSA_D_MODEL;
    float *v_dst = vf_base + (size_t)pos * FSA_D_MODEL;
    for (int i = 0; i < FSA_D_MODEL; i++) {
        k_dst[i] = g_kf[i];
        v_dst[i] = g_vf[i];
    }

    const int k_len = pos + 1;
    float scores[MAX_POS_F32];
    float weights[MAX_POS_F32];
    float maxabs = 0.0f;

    for (int h = 0; h < FSA_N_HEAD; h++) {
        int off = h * FSA_D_HEAD;
        const float *qh = g_qf + off;
        float rmax = -1e30f;
        for (int k = 0; k < k_len; k++) {
            const float *kh = kf_base + (size_t)k * FSA_D_MODEL + off;
            float dot = 0.0f;
            for (int d = 0; d < FSA_D_HEAD; d++) dot += qh[d] * kh[d];
            dot *= 0.125f; /* 1 / sqrt(64) */
            scores[k] = dot;
            if (dot > rmax) rmax = dot;
        }
        float sum = 0.0f;
        for (int k = 0; k < k_len; k++) {
            float e = expf(scores[k] - rmax);
            weights[k] = e;
            sum += e;
        }
        float inv_sum = 1.0f / (sum > 0.0f ? sum : 1.0f);
        for (int k = 0; k < k_len; k++) weights[k] *= inv_sum;

        for (int d = 0; d < FSA_D_HEAD; d++) {
            float acc = 0.0f;
            for (int k = 0; k < k_len; k++) {
                acc += weights[k] * vf_base[(size_t)k * FSA_D_MODEL + off + d];
            }
            gpt2__dyn_scratch[off + d] = acc;
            float a = (acc < 0.0f) ? -acc : acc;
            if (a > maxabs) maxabs = a;
        }
    }
    float sc_out = maxabs / 127.0f;
    if (!(sc_out > 0.0f)) sc_out = 1.0f;
    float inv = 1.0f / sc_out;
    for (int i = 0; i < FSA_D_MODEL; i++) g_attn[i] = q_i8_round(gpt2__dyn_scratch[i] * inv);
    return sc_out;
}

/* =========================================================================
 * Mode 2 (Pass C2): Simulated FSA with Programmable CSR ATTN_SCALE
 *   - Q: full 8-bit dynamic INT8; K: adaptive per-layer INT8; V: adaptive INT8
 *   - Exact 16-piece PWL exp2 -> P8 [0..127] -> O = (P8 @ V) * (2^24/L) >> 24
 * ========================================================================= */
static inline int8_t sim_pwl_exp2_p8_x(int32_t x_q57) {
    if (x_q57 < -2048) x_q57 = -2048;
    if (x_q57 > 0)     x_q57 = 0;
    uint32_t u = (uint32_t)(x_q57 + 2048);
    uint32_t k_raw = (u >> 7) & 0x1Fu;
    uint32_t frac_raw = u & 0x7Fu;
    uint32_t k_idx = (k_raw == 16u) ? 15u : (k_raw & 0xFu);
    uint32_t frac  = (k_raw == 16u) ? 128u : frac_raw;
    static const int32_t intercepts[16] = {
        256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
        65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608
    };
    static const uint32_t slopes[16] = {
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 2, 4, 8, 16, 32, 64
    };
    int32_t pwl = intercepts[k_idx] + (int32_t)((frac * slopes[k_idx]) << 10);
    if (pwl > (1 << 24)) pwl = (1 << 24);
    if (pwl < 0)         pwl = 0;
    int32_t ps = (pwl + (1 << 16)) >> 17;
    if (ps > 127) ps = 127;
    if (ps < 0)   ps = 0;
    return (int8_t)ps;
}

static float attn_pass_c2_sim_csr(int l, int pos) {
    float q_ma = vec_maxabs(g_qf, FSA_D_MODEL);
    float sc_q = q_ma / 127.0f;
    if (!(sc_q > 0.0f)) sc_q = 1.0f;
    float inv_q = 1.0f / sc_q;
    for (int i = 0; i < FSA_D_MODEL; i++) g_q[i] = q_i8_round(g_qf[i] * inv_q);

    float sc_k = quant_adaptive_k(l, pos, g_kf, g_k);
    float sc_v = quant_adaptive_v(l, pos, g_vf, g_v);
    kv_append_int8(l, pos, g_k, g_v);

    /* Programmable CSR (mult_u16, rshift): x_q57 = (diff32 * mult) >> rshift */
    float eff_q7 = sc_q * sc_k * (1.44269504f / 8.0f) * 128.0f;
    int rshift = 0;
    while (eff_q7 > 0.0f && eff_q7 < 8192.0f && rshift < 24) {
        eff_q7 *= 2.0f;
        rshift++;
    }
    int32_t csr_mult = (int32_t)(eff_q7 + 0.5f);
    if (csr_mult > 32767) csr_mult = 32767;

    const int k_len = pos + 1;
    int32_t S[MAX_POS_F32];
    int8_t  P[MAX_POS_F32];
    for (int h = 0; h < FSA_N_HEAD; h++) {
        uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        const int8_t *K  = (const int8_t *)(uintptr_t)(SRAM_KV_K_BASE  + hoff);
        const int8_t *Vt = (const int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + hoff);
        const int8_t *qh = g_q + h * FSA_D_HEAD;
        int8_t *dst = g_attn + h * FSA_D_HEAD;

        int32_t rmax = (-2147483647 - 1);
        for (int k = 0; k < k_len; k++) {
            const int8_t *kr = K + k * FSA_D_HEAD;
            int32_t dot = 0;
            for (int d = 0; d < FSA_D_HEAD; d++) dot += (int32_t)qh[d] * (int32_t)kr[d];
            S[k] = dot;
            if (dot > rmax) rmax = dot;
        }
        int32_t L = 0;
        for (int k = 0; k < k_len; k++) {
            int64_t diff64 = (int64_t)S[k] - (int64_t)rmax;
            int64_t x64 = (diff64 * (int64_t)csr_mult) >> rshift;
            int32_t x32 = (x64 < -2048LL) ? -2048 : ((x64 > 0LL) ? 0 : (int32_t)x64);
            P[k] = sim_pwl_exp2_p8_x(x32);
            L += (int32_t)P[k];
        }
        uint32_t scale = 16777216u / ((L == 0) ? 1u : (uint32_t)L);
        for (int d = 0; d < FSA_D_HEAD; d++) {
            const int8_t *vr = Vt + (d << 5);
            int32_t acc = 0;
            for (int k = 0; k < k_len; k++) acc += (int32_t)P[k] * (int32_t)vr[k];
            int32_t o = (int32_t)(((int64_t)(int32_t)scale * (int64_t)acc) >> 24);
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            dst[d] = (int8_t)o;
        }
    }
    return sc_v;
}

/* =========================================================================
 * Single Token Step & Full 4-Token Generation Driver
 * ========================================================================= */
static int run_step(const gpt2_model_t *m, int tok_id, int pos, int mode,
                    int run_head, lm_probe_t *pr) {
    const int D = m->d_model, DF = m->layers[0].d_ff;
    float sc_cur = gpt2_inf__embed_dyn(m, tok_id, pos, g_x0);
    int8_t *cur = g_x0, *nxt = g_x1;

    for (int l = 0; l < m->n_layers; l++) {
        const gpt2_layer_t *L = &m->layers[l];
        float sc_act = L->scale_act;
        fc_layer_t fc;

        float sc_ln1 = gpt2__layer_norm_dyn(cur, g_ln, D, L->ln1_gamma, L->ln1_beta, sc_cur);

        fc.ddr_base = (uint32_t)(uintptr_t)L->w_qkv.data;
        fc.K = D; fc.N = 3 * D; fc.scale = L->w_qkv.scale;
        fsa_wl_fc_qkv_f32(&fc, g_ln, D, D, L->bias_qkv, sc_ln1, sc_act);
        if (fsa_fc_status != 0) return -1;

        float sc_attn;
        if (mode == 0)      sc_attn = attn_pass_a_fsa(l, pos);
        else if (mode == 1) sc_attn = attn_pass_c1_f32(l, pos);
        else                sc_attn = attn_pass_c2_sim_csr(l, pos);
        if (fsa_fc_status != 0) return -1;

        fc.ddr_base = (uint32_t)(uintptr_t)L->w_proj.data;
        fc.K = D; fc.N = D; fc.scale = L->w_proj.scale;
        float sc_proj = fsa_wl_fc_dyn(&fc, g_attn, g_proj, D, D, L->bias_proj, sc_attn, sc_act);
        if (fsa_fc_status != 0) return -1;

        float sc_res1 = gpt2__residual_add_dyn(cur, g_proj, g_res1, D, sc_cur, sc_proj);
        float sc_ln2  = gpt2__layer_norm_dyn(g_res1, g_ln, D, L->ln2_gamma, L->ln2_beta, sc_res1);

        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc1.data;
        fc.K = D; fc.N = DF; fc.scale = L->w_fc1.scale;
        float sc_fc1 = fsa_wl_fc_dyn(&fc, g_ln, g_fc1, D, DF, L->bias_fc1, sc_ln2, sc_act);
        if (fsa_fc_status != 0) return -1;

        float sc_gelu = gpt2__gelu_dyn(g_fc1, g_fc1, DF, sc_fc1);

        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc2.data;
        fc.K = DF; fc.N = D; fc.scale = L->w_fc2.scale;
        float sc_fc2 = fsa_wl_fc_dyn(&fc, g_fc1, nxt, DF, D, L->bias_fc2, sc_gelu, sc_act);
        if (fsa_fc_status != 0) return -1;

        sc_cur = gpt2__residual_add_dyn(g_res1, nxt, nxt, D, sc_res1, sc_fc2);
        int8_t *tmp = cur; cur = nxt; nxt = tmp;
    }

    if (!run_head) return 0;
    (void)gpt2__layer_norm_dyn(cur, nxt, D, m->ln_f_gamma, m->ln_f_beta, sc_cur);
    return fsa_wl_fc_argmax_probe(&m->lm_head, nxt, D, m->vocab_size, m->real_vocab_size, pr);
}

static int run_full_pass(const gpt2_model_t *m, int mode, int out_toks[GEN_N_NEW],
                         lm_probe_t *step1_probe, uint64_t *cyc_out) {
    volatile uint32_t *qt = (volatile uint32_t *)(uintptr_t)SRAM_Q_TILE;
    for (int i = 0; i < 512; i++) qt[i] = 0u;

    uint64_t t0 = rdcycle64();
    int tok = 0;
    for (int pos = 0; pos < PROMPT_LEN; pos++) {
        tok = run_step(m, g_prompt[pos], pos, mode, (pos == PROMPT_LEN - 1), NULL);
        if (tok < 0 || fsa_fc_status != 0) return -1;
    }
    out_toks[0] = tok;
    for (int g = 1; g < GEN_N_NEW; g++) {
        int pos = PROMPT_LEN + g - 1;
        lm_probe_t *pr = (g == 1) ? step1_probe : NULL;
        tok = run_step(m, out_toks[g - 1], pos, mode, 1, pr);
        if (tok < 0 || fsa_fc_status != 0) return -1;
        out_toks[g] = tok;
    }
    *cyc_out = rdcycle64() - t0;
    return 0;
}

static inline void wr64(volatile uint32_t *mir, uint32_t off, uint64_t v) {
    mir[off >> 2]       = (uint32_t)(v & 0xFFFFFFFFu);
    mir[(off >> 2) + 1] = (uint32_t)(v >> 32);
}

static inline void write_pass_mirror(volatile uint32_t *mir, uint32_t base_off,
                                     const int toks[GEN_N_NEW], const lm_probe_t *pr) {
    uint32_t idx = base_off >> 2;
    for (int i = 0; i < 4; i++) mir[idx + i] = (uint32_t)toks[i];
    mir[idx + 4] = (uint32_t)pr->best_tok;
    mir[idx + 5] = (uint32_t)pr->best_score;
    mir[idx + 6] = (uint32_t)pr->score_3139;
    mir[idx + 7] = (uint32_t)pr->score_717;
}

int main(void) {
    volatile uint32_t *mir = (volatile uint32_t *)(uintptr_t)MIRROR_BASE;
    mir[0] = 0x32AB0001u; /* ENTER */
    mir[1] = 0u;
    mir[3] = 0u;          /* PROGRESS */

    fsa_fc_init();
    fsa_fc_status = 0;
    if (fsa_reset_semaphores(FSA_FC_SPINS) != 0) {
        mir[2] = 99u;
        mir[1] = 0x32ABEEEEu;
        for (;;) { __asm__ volatile("wfi"); }
    }

    gpt2_model_init_from_ddr(&g_model, g_layers);
    gpt2_cache_params_to_dtcm(&g_model);

    int tok_a[GEN_N_NEW], tok_c1[GEN_N_NEW], tok_c2[GEN_N_NEW];
    lm_probe_t pr_a = {0}, pr_c1 = {0}, pr_c2 = {0};
    uint64_t cyc_a = 0, cyc_c1 = 0, cyc_c2 = 0;

    /* Pass A: Real FSA FlashAttention (Q,K step 1.0) */
    if (run_full_pass(&g_model, 0, tok_a, &pr_a, &cyc_a) != 0) goto fail;
    write_pass_mirror(mir, 0x10u, tok_a, &pr_a);
    wr64(mir, 0x70u, cyc_a);
    mir[3] = 1u;

    /* Pass C1: Full Float32 Attention on CPU */
    if (run_full_pass(&g_model, 1, tok_c1, &pr_c1, &cyc_c1) != 0) goto fail;
    write_pass_mirror(mir, 0x30u, tok_c1, &pr_c1);
    wr64(mir, 0x78u, cyc_c1);
    mir[3] = 2u;

    /* Pass C2: Simulated FSA + Programmable CSR ATTN_SCALE */
    if (run_full_pass(&g_model, 2, tok_c2, &pr_c2, &cyc_c2) != 0) goto fail;
    write_pass_mirror(mir, 0x50u, tok_c2, &pr_c2);
    wr64(mir, 0x80u, cyc_c2);
    mir[3] = 3u;

    mir[2] = (uint32_t)fsa_fc_status;
    mir[1] = 0x32AB0002u;
    for (;;) { __asm__ volatile("wfi"); }

fail:
    mir[2] = (uint32_t)(fsa_fc_status ? fsa_fc_status : 98);
    mir[1] = 0x32ABEEEEu;
    for (;;) { __asm__ volatile("wfi"); }
}
