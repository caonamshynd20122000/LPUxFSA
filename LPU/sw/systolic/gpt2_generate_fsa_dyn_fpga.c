/*
 * gpt2_generate_fsa_dyn_fpga.c -- M3.1b Fused Ping-Pong Multi-Token GPT-2 124M:
 *   - 49 FC GEMM layers / token  -> FSA 32x32 INT8 (Phase 2b Ping-Pong)
 *   - 144 Attention heads / token -> FSA 32x32 INT8 FlashAttention d_head=64 (Zero-Copy KV Cache)
 *   - Fused Ping-Pong Post-Ops (hidden behind FSA DMA/MX):
 *       * Proj + FP32 Residual Add 1 + LN2 (sum, sumsq) inside Proj Ping-Pong
 *       * FC1 + Branchless Pade [7/6] GELU inside FC1 Ping-Pong (zero tanhf calls)
 *       * FC2 + FP32 Residual Add 2 + next LN1/FinalLN (sum, sumsq) inside FC2 Ping-Pong
 *   - FP32 Residual Stream (3 KB DTCM, zero extra memory vs removed int8 staging buffers)
 */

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

#ifndef GPT2_PROMPT
#define GPT2_PROMPT 464, 3139, 286, 4881, 318
#endif
#ifndef GPT2_GEN_N_NEW
#define GPT2_GEN_N_NEW 4
#endif

#define FSA_KV_MAX_SEQ   32
#define FSA_N_LAYERS     12
#define FSA_N_HEAD       12
#define FSA_D_HEAD       64
#define FSA_D_MODEL      768
#define FSA_D_FF         3072

static const int g_prompt[] = { GPT2_PROMPT };
#define PROMPT_LEN ((int)(sizeof(g_prompt) / sizeof(g_prompt[0])))

/* 1 MiB On-Chip SRAM Map (0x20000000 .. 0x200FFFFF) -- ZERO OVERLAP */
#define SRAM_KV_K_BASE    0x20000000u /* 288 KB: K_cache[12][12][32][64] */
#define MIRROR_BASE       0x20050000u /*   4 KB: Profile / Result Mirror */
#define SRAM_Q_TILE       0x20078000u /*   2 KB: Attention Q_tile[32][64] */
#define SRAM_OT_TILE      0x2007A000u /*   8 KB: Attention O_t[64][32] */
#define SRAM_CACHE_BASE   0x20081000u /* 220 KB: Overflow Bias Cache (~200 KB max) */
#define SRAM_KV_VT_BASE   0x200B8000u /* 288 KB: Vt_cache[12][12][64][32] */

#define DTCM_CACHE_WORDS  52000u      /* 208 KB -> ~9 KB margin below 256 KB DTCM */

static gpt2_layer_t g_layers[FSA_N_LAYERS];
static gpt2_model_t g_model;
static uint32_t     g_dtcm_param_cache[DTCM_CACHE_WORDS];
static float        g_v_scale[FSA_N_LAYERS];

/* FP32 residual stream (3,072 B -- replaces old g_x0, g_x1, g_proj, g_res1) */
static float  g_res[FSA_D_MODEL];

/* 4-byte aligned for RV32I word-packed lw/sw */
static int8_t g_ln[FSA_D_MODEL]       __attribute__((aligned(4)));
static int8_t g_q[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t g_k[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t g_v[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t g_attn[FSA_D_MODEL]     __attribute__((aligned(4)));
static int8_t g_attn_chk[FSA_D_MODEL] __attribute__((aligned(4)));
static int8_t g_fc1[FSA_D_FF]         __attribute__((aligned(4)));

/* =========================================================================
 * Branchless RV32F Primitives (zero branch mispredicts on random signs)
 * ========================================================================= */
static inline float fclamp_fast(float x, float lo, float hi) {
#if defined(__riscv) && defined(__riscv_flen)
    float c;
    __asm__(
        "fmin.s %0, %1, %2\n\t"
        "fmax.s %0, %0, %3"
        : "=&f"(c)
        : "f"(x), "f"(hi), "f"(lo)
    );
    return c;
#else
    if (x > hi) x = hi;
    if (x < lo) x = lo;
    return x;
#endif
}

static inline int8_t q_i8_fast_hl(float v, float lo, float hi) {
#if defined(__riscv) && defined(__riscv_flen)
    int32_t q;
    float c;
    __asm__(
        "fmin.s   %1, %2, %3\n\t"
        "fmax.s   %1, %1, %4\n\t"
        "fcvt.w.s %0, %1, rmm"
        : "=r"(q), "=&f"(c)
        : "f"(v), "f"(hi), "f"(lo)
    );
    return (int8_t)q;
#else
    int32_t q = (int32_t)(v >= 0.0f ? (v + 0.5f) : (v - 0.5f));
    if (q >  127) q =  127;
    if (q < -128) q = -128;
    return (int8_t)q;
#endif
}

static inline int8_t q_i8_fast(float v) {
    return q_i8_fast_hl(v, -128.0f, 127.0f);
}

static inline float fmax_abs_fast(float ma, float r) {
#if defined(__riscv) && defined(__riscv_flen)
    float a;
    __asm__(
        "fabs.s %1, %2\n\t"
        "fmax.s %0, %0, %1"
        : "+f"(ma), "=&f"(a)
        : "f"(r)
    );
    return ma;
#else
    float a = (r < 0.0f) ? -r : r;
    return (a > ma) ? a : ma;
#endif
}

/* Branchless Pade [7/6] tanh-GELU: max_abs_err = 1.8e-4 over [-50, 50], den >= 135135 */
static inline float fast_gelu_f32(float x) {
    float u = 0.79788456f * (x + 0.044715f * x * x * x);
    u = fclamp_fast(u, -5.0f, 5.0f);
    float u2  = u * u;
    float num = u * (135135.0f + u2 * (17325.0f + u2 * (378.0f + u2)));
    float den = 135135.0f + u2 * (62370.0f + u2 * (3150.0f + 28.0f * u2));
    float t   = fclamp_fast(num / den, -1.0f, 1.0f);
    return 0.5f * x * (1.0f + t);
}

static inline void quant_f32_to_i8_fast(const float *src, int8_t *dst, int n, float inv) {
    uint32_t *d32 = (uint32_t *)dst;
    const float lo = -128.0f;
    const float hi =  127.0f;
    int n4 = n >> 2;
    for (int i = 0; i < n4; i++) {
        uint32_t b0 = (uint8_t)q_i8_fast_hl(src[0] * inv, lo, hi);
        uint32_t b1 = (uint8_t)q_i8_fast_hl(src[1] * inv, lo, hi);
        uint32_t b2 = (uint8_t)q_i8_fast_hl(src[2] * inv, lo, hi);
        uint32_t b3 = (uint8_t)q_i8_fast_hl(src[3] * inv, lo, hi);
        d32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        src += 4;
    }
}

/* =========================================================================
 * Fast FP32 Embed + Pre-Stat LayerNorm (Pass 1 Eliminated Everywhere!)
 * ========================================================================= */
static void fast_embed_f32_stats(
    const gpt2_model_t *m, int tok, int pos,
    float *res_out, float *sum_out, float *sumsq_out)
{
    const int D = m->d_model;
    const uint32_t *wte32 = (const uint32_t *)(m->wte + (int32_t)tok * D);
    const uint32_t *wpe32 = (const uint32_t *)(m->wpe + (int32_t)pos * D);
    const float swt = m->scale_wte;
    const float swp = m->scale_wpe;
    float s = 0.0f, sq = 0.0f;
    const int n4 = D >> 2;

    for (int i = 0; i < n4; i++) {
        uint32_t wt = wte32[i];
        uint32_t wp = wpe32[i];
        float v0 = (float)(int8_t)(wt & 0xFFu) * swt + (float)(int8_t)(wp & 0xFFu) * swp;
        float v1 = (float)(int8_t)((wt >> 8) & 0xFFu) * swt + (float)(int8_t)((wp >> 8) & 0xFFu) * swp;
        float v2 = (float)(int8_t)((wt >> 16) & 0xFFu) * swt + (float)(int8_t)((wp >> 16) & 0xFFu) * swp;
        float v3 = (float)(int8_t)((wt >> 24) & 0xFFu) * swt + (float)(int8_t)((wp >> 24) & 0xFFu) * swp;
        res_out[0] = v0; res_out[1] = v1; res_out[2] = v2; res_out[3] = v3;
        res_out += 4;
        s  += (v0 + v1) + (v2 + v3);
        sq += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
    }
    *sum_out   = s;
    *sumsq_out = sq;
}

static float fast_layer_norm_f32_stats(
    const float *in, int8_t *out, int d,
    const int16_t *gamma, const int16_t *beta,
    float sum_f, float sumsq_f)
{
    const float inv_d = 1.0f / (float)d;
    const float mean  = sum_f * inv_d;
    float var = sumsq_f * inv_d - mean * mean;
    if (var < 0.0f) var = 0.0f;

    const float inv_256 = 1.0f / 256.0f;
    const float scale_g = (1.0f / GPT2_SQRTF(var + 1e-5f)) * inv_256;
    float ma = 0.0f;

    for (int i = 0; i < d; i += 4) {
        float y0 = (in[i + 0] - mean) * ((float)gamma[i + 0] * scale_g) + (float)beta[i + 0] * inv_256;
        float y1 = (in[i + 1] - mean) * ((float)gamma[i + 1] * scale_g) + (float)beta[i + 1] * inv_256;
        float y2 = (in[i + 2] - mean) * ((float)gamma[i + 2] * scale_g) + (float)beta[i + 2] * inv_256;
        float y3 = (in[i + 3] - mean) * ((float)gamma[i + 3] * scale_g) + (float)beta[i + 3] * inv_256;
        gpt2__dyn_scratch[i + 0] = y0; ma = fmax_abs_fast(ma, y0);
        gpt2__dyn_scratch[i + 1] = y1; ma = fmax_abs_fast(ma, y1);
        gpt2__dyn_scratch[i + 2] = y2; ma = fmax_abs_fast(ma, y2);
        gpt2__dyn_scratch[i + 3] = y3; ma = fmax_abs_fast(ma, y3);
    }
    float sc = ma * (1.0f / 127.0f);
    if (!(sc > 0.0f)) sc = 1.0f;
    quant_f32_to_i8_fast(gpt2__dyn_scratch, out, d, 1.0f / sc);
    return sc;
}

/* =========================================================================
 * 2-Tier Param Cache (DTCM 208 KB + SRAM 200 KB)
 * ========================================================================= */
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
 * Fused M=1 FC + Ping-Pong Post-Ops
 * ========================================================================= */
static inline void dyn_tile_accum_fast(
    uint32_t buf_addr, float *dst_f, const int32_t *bias_tile,
    float gain, float bgain, float *maxabs_io)
{
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    float ma = *maxabs_io;
    if (bias_tile) {
        for (int j = 0; j < 32; j += 4) {
            float r0 = (float)(int32_t)src[j + 0] * gain + (float)bias_tile[j + 0] * bgain;
            float r1 = (float)(int32_t)src[j + 1] * gain + (float)bias_tile[j + 1] * bgain;
            float r2 = (float)(int32_t)src[j + 2] * gain + (float)bias_tile[j + 2] * bgain;
            float r3 = (float)(int32_t)src[j + 3] * gain + (float)bias_tile[j + 3] * bgain;
            dst_f[j + 0] = r0; ma = fmax_abs_fast(ma, r0);
            dst_f[j + 1] = r1; ma = fmax_abs_fast(ma, r1);
            dst_f[j + 2] = r2; ma = fmax_abs_fast(ma, r2);
            dst_f[j + 3] = r3; ma = fmax_abs_fast(ma, r3);
        }
    } else {
        for (int j = 0; j < 32; j += 4) {
            float r0 = (float)(int32_t)src[j + 0] * gain;
            float r1 = (float)(int32_t)src[j + 1] * gain;
            float r2 = (float)(int32_t)src[j + 2] * gain;
            float r3 = (float)(int32_t)src[j + 3] * gain;
            dst_f[j + 0] = r0; ma = fmax_abs_fast(ma, r0);
            dst_f[j + 1] = r1; ma = fmax_abs_fast(ma, r1);
            dst_f[j + 2] = r2; ma = fmax_abs_fast(ma, r2);
            dst_f[j + 3] = r3; ma = fmax_abs_fast(ma, r3);
        }
    }
    *maxabs_io = ma;
}

static inline void dyn_tile_gelu_fast(
    uint32_t buf_addr, float *dst_f, const int32_t *bias_tile,
    float gain, float bgain, float *maxabs_io)
{
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    float ma = *maxabs_io;
    if (bias_tile) {
        for (int j = 0; j < 32; j += 4) {
            float g0 = fast_gelu_f32((float)(int32_t)src[j + 0] * gain + (float)bias_tile[j + 0] * bgain);
            float g1 = fast_gelu_f32((float)(int32_t)src[j + 1] * gain + (float)bias_tile[j + 1] * bgain);
            float g2 = fast_gelu_f32((float)(int32_t)src[j + 2] * gain + (float)bias_tile[j + 2] * bgain);
            float g3 = fast_gelu_f32((float)(int32_t)src[j + 3] * gain + (float)bias_tile[j + 3] * bgain);
            dst_f[j + 0] = g0; ma = fmax_abs_fast(ma, g0);
            dst_f[j + 1] = g1; ma = fmax_abs_fast(ma, g1);
            dst_f[j + 2] = g2; ma = fmax_abs_fast(ma, g2);
            dst_f[j + 3] = g3; ma = fmax_abs_fast(ma, g3);
        }
    } else {
        for (int j = 0; j < 32; j += 4) {
            float g0 = fast_gelu_f32((float)(int32_t)src[j + 0] * gain);
            float g1 = fast_gelu_f32((float)(int32_t)src[j + 1] * gain);
            float g2 = fast_gelu_f32((float)(int32_t)src[j + 2] * gain);
            float g3 = fast_gelu_f32((float)(int32_t)src[j + 3] * gain);
            dst_f[j + 0] = g0; ma = fmax_abs_fast(ma, g0);
            dst_f[j + 1] = g1; ma = fmax_abs_fast(ma, g1);
            dst_f[j + 2] = g2; ma = fmax_abs_fast(ma, g2);
            dst_f[j + 3] = g3; ma = fmax_abs_fast(ma, g3);
        }
    }
    *maxabs_io = ma;
}

static inline void dyn_tile_res_stats_fast(
    uint32_t buf_addr, float *res_tile, const int32_t *bias_tile,
    float gain, float bgain, float *sum_io, float *sumsq_io)
{
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    float s  = *sum_io;
    float sq = *sumsq_io;
    if (bias_tile) {
        for (int j = 0; j < 32; j += 4) {
            float v0 = res_tile[j + 0] + (float)(int32_t)src[j + 0] * gain + (float)bias_tile[j + 0] * bgain;
            float v1 = res_tile[j + 1] + (float)(int32_t)src[j + 1] * gain + (float)bias_tile[j + 1] * bgain;
            float v2 = res_tile[j + 2] + (float)(int32_t)src[j + 2] * gain + (float)bias_tile[j + 2] * bgain;
            float v3 = res_tile[j + 3] + (float)(int32_t)src[j + 3] * gain + (float)bias_tile[j + 3] * bgain;
            res_tile[j + 0] = v0;
            res_tile[j + 1] = v1;
            res_tile[j + 2] = v2;
            res_tile[j + 3] = v3;
            s  += (v0 + v1) + (v2 + v3);
            sq += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
        }
    } else {
        for (int j = 0; j < 32; j += 4) {
            float v0 = res_tile[j + 0] + (float)(int32_t)src[j + 0] * gain;
            float v1 = res_tile[j + 1] + (float)(int32_t)src[j + 1] * gain;
            float v2 = res_tile[j + 2] + (float)(int32_t)src[j + 2] * gain;
            float v3 = res_tile[j + 3] + (float)(int32_t)src[j + 3] * gain;
            res_tile[j + 0] = v0;
            res_tile[j + 1] = v1;
            res_tile[j + 2] = v2;
            res_tile[j + 3] = v3;
            s  += (v0 + v1) + (v2 + v3);
            sq += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
        }
    }
    *sum_io   = s;
    *sumsq_io = sq;
}

static inline void dyn_tile_quant_unit_fast(
    uint32_t buf_addr, int8_t *out_tile, const int32_t *bias_tile,
    float gain, float bgain)
{
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    uint32_t *o32 = (uint32_t *)out_tile;
    const float lo = -128.0f;
    const float hi =  127.0f;
    if (bias_tile) {
        for (int j = 0; j < 32; j += 4) {
            uint32_t b0 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 0] * gain + (float)bias_tile[j + 0] * bgain, lo, hi);
            uint32_t b1 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 1] * gain + (float)bias_tile[j + 1] * bgain, lo, hi);
            uint32_t b2 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 2] * gain + (float)bias_tile[j + 2] * bgain, lo, hi);
            uint32_t b3 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 3] * gain + (float)bias_tile[j + 3] * bgain, lo, hi);
            o32[j >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    } else {
        for (int j = 0; j < 32; j += 4) {
            uint32_t b0 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 0] * gain, lo, hi);
            uint32_t b1 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 1] * gain, lo, hi);
            uint32_t b2 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 2] * gain, lo, hi);
            uint32_t b3 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 3] * gain, lo, hi);
            o32[j >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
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

/* Fused FC + Residual Add + next-LN (sum, sumsq) inside Ping-Pong (zero quant loop!) */
static void fsa_wl_fc_res_stats(
    const fc_layer_t *fc, const int8_t *in_i8, float *res_io,
    int K, int N, const int32_t *bias,
    float sc_in_dyn, float sc_act_static,
    float *sum_out, float *sumsq_out)
{
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles = (uint32_t)(N / FSA_N);
    const float gain  = sc_in_dyn * fc->scale;
    const float bgain = sc_act_static * fc->scale;
    float sum = 0.0f, sumsq = 0.0f;

    if (preload_a_m1(in_i8, K) != 0) return;

    const uint32_t nt_stride = k_tiles * (uint32_t)(FSA_N * FSA_N);
    fsa__opt2_launch_ntile(fc->ddr_base, k_tiles, FSA_OUT_BUF0);
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return;
        }
        fsa_drain_cycles(32u);
        uint32_t cur_buf  = FSA_OUT_BUF0 + ((nt & 1u) << 10);
        uint32_t prev_buf = FSA_OUT_BUF0 + (((nt - 1u) & 1u) << 10);
        fsa__opt2_launch_ntile(fc->ddr_base + nt * nt_stride, k_tiles, cur_buf);
        uint32_t col = (nt - 1u) << 5;
        dyn_tile_res_stats_fast(prev_buf, res_io + col,
                                bias ? (bias + col) : NULL, gain, bgain, &sum, &sumsq);
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t last = n_tiles - 1u;
        uint32_t col  = last << 5;
        dyn_tile_res_stats_fast(FSA_OUT_BUF0 + ((last & 1u) << 10),
                                res_io + col,
                                bias ? (bias + col) : NULL, gain, bgain, &sum, &sumsq);
    }
    *sum_out   = sum;
    *sumsq_out = sumsq;
}

/* Fused FC1 + Branchless Pade [7/6] GELU inside Ping-Pong (single quant loop!) */
static float fsa_wl_fc_dyn_gelu(
    const fc_layer_t *fc, const int8_t *in_i8, int8_t *out_i8,
    int K, int N, const int32_t *bias,
    float sc_in_dyn, float sc_act_static)
{
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles = (uint32_t)(N / FSA_N);
    const float gain  = sc_in_dyn * fc->scale;
    const float bgain = sc_act_static * fc->scale;
    float maxabs = 0.0f;

    if (preload_a_m1(in_i8, K) != 0) return 1.0f;

    const uint32_t nt_stride = k_tiles * (uint32_t)(FSA_N * FSA_N);
    fsa__opt2_launch_ntile(fc->ddr_base, k_tiles, FSA_OUT_BUF0);
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return 1.0f;
        }
        fsa_drain_cycles(32u);
        uint32_t cur_buf  = FSA_OUT_BUF0 + ((nt & 1u) << 10);
        uint32_t prev_buf = FSA_OUT_BUF0 + (((nt - 1u) & 1u) << 10);
        fsa__opt2_launch_ntile(fc->ddr_base + nt * nt_stride, k_tiles, cur_buf);
        uint32_t col = (nt - 1u) << 5;
        dyn_tile_gelu_fast(prev_buf, gpt2__dyn_scratch + col,
                           bias ? (bias + col) : NULL, gain, bgain, &maxabs);
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return 1.0f;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t last = n_tiles - 1u;
        uint32_t col  = last << 5;
        dyn_tile_gelu_fast(FSA_OUT_BUF0 + ((last & 1u) << 10),
                           gpt2__dyn_scratch + col,
                           bias ? (bias + col) : NULL, gain, bgain, &maxabs);
    }

    float sc_out = maxabs * (1.0f / 127.0f);
    if (!(sc_out > 0.0f)) sc_out = 1.0f;
    quant_f32_to_i8_fast(gpt2__dyn_scratch, out_i8, N, 1.0f / sc_out);
    return sc_out;
}

static float fsa_wl_fc_dyn_qkv(
    int l, int pos, const fc_layer_t *fc, const int8_t *in_i8,
    int8_t *q_out, int8_t *k_out, int8_t *v_out,
    int K, int D, const int32_t *bias,
    float sc_in_dyn, float sc_act_static)
{
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t d_tiles = (uint32_t)(D / FSA_N);
    const uint32_t n_tiles = 3u * d_tiles;
    const float gain  = sc_in_dyn * fc->scale;
    const float bgain = sc_act_static * fc->scale;
    float v_maxabs = 0.0f;

    if (preload_a_m1(in_i8, K) != 0) return 1.0f;

    const uint32_t nt_stride = k_tiles * (uint32_t)(FSA_N * FSA_N);
    fsa__opt2_launch_ntile(fc->ddr_base, k_tiles, FSA_OUT_BUF0);
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return 1.0f;
        }
        fsa_drain_cycles(32u);
        uint32_t cur_buf  = FSA_OUT_BUF0 + ((nt & 1u) << 10);
        uint32_t prev_buf = FSA_OUT_BUF0 + (((nt - 1u) & 1u) << 10);
        fsa__opt2_launch_ntile(fc->ddr_base + nt * nt_stride, k_tiles, cur_buf);

        uint32_t p = nt - 1u;
        uint32_t col = p << 5;
        const int32_t *bptr = bias ? (bias + col) : NULL;
        if (p < d_tiles) {
            dyn_tile_quant_unit_fast(prev_buf, q_out + col, bptr, gain, bgain);
        } else if (p < 2u * d_tiles) {
            dyn_tile_quant_unit_fast(prev_buf, k_out + (col - (uint32_t)D), bptr, gain, bgain);
        } else {
            dyn_tile_accum_fast(prev_buf, gpt2__dyn_scratch + (col - 2u * (uint32_t)D),
                                bptr, gain, bgain, &v_maxabs);
        }
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return 1.0f;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t p = n_tiles - 1u;
        uint32_t col = p << 5;
        dyn_tile_accum_fast(FSA_OUT_BUF0 + ((p & 1u) << 10),
                            gpt2__dyn_scratch + (col - 2u * (uint32_t)D),
                            bias ? (bias + col) : NULL, gain, bgain, &v_maxabs);
    }

    if (pos == 0) {
        float m = v_maxabs * 1.5f;
        if (m < 0.25f) m = 0.25f;
        g_v_scale[l] = m * (1.0f / 127.0f);
    } else if (v_maxabs > g_v_scale[l] * 127.0f) {
        float new_sv = (v_maxabs * 1.25f) * (1.0f / 127.0f);
        float ratio  = g_v_scale[l] / new_sv;
        for (int h = 0; h < FSA_N_HEAD; h++) {
            volatile int8_t *vt = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + (uint32_t)(l * FSA_N_HEAD + h) * 2048u);
            for (int d = 0; d < FSA_D_HEAD; d++) {
                volatile int8_t *row = vt + (d << 5);
                for (int k = 0; k < pos; k++) row[k] = q_i8_fast((float)row[k] * ratio);
            }
        }
        g_v_scale[l] = new_sv;
    }
    quant_f32_to_i8_fast(gpt2__dyn_scratch, v_out, D, 1.0f / g_v_scale[l]);
    return g_v_scale[l];
}

/* =========================================================================
 * Zero-Copy FSA-Native KV Cache Append + FSA FlashAttention d_head=64
 * ========================================================================= */
static inline void kv_append_fsa_native(int l, int pos, const int8_t *k_vec, const int8_t *v_vec) {
    const uint32_t *k32 = (const uint32_t *)k_vec;
    for (int h = 0; h < FSA_N_HEAD; h++) {
        uint32_t head_off = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        volatile uint32_t *kd = (volatile uint32_t *)(uintptr_t)(SRAM_KV_K_BASE + head_off + (uint32_t)pos * 64u);
        const uint32_t *ks = k32 + h * 16;
        for (int w = 0; w < 16; w++) kd[w] = ks[w];

        volatile int8_t *vd = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + head_off + (uint32_t)pos);
        const int8_t *vs = v_vec + h * FSA_D_HEAD;
        for (int d = 0; d < FSA_D_HEAD; d++) vd[d << 5] = vs[d];
    }
}

static void fsa_layer_attention(int l, int pos, const int8_t *q_vec, int8_t *attn_out) {
    const uint32_t *q32 = (const uint32_t *)q_vec;
    volatile uint32_t *q_dst = (volatile uint32_t *)(uintptr_t)(SRAM_Q_TILE + (uint32_t)pos * 64u);
    const volatile int32_t *ot = (const volatile int32_t *)(uintptr_t)SRAM_OT_TILE;

    for (int h = 0; h < FSA_N_HEAD; h++) {
        const uint32_t *qs = q32 + h * 16;
        for (int w = 0; w < 16; w++) q_dst[w] = qs[w];
        __asm__ volatile("fence rw, rw" ::: "memory");

        uint32_t head_off = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        int rc = fsa_attention_d64(
            SRAM_Q_TILE, 64u,
            SRAM_KV_K_BASE + head_off, 64u,
            SRAM_KV_VT_BASE + head_off,
            SRAM_OT_TILE,
            1, FSA_FC_SPINS);
        if (rc != 0) { fsa_fc_status = 4; return; }

        int8_t *dst = attn_out + h * FSA_D_HEAD;
        for (int d = 0; d < FSA_D_HEAD; d++) {
            int32_t val = ot[(d << 5) + pos];
            if (val >  127) val =  127;
            if (val < -128) val = -128;
            dst[d] = (int8_t)val;
        }
    }
}

/* =========================================================================
 * CPU Golden Reference Attention (bit-exact match to FSA INT8 PWL + 2^24/L)
 * ========================================================================= */
static inline int8_t ref_exp2_p8(int32_t diff32) {
    int64_t s1 = (int64_t)diff32 * 23LL;
    int32_t x = (s1 < -2048LL) ? -2048 : ((s1 > 0LL) ? 0 : (int32_t)s1);
    uint32_t u = (uint32_t)(x + 2048);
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

static void cpu_layer_attention(int l, int pos, const int8_t *q_vec, int8_t *attn_out) {
    const int k_len = pos + 1;
    int32_t S[FSA_KV_MAX_SEQ];
    int8_t  P[FSA_KV_MAX_SEQ];

    for (int h = 0; h < FSA_N_HEAD; h++) {
        uint32_t head_off = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        const int8_t *K  = (const int8_t *)(uintptr_t)(SRAM_KV_K_BASE  + head_off);
        const int8_t *Vt = (const int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + head_off);
        const int8_t *qh = q_vec + h * FSA_D_HEAD;
        int8_t *dst = attn_out + h * FSA_D_HEAD;

        int32_t rmax = (-2147483647 - 1);
        for (int k = 0; k < k_len; k++) {
            const int8_t *kr = K + k * FSA_D_HEAD;
            int32_t dot = 0;
            for (int d = 0; d < FSA_D_HEAD; d++)
                dot += (int32_t)qh[d] * (int32_t)kr[d];
            S[k] = dot;
            if (dot > rmax) rmax = dot;
        }
        int32_t L = 0;
        for (int k = 0; k < k_len; k++) {
            int64_t d64 = (int64_t)S[k] - (int64_t)rmax;
            if (d64 < -2147483648LL) d64 = -2147483648LL;
            if (d64 >  2147483647LL) d64 =  2147483647LL;
            P[k] = ref_exp2_p8((int32_t)d64);
            L += (int32_t)P[k];
        }
        uint32_t denom = (L == 0) ? 1u : (uint32_t)L;
        uint32_t scale = 16777216u / denom;
        for (int d = 0; d < FSA_D_HEAD; d++) {
            const int8_t *vr = Vt + (d << 5);
            int32_t acc = 0;
            for (int k = 0; k < k_len; k++)
                acc += (int32_t)P[k] * (int32_t)vr[k];
            int32_t o = (int32_t)(((int64_t)(int32_t)scale * (int64_t)acc) >> 24);
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            dst[d] = (int8_t)o;
        }
    }
}

/* =========================================================================
 * Single-Token Fused Forward Step with Per-Stage 64-bit Profiling
 * ========================================================================= */
typedef struct {
    uint64_t embed;
    uint64_t gemm;
    uint64_t attn;
    uint64_t nonlin;
    uint64_t lnf;
    uint64_t head;
    uint64_t total;
} step_prof_t;

static int run_token_step_dyn(
    const gpt2_model_t *m, int token_id, int pos,
    int use_fsa_attn, int run_lm_head,
    int verify_vs_cpu, uint32_t *max_err_out,
    step_prof_t *p)
{
    const int D  = m->d_model;
    const int DF = m->layers[0].d_ff;
    float sum_f = 0.0f, sumsq_f = 0.0f;
    uint64_t t_step0 = rdcycle64();

    uint64_t t0 = rdcycle64();
    fast_embed_f32_stats(m, token_id, pos, g_res, &sum_f, &sumsq_f);
    p->embed += rdcycle64() - t0;

    for (int l = 0; l < m->n_layers; l++) {
        const gpt2_layer_t *L = &m->layers[l];
        float sc_act = L->scale_act;
        fc_layer_t fc;

        t0 = rdcycle64();
        float sc_ln1 = fast_layer_norm_f32_stats(g_res, g_ln, D, L->ln1_gamma, L->ln1_beta, sum_f, sumsq_f);
        p->nonlin += rdcycle64() - t0;

        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_qkv.data;
        fc.K = D; fc.N = 3 * D; fc.scale = L->w_qkv.scale;
        float sc_attn = fsa_wl_fc_dyn_qkv(l, pos, &fc, g_ln, g_q, g_k, g_v,
                                          D, D, L->bias_qkv, sc_ln1, sc_act);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        t0 = rdcycle64();
        kv_append_fsa_native(l, pos, g_k, g_v);
        if (use_fsa_attn) fsa_layer_attention(l, pos, g_q, g_attn);
        else              cpu_layer_attention(l, pos, g_q, g_attn);
        p->attn += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        if (verify_vs_cpu && max_err_out) {
            cpu_layer_attention(l, pos, g_q, g_attn_chk);
            for (int i = 0; i < D; i++) {
                int32_t diff = (int32_t)g_attn[i] - (int32_t)g_attn_chk[i];
                if (diff < 0) diff = -diff;
                if ((uint32_t)diff > *max_err_out) *max_err_out = (uint32_t)diff;
            }
        }

        /* Fused Proj + FP32 Res1 + LN2 (sum, sumsq) inside Ping-Pong */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_proj.data;
        fc.K = D; fc.N = D; fc.scale = L->w_proj.scale;
        fsa_wl_fc_res_stats(&fc, g_attn, g_res, D, D, L->bias_proj,
                            sc_attn, sc_act, &sum_f, &sumsq_f);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        t0 = rdcycle64();
        float sc_ln2 = fast_layer_norm_f32_stats(g_res, g_ln, D, L->ln2_gamma, L->ln2_beta, sum_f, sumsq_f);
        p->nonlin += rdcycle64() - t0;

        /* Fused FC1 + Branchless Pade [7/6] GELU inside Ping-Pong */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc1.data;
        fc.K = D; fc.N = DF; fc.scale = L->w_fc1.scale;
        float sc_gelu = fsa_wl_fc_dyn_gelu(&fc, g_ln, g_fc1, D, DF, L->bias_fc1, sc_ln2, sc_act);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* Fused FC2 + FP32 Res2 + next LN1/FinalLN (sum, sumsq) inside Ping-Pong */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc2.data;
        fc.K = DF; fc.N = D; fc.scale = L->w_fc2.scale;
        fsa_wl_fc_res_stats(&fc, g_fc1, g_res, DF, D, L->bias_fc2,
                            sc_gelu, sc_act, &sum_f, &sumsq_f);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;
    }

    int next_tok = 0;
    if (run_lm_head) {
        t0 = rdcycle64();
        (void)fast_layer_norm_f32_stats(g_res, g_ln, D, m->ln_f_gamma, m->ln_f_beta, sum_f, sumsq_f);
        p->lnf += rdcycle64() - t0;

        t0 = rdcycle64();
        next_tok = fsa_wl_fc_argmax(&m->lm_head, g_ln, D, m->vocab_size, m->real_vocab_size);
        p->head += rdcycle64() - t0;
    }

    p->total += rdcycle64() - t_step0;
    return next_tok;
}

static inline void wr64(volatile uint32_t *mir, uint32_t byte_off, uint64_t v) {
    uint32_t idx = byte_off >> 2;
    mir[idx]     = (uint32_t)(v & 0xFFFFFFFFu);
    mir[idx + 1] = (uint32_t)(v >> 32);
}

static inline void zero_q_tile(void) {
    volatile uint32_t *q = (volatile uint32_t *)(uintptr_t)SRAM_Q_TILE;
    for (int i = 0; i < 512; i++) q[i] = 0u;
}

int main(void) {
    volatile uint32_t *mir = (volatile uint32_t *)(uintptr_t)MIRROR_BASE;
    mir[0] = 0xFA5A0001u;
    mir[1] = 0u;

    fsa_fc_init();
    fsa_fc_status = 0;
    if (fsa_reset_semaphores(FSA_FC_SPINS) != 0) {
        mir[3] = 99u;
        mir[1] = 0xFA5AEEEEu;
        for (;;) { __asm__ volatile("wfi"); }
    }

    gpt2_model_init_from_ddr(&g_model, g_layers);
    gpt2_cache_params_to_dtcm(&g_model);

    int fsa_out[GPT2_GEN_N_NEW];
    int cpu_out[GPT2_GEN_N_NEW];
    step_prof_t prof_a = {0}, prof_pref = {0}, prof_dec = {0};
    step_prof_t prof_last_fsa = {0}, prof_b = {0}, prof_last_cpu = {0};

    zero_q_tile();
    int tok = 0;
    for (int pos = 0; pos < PROMPT_LEN; pos++) {
        int is_last_p = (pos == PROMPT_LEN - 1);
        step_prof_t sp = {0};
        tok = run_token_step_dyn(&g_model, g_prompt[pos], pos, 1, is_last_p, 0, NULL, &sp);
        if (tok < 0 || fsa_fc_status != 0) goto fail;
        prof_pref.total += sp.total;
        prof_a.embed += sp.embed; prof_a.gemm += sp.gemm; prof_a.attn += sp.attn;
        prof_a.nonlin += sp.nonlin; prof_a.lnf += sp.lnf; prof_a.head += sp.head;
        prof_a.total += sp.total;
    }
    fsa_out[0] = tok;

    for (int g = 1; g < GPT2_GEN_N_NEW; g++) {
        int pos = PROMPT_LEN + g - 1;
        step_prof_t sp = {0};
        tok = run_token_step_dyn(&g_model, fsa_out[g - 1], pos, 1, 1, 0, NULL, &sp);
        if (tok < 0 || fsa_fc_status != 0) goto fail;
        fsa_out[g] = tok;
        prof_dec.total += sp.total;
        prof_a.embed += sp.embed; prof_a.gemm += sp.gemm; prof_a.attn += sp.attn;
        prof_a.nonlin += sp.nonlin; prof_a.lnf += sp.lnf; prof_a.head += sp.head;
        prof_a.total += sp.total;
        if (g == GPT2_GEN_N_NEW - 1) prof_last_fsa = sp;
    }

    uint32_t max_attn_err = 0u;
    {
        int last_pos = PROMPT_LEN + GPT2_GEN_N_NEW - 2;
        step_prof_t dummy = {0};
        int chk_tok = run_token_step_dyn(&g_model, fsa_out[GPT2_GEN_N_NEW - 2], last_pos,
                                         1, 1, 1, &max_attn_err, &dummy);
        if (chk_tok < 0 || fsa_fc_status != 0) goto fail;
    }

    zero_q_tile();
    for (int pos = 0; pos < PROMPT_LEN; pos++) {
        int is_last_p = (pos == PROMPT_LEN - 1);
        step_prof_t sp = {0};
        tok = run_token_step_dyn(&g_model, g_prompt[pos], pos, 0, is_last_p, 0, NULL, &sp);
        if (tok < 0 || fsa_fc_status != 0) goto fail;
        prof_b.attn += sp.attn; prof_b.total += sp.total;
    }
    cpu_out[0] = tok;

    for (int g = 1; g < GPT2_GEN_N_NEW; g++) {
        int pos = PROMPT_LEN + g - 1;
        step_prof_t sp = {0};
        tok = run_token_step_dyn(&g_model, cpu_out[g - 1], pos, 0, 1, 0, NULL, &sp);
        if (tok < 0 || fsa_fc_status != 0) goto fail;
        cpu_out[g] = tok;
        prof_b.attn += sp.attn; prof_b.total += sp.total;
        if (g == GPT2_GEN_N_NEW - 1) prof_last_cpu = sp;
    }

    uint32_t tok_match = 0u;
    for (int g = 0; g < GPT2_GEN_N_NEW; g++) {
        if (fsa_out[g] == cpu_out[g]) tok_match++;
    }

    uint32_t flags = 0u;
    if (fsa_fc_status == 0)                   flags |= 1u;
    if (max_attn_err == 0u)                   flags |= 2u;
    if (tok_match == (uint32_t)GPT2_GEN_N_NEW) flags |= 4u;

    mir[2] = flags;
    mir[3] = (uint32_t)fsa_fc_status;
    mir[4] = max_attn_err;
    mir[5] = (uint32_t)PROMPT_LEN;
    mir[6] = (uint32_t)GPT2_GEN_N_NEW;
    mir[7] = tok_match;
    for (int g = 0; g < 8; g++) {
        mir[8  + g] = (g < GPT2_GEN_N_NEW) ? (uint32_t)fsa_out[g] : 0u;
        mir[16 + g] = (g < GPT2_GEN_N_NEW) ? (uint32_t)cpu_out[g] : 0u;
    }

    wr64(mir, 0x60u, prof_a.total);
    wr64(mir, 0x68u, prof_pref.total);
    wr64(mir, 0x70u, prof_dec.total);
    wr64(mir, 0x78u, prof_a.embed);
    wr64(mir, 0x80u, prof_a.gemm);
    wr64(mir, 0x88u, prof_a.attn);
    wr64(mir, 0x90u, prof_a.nonlin);
    wr64(mir, 0x98u, prof_a.lnf);
    wr64(mir, 0xA0u, prof_a.head);

    wr64(mir, 0xA8u, prof_last_fsa.total);
    wr64(mir, 0xB0u, prof_last_fsa.embed);
    wr64(mir, 0xB8u, prof_last_fsa.gemm);
    wr64(mir, 0xC0u, prof_last_fsa.attn);
    wr64(mir, 0xC8u, prof_last_fsa.nonlin);
    wr64(mir, 0xD0u, prof_last_fsa.lnf);
    wr64(mir, 0xD8u, prof_last_fsa.head);

    wr64(mir, 0xE0u, prof_b.attn);
    wr64(mir, 0xE8u, prof_last_cpu.attn);
    wr64(mir, 0xF0u, prof_b.total);

    mir[1] = 0xFA5A0002u;
    for (;;) { __asm__ volatile("wfi"); }

fail:
    mir[2] = 0u;
    mir[3] = (uint32_t)(fsa_fc_status ? fsa_fc_status : 98);
    mir[1] = 0xFA5AEEEEu;
    for (;;) { __asm__ volatile("wfi"); }
}
