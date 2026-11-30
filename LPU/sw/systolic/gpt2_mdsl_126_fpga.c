/*
 * gpt2_mdsl_126_fpga.c -- Opt-A2 Optimized 126-Case Mission-DSL r6e Benchmark on VCU118:
 *   - Weights: Mission-DSL r6e INT8 (gpt2_weights_mdsl.h, DDR4 0xC0000000, S_ACT=0.001f)
 *   - Prompts ONLY (mdsl_cases_126.h, NO gold answers embedded -> host grades independently)
 *   - Opt #1 (Eliminate FC1 Ping-Pong fdiv.s stall, ~-4.3M cyc/step):
 *       * Symmetric identity: GELU_tanh(x) = max(0, x) + GELU_tanh(-|x|)
 *       * 257-entry (val, slope) DTCM LUT on [0, 4] (2 KB DTCM, max_abs_err = 7.0e-5, 0 fdiv.s)
 *       * Cache bias_fc1 into 1-cycle DTCM ahead of bias_qkv for tightest FC1 Ping-Pong margin
 *   - Opt #2 (Move 2-Tile Attention pos>=32 onto Real FSA Hardware, 14.2M -> ~0.9M cyc/step):
 *       * fsa_m1_dual_2ktile computes Q @ [K0; K1]^T and [P0, P1] @ [V0; V1] on FSA 32x32 array
 *       * CPU runs Softmax on <= 44 int32 scores only (100% bit-exact vs cpu_layer_attention_2tile)
 *       * Self-verifies bit-exactness (max_attn_err == 0) on BOTH pos<32 AND first pos>=32 step
 *   - Mirror protocol (0x20050000..0x20051C90): 100% drop-in compatible with run_mdsl_126_vcu118.tcl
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
#include "gpt2_weights_mdsl.h"
#include "mdsl_cases_126.h"

#ifndef MDSL_NUM_CASES
#define MDSL_NUM_CASES MDSL_TOTAL_CASES
#endif
#ifndef FSA_BATCHED_PREFILL
#define FSA_BATCHED_PREFILL 1
#endif

#define FSA_KV_T0_SEQ    32
#define FSA_KV_T1_SEQ    32   /* Full 32-key tile stride in DDR4 for zero-copy FSA DMA */
#define FSA_KV_MAX_SEQ   64   /* 32 SRAM + 32 DDR4 >= MDSL_MAX_SEQ (44) */
#define FSA_N_LAYERS     12
#define FSA_N_HEAD       12
#define FSA_D_HEAD       64
#define FSA_D_MODEL      768
#define FSA_D_FF         3072

/* 1 MiB On-Chip SRAM Map (0x20000000 .. 0x200FFFFF) -- ZERO OVERLAP
 *   0x20000000 .. 0x20047FFF (288 KB) : SRAM_KV_K_BASE   K_cache_t0[12][12][32][64] (pos 0..31; future l+1..11 borrowed for FC1_f)
 *   0x20048000 .. 0x2004DFFF ( 24 KB) : PREF_Q_SRAM      Batched Q[32][768] INT8 (reused for FC1_f[1..2] after Attn)
 *   0x2004E000 .. 0x2004EFFF (  4 KB) : PREF_C_BUF0      Batched M=32 GEMM Store C buf 0 (32x32 INT32)
 *   0x2004F000 .. 0x2004FFFF (  4 KB) : PREF_C_BUF1      Batched M=32 GEMM Store C buf 1 (32x32 INT32)
 *   0x20050000 .. 0x20051FFF (  8 KB) : MIRROR_BASE      256 B header + 7,056 B outputs -> ends 0x20051C90
 *   0x20052000 .. 0x20069FFF ( 96 KB) : PREF_RES_SRAM    Batched Res[1..31][768] FP32 (m=0 in 1-cyc DTCM g_res!)
 *   0x2006A000 .. 0x20081FFF ( 96 KB) : PREF_XQ_SRAM     Batched K-tiled X_q (24 KB K=768 / 96 KB K=3072;
 *                                                        0x20070000..0x20081FFF = 72 KB V_f[4..27] during QKV;
 *                                                        0x20080000..0x20080FFF = FSA_V330_BUF0/1 in decode)
 *   0x20082000 .. 0x200827FF (  2 KB) : SRAM_Q_TILE      Attention Q_tile[32][64] INT8
 *   0x20083000 .. 0x20084FFF (  8 KB) : SRAM_OT_TILE     Attention O_t[64][32] INT32
 *   0x20085000 .. 0x200B6BFF (199 KB) : SRAM_CACHE_BASE  Overflow Bias Cache (203,776 B = 0x31C00 < 0x200B8000)
 *   0x200B8000 .. 0x200FFFFF (288 KB) : SRAM_KV_VT_BASE  Vt_cache_t0[12][12][64][32] (pos 0..31; future l+1..11 borrowed for V_f/FC1_f) */
#define SRAM_KV_K_BASE     0x20000000u
#define PREF_Q_SRAM        0x20048000u
#define PREF_C_BUF0        0x2004E000u
#define PREF_C_BUF1        0x2004F000u
#define MIRROR_BASE        0x20050000u
#define OUT_REC_BASE       0x20050100u
#define OUT_REC_WORDS      14u         /* 56 B: sid, (plen<<16)|ngen, cyc, 11xu32 (22 u16 toks) */
#define PREF_RES_SRAM      0x20052000u
#define PREF_XQ_SRAM       0x2006A000u
#define PREF_VF_SRAM       0x20070000u /* 72 KB: V_f[4..27][768] FP32 (live only during QKV) */
#define SRAM_Q_TILE        0x20082000u
#define SRAM_OT_TILE       0x20083000u
#define SRAM_CACHE_BASE    0x20085000u
#define SRAM_KV_VT_BASE    0x200B8000u

/* DDR4 Overflow KV Tile 1 + Batched Prefill FP32 Spill (past weights 0xC9BC8000, inside 512 MB DDR4) */
#define DDR_KV_K1_BASE     0xCA000000u /* 288 KB: K_cache_t1[12][12][32][64] */
#define DDR_KV_VT1_BASE    0xCA080000u /* 288 KB: Vt_cache_t1[12][12][64][32] */
#define DDR_PREF_VF_BASE   0xCA100000u /*  12 KB: V_f[28..31][768] FP32 (used only if M_pref > 28) */
#define DDR_PREF_FC1F_BASE 0xCA120000u /* 348 KB: FC1_f[3..31][3072] FP32 */

#define DTCM_CACHE_WORDS  51200u      /* 204.8 KB -> ~9 KB stack margin below 256 KB DTCM */

static gpt2_layer_t g_layers[FSA_N_LAYERS];
static gpt2_model_t g_model;
static uint32_t     g_dtcm_param_cache[DTCM_CACHE_WORDS];
static float        g_v_scale[FSA_N_LAYERS];

/* 2 KB DTCM Symmetric GELU LUT: GELU_tanh(x) = max(0, x) + GELU_tanh(-|x|) */
typedef struct {
    float val;
    float slp;
} gelu_lut_entry_t;

static gelu_lut_entry_t g_gelu_lut[257];

/* FP32 residual stream (3,072 B) */
static float  g_res[FSA_D_MODEL];

/* 4-byte aligned for RV32I word-packed lw/sw */
static int8_t   g_ln[FSA_D_MODEL]       __attribute__((aligned(4)));
static int8_t   g_q[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t   g_k[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t   g_v[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t   g_attn[FSA_D_MODEL]     __attribute__((aligned(4)));
static int8_t   g_attn_chk[FSA_D_MODEL] __attribute__((aligned(4)));
static int8_t   g_p_all[FSA_D_MODEL]    __attribute__((aligned(4)));
static uint32_t g_scale_all[FSA_N_HEAD];
static int8_t   g_fc1[FSA_D_FF]         __attribute__((aligned(4)));

/* =========================================================================
 * Branchless RV32F Primitives + Zero-Div Symmetric GELU LUT
 * ========================================================================= */
static __attribute__((noinline, optimize("Os"))) void init_gelu_lut(void) {
    for (int k = 0; k < 256; k++) {
        double a  = (double)k / 64.0;
        double x  = -a;
        double u  = 0.7978845608028654 * (x + 0.044715 * x * x * x);
        double u2 = u * u;
        /* Pade [9/8] for tanh(u): exact to <1e-7 over [-5.5, 0] */
        double num = u * (34459425.0 + u2 * (4729725.0 + u2 * (135135.0 + u2 * (990.0 + u2))));
        double den = 34459425.0 + u2 * (16216200.0 + u2 * (945945.0 + u2 * (13860.0 + 45.0 * u2)));
        double t   = num / den;
        g_gelu_lut[k].val = (float)(0.5 * x * (1.0 + t));
    }
    g_gelu_lut[256].val = 0.0f;
    for (int k = 0; k < 256; k++) {
        g_gelu_lut[k].slp = g_gelu_lut[k + 1].val - g_gelu_lut[k].val;
    }
    g_gelu_lut[256].slp = 0.0f;
}

static inline float fast_gelu_f32(float x) {
    /* Exact identity: GELU_tanh(x) = max(0, x) + GELU_tanh(-|x|)
     * 256-bin DTCM LUT on [0, 4] (h = 1/64): max_abs_err = 7.0e-5, ZERO fdiv.s! */
#if defined(__riscv) && defined(__riscv_flen)
    float pos, a, u;
    int32_t idx;
    const float z   = 0.0f;
    const float s64 = 64.0f;
    const float lim = 256.0f;
    __asm__(
        "fmax.s   %0, %4, %5\n\t"
        "fabs.s   %1, %4\n\t"
        "fmul.s   %2, %1, %6\n\t"
        "fmin.s   %2, %2, %7\n\t"
        "fcvt.w.s %3, %2, rtz"
        : "=&f"(pos), "=&f"(a), "=&f"(u), "=r"(idx)
        : "f"(x), "f"(z), "f"(s64), "f"(lim)
    );
    float frac = u - (float)idx;
    return pos + (g_gelu_lut[idx].val + frac * g_gelu_lut[idx].slp);
#else
    float pos = (x > 0.0f) ? x : 0.0f;
    float a   = (x < 0.0f) ? -x : x;
    float u   = a * 64.0f;
    if (u > 256.0f) u = 256.0f;
    int idx = (int)u;
    float frac = u - (float)idx;
    return pos + (g_gelu_lut[idx].val + frac * g_gelu_lut[idx].slp);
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

static __attribute__((noinline)) void quant_f32_to_i8_fast(const float *src, int8_t *dst, int n, float inv) {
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
 * Fast FP32 Embed + Pre-Stat LayerNorm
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

static __attribute__((noinline)) float fast_layer_norm_f32_stats(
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
 * 2-Tier Param Cache (DTCM 204.8 KB + SRAM ~201 KB)
 * Prioritize LN params + bias_fc1 in 1-cycle DTCM for tightest FC1 Ping-Pong!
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

static __attribute__((noinline, optimize("Os"))) void gpt2_cache_params_to_dtcm(gpt2_model_t *m) {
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

    /* Put bias_fc1 into 1-cycle DTCM first (hottest Ping-Pong loop: 1,152 tiles/step) */
    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        L->bias_fc1  = (const int32_t *)cache_copy_u32(&dp, dend, &sp, L->bias_fc1, (size_t)L->d_ff * sizeof(int32_t));
    }
    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        L->bias_qkv  = (const int32_t *)cache_copy_u32(&dp, dend, &sp, L->bias_qkv,  3u * D * sizeof(int32_t));
        L->bias_proj = (const int32_t *)cache_copy_u32(&dp, dend, &sp, L->bias_proj,      D * sizeof(int32_t));
        L->bias_fc2  = (const int32_t *)cache_copy_u32(&dp, dend, &sp, L->bias_fc2,       D * sizeof(int32_t));
    }
}

/* =========================================================================
 * Fused M=1 FC + Ping-Pong Post-Ops (noinline prevents -O3 16x duplication in ITCM)
 * ========================================================================= */
static __attribute__((noinline)) void dyn_tile_accum_fast(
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

static __attribute__((noinline)) void dyn_tile_gelu_fast(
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

static __attribute__((noinline)) void dyn_tile_res_stats_fast(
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

static __attribute__((noinline)) void dyn_tile_quant_unit_fast(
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

/* =========================================================================
 * Wave 2 A3.2: DTCM-Hoisted Bias Tile Helpers for Batched Prefill (100% Bit-Exact)
 *   - Bias tile (32 words) is hoisted ONCE per N-tile onto 1-cycle DTCM stack before
 *     iterating over M_pref rows -> eliminates ~138M uncached SRAM bias reads +
 *     ~233M redundant fcvt.s.w / fmul.s across QKV, OutProj, FC1, FC2!
 *   - dyn_tile_res_stats_bf takes raw (float)bias[j] + bgain so GCC emits the EXACT
 *     same 2-FMA sequence (fmadd(src, gain, res) then fmadd(bias_raw, bgain, t)) as A3!
 * ========================================================================= */
static __attribute__((noinline)) void pref_hoist_bias_f(
    float *bias_f, const int32_t *bptr, float bgain)
{
    if (bptr) {
        for (int j = 0; j < 32; j += 4) {
            bias_f[j + 0] = (float)bptr[j + 0] * bgain;
            bias_f[j + 1] = (float)bptr[j + 1] * bgain;
            bias_f[j + 2] = (float)bptr[j + 2] * bgain;
            bias_f[j + 3] = (float)bptr[j + 3] * bgain;
        }
    } else {
        for (int j = 0; j < 32; j++) bias_f[j] = 0.0f;
    }
}

static __attribute__((noinline)) void pref_hoist_bias_raw(
    float *bias_raw, const int32_t *bptr)
{
    if (bptr) {
        for (int j = 0; j < 32; j += 4) {
            bias_raw[j + 0] = (float)bptr[j + 0];
            bias_raw[j + 1] = (float)bptr[j + 1];
            bias_raw[j + 2] = (float)bptr[j + 2];
            bias_raw[j + 3] = (float)bptr[j + 3];
        }
    } else {
        for (int j = 0; j < 32; j++) bias_raw[j] = 0.0f;
    }
}

static __attribute__((noinline)) void dyn_tile_accum_bf(
    uint32_t buf_addr, float *dst_f, const float *bias_f,
    float gain, float *maxabs_io)
{
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    float ma = *maxabs_io;
    for (int j = 0; j < 32; j += 4) {
        float r0 = (float)(int32_t)src[j + 0] * gain + bias_f[j + 0];
        float r1 = (float)(int32_t)src[j + 1] * gain + bias_f[j + 1];
        float r2 = (float)(int32_t)src[j + 2] * gain + bias_f[j + 2];
        float r3 = (float)(int32_t)src[j + 3] * gain + bias_f[j + 3];
        dst_f[j + 0] = r0; ma = fmax_abs_fast(ma, r0);
        dst_f[j + 1] = r1; ma = fmax_abs_fast(ma, r1);
        dst_f[j + 2] = r2; ma = fmax_abs_fast(ma, r2);
        dst_f[j + 3] = r3; ma = fmax_abs_fast(ma, r3);
    }
    *maxabs_io = ma;
}

static __attribute__((noinline)) void dyn_tile_gelu_bf(
    uint32_t buf_addr, float *dst_f, const float *bias_f,
    float gain, float *maxabs_io)
{
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    float ma = *maxabs_io;
    for (int j = 0; j < 32; j += 4) {
        float g0 = fast_gelu_f32((float)(int32_t)src[j + 0] * gain + bias_f[j + 0]);
        float g1 = fast_gelu_f32((float)(int32_t)src[j + 1] * gain + bias_f[j + 1]);
        float g2 = fast_gelu_f32((float)(int32_t)src[j + 2] * gain + bias_f[j + 2]);
        float g3 = fast_gelu_f32((float)(int32_t)src[j + 3] * gain + bias_f[j + 3]);
        dst_f[j + 0] = g0; ma = fmax_abs_fast(ma, g0);
        dst_f[j + 1] = g1; ma = fmax_abs_fast(ma, g1);
        dst_f[j + 2] = g2; ma = fmax_abs_fast(ma, g2);
        dst_f[j + 3] = g3; ma = fmax_abs_fast(ma, g3);
    }
    *maxabs_io = ma;
}

static __attribute__((noinline)) void dyn_tile_res_stats_bf(
    uint32_t buf_addr, float *res_tile, const float *bias_raw,
    float gain, float bgain, float *sum_io, float *sumsq_io)
{
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    float s  = *sum_io;
    float sq = *sumsq_io;
    for (int j = 0; j < 32; j += 4) {
        float v0 = res_tile[j + 0] + (float)(int32_t)src[j + 0] * gain + bias_raw[j + 0] * bgain;
        float v1 = res_tile[j + 1] + (float)(int32_t)src[j + 1] * gain + bias_raw[j + 1] * bgain;
        float v2 = res_tile[j + 2] + (float)(int32_t)src[j + 2] * gain + bias_raw[j + 2] * bgain;
        float v3 = res_tile[j + 3] + (float)(int32_t)src[j + 3] * gain + bias_raw[j + 3] * bgain;
        res_tile[j + 0] = v0;
        res_tile[j + 1] = v1;
        res_tile[j + 2] = v2;
        res_tile[j + 3] = v3;
        s  += (v0 + v1) + (v2 + v3);
        sq += (v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3);
    }
    *sum_io   = s;
    *sumsq_io = sq;
}

static __attribute__((noinline)) void dyn_tile_quant_unit_bf(
    uint32_t buf_addr, int8_t *out_tile, const float *bias_f,
    float gain)
{
    const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)buf_addr;
    uint32_t *o32 = (uint32_t *)out_tile;
    const float lo = -128.0f;
    const float hi =  127.0f;
    for (int j = 0; j < 32; j += 4) {
        uint32_t b0 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 0] * gain + bias_f[j + 0], lo, hi);
        uint32_t b1 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 1] * gain + bias_f[j + 1], lo, hi);
        uint32_t b2 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 2] * gain + bias_f[j + 2], lo, hi);
        uint32_t b3 = (uint8_t)q_i8_fast_hl((float)(int32_t)src[j + 3] * gain + bias_f[j + 3], lo, hi);
        o32[j >> 2] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

static inline int preload_a_m1(const int8_t *in_i8, int K) {
    uint32_t k_tiles = (uint32_t)(K / FSA_N);
#if FSA_V330
    uint32_t a_spad_base = fsa_v330_a_spad_base(k_tiles);
#else
    uint32_t a_spad_base = 64u;
#endif
    fsa_fc__copy(FSA_SRAM_PTR(FSA_FC_A_SRAM), (const volatile void *)in_i8, (size_t)K);
    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, FSA_FC_A_SRAM,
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

static __attribute__((noinline)) void fsa_wl_fc_res_stats(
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
#if FSA_V330
    const uint32_t n_slots     = fsa_v330_ring_slots(k_tiles);
    const uint32_t a_spad_base = n_slots * (uint32_t)FSA_N;
    const uint32_t bmax        = fsa_v330_batch_max(k_tiles);
    const uint32_t n_batches   = (n_tiles + bmax - 1u) / bmax;

    {
        uint32_t b0_n = (n_tiles < bmax) ? n_tiles : bmax;
        fsa_v330_launch_batch(fc->ddr_base, k_tiles, a_spad_base,
                              n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
    }
    for (uint32_t b = 1u; b < n_batches; b++) {
        uint32_t cur_base  = b * bmax;
        uint32_t cur_n     = n_tiles - cur_base;
        if (cur_n > bmax) cur_n = bmax;
        uint32_t prev_base = (b - 1u) * bmax;
        uint32_t cur_buf   = (b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        uint32_t prev_buf  = (b & 1u) ? FSA_V330_BUF0 : FSA_V330_BUF1;

        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return;
        }
        fsa_drain_cycles(32u);

        /* Fit-in-IQ Ping-Pong: emit entire cur batch + FENCE/ST_SRAM/STOP FIRST, THEN post-process prev */
        fsa_v330_launch_batch(fc->ddr_base + cur_base * nt_stride,
                              k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

        for (uint32_t j = 0u; j < bmax; j++) {
            uint32_t col = (prev_base + j) << 5;
            dyn_tile_res_stats_fast(prev_buf + (j << 7), res_io + col,
                                    bias ? (bias + col) : NULL, gain, bgain, &sum, &sumsq);
        }
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t last_b    = n_batches - 1u;
        uint32_t last_base = last_b * bmax;
        uint32_t last_n    = n_tiles - last_base;
        uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        for (uint32_t j = 0u; j < last_n; j++) {
            uint32_t col = (last_base + j) << 5;
            dyn_tile_res_stats_fast(last_buf + (j << 7), res_io + col,
                                    bias ? (bias + col) : NULL, gain, bgain, &sum, &sumsq);
        }
    }
#else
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
#endif
    *sum_out   = sum;
    *sumsq_out = sumsq;
}

static __attribute__((noinline)) float fsa_wl_fc_dyn_gelu(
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
#if FSA_V330
    const uint32_t n_slots     = fsa_v330_ring_slots(k_tiles);
    const uint32_t a_spad_base = n_slots * (uint32_t)FSA_N;
    const uint32_t bmax        = fsa_v330_batch_max(k_tiles);
    const uint32_t n_batches   = (n_tiles + bmax - 1u) / bmax;

    {
        uint32_t b0_n = (n_tiles < bmax) ? n_tiles : bmax;
        fsa_v330_launch_batch(fc->ddr_base, k_tiles, a_spad_base,
                              n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
    }
    for (uint32_t b = 1u; b < n_batches; b++) {
        uint32_t cur_base  = b * bmax;
        uint32_t cur_n     = n_tiles - cur_base;
        if (cur_n > bmax) cur_n = bmax;
        uint32_t prev_base = (b - 1u) * bmax;
        uint32_t cur_buf   = (b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        uint32_t prev_buf  = (b & 1u) ? FSA_V330_BUF0 : FSA_V330_BUF1;

        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return 1.0f;
        }
        fsa_drain_cycles(32u);

        /* Fit-in-IQ Ping-Pong: emit entire cur batch + FENCE/ST_SRAM/STOP FIRST, THEN GELU prev */
        fsa_v330_launch_batch(fc->ddr_base + cur_base * nt_stride,
                              k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

        for (uint32_t j = 0u; j < bmax; j++) {
            uint32_t col = (prev_base + j) << 5;
            dyn_tile_gelu_fast(prev_buf + (j << 7), gpt2__dyn_scratch + col,
                               bias ? (bias + col) : NULL, gain, bgain, &maxabs);
        }
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return 1.0f;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t last_b    = n_batches - 1u;
        uint32_t last_base = last_b * bmax;
        uint32_t last_n    = n_tiles - last_base;
        uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        for (uint32_t j = 0u; j < last_n; j++) {
            uint32_t col = (last_base + j) << 5;
            dyn_tile_gelu_fast(last_buf + (j << 7), gpt2__dyn_scratch + col,
                               bias ? (bias + col) : NULL, gain, bgain, &maxabs);
        }
    }
#else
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
#endif

    float sc_out = maxabs * (1.0f / 127.0f);
    if (!(sc_out > 0.0f)) sc_out = 1.0f;
    quant_f32_to_i8_fast(gpt2__dyn_scratch, out_i8, N, 1.0f / sc_out);
    return sc_out;
}

static __attribute__((noinline)) float fsa_wl_fc_dyn_qkv(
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
#if FSA_V330
    const uint32_t n_slots     = fsa_v330_ring_slots(k_tiles);
    const uint32_t a_spad_base = n_slots * (uint32_t)FSA_N;
    const uint32_t bmax        = fsa_v330_batch_max(k_tiles);
    const uint32_t n_batches   = (n_tiles + bmax - 1u) / bmax;

    {
        uint32_t b0_n = (n_tiles < bmax) ? n_tiles : bmax;
        fsa_v330_launch_batch(fc->ddr_base, k_tiles, a_spad_base,
                              n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
    }
    for (uint32_t b = 1u; b < n_batches; b++) {
        uint32_t cur_base  = b * bmax;
        uint32_t cur_n     = n_tiles - cur_base;
        if (cur_n > bmax) cur_n = bmax;
        uint32_t prev_base = (b - 1u) * bmax;
        uint32_t cur_buf   = (b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        uint32_t prev_buf  = (b & 1u) ? FSA_V330_BUF0 : FSA_V330_BUF1;

        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return 1.0f;
        }
        fsa_drain_cycles(32u);

        /* Fit-in-IQ Ping-Pong: emit entire cur batch + FENCE/ST_SRAM/STOP FIRST, THEN Q/K/V post-process prev */
        fsa_v330_launch_batch(fc->ddr_base + cur_base * nt_stride,
                              k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

        for (uint32_t j = 0u; j < bmax; j++) {
            uint32_t p = prev_base + j;
            uint32_t col = p << 5;
            uint32_t rbuf = prev_buf + (j << 7);
            const int32_t *bptr = bias ? (bias + col) : NULL;
            if (p < d_tiles) {
                dyn_tile_quant_unit_fast(rbuf, q_out + col, bptr, gain, bgain);
            } else if (p < 2u * d_tiles) {
                dyn_tile_quant_unit_fast(rbuf, k_out + (col - (uint32_t)D), bptr, gain, bgain);
            } else {
                dyn_tile_accum_fast(rbuf, gpt2__dyn_scratch + (col - 2u * (uint32_t)D),
                                    bptr, gain, bgain, &v_maxabs);
            }
        }
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return 1.0f;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t last_b    = n_batches - 1u;
        uint32_t last_base = last_b * bmax;
        uint32_t last_n    = n_tiles - last_base;
        uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        for (uint32_t j = 0u; j < last_n; j++) {
            uint32_t p = last_base + j;
            uint32_t col = p << 5;
            uint32_t rbuf = last_buf + (j << 7);
            const int32_t *bptr = bias ? (bias + col) : NULL;
            if (p < d_tiles) {
                dyn_tile_quant_unit_fast(rbuf, q_out + col, bptr, gain, bgain);
            } else if (p < 2u * d_tiles) {
                dyn_tile_quant_unit_fast(rbuf, k_out + (col - (uint32_t)D), bptr, gain, bgain);
            } else {
                dyn_tile_accum_fast(rbuf, gpt2__dyn_scratch + (col - 2u * (uint32_t)D),
                                    bptr, gain, bgain, &v_maxabs);
            }
        }
    }
#else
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
#endif

    if (pos == 0) {
        float m = v_maxabs * 1.5f;
        if (m < 0.25f) m = 0.25f;
        g_v_scale[l] = m * (1.0f / 127.0f);
    } else if (v_maxabs > g_v_scale[l] * 127.0f) {
        float new_sv = (v_maxabs * 1.25f) * (1.0f / 127.0f);
        float ratio  = g_v_scale[l] / new_sv;
        int n0 = (pos < FSA_KV_T0_SEQ) ? pos : FSA_KV_T0_SEQ;
        for (int h = 0; h < FSA_N_HEAD; h++) {
            uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
            volatile int8_t *vt0 = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + hoff);
            for (int d = 0; d < FSA_D_HEAD; d++) {
                volatile int8_t *row0 = vt0 + (d << 5);
                for (int k = 0; k < n0; k++) row0[k] = q_i8_fast((float)row0[k] * ratio);
            }
            if (pos > FSA_KV_T0_SEQ) {
                int n1 = pos - FSA_KV_T0_SEQ;
                volatile int8_t *vt1 = (volatile int8_t *)(uintptr_t)(DDR_KV_VT1_BASE + hoff);
                for (int d = 0; d < FSA_D_HEAD; d++) {
                    volatile int8_t *row1 = vt1 + (d << 5);
                    for (int k = 0; k < n1; k++) row1[k] = q_i8_fast((float)row1[k] * ratio);
                }
            }
        }
        g_v_scale[l] = new_sv;
    }
    quant_f32_to_i8_fast(gpt2__dyn_scratch, v_out, D, 1.0f / g_v_scale[l]);
    return g_v_scale[l];
}

/* =========================================================================
 * 2-Tile KV Cache Append (t0: SRAM pos 0..31; t1: DDR4 pos 32..63, 32-key stride)
 * ========================================================================= */
static inline void kv_append_2tile(int l, int pos, const int8_t *k_vec, const int8_t *v_vec) {
    const uint32_t *k32 = (const uint32_t *)k_vec;
    if (pos < FSA_KV_T0_SEQ) {
        for (int h = 0; h < FSA_N_HEAD; h++) {
            uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
            volatile uint32_t *kd = (volatile uint32_t *)(uintptr_t)(SRAM_KV_K_BASE + hoff + (uint32_t)pos * 64u);
            const uint32_t *ks = k32 + h * 16;
            for (int w = 0; w < 16; w++) kd[w] = ks[w];

            volatile int8_t *vd = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + hoff + (uint32_t)pos);
            const int8_t *vs = v_vec + h * FSA_D_HEAD;
            for (int d = 0; d < FSA_D_HEAD; d++) vd[d << 5] = vs[d];
        }
    } else {
        uint32_t p1 = (uint32_t)(pos - FSA_KV_T0_SEQ);
        for (int h = 0; h < FSA_N_HEAD; h++) {
            uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
            /* Store K1 in DDR4 as 2 contiguous 32x32 tiles (stride=32, no stride=64 on DDR4) */
            volatile uint32_t *kd_lo = (volatile uint32_t *)(uintptr_t)(DDR_KV_K1_BASE + hoff + p1 * 32u);
            volatile uint32_t *kd_hi = (volatile uint32_t *)(uintptr_t)(DDR_KV_K1_BASE + hoff + 1024u + p1 * 32u);
            const uint32_t *ks = k32 + h * 16;
            for (int w = 0; w < 8; w++) kd_lo[w] = ks[w];
            for (int w = 0; w < 8; w++) kd_hi[w] = ks[8 + w];

            volatile int8_t *vd = (volatile int8_t *)(uintptr_t)(DDR_KV_VT1_BASE + hoff + p1);
            const int8_t *vs = v_vec + h * FSA_D_HEAD;
            for (int d = 0; d < FSA_D_HEAD; d++) vd[d << 5] = vs[d];
        }
        __asm__ volatile("fence rw, rw" ::: "memory");
    }
}

/* =========================================================================
 * Real FSA Hardware FlashAttention (pos < 32)
 * ========================================================================= */
/* Shared non-inlined wrapper so fsa_attention_d64 is emitted ONCE in ITCM. */
static __attribute__((noinline)) int fsa_attn_d64_call(uint32_t hoff) {
    return fsa_attention_d64(
        SRAM_Q_TILE, 64u,
        SRAM_KV_K_BASE + hoff, 64u,
        SRAM_KV_VT_BASE + hoff,
        SRAM_OT_TILE,
        1, FSA_FC_SPINS);
}

static __attribute__((noinline)) void fsa_layer_attention(int l, int pos, const int8_t *q_vec, int8_t *attn_out) {
    const uint32_t *q32 = (const uint32_t *)q_vec;
    volatile uint32_t *q_dst = (volatile uint32_t *)(uintptr_t)(SRAM_Q_TILE + (uint32_t)pos * 64u);
    const volatile int32_t *ot = (const volatile int32_t *)(uintptr_t)SRAM_OT_TILE;

    for (int h = 0; h < FSA_N_HEAD; h++) {
        const uint32_t *qs = q32 + h * 16;
        for (int w = 0; w < 16; w++) q_dst[w] = qs[w];
        __asm__ volatile("fence rw, rw" ::: "memory");

        uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        int rc = fsa_attn_d64_call(hoff);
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
 * Bit-Exact FSA EXP2 PWL Helper (shared by FSA 2-tile Softmax & CPU ref)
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

/* =========================================================================
 * Opt #2 (Opt-A3): Real FSA Hardware 2-Tile Attention (pos = 32..63, 100% Bit-Exact)
 *   - 3 clean stop-fenced runs (k=0, k=1, Store C):
 *       * ZERO mixed SRAM+DDR4 concurrent DMA (fixes Call 3/4 cross-memory hazard)
 *       * ZERO mid-fence (stop=0) on small k_tiles=2 runs
 *       * Records (call_id, phase, l, h) + FSA STATE/ENQ/DEQ in mir[13..15] on timeout
 * ========================================================================= */
static volatile uint32_t g_dbg_loc = 0u;
static volatile uint32_t g_dbg_st  = 0u;
static volatile uint32_t g_dbg_deq = 0u;

static inline void fsa_record_timeout(uint32_t call_id, uint32_t phase, int l, int h) {
    g_dbg_loc = ((call_id & 0xFFu) << 24)
              | ((phase   & 0xFFu) << 16)
              | (((uint32_t)l & 0xFFu) << 8)
              | ((uint32_t)h & 0xFFu);
    g_dbg_st  = ((FSA_MMIO_READ(FSA_REG_ENQ_CNT) & 0xFFFFu) << 16)
              | (fsa_get_state() & 0xFFFFu);
    g_dbg_deq = FSA_MMIO_READ(FSA_REG_DEQ_CNT);
    fsa_fc_status = FSA_FC_ERR_TIMEOUT;
}

#if !FSA_V330
static __attribute__((noinline)) int fsa_m1_2ktile(
    uint32_t call_id, int l, int h,
    uint32_t a_spad_base, uint32_t w_lo, uint32_t w_hi,
    uint32_t w_row_stride, uint32_t out_buf)
{
    /* Phase 1: k = 0 -> AccRAM[0..31] (acc_zero = 1), stop-fenced */
    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, 0u, 1, w_lo,
                   FSA_I8_ROW_BYTES, w_row_stride, FSA_N,
                   fsa_sem_bits(0, 1, 0, 1, 1));
    fsa_push_matrix_s(FSA_MX_LOAD_STATIONARY, 31u, -1, 0, 0, 0, 0,
                      fsa_sem_bits(0, 1, 1, 1, 0), 0);
    fsa_push_matrix_s(FSA_MX_GEMM, a_spad_base, 0, FSA_MXF_DELAY_OUTPUT, 0u, 1, 1 /* acc_zero */,
                      fsa_sem_bits(1, 0, 0, 0, 0), 0);
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (fsa_poll_state(FSA_STATE_DONE, 20000000u)) {
        fsa_record_timeout(call_id, 1u, l, h);
        return -1;
    }
    fsa_drain_cycles(64u);

    /* Phase 2: k = 1 -> AccRAM[0..31] (accum), stop-fenced (never overlaps k=0 DMA) */
    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, 0u, 1, w_hi,
                   FSA_I8_ROW_BYTES, w_row_stride, FSA_N,
                   fsa_sem_bits(0, 1, 0, 1, 1));
    fsa_push_matrix_s(FSA_MX_LOAD_STATIONARY, 31u, -1, 0, 0, 0, 0,
                      fsa_sem_bits(0, 1, 1, 1, 0), 0);
    fsa_push_matrix_s(FSA_MX_GEMM, a_spad_base + 1u, 0, FSA_MXF_DELAY_OUTPUT, 0u, 1, 0 /* accum */,
                      fsa_sem_bits(1, 0, 0, 0, 0), 0);
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (fsa_poll_state(FSA_STATE_DONE, 20000000u)) {
        fsa_record_timeout(call_id, 2u, l, h);
        return -1;
    }
    fsa_drain_cycles(64u);

    /* Phase 3: Store C (AccRAM[0..7] -> out_buf), separate stop-fenced run (fsa_gemm_ktiles pattern) */
    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_ST_SRAM, 1, 0u, 1, out_buf,
                   FSA_I32_ROW_BYTES, FSA_I32_ROW_BYTES, 8u,
                   fsa_sem_bits(3, 0, 0, 1, 0));
    fsa_push_fence(1 /* stop */, 1 /* dma */, 1 /* matrix */);
    if (fsa_poll_state(FSA_STATE_DONE, 20000000u)) {
        fsa_record_timeout(call_id, 3u, l, h);
        return -1;
    }
    fsa_drain_cycles(64u);
    return 0;
}
#endif

static __attribute__((noinline)) void fsa_layer_attention_2tile(int l, int pos, const int8_t *q_vec, int8_t *attn_out) {
    const int n0    = FSA_KV_T0_SEQ;
    const int n1    = pos + 1 - FSA_KV_T0_SEQ;
    const int k_len = pos + 1;
    int32_t S[FSA_KV_MAX_SEQ];

#if FSA_V330
    /* V3.3.0-beta Batched 2-Tile Attention:
     *   Pass 2 (Score): 12 heads x 2 tiles (48 K-tiles = 486 words <= 512 rawInstQueue!)
     *                   -> 1 single FSA_START -> AccRAM[0..23] -> Store C(repeat=24 -> SRAM_OT_TILE)
     *   Pass 4 (Value): 12 heads x 2 tiles (48 K-tiles = 486 words <= 512)
     *                   -> 1 single FSA_START -> AccRAM[0..23] -> Store C(repeat=24 -> SRAM_OT_TILE)
     * Cuts 2-Tile Attention FSA launches from 144/layer down to 2/layer! */
    const uint32_t q_spad_base = fsa_v330_a_spad_base((uint32_t)(FSA_D_MODEL / FSA_N)); /* 128u */

    /* 1. Preload all 12 heads' Q vectors (768 B -> SPAD[128..151]) ONCE */
    if (preload_a_m1(q_vec, FSA_D_MODEL) != 0) return;

    /* 2. Single-run FSA Score for all 12 heads: Q @ K0^T -> Acc[2h], Q @ K1^T -> Acc[2h+1] */
    {
        uint32_t slot = 0u;
        fsa_v330_batch_begin(FSA_FC_SPINS);
        for (int h = 0; h < FSA_N_HEAD; h++) {
            uint32_t a_base  = q_spad_base + (uint32_t)(h << 1);
            uint32_t hoff    = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
            uint32_t k0_addr = SRAM_KV_K_BASE + hoff;
            uint32_t k1_addr = DDR_KV_K1_BASE + hoff;
            uint32_t acc0    = (uint32_t)(h << 1);
            uint32_t acc1    = acc0 + 1u;

            /* K0 (stride=64 in SRAM, 2 K-tiles -> Acc[2h]) */
            for (uint32_t k = 0u; k < 2u; k++) {
                uint32_t wsp = slot * (uint32_t)FSA_N;
                int      wsm = (int)(slot << 1);
                fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, wsp, 1, k0_addr + k * 32u,
                               FSA_I8_ROW_BYTES, 64u, FSA_N, fsa_sem_bits(wsm, 1, 0, 1, 1));
                fsa_push_matrix_s(FSA_MX_LOAD_SHADOW, wsp + FSA_N - 1u, -1, 0, 0, 0, 0,
                                  fsa_sem_bits(wsm, 1, 1, 1, 0), 0);
                fsa_push_matrix_s(FSA_MX_GEMM_M1_SWAP, a_base + k, 0, FSA_MXF_DELAY_OUTPUT,
                                  acc0, 0, (k == 0u), fsa_sem_bits(1, 0, 0, 0, 0), 0);
                slot = (slot + 1u) & 3u;
            }
            /* K1 (stride=32 in DDR4 -> coalesces to arlen=15, 2 K-tiles -> Acc[2h+1]) */
            for (uint32_t k = 0u; k < 2u; k++) {
                uint32_t wsp = slot * (uint32_t)FSA_N;
                int      wsm = (int)(slot << 1);
                fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, wsp, 1, k1_addr + k * 1024u,
                               FSA_I8_ROW_BYTES, 32u, FSA_N, fsa_sem_bits(wsm, 1, 0, 1, 1));
                fsa_push_matrix_s(FSA_MX_LOAD_SHADOW, wsp + FSA_N - 1u, -1, 0, 0, 0, 0,
                                  fsa_sem_bits(wsm, 1, 1, 1, 0), 0);
                fsa_push_matrix_s(FSA_MX_GEMM_M1_SWAP, a_base + k, 0, FSA_MXF_DELAY_OUTPUT,
                                  acc1, 0, (k == 0u), fsa_sem_bits(1, 0, 0, 0, 0), 0);
                slot = (slot + 1u) & 3u;
            }
        }
        fsa_v330_batch_end(24u, SRAM_OT_TILE);
        if (fsa_poll_state(FSA_STATE_DONE, 20000000u)) {
            fsa_record_timeout(1u, 1u, l, 0);
            return;
        }
        fsa_drain_cycles(32u);
    }

    for (int h = 0; h < FSA_N_HEAD; h++) {
        const volatile int32_t *b0 = (const volatile int32_t *)(uintptr_t)(SRAM_OT_TILE + (uint32_t)(h << 8));
        const volatile int32_t *b1 = (const volatile int32_t *)(uintptr_t)(SRAM_OT_TILE + (uint32_t)(h << 8) + 128u);

        int32_t rmax = (-2147483647 - 1);
        for (int k = 0; k < n0; k++) {
            int32_t v = b0[k];
            S[k] = v;
            if (v > rmax) rmax = v;
        }
        for (int k = 0; k < n1; k++) {
            int32_t v = b1[k];
            S[n0 + k] = v;
            if (v > rmax) rmax = v;
        }

        int8_t *ph = g_p_all + h * FSA_D_HEAD;
        int32_t L = 0;
        for (int k = 0; k < k_len; k++) {
            int64_t d64 = (int64_t)S[k] - (int64_t)rmax;
            if (d64 < -2147483648LL) d64 = -2147483648LL;
            if (d64 >  2147483647LL) d64 =  2147483647LL;
            int8_t pk = ref_exp2_p8((int32_t)d64);
            ph[k] = pk;
            L += (int32_t)pk;
        }
        for (int k = k_len; k < FSA_D_HEAD; k++) ph[k] = 0;

        uint32_t denom = (L == 0) ? 1u : (uint32_t)L;
        g_scale_all[h] = 16777216u / denom;
    }

    /* 3. Preload all 12 heads' P vectors (768 B -> SPAD[128..151]) ONCE */
    if (preload_a_m1(g_p_all, FSA_D_MODEL) != 0) return;

    /* 4. Single-run FSA Value for all 12 heads: [P0, P1] @ [V0; V1] -> Acc[0..23] -> SRAM_OT_TILE */
    {
        uint32_t slot = 0u;
        fsa_v330_batch_begin(FSA_FC_SPINS);
        for (int h = 0; h < FSA_N_HEAD; h++) {
            uint32_t a_base   = q_spad_base + (uint32_t)(h << 1);
            uint32_t hoff     = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
            uint32_t vt0_addr = SRAM_KV_VT_BASE + hoff;
            uint32_t vt1_addr = DDR_KV_VT1_BASE + hoff;
            uint32_t acc0     = (uint32_t)(h << 1);
            uint32_t acc1     = acc0 + 1u;

            /* d = 0..31 -> Acc[2h] */
            for (uint32_t k = 0u; k < 2u; k++) {
                uint32_t wsp  = slot * (uint32_t)FSA_N;
                int      wsm  = (int)(slot << 1);
                uint32_t vsrc = (k == 0u) ? vt0_addr : vt1_addr;
                fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, wsp, 1, vsrc,
                               FSA_I8_ROW_BYTES, 32u, FSA_N, fsa_sem_bits(wsm, 1, 0, 1, 1));
                fsa_push_matrix_s(FSA_MX_LOAD_SHADOW, wsp + FSA_N - 1u, -1, 0, 0, 0, 0,
                                  fsa_sem_bits(wsm, 1, 1, 1, 0), 0);
                fsa_push_matrix_s(FSA_MX_GEMM_M1_SWAP, a_base + k, 0, FSA_MXF_DELAY_OUTPUT,
                                  acc0, 0, (k == 0u), fsa_sem_bits(1, 0, 0, 0, 0), 0);
                slot = (slot + 1u) & 3u;
            }
            /* d = 32..63 -> Acc[2h+1] */
            for (uint32_t k = 0u; k < 2u; k++) {
                uint32_t wsp  = slot * (uint32_t)FSA_N;
                int      wsm  = (int)(slot << 1);
                uint32_t vsrc = (k == 0u) ? (vt0_addr + 1024u) : (vt1_addr + 1024u);
                fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, wsp, 1, vsrc,
                               FSA_I8_ROW_BYTES, 32u, FSA_N, fsa_sem_bits(wsm, 1, 0, 1, 1));
                fsa_push_matrix_s(FSA_MX_LOAD_SHADOW, wsp + FSA_N - 1u, -1, 0, 0, 0, 0,
                                  fsa_sem_bits(wsm, 1, 1, 1, 0), 0);
                fsa_push_matrix_s(FSA_MX_GEMM_M1_SWAP, a_base + k, 0, FSA_MXF_DELAY_OUTPUT,
                                  acc1, 0, (k == 0u), fsa_sem_bits(1, 0, 0, 0, 0), 0);
                slot = (slot + 1u) & 3u;
            }
        }
        fsa_v330_batch_end(24u, SRAM_OT_TILE);
        if (fsa_poll_state(FSA_STATE_DONE, 20000000u)) {
            fsa_record_timeout(3u, 1u, l, 0);
            return;
        }
        fsa_drain_cycles(32u);
    }

    for (int h = 0; h < FSA_N_HEAD; h++) {
        const volatile int32_t *b0 = (const volatile int32_t *)(uintptr_t)(SRAM_OT_TILE + (uint32_t)(h << 8));
        const volatile int32_t *b1 = (const volatile int32_t *)(uintptr_t)(SRAM_OT_TILE + (uint32_t)(h << 8) + 128u);
        int64_t sc64 = (int64_t)(int32_t)g_scale_all[h];
        int8_t *dst  = attn_out + h * FSA_D_HEAD;
        for (int d = 0; d < 32; d++) {
            int32_t o = (int32_t)((sc64 * (int64_t)b0[d]) >> 24);
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            dst[d] = (int8_t)o;
        }
        for (int d = 0; d < 32; d++) {
            int32_t o = (int32_t)((sc64 * (int64_t)b1[d]) >> 24);
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            dst[32 + d] = (int8_t)o;
        }
    }
#else
    const volatile int32_t *b0 = (const volatile int32_t *)(uintptr_t)FSA_OUT_BUF0;
    const volatile int32_t *b1 = (const volatile int32_t *)(uintptr_t)FSA_OUT_BUF1;

    /* 1. Preload all 12 heads' Q vectors (768 B -> SPAD[64..87]) ONCE */
    if (preload_a_m1(q_vec, FSA_D_MODEL) != 0) return;

    /* 2. FSA computes Q @ K0^T and Q @ K1^T -> CPU Softmax on <= 44 scores */
    for (int h = 0; h < FSA_N_HEAD; h++) {
        uint32_t a_base  = 64u + (uint32_t)(h << 1);
        uint32_t hoff    = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        uint32_t k0_addr = SRAM_KV_K_BASE + hoff;
        uint32_t k1_addr = DDR_KV_K1_BASE + hoff;

        if (fsa_m1_2ktile(1u, l, h, a_base, k0_addr, k0_addr + 32u,   64u, FSA_OUT_BUF0) != 0) return;
        if (fsa_m1_2ktile(2u, l, h, a_base, k1_addr, k1_addr + 1024u, 32u, FSA_OUT_BUF1) != 0) return;

        int32_t rmax = (-2147483647 - 1);
        for (int k = 0; k < n0; k++) {
            int32_t v = b0[k];
            S[k] = v;
            if (v > rmax) rmax = v;
        }
        for (int k = 0; k < n1; k++) {
            int32_t v = b1[k];
            S[n0 + k] = v;
            if (v > rmax) rmax = v;
        }

        int8_t *ph = g_p_all + h * FSA_D_HEAD;
        int32_t L = 0;
        for (int k = 0; k < k_len; k++) {
            int64_t d64 = (int64_t)S[k] - (int64_t)rmax;
            if (d64 < -2147483648LL) d64 = -2147483648LL;
            if (d64 >  2147483647LL) d64 =  2147483647LL;
            int8_t pk = ref_exp2_p8((int32_t)d64);
            ph[k] = pk;
            L += (int32_t)pk;
        }
        for (int k = k_len; k < FSA_D_HEAD; k++) ph[k] = 0;

        uint32_t denom = (L == 0) ? 1u : (uint32_t)L;
        g_scale_all[h] = 16777216u / denom;
    }

    /* 3. Preload all 12 heads' P vectors (768 B -> SPAD[64..87]) ONCE */
    if (preload_a_m1(g_p_all, FSA_D_MODEL) != 0) return;

    /* 4. FSA computes [P0, P1] @ [V0; V1] -> CPU scale & clamp on 64 ints */
    for (int h = 0; h < FSA_N_HEAD; h++) {
        uint32_t a_base   = 64u + (uint32_t)(h << 1);
        uint32_t hoff     = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        uint32_t vt0_addr = SRAM_KV_VT_BASE + hoff;
        uint32_t vt1_addr = DDR_KV_VT1_BASE + hoff;

        if (fsa_m1_2ktile(3u, l, h, a_base, vt0_addr,         vt1_addr,         32u, FSA_OUT_BUF0) != 0) return;
        if (fsa_m1_2ktile(4u, l, h, a_base, vt0_addr + 1024u, vt1_addr + 1024u, 32u, FSA_OUT_BUF1) != 0) return;

        int64_t sc64 = (int64_t)(int32_t)g_scale_all[h];
        int8_t *dst  = attn_out + h * FSA_D_HEAD;
        for (int d = 0; d < 32; d++) {
            int32_t o = (int32_t)((sc64 * (int64_t)b0[d]) >> 24);
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            dst[d] = (int8_t)o;
        }
        for (int d = 0; d < 32; d++) {
            int32_t o = (int32_t)((sc64 * (int64_t)b1[d]) >> 24);
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            dst[32 + d] = (int8_t)o;
        }
    }
#endif
}

/* =========================================================================
 * CPU Golden Reference Attention (used ONLY for one-shot bit-exact self-verify)
 * ========================================================================= */
static __attribute__((noinline, optimize("Os"))) void cpu_layer_attention_2tile(int l, int pos, const int8_t *q_vec, int8_t *attn_out) {
    const int k_len = pos + 1;
    const int n0    = (k_len < FSA_KV_T0_SEQ) ? k_len : FSA_KV_T0_SEQ;
    const int n1    = k_len - n0;
    int32_t S[FSA_KV_MAX_SEQ];
    int8_t  P[FSA_KV_MAX_SEQ];

    for (int h = 0; h < FSA_N_HEAD; h++) {
        uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        const int8_t *K0  = (const int8_t *)(uintptr_t)(SRAM_KV_K_BASE  + hoff);
        const int8_t *Vt0 = (const int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + hoff);
        const int8_t *K1  = (const int8_t *)(uintptr_t)(DDR_KV_K1_BASE  + hoff);
        const int8_t *Vt1 = (const int8_t *)(uintptr_t)(DDR_KV_VT1_BASE + hoff);
        const int8_t *qh  = q_vec + h * FSA_D_HEAD;
        int8_t *dst       = attn_out + h * FSA_D_HEAD;

        int32_t rmax = (-2147483647 - 1);
        for (int k = 0; k < n0; k++) {
            const int8_t *kr = K0 + k * FSA_D_HEAD;
            int32_t dot = 0;
            for (int d = 0; d < FSA_D_HEAD; d += 4) {
                dot += (int32_t)qh[d + 0] * (int32_t)kr[d + 0]
                     + (int32_t)qh[d + 1] * (int32_t)kr[d + 1]
                     + (int32_t)qh[d + 2] * (int32_t)kr[d + 2]
                     + (int32_t)qh[d + 3] * (int32_t)kr[d + 3];
            }
            S[k] = dot;
            if (dot > rmax) rmax = dot;
        }
        for (int k = 0; k < n1; k++) {
            const int8_t *kr0 = K1 + k * 32;
            const int8_t *kr1 = K1 + 1024 + k * 32;
            int32_t dot = 0;
            for (int d = 0; d < 32; d += 4) {
                dot += (int32_t)qh[d + 0] * (int32_t)kr0[d + 0]
                     + (int32_t)qh[d + 1] * (int32_t)kr0[d + 1]
                     + (int32_t)qh[d + 2] * (int32_t)kr0[d + 2]
                     + (int32_t)qh[d + 3] * (int32_t)kr0[d + 3];
            }
            for (int d = 0; d < 32; d += 4) {
                dot += (int32_t)qh[32 + d + 0] * (int32_t)kr1[d + 0]
                     + (int32_t)qh[32 + d + 1] * (int32_t)kr1[d + 1]
                     + (int32_t)qh[32 + d + 2] * (int32_t)kr1[d + 2]
                     + (int32_t)qh[32 + d + 3] * (int32_t)kr1[d + 3];
            }
            S[n0 + k] = dot;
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
            const int8_t *vr0 = Vt0 + (d << 5);
            int32_t acc = 0;
            for (int k = 0; k < n0; k++) acc += (int32_t)P[k] * (int32_t)vr0[k];
            if (n1 > 0) {
                const int8_t *vr1 = Vt1 + (d << 5);
                for (int k = 0; k < n1; k++) acc += (int32_t)P[n0 + k] * (int32_t)vr1[k];
            }
            int32_t o = (int32_t)(((int64_t)(int32_t)scale * (int64_t)acc) >> 24);
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            dst[d] = (int8_t)o;
        }
    }
}

/* =========================================================================
 * Single-Token Forward Step with 64-bit Per-Stage Profiling
 * ========================================================================= */
typedef struct {
    uint64_t embed;
    uint64_t gemm;
    uint64_t attn_fsa;
    uint64_t attn_2tile;
    uint64_t nonlin;
    uint64_t lnf;
    uint64_t head;
    uint64_t total;
} step_prof_t;

static int run_token_step_mdsl(
    const gpt2_model_t *m, int token_id, int pos,
    int run_lm_head, int verify_vs_cpu, uint32_t *max_err_out,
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
        kv_append_2tile(l, pos, g_k, g_v);
        if (pos < FSA_KV_T0_SEQ) {
            fsa_layer_attention(l, pos, g_q, g_attn);
            p->attn_fsa += rdcycle64() - t0;
        } else {
            fsa_layer_attention_2tile(l, pos, g_q, g_attn);
            p->attn_2tile += rdcycle64() - t0;
        }
        if (fsa_fc_status != 0) return -1;

        if (verify_vs_cpu && max_err_out) {
            cpu_layer_attention_2tile(l, pos, g_q, g_attn_chk);
            for (int i = 0; i < D; i++) {
                int32_t diff = (int32_t)g_attn[i] - (int32_t)g_attn_chk[i];
                if (diff < 0) diff = -diff;
                if ((uint32_t)diff > *max_err_out) *max_err_out = (uint32_t)diff;
            }
        }

        /* Fused Proj + FP32 Res1 + LN2 stats */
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

        /* Fused FC1 + Zero-Div DTCM Symmetric GELU LUT */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc1.data;
        fc.K = D; fc.N = DF; fc.scale = L->w_fc1.scale;
        float sc_gelu = fsa_wl_fc_dyn_gelu(&fc, g_ln, g_fc1, D, DF, L->bias_fc1, sc_ln2, sc_act);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* Fused FC2 + FP32 Res2 + next LN1/FinalLN stats */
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

#if FSA_BATCHED_PREFILL
/* =========================================================================
 * Wave 2 (A3 — Opt-B): Bit-Exact Batched Prefill (M_pref = min(plen, 32))
 *   - Keeps per-row dynamic quantization (scale_x[m] = maxabs(x[m])/127.0f),
 *     exact IEEE-754 summation order, and exact sequential g_v_scale[l] replay
 *     -> 100% BIT-EXACT vs running run_token_step_mdsl() for pos = 0..M_pref-1!
 *   - All 48 FC layers run M=32 GEMM (1 weight DMA per K-tile shared across M_pref tokens),
 *     with K-tiled X_q in PREF_XQ_SRAM (128B coalesced bursts on BOTH DDR4 W and SRAM A).
 *   - All 12 Attention layers run 12-head Batched Causal FlashAttention (fsa_attention_d64)
 *     in ONE 12-call sweep per layer (instead of M_pref x 12 calls).
 *   - Final LN + LM-Head runs ONLY on the last prompt token (m = M_pref - 1) when plen <= 32.
 * ========================================================================= */
/* Row m=0 uses dead 1-cycle DTCM g_res[768] (3 KB); rows m=1..31 use PREF_RES_SRAM */
static inline float *pref_res_row(int m) {
    if (m == 0) return g_res;
    return (float *)(uintptr_t)(PREF_RES_SRAM + (uint32_t)(m - 1) * (uint32_t)(FSA_D_MODEL * 4));
}

static inline int8_t *pref_q_row(int m) {
    return (int8_t *)(uintptr_t)(PREF_Q_SRAM + (uint32_t)m * (uint32_t)FSA_D_MODEL);
}

/* Hybrid V_f row pointer (layer l):
 *   m=0..3  : 1-cycle DTCM gpt2__dyn_scratch (12 KB)
 *   m=4..27 : On-chip SRAM PREF_VF_SRAM (72 KB)
 *   m=28..31: Dead future SRAM_KV_VT_BASE layer (l+1) when l < 11 (eliminates 92% V_f DDR4 spill!), DDR4 only at l==11 */
static inline float *pref_vf_row(int l, int m) {
    if (m < 4)  return gpt2__dyn_scratch + m * FSA_D_MODEL;
    if (m < 28) return (float *)(uintptr_t)(PREF_VF_SRAM + (uint32_t)(m - 4) * (uint32_t)(FSA_D_MODEL * 4));
    if (l < (FSA_N_LAYERS - 1)) {
        return (float *)(uintptr_t)(SRAM_KV_VT_BASE + (uint32_t)(l + 1) * 24576u
                                    + (uint32_t)(m - 28) * (uint32_t)(FSA_D_MODEL * 4));
    }
    return (float *)(uintptr_t)(DDR_PREF_VF_BASE + (uint32_t)(m - 28) * (uint32_t)(FSA_D_MODEL * 4));
}

/* Wave 2 A3.2: 1-Pass Future-KV On-Chip SRAM Borrowing for FC1_f (ZERO extra GEMM/GELU, ~82% DDR4 spill eliminated!):
 *   - During layer l of Batched Prefill, K_cache[l+1..11] and Vt_cache[l+1..11] are 100% dead
 *     (never read until written by layers l+1..11; l==11 uses 0 KV SRAM so Decode KV cache is untouched).
 *   - m == 0                  : 1-cycle DTCM gpt2__dyn_scratch (12 KB)
 *   - m == 1..2               : On-chip SRAM PREF_Q_SRAM (24 KB, dead after Step 3 Attn)
 *   - m == 3..3+k_rows-1      : Dead future SRAM_KV_K_BASE[l+1..11] (k_rows = 2*(11-l) rows x 12 KB)
 *   - m == 3+k_rows..3+2k-1   : Dead future SRAM_KV_VT_BASE[l+1..11] (k_rows rows x 12 KB)
 *   - remainder (l>=5 large m): DDR_PREF_FC1F_BASE (DDR4 fallback) */
static inline float *pref_fc1f_row(int l, int m) {
    if (m == 0) return gpt2__dyn_scratch;
    if (m < 3)  return (float *)(uintptr_t)(PREF_Q_SRAM + (uint32_t)(m - 1) * (uint32_t)(FSA_D_FF * 4));
    int k_rows = 2 * (FSA_N_LAYERS - 1 - l);
    int rem = m - 3;
    if (rem < k_rows) {
        return (float *)(uintptr_t)(SRAM_KV_K_BASE + (uint32_t)(l + 1) * 24576u
                                    + (uint32_t)rem * (uint32_t)(FSA_D_FF * 4));
    }
    rem -= k_rows;
    if (rem < k_rows) {
        return (float *)(uintptr_t)(SRAM_KV_VT_BASE + (uint32_t)(l + 1) * 24576u
                                    + (uint32_t)rem * (uint32_t)(FSA_D_FF * 4));
    }
    rem -= k_rows;
    return (float *)(uintptr_t)(DDR_PREF_FC1F_BASE + (uint32_t)rem * (uint32_t)(FSA_D_FF * 4));
}

/* Pack one row m of length (k_tiles * 32) INT8 into K-tiled PREF_XQ_SRAM:
 * tile k, row m starts at PREF_XQ_SRAM + (k << 10) + (m << 5) (32 B = 8 contiguous words). */
static __attribute__((noinline)) void pref_pack_row_ktiled(int m, const int8_t *row_i8, uint32_t k_tiles) {
    const uint32_t *s32 = (const uint32_t *)row_i8;
    uint32_t base = PREF_XQ_SRAM + ((uint32_t)m << 5);
    for (uint32_t k = 0u; k < k_tiles; k++) {
        volatile uint32_t *d = (volatile uint32_t *)(uintptr_t)(base + (k << 10));
        for (int w = 0; w < 8; w++) d[w] = s32[w];
        s32 += 8;
    }
}

/* Quantize FP32 row m of length (k_tiles * 32) directly into K-tiled PREF_XQ_SRAM */
static __attribute__((noinline)) void pref_quant_row_to_ktiled(int m, const float *src, uint32_t k_tiles, float inv) {
    const float lo = -128.0f;
    const float hi =  127.0f;
    uint32_t base = PREF_XQ_SRAM + ((uint32_t)m << 5);
    for (uint32_t k = 0u; k < k_tiles; k++) {
        volatile uint32_t *d32 = (volatile uint32_t *)(uintptr_t)(base + (k << 10));
        for (int i = 0; i < 8; i++) {
            uint32_t b0 = (uint8_t)q_i8_fast_hl(src[0] * inv, lo, hi);
            uint32_t b1 = (uint8_t)q_i8_fast_hl(src[1] * inv, lo, hi);
            uint32_t b2 = (uint8_t)q_i8_fast_hl(src[2] * inv, lo, hi);
            uint32_t b3 = (uint8_t)q_i8_fast_hl(src[3] * inv, lo, hi);
            d32[i] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            src += 4;
        }
    }
}

/* Flush 1..4 quantized V rows staged in dead DTCM g_fc1[] to SRAM_KV_VT_BASE.
 * Uses 32-bit word-packed sw (4x fewer uncached SRAM writes) when q_cnt == 4 and (q_base & 3) == 0. */
static __attribute__((noinline)) void pref_flush_vt_buf(int l, int q_base, int q_cnt) {
    if (q_cnt == 4 && ((q_base & 3) == 0)) {
        const int8_t *v0 = g_fc1;
        const int8_t *v1 = g_fc1 + FSA_D_MODEL;
        const int8_t *v2 = g_fc1 + 2 * FSA_D_MODEL;
        const int8_t *v3 = g_fc1 + 3 * FSA_D_MODEL;
        for (int h = 0; h < FSA_N_HEAD; h++) {
            uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
            volatile uint32_t *vd32 = (volatile uint32_t *)(uintptr_t)(SRAM_KV_VT_BASE + hoff + (uint32_t)q_base);
            int hd = h * FSA_D_HEAD;
            for (int d = 0; d < FSA_D_HEAD; d++) {
                uint32_t w = ((uint32_t)(uint8_t)v0[hd + d])
                           | (((uint32_t)(uint8_t)v1[hd + d]) << 8)
                           | (((uint32_t)(uint8_t)v2[hd + d]) << 16)
                           | (((uint32_t)(uint8_t)v3[hd + d]) << 24);
                vd32[d << 3] = w;
            }
        }
    } else {
        for (int k = 0; k < q_cnt; k++) {
            const int8_t *vs_all = g_fc1 + k * FSA_D_MODEL;
            uint32_t col_m = (uint32_t)(q_base + k);
            for (int h = 0; h < FSA_N_HEAD; h++) {
                uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
                volatile int8_t *vd = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + hoff + col_m);
                const int8_t *vs = vs_all + h * FSA_D_HEAD;
                for (int d = 0; d < FSA_D_HEAD; d++) vd[d << 5] = vs[d];
            }
        }
    }
}

static __attribute__((noinline)) int pref_wait_m32_done(void) {
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return -1;
    }
    fsa_drain_cycles(64u);
    return 0;
}

/* Batched FlashAttention (d_head=64, causal=1) for rows m in [m_start, m_end).
 * Writes clamped INT8 attention output directly into K-tiled PREF_XQ_SRAM (24 K-tiles). */
static __attribute__((noinline)) int pref_run_attn_range(
    int l, int m_start, int m_end, int M_pref,
    float *sc_attn_out, float cur_v_scale,
    int verify_vs_cpu, uint32_t *max_err_out)
{
    const volatile int32_t *ot = (const volatile int32_t *)(uintptr_t)SRAM_OT_TILE;

    for (int m = m_start; m < m_end; m++) sc_attn_out[m] = cur_v_scale;

    /* Zero SRAM_Q_TILE ONCE before the 12-head loop (instead of 12x per call) */
    {
        volatile uint32_t *q0 = (volatile uint32_t *)(uintptr_t)SRAM_Q_TILE;
        for (int i = 0; i < 512; i++) q0[i] = 0u;
    }

    for (int h = 0; h < FSA_N_HEAD; h++) {
        for (int m = m_start; m < m_end; m++) {
            volatile uint32_t *q_dst = (volatile uint32_t *)(uintptr_t)(SRAM_Q_TILE + (uint32_t)m * 64u);
            const uint32_t *qs = (const uint32_t *)(pref_q_row(m) + h * FSA_D_HEAD);
            for (int w = 0; w < 16; w++) q_dst[w] = qs[w];
        }
        __asm__ volatile("fence rw, rw" ::: "memory");

        uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        if (fsa_attn_d64_call(hoff) != 0) {
            fsa_fc_status = 4;
            return -1;
        }

        /* Pack 4 clamped bytes into 1 aligned 32-bit sw (4x fewer uncached SRAM writes!) */
        uint32_t t0_base = PREF_XQ_SRAM + ((uint32_t)(h << 1) << 10);
        for (int m = m_start; m < m_end; m++) {
            for (int half = 0; half < 2; half++) {
                volatile uint32_t *dst32 = (volatile uint32_t *)(uintptr_t)(
                    t0_base + ((uint32_t)half << 10) + ((uint32_t)m << 5));
                int d_off = half << 5;
                for (int j = 0; j < 32; j += 4) {
                    int32_t v0 = ot[((d_off + j + 0) << 5) + m];
                    int32_t v1 = ot[((d_off + j + 1) << 5) + m];
                    int32_t v2 = ot[((d_off + j + 2) << 5) + m];
                    int32_t v3 = ot[((d_off + j + 3) << 5) + m];
                    if (v0 >  127) v0 =  127; else if (v0 < -128) v0 = -128;
                    if (v1 >  127) v1 =  127; else if (v1 < -128) v1 = -128;
                    if (v2 >  127) v2 =  127; else if (v2 < -128) v2 = -128;
                    if (v3 >  127) v3 =  127; else if (v3 < -128) v3 = -128;
                    dst32[j >> 2] = ((uint32_t)(uint8_t)(int8_t)v0)
                                  | (((uint32_t)(uint8_t)(int8_t)v1) << 8)
                                  | (((uint32_t)(uint8_t)(int8_t)v2) << 16)
                                  | (((uint32_t)(uint8_t)(int8_t)v3) << 24);
                }
            }
        }
    }

    /* Optional one-shot CPU golden verification on last prefill token (ci == 0) */
    if (verify_vs_cpu && max_err_out && m_end == M_pref) {
        int m_last = M_pref - 1;
        cpu_layer_attention_2tile(l, m_last, pref_q_row(m_last), g_attn_chk);
        for (int k = 0; k < (FSA_D_MODEL / FSA_N); k++) {
            const volatile int8_t *got = (const volatile int8_t *)(uintptr_t)(
                PREF_XQ_SRAM + ((uint32_t)k << 10) + ((uint32_t)m_last << 5));
            for (int j = 0; j < FSA_N; j++) {
                int32_t diff = (int32_t)got[j] - (int32_t)g_attn_chk[(k << 5) + j];
                if (diff < 0) diff = -diff;
                if ((uint32_t)diff > *max_err_out) *max_err_out = (uint32_t)diff;
            }
        }
    }
    return 0;
}

/* Batched M=32 FC + FP32 Residual Add + Next LN (sum, sumsq) for OutProj (K=768) & FC2 (K=3072) */
static __attribute__((noinline)) int pref_fc_m32_res_stats(
    int M_pref, const fc_layer_t *fc, int K, int N, const int32_t *bias,
    const float *sc_in_dyn, float sc_act_static,
    float *sum_out, float *sumsq_out)
{
    const uint32_t k_tiles   = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles   = (uint32_t)(N / FSA_N);
    const uint32_t nt_stride = k_tiles << 10;
    const float    w_scale   = fc->scale;
    const float    bgain     = sc_act_static * w_scale;
    float bias_raw[FSA_N]; /* 128 B in 1-cycle DTCM stack */

    for (int m = 0; m < M_pref; m++) {
        sum_out[m]   = 0.0f;
        sumsq_out[m] = 0.0f;
    }

    fsa_v330_launch_gemm_m32(fc->ddr_base, PREF_XQ_SRAM, k_tiles, PREF_C_BUF0, FSA_FC_SPINS);
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (pref_wait_m32_done() != 0) return -1;
        uint32_t cur_buf  = (nt & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
        uint32_t prev_buf = (nt & 1u) ? PREF_C_BUF0 : PREF_C_BUF1;
        fsa_v330_launch_gemm_m32(fc->ddr_base + nt * nt_stride, PREF_XQ_SRAM, k_tiles, cur_buf, FSA_FC_SPINS);

        uint32_t col = (nt - 1u) << 5;
        pref_hoist_bias_raw(bias_raw, bias ? (bias + col) : NULL);
        for (int m = 0; m < M_pref; m++) {
            dyn_tile_res_stats_bf(prev_buf + ((uint32_t)m << 7),
                                  pref_res_row(m) + col, bias_raw,
                                  sc_in_dyn[m] * w_scale, bgain,
                                  &sum_out[m], &sumsq_out[m]);
        }
    }
    if (pref_wait_m32_done() != 0) return -1;
    {
        uint32_t last = n_tiles - 1u;
        uint32_t last_buf = (last & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
        uint32_t col = last << 5;
        pref_hoist_bias_raw(bias_raw, bias ? (bias + col) : NULL);
        for (int m = 0; m < M_pref; m++) {
            dyn_tile_res_stats_bf(last_buf + ((uint32_t)m << 7),
                                  pref_res_row(m) + col, bias_raw,
                                  sc_in_dyn[m] * w_scale, bgain,
                                  &sum_out[m], &sumsq_out[m]);
        }
    }
    return 0;
}

/* Wave 2 A3.2: 1-Pass Batched M=32 FC1 + Future-KV SRAM Borrowing + DTCM Bias Hoisting
 *   - 1 PASS ONLY (ZERO extra GEMMs, ZERO extra GELU evaluations!)
 *   - ~82% of FC1_f rows stay on-chip (DTCM + PREF_Q_SRAM + dead future K/Vt[l+1..11])
 *   - bias_f[32] hoisted once per N-tile onto 1-cycle DTCM stack (100% IEEE-754 bit-exact) */
static __attribute__((noinline)) int pref_fc_m32_dyn_gelu(
    int l, int M_pref, const fc_layer_t *fc, int K, int N, const int32_t *bias,
    const float *sc_in_dyn, float sc_act_static, float *sc_out_arr)
{
    const uint32_t k_tiles   = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles   = (uint32_t)(N / FSA_N);
    const uint32_t nt_stride = k_tiles << 10;
    const float    w_scale   = fc->scale;
    const float    bgain     = sc_act_static * w_scale;
    float  maxabs[FSA_N];
    float  bias_f[FSA_N];
    float *fc1_ptrs[FSA_N];

    for (int m = 0; m < M_pref; m++) {
        maxabs[m]   = 0.0f;
        fc1_ptrs[m] = pref_fc1f_row(l, m);
    }

    fsa_v330_launch_gemm_m32(fc->ddr_base, PREF_XQ_SRAM, k_tiles, PREF_C_BUF0, FSA_FC_SPINS);
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (pref_wait_m32_done() != 0) return -1;
        uint32_t cur_buf  = (nt & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
        uint32_t prev_buf = (nt & 1u) ? PREF_C_BUF0 : PREF_C_BUF1;
        fsa_v330_launch_gemm_m32(fc->ddr_base + nt * nt_stride, PREF_XQ_SRAM, k_tiles, cur_buf, FSA_FC_SPINS);

        uint32_t col = (nt - 1u) << 5;
        pref_hoist_bias_f(bias_f, bias ? (bias + col) : NULL, bgain);
        for (int m = 0; m < M_pref; m++) {
            dyn_tile_gelu_bf(prev_buf + ((uint32_t)m << 7),
                             fc1_ptrs[m] + col, bias_f,
                             sc_in_dyn[m] * w_scale, &maxabs[m]);
        }
    }
    if (pref_wait_m32_done() != 0) return -1;
    {
        uint32_t last = n_tiles - 1u;
        uint32_t last_buf = (last & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
        uint32_t col = last << 5;
        pref_hoist_bias_f(bias_f, bias ? (bias + col) : NULL, bgain);
        for (int m = 0; m < M_pref; m++) {
            dyn_tile_gelu_bf(last_buf + ((uint32_t)m << 7),
                             fc1_ptrs[m] + col, bias_f,
                             sc_in_dyn[m] * w_scale, &maxabs[m]);
        }
    }

    /* Quantize each token's FC1 GELU output directly into K-tiled PREF_XQ_SRAM (96 K-tiles) */
    for (int m = 0; m < M_pref; m++) {
        float sc_out = maxabs[m] * (1.0f / 127.0f);
        if (!(sc_out > 0.0f)) sc_out = 1.0f;
        sc_out_arr[m] = sc_out;
        pref_quant_row_to_ktiled(m, fc1_ptrs[m], n_tiles, 1.0f / sc_out);
    }
    return 0;
}

/* Helper to process one finished QKV M=32 tile (p in 0..71) across all M_pref rows */
static __attribute__((noinline)) void pref_qkv_post_tile(
    int l, int M_pref, uint32_t p, uint32_t d_tiles, uint32_t buf_addr,
    const int32_t *bias, const float *sc_ln1, float w_scale, float bgain,
    float *v_maxabs)
{
    uint32_t col = p << 5;
    float bias_f[FSA_N];
    pref_hoist_bias_f(bias_f, bias ? (bias + col) : NULL, bgain);
    if (p < d_tiles) {
        for (int m = 0; m < M_pref; m++) {
            dyn_tile_quant_unit_bf(buf_addr + ((uint32_t)m << 7),
                                   pref_q_row(m) + col, bias_f,
                                   sc_ln1[m] * w_scale);
        }
    } else if (p < 2u * d_tiles) {
        /* Write K directly into SRAM_KV_K_BASE (zero intermediate K buffer!) */
        uint32_t kcol = col - (uint32_t)FSA_D_MODEL;
        uint32_t h    = kcol >> 6;
        uint32_t half = kcol & 32u;
        uint32_t kbase = SRAM_KV_K_BASE + (uint32_t)(l * FSA_N_HEAD + (int)h) * 2048u + half;
        for (int m = 0; m < M_pref; m++) {
            dyn_tile_quant_unit_bf(buf_addr + ((uint32_t)m << 7),
                                   (int8_t *)(uintptr_t)(kbase + (uint32_t)m * 64u), bias_f,
                                   sc_ln1[m] * w_scale);
        }
    } else {
        uint32_t vcol = col - 2u * (uint32_t)FSA_D_MODEL;
        for (int m = 0; m < M_pref; m++) {
            dyn_tile_accum_bf(buf_addr + ((uint32_t)m << 7),
                              pref_vf_row(l, m) + vcol, bias_f,
                              sc_ln1[m] * w_scale, &v_maxabs[m]);
        }
    }
}

/* Complete Batched Prefill for pos = 0 .. M_pref-1 (M_pref <= 32) */
static __attribute__((noinline)) int run_prefill_batched_mdsl(
    const gpt2_model_t *m_model, const uint16_t *pids, int M_pref,
    int run_lm_head, int verify_vs_cpu, uint32_t *max_err_out,
    step_prof_t *p)
{
    const int D  = m_model->d_model;
    const int DF = m_model->layers[0].d_ff;
    const uint32_t k_tiles_d = (uint32_t)(D / FSA_N);   /* 24 */
    const uint32_t d_tiles   = (uint32_t)(D / FSA_N);   /* 24 */
    const uint32_t qkv_tiles = 3u * d_tiles;            /* 72 */
    const uint32_t qkv_stride = k_tiles_d << 10;

    float sum_f[FSA_N], sumsq_f[FSA_N];
    float sc_a[FSA_N], sc_b[FSA_N], v_maxabs[FSA_N];

    uint64_t t_pref0 = rdcycle64();

    /* 0. Batched Embed for m = 0..M_pref-1 */
    uint64_t t0 = rdcycle64();
    for (int m = 0; m < M_pref; m++) {
        fast_embed_f32_stats(m_model, (int)pids[m], m, pref_res_row(m), &sum_f[m], &sumsq_f[m]);
    }
    p->embed += rdcycle64() - t0;

    for (int l = 0; l < m_model->n_layers; l++) {
        const gpt2_layer_t *L = &m_model->layers[l];
        float sc_act = L->scale_act;
        fc_layer_t fc;

        /* 1. Batched LN1 -> K-tiled PREF_XQ_SRAM (24 KB; rows m>=M_pref never read from GEMM C) */
        t0 = rdcycle64();
        for (int m = 0; m < M_pref; m++) {
            sc_a[m] = fast_layer_norm_f32_stats(pref_res_row(m), g_ln, D,
                                                L->ln1_gamma, L->ln1_beta, sum_f[m], sumsq_f[m]);
            pref_pack_row_ktiled(m, g_ln, k_tiles_d);
        }
        p->nonlin += rdcycle64() - t0;

        /* 2. Batched M=32 QKV GEMM (72 N-tiles -> Q in PREF_Q_SRAM, K in SRAM_KV_K_BASE, V_f in hybrid buf) */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_qkv.data;
        fc.K = D; fc.N = 3 * D; fc.scale = L->w_qkv.scale;
        {
            const float w_scale = fc.scale;
            const float bgain   = sc_act * w_scale;
            for (int m = 0; m < M_pref; m++) v_maxabs[m] = 0.0f;

            fsa_v330_launch_gemm_m32(fc.ddr_base, PREF_XQ_SRAM, k_tiles_d, PREF_C_BUF0, FSA_FC_SPINS);
            for (uint32_t nt = 1u; nt < qkv_tiles; nt++) {
                if (pref_wait_m32_done() != 0) return -1;
                uint32_t cur_buf  = (nt & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
                uint32_t prev_buf = (nt & 1u) ? PREF_C_BUF0 : PREF_C_BUF1;
                fsa_v330_launch_gemm_m32(fc.ddr_base + nt * qkv_stride, PREF_XQ_SRAM, k_tiles_d, cur_buf, FSA_FC_SPINS);
                pref_qkv_post_tile(l, M_pref, nt - 1u, d_tiles, prev_buf,
                                   L->bias_qkv, sc_a, w_scale, bgain, v_maxabs);
            }
            if (pref_wait_m32_done() != 0) return -1;
            {
                uint32_t last = qkv_tiles - 1u;
                uint32_t last_buf = (last & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
                pref_qkv_post_tile(l, M_pref, last, d_tiles, last_buf,
                                   L->bias_qkv, sc_a, w_scale, bgain, v_maxabs);
            }
        }
        p->gemm += rdcycle64() - t0;

        /* 3. Exact sequential g_v_scale[l] replay + 4-token aligned Vt flush + Batched Causal FlashAttention */
        t0 = rdcycle64();
        {
            int m_done  = 0;
            int vt_base = 0;
            int vt_cnt  = 0;
            for (int m = 0; m < M_pref; m++) {
                if (m == 0) {
                    float mv = v_maxabs[0] * 1.5f;
                    if (mv < 0.25f) mv = 0.25f;
                    g_v_scale[l] = mv * (1.0f / 127.0f);
                } else if (v_maxabs[m] > g_v_scale[l] * 127.0f) {
                    if (vt_cnt > 0) {
                        pref_flush_vt_buf(l, vt_base, vt_cnt);
                        vt_cnt = 0;
                    }
                    /* Preserve 100% M=1 bit-exactness: run Attention for [m_done..m-1] BEFORE rescaling Vt_cache */
                    if (m > m_done) {
                        if (pref_run_attn_range(l, m_done, m, M_pref, sc_b, g_v_scale[l], 0, NULL) != 0) return -1;
                        m_done = m;
                    }
                    float new_sv = (v_maxabs[m] * 1.25f) * (1.0f / 127.0f);
                    float ratio  = g_v_scale[l] / new_sv;
                    for (int h = 0; h < FSA_N_HEAD; h++) {
                        uint32_t hoff = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
                        volatile int8_t *vt0 = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + hoff);
                        for (int d = 0; d < FSA_D_HEAD; d++) {
                            volatile int8_t *row0 = vt0 + (d << 5);
                            for (int k = 0; k < m; k++) row0[k] = q_i8_fast((float)row0[k] * ratio);
                        }
                    }
                    g_v_scale[l] = new_sv;
                }
                if (vt_cnt == 0) vt_base = m;
                quant_f32_to_i8_fast(pref_vf_row(l, m), g_fc1 + vt_cnt * FSA_D_MODEL, D, 1.0f / g_v_scale[l]);
                vt_cnt++;
                if (((vt_base & 3) != 0) || (vt_cnt == 4)) {
                    pref_flush_vt_buf(l, vt_base, vt_cnt);
                    vt_cnt = 0;
                }
            }
            if (vt_cnt > 0) {
                pref_flush_vt_buf(l, vt_base, vt_cnt);
                vt_cnt = 0;
            }
            if (pref_run_attn_range(l, m_done, M_pref, M_pref, sc_b, g_v_scale[l],
                                    verify_vs_cpu, max_err_out) != 0) return -1;
        }
        p->attn_fsa += rdcycle64() - t0;

        /* 4. Batched M=32 OutProj + FP32 Res1 + LN2 stats (input Attn is already K-tiled in PREF_XQ_SRAM) */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_proj.data;
        fc.K = D; fc.N = D; fc.scale = L->w_proj.scale;
        if (pref_fc_m32_res_stats(M_pref, &fc, D, D, L->bias_proj, sc_b, sc_act, sum_f, sumsq_f) != 0) return -1;
        p->gemm += rdcycle64() - t0;

        /* 5. Batched LN2 -> K-tiled PREF_XQ_SRAM (24 KB; PREF_Q_SRAM stays free for FC1_f[1..2]) */
        t0 = rdcycle64();
        for (int m = 0; m < M_pref; m++) {
            sc_a[m] = fast_layer_norm_f32_stats(pref_res_row(m), g_ln, D,
                                                L->ln2_gamma, L->ln2_beta, sum_f[m], sumsq_f[m]);
            pref_pack_row_ktiled(m, g_ln, k_tiles_d);
        }
        p->nonlin += rdcycle64() - t0;

        /* 6. Batched M=32 FC1 (1-Pass + Future-KV SRAM Borrowing + DTCM Bias Hoist) -> PREF_XQ_SRAM (96 KB) */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc1.data;
        fc.K = D; fc.N = DF; fc.scale = L->w_fc1.scale;
        if (pref_fc_m32_dyn_gelu(l, M_pref, &fc, D, DF, L->bias_fc1, sc_a, sc_act, sc_b) != 0) return -1;
        p->gemm += rdcycle64() - t0;

        /* 7. Batched M=32 FC2 + FP32 Res2 + next LN1/FinalLN stats (input FC1 is K-tiled in PREF_XQ_SRAM) */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc2.data;
        fc.K = DF; fc.N = D; fc.scale = L->w_fc2.scale;
        if (pref_fc_m32_res_stats(M_pref, &fc, DF, D, L->bias_fc2, sc_b, sc_act, sum_f, sumsq_f) != 0) return -1;
        p->gemm += rdcycle64() - t0;
    }

    /* 8. Final LN + LM-Head ONLY for last prompt token (m = M_pref - 1) when plen <= 32.
     *    Note: fast_layer_norm_f32_stats reads PREF_RES_SRAM[M_pref-1] into DTCM g_ln BEFORE
     *    fsa_wl_fc_argmax reuses 0x20060000 (FSA_FC_A_SRAM) & 0x20080000 (FSA_V330_BUF0/1)! */
    int next_tok = 0;
    if (run_lm_head) {
        int m_last = M_pref - 1;
        t0 = rdcycle64();
        (void)fast_layer_norm_f32_stats(pref_res_row(m_last), g_ln, D,
                                        m_model->ln_f_gamma, m_model->ln_f_beta,
                                        sum_f[m_last], sumsq_f[m_last]);
        p->lnf += rdcycle64() - t0;

        t0 = rdcycle64();
        next_tok = fsa_wl_fc_argmax(&m_model->lm_head, g_ln, D, m_model->vocab_size, m_model->real_vocab_size);
        p->head += rdcycle64() - t0;
    }

    p->total += rdcycle64() - t_pref0;
    return next_tok;
}
#endif /* FSA_BATCHED_PREFILL */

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
    const uint32_t n_cases = (uint32_t)(MDSL_NUM_CASES < MDSL_TOTAL_CASES ? MDSL_NUM_CASES : MDSL_TOTAL_CASES);

    mir[0]  = 0x4D44534Cu; /* "MDSL" */
    mir[1]  = 0x00000001u; /* RUNNING */
    mir[2]  = 0u;          /* cases_done (live progress) */
    mir[3]  = 0u;          /* fsa_fc_status */
    mir[4]  = n_cases;
    mir[5]  = 0u;          /* max_attn_err (covers BOTH pos<32 & pos>=32!) */
    mir[10] = OUT_REC_WORDS * 4u;
    mir[11] = OUT_REC_BASE - MIRROR_BASE;
    mir[12] = 0xFFFFFFFFu; /* failing_case_idx */
    mir[13] = 0u;          /* dbg_loc: (call<<24)|(phase<<16)|(l<<8)|h */
    mir[14] = 0u;          /* dbg_st:  (enq_cnt<<16)|fsa_state */
    mir[15] = 0u;          /* dbg_deq: deq_cnt */

#if defined(FSA_V107_SEQ) && !defined(FSA_HOST_TEST)
    if (FSA_MMIO_READ(FSA_REG_SEQ_MAGIC) != FSA_SEQ_MAGIC_VAL) {
        mir[3] = 107u;
        mir[1] = 0xFA5AEEEEu;
        for (;;) { __asm__ volatile("wfi"); }
    }
#endif

    fsa_fc_init();
    fsa_fc_status = 0;
    if (fsa_reset_semaphores(FSA_FC_SPINS) != 0) {
        mir[3] = 99u;
        mir[1] = 0xFA5AEEEEu;
        for (;;) { __asm__ volatile("wfi"); }
    }

    uint64_t t_init0 = rdcycle64();
    init_gelu_lut();
    gpt2_model_init_from_ddr(&g_model, g_layers);
    gpt2_cache_params_to_dtcm(&g_model);
    uint64_t init_cache_cyc = rdcycle64() - t_init0;

    step_prof_t prof_all = {0};
    uint64_t pref_cyc = 0u, dec_cyc = 0u;
    uint32_t tot_prompt = 0u, tot_gen = 0u;
    uint32_t tot_lt32 = 0u, tot_ge32 = 0u;
    uint32_t max_attn_err = 0u;
    uint32_t cur_case = 0u;
    int vfy_2tile_done = 0;

    for (uint32_t ci = 0u; ci < n_cases; ci++) {
        cur_case = ci;
        const mdsl_case_desc_t *desc = &g_mdsl_cases[ci];
        const uint16_t *pids = &g_mdsl_prompt_pool[desc->prompt_off];
        const int plen   = (int)desc->prompt_len;
        const int budget = (int)desc->budget;
        uint16_t gen_buf[MDSL_MAX_GEN_SLOTS];
        for (int i = 0; i < MDSL_MAX_GEN_SLOTS; i++) gen_buf[i] = 0xFFFFu;

        zero_q_tile();
        uint64_t t_case0 = rdcycle64();
        int tok = 0;
        int n_gen = 0;

        /* Prefill */
#if FSA_BATCHED_PREFILL
        {
            int m_pref = (plen <= FSA_KV_T0_SEQ) ? plen : FSA_KV_T0_SEQ;
            int pref_start = 0;
            if (m_pref >= 2) {
                int run_head = (plen <= FSA_KV_T0_SEQ);
                int do_vfy   = (ci == 0u);
                step_prof_t sp = {0};
                tok = run_prefill_batched_mdsl(&g_model, pids, m_pref, run_head,
                                               do_vfy, do_vfy ? &max_attn_err : NULL, &sp);
                if (tok < 0 || fsa_fc_status != 0) goto fail;
                pref_cyc            += sp.total;
                prof_all.embed      += sp.embed;
                prof_all.gemm       += sp.gemm;
                prof_all.attn_fsa   += sp.attn_fsa;
                prof_all.attn_2tile += sp.attn_2tile;
                prof_all.nonlin     += sp.nonlin;
                prof_all.lnf        += sp.lnf;
                prof_all.head       += sp.head;
                prof_all.total      += sp.total;
                tot_prompt          += (uint32_t)m_pref;
                tot_lt32            += (uint32_t)m_pref;
                pref_start           = m_pref;
            }
            /* Tail prompt tokens (pos = 32..plen-1 for P=33..35, or P=1) via proven M=1 + 2-tile Attention */
            for (int pos = pref_start; pos < plen; pos++) {
                int is_last_p = (pos == plen - 1);
                int do_vfy    = (ci == 0u && is_last_p && pos < FSA_KV_T0_SEQ);
                step_prof_t sp = {0};
                tok = run_token_step_mdsl(&g_model, (int)pids[pos], pos, is_last_p,
                                          do_vfy, do_vfy ? &max_attn_err : NULL, &sp);
                if (tok < 0 || fsa_fc_status != 0) goto fail;
                pref_cyc            += sp.total;
                prof_all.embed      += sp.embed;
                prof_all.gemm       += sp.gemm;
                prof_all.attn_fsa   += sp.attn_fsa;
                prof_all.attn_2tile += sp.attn_2tile;
                prof_all.nonlin     += sp.nonlin;
                prof_all.lnf        += sp.lnf;
                prof_all.head       += sp.head;
                prof_all.total      += sp.total;
                tot_prompt++;
                if (pos < FSA_KV_T0_SEQ) tot_lt32++; else tot_ge32++;
            }
        }
#else
        for (int pos = 0; pos < plen; pos++) {
            int is_last_p = (pos == plen - 1);
            int do_vfy    = (ci == 0u && is_last_p && pos < FSA_KV_T0_SEQ);
            step_prof_t sp = {0};
            tok = run_token_step_mdsl(&g_model, (int)pids[pos], pos, is_last_p,
                                      do_vfy, do_vfy ? &max_attn_err : NULL, &sp);
            if (tok < 0 || fsa_fc_status != 0) goto fail;
            pref_cyc            += sp.total;
            prof_all.embed      += sp.embed;
            prof_all.gemm       += sp.gemm;
            prof_all.attn_fsa   += sp.attn_fsa;
            prof_all.attn_2tile += sp.attn_2tile;
            prof_all.nonlin     += sp.nonlin;
            prof_all.lnf        += sp.lnf;
            prof_all.head       += sp.head;
            prof_all.total      += sp.total;
            tot_prompt++;
            if (pos < FSA_KV_T0_SEQ) tot_lt32++; else tot_ge32++;
        }
#endif

        if (budget > 0) {
            gen_buf[n_gen++] = (uint16_t)tok;
            tot_gen++;
            /* Autoregressive decode */
            for (int g = 1; g < budget; g++) {
                if (tok == MDSL_EOS_TOKEN) break;
                int pos = plen + g - 1;
                if (pos >= FSA_KV_MAX_SEQ) break;
                int do_vfy2 = (!vfy_2tile_done && pos >= FSA_KV_T0_SEQ);
                if (do_vfy2) vfy_2tile_done = 1;
                step_prof_t sp = {0};
                tok = run_token_step_mdsl(&g_model, tok, pos, 1,
                                          do_vfy2, do_vfy2 ? &max_attn_err : NULL, &sp);
                if (tok < 0 || fsa_fc_status != 0) goto fail;
                gen_buf[n_gen++] = (uint16_t)tok;
                dec_cyc             += sp.total;
                prof_all.embed      += sp.embed;
                prof_all.gemm       += sp.gemm;
                prof_all.attn_fsa   += sp.attn_fsa;
                prof_all.attn_2tile += sp.attn_2tile;
                prof_all.nonlin     += sp.nonlin;
                prof_all.lnf        += sp.lnf;
                prof_all.head       += sp.head;
                prof_all.total      += sp.total;
                tot_gen++;
                if (pos < FSA_KV_T0_SEQ) tot_lt32++; else tot_ge32++;
            }
        }

        uint32_t case_cyc = (uint32_t)(rdcycle64() - t_case0);
        volatile uint32_t *rec = (volatile uint32_t *)(uintptr_t)(OUT_REC_BASE + ci * OUT_REC_WORDS * 4u);
        rec[0] = desc->sample_id;
        rec[1] = ((uint32_t)plen << 16) | ((uint32_t)n_gen & 0xFFFFu);
        rec[2] = case_cyc;
        for (int w = 0; w < (MDSL_MAX_GEN_SLOTS / 2); w++) {
            rec[3 + w] = ((uint32_t)gen_buf[2 * w]) | (((uint32_t)gen_buf[2 * w + 1]) << 16);
        }

        /* Update live progress & running counters */
        mir[2] = ci + 1u;
        mir[5] = max_attn_err;
        mir[6] = tot_prompt;
        mir[7] = tot_gen;
        mir[8] = tot_lt32;
        mir[9] = tot_ge32;
        wr64(mir, 0x40u, prof_all.total);
    }

    mir[3] = (uint32_t)fsa_fc_status;
    mir[5] = max_attn_err;
    mir[6] = tot_prompt;
    mir[7] = tot_gen;
    mir[8] = tot_lt32;
    mir[9] = tot_ge32;

    wr64(mir, 0x40u, prof_all.total);
    wr64(mir, 0x48u, pref_cyc);
    wr64(mir, 0x50u, dec_cyc);
    wr64(mir, 0x58u, prof_all.embed);
    wr64(mir, 0x60u, prof_all.gemm);
    wr64(mir, 0x68u, prof_all.attn_fsa);
    wr64(mir, 0x70u, prof_all.attn_2tile);
    wr64(mir, 0x78u, prof_all.nonlin);
    wr64(mir, 0x80u, prof_all.lnf);
    wr64(mir, 0x88u, prof_all.head);
    wr64(mir, 0x90u, init_cache_cyc);

    __asm__ volatile("fence rw, rw" ::: "memory");
    mir[1] = 0xFA5A0126u; /* DONE */
    for (;;) { __asm__ volatile("wfi"); }

fail:
    mir[3]  = (uint32_t)(fsa_fc_status ? fsa_fc_status : 98);
    mir[12] = cur_case;
    mir[13] = g_dbg_loc;
    mir[14] = g_dbg_st;
    mir[15] = g_dbg_deq;
    __asm__ volatile("fence rw, rw" ::: "memory");
    mir[1]  = 0xFA5AEEEEu;
    for (;;) { __asm__ volatile("wfi"); }
}
