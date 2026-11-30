/*
 * gpt2_generate_fsa_fpga.c -- Multi-Token GPT-2 124M on VCU118:
 *   - 49 FC GEMM layers / token  -> FSA 32x32 INT8 (Phase 2b fused Ping-Pong)
 *   - 144 Attention heads / token -> FSA 32x32 INT8 FlashAttention d_head=64
 *                                    with Zero-Copy FSA-native SRAM KV Cache
 *   - Non-linear / 1D ops         -> CPU RV32M pure integer (Embed, LN, GELU, Res, Argmax)
 *
 * Self-verifies Pass A (FSA FlashAttention) against Pass B (CPU Golden Attention)
 * over the exact same prompt + autoregressive decode sequence.
 */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef LPU_FSA
#define LPU_FSA 1
#endif

#include "fsa_fc.h"
#include "gpt2_inference.h"
#include "gpt2_weights.h"

/* =========================================================================
 * Configuration (overridable via -D)
 * Default prompt: "The capital of France is" -> {464, 3139, 286, 4881, 318}
 * ========================================================================= */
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

static const int s_prompt[] = { GPT2_PROMPT };
#define PROMPT_LEN ((int)(sizeof(s_prompt) / sizeof(s_prompt[0])))

/* =========================================================================
 * 1 MiB On-Chip SRAM Map (0x20000000 .. 0x200FFFFF) -- ZERO OVERLAP
 *   0x20000000 .. 0x20047FFF (288 KB) : K_cache[12][12][32][64] INT8 (Zero-Copy DMA)
 *   0x20050000 .. 0x20050FFF (  4 KB) : Profile / Result Mirror
 *   0x20060000 .. 0x20060FFF (  4 KB) : FSA_FC_A_SRAM (M=1 GEMM input)
 *   0x20078000 .. 0x200787FF (  2 KB) : Attention Q_tile[32][64] INT8
 *   0x2007A000 .. 0x2007BFFF (  8 KB) : Attention O_t[64][32] INT32
 *   0x20080000 .. 0x200807FF (  2 KB) : FSA_OUT_BUF0/1 (GEMM Ping-Pong Store C)
 *   0x20082000 .. 0x200B7FFF (216 KB) : Overflow Bias Cache (~200 KB max)
 *   0x200B8000 .. 0x200FFFFF (288 KB) : Vt_cache[12][12][64][32] INT8 (Zero-Copy DMA)
 * ========================================================================= */
#define SRAM_KV_K_BASE    0x20000000u
#define MIRROR_BASE       0x20050000u
#define SRAM_Q_TILE       0x20078000u
#define SRAM_OT_TILE      0x2007A000u
#define SRAM_CACHE_BASE   0x20082000u
#define SRAM_KV_VT_BASE   0x200B8000u

/* =========================================================================
 * DTCM Storage (kept safely below 0x00140000)
 * ========================================================================= */
#define DTCM_CACHE_WORDS  52000u /* 208 KB -> ~18 KB safety margin below 256 KB */

static gpt2_layer_t s_layers[FSA_N_LAYERS];
static gpt2_model_t s_model;
static uint32_t     s_dtcm_param_cache[DTCM_CACHE_WORDS];
static gpt2_qmul_t  s_rq_qk[FSA_N_LAYERS]; /* INT32 -> scale=1.0 for Q, K */

/* Scratch activations in DTCM (~10 KB total, 4-byte aligned for RV32 lw) */
static int8_t s_x0[FSA_D_MODEL]       __attribute__((aligned(4)));
static int8_t s_x1[FSA_D_MODEL]       __attribute__((aligned(4)));
static int8_t s_ln[FSA_D_MODEL]       __attribute__((aligned(4)));
static int8_t s_q[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t s_k[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t s_v[FSA_D_MODEL]        __attribute__((aligned(4)));
static int8_t s_attn[FSA_D_MODEL]     __attribute__((aligned(4)));
static int8_t s_attn_chk[FSA_D_MODEL] __attribute__((aligned(4)));
static int8_t s_proj[FSA_D_MODEL]     __attribute__((aligned(4)));
static int8_t s_res1[FSA_D_MODEL]     __attribute__((aligned(4)));
static int8_t s_fc1[FSA_D_FF]         __attribute__((aligned(4)));

/* =========================================================================
 * 2-Tier Param Cache (identical priority order to Phase 2b 17.22M)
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
    uint32_t *dp   = s_dtcm_param_cache;
    uint32_t *dend = s_dtcm_param_cache + DTCM_CACHE_WORDS;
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
 * Fused M=1 QKV FC + Bias + Dual-Scale Requant:
 *   Q [0..767]     -> scale = 1.0  (exact match to FSA hardware AttentionScale 23/128)
 *   K [768..1535]  -> scale = 1.0
 *   V [1536..2303] -> scale = s_act (so FSA O = P@V outputs directly at scale s_act)
 * ========================================================================= */
static void fsa_wl_fc_rq_qkv(
    const fc_layer_t *fc, const int8_t *in_i8,
    int8_t *q_out, int8_t *k_out, int8_t *v_out,
    int K, int D, const int32_t *bias,
    gpt2_qmul_t rq_qk, gpt2_qmul_t rq_v)
{
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t d_tiles = (uint32_t)(D / FSA_N);
    const uint32_t n_tiles = 3u * d_tiles;

    fsa_fc__copy(FSA_SRAM_PTR(FSA_FC_A_SRAM), (const volatile void *)in_i8, (size_t)K);

    const uint32_t a_spad_base = 64u;
    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, FSA_FC_A_SRAM,
                   FSA_I8_ROW_BYTES, FSA_I8_ROW_BYTES, (uint16_t)k_tiles,
                   fsa_sem_bits(1, 0, 0, 1, 0));
    fsa_push_fence(1, 1, 1);
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }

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

        uint32_t p   = nt - 1u;
        uint32_t col = p << 5;
        const int32_t *bptr = bias ? (bias + col) : NULL;
        if (p < d_tiles) {
            fsa__post_rq_tile(prev_buf, q_out + col, bptr, rq_qk.mult, rq_qk.shift);
        } else if (p < 2u * d_tiles) {
            fsa__post_rq_tile(prev_buf, k_out + (col - (uint32_t)D), bptr, rq_qk.mult, rq_qk.shift);
        } else {
            fsa__post_rq_tile(prev_buf, v_out + (col - 2u * (uint32_t)D), bptr, rq_v.mult, rq_v.shift);
        }
    }
    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }
    fsa_drain_cycles(32u);
    {
        uint32_t p = n_tiles - 1u;
        uint32_t last_buf = FSA_OUT_BUF0 + ((p & 1u) << 10);
        uint32_t col = p << 5;
        fsa__post_rq_tile(last_buf, v_out + (col - 2u * (uint32_t)D),
                          bias ? (bias + col) : NULL, rq_v.mult, rq_v.shift);
    }
}

/* =========================================================================
 * Zero-Copy FSA-Native KV Cache Append (K[l][h][pos][64], Vt[l][h][64][pos])
 * ========================================================================= */
static inline void kv_append_fsa_native(int l, int pos, const int8_t *k_vec, const int8_t *v_vec) {
    const uint32_t *k32 = (const uint32_t *)k_vec;
    for (int h = 0; h < FSA_N_HEAD; h++) {
        uint32_t head_off = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        /* K[l][h][pos][0..63] -- 16 contiguous 32-bit word stores */
        volatile uint32_t *kd = (volatile uint32_t *)(uintptr_t)(SRAM_KV_K_BASE + head_off + (uint32_t)pos * 64u);
        const uint32_t *ks = k32 + h * 16;
        for (int w = 0; w < 16; w++) kd[w] = ks[w];

        /* Vt[l][h][0..63][pos] -- 64 transposed byte stores */
        volatile int8_t *vd = (volatile int8_t *)(uintptr_t)(SRAM_KV_VT_BASE + head_off + (uint32_t)pos);
        const int8_t *vs = v_vec + h * FSA_D_HEAD;
        for (int d = 0; d < FSA_D_HEAD; d++) vd[d << 5] = vs[d];
    }
}

/* =========================================================================
 * FSA FlashAttention d_head=64 (12 Heads, Zero-Copy K & Vt from SRAM KV Cache)
 * ========================================================================= */
static void fsa_layer_attention(int l, int pos, const int8_t *q_vec, int8_t *attn_out) {
    const uint32_t *q32 = (const uint32_t *)q_vec;
    volatile uint32_t *q_dst = (volatile uint32_t *)(uintptr_t)(SRAM_Q_TILE + (uint32_t)pos * 64u);
    const volatile int32_t *ot = (const volatile int32_t *)(uintptr_t)SRAM_OT_TILE;

    for (int h = 0; h < FSA_N_HEAD; h++) {
        /* Copy 64 B query into row `pos` of SRAM_Q_TILE (16 word stores) */
        const uint32_t *qs = q32 + h * 16;
        for (int w = 0; w < 16; w++) q_dst[w] = qs[w];
        __asm__ volatile("fence rw, rw" ::: "memory");

        uint32_t head_off = (uint32_t)(l * FSA_N_HEAD + h) * 2048u;
        int rc = fsa_attention_d64(
            SRAM_Q_TILE, 64u,
            SRAM_KV_K_BASE + head_off, 64u,
            SRAM_KV_VT_BASE + head_off,
            SRAM_OT_TILE,
            1 /* causal masks k > pos */,
            FSA_FC_SPINS);
        if (rc != 0) {
            fsa_fc_status = 4;
            return;
        }

        /* Read col `pos` of O_t[64][32] -> attn_out[h*64 .. h*64+63] */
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
 * Single-Token Forward Step with Per-Stage 64-bit Profiling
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

static int run_token_step(
    const gpt2_model_t *m, int token_id, int pos,
    int use_fsa_attn, int run_lm_head,
    int verify_vs_cpu, uint32_t *max_err_out,
    step_prof_t *p)
{
    const int D  = m->d_model;
    const int DF = m->layers[0].d_ff;
    uint64_t t_step0 = rdcycle64();

    /* 1. Token + Position Embedding (CPU) */
    uint64_t t0 = rdcycle64();
    gpt2_inf__embed(m, token_id, pos, s_x0);
    p->embed += rdcycle64() - t0;

    int8_t *cur = s_x0;
    int8_t *nxt = s_x1;
    float cur_scale = m->scale_act;

    /* 2. 12 Transformer Decoder Layers */
    for (int l = 0; l < m->n_layers; l++) {
        const gpt2_layer_t *L = &m->layers[l];
        float s_in  = cur_scale;
        float s_act = L->scale_act;
        fc_layer_t fc;
        (void)s_in;
        (void)s_act;

        /* LN1 (CPU) */
        t0 = rdcycle64();
        GPT2_LAYERNORM(cur, s_ln, 1, D, L->ln1_gamma, L->ln1_beta, s_in, s_act, L->rq_ln);
        p->nonlin += rdcycle64() - t0;

        /* QKV GEMM (FSA) -> Q,K at scale=1.0, V at scale=s_act */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_qkv.data;
        fc.K = D; fc.N = 3 * D; fc.scale = L->w_qkv.scale;
        fsa_wl_fc_rq_qkv(&fc, s_ln, s_q, s_k, s_v, D, D, L->bias_qkv, s_rq_qk[l], L->rq_qkv);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* KV Cache Append + Multi-Head Attention (FSA or CPU Golden) */
        t0 = rdcycle64();
        kv_append_fsa_native(l, pos, s_k, s_v);
        if (use_fsa_attn) {
            fsa_layer_attention(l, pos, s_q, s_attn);
        } else {
            cpu_layer_attention(l, pos, s_q, s_attn);
        }
        p->attn += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* Optional element-wise verification (outside timed Pass A) */
        if (verify_vs_cpu && max_err_out) {
            cpu_layer_attention(l, pos, s_q, s_attn_chk);
            for (int i = 0; i < D; i++) {
                int32_t diff = (int32_t)s_attn[i] - (int32_t)s_attn_chk[i];
                if (diff < 0) diff = -diff;
                if ((uint32_t)diff > *max_err_out) *max_err_out = (uint32_t)diff;
            }
        }

        /* Output Projection GEMM (FSA) */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_proj.data;
        fc.K = D; fc.N = D; fc.scale = L->w_proj.scale;
        fsa_wl_fc_rq(&fc, s_attn, s_proj, 1, D, D, L->bias_proj, L->rq_proj.mult, L->rq_proj.shift);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* Residual 1 + LN2 (CPU) */
        t0 = rdcycle64();
        GPT2_RESIDUAL(cur, s_proj, s_res1, D, s_in, s_act, s_act, L->rq_res1_a, L->rq_res1_b);
        GPT2_LAYERNORM(s_res1, s_ln, 1, D, L->ln2_gamma, L->ln2_beta, s_act, s_act, L->rq_ln);
        p->nonlin += rdcycle64() - t0;

        /* FC1 GEMM (FSA) */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc1.data;
        fc.K = D; fc.N = DF; fc.scale = L->w_fc1.scale;
        fsa_wl_fc_rq(&fc, s_ln, s_fc1, 1, D, DF, L->bias_fc1, L->rq_fc1.mult, L->rq_fc1.shift);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* GELU (CPU) */
        t0 = rdcycle64();
        GPT2_GELU(s_fc1, s_fc1, DF, s_act, s_act, L->gelu_lut);
        p->nonlin += rdcycle64() - t0;

        /* FC2 GEMM (FSA) */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc2.data;
        fc.K = DF; fc.N = D; fc.scale = L->w_fc2.scale;
        fsa_wl_fc_rq(&fc, s_fc1, nxt, 1, DF, D, L->bias_fc2, L->rq_fc2.mult, L->rq_fc2.shift);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* Residual 2 (CPU) */
        t0 = rdcycle64();
        GPT2_RESIDUAL(s_res1, nxt, nxt, D, s_act, s_act, s_act, L->rq_res2_a, L->rq_res2_b);
        p->nonlin += rdcycle64() - t0;

        int8_t *tmp = cur; cur = nxt; nxt = tmp;
        cur_scale = s_act;
    }
    (void)cur_scale;

    int next_tok = 0;
    if (run_lm_head) {
        /* Final LayerNorm (CPU) */
        t0 = rdcycle64();
        GPT2_LAYERNORM(cur, nxt, 1, D, m->ln_f_gamma, m->ln_f_beta, cur_scale, m->scale_act, m->rq_ln_f);
        p->lnf += rdcycle64() - t0;

        /* LM Head + Greedy Argmax (FSA) */
        t0 = rdcycle64();
        next_tok = fsa_wl_fc_argmax(&m->lm_head, nxt, D, m->vocab_size, m->real_vocab_size);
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
    mir[0] = 0xFA5A0001u; /* ENTER */
    mir[1] = 0u;

    /* 1. Init FSA + unconditionally reset all semaphores 0..7 to 0 */
    fsa_fc_init();
    fsa_fc_status = 0;
    if (fsa_reset_semaphores(FSA_FC_SPINS) != 0) {
        mir[3] = 99u;
        mir[1] = 0xFA5AEEEEu;
        for (;;) { __asm__ volatile("wfi"); }
    }

    /* 2. Init GPT-2 124M from DDR4 + bake qparams + dual-scale rq_qk + 2-tier cache */
    gpt2_model_init_from_ddr(&s_model, s_layers);
    gpt2_model_init_qparams(&s_model);
    for (int l = 0; l < s_model.n_layers; l++) {
        double rm_qk = (double)s_model.layers[l].scale_act * (double)s_model.layers[l].w_qkv.scale;
        s_rq_qk[l] = gpt2_quantize_multiplier(rm_qk);
    }
    gpt2_cache_params_to_dtcm(&s_model);

    int fsa_out[GPT2_GEN_N_NEW];
    int cpu_out[GPT2_GEN_N_NEW];
    step_prof_t prof_a = {0};
    step_prof_t prof_pref = {0};
    step_prof_t prof_dec = {0};
    step_prof_t prof_last_fsa = {0};
    step_prof_t prof_b = {0};
    step_prof_t prof_last_cpu = {0};

    /* =====================================================================
     * PASS A: PURE TIMED -- FSA GEMM + FSA FlashAttention d=64 + CPU Non-Linear
     * ===================================================================== */
    zero_q_tile();
    int tok = 0;
    for (int pos = 0; pos < PROMPT_LEN; pos++) {
        int is_last_p = (pos == PROMPT_LEN - 1);
        step_prof_t sp = {0};
        tok = run_token_step(&s_model, s_prompt[pos], pos, 1, is_last_p, 0, NULL, &sp);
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
        tok = run_token_step(&s_model, fsa_out[g - 1], pos, 1, 1, 0, NULL, &sp);
        if (tok < 0 || fsa_fc_status != 0) goto fail;
        fsa_out[g] = tok;
        prof_dec.total += sp.total;
        prof_a.embed += sp.embed; prof_a.gemm += sp.gemm; prof_a.attn += sp.attn;
        prof_a.nonlin += sp.nonlin; prof_a.lnf += sp.lnf; prof_a.head += sp.head;
        prof_a.total += sp.total;
        if (g == GPT2_GEN_N_NEW - 1) prof_last_fsa = sp;
    }

    /* Element-wise verification of last decode token (pos=PROMPT_LEN+N_NEW-2, all 12 layers) */
    uint32_t max_attn_err = 0u;
    {
        int last_pos = PROMPT_LEN + GPT2_GEN_N_NEW - 2;
        step_prof_t dummy = {0};
        int chk_tok = run_token_step(&s_model, fsa_out[GPT2_GEN_N_NEW - 2], last_pos,
                                     1, 1, 1, &max_attn_err, &dummy);
        if (chk_tok < 0 || fsa_fc_status != 0) goto fail;
    }

    /* =====================================================================
     * PASS B: CPU GOLDEN ATTENTION -- FSA GEMM + CPU Attention + CPU Non-Linear
     * ===================================================================== */
    for (int pos = 0; pos < PROMPT_LEN; pos++) {
        int is_last_p = (pos == PROMPT_LEN - 1);
        step_prof_t sp = {0};
        tok = run_token_step(&s_model, s_prompt[pos], pos, 0, is_last_p, 0, NULL, &sp);
        if (tok < 0 || fsa_fc_status != 0) goto fail;
        prof_b.attn += sp.attn; prof_b.total += sp.total;
    }
    cpu_out[0] = tok;

    for (int g = 1; g < GPT2_GEN_N_NEW; g++) {
        int pos = PROMPT_LEN + g - 1;
        step_prof_t sp = {0};
        tok = run_token_step(&s_model, cpu_out[g - 1], pos, 0, 1, 0, NULL, &sp);
        if (tok < 0 || fsa_fc_status != 0) goto fail;
        cpu_out[g] = tok;
        prof_b.attn += sp.attn; prof_b.total += sp.total;
        if (g == GPT2_GEN_N_NEW - 1) prof_last_cpu = sp;
    }

    uint32_t tok_matches = 0u;
    for (int g = 0; g < GPT2_GEN_N_NEW; g++) {
        if (fsa_out[g] == cpu_out[g]) tok_matches++;
        if (g < 4) {
            mir[(0x20u >> 2) + (uint32_t)g] = (uint32_t)fsa_out[g];
            mir[(0x30u >> 2) + (uint32_t)g] = (uint32_t)cpu_out[g];
        }
    }

    uint32_t pflags = 0u;
    if (fsa_fc_status == 0)                      pflags |= 1u;
    if (tok_matches == (uint32_t)GPT2_GEN_N_NEW) pflags |= 2u;
    if (max_attn_err == 0u)                      pflags |= 4u;

    mir[2] = pflags;
    mir[3] = (uint32_t)fsa_fc_status;
    mir[4] = max_attn_err;
    mir[5] = (uint32_t)PROMPT_LEN;
    mir[6] = (uint32_t)GPT2_GEN_N_NEW;
    mir[7] = tok_matches;

    wr64(mir, 0x40u, prof_a.total);
    wr64(mir, 0x48u, prof_pref.total);
    wr64(mir, 0x50u, prof_dec.total);
    wr64(mir, 0x58u, prof_a.embed);
    wr64(mir, 0x60u, prof_a.gemm);
    wr64(mir, 0x68u, prof_a.attn);
    wr64(mir, 0x70u, prof_a.nonlin);
    wr64(mir, 0x78u, prof_a.lnf);
    wr64(mir, 0x80u, prof_a.head);

    wr64(mir, 0x88u, prof_last_fsa.total);
    wr64(mir, 0x90u, prof_last_fsa.embed);
    wr64(mir, 0x98u, prof_last_fsa.gemm);
    wr64(mir, 0xA0u, prof_last_fsa.attn);
    wr64(mir, 0xA8u, prof_last_fsa.nonlin);
    wr64(mir, 0xB0u, prof_last_fsa.lnf);
    wr64(mir, 0xB8u, prof_last_fsa.head);

    wr64(mir, 0xC0u, prof_b.attn);
    wr64(mir, 0xC8u, prof_last_cpu.attn);
    wr64(mir, 0xD0u, prof_b.total);

    mir[1] = (pflags == 7u) ? 0xFA5A0002u : 0xFA5AEEEEu;
    for (;;) { __asm__ volatile("wfi"); }

fail:
    mir[2] = 0u;
    mir[3] = (uint32_t)(fsa_fc_status ? fsa_fc_status : 98);
    mir[1] = 0xFA5AEEEEu;
    for (;;) { __asm__ volatile("wfi"); }
}
