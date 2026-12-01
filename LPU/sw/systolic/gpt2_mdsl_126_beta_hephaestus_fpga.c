/*
 * gpt2_mdsl_126_beta_hephaestus_fpga.c -- [Beta] - Hephaestus (v108_beta_hephaestus)
 * 126-Case Mission-DSL r6e Benchmark on VCU118 @ 100 MHz with Full Hardware Epilogue Offload:
 *   - Hardware blocks used:
 *       * AXI4FSA 32x32 INT8 array + fsa_wide_dma + i_fsa_sequencer (SEQ_MAGIC = 0x53455107)
 *       * i_fsa_epilogue 4-lane CVFPU engine (EPI_MAGIC = 0x45504908) via i_axi_sys_demux Branch 1
 *       * i_fsa_sram_arb (axi4_arb2_128) for concurrent FSA DMA (Port 0) + Epilogue DMA (Port 1)
 *   - Offloaded stages (0 ULP bit-exact vs [Alpha] - Optimus v107_wp1):
 *       * Decode (M=1):
 *           - Mode 4 LN (LN_USE_PRESTAT + AUTO_REQUANT): LN1, LN2, FinalLN
 *           - Mode 0 QKV: Q/K direct INT8 (OUT_I8_DIRECT), V FP32 + maxabs -> Mode 3 V requant
 *           - Mode 2 Residual In-Place + CALC_LN_STATS: OutProj+Res1, FC2+Res2 (feeds next LN directly!)
 *           - Mode 1 FC1+GELU (Pade [9/8] BRAM LUT) -> Mode 3 FC1 requant
 *           - Overlapped double-buffered Ping-Pong: Epilogue runs batch (b-1) while FSA runs batch (b)
 *       * Batched Prefill (M_pref <= 32):
 *           - Mode 4 Batched 2-Pass LN + Auto-Requant K-tiled (1 single HW launch for all M_pref rows!)
 *           - Mode 0 QKV (PER_ROW_GAIN): Q/K direct INT8 straight to PREF_Q_SRAM & SRAM_KV_K_BASE,
 *             V FP32 (USE_ROW_DST) + Mode 3 V requant
 *           - Mode 2 OutProj+Res1 & FC2+Res2 in-place on contiguous PREF_RES_SRAM[0..31] (PER_ROW_GAIN)
 *           - Mode 1 FC1+GELU (PER_ROW_GAIN + USE_ROW_DST) + Mode 3 K-tiled FC1 requant
 *           - Mode 4 FinalLN on m_last -> PREF_Q_SRAM -> LM-Head argmax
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

#include "fsa_epilogue.h"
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

/* =========================================================================
 * 1 MiB On-Chip SRAM Map (0x20000000 .. 0x200FFFFF) -- ZERO OVERLAP
 *
 *   0x20000000 .. 0x20047FFF (288 KB): SRAM_KV_K_BASE   K_cache_t0[12][12][32][64] (future l+1..11 borrowed for FC1_f)
 *   0x20048000 .. 0x2004DFFF ( 24 KB): PREF_Q_SRAM      Prefill: Q[32][768] -> FC1_f[0..1] -> FinalLN out
 *                                                       Decode : DEC_FC1F_SRAM (0x20048000..0x2004AFFF, 12 KB)
 *   0x2004E000 .. 0x2004EFFF (  4 KB): PREF_C_BUF0      Prefill M=32 Store C buf 0 (32x32 INT32)
 *   0x2004F000 .. 0x2004FFFF (  4 KB): PREF_C_BUF1      Prefill M=32 Store C buf 1 (32x32 INT32)
 *   0x20050000 .. 0x20051FFF (  8 KB): MIRROR_BASE      256 B header + 7,056 B outputs -> ends 0x20051C90
 *   0x20052000 .. 0x20069FFF ( 96 KB): PREF_RES_SRAM    Prefill: Res[0..31][768] FP32 (32x3KB = 96KB exact!)
 *                                      Decode (<0x20060000, strictly clear of FSA_FC_A_SRAM=0x20060000!):
 *                                        0x20052000..0x20052BFF (3 KB) : DEC_RES_SRAM     (g_res[768] FP32)
 *                                        0x20053000..0x20053BFF (3 KB) : DEC_LN_SCRATCH   (Mode 4 scratch)
 *                                        0x20054000..0x200542FF (768 B): DEC_LN_OUT_SRAM  (LN INT8 out)
 *                                        0x20054400..0x200546FF (768 B): DEC_Q_SRAM       (Q INT8 out)
 *                                        0x20054800..0x20054AFF (768 B): DEC_K_SRAM       (K INT8 out)
 *                                        0x20054C00..0x20054EFF (768 B): DEC_V_SRAM       (V INT8 out)
 *                                        0x20055000..0x20055BFF (3 KB) : DEC_VF_SRAM      (V FP32 staging)
 *                                        0x20056000..0x20056BFF (3 KB) : DEC_FC1_OUT_SRAM (FC1 INT8 out)
 *                                        0x20060000..0x20060BFF (3 KB) : FSA_FC_A_SRAM    (fsa_fc.h M=1 A staging)
 *   0x2006A000 .. 0x20081FFF ( 96 KB): PREF_XQ_SRAM     Prefill: K-tiled X_q (24 KB K=768 / 96 KB K=3072)
 *                                                       Prefill QKV: 0x20070000..0x20081FFF = 72 KB V_f[0..23]
 *                                                       Decode: 0x20080000..0x20080FFF = FSA_V330_BUF0/1
 *   0x20082000 .. 0x200827FF (  2 KB): SRAM_Q_TILE      Attention Q_tile[32][64] INT8
 *   0x20082800 .. 0x20082FFF (  2 KB): SRAM_BIAS_STG    DTCM->SRAM bias tile staging (up to 512 INT32, always free!)
 *   0x20083000 .. 0x20084FFF (  8 KB): SRAM_OT_TILE     Attention O_t[64][32]; also PREF_LN_SCRATCH (3 KB) during LN
 *                                                       & Prefill spill staging (<=3840 B) during FC1/QKV/V-flush
 *   0x20085000 .. 0x200B7BFF (203 KB): SRAM_CACHE_BASE  100% LN gamma/beta (75 KB) + 100% bias_proj/fc2 (72 KB)
 *                                                       + 6x bias_qkv (54 KB) = 201 KB < 203 KB!
 *   0x200B8000 .. 0x200FFFFF (288 KB): SRAM_KV_VT_BASE  Vt_cache_t0[12][12][64][32] (future l+1..11 borrowed for V_f/FC1_f)
 * ========================================================================= */
#define SRAM_KV_K_BASE     0x20000000u
#define PREF_Q_SRAM        0x20048000u
#define DEC_FC1F_SRAM      0x20048000u /* Decode only (12 KB: 0x20048000..0x2004AFFF) */
#define PREF_C_BUF0        0x2004E000u
#define PREF_C_BUF1        0x2004F000u
#define MIRROR_BASE        0x20050000u
#define OUT_REC_BASE       0x20050100u
#define OUT_REC_WORDS      14u         /* 56 B: sid, (plen<<16)|ngen, cyc, 11xu32 (22 u16 toks) */

#define PREF_RES_SRAM      0x20052000u /* 96 KB: Res[0..31][768] FP32 -> ends 0x20069FFF */
#define DEC_RES_SRAM       0x20052000u /* Decode only:  3 KB */
#define DEC_LN_SCRATCH     0x20053000u /* Decode only:  3 KB */
#define DEC_LN_OUT_SRAM    0x20054000u /* Decode only: 768 B */
#define DEC_Q_SRAM         0x20054400u /* Decode only: 768 B */
#define DEC_K_SRAM         0x20054800u /* Decode only: 768 B */
#define DEC_V_SRAM         0x20054C00u /* Decode only: 768 B */
#define DEC_VF_SRAM        0x20055000u /* Decode only:  3 KB */
#define DEC_FC1_OUT_SRAM   0x20056000u /* Decode only:  3 KB (ends 0x20056BFF < FSA_FC_A_SRAM 0x20060000) */

#define PREF_XQ_SRAM       0x2006A000u
#define PREF_VF_SRAM       0x20070000u /* 72 KB: V_f[0..23][768] FP32 (live only during QKV) */
#define SRAM_Q_TILE        0x20082000u
#define SRAM_BIAS_STG      0x20082800u /* 2 KB permanently free staging for DTCM biases */
#define SRAM_OT_TILE       0x20083000u
#define PREF_LN_SCRATCH    0x20083000u /* 3 KB inside dead SRAM_OT_TILE during Prefill LN */
#define SRAM_CACHE_BASE    0x20085000u
#define SRAM_CACHE_END     0x200B7C00u /* 207,872 B (1 KB margin below SRAM_KV_VT_BASE) */
#define SRAM_KV_VT_BASE    0x200B8000u

/* DDR4 Overflow KV Tile 1 + Rare Batched Prefill FP32 Spill */
#define DDR_KV_K1_BASE     0xCA000000u /* 288 KB: K_cache_t1[12][12][32][64] */
#define DDR_KV_VT1_BASE    0xCA080000u /* 288 KB: Vt_cache_t1[12][12][64][32] */
#define DDR_PREF_VF_BASE   0xCA100000u /*  24 KB: V_f[24..31][768] FP32 (used only at l==11, M_pref>24) */
#define DDR_PREF_FC1F_BASE 0xCA120000u /* 360 KB: FC1_f spill rows (l>=4, large M_pref) */

#define DTCM_CACHE_WORDS   51200u      /* 204.8 KB in DTCM (~14 KB stack margin) */

static gpt2_layer_t g_layers[FSA_N_LAYERS];
static gpt2_model_t g_model;
static uint32_t     g_dtcm_param_cache[DTCM_CACHE_WORDS];
static float        g_v_scale[FSA_N_LAYERS];

/* Small 1-cycle DTCM scratch for Attention only (3 KB total; g_res/g_ln/g_q/g_k/g_v/g_fc1 live in SRAM!) */
static int8_t   g_attn[FSA_D_MODEL]     __attribute__((aligned(4)));
static int8_t   g_attn_chk[FSA_D_MODEL] __attribute__((aligned(4)));
static int8_t   g_p_all[FSA_D_MODEL]    __attribute__((aligned(4)));
static uint32_t g_scale_all[FSA_N_HEAD];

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

static inline int epi_wait_check(uint32_t tag) {
    if (epi_wait_done() != 0) {
        g_dbg_loc = 0xEE000000u | (tag & 0x00FFFFFFu);
        g_dbg_st  = g_epi_last_err;
        g_dbg_deq = epi_mmio_read(EPI_REG_STATUS);
        fsa_fc_status = 108;
        return -1;
    }
    return 0;
}

/* =========================================================================
 * Branchless RV32F Quantization Helpers (used ONLY for rare DDR4 spill rows
 * and g_v_scale[l] Vt rescale — 0 ULP identical to hardware RMM Mode 3)
 * ========================================================================= */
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

static __attribute__((noinline)) void quant_f32_to_i8_sram(const float *src, uint32_t dst_sram, int n, float inv) {
    volatile uint32_t *d32 = (volatile uint32_t *)(uintptr_t)dst_sram;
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

static __attribute__((noinline)) void pref_quant_row_to_ktiled_cpu(int m, const float *src, uint32_t k_tiles, float inv) {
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

/* =========================================================================
 * Fast FP32 Embed -> On-Chip SRAM (with exact 4-lane sum/sumsq stats)
 * ========================================================================= */
static void fast_embed_f32_stats(
    const gpt2_model_t *m, int tok, int pos,
    uint32_t res_sram_addr, float *sum_out, float *sumsq_out)
{
    const int D = m->d_model;
    const uint32_t *wte32 = (const uint32_t *)(m->wte + (int32_t)tok * D);
    const uint32_t *wpe32 = (const uint32_t *)(m->wpe + (int32_t)pos * D);
    volatile float *res_out = (volatile float *)(uintptr_t)res_sram_addr;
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
    if (sum_out)   *sum_out   = s;
    if (sumsq_out) *sumsq_out = sq;
}

/* =========================================================================
 * SRAM-First 2-Tier Param Cache for [Beta] - Hephaestus:
 *   1. 100% of all 25 LN gamma/beta pairs (75 KB) -> pinned in 16B-aligned SRAM (0 copy!)
 *   2. 100% of bias_proj (36 KB) + bias_fc2 (36 KB) -> pinned in SRAM (0 copy!)
 *   3. First 6 layers of bias_qkv (54 KB) -> SRAM; remaining 6 layers -> 1-cyc DTCM
 *   4. All 12 layers of bias_fc1 (144 KB) -> 1-cyc DTCM (staged per tile/batch via SRAM_BIAS_STG)
 * ========================================================================= */
static void *cache_copy_sram_first(
    uint32_t **sram_cur, uint32_t *sram_end,
    uint32_t **dtcm_cur, uint32_t *dtcm_end,
    const void *src, size_t nbytes)
{
    if (!src || nbytes == 0) return NULL;
    size_t nwords = (nbytes + 3u) >> 2;
    size_t aligned_words = (nwords + 3u) & ~((size_t)3u); /* keep 16-byte alignment in SRAM */
    uint32_t *dst;
    if ((size_t)(sram_end - *sram_cur) >= aligned_words) {
        dst = *sram_cur;
        *sram_cur += aligned_words;
    } else if ((size_t)(dtcm_end - *dtcm_cur) >= nwords) {
        dst = *dtcm_cur;
        *dtcm_cur += nwords;
    } else {
        return (void *)src; /* should never happen on GPT-2 small */
    }
    const uint32_t *s = (const uint32_t *)src;
    for (size_t i = 0; i < nwords; i++) dst[i] = s[i];
    return (void *)dst;
}

static __attribute__((noinline, optimize("Os"))) int gpt2_cache_params_beta(gpt2_model_t *m) {
    uint32_t *sp   = (uint32_t *)(uintptr_t)SRAM_CACHE_BASE;
    uint32_t *send = (uint32_t *)(uintptr_t)SRAM_CACHE_END;
    uint32_t *dp   = g_dtcm_param_cache;
    uint32_t *dend = g_dtcm_param_cache + DTCM_CACHE_WORDS;
    size_t D = (size_t)m->d_model;

    /* Priority 1: ALL 25 LN gamma/beta pairs MUST live in SRAM for zero-copy Mode 4 */
    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        L->ln1_gamma = (int16_t *)cache_copy_sram_first(&sp, send, &dp, dend, L->ln1_gamma, D * sizeof(int16_t));
        L->ln1_beta  = (int16_t *)cache_copy_sram_first(&sp, send, &dp, dend, L->ln1_beta,  D * sizeof(int16_t));
        L->ln2_gamma = (int16_t *)cache_copy_sram_first(&sp, send, &dp, dend, L->ln2_gamma, D * sizeof(int16_t));
        L->ln2_beta  = (int16_t *)cache_copy_sram_first(&sp, send, &dp, dend, L->ln2_beta,  D * sizeof(int16_t));
        if (!epi_is_sram_addr((uint32_t)(uintptr_t)L->ln1_gamma) ||
            !epi_is_sram_addr((uint32_t)(uintptr_t)L->ln1_beta)  ||
            !epi_is_sram_addr((uint32_t)(uintptr_t)L->ln2_gamma) ||
            !epi_is_sram_addr((uint32_t)(uintptr_t)L->ln2_beta)) {
            return -1;
        }
    }
    m->ln_f_gamma = (int16_t *)cache_copy_sram_first(&sp, send, &dp, dend, m->ln_f_gamma, D * sizeof(int16_t));
    m->ln_f_beta  = (int16_t *)cache_copy_sram_first(&sp, send, &dp, dend, m->ln_f_beta,  D * sizeof(int16_t));
    if (!epi_is_sram_addr((uint32_t)(uintptr_t)m->ln_f_gamma) ||
        !epi_is_sram_addr((uint32_t)(uintptr_t)m->ln_f_beta)) {
        return -1;
    }

    /* Priority 2: ALL bias_proj + bias_fc2 into SRAM (zero copy during Mode 2 Residual) */
    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        L->bias_proj = (const int32_t *)cache_copy_sram_first(&sp, send, &dp, dend, L->bias_proj, D * sizeof(int32_t));
        L->bias_fc2  = (const int32_t *)cache_copy_sram_first(&sp, send, &dp, dend, L->bias_fc2,  D * sizeof(int32_t));
    }

    /* Priority 3: First 6 layers of bias_qkv into remaining SRAM, rest into 1-cycle DTCM */
    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        L->bias_qkv = (const int32_t *)cache_copy_sram_first(&sp, send, &dp, dend, L->bias_qkv, 3u * D * sizeof(int32_t));
    }

    /* Priority 4: bias_fc1 into 1-cycle DTCM */
    for (int l = 0; l < m->n_layers; l++) {
        gpt2_layer_t *L = &m->layers[l];
        L->bias_fc1 = (const int32_t *)cache_copy_sram_first(&sp, send, &dp, dend, L->bias_fc1, (size_t)L->d_ff * sizeof(int32_t));
    }
    return 0;
}

/* =========================================================================
 * Zero-Copy M=1 SPAD Preload (skips CPU copy when input is already in SRAM!)
 * ========================================================================= */
static inline int preload_a_m1_sram(uint32_t sram_addr, int K) {
    uint32_t k_tiles = (uint32_t)(K / FSA_N);
#if FSA_V330
    uint32_t a_spad_base = fsa_v330_a_spad_base(k_tiles);
#else
    uint32_t a_spad_base = 64u;
#endif
    fsa_start();
    (void)fsa_poll_not_done(FSA_FC_SPINS);
    fsa_push_dma_s(FSA_DMA_LD_SRAM, 0, a_spad_base, 1, sram_addr,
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

static inline int preload_a_m1(const int8_t *in_i8, int K) {
    uint32_t addr = (uint32_t)(uintptr_t)in_i8;
    if (epi_is_sram_addr(addr)) {
        return preload_a_m1_sram(addr, K);
    }
    fsa_fc__copy(FSA_SRAM_PTR(FSA_FC_A_SRAM), (const volatile void *)in_i8, (size_t)K);
    return preload_a_m1_sram(FSA_FC_A_SRAM, K);
}

/* =========================================================================
 * Hardware Decode (M=1) LayerNorm + Overlapped Ping-Pong FC+Epilogue Helpers
 * ========================================================================= */
static __attribute__((noinline)) float epi_ln_m1_prestat(
    uint32_t res_sram, uint32_t out_sram, int d,
    const int16_t *gamma, const int16_t *beta)
{
    epi_launch_ln_m1_prestat(res_sram, out_sram, DEC_LN_SCRATCH,
                             (uint32_t)(uintptr_t)gamma,
                             (uint32_t)(uintptr_t)beta,
                             (uint32_t)d);
    if (epi_wait_check(0x100u) != 0) return 1.0f;
    return epi_read_f32(EPI_REG_OUT_SCALE);
}

/* Decode M=1: OutProj / FC2 + Mode 2 Residual In-Place + CALC_LN_STATS (overlapped with FSA!) */
static __attribute__((noinline)) void fsa_wl_fc_res_stats_epi(
    const fc_layer_t *fc, const int8_t *in_i8, uint32_t res_sram,
    int K, int N, const int32_t *bias,
    float sc_in_dyn, float sc_act_static)
{
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles = (uint32_t)(N / FSA_N);
    const float gain  = sc_in_dyn * fc->scale;
    const float bgain = sc_act_static * fc->scale;

    if (preload_a_m1(in_i8, K) != 0) return;

    const uint32_t nt_stride   = k_tiles * (uint32_t)(FSA_N * FSA_N);
    const uint32_t n_slots     = fsa_v330_ring_slots(k_tiles);
    const uint32_t a_spad_base = n_slots * (uint32_t)FSA_N;
    const uint32_t bmax        = fsa_v330_batch_max(k_tiles);
    const uint32_t n_batches   = (n_tiles + bmax - 1u) / bmax;

    /* Prime Batch 0 on FSA -> BUF0 */
    {
        uint32_t b0_n = (n_tiles < bmax) ? n_tiles : bmax;
        fsa_v330_launch_batch(fc->ddr_base, k_tiles, a_spad_base,
                              n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
    }

    int epi_pending = 0;
    for (uint32_t b = 1u; b < n_batches; b++) {
        uint32_t cur_base  = b * bmax;
        uint32_t cur_n     = n_tiles - cur_base;
        if (cur_n > bmax) cur_n = bmax;
        uint32_t prev_base = (b - 1u) * bmax;
        uint32_t prev_len  = bmax << 5;
        uint32_t cur_buf   = (b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        uint32_t prev_buf  = (b & 1u) ? FSA_V330_BUF0 : FSA_V330_BUF1;

        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return;
        }
        fsa_drain_cycles(32u);

        /* Wait previous Epilogue (reading cur_buf) BEFORE FSA overwrites cur_buf */
        if (epi_pending) {
            if (epi_wait_check(0x200u | b) != 0) return;
        }

        /* Launch FSA Batch b -> cur_buf FIRST, then immediately fire Epilogue on prev_buf! */
        fsa_v330_launch_batch(fc->ddr_base + cur_base * nt_stride,
                              k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

        uint32_t col = prev_base << 5;
        uint32_t dst_addr = res_sram + (col << 2);
        uint32_t ctrl = EPI_MODE_RESIDUAL | EPI_CTRL_CALC_LN_STATS |
                        (epi_pending ? EPI_CTRL_ACCUM_MAXABS : 0u);
        epi_mmio_write(EPI_REG_SRC_A,  prev_buf);
        epi_mmio_write(EPI_REG_SRC_C,  dst_addr);
        epi_mmio_write(EPI_REG_DST,    dst_addr);
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(prev_len, 1u, 0u));
        epi_mmio_write(EPI_REG_STRIDE, 0u);
        epi_write_f32(EPI_REG_GAIN,    gain);
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, prev_len, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        epi_pending = 1;
    }

    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return;
    }
    fsa_drain_cycles(32u);

    if (epi_pending) {
        if (epi_wait_check(0x2FEu) != 0) return;
    }

    /* Final batch Epilogue */
    {
        uint32_t last_b    = n_batches - 1u;
        uint32_t last_base = last_b * bmax;
        uint32_t last_n    = n_tiles - last_base;
        uint32_t last_len  = last_n << 5;
        uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        uint32_t col       = last_base << 5;
        uint32_t dst_addr  = res_sram + (col << 2);
        uint32_t ctrl      = EPI_MODE_RESIDUAL | EPI_CTRL_CALC_LN_STATS |
                             (epi_pending ? EPI_CTRL_ACCUM_MAXABS : 0u);
        epi_mmio_write(EPI_REG_SRC_A,  last_buf);
        epi_mmio_write(EPI_REG_SRC_C,  dst_addr);
        epi_mmio_write(EPI_REG_DST,    dst_addr);
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(last_len, 1u, 0u));
        epi_mmio_write(EPI_REG_STRIDE, 0u);
        epi_write_f32(EPI_REG_GAIN,    gain);
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, last_len, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        (void)epi_wait_check(0x2FFu);
    }
}

/* Decode M=1: FC1 + Mode 1 GELU (overlapped with FSA) -> Mode 3 INT8 Requant */
static __attribute__((noinline)) float fsa_wl_fc_dyn_gelu_epi(
    const fc_layer_t *fc, uint32_t in_sram, uint32_t out_i8_sram,
    int K, int N, const int32_t *bias,
    float sc_in_dyn, float sc_act_static)
{
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles = (uint32_t)(N / FSA_N);
    const float gain  = sc_in_dyn * fc->scale;
    const float bgain = sc_act_static * fc->scale;

    if (preload_a_m1_sram(in_sram, K) != 0) return 1.0f;

    const uint32_t nt_stride   = k_tiles * (uint32_t)(FSA_N * FSA_N);
    const uint32_t n_slots     = fsa_v330_ring_slots(k_tiles);
    const uint32_t a_spad_base = n_slots * (uint32_t)FSA_N;
    const uint32_t bmax        = fsa_v330_batch_max(k_tiles);
    const uint32_t n_batches   = (n_tiles + bmax - 1u) / bmax;

    {
        uint32_t b0_n = (n_tiles < bmax) ? n_tiles : bmax;
        fsa_v330_launch_batch(fc->ddr_base, k_tiles, a_spad_base,
                              n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
    }

    int epi_pending = 0;
    for (uint32_t b = 1u; b < n_batches; b++) {
        uint32_t cur_base  = b * bmax;
        uint32_t cur_n     = n_tiles - cur_base;
        if (cur_n > bmax) cur_n = bmax;
        uint32_t prev_base = (b - 1u) * bmax;
        uint32_t prev_len  = bmax << 5;
        uint32_t cur_buf   = (b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        uint32_t prev_buf  = (b & 1u) ? FSA_V330_BUF0 : FSA_V330_BUF1;

        if (FSA_FC_USE_IRQ) fsa_poll_done();
        else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
            fsa_fc_status = FSA_FC_ERR_TIMEOUT;
            return 1.0f;
        }
        fsa_drain_cycles(32u);

        if (epi_pending) {
            if (epi_wait_check(0x300u | b) != 0) return 1.0f;
        }

        fsa_v330_launch_batch(fc->ddr_base + cur_base * nt_stride,
                              k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

        uint32_t col = prev_base << 5;
        uint32_t ctrl = EPI_MODE_GELU | (epi_pending ? EPI_CTRL_ACCUM_MAXABS : 0u);
        epi_mmio_write(EPI_REG_SRC_A,  prev_buf);
        epi_mmio_write(EPI_REG_DST,    DEC_FC1F_SRAM + (col << 2));
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(prev_len, 1u, 0u));
        epi_mmio_write(EPI_REG_STRIDE, 0u);
        epi_write_f32(EPI_REG_GAIN,    gain);
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, prev_len, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        epi_pending = 1;
    }

    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return 1.0f;
    }
    fsa_drain_cycles(32u);

    if (epi_pending) {
        if (epi_wait_check(0x3FEu) != 0) return 1.0f;
    }

    {
        uint32_t last_b    = n_batches - 1u;
        uint32_t last_base = last_b * bmax;
        uint32_t last_n    = n_tiles - last_base;
        uint32_t last_len  = last_n << 5;
        uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        uint32_t col       = last_base << 5;
        uint32_t ctrl      = EPI_MODE_GELU | (epi_pending ? EPI_CTRL_ACCUM_MAXABS : 0u);
        epi_mmio_write(EPI_REG_SRC_A,  last_buf);
        epi_mmio_write(EPI_REG_DST,    DEC_FC1F_SRAM + (col << 2));
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(last_len, 1u, 0u));
        epi_mmio_write(EPI_REG_STRIDE, 0u);
        epi_write_f32(EPI_REG_GAIN,    gain);
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, last_len, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        if (epi_wait_check(0x3FFu) != 0) return 1.0f;
    }

    float maxabs = epi_read_f32(EPI_REG_MAX_ABS);
    float sc_out = maxabs * (1.0f / 127.0f);
    if (!(sc_out > 0.0f)) sc_out = 1.0f;

    epi_launch_requant_1d(DEC_FC1F_SRAM, out_i8_sram, (uint32_t)N, 1.0f / sc_out, 0, 0u);
    if (epi_wait_check(0x3F0u) != 0) return 1.0f;
    return sc_out;
}

/* Helper to fire Mode 0 on a Decode QKV batch (splits cleanly if a batch ever crosses D or 2*D).
 * Leaves the final sub-chunk running asynchronously so it overlaps the next FSA batch! */
static inline int epi_launch_qkv_m1_batch(
    uint32_t src_buf, uint32_t tile_start, uint32_t tile_cnt, uint32_t d_tiles,
    uint32_t q_sram, uint32_t k_sram, uint32_t vf_sram,
    const int32_t *bias, float gain, float bgain, int *v_started_io)
{
    uint32_t off = 0u;
    while (off < tile_cnt) {
        uint32_t p = tile_start + off;
        uint32_t seg_end;
        uint32_t dst_addr;
        uint32_t ctrl = EPI_MODE_DEQUANT_BIAS;
        if (p < d_tiles) {
            seg_end  = d_tiles;
            dst_addr = q_sram + (p << 5);
            ctrl    |= EPI_CTRL_OUT_I8_DIRECT;
        } else if (p < 2u * d_tiles) {
            seg_end  = 2u * d_tiles;
            dst_addr = k_sram + ((p - d_tiles) << 5);
            ctrl    |= EPI_CTRL_OUT_I8_DIRECT;
        } else {
            seg_end  = 3u * d_tiles;
            dst_addr = vf_sram + ((p - 2u * d_tiles) << 7);
            if (*v_started_io) ctrl |= EPI_CTRL_ACCUM_MAXABS;
            *v_started_io = 1;
        }
        uint32_t chunk_tiles = tile_cnt - off;
        if (p + chunk_tiles > seg_end) chunk_tiles = seg_end - p;
        uint32_t chunk_len = chunk_tiles << 5;
        uint32_t col       = p << 5;

        epi_mmio_write(EPI_REG_SRC_A,  src_buf + (off << 7));
        epi_mmio_write(EPI_REG_DST,    dst_addr);
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(chunk_len, 1u, 0u));
        epi_mmio_write(EPI_REG_STRIDE, 0u);
        epi_write_f32(EPI_REG_GAIN,    gain);
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, chunk_len, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        off += chunk_tiles;
        if (off < tile_cnt) {
            if (epi_wait_check(0x400u | p) != 0) return -1;
        }
    }
    return 0;
}

/* Decode M=1: QKV + Mode 0 (Q/K direct INT8, V FP32+maxabs) + Mode 3 V requant */
static __attribute__((noinline)) float fsa_wl_fc_dyn_qkv_epi(
    int l, int pos, const fc_layer_t *fc, uint32_t in_sram,
    uint32_t q_sram, uint32_t k_sram, uint32_t v_sram,
    int K, int D, const int32_t *bias,
    float sc_in_dyn, float sc_act_static)
{
    const uint32_t k_tiles = (uint32_t)(K / FSA_N);
    const uint32_t d_tiles = (uint32_t)(D / FSA_N);
    const uint32_t n_tiles = 3u * d_tiles;
    const float gain  = sc_in_dyn * fc->scale;
    const float bgain = sc_act_static * fc->scale;

    if (preload_a_m1_sram(in_sram, K) != 0) return 1.0f;

    const uint32_t nt_stride   = k_tiles * (uint32_t)(FSA_N * FSA_N);
    const uint32_t n_slots     = fsa_v330_ring_slots(k_tiles);
    const uint32_t a_spad_base = n_slots * (uint32_t)FSA_N;
    const uint32_t bmax        = fsa_v330_batch_max(k_tiles);
    const uint32_t n_batches   = (n_tiles + bmax - 1u) / bmax;

    {
        uint32_t b0_n = (n_tiles < bmax) ? n_tiles : bmax;
        fsa_v330_launch_batch(fc->ddr_base, k_tiles, a_spad_base,
                              n_slots, b0_n, FSA_V330_BUF0, FSA_FC_SPINS);
    }

    int epi_pending = 0;
    int v_started   = 0;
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

        if (epi_pending) {
            if (epi_wait_check(0x410u | b) != 0) return 1.0f;
        }

        fsa_v330_launch_batch(fc->ddr_base + cur_base * nt_stride,
                              k_tiles, a_spad_base, n_slots, cur_n, cur_buf, FSA_FC_SPINS);

        if (epi_launch_qkv_m1_batch(prev_buf, prev_base, bmax, d_tiles,
                                    q_sram, k_sram, DEC_VF_SRAM,
                                    bias, gain, bgain, &v_started) != 0) {
            return 1.0f;
        }
        epi_pending = 1;
    }

    if (FSA_FC_USE_IRQ) fsa_poll_done();
    else if (fsa_poll_state(FSA_STATE_DONE, FSA_FC_SPINS)) {
        fsa_fc_status = FSA_FC_ERR_TIMEOUT;
        return 1.0f;
    }
    fsa_drain_cycles(32u);

    if (epi_pending) {
        if (epi_wait_check(0x4FEu) != 0) return 1.0f;
    }

    {
        uint32_t last_b    = n_batches - 1u;
        uint32_t last_base = last_b * bmax;
        uint32_t last_n    = n_tiles - last_base;
        uint32_t last_buf  = (last_b & 1u) ? FSA_V330_BUF1 : FSA_V330_BUF0;
        if (epi_launch_qkv_m1_batch(last_buf, last_base, last_n, d_tiles,
                                    q_sram, k_sram, DEC_VF_SRAM,
                                    bias, gain, bgain, &v_started) != 0) {
            return 1.0f;
        }
        if (epi_wait_check(0x4FFu) != 0) return 1.0f;
    }

    float v_maxabs = epi_read_f32(EPI_REG_MAX_ABS);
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

    epi_launch_requant_1d(DEC_VF_SRAM, v_sram, (uint32_t)D, 1.0f / g_v_scale[l], 0, 0u);
    if (epi_wait_check(0x4F0u) != 0) return 1.0f;
    return g_v_scale[l];
}

/* =========================================================================
 * 2-Tile KV Cache Append & Attention (100% Bit-Exact vs v107_wp1)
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

static __attribute__((noinline)) void fsa_layer_attention_2tile(int l, int pos, const int8_t *q_vec, int8_t *attn_out) {
    const int n0    = FSA_KV_T0_SEQ;
    const int n1    = pos + 1 - FSA_KV_T0_SEQ;
    const int k_len = pos + 1;
    int32_t S[FSA_KV_MAX_SEQ];

    const uint32_t q_spad_base = fsa_v330_a_spad_base((uint32_t)(FSA_D_MODEL / FSA_N));

    if (preload_a_m1(q_vec, FSA_D_MODEL) != 0) return;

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

    if (preload_a_m1(g_p_all, FSA_D_MODEL) != 0) return;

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
}

/* CPU Golden Reference Attention (used ONLY for one-shot bit-exact self-verify) */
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
 * Single-Token Decode Step (100% Hardware Epilogue + Pre-Stat LN)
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
    fast_embed_f32_stats(m, token_id, pos, DEC_RES_SRAM, &sum_f, &sumsq_f);
    /* Seed hardware EPI_SUM/SUMSQ ONCE for Layer 0 LN1 (all subsequent LNs reuse Mode 2 stats directly!) */
    epi_write_f32(EPI_REG_SUM_F32,   sum_f);
    epi_write_f32(EPI_REG_SUMSQ_F32, sumsq_f);
    p->embed += rdcycle64() - t0;

    for (int l = 0; l < m->n_layers; l++) {
        const gpt2_layer_t *L = &m->layers[l];
        float sc_act = L->scale_act;
        fc_layer_t fc;

        t0 = rdcycle64();
        float sc_ln1 = epi_ln_m1_prestat(DEC_RES_SRAM, DEC_LN_OUT_SRAM, D, L->ln1_gamma, L->ln1_beta);
        p->nonlin += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_qkv.data;
        fc.K = D; fc.N = 3 * D; fc.scale = L->w_qkv.scale;
        float sc_attn = fsa_wl_fc_dyn_qkv_epi(l, pos, &fc, DEC_LN_OUT_SRAM,
                                              DEC_Q_SRAM, DEC_K_SRAM, DEC_V_SRAM,
                                              D, D, L->bias_qkv, sc_ln1, sc_act);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        t0 = rdcycle64();
        kv_append_2tile(l, pos,
                        (const int8_t *)(uintptr_t)DEC_K_SRAM,
                        (const int8_t *)(uintptr_t)DEC_V_SRAM);
        if (pos < FSA_KV_T0_SEQ) {
            fsa_layer_attention(l, pos, (const int8_t *)(uintptr_t)DEC_Q_SRAM, g_attn);
            p->attn_fsa += rdcycle64() - t0;
        } else {
            fsa_layer_attention_2tile(l, pos, (const int8_t *)(uintptr_t)DEC_Q_SRAM, g_attn);
            p->attn_2tile += rdcycle64() - t0;
        }
        if (fsa_fc_status != 0) return -1;

        if (verify_vs_cpu && max_err_out) {
            cpu_layer_attention_2tile(l, pos, (const int8_t *)(uintptr_t)DEC_Q_SRAM, g_attn_chk);
            for (int i = 0; i < D; i++) {
                int32_t diff = (int32_t)g_attn[i] - (int32_t)g_attn_chk[i];
                if (diff < 0) diff = -diff;
                if ((uint32_t)diff > *max_err_out) *max_err_out = (uint32_t)diff;
            }
        }

        /* Fused OutProj + Mode 2 Residual1 In-Place + CALC_LN_STATS -> feeds LN2 directly */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_proj.data;
        fc.K = D; fc.N = D; fc.scale = L->w_proj.scale;
        fsa_wl_fc_res_stats_epi(&fc, g_attn, DEC_RES_SRAM, D, D, L->bias_proj, sc_attn, sc_act);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        t0 = rdcycle64();
        float sc_ln2 = epi_ln_m1_prestat(DEC_RES_SRAM, DEC_LN_OUT_SRAM, D, L->ln2_gamma, L->ln2_beta);
        p->nonlin += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* Fused FC1 + Mode 1 Hardware GELU LUT + Mode 3 Requant */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc1.data;
        fc.K = D; fc.N = DF; fc.scale = L->w_fc1.scale;
        float sc_gelu = fsa_wl_fc_dyn_gelu_epi(&fc, DEC_LN_OUT_SRAM, DEC_FC1_OUT_SRAM,
                                               D, DF, L->bias_fc1, sc_ln2, sc_act);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        /* Fused FC2 + Mode 2 Residual2 In-Place + CALC_LN_STATS -> feeds next LN1 / FinalLN directly */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc2.data;
        fc.K = DF; fc.N = D; fc.scale = L->w_fc2.scale;
        fsa_wl_fc_res_stats_epi(&fc, (const int8_t *)(uintptr_t)DEC_FC1_OUT_SRAM,
                                DEC_RES_SRAM, DF, D, L->bias_fc2, sc_gelu, sc_act);
        p->gemm += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;
    }

    int next_tok = 0;
    if (run_lm_head) {
        t0 = rdcycle64();
        (void)epi_ln_m1_prestat(DEC_RES_SRAM, DEC_LN_OUT_SRAM, D, m->ln_f_gamma, m->ln_f_beta);
        p->lnf += rdcycle64() - t0;
        if (fsa_fc_status != 0) return -1;

        t0 = rdcycle64();
        next_tok = fsa_wl_fc_argmax(&m->lm_head, (const int8_t *)(uintptr_t)DEC_LN_OUT_SRAM,
                                    D, m->vocab_size, m->real_vocab_size);
        p->head += rdcycle64() - t0;
    }

    p->total += rdcycle64() - t_step0;
    return next_tok;
}

#if FSA_BATCHED_PREFILL
/* =========================================================================
 * [Beta] - Hephaestus Batched Prefill (M_pref = 2..32, 100% Hardware Epilogue)
 *   - Res[0..31][768] is 100% contiguous in PREF_RES_SRAM (0x20052000..0x20069FFF, 96 KB)
 *   - LN1 / LN2: 1 single Mode 4 Batched 2-Pass + Auto-Requant K-tiled launch for ALL M_pref rows
 *   - QKV / OutProj / FC1+GELU / FC2: overlapped Ping-Pong (FSA runs nt while Epilogue runs nt-1)
 *   - Rare DDR4 spill rows (V_f at l==11 m>=24; FC1_f at l>=4 high m) STILL compute 100% in
 *     hardware Epilogue via SRAM_OT_TILE staging -> pure 32-word copy to DDR4 (ZERO CPU FP32!)
 * ========================================================================= */
static inline uint32_t pref_res_addr(int m) {
    return PREF_RES_SRAM + (uint32_t)m * (uint32_t)(FSA_D_MODEL * 4);
}

static inline int8_t *pref_q_row(int m) {
    return (int8_t *)(uintptr_t)(PREF_Q_SRAM + (uint32_t)m * (uint32_t)FSA_D_MODEL);
}

/* V_f SRAM rows: m=0..23 in PREF_VF_SRAM (72 KB), m=24..31 in dead Vt[l+1] (24 KB, l<11). */
static inline int pref_vf_sram_count(int l, int M_pref) {
    int cap = (l < (FSA_N_LAYERS - 1)) ? 32 : 24;
    return (M_pref < cap) ? M_pref : cap;
}

static inline uint32_t pref_vf_sram_addr(int l, int m) {
    if (m < 24) return PREF_VF_SRAM + (uint32_t)m * (uint32_t)(FSA_D_MODEL * 4);
    return SRAM_KV_VT_BASE + (uint32_t)(l + 1) * 24576u
         + (uint32_t)(m - 24) * (uint32_t)(FSA_D_MODEL * 4);
}

static inline float *pref_vf_ddr_ptr(int m) {
    return (float *)(uintptr_t)(DDR_PREF_VF_BASE + (uint32_t)(m - 24) * (uint32_t)(FSA_D_MODEL * 4));
}

/* FC1_f SRAM rows: m=0..1 in PREF_Q_SRAM (24 KB), then 2*(11-l) in dead K[l+1..11]
 * and 2*(11-l) in dead Vt[l+1..11] -> 100% SRAM for l=0..3, graceful spill for l>=4 large M_pref. */
static inline int pref_fc1f_sram_count(int l, int M_pref) {
    int cap = 2 + 4 * (FSA_N_LAYERS - 1 - l);
    return (M_pref < cap) ? M_pref : cap;
}

static inline uint32_t pref_fc1f_sram_addr(int l, int m) {
    if (m < 2) return PREF_Q_SRAM + (uint32_t)m * (uint32_t)(FSA_D_FF * 4);
    int k_rows = 2 * (FSA_N_LAYERS - 1 - l);
    int rem = m - 2;
    if (rem < k_rows) {
        return SRAM_KV_K_BASE + (uint32_t)(l + 1) * 24576u
             + (uint32_t)rem * (uint32_t)(FSA_D_FF * 4);
    }
    rem -= k_rows;
    return SRAM_KV_VT_BASE + (uint32_t)(l + 1) * 24576u
         + (uint32_t)rem * (uint32_t)(FSA_D_FF * 4);
}

static inline float *pref_fc1f_ddr_ptr(int l, int m) {
    int sram_cnt = 2 + 4 * (FSA_N_LAYERS - 1 - l);
    return (float *)(uintptr_t)(DDR_PREF_FC1F_BASE + (uint32_t)(m - sram_cnt) * (uint32_t)(FSA_D_FF * 4));
}

/* Pure 32-word copy draining one completed N-tile of DDR4 spill rows out of SRAM_OT_TILE */
static inline void drain_spill_tile_to_ddr(uint32_t col, int sram_rows, int M_pref,
                                           int is_fc1, int l)
{
    for (int m = sram_rows; m < M_pref; m++) {
        const volatile uint32_t *src = (const volatile uint32_t *)(uintptr_t)(
            SRAM_OT_TILE + (uint32_t)(m - sram_rows) * 128u);
        volatile uint32_t *dst = is_fc1
            ? (volatile uint32_t *)(pref_fc1f_ddr_ptr(l, m) + col)
            : (volatile uint32_t *)(pref_vf_ddr_ptr(m) + col);
        for (int w = 0; w < 32; w++) dst[w] = src[w];
    }
}

/* Flush 1..4 quantized V rows staged in SRAM_OT_TILE (4 x 768 B = 3 KB) to SRAM_KV_VT_BASE.
 * Called strictly BEFORE pref_run_attn_range so SRAM_OT_TILE has zero conflict. */
static __attribute__((noinline)) void pref_flush_vt_buf(int l, int q_base, int q_cnt) {
    const int8_t *vbase = (const int8_t *)(uintptr_t)SRAM_OT_TILE;
    if (q_cnt == 4 && ((q_base & 3) == 0)) {
        const int8_t *v0 = vbase;
        const int8_t *v1 = vbase + FSA_D_MODEL;
        const int8_t *v2 = vbase + 2 * FSA_D_MODEL;
        const int8_t *v3 = vbase + 3 * FSA_D_MODEL;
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
            const int8_t *vs_all = vbase + k * FSA_D_MODEL;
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

static __attribute__((noinline)) int pref_run_attn_range(
    int l, int m_start, int m_end, int M_pref,
    float *sc_attn_out, float cur_v_scale,
    int verify_vs_cpu, uint32_t *max_err_out)
{
    const volatile int32_t *ot = (const volatile int32_t *)(uintptr_t)SRAM_OT_TILE;

    for (int m = m_start; m < m_end; m++) sc_attn_out[m] = cur_v_scale;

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

/* Batched Prefill LN (1 hardware launch for all M_pref rows -> K-tiled PREF_XQ_SRAM!) */
static __attribute__((noinline)) int pref_ln_batched_epi(
    int M_pref, int D, const int16_t *gamma, const int16_t *beta, float *sc_out_arr)
{
    epi_launch_ln_batched(PREF_RES_SRAM, (uint32_t)(D * 4),
                          PREF_XQ_SRAM, 0u, PREF_LN_SCRATCH,
                          (uint32_t)(uintptr_t)gamma,
                          (uint32_t)(uintptr_t)beta,
                          (uint32_t)D, (uint32_t)M_pref, 1 /* ktiled */);
    if (epi_wait_check(0x500u) != 0) return -1;

    for (int m = 0; m < M_pref; m++) {
        float ma = epi_read_f32(EPI_REG_ROW_MAX(m));
        float sc = ma * (1.0f / 127.0f);
        if (!(sc > 0.0f)) sc = 1.0f;
        sc_out_arr[m] = sc;
    }
    return 0;
}

/* Batched M=32 OutProj & FC2 + Mode 2 Residual In-Place (overlapped with FSA!) */
static __attribute__((noinline)) int pref_fc_m32_res_epi(
    int M_pref, const fc_layer_t *fc, int K, int N, const int32_t *bias,
    const float *sc_in_dyn, float sc_act_static)
{
    const uint32_t k_tiles   = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles   = (uint32_t)(N / FSA_N);
    const uint32_t nt_stride = k_tiles << 10;
    const float    w_scale   = fc->scale;
    const float    bgain     = sc_act_static * w_scale;

    /* Program PER_ROW_GAIN table ONCE for all 24 N-tiles (idle before loop) */
    for (int m = 0; m < M_pref; m++) {
        epi_write_f32(EPI_REG_ROW_GAIN(m), sc_in_dyn[m] * w_scale);
    }

    fsa_v330_launch_gemm_m32(fc->ddr_base, PREF_XQ_SRAM, k_tiles, PREF_C_BUF0, FSA_FC_SPINS);

    int epi_pending = 0;
    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (pref_wait_m32_done() != 0) return -1;
        if (epi_pending) {
            if (epi_wait_check(0x600u | nt) != 0) return -1;
        }

        uint32_t cur_buf  = (nt & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
        uint32_t prev_buf = (nt & 1u) ? PREF_C_BUF0 : PREF_C_BUF1;
        fsa_v330_launch_gemm_m32(fc->ddr_base + nt * nt_stride, PREF_XQ_SRAM, k_tiles, cur_buf, FSA_FC_SPINS);

        uint32_t col      = (nt - 1u) << 5;
        uint32_t res_col  = PREF_RES_SRAM + (col << 2);
        uint32_t ctrl     = EPI_MODE_RESIDUAL | EPI_CTRL_PER_ROW_GAIN;
        epi_mmio_write(EPI_REG_SRC_A,  prev_buf);
        epi_mmio_write(EPI_REG_SRC_C,  res_col);
        epi_mmio_write(EPI_REG_DST,    res_col);
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(FSA_N, (uint32_t)M_pref, 0u));
        epi_mmio_write(EPI_REG_STRIDE, epi_pack_stride(128u, (uint32_t)(FSA_D_MODEL * 4)));
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, FSA_N, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        epi_pending = 1;
    }

    if (pref_wait_m32_done() != 0) return -1;
    if (epi_pending) {
        if (epi_wait_check(0x6FEu) != 0) return -1;
    }
    {
        uint32_t last     = n_tiles - 1u;
        uint32_t last_buf = (last & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
        uint32_t col      = last << 5;
        uint32_t res_col  = PREF_RES_SRAM + (col << 2);
        uint32_t ctrl     = EPI_MODE_RESIDUAL | EPI_CTRL_PER_ROW_GAIN;
        epi_mmio_write(EPI_REG_SRC_A,  last_buf);
        epi_mmio_write(EPI_REG_SRC_C,  res_col);
        epi_mmio_write(EPI_REG_DST,    res_col);
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(FSA_N, (uint32_t)M_pref, 0u));
        epi_mmio_write(EPI_REG_STRIDE, epi_pack_stride(128u, (uint32_t)(FSA_D_MODEL * 4)));
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, FSA_N, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        if (epi_wait_check(0x6FFu) != 0) return -1;
    }
    return 0;
}

/* Batched M=32 FC1 + Mode 1 Hardware GELU (overlapped with FSA) -> Mode 3 K-Tiled Requant */
static __attribute__((noinline)) int pref_fc_m32_dyn_gelu_epi(
    int l, int M_pref, const fc_layer_t *fc, int K, int N, const int32_t *bias,
    const float *sc_in_dyn, float sc_act_static, float *sc_out_arr)
{
    const uint32_t k_tiles   = (uint32_t)(K / FSA_N);
    const uint32_t n_tiles   = (uint32_t)(N / FSA_N);
    const uint32_t nt_stride = k_tiles << 10;
    const float    w_scale   = fc->scale;
    const float    bgain     = sc_act_static * w_scale;
    const int      sram_rows = pref_fc1f_sram_count(l, M_pref);
    const int      has_spill = (sram_rows < M_pref);

    uint32_t row_base_sram[FSA_N];
    for (int m = 0; m < sram_rows; m++) row_base_sram[m] = pref_fc1f_sram_addr(l, m);
    for (int m = 0; m < M_pref; m++) {
        epi_write_f32(EPI_REG_ROW_GAIN(m), sc_in_dyn[m] * w_scale);
    }

    fsa_v330_launch_gemm_m32(fc->ddr_base, PREF_XQ_SRAM, k_tiles, PREF_C_BUF0, FSA_FC_SPINS);

    int epi_pending = 0;
    uint32_t spill_col_pending = 0u;

    for (uint32_t nt = 1u; nt < n_tiles; nt++) {
        if (pref_wait_m32_done() != 0) return -1;
        if (epi_pending) {
            if (epi_wait_check(0x700u | nt) != 0) return -1;
        }

        uint32_t cur_buf  = (nt & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
        uint32_t prev_buf = (nt & 1u) ? PREF_C_BUF0 : PREF_C_BUF1;
        fsa_v330_launch_gemm_m32(fc->ddr_base + nt * nt_stride, PREF_XQ_SRAM, k_tiles, cur_buf, FSA_FC_SPINS);

        /* Drain previous tile's DDR4 spill rows out of SRAM_OT_TILE while FSA runs cur tile */
        if (epi_pending && has_spill) {
            drain_spill_tile_to_ddr(spill_col_pending, sram_rows, M_pref, 1, l);
        }

        uint32_t col = (nt - 1u) << 5;
        for (int m = 0; m < sram_rows; m++) {
            epi_mmio_write(EPI_REG_ROW_DST(m), row_base_sram[m] + (col << 2));
        }
        for (int m = sram_rows; m < M_pref; m++) {
            epi_mmio_write(EPI_REG_ROW_DST(m), SRAM_OT_TILE + (uint32_t)(m - sram_rows) * 128u);
        }
        uint32_t ctrl = EPI_MODE_GELU | EPI_CTRL_PER_ROW_GAIN | EPI_CTRL_USE_ROW_DST |
                        (epi_pending ? EPI_CTRL_ACCUM_MAXABS : 0u);
        epi_mmio_write(EPI_REG_SRC_A,  prev_buf);
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(FSA_N, (uint32_t)M_pref, 0u));
        epi_mmio_write(EPI_REG_STRIDE, epi_pack_stride(128u, 0u));
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, FSA_N, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        epi_pending       = 1;
        spill_col_pending = col;
    }

    if (pref_wait_m32_done() != 0) return -1;
    if (epi_pending) {
        if (epi_wait_check(0x7FEu) != 0) return -1;
        if (has_spill) drain_spill_tile_to_ddr(spill_col_pending, sram_rows, M_pref, 1, l);
    }

    {
        uint32_t last     = n_tiles - 1u;
        uint32_t last_buf = (last & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
        uint32_t col      = last << 5;
        for (int m = 0; m < sram_rows; m++) {
            epi_mmio_write(EPI_REG_ROW_DST(m), row_base_sram[m] + (col << 2));
        }
        for (int m = sram_rows; m < M_pref; m++) {
            epi_mmio_write(EPI_REG_ROW_DST(m), SRAM_OT_TILE + (uint32_t)(m - sram_rows) * 128u);
        }
        uint32_t ctrl = EPI_MODE_GELU | EPI_CTRL_PER_ROW_GAIN | EPI_CTRL_USE_ROW_DST |
                        (epi_pending ? EPI_CTRL_ACCUM_MAXABS : 0u);
        epi_mmio_write(EPI_REG_SRC_A,  last_buf);
        epi_mmio_write(EPI_REG_DIM,    epi_pack_dim(FSA_N, (uint32_t)M_pref, 0u));
        epi_mmio_write(EPI_REG_STRIDE, epi_pack_stride(128u, 0u));
        epi_write_f32(EPI_REG_BGAIN,   bgain);
        if (bias) {
            uint32_t b_sram = epi_stage_bias_sram(bias + col, FSA_N, SRAM_BIAS_STG);
            epi_mmio_write(EPI_REG_SRC_B, b_sram);
            ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
        }
        epi_start(ctrl);
        if (epi_wait_check(0x7FFu) != 0) return -1;
        if (has_spill) drain_spill_tile_to_ddr(col, sram_rows, M_pref, 1, l);
    }

    /* Compute exact per-row scales from hardware EPI_ROW_MAX[0..M_pref-1] & requantize K-tiled */
    for (int m = 0; m < M_pref; m++) {
        float ma = epi_read_f32(EPI_REG_ROW_MAX(m));
        float sc_out = ma * (1.0f / 127.0f);
        if (!(sc_out > 0.0f)) sc_out = 1.0f;
        sc_out_arr[m] = sc_out;
    }

    /* Hardware Mode 3 K-tiled requant for all SRAM rows (0..sram_rows-1) */
    for (int m = 0; m < sram_rows; m++) {
        epi_launch_requant_1d(row_base_sram[m], PREF_XQ_SRAM, (uint32_t)N,
                              1.0f / sc_out_arr[m], 1 /* ktiled */, (uint32_t)m);
        if (epi_wait_check(0x780u | (uint32_t)m) != 0) return -1;
    }

    /* CPU exact RMM K-tiled requant for rare DDR4 spill rows (l>=4, large M_pref) */
    for (int m = sram_rows; m < M_pref; m++) {
        pref_quant_row_to_ktiled_cpu(m, pref_fc1f_ddr_ptr(l, m), n_tiles, 1.0f / sc_out_arr[m]);
    }
    return 0;
}

/* Helper to launch Mode 0 on one finished Prefill QKV N-tile (p in 0..71) asynchronously */
static inline void pref_qkv_launch_tile_epi(
    int l, int M_pref, uint32_t p, uint32_t d_tiles, uint32_t prev_buf,
    const int32_t *bias, float bgain, int sram_v_rows, const uint32_t *vf_base_sram)
{
    uint32_t col  = p << 5;
    uint32_t ctrl = EPI_MODE_DEQUANT_BIAS | EPI_CTRL_PER_ROW_GAIN;
    epi_mmio_write(EPI_REG_SRC_A, prev_buf);
    epi_mmio_write(EPI_REG_DIM,   epi_pack_dim(FSA_N, (uint32_t)M_pref, 0u));
    epi_write_f32(EPI_REG_BGAIN,  bgain);
    if (bias) {
        uint32_t b_sram = epi_stage_bias_sram(bias + col, FSA_N, SRAM_BIAS_STG);
        epi_mmio_write(EPI_REG_SRC_B, b_sram);
        ctrl |= EPI_CTRL_USE_BIAS | EPI_CTRL_BIAS_PRELOAD;
    }
    if (p < d_tiles) {
        /* Q: direct INT8 -> PREF_Q_SRAM[m][col..col+31] (stride = 768) */
        epi_mmio_write(EPI_REG_DST,    PREF_Q_SRAM + col);
        epi_mmio_write(EPI_REG_STRIDE, epi_pack_stride(128u, (uint32_t)FSA_D_MODEL));
        ctrl |= EPI_CTRL_OUT_I8_DIRECT;
    } else if (p < 2u * d_tiles) {
        /* K: direct INT8 -> SRAM_KV_K_BASE (stride = 64, zero intermediate K buffer!) */
        uint32_t kcol  = col - (uint32_t)FSA_D_MODEL;
        uint32_t h     = kcol >> 6;
        uint32_t half  = kcol & 32u;
        uint32_t kbase = SRAM_KV_K_BASE + (uint32_t)(l * FSA_N_HEAD + (int)h) * 2048u + half;
        epi_mmio_write(EPI_REG_DST,    kbase);
        epi_mmio_write(EPI_REG_STRIDE, epi_pack_stride(128u, 64u));
        ctrl |= EPI_CTRL_OUT_I8_DIRECT;
    } else {
        /* V: FP32 + per-row max_abs -> USE_ROW_DST */
        uint32_t vcol = col - 2u * (uint32_t)FSA_D_MODEL;
        for (int m = 0; m < sram_v_rows; m++) {
            epi_mmio_write(EPI_REG_ROW_DST(m), vf_base_sram[m] + (vcol << 2));
        }
        for (int m = sram_v_rows; m < M_pref; m++) {
            epi_mmio_write(EPI_REG_ROW_DST(m), SRAM_OT_TILE + (uint32_t)(m - sram_v_rows) * 128u);
        }
        epi_mmio_write(EPI_REG_STRIDE, epi_pack_stride(128u, 0u));
        ctrl |= EPI_CTRL_USE_ROW_DST;
        if (p > 2u * d_tiles) ctrl |= EPI_CTRL_ACCUM_MAXABS;
    }
    epi_start(ctrl);
}

/* Complete [Beta] - Hephaestus Batched Prefill for pos = 0 .. M_pref-1 (M_pref <= 32) */
static __attribute__((noinline)) int run_prefill_batched_mdsl(
    const gpt2_model_t *m_model, const uint16_t *pids, int M_pref,
    int run_lm_head, int verify_vs_cpu, uint32_t *max_err_out,
    step_prof_t *p)
{
    const int D  = m_model->d_model;
    const int DF = m_model->layers[0].d_ff;
    const uint32_t k_tiles_d  = (uint32_t)(D / FSA_N);  /* 24 */
    const uint32_t d_tiles    = (uint32_t)(D / FSA_N);  /* 24 */
    const uint32_t qkv_tiles  = 3u * d_tiles;           /* 72 */
    const uint32_t qkv_stride = k_tiles_d << 10;

    float sc_a[FSA_N], sc_b[FSA_N], v_maxabs[FSA_N];
    uint32_t vf_base_sram[FSA_N];

    uint64_t t_pref0 = rdcycle64();

    /* 0. Batched Embed for m = 0..M_pref-1 straight into contiguous PREF_RES_SRAM[0..31] */
    uint64_t t0 = rdcycle64();
    for (int m = 0; m < M_pref; m++) {
        fast_embed_f32_stats(m_model, (int)pids[m], m, pref_res_addr(m), NULL, NULL);
    }
    p->embed += rdcycle64() - t0;

    for (int l = 0; l < m_model->n_layers; l++) {
        const gpt2_layer_t *L = &m_model->layers[l];
        float sc_act = L->scale_act;
        fc_layer_t fc;

        /* 1. Batched Mode 4 LN1 -> K-tiled PREF_XQ_SRAM (1 single HW launch for all M_pref rows!) */
        t0 = rdcycle64();
        if (pref_ln_batched_epi(M_pref, D, L->ln1_gamma, L->ln1_beta, sc_a) != 0) return -1;
        p->nonlin += rdcycle64() - t0;

        /* 2. Batched M=32 QKV GEMM + Overlapped Mode 0 Epilogue (72 N-tiles) */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_qkv.data;
        fc.K = D; fc.N = 3 * D; fc.scale = L->w_qkv.scale;
        {
            const float w_scale     = fc.scale;
            const float bgain       = sc_act * w_scale;
            const int   sram_v_rows = pref_vf_sram_count(l, M_pref);
            const int   has_v_spill = (sram_v_rows < M_pref);
            for (int m = 0; m < sram_v_rows; m++) vf_base_sram[m] = pref_vf_sram_addr(l, m);
            for (int m = 0; m < M_pref; m++) {
                epi_write_f32(EPI_REG_ROW_GAIN(m), sc_a[m] * w_scale);
            }

            fsa_v330_launch_gemm_m32(fc.ddr_base, PREF_XQ_SRAM, k_tiles_d, PREF_C_BUF0, FSA_FC_SPINS);

            int epi_pending = 0;
            int prev_was_v  = 0;
            uint32_t prev_vcol = 0u;
            for (uint32_t nt = 1u; nt < qkv_tiles; nt++) {
                if (pref_wait_m32_done() != 0) return -1;
                if (epi_pending) {
                    if (epi_wait_check(0x800u | nt) != 0) return -1;
                }
                uint32_t cur_buf  = (nt & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
                uint32_t prev_buf = (nt & 1u) ? PREF_C_BUF0 : PREF_C_BUF1;
                fsa_v330_launch_gemm_m32(fc.ddr_base + nt * qkv_stride, PREF_XQ_SRAM, k_tiles_d, cur_buf, FSA_FC_SPINS);

                if (prev_was_v && has_v_spill) {
                    drain_spill_tile_to_ddr(prev_vcol, sram_v_rows, M_pref, 0, l);
                }

                uint32_t p_tile = nt - 1u;
                pref_qkv_launch_tile_epi(l, M_pref, p_tile, d_tiles, prev_buf,
                                         L->bias_qkv, bgain, sram_v_rows, vf_base_sram);
                epi_pending = 1;
                prev_was_v  = (p_tile >= 2u * d_tiles);
                if (prev_was_v) prev_vcol = (p_tile - 2u * d_tiles) << 5;
            }
            if (pref_wait_m32_done() != 0) return -1;
            if (epi_pending) {
                if (epi_wait_check(0x8FEu) != 0) return -1;
                if (prev_was_v && has_v_spill) {
                    drain_spill_tile_to_ddr(prev_vcol, sram_v_rows, M_pref, 0, l);
                }
            }
            {
                uint32_t last     = qkv_tiles - 1u;
                uint32_t last_buf = (last & 1u) ? PREF_C_BUF1 : PREF_C_BUF0;
                pref_qkv_launch_tile_epi(l, M_pref, last, d_tiles, last_buf,
                                         L->bias_qkv, bgain, sram_v_rows, vf_base_sram);
                if (epi_wait_check(0x8FFu) != 0) return -1;
                if (has_v_spill) {
                    drain_spill_tile_to_ddr((last - 2u * d_tiles) << 5, sram_v_rows, M_pref, 0, l);
                }
            }
            for (int m = 0; m < M_pref; m++) {
                v_maxabs[m] = epi_read_f32(EPI_REG_ROW_MAX(m));
            }
        }
        p->gemm += rdcycle64() - t0;

        /* 3. Exact sequential g_v_scale[l] replay + Hardware Mode 3 V requant + Batched FlashAttention */
        t0 = rdcycle64();
        {
            const int sram_v_rows = pref_vf_sram_count(l, M_pref);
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
                uint32_t v_dst_sram = SRAM_OT_TILE + (uint32_t)vt_cnt * (uint32_t)FSA_D_MODEL;
                if (m < sram_v_rows) {
                    epi_launch_requant_1d(vf_base_sram[m], v_dst_sram, (uint32_t)D,
                                          1.0f / g_v_scale[l], 0, 0u);
                    if (epi_wait_check(0x900u | (uint32_t)m) != 0) return -1;
                } else {
                    quant_f32_to_i8_sram(pref_vf_ddr_ptr(m), v_dst_sram, D, 1.0f / g_v_scale[l]);
                }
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

        /* 4. Batched M=32 OutProj + Overlapped Mode 2 Residual1 In-Place */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_proj.data;
        fc.K = D; fc.N = D; fc.scale = L->w_proj.scale;
        if (pref_fc_m32_res_epi(M_pref, &fc, D, D, L->bias_proj, sc_b, sc_act) != 0) return -1;
        p->gemm += rdcycle64() - t0;

        /* 5. Batched Mode 4 LN2 -> K-tiled PREF_XQ_SRAM (1 single HW launch!) */
        t0 = rdcycle64();
        if (pref_ln_batched_epi(M_pref, D, L->ln2_gamma, L->ln2_beta, sc_a) != 0) return -1;
        p->nonlin += rdcycle64() - t0;

        /* 6. Batched M=32 FC1 + Overlapped Mode 1 Hardware GELU -> Mode 3 K-Tiled PREF_XQ_SRAM */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc1.data;
        fc.K = D; fc.N = DF; fc.scale = L->w_fc1.scale;
        if (pref_fc_m32_dyn_gelu_epi(l, M_pref, &fc, D, DF, L->bias_fc1, sc_a, sc_act, sc_b) != 0) return -1;
        p->gemm += rdcycle64() - t0;

        /* 7. Batched M=32 FC2 + Overlapped Mode 2 Residual2 In-Place */
        t0 = rdcycle64();
        fc.ddr_base = (uint32_t)(uintptr_t)L->w_fc2.data;
        fc.K = DF; fc.N = D; fc.scale = L->w_fc2.scale;
        if (pref_fc_m32_res_epi(M_pref, &fc, DF, D, L->bias_fc2, sc_b, sc_act) != 0) return -1;
        p->gemm += rdcycle64() - t0;
    }

    /* 8. Final LN (Mode 4, 1 row m_last) -> PREF_Q_SRAM (zero overlap with PREF_RES_SRAM/FSA_FC_A_SRAM!) -> LM-Head */
    int next_tok = 0;
    if (run_lm_head) {
        int m_last = M_pref - 1;
        t0 = rdcycle64();
        epi_launch_ln_batched(pref_res_addr(m_last), 0u,
                              PREF_Q_SRAM, 0u, PREF_LN_SCRATCH,
                              (uint32_t)(uintptr_t)m_model->ln_f_gamma,
                              (uint32_t)(uintptr_t)m_model->ln_f_beta,
                              (uint32_t)D, 1u, 0 /* linear */);
        if (epi_wait_check(0xA00u) != 0) return -1;
        p->lnf += rdcycle64() - t0;

        t0 = rdcycle64();
        next_tok = fsa_wl_fc_argmax(&m_model->lm_head, (const int8_t *)(uintptr_t)PREF_Q_SRAM,
                                    D, m_model->vocab_size, m_model->real_vocab_size);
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
    mir[5]  = 0u;          /* max_attn_err */
    mir[10] = OUT_REC_WORDS * 4u;
    mir[11] = OUT_REC_BASE - MIRROR_BASE;
    mir[12] = 0xFFFFFFFFu; /* failing_case_idx */
    mir[13] = 0u;          /* dbg_loc */
    mir[14] = 0u;          /* dbg_st  */
    mir[15] = 0u;          /* dbg_deq */

#if defined(FSA_V107_SEQ) && !defined(FSA_HOST_TEST)
    if (FSA_MMIO_READ(FSA_REG_SEQ_MAGIC) != FSA_SEQ_MAGIC_VAL) {
        mir[3] = 107u;
        mir[1] = 0xFA5AEEEEu;
        for (;;) { __asm__ volatile("wfi"); }
    }
#endif
#if !defined(FSA_HOST_TEST)
    if (epi_probe_magic() != 0) {
        mir[3] = 108u;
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
    gpt2_model_init_from_ddr(&g_model, g_layers);
    if (gpt2_cache_params_beta(&g_model) != 0) {
        mir[3] = 109u;
        mir[1] = 0xFA5AEEEEu;
        for (;;) { __asm__ volatile("wfi"); }
    }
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
