/*
 * gpt2_kvcache.h — KV cache for multi-token GPT-2 generation on LPU.
 *
 * Header-only library that extends gpt2_layer.h / gpt2_inference.h to support
 * seq_len > 1 via incremental cache. Attention is computed in scalar fp32 on
 * the cached K/V vectors. See KV_CACHE_PLAN.md for the canonical spec.
 *
 * USAGE
 * -----
 *   Caller allocates K and V storage arrays and passes pointers to
 *   kv_cache_init(). The header does NOT declare static storage — different
 *   binaries pick different dimensions.
 *
 *     static int8_t k_storage[N_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
 *     static int8_t v_storage[N_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
 *
 *     kv_cache_t cache;
 *     kv_cache_init(&cache, k_storage, v_storage,
 *                   N_LAYERS, D_MODEL, N_HEAD, MAX_SEQ, scale_act);
 *
 *   Then drive generation via gpt2_inference_generate() (declared in
 *   gpt2_inference.h) which calls gpt2_layer_forward_kv() per step.
 *
 * BUFFER SIZE OVERRIDES
 *   Override before #include to match your binary's max needs:
 *
 *     #define KV_CACHE_MAX_LAYERS    2
 *     #define KV_CACHE_MAX_SEQ       8
 *     #define KV_CACHE_MAX_D_MODEL  32
 *     #include "gpt2_kvcache.h"
 *
 * QUANTISATION CONVENTION
 *   K, V entries are INT8 with a single shared scale (scale_kv). For first
 *   cut we expect callers to set scale_kv == gpt2_model_t.scale_act.
 *
 * DEPENDENCIES
 *   <stdint.h>, <string.h>  — standard library
 *   <math.h>                 — expf(), sqrtf() (host) or __builtin_*  (RV32IMF)
 *
 * SCOPE
 *   First cut is scalar-only (Phase 2 of KV_CACHE_PLAN.md): attention compute
 *   does NOT use the systolic array. Tile-misaligned 1×d_h shapes do not fit
 *   the 32×32 systolic primitive cleanly; a follow-up will batch attention
 *   matmuls once cache validation lands.
 */

#pragma once

#include <stdint.h>
#include <string.h>   /* memset */
#include <math.h>     /* expf, sqrtf */
#include "gpt2_qparams.h"  /* gpt2_qmul_t, gpt2_apply_qmul_i32, gpt2_quantize_multiplier,
                            * + exp-LUT format constants (this header is included
                            * before gpt2_int_ops.h via gpt2_layer.h, so pull it in). */

/* =========================================================================
 * Buffer size configuration
 * ========================================================================= */

#ifndef KV_CACHE_MAX_LAYERS
#  define KV_CACHE_MAX_LAYERS  12
#endif
#ifndef KV_CACHE_MAX_SEQ
#  define KV_CACHE_MAX_SEQ     64
#endif
#ifndef KV_CACHE_MAX_D_MODEL
#  define KV_CACHE_MAX_D_MODEL 128
#endif

/* =========================================================================
 * INT4 KV cache (GPT2_KV_INT4) — optional 4-bit packing.
 *
 * K/V are stored as two signed 4-bit nibbles per byte, halving the cache
 * (9 KiB/token vs 18 at d_model=768) so ~2x the context fits in the same SRAM.
 *   pack:   int4 = clamp(round(int8 / 16), -8, 7)
 *   unpack: int8 ~= int4 * 16        (scale_kv unchanged; coarser 4-bit precision)
 * Storage rows shrink to KV_ROW_BYTES = d_model/2. Default OFF -> plain INT8,
 * byte-identical (KV_DEQ is a direct index, KV_ROW_BYTES == d_model). Requires an
 * even d_model (GPT-2: 768). NOT compatible with GPT2_DYNAMIC_ACT_SCALE (per-entry
 * full-precision scales). All K/V storage access goes through KV_ROW_BYTES (row
 * dimension) and KV_DEQ (read) so the two configs share one code path. */
#ifdef GPT2_KV_INT4
#  ifdef GPT2_DYNAMIC_ACT_SCALE
#    error "GPT2_KV_INT4 is incompatible with GPT2_DYNAMIC_ACT_SCALE"
#  endif
#  define KV_ROW_BYTES   (KV_CACHE_MAX_D_MODEL / 2)
/* int8 -> signed 4-bit, round-to-nearest then clamp to [-8, 7]. */
static inline int kv__q4(int v) {
    int q = (v >= 0) ? ((v + 8) >> 4) : -(((-v) + 8) >> 4);
    return (q > 7) ? 7 : ((q < -8) ? -8 : q);
}
/* Read logical element idx: pick nibble (lo=even idx, hi=odd), sign-extend, *16. */
#  define KV_DEQ(slab, l, j, idx)                                               \
     (((((((int)(uint8_t)(slab)[l][j][(idx) >> 1]) >> (((idx) & 1) << 2)) & 0xF) \
        ^ 0x8) - 0x8) << 4)
/* Extract both signed int8-magnitude values from an ALREADY-LOADED packed byte b
 * (lo nibble = even idx, hi = odd). Lets the hot attention loops fetch each
 * uncached-SRAM byte once and decode both elements from a register. */
#  define KV__NIB_LO(b)  ((((((int)(uint8_t)(b))       & 0x0F) ^ 0x8) - 0x8) << 4)
#  define KV__NIB_HI(b)  (((((((int)(uint8_t)(b)) >> 4) & 0x0F) ^ 0x8) - 0x8) << 4)
#else
#  define KV_ROW_BYTES   (KV_CACHE_MAX_D_MODEL)
#  define KV_DEQ(slab, l, j, idx)   ((int)(slab)[l][j][idx])
#endif

/* =========================================================================
 * kv_cache_t — per-model KV cache descriptor.
 *
 * Each layer has its own [max_seq × d_model] K and V slabs. The header
 * indexes per-head slices as offsets within d_model (stride = d_model bytes).
 *
 *   n_layers   active layer count (≤ KV_CACHE_MAX_LAYERS)
 *   d_model    embedding dim (must match gpt2_layer_t.d_model)
 *   n_head     attention heads (d_head = d_model / n_head)
 *   max_seq    storage capacity (≤ KV_CACHE_MAX_SEQ)
 *   cur_len    valid token count [0, max_seq]; grows on kv_cache_append
 *   k, v       caller-provided pointers to storage arrays
 *   scale_kv   common INT8 scale for K and V entries
 * ========================================================================= */
typedef struct {
    int     n_layers;
    int     d_model;
    int     n_head;
    int     max_seq;
    int     cur_len;
    int8_t (*k)[KV_CACHE_MAX_SEQ][KV_ROW_BYTES];
    int8_t (*v)[KV_CACHE_MAX_SEQ][KV_ROW_BYTES];
    float   scale_kv;
#ifdef GPT2_DYNAMIC_ACT_SCALE
    /* Phase E: per-entry dynamic K/V scales (each token's K/V quantized at its
     * own max_abs/127). Replaces the single scale_kv in gpt2__attention_kv_dyn. */
    float   ks[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ];
    float   vs[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ];
#endif
#ifdef GPT2_INT_ONLY
    /* PR7 integer attention: per-layer score->exp-index (m_idx) and
     * weighted-V->INT8-output (m_av) multipliers, plus the shared exp LUT.
     * Built once by gpt2_kvcache_init_int_params(). */
    int16_t     exp_lut[GPT2_EXP_KMAX];
    gpt2_qmul_t attn_m_idx[KV_CACHE_MAX_LAYERS];
    gpt2_qmul_t attn_m_av[KV_CACHE_MAX_LAYERS];
#endif
} kv_cache_t;

/* =========================================================================
 * kv_cache_init — populate a kv_cache_t descriptor.
 *
 * @return 0 on success, -1 on invalid arguments. Caller storage arrays must
 *         be at least [n_layers][max_seq][d_model] in size; the macro
 *         maxima are upper bounds the header enforces.
 * ========================================================================= */
static inline int kv_cache_init(
    kv_cache_t *c,
    int8_t k_storage[][KV_CACHE_MAX_SEQ][KV_ROW_BYTES],
    int8_t v_storage[][KV_CACHE_MAX_SEQ][KV_ROW_BYTES],
    int n_layers, int d_model, int n_head,
    int max_seq, float scale_kv)
{
    if (!c || !k_storage || !v_storage) return -1;
    if (n_layers <= 0 || n_layers > KV_CACHE_MAX_LAYERS) return -1;
    if (d_model  <= 0 || d_model  > KV_CACHE_MAX_D_MODEL) return -1;
    if (n_head   <= 0 || d_model % n_head != 0) return -1;
    if (max_seq  <= 0 || max_seq  > KV_CACHE_MAX_SEQ) return -1;

    c->n_layers  = n_layers;
    c->d_model   = d_model;
    c->n_head    = n_head;
    c->max_seq   = max_seq;
    c->cur_len   = 0;
    c->k         = k_storage;
    c->v         = v_storage;
    c->scale_kv  = scale_kv;
    return 0;
}

/* =========================================================================
 * kv_cache_append — write the new token's K and V vectors for one layer.
 *
 * Appends k_new and v_new at slot cur_len. The first call after init / reset
 * writes slot 0. On the n_layers-th call (one per layer for a given token),
 * the implementation must increment cur_len.
 *
 * @param layer   layer index in [0, n_layers)
 * @return 0 on success, -1 if cache is full or layer index invalid.
 * ========================================================================= */
static inline int kv_cache_append(
    kv_cache_t *c, int layer,
    const int8_t *k_new, const int8_t *v_new)
{
    if (layer < 0 || layer >= c->n_layers) return -1;
    if (c->cur_len >= c->max_seq) return -1;

    /* Write K and V into slot cur_len for this layer.
     * Use scalar loop — no memcpy (see KV_CACHE_PLAN.md §9 anti-pattern 3). */
    int i;
#ifdef GPT2_KV_INT4
    /* Pack two int8 -> two signed int4 nibbles per byte (lo = even idx).
     * d_model must be even (GPT-2: 768). */
    for (i = 0; i < c->d_model; i += 2) {
        c->k[layer][c->cur_len][i >> 1] =
            (int8_t)((kv__q4(k_new[i]) & 0xF) | (kv__q4(k_new[i + 1]) << 4));
        c->v[layer][c->cur_len][i >> 1] =
            (int8_t)((kv__q4(v_new[i]) & 0xF) | (kv__q4(v_new[i + 1]) << 4));
    }
#else
    for (i = 0; i < c->d_model; i++) {
        c->k[layer][c->cur_len][i] = k_new[i];
        c->v[layer][c->cur_len][i] = v_new[i];
    }
#endif

    /* Advance the token counter only after the last layer of this token. */
    if (layer == c->n_layers - 1) {
        c->cur_len++;
    }
    return 0;
}

/* =========================================================================
 * kv_cache_reset — start a fresh generation; cur_len := 0.
 * Storage bytes are NOT zeroed (caller can rely on cur_len only).
 * ========================================================================= */
static inline void kv_cache_reset(kv_cache_t *c)
{
    c->cur_len = 0;
}

/* =========================================================================
 * gpt2__attention_kv — scalar multi-head attention over the cache.
 *
 *   out = softmax(Q · K^T / sqrt(d_h)) · V        over cache[layer][0..cur_len-1]
 *
 * Q is the just-computed [1 × d_model] vector for the current token (assumed
 * already requantised to scale s_q). Output is INT8 at scale s_out.
 *
 * Algorithm (per head h):
 *   d_h = d_model / n_head
 *   scores[j] = (Σ_i  q[h*d_h + i] * K[layer][j][h*d_h + i]) * s_q * scale_kv / sqrt(d_h)
 *   probs     = softmax(scores)                         [fp32, max-shift]
 *   acc[i]    = Σ_j  probs[j] * V[layer][j][h*d_h + i] * scale_kv
 *   out[h*d_h + i] = clamp(round(acc / s_out), -128, 127)
 *
 * Constraints: d_model % n_head == 0, d_h <= KV_CACHE_MAX_D_MODEL.
 * ========================================================================= */
static inline void gpt2__attention_kv(
    const kv_cache_t *c, int layer,
    const int8_t *q_in, int8_t *out,
    float s_q, float s_out)
{
    /* Scalar multi-head attention over cached K/V for the current token.
     *
     * Per-head algorithm (h = head index, d_h = d_model / n_head):
     *   scores[j] = INT32_dot(q[h*d_h..], K[layer][j][h*d_h..])
     *               * s_q * scale_kv / sqrt(d_h)        [fp32]
     *   probs      = softmax(scores)  [max-shift stable, fp32]
     *   acc[i]     = Σ_j probs[j] * V[layer][j][h*d_h+i] * scale_kv
     *   out[h*d_h+i] = clamp(round(acc / s_out), -128, 127)
     *
     * The INT32 dot product avoids fp32 precision loss in the inner loop.
     * Softmax max-shift prevents expf overflow on large score magnitudes.
     *
     * Scratch: scores and probs are at most KV_CACHE_MAX_SEQ floats each.
     * Both are stack-allocated to avoid DTCM static budget pressure.         */

    int h, i, j;
    int d_h = c->d_model / c->n_head;
    float inv_sqrt_dh = 1.0f / sqrtf((float)d_h);

    /* Stack scratch — max 64 × 4 B × 2 = 512 B; safe under 8 KB stack. */
    float scores[KV_CACHE_MAX_SEQ];
    float probs[KV_CACHE_MAX_SEQ];

    for (h = 0; h < c->n_head; h++) {
        int base = h * d_h;

        /* Step 1: compute raw attention scores (INT32 dot → fp32 scale). */
        for (j = 0; j < c->cur_len; j++) {
            int32_t dot = 0;
            for (i = 0; i < d_h; i++) {
                dot += (int32_t)q_in[base + i]
                     * (int32_t)KV_DEQ(c->k, layer, j, base + i);
            }
            scores[j] = (float)dot * s_q * c->scale_kv * inv_sqrt_dh;
        }

        /* Step 2: softmax with max-shift for numerical stability. */
        float max_s = scores[0];
        for (j = 1; j < c->cur_len; j++) {
            if (scores[j] > max_s) max_s = scores[j];
        }
        float sum_exp = 0.0f;
        for (j = 0; j < c->cur_len; j++) {
            probs[j] = expf(scores[j] - max_s);
            sum_exp += probs[j];
        }
        for (j = 0; j < c->cur_len; j++) {
            probs[j] /= sum_exp;
        }

        /* Step 3: weighted sum of V, then quantise to INT8. */
        for (i = 0; i < d_h; i++) {
            float acc = 0.0f;
            for (j = 0; j < c->cur_len; j++) {
                acc += probs[j] * (float)KV_DEQ(c->v, layer, j, base + i) * c->scale_kv;
            }
            float q_val = acc / s_out;
            /* Clamp and round to nearest INT8. */
            if (q_val >  127.0f) q_val =  127.0f;
            if (q_val < -128.0f) q_val = -128.0f;
            out[base + i] = (int8_t)(int)(q_val >= 0.0f ? q_val + 0.5f
                                                         : q_val - 0.5f);
        }
    }
}

#ifdef GPT2_INT_ONLY
/* =========================================================================
 * gpt2_kvcache_init_int_params — build the exp LUT + per-layer attention
 * multipliers (PR7). Call once at setup, AFTER kv_cache_init, passing the array
 * of per-layer activation scales (s_q == s_out == the layer's scale_act).
 * Init-time float (exp/sqrt/quantize_multiplier); never on the hot path.
 * ========================================================================= */
static inline void gpt2_kvcache_init_int_params(
    kv_cache_t *c, const float *layer_s_act, int n_head)
{
    int l, k;
    for (k = 0; k < GPT2_EXP_KMAX; k++) {
        double e = exp(-(double)k / (double)GPT2_EXP_SCALE) * (double)GPT2_EXP_ONE;
        c->exp_lut[k] = (int16_t)(e + 0.5);
    }
    {
        int    d_h      = c->d_model / n_head;
        double inv_sqrt = 1.0 / sqrt((double)d_h);
        for (l = 0; l < c->n_layers; l++) {
            double s_act = (double)layer_s_act[l];
            double sigma = s_act * (double)c->scale_kv * inv_sqrt;
            c->attn_m_idx[l] = gpt2_quantize_multiplier(sigma * (double)GPT2_EXP_SCALE);
            c->attn_m_av[l]  = gpt2_quantize_multiplier(
                (double)c->scale_kv / (s_act * (double)(1u << GPT2_ATTN_PFRAC)));
        }
    }
}

/* =========================================================================
 * gpt2__attention_kv_i — integer multi-head attention over the cache (PR7).
 *
 * Integer drop-in for gpt2__attention_kv():
 *   scores[j] = q . K[layer][j]                       (INT32 dot)
 *   probs     = softmax(scores * sigma)               (max-shift + exp LUT)
 *   out[i]    = clamp(round( (Sum_j probs[j]*V[j][i]) * scale_kv / s_out ))
 *
 * sigma = s_q * scale_kv / sqrt(d_h) is folded into m_idx (score -> exp index);
 * scale_kv/s_out is folded into m_av (prob-weighted V -> INT8 output). Both, plus
 * the exp LUT, are precomputed by gpt2_kvcache_init_int_params(). Pure integer.
 * Matches the float gpt2__attention_kv() within +/-1 LSB.
 * ========================================================================= */
static inline void gpt2__attention_kv_i(
    const kv_cache_t *c, int layer, const int8_t *q_in, int8_t *out,
    gpt2_qmul_t m_idx, gpt2_qmul_t m_av, const int16_t *exp_lut)
{
    int h, i, j;
    int d_h = c->d_model / c->n_head;
    int32_t dots[KV_CACHE_MAX_SEQ];
    int32_t exps[KV_CACHE_MAX_SEQ];

    for (h = 0; h < c->n_head; h++) {
        int     base = h * d_h;
        int32_t dmax = (-2147483647 - 1);              /* INT32_MIN */

        /* Step 1: INT32 dot products + running max for the softmax shift. */
        for (j = 0; j < c->cur_len; j++) {
            int32_t dot = 0;
#ifdef GPT2_KV_INT4
            /* Load each packed K byte ONCE -> two int8-magnitude values (lo=even,
             * hi=odd idx). base+i is even (base=h*d_h, d_h even), so the pair maps
             * to one byte. Halves the uncached-SRAM byte loads vs per-element. */
            const int8_t *kp = c->k[layer][j];
            for (i = 0; i < d_h; i += 2) {
                int b = (int)(uint8_t)kp[(base + i) >> 1];
                dot += (int32_t)q_in[base + i]     * (int32_t)KV__NIB_LO(b)
                     + (int32_t)q_in[base + i + 1] * (int32_t)KV__NIB_HI(b);
            }
#else
            for (i = 0; i < d_h; i++)
                dot += (int32_t)q_in[base + i] * (int32_t)KV_DEQ(c->k, layer, j, base + i);
#endif
            dots[j] = dot;
            if (dot > dmax) dmax = dot;
        }

        /* Step 2: exp of the max-shifted, sigma-scaled scores via the LUT. */
        int64_t ssum = 0;
        for (j = 0; j < c->cur_len; j++) {
            int32_t di  = dmax - dots[j];              /* >= 0 */
            int32_t idx = gpt2_apply_qmul_i32(di, m_idx);   /* round(-delta*SCALE) */
            int32_t e   = (idx < GPT2_EXP_KMAX) ? (int32_t)exp_lut[idx] : 0;
            exps[j]     = e;
            ssum       += e;
        }
        if (ssum < 1) ssum = 1;

        /* Step 3: prob-weighted V (in Q.PFRAC) -> INT8 output via m_av. */
#ifdef GPT2_KV_INT4
        /* Two output channels per packed V byte: load V[j][(base+i)>>1] ONCE and
         * accumulate both nibbles across j. Halves the uncached-SRAM byte loads. */
        for (i = 0; i < d_h; i += 2) {
            int64_t acc[2] = { 0, 0 };
            for (j = 0; j < c->cur_len; j++) {
                int b = (int)(uint8_t)c->v[layer][j][(base + i) >> 1];
                acc[0] += (int64_t)exps[j] * (int32_t)KV__NIB_LO(b);
                acc[1] += (int64_t)exps[j] * (int32_t)KV__NIB_HI(b);
            }
            for (int t = 0; t < 2; t++) {
                int64_t a = acc[t];
                int64_t wavg = (a >= 0) ?  (( a << GPT2_ATTN_PFRAC) / ssum)
                                        : -(((-a) << GPT2_ATTN_PFRAC) / ssum);
                int32_t o = gpt2_apply_qmul_i32((int32_t)wavg, m_av);
                if (o >  127) o =  127;
                if (o < -128) o = -128;
                out[base + i + t] = (int8_t)o;
            }
        }
#else
        for (i = 0; i < d_h; i++) {
            int64_t acc = 0;
            for (j = 0; j < c->cur_len; j++)
                acc += (int64_t)exps[j] * (int32_t)KV_DEQ(c->v, layer, j, base + i);
            int64_t wavg = (acc >= 0) ?  (( acc << GPT2_ATTN_PFRAC) / ssum)
                                      : -(((-acc) << GPT2_ATTN_PFRAC) / ssum);
            int32_t o = gpt2_apply_qmul_i32((int32_t)wavg, m_av);
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            out[base + i] = (int8_t)o;
        }
#endif
    }
}
#endif /* GPT2_INT_ONLY */

#ifdef GPT2_DYNAMIC_ACT_SCALE
/* =========================================================================
 * Phase E — dynamic KV cache: each token's K/V stored at its own scale, and
 * attention output requantized at a dynamic scale (returned to the caller).
 * ========================================================================= */
static inline int kv_cache_append_dyn(
    kv_cache_t *c, int layer,
    const int8_t *k_new, const int8_t *v_new, float sk, float sv)
{
    if (layer < 0 || layer >= c->n_layers) return -1;
    if (c->cur_len >= c->max_seq) return -1;
    int i;
    for (i = 0; i < c->d_model; i++) {
        c->k[layer][c->cur_len][i] = k_new[i];
        c->v[layer][c->cur_len][i] = v_new[i];
    }
    c->ks[layer][c->cur_len] = sk;
    c->vs[layer][c->cur_len] = sv;
    if (layer == c->n_layers - 1) c->cur_len++;
    return 0;
}

/* Multi-head attention using per-entry K/V scales; returns the dynamic output
 * scale s_out = max|attn|/127 so the caller threads it onward. q_in at scale s_q.
 * Self-contained (no gpt2_layer.h symbols — this header is included first). */
static float gpt2__attn_dyn_out[KV_CACHE_MAX_D_MODEL];

/* q_f is the FULL-PRECISION float query (not re-quantized to INT8) — matches the
 * coherent reference; quantizing Q collapsed multi-token coherence. */
static inline float gpt2__attention_kv_dyn(
    const kv_cache_t *c, int layer, const float *q_f, int8_t *out)
{
    int h, i, j;
    int d_h = c->d_model / c->n_head;
    float inv_sqrt_dh = 1.0f / sqrtf((float)d_h);
    float scores[KV_CACHE_MAX_SEQ], probs[KV_CACHE_MAX_SEQ];
    float maxabs = 0.0f;

    for (h = 0; h < c->n_head; h++) {
        int base = h * d_h;
        for (j = 0; j < c->cur_len; j++) {
            float dot = 0.0f;
            for (i = 0; i < d_h; i++)
                dot += q_f[base + i] * (float)c->k[layer][j][base + i];
            scores[j] = dot * c->ks[layer][j] * inv_sqrt_dh;
        }
        float max_s = scores[0];
        for (j = 1; j < c->cur_len; j++) if (scores[j] > max_s) max_s = scores[j];
        float sum_exp = 0.0f;
        for (j = 0; j < c->cur_len; j++) { probs[j] = expf(scores[j] - max_s); sum_exp += probs[j]; }
        for (j = 0; j < c->cur_len; j++) probs[j] /= sum_exp;
        for (i = 0; i < d_h; i++) {
            float acc = 0.0f;
            for (j = 0; j < c->cur_len; j++)
                acc += probs[j] * (float)c->v[layer][j][base + i] * c->vs[layer][j];
            gpt2__attn_dyn_out[base + i] = acc;
            float a = acc < 0.0f ? -acc : acc;
            if (a > maxabs) maxabs = a;
        }
    }
    float s_out = maxabs / 127.0f; if (!(s_out > 0.0f)) s_out = 1.0f;
    float inv = 1.0f / s_out;
    for (i = 0; i < c->d_model; i++) {
        float v = gpt2__attn_dyn_out[i] * inv;
        int32_t q = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
    return s_out;
}
#endif /* GPT2_DYNAMIC_ACT_SCALE */
