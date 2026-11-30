/*
 * gpt2_layer.h — GPT-2 decoder layer forward pass for LPU systolic array.
 *
 * USAGE
 * -----
 *   Include in exactly ONE .c file per binary (static storage inside functions).
 *   Before inclusion, optionally override buffer size macros:
 *
 *     #define GPT2_MAX_D_MODEL  768   // default; reduce for small-d tests
 *     #define GPT2_MAX_D_FF    3072   // default
 *     #include "gpt2_layer.h"
 *
 * WEIGHT LAYOUT
 * -------------
 *   All qmatrix_t.data pointers must point to TILED layout (outer-N, inner-K,
 *   32×32 tiles).  Use wl_pack_tiled() from weight_loader.h before passing
 *   weights to gpt2_layer_forward().
 *
 * WEIGHT SCALE
 *   Use the qmatrix_t.scale field for each weight matrix — it is the single
 *   source of truth.  gpt2_layer_forward() reads w_*.scale directly.
 *
 * SEQ_LEN LIMITATION
 *   Currently supports seq_len=1 only.  Multi-token attention requires
 *   batched matmul (future extension).  gpt2_layer_forward() returns -1
 *   and zeros output when seq_len != 1.
 *
 * QUANTISATION CONVENTION
 *   float_value = int8_value * scale (symmetric, zero_point = 0).
 *   Output of each matmul stage is re-quantised to scale_act before the
 *   next stage.  LN and residual adds use float intermediate arithmetic.
 *
 * DEPENDENCIES
 *   quantize.h       — qmatrix_t definition
 *   weight_loader.h  — systolic_wl_fc(), wl_pack_tiled()
 *   __builtin_sqrtf / sqrtf — for LayerNorm inverse-std computation
 */

#pragma once

#include <stdint.h>
#include <string.h>   /* memset */
#include "quantize.h"
#ifdef LPU_FSA
#include "fsa_fc.h"          /* matmul on the FSA 32x32 INT8 array (systolic_wl_fc -> fsa_wl_fc) */
#else
#include "weight_loader.h"
#endif
#include "gpt2_kvcache.h"
#include "gpt2_int_ops.h"   /* gpt2_qmul_t (integer requant params)        */
#include "gpt2_qparams.h"   /* gpt2_quantize_multiplier() — init-time only */

#ifdef FSA_HW_ATTN
#ifndef GPT2_RDCYCLE64
#define GPT2_RDCYCLE64
static inline uint64_t rdcycle64(void) {
#ifdef __riscv
    uint32_t lo, hi0, hi1;
    __asm__ volatile(
        "1:"
        "  csrr %0, mcycleh;"
        "  csrr %1, mcycle;"
        "  csrr %2, mcycleh;"
        "  bne  %0, %2, 1b;"
        : "=r"(hi0), "=r"(lo), "=r"(hi1)
        :);
    return ((uint64_t)hi0 << 32) | (uint64_t)lo;
#else
    return 0ULL;
#endif
}
#endif

static uint64_t g_fsa_attn_cycles  = 0;
static uint32_t g_fsa_attn_calls   = 0;
static uint32_t g_fsa_attn_max_err = 0;

static inline void fsa__gpt2_attn_seq1(
    const int8_t *qkv_i8, int8_t *attn_out, int D, int n_head)
{
    volatile uint32_t *q_sram32 = (volatile uint32_t *)0x20060000u;
    volatile uint32_t *k_sram32 = (volatile uint32_t *)0x20061000u;
    volatile uint32_t *v_sram32 = (volatile uint32_t *)0x20062000u;
    volatile int8_t   *v_sram8  = (volatile int8_t   *)0x20062000u;
    const volatile int32_t *o_sram32 = (const volatile int32_t *)0x20066000u;

    /* Zero 3 x 1KB Q/K/V_t tiles once per layer (qkv FC overwrote 0x20060000) */
    for (int i = 0; i < 256; i++) {
        q_sram32[i] = 0u;
        k_sram32[i] = 0u;
        v_sram32[i] = 0u;
    }

    const int8_t *q_all = qkv_i8;
    const int8_t *k_all = qkv_i8 + D;
    const int8_t *v_all = qkv_i8 + 2 * D;
    const int d_head = D / n_head;   /* 64 */
    const int slices = d_head >> 5;  /* 2 slices of 32 */

    for (int h = 0; h < n_head; h++) {
        for (int s = 0; s < slices; s++) {
            int off = h * d_head + (s << 5);
            const uint32_t *q32 = (const uint32_t *)(q_all + off);
            const uint32_t *k32 = (const uint32_t *)(k_all + off);
            const int8_t   *v8  = v_all + off;

            /* Row 0 of Q[32][32], Row 0 of K[32][32], Col 0 of V_t[32][32] */
            for (int w = 0; w < 8; w++) {
                q_sram32[w] = q32[w];
                k_sram32[w] = k32[w];
            }
            for (int d = 0; d < 32; d++) {
                v_sram8[d << 5] = v8[d];
            }

            uint64_t t0 = rdcycle64();
            int rc = fsa_attention_tile(
                0x20060000u, 0x20061000u, 0x20062000u, 0x20066000u,
                1 /* causal */, FSA_FC_SPINS);
            g_fsa_attn_cycles += (rdcycle64() - t0);
            g_fsa_attn_calls++;
            if (rc != 0) fsa_fc_status = 4;

            /* Read Col 0 of O_t[32_d][32_q] -> attn_out[off + 0..31] */
            for (int d = 0; d < 32; d++) {
                int32_t val = o_sram32[d << 5];
                int32_t diff = val - (int32_t)v8[d];
                if (diff < 0) diff = -diff;
                if ((uint32_t)diff > g_fsa_attn_max_err)
                    g_fsa_attn_max_err = (uint32_t)diff;
                if (val >  127) val =  127;
                if (val < -128) val = -128;
                attn_out[off + d] = (int8_t)val;
            }
        }
    }
}
#endif

/* =========================================================================
 * Buffer size configuration
 * ========================================================================= */

#ifndef GPT2_MAX_D_MODEL
#  define GPT2_MAX_D_MODEL  768
#endif
#ifndef GPT2_MAX_D_FF
#  define GPT2_MAX_D_FF    3072
#endif

/* Portable sqrtf: maps to hardware FSQRT.S on RV32IMF, libm sqrtf on host */
#ifdef __riscv
#  define GPT2_SQRTF(x)  __builtin_sqrtf(x)
#else
#  include <math.h>
#  define GPT2_SQRTF(x)  sqrtf(x)
#endif

/* =========================================================================
 * gpt2_layer_t
 *
 * Descriptor for one GPT-2 transformer decoder layer.  Caller populates
 * all fields before calling gpt2_layer_forward().
 *
 *   w_*.data   — INT8 in TILED layout (pre-packed by caller via wl_pack_tiled)
 *   w_*.scale  — weight quantisation scale: fp32 ≈ int8 * scale  (authoritative)
 *   w_*.rows   — K: accumulation depth  (must equal d_model for QKV/proj/fc1,
 *                                        or d_ff for fc2)
 *   w_*.cols   — N: output width        (3*d_model for QKV, d_model for proj/fc2,
 *                                        d_ff for fc1)
 *   ln*_gamma  — LayerNorm gain, Q8.8  (float * 256; e.g. 1.0 → 256)
 *   ln*_beta   — LayerNorm bias, Q8.8  (float * 256; e.g. 0.0 → 0)
 *   scale_input — scale of the INT8 input activation tensor
 *   scale_act   — common output scale for all intermediate INT8 activations
 * ========================================================================= */
typedef struct {
    qmatrix_t  w_qkv;    /* [d_model × 3*d_model] INT8 (Q, K, V stacked) */
    qmatrix_t  w_proj;   /* [d_model × d_model]   INT8 */
    qmatrix_t  w_fc1;    /* [d_model × d_ff]      INT8 */
    qmatrix_t  w_fc2;    /* [d_ff    × d_model]   INT8 */

    /* INT32 biases pre-scaled to the accumulator: bias_i32[k] = round(bias_f32[k] / (s_act * s_w))
     * NULL = no bias for that projection (backward-compatible with no-bias builds). */
    const int32_t *bias_qkv;   /* [3*d_model] — added after QKV matmul, before requant */
    const int32_t *bias_proj;  /* [d_model]   — added after c_proj matmul */
    const int32_t *bias_fc1;   /* [d_ff]      — added after FFN fc1 matmul */
    const int32_t *bias_fc2;   /* [d_model]   — added after FFN fc2 matmul */

    int16_t   *ln1_gamma;   /* [d_model] Q8.8 */
    int16_t   *ln1_beta;    /* [d_model] Q8.8 */
    int16_t   *ln2_gamma;   /* [d_model] Q8.8 */
    int16_t   *ln2_beta;    /* [d_model] Q8.8 */

    int   d_model;           /* embedding dim; must be multiple of SYSTOLIC_N */
    int   n_head;            /* attention heads; d_head = d_model/n_head ≥ 32 */
    int   d_ff;              /* FFN hidden dim; must be multiple of SYSTOLIC_N */

    float scale_input;       /* scale of the incoming INT8 activation */
    float scale_act;         /* common scale for all intermediate INT8 tensors */

    /* Integer-only requant multipliers for each matmul output (PR2). In the
     * static-scale path every matmul's requant ratio is exactly its weight
     * scale: the matmul input and the requant target are both scale_act, so
     * they cancel (ratio = s_act*s_w / s_act = s_w). Populated by
     * gpt2_layer_init_qparams(); consumed by the PR3 integer requant under
     * -DGPT2_INT_ONLY. Left zero (and ignored) on the float path. */
    gpt2_qmul_t rq_qkv;      /* quantize_multiplier(w_qkv.scale)  */
    gpt2_qmul_t rq_proj;     /* quantize_multiplier(w_proj.scale) */
    gpt2_qmul_t rq_fc1;      /* quantize_multiplier(w_fc1.scale)  */
    gpt2_qmul_t rq_fc2;      /* quantize_multiplier(w_fc2.scale)  */

    /* Integer residual-add operand multipliers (PR4): s_operand / s_out.
     * res1 = input + proj_out  (ra = scale_input/scale_act, rb = 1)
     * res2 = res1  + fc2_out    (ra = 1,                     rb = 1) */
    gpt2_qmul_t rq_res1_a;
    gpt2_qmul_t rq_res1_b;
    gpt2_qmul_t rq_res2_a;
    gpt2_qmul_t rq_res2_b;

    /* Integer LayerNorm output multiplier (PR5): 1 / (2^GPT2_LN_FRAC * scale_act).
     * Shared by LN1 and LN2 — both normalise to scale_act. */
    gpt2_qmul_t rq_ln;

    /* Integer GELU lookup table (PR6): lut[(uint8)x] = clamp(round(GELU(x*scale_act)/scale_act)).
     * Baked at init under GPT2_INT_ONLY; the hot path is a pure table lookup. */
    int8_t      gelu_lut[256];
} gpt2_layer_t;

/* Forward declaration — defined in the GELU section below; gpt2_layer_init_qparams
 * uses it to bake the integer GELU LUT. */
static inline float gpt2__gelu_f32(float x);

/* =========================================================================
 * gpt2_layer_init_qparams — derive the integer requant multipliers (rq_*) from
 * the float weight scales. Call once at model setup, AFTER the four w_*.scale
 * fields are populated. Init-time only (uses scalar float via
 * gpt2_quantize_multiplier); never on the per-token hot path.
 * ========================================================================= */
static inline void gpt2_layer_init_qparams(gpt2_layer_t *L)
{
    L->rq_qkv  = gpt2_quantize_multiplier((double)L->w_qkv.scale);
    L->rq_proj = gpt2_quantize_multiplier((double)L->w_proj.scale);
    L->rq_fc1  = gpt2_quantize_multiplier((double)L->w_fc1.scale);
    L->rq_fc2  = gpt2_quantize_multiplier((double)L->w_fc2.scale);
    /* PR4: residual-add operand multipliers (s_operand / s_out). */
    L->rq_res1_a = gpt2_quantize_multiplier((double)L->scale_input / (double)L->scale_act);
    L->rq_res1_b = gpt2_quantize_multiplier(1.0);
    L->rq_res2_a = gpt2_quantize_multiplier(1.0);
    L->rq_res2_b = gpt2_quantize_multiplier(1.0);
    /* PR5: integer LayerNorm output multiplier (shared by LN1/LN2). */
    L->rq_ln = gpt2_quantize_multiplier(
        1.0 / ((double)((uint32_t)1 << GPT2_LN_FRAC) * (double)L->scale_act));
#ifdef GPT2_INT_ONLY
    /* PR6: bake the GELU LUT from the float GELU at the activation scale, so the
     * integer GELU lookup reproduces gpt2__gelu() bit-for-bit. */
    {
        int k;
        for (k = 0; k < 256; k++) {
            int8_t  qin = (int8_t)(uint8_t)k;
            float   v   = gpt2__gelu_f32((float)qin * L->scale_act);
            int32_t q   = (int32_t)(v / L->scale_act + (v >= 0.0f ? 0.5f : -0.5f));
            if (q >  127) q =  127;
            if (q < -128) q = -128;
            L->gelu_lut[k] = (int8_t)q;
        }
    }
#endif
}

/* =========================================================================
 * gpt2__layer_norm — LayerNorm with float arithmetic, INT8 I/O
 *
 * Normalises each row of [seq × d] independently:
 *   y = (x_float - mean) / sqrt(var + eps) * gamma_float + beta_float
 * then re-quantises to output scale.
 * ========================================================================= */
static inline void gpt2__layer_norm(
    const int8_t *in, int8_t *out,
    int seq, int d,
    const int16_t *gamma, const int16_t *beta,
    float s_in, float s_out)
{
    int s, i;
    for (s = 0; s < seq; s++) {
        const int8_t *row  = in  + s * d;
        int8_t       *orow = out + s * d;

        float sum = 0.0f;
        for (i = 0; i < d; i++) sum += (float)row[i] * s_in;
        float mean = sum / (float)d;

        float var = 0.0f;
        for (i = 0; i < d; i++) {
            float diff = (float)row[i] * s_in - mean;
            var += diff * diff;
        }
        var /= (float)d;

        float inv_std = 1.0f / GPT2_SQRTF(var + 1e-5f);

        for (i = 0; i < d; i++) {
            float xhat = ((float)row[i] * s_in - mean) * inv_std;
            float y    = xhat * ((float)gamma[i] / 256.0f)
                              + ((float)beta[i]  / 256.0f);
            int32_t q  = (int32_t)(y / s_out + (y >= 0.0f ? 0.5f : -0.5f));
            if (q >  127) q =  127;
            if (q < -128) q = -128;
            orow[i] = (int8_t)q;
        }
    }
}

/* GPT2_PROF_ELT — measure the RVV-offload ceiling. Under WL_PROFILE_SUBSTEP,
 * time each vectorizable elementwise op (LayerNorm/requant/residual/GELU) into
 * gpt2__ps_elt; otherwise expand to the bare statement (byte-identical build). */
#ifdef WL_PROFILE_SUBSTEP
extern uint64_t gpt2__ps_elt, gpt2__ps_ln, gpt2__ps_rq, gpt2__ps_res, gpt2__ps_gelu;
#  define GPT2_PROF_ELT(c, stmt) do { uint32_t _pt = wl__rdc(); stmt; \
        { uint32_t _d = (uint32_t)(wl__rdc() - _pt); gpt2__ps_elt += _d; (c) += _d; } } while (0)
#else
#  define GPT2_PROF_ELT(c, stmt) stmt
#endif

/* GPT2_LAYERNORM — dispatch LayerNorm to the float (gpt2__layer_norm) or integer
 * (gpt2__layer_norm_i) path per GPT2_INT_ONLY. Float uses scales (sin,sout);
 * integer uses the precomputed output multiplier (mout). */
#ifdef GPT2_INT_ONLY
#  define GPT2_LAYERNORM(in, out, seq, d, g, b, sin, sout, mout) \
        GPT2_PROF_ELT(gpt2__ps_ln, gpt2__layer_norm_i((in), (out), (seq), (d), (g), (b), (mout)))
#else
#  define GPT2_LAYERNORM(in, out, seq, d, g, b, sin, sout, mout) \
        gpt2__layer_norm((in), (out), (seq), (d), (g), (b), (sin), (sout))
#endif

/* =========================================================================
 * gpt2__requant — re-quantise INT32 matmul output to INT8
 *
 * acc_float = acc_i32 * s_input * s_weight
 * out_i8    = clamp(round(acc_i32 * s_input * s_weight / s_out), -128, 127)
 *
 * @param s_in   product of input-activation scale × weight scale
 * @param s_out  desired output quantisation scale
 * ========================================================================= */
static inline void gpt2__requant(
    const int32_t *in, int8_t *out, int n,
    float s_in, float s_out)
{
    int i;
    float ratio = s_in / s_out;
    for (i = 0; i < n; i++) {
        float v   = (float)in[i] * ratio;
        int32_t q = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
}

/* GPT2_REQUANT — dispatch matmul-output requant to the float (gpt2__requant) or
 * integer (gpt2__requant_i32) path per the GPT2_INT_ONLY build flag. The float
 * scales (sin,sout) drive the float path; the precomputed gpt2_qmul_t (rq) drives
 * the integer path. In both paths any INT32 bias is added to `in` by the caller
 * beforehand. Same numeric result within +/-1 LSB (see gpt2_requant_test). */
#ifdef GPT2_INT_ONLY
#  define GPT2_REQUANT(in, out, n, sin, sout, rq)  GPT2_PROF_ELT(gpt2__ps_rq, gpt2__requant_i32((in), (out), (n), (rq)))
#else
#  define GPT2_REQUANT(in, out, n, sin, sout, rq)  gpt2__requant((in), (out), (n), (sin), (sout))
#endif

/* GPT2_MATMUL_RQ — a systolic matmul, an optional per-column INT32 bias add, and
 * INT8 requant of the result, in one place.  `bias` may be NULL (no bias).
 * Default expansion is byte-identical to the explicit
 *   systolic_wl_fc(); if (bias) acc[i]+=bias[i]; GPT2_REQUANT();
 * sequence the call sites use today.
 *
 * With WL_HW_REQUANT (R1) the OutputSramDrainer requants INT32->INT8 on the
 * read-out path so firmware skips its scalar requant pass.  Base R1 has no bias
 * stage, so a BIASED matmul falls back to the software path (the #else below).
 * Phase A (WL_HW_REQUANT_BIAS) adds the missing increment: the drainer seeds its
 * first-K-tile accumulator with the per-column bias (wl_hw_bias_set + per-N-tile
 * wl__hw_bias_load_tile) so requant of acc+bias is correct in HW too — then BIASED
 * matmuls use R1 as well (the #ifdef branch above).  Default OFF -> SW bias path
 * (byte-identical).  HW path is M=1 / WL_ARRAY_ACCUMULATE only. */
#if defined(GPT2_INT_ONLY) && defined(WL_HW_REQUANT)
#  ifdef WL_HW_REQUANT_BIAS
/* R1+bias (Phase A): BIASED matmuls ALSO use HW requant.  The drainer seeds its
 * first-K-tile accumulator with the per-column bias (systolic_wl_fc reloads it per
 * N-tile via wl__pending_bias), so the read-out computes sat8((acc+bias)*m>>s) --
 * bit-exact to the SW path.  NULL bias -> plain R1.  Needs the v102+ bias-regfile
 * bitstream; default OFF (the #else below keeps the SW bias path, byte-identical). */
#    define GPT2_MATMUL_RQ(fcv, in, oi32, oi8, M, K, N, nrq, sin, sout, rq, bias) \
    do {                                                                          \
        wl_hw_bias_set(bias);   /* per-N-tile seed (NULL = unbiased / plain R1) */ \
        wl_hw_requant_program((rq).mult, (rq).shift);                            \
        systolic_wl_fc(&(fcv), (in), (oi32), (M), (K), (N));                     \
        wl_hw_requant_disable();                                                  \
        wl_hw_bias_disable();                                                     \
        for (int gmr_i = 0; gmr_i < (nrq); gmr_i++)                              \
            (oi8)[gmr_i] = (int8_t)(oi32)[gmr_i];                               \
    } while (0)
#  else
#    define GPT2_MATMUL_RQ(fcv, in, oi32, oi8, M, K, N, nrq, sin, sout, rq, bias) \
    do {                                                                          \
        if ((bias) != 0) { /* biased: R1 has no bias stage -> software requant */ \
            systolic_wl_fc(&(fcv), (in), (oi32), (M), (K), (N));                 \
            for (int gmr_i = 0; gmr_i < (nrq); gmr_i++)                          \
                (oi32)[gmr_i] += (bias)[gmr_i];                                  \
            GPT2_REQUANT((oi32), (oi8), (nrq), (sin), (sout), (rq));             \
        } else {           /* unbiased: drainer requants on read-out (R1) */     \
            wl_hw_requant_program((rq).mult, (rq).shift);                        \
            systolic_wl_fc(&(fcv), (in), (oi32), (M), (K), (N));                 \
            wl_hw_requant_disable();                                              \
            for (int gmr_i = 0; gmr_i < (nrq); gmr_i++)                          \
                (oi8)[gmr_i] = (int8_t)(oi32)[gmr_i];                            \
        }                                                                         \
    } while (0)
#  endif
#else
#  define GPT2_MATMUL_RQ(fcv, in, oi32, oi8, M, K, N, nrq, sin, sout, rq, bias)  \
    do {                                                                          \
        systolic_wl_fc(&(fcv), (in), (oi32), (M), (K), (N));                     \
        if ((bias) != 0) {                                                        \
            for (int gmr_i = 0; gmr_i < (nrq); gmr_i++)                          \
                (oi32)[gmr_i] += (bias)[gmr_i];                                  \
        }                                                                         \
        GPT2_REQUANT((oi32), (oi8), (nrq), (sin), (sout), (rq));                 \
    } while (0)
#endif

/* =========================================================================
 * gpt2__residual_add — float-domain residual addition, INT8 I/O
 *
 * res[i] = clamp(round((a[i]*s_a + b[i]*s_b) / s_out), -128, 127)
 * ========================================================================= */
static inline void gpt2__residual_add(
    const int8_t *a, const int8_t *b, int8_t *out, int n,
    float s_a, float s_b, float s_out)
{
    int i;
    for (i = 0; i < n; i++) {
        float v   = (float)a[i] * s_a + (float)b[i] * s_b;
        int32_t q = (int32_t)(v / s_out + (v >= 0.0f ? 0.5f : -0.5f));
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
}

/* GPT2_RESIDUAL — dispatch residual add to the float (gpt2__residual_add) or
 * integer (gpt2__residual_add_i) path per GPT2_INT_ONLY. Float uses the scales
 * (sa,sb,sout); integer uses the precomputed operand multipliers (ma,mb). */
#ifdef GPT2_INT_ONLY
#  define GPT2_RESIDUAL(a, b, out, n, sa, sb, sout, ma, mb) \
        GPT2_PROF_ELT(gpt2__ps_res, gpt2__residual_add_i((a), (b), (out), (n), (ma), (mb)))
#else
#  define GPT2_RESIDUAL(a, b, out, n, sa, sb, sout, ma, mb) \
        gpt2__residual_add((a), (b), (out), (n), (sa), (sb), (sout))
#endif

/* =========================================================================
 * gpt2__gelu — GELU activation (GPT-2 tanh approximation), INT8 I/O
 *
 * GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x³)))
 * tanh approximated as t*(27+t²)/(27+9t²); max error < 0.01 for |t| < 2.5
 * ========================================================================= */
static inline float gpt2__gelu_f32(float x)
{
    float x3    = x * x * x;
    float inner = 0.7978845608f * (x + 0.044715f * x3);
    float ai    = inner < 0.0f ? -inner : inner;
    float t;
    if (ai >= 5.0f) {
        t = inner >= 0.0f ? 1.0f : -1.0f;
    } else {
        float i2 = inner * inner;
        t = inner * (27.0f + i2) / (27.0f + 9.0f * i2);
    }
    return 0.5f * x * (1.0f + t);
}

static inline void gpt2__gelu(
    const int8_t *in, int8_t *out, int n,
    float s_in, float s_out)
{
    int i;
    for (i = 0; i < n; i++) {
        float v   = gpt2__gelu_f32((float)in[i] * s_in);
        int32_t q = (int32_t)(v / s_out + (v >= 0.0f ? 0.5f : -0.5f));
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
}

/* GPT2_GELU — dispatch GELU to float (gpt2__gelu) or integer LUT (gpt2__gelu_i)
 * per GPT2_INT_ONLY. Integer uses the per-layer LUT baked at init. */
#ifdef GPT2_INT_ONLY
#  define GPT2_GELU(in, out, n, sin, sout, lut)  GPT2_PROF_ELT(gpt2__ps_gelu, gpt2__gelu_i((in), (out), (n), (lut)))
#else
#  define GPT2_GELU(in, out, n, sin, sout, lut)  gpt2__gelu((in), (out), (n), (sin), (sout))
#endif

/* GPT2_ATTENTION — dispatch KV attention to the float (gpt2__attention_kv) or
 * integer (gpt2__attention_kv_i) path per GPT2_INT_ONLY. The integer params
 * (m_idx, m_av, exp_lut) are precomputed in the cache by
 * gpt2_kvcache_init_int_params(); the float path uses the scales (sq,sout). */
#ifdef GPT2_INT_ONLY
#  define GPT2_ATTENTION(cache, lidx, q, out, sq, sout) \
        gpt2__attention_kv_i((cache), (lidx), (q), (out), \
            (cache)->attn_m_idx[(lidx)], (cache)->attn_m_av[(lidx)], (cache)->exp_lut)
#else
#  define GPT2_ATTENTION(cache, lidx, q, out, sq, sout) \
        gpt2__attention_kv((cache), (lidx), (q), (out), (sq), (sout))
#endif

#ifdef GPT2_DYNAMIC_ACT_SCALE
/* =========================================================================
 * Phase E — per-token DYNAMIC activation quantization helpers.
 *
 * Each computes the output INT8 tensor AND its scale s_out = max|real|/127,
 * returning s_out so the caller threads it as the next op's input scale. Uses
 * the full INT8 range for every tensor every token (vs a static calibrated
 * scale that saturated → degenerate multi-token text). Proven equivalent to
 * float activations in sw/ref/gpt2_quant_experiment.py.
 *
 * Shared float scratch — safe because these run strictly sequentially.
 * ========================================================================= */
static float gpt2__dyn_scratch[GPT2_MAX_D_FF];

static inline float gpt2__scale_from_max(float maxabs) {
    float s = maxabs / 127.0f;
    return s > 0.0f ? s : 1.0f;            /* all-zero tensor → no div-by-zero */
}

static inline int8_t gpt2__q1(float v_over_s) {
    int32_t q = (int32_t)(v_over_s >= 0.0f ? v_over_s + 0.5f : v_over_s - 0.5f);
    if (q >  127) q =  127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

/* requant with dynamic output scale. bias_i32 was packed for the STATIC s_act
 * (bias_i32 = round(bias_f/(s_act*s_w))), so recover bias_f in float and add it
 * before quantizing — the dynamic input scale would otherwise mis-scale it. */
static inline float gpt2__requant_dyn(
    const int32_t *acc, const int32_t *bias_i32, int8_t *out, int n,
    float s_in_dyn, float s_w, float s_act_static)
{
    int i; float maxabs = 0.0f;
    float gain = s_in_dyn * s_w, bgain = s_act_static * s_w;
    for (i = 0; i < n; i++) {
        float r = (float)acc[i] * gain;
        if (bias_i32) r += (float)bias_i32[i] * bgain;
        gpt2__dyn_scratch[i] = r;
        float a = r < 0.0f ? -r : r;
        if (a > maxabs) maxabs = a;
    }
    float s_out = gpt2__scale_from_max(maxabs), inv = 1.0f / s_out;
    for (i = 0; i < n; i++) out[i] = gpt2__q1(gpt2__dyn_scratch[i] * inv);
    return s_out;
}

static inline float gpt2__layer_norm_dyn(
    const int8_t *in, int8_t *out, int d,
    const int16_t *gamma, const int16_t *beta, float s_in)
{
    int i; float sum = 0.0f;
    for (i = 0; i < d; i++) sum += (float)in[i] * s_in;
    float mean = sum / (float)d, var = 0.0f;
    for (i = 0; i < d; i++) { float df = (float)in[i]*s_in - mean; var += df*df; }
    var /= (float)d;
    float inv_std = 1.0f / GPT2_SQRTF(var + 1e-5f), maxabs = 0.0f;
    for (i = 0; i < d; i++) {
        float y = ((float)in[i]*s_in - mean) * inv_std
                  * ((float)gamma[i]/256.0f) + ((float)beta[i]/256.0f);
        gpt2__dyn_scratch[i] = y;
        float a = y < 0.0f ? -y : y;
        if (a > maxabs) maxabs = a;
    }
    float s_out = gpt2__scale_from_max(maxabs), inv = 1.0f / s_out;
    for (i = 0; i < d; i++) out[i] = gpt2__q1(gpt2__dyn_scratch[i] * inv);
    return s_out;
}

static inline float gpt2__residual_add_dyn(
    const int8_t *a, const int8_t *b, int8_t *out, int n, float s_a, float s_b)
{
    int i; float maxabs = 0.0f;
    for (i = 0; i < n; i++) {
        float v = (float)a[i]*s_a + (float)b[i]*s_b;
        gpt2__dyn_scratch[i] = v;
        float aa = v < 0.0f ? -v : v;
        if (aa > maxabs) maxabs = aa;
    }
    float s_out = gpt2__scale_from_max(maxabs), inv = 1.0f / s_out;
    for (i = 0; i < n; i++) out[i] = gpt2__q1(gpt2__dyn_scratch[i] * inv);
    return s_out;
}

static inline float gpt2__gelu_dyn(const int8_t *in, int8_t *out, int n, float s_in)
{
    int i; float maxabs = 0.0f;
    for (i = 0; i < n; i++) {
        float v = gpt2__gelu_f32((float)in[i]*s_in);
        gpt2__dyn_scratch[i] = v;
        float a = v < 0.0f ? -v : v;
        if (a > maxabs) maxabs = a;
    }
    float s_out = gpt2__scale_from_max(maxabs), inv = 1.0f / s_out;
    for (i = 0; i < n; i++) out[i] = gpt2__q1(gpt2__dyn_scratch[i] * inv);
    return s_out;
}
#endif /* GPT2_DYNAMIC_ACT_SCALE */

/* =========================================================================
 * gpt2_layer_forward — 12-step GPT-2 decoder layer (seq_len = 1)
 *
 * Returns 0 on success, -1 on any input validation failure.
 * On failure the output buffer is zeroed so the caller never reads stale data.
 *
 * Validation rejects:
 *   • d_model or d_ff ≤ 0
 *   • d_model > GPT2_MAX_D_MODEL or d_ff > GPT2_MAX_D_FF
 *   • d_model or d_ff not a multiple of SYSTOLIC_N (32)
 *   • w_*.rows / w_*.cols inconsistent with d_model / d_ff
 *   • seq_len != 1 (unsupported; will zero output and return -1)
 *
 * @param layer    layer descriptor (weights in TILED layout; w_*.scale used)
 * @param input    [seq_len × d_model] INT8 activations
 * @param output   [seq_len × d_model] INT8 (caller-allocated)
 * @param seq_len  must be 1
 * @return  0 on success, -1 on invalid input
 * ========================================================================= */
static int gpt2_layer_forward(
    const gpt2_layer_t *layer,
    const int8_t       *input,
    int8_t             *output,
    int                 seq_len)
{
    /* ---- Scratch buffers (static: one copy in BSS) ----------------------- */
    static int8_t  ln1_out  [GPT2_MAX_D_MODEL];
    static int8_t  qkv_i8   [GPT2_MAX_D_MODEL * 3] __attribute__((aligned(4)));
    static int8_t  proj_i8  [GPT2_MAX_D_MODEL];
    static int8_t  res1     [GPT2_MAX_D_MODEL];
    static int8_t  ln2_out  [GPT2_MAX_D_MODEL];
    static int8_t  fc1_i8   [GPT2_MAX_D_FF];
#if !(defined(GPT2_INT_ONLY) && defined(FSA_FUSED_FC_RQ))
    static int32_t qkv_i32  [GPT2_MAX_D_MODEL * 3];
    static int8_t  v_buf    [GPT2_MAX_D_MODEL];
    static int32_t proj_i32 [GPT2_MAX_D_MODEL];
    static int32_t fc1_i32  [GPT2_MAX_D_FF];
    static int32_t fc2_i32  [GPT2_MAX_D_MODEL];
#endif

    int D  = layer->d_model;
    int DF = layer->d_ff;

    /* ---- Descriptor validation ------------------------------------------ */
    /* Dimension bounds */
    if (D  <= 0 || D  > GPT2_MAX_D_MODEL ||
        DF <= 0 || DF > GPT2_MAX_D_FF) {
        memset(output, 0, (size_t)(seq_len > 0 ? seq_len : 1) * sizeof(int8_t));
        return -1;
    }
    /* Systolic-array alignment */
    if ((D % SYSTOLIC_N) != 0 || (DF % SYSTOLIC_N) != 0) {
        memset(output, 0, (size_t)seq_len * (size_t)D * sizeof(int8_t));
        return -1;
    }
    /* Weight shape consistency */
    if (layer->w_qkv.rows  != D  || layer->w_qkv.cols  != D * 3 ||
        layer->w_proj.rows != D  || layer->w_proj.cols != D     ||
        layer->w_fc1.rows  != D  || layer->w_fc1.cols  != DF    ||
        layer->w_fc2.rows  != DF || layer->w_fc2.cols  != D) {
        memset(output, 0, (size_t)seq_len * (size_t)D * sizeof(int8_t));
        return -1;
    }
    /* seq_len: only 1 supported */
    if (seq_len != 1) {
        memset(output, 0, (size_t)seq_len * (size_t)D * sizeof(int8_t));
        return -1;
    }

    /* ---- Pull scales from w_*.scale (single source of truth) ------------ */
    float s_in   = layer->scale_input;
    float s_act  = layer->scale_act;
    float s_qkv  = layer->w_qkv.scale;
    float s_proj = layer->w_proj.scale;
    float s_fc1  = layer->w_fc1.scale;
    float s_fc2  = layer->w_fc2.scale;
#ifdef GPT2_INT_ONLY
    (void)s_in;   /* float-only scales; integer path uses precomputed params */
    (void)s_act;  /* (still used by the float attention in the KV path)      */
#endif

    fc_layer_t fc;
    int i;
    (void)i;  /* unused when the KV-scratch pre-zeros are compiled out under R3/R4 */

    /* ---- Step 1: LayerNorm1 -------------------------------------------- */
    GPT2_LAYERNORM(input, ln1_out, 1, D,
                   layer->ln1_gamma, layer->ln1_beta, s_in, s_act, layer->rq_ln);

#if defined(GPT2_INT_ONLY) && defined(FSA_FUSED_FC_RQ)
    /* ---- Step 2: QKV projection (fused bias + requant + ping-pong) ----- */
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_qkv.data;
    fc.K = D; fc.N = D * 3; fc.scale = s_qkv;
    fsa_wl_fc_rq(&fc, ln1_out, qkv_i8, 1, D, D * 3,
                 layer->bias_qkv, layer->rq_qkv.mult, layer->rq_qkv.shift);

    /* ---- Steps 3-6: Attention (FSA Hardware Mode 2 when FSA_HW_ATTN) --- */
#ifdef FSA_HW_ATTN
    /* Reuse ln1_out (dead after qkv) -> 0 extra DTCM bytes */
    fsa__gpt2_attn_seq1(qkv_i8, ln1_out, D, layer->n_head);
    const int8_t *attn_in = ln1_out;
#else
    const int8_t *attn_in = qkv_i8 + 2 * D;
#endif
    /* ---- Step 7: Output projection ------------------------------------- */
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_proj.data;
    fc.K = D; fc.N = D; fc.scale = s_proj;
    fsa_wl_fc_rq(&fc, attn_in, proj_i8, 1, D, D,
                 layer->bias_proj, layer->rq_proj.mult, layer->rq_proj.shift);

    /* ---- Step 8: Residual add: res1 = input + proj_out ----------------- */
    GPT2_RESIDUAL(input, proj_i8, res1, D, s_in, s_act, s_act,
                  layer->rq_res1_a, layer->rq_res1_b);

    /* ---- Step 9: LayerNorm2 -------------------------------------------- */
    GPT2_LAYERNORM(res1, ln2_out, 1, D,
                   layer->ln2_gamma, layer->ln2_beta, s_act, s_act, layer->rq_ln);

    /* ---- Steps 10–11: FFN (fc1 + in-place GELU + fc2) ------------------ */
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc1.data;
    fc.K = D; fc.N = DF; fc.scale = s_fc1;
    fsa_wl_fc_rq(&fc, ln2_out, fc1_i8, 1, D, DF,
                 layer->bias_fc1, layer->rq_fc1.mult, layer->rq_fc1.shift);
    GPT2_GELU(fc1_i8, fc1_i8, DF, s_act, s_act, layer->gelu_lut);   /* in-place GELU */

    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc2.data;
    fc.K = DF; fc.N = D; fc.scale = s_fc2;
    fsa_wl_fc_rq(&fc, fc1_i8, output, 1, DF, D,
                 layer->bias_fc2, layer->rq_fc2.mult, layer->rq_fc2.shift);

    /* ---- Step 12: Residual add: output = res1 + fc2_out ---------------- */
    GPT2_RESIDUAL(res1, output, output, D, s_act, s_act, s_act,
                  layer->rq_res2_a, layer->rq_res2_b);
#else
    /* ---- Step 2: QKV projection ---------------------------------------- */
    for (i = 0; i < D * 3; i++) qkv_i32[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_qkv.data;
    fc.K = D; fc.N = D * 3; fc.scale = s_qkv;
    GPT2_MATMUL_RQ(fc, ln1_out, qkv_i32, qkv_i8, 1, D, D * 3, D * 3,
                   s_act * s_qkv, s_act, layer->rq_qkv, layer->bias_qkv);

    /* ---- Step 3: Extract V (third block [2D..3D)) ----------------------- */
    for (i = 0; i < D; i++) v_buf[i] = qkv_i8[2 * D + i];

    /* ---- Steps 4–6: Multi-head attention (seq=1 trivial) ----------------
     * Single token: scores = Q·K^T per head = scalar; softmax = 1.0.
     * Attention output = V; no computation needed.                          */

    /* ---- Step 7: Output projection ------------------------------------- */
    for (i = 0; i < D; i++) proj_i32[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_proj.data;
    fc.K = D; fc.N = D; fc.scale = s_proj;
    GPT2_MATMUL_RQ(fc, v_buf, proj_i32, proj_i8, 1, D, D, D,
                   s_act * s_proj, s_act, layer->rq_proj, layer->bias_proj);

    /* ---- Step 8: Residual add: res1 = input + proj_out ----------------- */
    GPT2_RESIDUAL(input, proj_i8, res1, D, s_in, s_act, s_act,
                  layer->rq_res1_a, layer->rq_res1_b);

    /* ---- Step 9: LayerNorm2 -------------------------------------------- */
    GPT2_LAYERNORM(res1, ln2_out, 1, D,
                   layer->ln2_gamma, layer->ln2_beta, s_act, s_act, layer->rq_ln);

    /* ---- Steps 10–11: FFN ---------------------------------------------- */
    for (i = 0; i < DF; i++) fc1_i32[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc1.data;
    fc.K = D; fc.N = DF; fc.scale = s_fc1;
    GPT2_MATMUL_RQ(fc, ln2_out, fc1_i32, fc1_i8, 1, D, DF, DF,
                   s_act * s_fc1, s_act, layer->rq_fc1, layer->bias_fc1);
    GPT2_GELU(fc1_i8, fc1_i8, DF, s_act, s_act, layer->gelu_lut);   /* in-place GELU */

    for (i = 0; i < D; i++) fc2_i32[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc2.data;
    fc.K = DF; fc.N = D; fc.scale = s_fc2;
    GPT2_MATMUL_RQ(fc, fc1_i8, fc2_i32, output, 1, DF, D, D,
                   s_act * s_fc2, s_act, layer->rq_fc2, layer->bias_fc2);

    /* ---- Step 12: Residual add: output = res1 + fc2_out ---------------- */
    GPT2_RESIDUAL(res1, output, output, D, s_act, s_act, s_act,
                  layer->rq_res2_a, layer->rq_res2_b);
#endif

    return 0;
}

/* =========================================================================
 * gpt2_layer_forward_kv — 12-step GPT-2 decoder layer with KV cache (seq_len=1)
 *
 * Identical to gpt2_layer_forward() except Steps 4–6 (trivial single-token
 * attention) are replaced by:
 *   1. kv_cache_append() — stores K and V in the cache for this token.
 *   2. gpt2__attention_kv() — computes attention over the full cached history.
 *
 * After Step 2 (QKV projection + requant), the QKV vector is split:
 *   q = qkv_i8 + 0*D   (used only by attention)
 *   k = qkv_i8 + 1*D   (appended to cache)
 *   v = qkv_i8 + 2*D   (appended to cache; original trivial path used v directly)
 *
 * The attention output lands in v_buf (same scratch as the trivial path), so
 * Steps 7–12 are byte-identical to gpt2_layer_forward().
 *
 * Validation (returns -1, zeros output):
 *   • All gpt2_layer_forward() dimension checks (same)
 *   • cache == NULL
 *   • layer_idx < 0 || layer_idx >= cache->n_layers
 *   • cache->d_model != layer->d_model
 *   • cache->n_head  != layer->n_head
 *
 * On kv_cache_append() failure (cache full) the output is zeroed and -1 is
 * returned — the caller must reset the cache before continuing.
 *
 * @param layer      layer descriptor (weights in TILED layout; w_*.scale used)
 * @param cache      KV cache; cur_len grows by 1 on the last layer of each token
 * @param layer_idx  index of this layer within the cache [0, cache->n_layers)
 * @param input      [1 × d_model] INT8 activations for the current token
 * @param output     [1 × d_model] INT8 (caller-allocated)
 * @return  0 on success, -1 on invalid input or full cache
 * ========================================================================= */
static __attribute__((unused)) int gpt2_layer_forward_kv(
    const gpt2_layer_t *layer,
    kv_cache_t         *cache,
    int                 layer_idx,
    const int8_t       *input,
    int8_t             *output)
{
    /* ---- Scratch buffers (static: separate from gpt2_layer_forward's set) -- */
    static int8_t  kv_ln1_out  [GPT2_MAX_D_MODEL];
    static int32_t kv_qkv_i32  [GPT2_MAX_D_MODEL * 3];
    static int8_t  kv_qkv_i8   [GPT2_MAX_D_MODEL * 3];
    static int8_t  kv_v_buf    [GPT2_MAX_D_MODEL];
    static int32_t kv_proj_i32 [GPT2_MAX_D_MODEL];
    static int8_t  kv_proj_i8  [GPT2_MAX_D_MODEL];
    static int8_t  kv_res1     [GPT2_MAX_D_MODEL];
    static int8_t  kv_ln2_out  [GPT2_MAX_D_MODEL];
    static int32_t kv_fc1_i32  [GPT2_MAX_D_FF];
    static int8_t  kv_fc1_i8   [GPT2_MAX_D_FF];
    static int32_t kv_fc2_i32  [GPT2_MAX_D_MODEL];

    int D  = layer->d_model;
    int DF = layer->d_ff;

    /* ---- Descriptor validation ------------------------------------------ */
    if (D  <= 0 || D  > GPT2_MAX_D_MODEL ||
        DF <= 0 || DF > GPT2_MAX_D_FF) {
        memset(output, 0, (size_t)D > 0 ? (size_t)D : 1u);
        return -1;
    }
    if ((D % SYSTOLIC_N) != 0 || (DF % SYSTOLIC_N) != 0) {
        memset(output, 0, (size_t)D);
        return -1;
    }
    if (layer->w_qkv.rows  != D  || layer->w_qkv.cols  != D * 3 ||
        layer->w_proj.rows != D  || layer->w_proj.cols != D     ||
        layer->w_fc1.rows  != D  || layer->w_fc1.cols  != DF    ||
        layer->w_fc2.rows  != DF || layer->w_fc2.cols  != D) {
        memset(output, 0, (size_t)D);
        return -1;
    }
    /* KV cache validation */
    if (cache == NULL) {
        memset(output, 0, (size_t)D);
        return -1;
    }
    if (layer_idx < 0 || layer_idx >= cache->n_layers) {
        memset(output, 0, (size_t)D);
        return -1;
    }
    if (cache->d_model != D || cache->n_head != layer->n_head) {
        memset(output, 0, (size_t)D);
        return -1;
    }

    /* ---- Pull scales from w_*.scale (single source of truth) ------------ */
    float s_in   = layer->scale_input;
    float s_act  = layer->scale_act;
    float s_qkv  = layer->w_qkv.scale;
    float s_proj = layer->w_proj.scale;
    float s_fc1  = layer->w_fc1.scale;
    float s_fc2  = layer->w_fc2.scale;
#ifdef GPT2_INT_ONLY
    (void)s_in;   /* float-only scales; integer path uses precomputed params */
    (void)s_act;  /* (still used by the float attention in the KV path)      */
#endif

    fc_layer_t fc;
    int i;
    (void)i;  /* unused when the KV-scratch pre-zeros are compiled out under R3/R4 */

    /* ---- Step 1: LayerNorm1 -------------------------------------------- */
    GPT2_LAYERNORM(input, kv_ln1_out, 1, D,
                   layer->ln1_gamma, layer->ln1_beta, s_in, s_act, layer->rq_ln);

    /* ---- Step 2: QKV projection ---------------------------------------- */
#if !defined(WL_AUTO_SEQUENCE) && !defined(WL_ARRAY_ACCUMULATE)
    for (i = 0; i < D * 3; i++) kv_qkv_i32[i] = 0;  /* dead under R3/R4: drainer assigns */
#endif
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_qkv.data;
    fc.K = D; fc.N = D * 3; fc.scale = s_qkv;
    /* NOTE: this static KV path applies no matmul bias (pre-existing) — pass NULL
     * so behavior is preserved AND HW requant (R1) can engage (bias-free). */
    GPT2_MATMUL_RQ(fc, kv_ln1_out, kv_qkv_i32, kv_qkv_i8, 1, D, D * 3, D * 3,
                   s_act * s_qkv, s_act, layer->rq_qkv, (const int32_t *)0);

    /* ---- Step 3: Split QKV into Q/K/V slices ---------------------------- */
    /* q = kv_qkv_i8 + 0*D  (pointer, used directly by gpt2__attention_kv)  */
    /* k = kv_qkv_i8 + 1*D  (pointer, appended to cache)                   */
    /* v = kv_qkv_i8 + 2*D  (pointer, appended to cache)                   */
    const int8_t *q = kv_qkv_i8 + 0 * D;
    const int8_t *k = kv_qkv_i8 + 1 * D;
    const int8_t *v = kv_qkv_i8 + 2 * D;

    /* ---- Steps 4–6: KV cache append + full attention -------------------- */
    if (kv_cache_append(cache, layer_idx, k, v) != 0) {
        memset(output, 0, (size_t)D);
        return -1;
    }
    GPT2_ATTENTION(cache, layer_idx, q, kv_v_buf, s_act, s_act);

    /* ---- Step 7: Output projection ------------------------------------- */
#if !defined(WL_AUTO_SEQUENCE) && !defined(WL_ARRAY_ACCUMULATE)
    for (i = 0; i < D; i++) kv_proj_i32[i] = 0;
#endif
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_proj.data;
    fc.K = D; fc.N = D; fc.scale = s_proj;
    GPT2_MATMUL_RQ(fc, kv_v_buf, kv_proj_i32, kv_proj_i8, 1, D, D, D,
                   s_act * s_proj, s_act, layer->rq_proj, (const int32_t *)0);

    /* ---- Step 8: Residual add: res1 = input + proj_out ----------------- */
    GPT2_RESIDUAL(input, kv_proj_i8, kv_res1, D, s_in, s_act, s_act,
                  layer->rq_res1_a, layer->rq_res1_b);

    /* ---- Step 9: LayerNorm2 -------------------------------------------- */
    GPT2_LAYERNORM(kv_res1, kv_ln2_out, 1, D,
                   layer->ln2_gamma, layer->ln2_beta, s_act, s_act, layer->rq_ln);

    /* ---- Steps 10–11: FFN ---------------------------------------------- */
#if !defined(WL_AUTO_SEQUENCE) && !defined(WL_ARRAY_ACCUMULATE)
    for (i = 0; i < DF; i++) kv_fc1_i32[i] = 0;
#endif
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc1.data;
    fc.K = D; fc.N = DF; fc.scale = s_fc1;
    GPT2_MATMUL_RQ(fc, kv_ln2_out, kv_fc1_i32, kv_fc1_i8, 1, D, DF, DF,
                   s_act * s_fc1, s_act, layer->rq_fc1, (const int32_t *)0);
    GPT2_GELU(kv_fc1_i8, kv_fc1_i8, DF, s_act, s_act, layer->gelu_lut);   /* in-place GELU */

#if !defined(WL_AUTO_SEQUENCE) && !defined(WL_ARRAY_ACCUMULATE)
    for (i = 0; i < D; i++) kv_fc2_i32[i] = 0;
#endif
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc2.data;
    fc.K = DF; fc.N = D; fc.scale = s_fc2;
    GPT2_MATMUL_RQ(fc, kv_fc1_i8, kv_fc2_i32, output, 1, DF, D, D,
                   s_act * s_fc2, s_act, layer->rq_fc2, (const int32_t *)0);

    /* ---- Step 12: Residual add: output = res1 + fc2_out ---------------- */
    GPT2_RESIDUAL(kv_res1, output, output, D, s_act, s_act, s_act,
                  layer->rq_res2_a, layer->rq_res2_b);

    return 0;
}

#ifdef GPT2_BATCH_PREFILL
/* =========================================================================
 * gpt2_layer_forward_kv_batched — process MC prompt tokens through one layer in
 * ONE pass (M=mc matmuls), instead of MC token-serial calls. Amortizes the
 * weight/ifmap DMA + per-tile glue over mc rows (the prefill speedup). Numerically
 * identical to mc sequential gpt2_layer_forward_kv calls (same scales, same KV
 * append order, causal attention via append-then-attend per token).
 *
 * Scratch lives in the idle logits SRAM (GPT2_BATCH_SRAM, default 0x20000000):
 * logits are only used by the LM head during DECODE, so this region is free in
 * prefill. Matmul outputs MUST be SRAM (DMA-written). Layout sized for mc<=4.
 * input/output are [mc, d_model] row-major INT8 (caller-owned, also SRAM).
 * ========================================================================= */
#ifndef GPT2_BATCH_SRAM
#define GPT2_BATCH_SRAM 0x20000000u
#endif
static int gpt2_layer_forward_kv_batched(
    const gpt2_layer_t *layer, kv_cache_t *cache, int layer_idx,
    const int8_t *input, int8_t *output, int mc)
{
    int   D = layer->d_model, DF = layer->d_ff;
    float s_in  = layer->scale_input, s_act = layer->scale_act;
    float s_qkv = layer->w_qkv.scale,  s_proj = layer->w_proj.scale;
    float s_fc1 = layer->w_fc1.scale,  s_fc2  = layer->w_fc2.scale;
    fc_layer_t fc;
    int m, i;
#ifdef GPT2_INT_ONLY
    (void)s_in; (void)s_act;   /* integer macros use rq_* params, not float scales */
#endif

    uint8_t *A   = (uint8_t *)(uintptr_t)GPT2_BATCH_SRAM;
    int8_t  *ln1 = (int8_t  *)(A + 0x00000);   /* mc*D            */
    int32_t *q32 = (int32_t *)(A + 0x01000);   /* mc*3D*4 (<=36K) */
    int8_t  *q8  = (int8_t  *)(A + 0x0B000);   /* mc*3D   (<=9K)  */
    int8_t  *att = (int8_t  *)(A + 0x0E000);   /* mc*D            */
    int32_t *p32 = (int32_t *)(A + 0x0F000);   /* mc*D*4          */
    int8_t  *p8  = (int8_t  *)(A + 0x13000);   /* mc*D            */
    int8_t  *r1  = (int8_t  *)(A + 0x14000);   /* mc*D            */
    int8_t  *ln2 = (int8_t  *)(A + 0x15000);   /* mc*D            */
    int32_t *f132= (int32_t *)(A + 0x16000);   /* mc*DF*4 (<=49K) */
    int8_t  *f18 = (int8_t  *)(A + 0x22000);   /* mc*DF   (<=12K) */
    int32_t *f232= (int32_t *)(A + 0x26000);   /* mc*D*4          */

    /* Step 1: LayerNorm1 over all mc rows */
    GPT2_LAYERNORM(input, ln1, mc, D, layer->ln1_gamma, layer->ln1_beta,
                   s_in, s_act, layer->rq_ln);

    /* Step 2: QKV projection [mc,D]x[D,3D]->[mc,3D] */
    for (i = 0; i < mc * D * 3; i++) q32[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_qkv.data;
    fc.K = D; fc.N = D * 3; fc.scale = s_qkv;
    systolic_wl_fc(&fc, ln1, q32, mc, D, D * 3);
    GPT2_REQUANT(q32, q8, mc * D * 3, s_act * s_qkv, s_act, layer->rq_qkv);

    /* Steps 3-6: per-token CAUSAL attention. Appending token m's K/V then
     * attending makes the cache hold [0..base+m], so query m sees only itself
     * and earlier tokens (causal) — exactly the token-serial behaviour. */
    for (m = 0; m < mc; m++) {
        const int8_t *q = q8 + m * 3 * D + 0 * D;
        const int8_t *k = q8 + m * 3 * D + 1 * D;
        const int8_t *v = q8 + m * 3 * D + 2 * D;
        if (kv_cache_append(cache, layer_idx, k, v) != 0) return -1;
        GPT2_ATTENTION(cache, layer_idx, q, att + m * D, s_act, s_act);
    }

    /* Step 7: output projection [mc,D]x[D,D]->[mc,D] */
    for (i = 0; i < mc * D; i++) p32[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_proj.data;
    fc.K = D; fc.N = D; fc.scale = s_proj;
    systolic_wl_fc(&fc, att, p32, mc, D, D);
    GPT2_REQUANT(p32, p8, mc * D, s_act * s_proj, s_act, layer->rq_proj);

    /* Step 8: residual1 = input + proj (flat mc*D, element-wise) */
    GPT2_RESIDUAL(input, p8, r1, mc * D, s_in, s_act, s_act,
                  layer->rq_res1_a, layer->rq_res1_b);

    /* Step 9: LayerNorm2 over all mc rows */
    GPT2_LAYERNORM(r1, ln2, mc, D, layer->ln2_gamma, layer->ln2_beta,
                   s_act, s_act, layer->rq_ln);

    /* Steps 10-11: FFN */
    for (i = 0; i < mc * DF; i++) f132[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc1.data;
    fc.K = D; fc.N = DF; fc.scale = s_fc1;
    systolic_wl_fc(&fc, ln2, f132, mc, D, DF);
    GPT2_REQUANT(f132, f18, mc * DF, s_act * s_fc1, s_act, layer->rq_fc1);
    GPT2_GELU(f18, f18, mc * DF, s_act, s_act, layer->gelu_lut);

    for (i = 0; i < mc * D; i++) f232[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc2.data;
    fc.K = DF; fc.N = D; fc.scale = s_fc2;
    systolic_wl_fc(&fc, f18, f232, mc, DF, D);
    GPT2_REQUANT(f232, output, mc * D, s_act * s_fc2, s_act, layer->rq_fc2);

    /* Step 12: residual2 = res1 + fc2 (flat mc*D) */
    GPT2_RESIDUAL(r1, output, output, mc * D, s_act, s_act, s_act,
                  layer->rq_res2_a, layer->rq_res2_b);
    return 0;
}
#endif  /* GPT2_BATCH_PREFILL */

#ifdef GPT2_DYNAMIC_ACT_SCALE
/* =========================================================================
 * gpt2_layer_forward_kv_dyn — Phase E: same 12 steps as gpt2_layer_forward_kv
 * but every activation tensor is quantized with a per-token DYNAMIC scale
 * (max_abs/127), threaded op-to-op. Biases are added in float (the static path
 * dropped them). s_in is the input activation's dynamic scale; the layer's
 * output scale is returned via *s_out_ret. Matmuls + cache unchanged.
 * ========================================================================= */
static int gpt2_layer_forward_kv_dyn(
    const gpt2_layer_t *layer, kv_cache_t *cache, int layer_idx,
    const int8_t *input, int8_t *output, float s_in, float *s_out_ret)
{
    static int8_t  kv_ln1_out  [GPT2_MAX_D_MODEL];
    static int32_t kv_qkv_i32  [GPT2_MAX_D_MODEL * 3];
    static int8_t  kv_qkv_i8   [GPT2_MAX_D_MODEL * 3];
    static int8_t  kv_v_buf    [GPT2_MAX_D_MODEL];
    static int32_t kv_proj_i32 [GPT2_MAX_D_MODEL];
    static int8_t  kv_proj_i8  [GPT2_MAX_D_MODEL];
    static int8_t  kv_res1     [GPT2_MAX_D_MODEL];
    static int8_t  kv_ln2_out  [GPT2_MAX_D_MODEL];
    static int32_t kv_fc1_i32  [GPT2_MAX_D_FF];
    static int8_t  kv_fc1_i8   [GPT2_MAX_D_FF];
    static int32_t kv_fc2_i32  [GPT2_MAX_D_MODEL];

    int D = layer->d_model, DF = layer->d_ff, i;
    if (D <= 0 || D > GPT2_MAX_D_MODEL || DF <= 0 || DF > GPT2_MAX_D_FF ||
        (D % SYSTOLIC_N) != 0 || (DF % SYSTOLIC_N) != 0 || cache == NULL ||
        layer_idx < 0 || layer_idx >= cache->n_layers ||
        cache->d_model != D || cache->n_head != layer->n_head) {
        memset(output, 0, (size_t)(D > 0 ? D : 1)); return -1;
    }

    float s_act  = layer->scale_act;          /* bias-recovery scale only */
    float s_qkv  = layer->w_qkv.scale,  s_proj = layer->w_proj.scale;
    float s_fc1  = layer->w_fc1.scale,  s_fc2  = layer->w_fc2.scale;
    fc_layer_t fc;

    /* Step 1: LayerNorm1 */
    float s_ln1 = gpt2__layer_norm_dyn(input, kv_ln1_out, D,
                                       layer->ln1_gamma, layer->ln1_beta, s_in);
    /* Step 2: QKV projection (+ bias in float) */
    for (i = 0; i < D * 3; i++) kv_qkv_i32[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_qkv.data; fc.K = D; fc.N = D * 3; fc.scale = s_qkv;
    systolic_wl_fc(&fc, kv_ln1_out, kv_qkv_i32, 1, D, D * 3);
    /* Step 3: requant Q, K, V as SEPARATE dynamic tensors (each its own scale).
     * A single qkv-wide scale quantizes K/V too coarsely (the largest of Q/K/V
     * dominates) — separate scales track the float-K/V reference far better. */
    int8_t *q = kv_qkv_i8 + 0 * D;
    int8_t *k = kv_qkv_i8 + 1 * D;
    int8_t *v = kv_qkv_i8 + 2 * D;
    static float kv_q_f[GPT2_MAX_D_MODEL];   /* full-precision float Q for attention */
    const int32_t *bq = layer->bias_qkv;
    (void)gpt2__requant_dyn(kv_qkv_i32 + 0 * D, bq ? bq + 0 * D : (const int32_t *)0,
                            q, D, s_ln1, s_qkv, s_act);
    /* Capture Q's float values (requant_dyn left them in gpt2__dyn_scratch[0..D)
     * before the K/V requants overwrite the scratch). Q stays float in attention. */
    for (i = 0; i < D; i++) kv_q_f[i] = gpt2__dyn_scratch[i];
    float s_k = gpt2__requant_dyn(kv_qkv_i32 + 1 * D, bq ? bq + 1 * D : (const int32_t *)0,
                                  k, D, s_ln1, s_qkv, s_act);
    float s_v = gpt2__requant_dyn(kv_qkv_i32 + 2 * D, bq ? bq + 2 * D : (const int32_t *)0,
                                  v, D, s_ln1, s_qkv, s_act);

    /* Steps 4–6: append K/V (per-tensor scales), full attention (float Q) */
    if (kv_cache_append_dyn(cache, layer_idx, k, v, s_k, s_v) != 0) {
        memset(output, 0, (size_t)D); return -1;
    }
    float s_attn = gpt2__attention_kv_dyn(cache, layer_idx, kv_q_f, kv_v_buf);

    /* Step 7: output projection */
    for (i = 0; i < D; i++) kv_proj_i32[i] = 0;
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_proj.data; fc.K = D; fc.N = D; fc.scale = s_proj;
    systolic_wl_fc(&fc, kv_v_buf, kv_proj_i32, 1, D, D);
    float s_proj_a = gpt2__requant_dyn(kv_proj_i32, layer->bias_proj, kv_proj_i8, D, s_attn, s_proj, s_act);

    /* Step 8: residual res1 = input + proj */
    float s_res1 = gpt2__residual_add_dyn(input, kv_proj_i8, kv_res1, D, s_in, s_proj_a);

    /* Step 9: LayerNorm2 */
    float s_ln2 = gpt2__layer_norm_dyn(kv_res1, kv_ln2_out, D,
                                       layer->ln2_gamma, layer->ln2_beta, s_res1);
    /* Step 10–11: FFN */
#if !defined(WL_AUTO_SEQUENCE) && !defined(WL_ARRAY_ACCUMULATE)
    for (i = 0; i < DF; i++) kv_fc1_i32[i] = 0;
#endif
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc1.data; fc.K = D; fc.N = DF; fc.scale = s_fc1;
    systolic_wl_fc(&fc, kv_ln2_out, kv_fc1_i32, 1, D, DF);
    float s_fc1_a = gpt2__requant_dyn(kv_fc1_i32, layer->bias_fc1, kv_fc1_i8, DF, s_ln2, s_fc1, s_act);
    float s_gelu  = gpt2__gelu_dyn(kv_fc1_i8, kv_fc1_i8, DF, s_fc1_a);

#if !defined(WL_AUTO_SEQUENCE) && !defined(WL_ARRAY_ACCUMULATE)
    for (i = 0; i < D; i++) kv_fc2_i32[i] = 0;
#endif
    fc.ddr_base = (uint32_t)(uintptr_t)layer->w_fc2.data; fc.K = DF; fc.N = D; fc.scale = s_fc2;
    systolic_wl_fc(&fc, kv_fc1_i8, kv_fc2_i32, 1, DF, D);
    float s_fc2_a = gpt2__requant_dyn(kv_fc2_i32, layer->bias_fc2, output, D, s_gelu, s_fc2, s_act);

    /* Step 12: residual output = res1 + fc2 */
    float s_final = gpt2__residual_add_dyn(kv_res1, output, output, D, s_res1, s_fc2_a);
    if (s_out_ret) *s_out_ret = s_final;
    return 0;
}
#endif /* GPT2_DYNAMIC_ACT_SCALE */
