/*
 * gpt2_int_ops.h — Integer-only (I-BERT-style) GPT-2 operator kernels for the
 * LPU LPU. Scaffold introduced in PR1; filled in by PR3..PR7.
 *
 * GOAL
 * ----
 *   The 32x32 systolic array already does pure INT8xINT8->INT32 MAC. Every other
 *   GPT-2 operator (requant, LayerNorm, GELU, Softmax, residual add, attention)
 *   currently runs in FP32 on the scalar F FPU (gpt2_layer.h / gpt2_kvcache.h).
 *   This header replaces that float math with fixed-point integer math so the
 *   whole Transformer block is integer-only and the scalar core is reduced to a
 *   sequencer. See doc/AUDIT.md for the full roadmap and rationale.
 *
 * BUILD FLAG: GPT2_INT_ONLY
 * -------------------------
 *   When the layer is compiled with -DGPT2_INT_ONLY (wired up in PR9), the
 *   integer kernels here REPLACE the float bodies in gpt2_layer.h. The default
 *   (flag undefined) build is unchanged — this header is currently included by
 *   nobody, so landing it is behavior-neutral.
 *
 *   Validate "no float reached the hot path" with:
 *       tools/check_no_fp.sh <elf>
 *   which fails if any watched gpt2_* function still emits an FP opcode.
 *
 * QUANTISATION CONVENTION  (unchanged from the float path)
 * --------------------------------------------------------
 *   float_value = int8_value * scale          (symmetric, zero_point = 0)
 *   The float "requant ratio" s_in/s_out is replaced by a fixed-point
 *   multiplier (gpt2_qmul_t): out = SaturatingRoundingDoublingHighMul(acc, mult)
 *   then RoundingShiftRight(., shift). This is the gemmlowp / I-BERT scheme;
 *   the (mult, shift) pairs are produced offline by the export script (PR2).
 *
 * IMPLEMENTATION STATUS
 * ---------------------
 *   [PR1] gpt2_qmul_t typedef + gpt2_rounding_shift_right_i32()  ......  DONE (below)
 *   [PR2] gpt2_satrdhm_i32() + gpt2_apply_qmul_i32()             ......  DONE (below)
 *   [PR2] gpt2_quantize_multiplier()  — float->(mult,shift) producer ..  DONE (gpt2_qparams.h)
 *   [PR3] gpt2__requant_i32()        — INT32 -> INT8 fixed-point requant DONE (below)
 *   [PR4] gpt2__residual_add_i()     — scale-aligned saturating add     DONE (below)
 *   [PR5] gpt2__layer_norm_i()       — integer mean/var/rsqrt + affine   DONE (below)
 *   [PR6] gpt2__gelu_i()             — INT8->INT8 LUT lookup             DONE (below)
 *   [PR7] gpt2__attention_kv_i()     — integer softmax + attention      DONE (gpt2_kvcache.h)
 *         (exp_lut format constants below; kernel needs the kv_cache_t type)
 *
 * DEPENDENCIES
 *   <stdint.h> only — pure integer, no libc, no FPU, host- and RISC-V-buildable.
 */

#pragma once

#include <stdint.h>

/* RVV acceleration (v94 enableRvv bitstream): the elementwise kernels below add
 * a zve32x vector path, OPT-IN via -DGPT2_USE_RVV, with the scalar loop preserved
 * as the always-correct fallback. The opt-in gate is deliberate: the default
 * toolchain march already defines __riscv_vector, so gating on it alone would emit
 * vector instructions into EVERY build — which trap on non-RVV bitstreams (v93).
 * Only the v94 RVV firmware variant defines GPT2_USE_RVV. The vector path must
 * enable mstatus.VS once at startup — see gpt2_rvv_enable_vs(). */
#if defined(__riscv_vector) && defined(GPT2_USE_RVV)
#define GPT2_RVV 1
#include <riscv_vector.h>

/* Enable mstatus.VS (vector unit) — the FPGA rom_boot crt0 does not. Call once at
 * firmware entry before any vector kernel. VS field = mstatus[10:9]; 0x600 = Dirty. */
static inline void gpt2_rvv_enable_vs(void)
{
    __asm__ volatile("csrs mstatus, %0" :: "r"(0x600));
}
#else
static inline void gpt2_rvv_enable_vs(void) {}
#endif

/* =========================================================================
 * Fixed-point requantisation parameters (gemmlowp / I-BERT convention).
 *
 *   real_multiplier = s_in / s_out  (a positive float, typically < 1)
 *   is decomposed offline into (mult, shift) such that
 *     real_multiplier ≈ mult * 2^-31 * 2^-shift
 *   with mult normalised into [2^30, 2^31). Applying it at runtime is then a
 *   pure-integer doubling-high-mul followed by a rounding right shift — no FPU.
 *
 * Per-tensor: one gpt2_qmul_t for a whole output vector.
 * Per-channel: an array of gpt2_qmul_t, one entry per output column N.
 * ========================================================================= */
typedef struct {
    int32_t mult;    /* Q0.31 multiplier, normalised into [2^30, 2^31)        */
    int32_t shift;   /* frexp exponent of real_multiplier (signed):
                        <= 0 => right-shift by -shift  (real_multiplier < 1,
                               the common case for requant: ratio = weight scale)
                        >  0 => left-shift the input by shift (real_multiplier > 1) */
} gpt2_qmul_t;

/* =========================================================================
 * gpt2_rounding_shift_right_i32 — rounding arithmetic right shift.
 *
 * Rounds half away from zero, matching the float path's round convention
 * (v + 0.5 / v - 0.5 in gpt2__requant). The building block of every integer
 * requant. `shift` must be >= 0; `x` must not be INT32_MIN.
 * ========================================================================= */
static inline int32_t gpt2_rounding_shift_right_i32(int32_t x, int shift)
{
    if (shift <= 0) return x;
    const int32_t round = (int32_t)1 << (shift - 1);
    return (x >= 0) ?  ((x + round)  >> shift)
                    : -(((-x) + round) >> shift);
}

/* =========================================================================
 * gpt2_satrdhm_pos_i32 / gpt2_satrdhm_i32 — SaturatingRoundingDoublingHighMul
 *
 * Returns round(a * b / 2^31): the high 32 bits of the doubled 64-bit product,
 * rounded to nearest (ties away from zero via the nudge). The sole input that
 * overflows INT32 is (INT32_MIN, INT32_MIN), which saturates to INT32_MAX.
 * pos_b is positive (q.mult in [2^30, 2^31)) so overflow cannot happen.
 * ========================================================================= */
static inline int32_t gpt2_satrdhm_pos_i32(int32_t a, int32_t pos_b)
{
#if defined(__riscv) && (__riscv_xlen == 32)
    /* Bit-exact (int32_t)(((int64_t)a * pos_b + (1LL << 30)) >> 31)
     * via RV32M mul + mulh (8 insns, 0 branches). Early-clobber =&r on lo. */
    uint32_t lo;
    int32_t  hi;
    __asm__("mul  %0, %2, %3\n\t"
            "mulh %1, %2, %3"
            : "=&r"(lo), "=r"(hi)
            : "r"(a), "r"(pos_b));
    uint32_t lo2 = lo + 0x40000000u;
    hi += (int32_t)(lo2 < 0x40000000u);
    return (int32_t)(((uint32_t)hi << 1) | (lo2 >> 31));
#else
    int64_t ab = (int64_t)a * (int64_t)pos_b;
    return (int32_t)((ab + (int64_t)(1 << 30)) >> 31);
#endif
}

static inline int32_t gpt2_satrdhm_i32(int32_t a, int32_t b)
{
    if (a == INT32_MIN && b == INT32_MIN) return INT32_MAX;
    return gpt2_satrdhm_pos_i32(a, b);
}

/* Branchless rounding shift right (shift > 0, round = 1 << (shift - 1), x != INT32_MIN).
 * Bit-exact vs gpt2_rounding_shift_right_i32; uint32_t prevents signed overflow. */
static inline int32_t gpt2_rsr_precomp(int32_t x, int shift, uint32_t round)
{
    int32_t  s   = x >> 31;
    uint32_t mag = (uint32_t)((x ^ s) - s);
    uint32_t res = (mag + round) >> (uint32_t)shift;
    return ((int32_t)res ^ s) - s;
}

/* =========================================================================
 * gpt2_apply_qmul_i32 — apply a fixed-point requant multiplier to one INT32.
 *
 *   result = round(acc * real_multiplier)
 *
 * where real_multiplier was decomposed into (q.mult, q.shift) by
 * gpt2_quantize_multiplier() (gpt2_qparams.h). Pure integer — hot-path safe.
 * This is the scalar core of the PR3 vector requant kernel (which adds the
 * INT32 bias and the INT8 clamp on top).
 * ========================================================================= */
static inline int32_t gpt2_apply_qmul_i32(int32_t acc, gpt2_qmul_t q)
{
    const int     left  = q.shift > 0 ?  q.shift : 0;
    const int     right = q.shift > 0 ? 0 : -q.shift;
    const int32_t x     = (left > 0) ? (int32_t)((uint32_t)acc << left) : acc;
    return gpt2_rounding_shift_right_i32(gpt2_satrdhm_i32(x, q.mult), right);
}

#ifdef GPT2_RVV
/* Vector apply_qmul (LMUL=4), BIT-EXACT vs gpt2_apply_qmul_i32. q.mult is always
 * positive (gemmlowp normalises into [2^30,2^31)), so the product's sign is the
 * input's sign and ties-away rounding == sign(v) * round-half-up(|v|). RVV has no
 * ties-away mode, so we compute on |v| (where RNU == round-half-up == ties-away on
 * magnitude) and restore the sign with vmerge. Host-validated: 0 mismatches / 8M. */
static inline vint32m4_t gpt2_rvv_apply_qmul_m4(vint32m4_t v, gpt2_qmul_t q, size_t vl)
{
    const int left  = q.shift > 0 ?  q.shift : 0;
    const int right = q.shift > 0 ? 0 : -q.shift;
    vbool8_t   neg = __riscv_vmslt_vx_i32m4_b8(v, 0, vl);
    vint32m4_t av  = __riscv_vmax_vv_i32m4(v, __riscv_vneg_v_i32m4(v, vl), vl);  /* |v| */
    if (left  > 0) av = __riscv_vsll_vx_i32m4(av, (size_t)left, vl);
    av = __riscv_vsmul_vx_i32m4(av, q.mult, __RISCV_VXRM_RNU, vl);               /* >=0 => ties-away */
    if (right > 0) av = __riscv_vssra_vx_i32m4(av, (size_t)right, __RISCV_VXRM_RNU, vl);
    return __riscv_vmerge_vvm_i32m4(av, __riscv_vneg_v_i32m4(av, vl), neg, vl);  /* restore sign */
}
#endif

/* =========================================================================
 * gpt2__requant_i32 — vector INT32 -> INT8 fixed-point requant (PR3).
 *
 * Integer drop-in for gpt2__requant():
 *     out[i] = clamp(round(in[i] * real_multiplier), -128, 127)
 * where real_multiplier (= s_in / s_out) is encoded in q by
 * gpt2_quantize_multiplier(). Any INT32 bias is added to `in` by the caller
 * BEFORE this call (the bias is pre-scaled into the accumulator domain),
 * exactly as on the float path. Pure integer — no FPU.
 * ========================================================================= */
static inline void gpt2__requant_i32(const int32_t *in, int8_t *out,
                                     int n, gpt2_qmul_t q)
{
#ifdef GPT2_RVV
    /* Vector requant: bit-exact apply_qmul (see gpt2_rvv_apply_qmul_m4) then two
     * vnclip == clamp[-128,127] + narrow to int8. */
    size_t vl;
    for (int i = 0; i < n; i += (int)vl) {
        vl = __riscv_vsetvl_e32m4((size_t)(n - i));
        vint32m4_t v   = gpt2_rvv_apply_qmul_m4(__riscv_vle32_v_i32m4(in + i, vl), q, vl);
        vint16m2_t v16 = __riscv_vnclip_wx_i16m2(v,   0, __RISCV_VXRM_RNU, vl);
        vint8m1_t  v8  = __riscv_vnclip_wx_i8m1 (v16, 0, __RISCV_VXRM_RNU, vl);
        __riscv_vse8_v_i8m1(out + i, v8, vl);
    }
#else
    const int32_t mult = q.mult;
    if (q.shift < 0) {
        const int      right = -q.shift;
        const uint32_t round = 1u << (right - 1);
        for (int i = 0; i < n; i++) {
            int32_t v = gpt2_rsr_precomp(gpt2_satrdhm_pos_i32(in[i], mult), right, round);
            if (v >  127) v =  127;
            if (v < -128) v = -128;
            out[i] = (int8_t)v;
        }
    } else {
        const int left = q.shift;
        for (int i = 0; i < n; i++) {
            int32_t x = (left > 0) ? (int32_t)((uint32_t)in[i] << left) : in[i];
            int32_t v = gpt2_satrdhm_pos_i32(x, mult);
            if (v >  127) v =  127;
            if (v < -128) v = -128;
            out[i] = (int8_t)v;
        }
    }
#endif
}

/* =========================================================================
 * gpt2__residual_add_i — integer scale-aligned residual add (PR4).
 *
 * Integer drop-in for gpt2__residual_add():
 *     out[i] = clamp(round(a[i]*ra + b[i]*rb), -128, 127)
 * where ra = s_a/s_out and rb = s_b/s_out are encoded in (ma, mb) by
 * gpt2_quantize_multiplier(). Each operand is brought to the output domain by
 * its own fixed-point multiplier, then summed and clamped. Pure integer.
 *
 * Matches the float path exactly whenever an operand's ratio is 1 (the common
 * residual case: rb = s_act/s_act = 1 -> the identity multiplier); within
 * +/-1 LSB otherwise (two roundings vs one).
 * ========================================================================= */
static inline void gpt2__residual_add_i(const int8_t *a, const int8_t *b, int8_t *out,
                                        int n, gpt2_qmul_t ma, gpt2_qmul_t mb)
{
#ifdef GPT2_RVV
    /* Widen int8 a,b to int32, apply each operand's bit-exact fixed-point
     * multiplier, sum, then clamp+narrow. */
    size_t vl;
    for (int i = 0; i < n; i += (int)vl) {
        vl = __riscv_vsetvl_e8m1((size_t)(n - i));
        vint32m4_t va = gpt2_rvv_apply_qmul_m4(
                            __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(a + i, vl), vl), ma, vl);
        vint32m4_t vb = gpt2_rvv_apply_qmul_m4(
                            __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(b + i, vl), vl), mb, vl);
        vint32m4_t v   = __riscv_vadd_vv_i32m4(va, vb, vl);
        vint16m2_t v16 = __riscv_vnclip_wx_i16m2(v,   0, __RISCV_VXRM_RNU, vl);
        vint8m1_t  v8  = __riscv_vnclip_wx_i8m1 (v16, 0, __RISCV_VXRM_RNU, vl);
        __riscv_vse8_v_i8m1(out + i, v8, vl);
    }
#else
    int i;
    /* #4: skip the fixed-point multiply for any operand whose ratio is 1 — the
     * identity qmul is uniquely {mult=2^30, shift=1} (the only encoding giving
     * apply_qmul(x)==x for all x given mult in [2^30,2^31)). Bit-exact: it drops
     * only the redundant mulh+mul+shift. Common case: the residual operand at
     * s_act==s_out (and both operands identity at the post-FFN residual). */
    const int ma_id = (ma.mult == 0x40000000 && ma.shift == 1);
    const int mb_id = (mb.mult == 0x40000000 && mb.shift == 1);
    for (i = 0; i < n; i++) {
        int32_t va = ma_id ? (int32_t)a[i] : gpt2_apply_qmul_i32((int32_t)a[i], ma);
        int32_t vb = mb_id ? (int32_t)b[i] : gpt2_apply_qmul_i32((int32_t)b[i], mb);
        int32_t v = va + vb;
        if (v >  127) v =  127;
        if (v < -128) v = -128;
        out[i] = (int8_t)v;
    }
#endif
}

/* =========================================================================
 * gpt2_isqrt_u64 — floor(sqrt(x)) for a 64-bit unsigned, pure integer.
 * Bit-by-bit (digit) method; used by the integer LayerNorm denominator.
 * ========================================================================= */
static inline uint32_t gpt2_isqrt_u64(uint64_t x)
{
    uint64_t res = 0;
    uint64_t bit = (uint64_t)1 << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= res + bit) { x -= res + bit; res = (res >> 1) + bit; }
        else                {                 res =  res >> 1;        }
        bit >>= 2;
    }
    return (uint32_t)res;
}

/* Fixed-point fractional bits carried for the normalised LayerNorm value.
 * 12 (was 16): keeps (num << GPT2_LN_FRAC) within int32 (|num| < 2^18 → < 2^30),
 * so the per-element xhat divide is a HARDWARE 32-bit divide instead of the
 * software 64-bit __divdi3 (~200-400 cyc/elem on RV32, the LN hot-path cost).
 * Q12 resolution (~2.4e-4 in the normalised domain) is far below the INT8 output
 * grain, so the requantised LN output is unchanged (token 11 preserved). The
 * m_out / rq_ln multipliers (1/(2^GPT2_LN_FRAC·s_out)) adjust automatically. */
#define GPT2_LN_FRAC 12

/* =========================================================================
 * gpt2__layer_norm_i — integer LayerNorm (PR5), INT8 I/O.
 *
 * Integer drop-in for gpt2__layer_norm(). Exploits scale-invariance: the
 * normalised value xhat = (x - mean)/std is independent of the input scale
 * s_in (mean and std both scale with it), so it is computed entirely from the
 * raw INT8 values q[i]:
 *
 *     mean_q  = sum/d,   sum   = Sum q[i]
 *     xhat[i] = (q[i]-mean_q)/std_q = (d*q[i] - sum) / sqrt(d*Sum q^2 - sum^2)
 *
 * carried in Q(GPT2_LN_FRAC). Then  y = xhat*(gamma/256) + (beta/256)  (gamma,
 * beta are Q8.8), and out = clamp(round(y / s_out)) via one fixed-point
 * multiplier m_out = gpt2_quantize_multiplier(1 / (2^GPT2_LN_FRAC * s_out)).
 *
 * The float path's 1e-5 variance epsilon is dropped: it is < 0.002% of the
 * variance for any non-degenerate row, and a degenerate (constant) row gives
 * num = d*q[i]-sum = 0 for all i, so xhat = 0 regardless of the denominator.
 * Pure integer (one isqrt + integer divides) — no FPU.
 * ========================================================================= */
static inline void gpt2__layer_norm_i(
    const int8_t *in, int8_t *out, int seq, int d,
    const int16_t *gamma, const int16_t *beta, gpt2_qmul_t m_out)
{
/* GPT2_RVV_SCALAR_LN forces this one kernel to the scalar path while leaving the
 * other RVV elementwise kernels vectorized — a bisect lever for the v94 first-vector
 * hang (LN uniquely uses LMUL=8 + vredsum + vsext.vf4 + vdiv). */
#if defined(GPT2_RVV) && !defined(GPT2_RVV_SCALAR_LN)
    /* Vector LayerNorm. Pass 1: sum/sumsq via vredsum (int32 reductions — exact
     * for d<=~131072: max sumsq = d*127^2 < 2^31). rad/isqrt/den stay scalar
     * (per-row, cheap, need int64). Pass 2: num/xhat/affine/requant vectorized;
     * the per-element divide is vdiv (signed, round-toward-zero == the scalar `/`,
     * BIT-EXACT). yq is carried in int32 (the scalar's int64 only matters in the
     * degenerate small-den case, where num==0 so xhat==0 and nothing overflows).
     * The final requant uses the bit-exact gpt2_rvv_apply_qmul_m4. */
    for (int s = 0; s < seq; s++) {
        const int8_t *row  = in  + s * d;
        int8_t       *orow = out + s * d;
        size_t vl;

        vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, 1);
        vint32m1_t vssq = __riscv_vmv_v_x_i32m1(0, 1);
        for (int i = 0; i < d; i += (int)vl) {
            vl = __riscv_vsetvl_e32m8((size_t)(d - i));
            vint32m8_t r = __riscv_vsext_vf4_i32m8(__riscv_vle8_v_i8m2(row + i, vl), vl);
            vsum = __riscv_vredsum_vs_i32m8_i32m1(r, vsum, vl);
            vssq = __riscv_vredsum_vs_i32m8_i32m1(__riscv_vmul_vv_i32m8(r, r, vl), vssq, vl);
        }
        int32_t sum   = __riscv_vmv_x_s_i32m1_i32(vsum);
        int32_t sumsq = __riscv_vmv_x_s_i32m1_i32(vssq);

        int64_t rad = (int64_t)d * sumsq - (int64_t)sum * sum;
        if (rad < 1) rad = 1;
        uint32_t den = gpt2_isqrt_u64((uint64_t)rad);
        if (den == 0) den = 1;

        for (int i = 0; i < d; i += (int)vl) {
            vl = __riscv_vsetvl_e32m4((size_t)(d - i));
            vint32m4_t r   = __riscv_vsext_vf4_i32m4(__riscv_vle8_v_i8m1(row + i, vl), vl);
            vint32m4_t num = __riscv_vsub_vx_i32m4(__riscv_vmul_vx_i32m4(r, d, vl), sum, vl);
            vint32m4_t xh  = __riscv_vdiv_vx_i32m4(
                                 __riscv_vsll_vx_i32m4(num, GPT2_LN_FRAC, vl), (int32_t)den, vl);
            vint32m4_t g   = __riscv_vsext_vf2_i32m4(__riscv_vle16_v_i16m2(gamma + i, vl), vl);
            vint32m4_t b   = __riscv_vsext_vf2_i32m4(__riscv_vle16_v_i16m2(beta  + i, vl), vl);
            vint32m4_t yq  = __riscv_vsra_vx_i32m4(
                                 __riscv_vadd_vv_i32m4(
                                     __riscv_vmul_vv_i32m4(xh, g, vl),
                                     __riscv_vsll_vx_i32m4(b, GPT2_LN_FRAC, vl), vl),
                                 8, vl);
            vint32m4_t o = gpt2_rvv_apply_qmul_m4(yq, m_out, vl);
            vint16m2_t o16 = __riscv_vnclip_wx_i16m2(o,   0, __RISCV_VXRM_RNU, vl);
            vint8m1_t  o8  = __riscv_vnclip_wx_i8m1 (o16, 0, __RISCV_VXRM_RNU, vl);
            __riscv_vse8_v_i8m1(orow + i, o8, vl);
        }
    }
#else
    int s, i;
    for (s = 0; s < seq; s++) {
        const int8_t *row  = in  + s * d;
        int8_t       *orow = out + s * d;

        int32_t sum   = 0;
        int32_t sumsq = 0;
        for (i = 0; i < d; i++) {
            int32_t v = row[i];
            sum   += v;
            sumsq += v * v;
        }

        int64_t rad = (int64_t)d * (int64_t)sumsq - (int64_t)sum * (int64_t)sum;  /* = d^2 * var_q */
        if (rad < 1) rad = 1;
        uint32_t den = gpt2_isqrt_u64((uint64_t)rad);
        if (den == 0) den = 1;

        /* Precompute normalized 30-bit reciprocal ONCE per row (den >= 16 covers all
         * non-constant rows since rad >= d-1 = 767 => den >= 27). Replaces ~33-cyc
         * hardware div per element with 3-insn (slli + mulh + sra). */
        int use_recip = (den >= 16u);
        int32_t inv_den = 0;
        int     inv_rsh = 0;
        if (use_recip) {
            int sc = 31 - __builtin_clz(den);  /* 2^sc <= den < 2^(sc+1), sc >= 4 */
            inv_rsh = sc - 2;                  /* >= 2 */
            inv_den = (int32_t)(((1ULL << (30 + sc)) + (uint64_t)(den >> 1)) / (uint64_t)den);
        }

        const int32_t  m_mult  = m_out.mult;
        const int      m_left  = m_out.shift > 0 ?  m_out.shift : 0;
        const int      m_right = m_out.shift < 0 ? -m_out.shift : 0;
        const uint32_t m_round = m_right > 0 ? (1u << (m_right - 1)) : 0u;

        for (i = 0; i < d; i++) {
            int32_t num  = d * (int32_t)row[i] - sum;                       /* d*(q-mean) */
            int32_t xhat;
            if (use_recip) {
#if defined(__riscv) && (__riscv_xlen == 32)
                int32_t hi;
                __asm__("mulh %0, %1, %2"
                        : "=r"(hi)
                        : "r"((int32_t)((uint32_t)num << GPT2_LN_FRAC)), "r"(inv_den));
                xhat = hi >> inv_rsh;
#else
                xhat = (int32_t)(((int64_t)((int32_t)((uint32_t)num << GPT2_LN_FRAC)) * (int64_t)inv_den) >> (30 + inv_rsh + 2));
#endif
            } else {
                xhat = (num << GPT2_LN_FRAC) / (int32_t)den;
            }
            int32_t yq;
            if (xhat >= -65535 && xhat <= 65535) {
                int32_t prod = xhat * (int32_t)gamma[i];                    /* mul32 */
                yq = (prod >> 8) + ((int32_t)beta[i] << (GPT2_LN_FRAC - 8));
            } else {
                yq = (int32_t)(((int64_t)xhat * gamma[i]
                                + ((int64_t)beta[i] << GPT2_LN_FRAC)) >> 8);
            }
            int32_t o;
            if (m_right > 0) {
                o = gpt2_rsr_precomp(gpt2_satrdhm_pos_i32(yq, m_mult), m_right, m_round);
            } else {
                int32_t x = (m_left > 0) ? (int32_t)((uint32_t)yq << m_left) : yq;
                o = gpt2_satrdhm_pos_i32(x, m_mult);
            }
            if (o >  127) o =  127;
            if (o < -128) o = -128;
            orow[i] = (int8_t)o;
        }
    }
#endif
}

/* =========================================================================
 * gpt2__gelu_i — integer GELU via a 256-entry INT8->INT8 lookup (PR6).
 *
 * out[i] = lut[(uint8_t)in[i]]
 *
 * The LUT is baked at init (gpt2_layer_init_qparams) from the SAME float GELU
 * used by gpt2__gelu(), at the layer activation scale:
 *     lut[k] = clamp(round(GELU((int8_t)k * s) / s), -128, 127)
 * so the integer path reproduces the float path bit-for-bit. Pure integer.
 * ========================================================================= */
static inline void gpt2__gelu_i(const int8_t *in, int8_t *out, int n, const int8_t *lut)
{
#ifdef GPT2_RVV
    /* Vector LUT gather: out[i] = lut[(uint8_t)in[i]]. Bit-exact (same LUT, same
     * index); vluxei8 uses the byte value as the element offset into lut[256]. */
    size_t vl;
    for (int i = 0; i < n; i += (int)vl) {
        vl = __riscv_vsetvl_e8m8((size_t)(n - i));
        vuint8m8_t idx = __riscv_vle8_v_u8m8((const uint8_t *)(in + i), vl);
        vint8m8_t  o   = __riscv_vluxei8_v_i8m8(lut, idx, vl);
        __riscv_vse8_v_i8m8(out + i, o, vl);
    }
#else
    int i;
    for (i = 0; i < n; i++)
        out[i] = lut[(uint8_t)in[i]];
#endif
}

/* =========================================================================
 * Integer softmax (attention) exp-LUT format (PR7) — shared by the LUT builder
 * (gpt2_kvcache_init_int_params) and the integer attention kernel
 * (gpt2__attention_kv_i, in gpt2_kvcache.h):
 *
 *   exp_lut[k] = round(exp(-k / GPT2_EXP_SCALE) * GPT2_EXP_ONE),  k in [0, KMAX)
 *
 * indexed by round(-delta * GPT2_EXP_SCALE), where delta <= 0 is the max-shifted
 * score; indices >= KMAX have negligible probability and use exp = 0. The
 * prob-weighted V is carried in Q(GPT2_ATTN_PFRAC) before the output requant.
 * ========================================================================= */
#define GPT2_EXP_SCALE   256     /* exp-LUT index units per 1.0 of -delta      */
#define GPT2_EXP_KMAX    2048    /* covers -delta in [0, 8); beyond -> exp = 0 */
#define GPT2_EXP_ONE     16384   /* Q14 fixed-point 1.0 for exp values         */
#define GPT2_ATTN_PFRAC  8       /* fractional bits for the prob-weighted V    */
