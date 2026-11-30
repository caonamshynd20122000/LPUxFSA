/*
 * gpt2_qparams.h — Init-time producer of fixed-point requant parameters for the
 * integer-only GPT-2 path (PR2). See doc/AUDIT.md (Section J, PR2).
 *
 * WHAT
 *   gpt2_quantize_multiplier() turns a float "real multiplier" (a requant scale
 *   ratio s_in/s_out) into the integer (mult, shift) pair consumed at runtime by
 *   gpt2_apply_qmul_i32() / the PR3 requant kernel. This is the gemmlowp /
 *   I-BERT decomposition: real_multiplier = mult * 2^-31 * 2^shift, with mult
 *   normalised into [2^30, 2^31).
 *
 * WHERE IT RUNS
 *   SETUP / INIT ONLY — never on the per-token hot path. It uses frexp()/llround()
 *   (scalar F), which is why it lives here and not in the pure-integer
 *   gpt2_int_ops.h. The hot-path requant uses only the integer (mult, shift).
 *   tools/check_no_fp.sh therefore excludes init/setup functions from its gate.
 *
 * DEPENDENCIES
 *   <math.h>   — frexp, llround   (init only)
 *   gpt2_int_ops.h — gpt2_qmul_t
 */

#pragma once

#include <math.h>
#include "gpt2_int_ops.h"

/* =========================================================================
 * gpt2_quantize_multiplier — decompose a positive float scale into (mult,shift).
 *
 *   real_multiplier ≈ mult * 2^-31 * 2^shift,   mult ∈ [2^30, 2^31)
 *
 * Mirrors gemmlowp::QuantizeMultiplier. `shift` is the frexp exponent (signed;
 * <= 0 for the common real_multiplier < 1 case → a right shift at apply time).
 * real_multiplier <= 0 yields the identity-zero result {0,0}.
 * ========================================================================= */
static inline gpt2_qmul_t gpt2_quantize_multiplier(double real_multiplier)
{
    gpt2_qmul_t q = { 0, 0 };
    if (!(real_multiplier > 0.0)) return q;

    int    shift  = 0;
    double m      = frexp(real_multiplier, &shift);       /* m ∈ [0.5, 1) */
    int64_t fixed = (int64_t)llround(m * (double)(1ll << 31));

    /* round-up can push the mantissa to exactly 2^31 — renormalise. */
    if (fixed == (1ll << 31)) { fixed >>= 1; shift += 1; }

    /* multipliers this small underflow to zero in INT8 requant. */
    if (shift < -31) { fixed = 0; shift = 0; }

    q.mult  = (int32_t)fixed;
    q.shift = shift;
    return q;
}
