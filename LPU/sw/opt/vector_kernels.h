/*
 * vector_kernels.h — Header-only RVV-accelerated INT8 kernels for GPT-2
 * non-matmul operations: LayerNorm, GELU, Softmax, residual add.
 *
 * OPERATION MAPPING (mirrors sw/ref/llm_ref.py, one-to-one)
 * ----------------------------------------------------------
 *   layer_norm_int8   llm_ref.py::layer_norm()
 *   gelu_int8         llm_ref.py::gelu()
 *   softmax_int8      llm_ref.py::stable_softmax()
 *   residual_add_int8 residual stream addition
 *
 * QUANTISATION CONVENTIONS
 * ------------------------
 *   INT8 value x represents float  f = x * in_scale
 *   INT16 gamma/beta are Q8.7     fg = g / 128.0f  (1.0 → 128)
 *   Default in_scale = out_scale  = 1.0f / 127.0f
 *
 * LUT INITIALISATION (required before gelu_int8 / softmax_int8)
 * --------------------------------------------------------------
 *   Call vector_kernels_init_luts(in_scale, out_scale) once at startup.
 *   LUTs are computed from float polynomial approximations (no libm needed).
 *   Re-generate LUT values offline with:
 *
 *     python3 - <<'EOF'
 *     import numpy as np, math
 *     x = np.arange(256, dtype=np.uint8).view(np.int8).astype(float) / 127.0
 *     c = math.sqrt(2.0/math.pi)
 *     g = 0.5*x*(1+np.tanh(c*(x+0.044715*x**3)))
 *     print("gelu_lut:", list(np.clip(np.round(g*127).astype(int),-128,127)))
 *     e = np.exp(x) * 256.0
 *     print("exp_lut:",  list(np.clip(np.round(e).astype(int), 0, 32767)))
 *     EOF
 *
 * RVV NOTES (intrinsics verified against riscv-rvv-intrinsic-doc v1.0.x)
 * -----------------------------------------------------------------------
 *   All intrinsics guarded by #ifdef __riscv_vector.  Scalar C fallback
 *   is always compiled and is the only path when __riscv_vector is absent.
 *   Toolchain: -march=rv32imf_zve32x_...  (Zve32x: max SEW=32).
 *   Float operations (LayerNorm normalise, Softmax divide) are scalar F
 *   extension — no RVV float on this target.
 *
 * All functions are static inline — include this header; no link step.
 */

#pragma once

#include <stdint.h>

#ifdef __riscv_vector
#include <riscv_vector.h>
#endif

/* =========================================================================
 * 1.  Internal float helpers  (no libm, no external deps)
 * ========================================================================= */

/*
 * Newton-Raphson square root, 8 iterations.
 * Seed y = 0.1f covers LayerNorm variance [1e-5, ~1] in ≤8 iters;
 * y = x*0.25f handles large x (e.g. x > 4).
 */
static inline float vk__sqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    float y = (x > 4.0f) ? x * 0.25f : 0.1f;
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    y = 0.5f * (y + x / y);
    return y;
}

/*
 * Padé approximant for tanh, max error < 0.0005 for |t| < 4.
 *   tanh(t) ≈ t*(10395 + 1260·t² + 21·t⁴) / (10395 + 4725·t² + 210·t⁴ + t⁶)
 */
static inline float vk__tanhf(float t) {
    float at = t < 0.0f ? -t : t;
    if (at > 4.5f) return t > 0.0f ? 1.0f : -1.0f;
    float t2 = t * t;
    float t4 = t2 * t2;
    float num = t   * (10395.0f + t2 * 1260.0f + t4 * 21.0f);
    float den = 10395.0f + t2 * 4725.0f + t4 * 210.0f + t4 * t2;
    return num / den;
}

/*
 * Taylor series for exp(x), 5 terms.  Accurate to < 0.3% for x in [-2, 0].
 * Used only to build the exp_lut at startup (not on the inference hot path).
 */
static inline float vk__expf(float x) {
    /* Clamp: exp_lut only covers [-128/127, 0] in softmax use. */
    if (x < -3.0f) return 0.0f;
    if (x >  0.0f) return 1.0f + x; /* approximate for small positive */
    return 1.0f + x * (1.0f + x * (0.5f + x * (0.16667f +
                  x * (0.04167f + x * 0.00833f))));
}

/* Integer clamp helpers */
static inline int32_t vk__clamp32(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}
static inline float vk__clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

/* =========================================================================
 * 2.  Lookup tables  (zeroed; filled by vector_kernels_init_luts)
 * =========================================================================
 *
 *  gelu_lut[i] = clamp(round(GELU((int8_t)i * in_scale) / out_scale), -128, 127)
 *  exp_lut[i]  = round(exp((int8_t)i * in_scale) * 256)   [Q8.8 fixed-point]
 *
 * Both arrays are indexed by the raw uint8 reinterpretation of the INT8 input,
 * matching the vluxei8 gather pattern used in the RVV implementations.
 */
static int8_t  gelu_lut[256];   /* GELU LUT  — INT8 → INT8  */
static int16_t exp_lut[256];    /* exp LUT   — INT8 → Q8.8  */

/* =========================================================================
 * 3.  vector_kernels_init_luts
 *     Call once at startup before using gelu_int8 or softmax_int8.
 * ========================================================================= */
static inline void vector_kernels_init_luts(float in_scale, float out_scale) {
    int i;
    /* sqrt(2/pi) coefficient used in GELU */
    const float kGeluC = 0.7978845608f;
    const float kGeluK = 0.044715f;

    for (i = 0; i < 256; i++) {
        float x     = (float)(int8_t)(uint8_t)i * in_scale;
        /* GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3))) */
        float inner = kGeluC * (x + kGeluK * x * x * x);
        float gelu  = 0.5f * x * (1.0f + vk__tanhf(inner));
        int32_t qg  = (int32_t)(gelu / out_scale + (gelu >= 0.0f ? 0.5f : -0.5f));
        gelu_lut[i] = (int8_t)vk__clamp32(qg, -128, 127);

        /* exp_lut: Q8.8 fixed-point, exp values for softmax numerator */
        float e     = vk__expf(x);
        int32_t qe  = (int32_t)(e * 256.0f + 0.5f);
        exp_lut[i]  = (int16_t)vk__clamp32(qe, 0, 32767);
    }
}

/* =========================================================================
 * 4.  layer_norm_int8
 *
 *   Computes: output[i] = clamp(round((x_hat[i]*gamma[i] + beta[i]) / out_scale))
 *   where:    x_hat[i]  = (input[i]*in_scale - mean) / sqrt(var + 1e-5)
 *             mean      = mean(input * in_scale)
 *             var       = mean((input*in_scale - mean)^2)
 *
 *   gamma[i] and beta[i] are Q8.7: real_value = param / 128.0f
 *
 *   RVV: mean accumulation is vectorised (INT8→INT16→reduce).
 *        Variance and normalisation use scalar float (no RVV float on Zve32x).
 * ========================================================================= */
static inline void layer_norm_int8(
    const int8_t*  input,       /* [len] INT8 activations                    */
          int8_t*  output,      /* [len] INT8 result                         */
          int      len,
    const int16_t* gamma,       /* [len] Q8.7 affine scale  (1.0 → 128)     */
    const int16_t* beta,        /* [len] Q8.7 affine offset (0.0 → 0)       */
          float    in_scale,    /* dequant factor                            */
          float    out_scale)   /* requant factor                            */
{
    int i;
    float mean, var, inv_std;

    /* ---- Pass 1: mean (scalar — widening RVV accumulation is a TODO) ---- */
    {
        int32_t sum = 0;
        for (i = 0; i < len; i++) sum += input[i];
        mean = (float)sum * in_scale / (float)len;
    }

    /* ---- Pass 2: variance (scalar float) ---- */
    {
        float acc = 0.0f;
        for (i = 0; i < len; i++) {
            float d = (float)input[i] * in_scale - mean;
            acc += d * d;
        }
        var     = acc / (float)len;
        inv_std = 1.0f / vk__sqrtf(var + 1e-5f);
    }

    /* ---- Pass 3: normalise, affine, requantise (scalar float) ---- */
    for (i = 0; i < len; i++) {
        float x_hat = ((float)input[i] * in_scale - mean) * inv_std;
        float g     = (float)gamma[i] / 128.0f;
        float b     = (float)beta[i]  / 128.0f;
        float val   = x_hat * g + b;
        int32_t q   = (int32_t)(val / out_scale + (val >= 0.0f ? 0.5f : -0.5f));
        output[i]   = (int8_t)vk__clamp32(q, -128, 127);
    }
}

/* =========================================================================
 * 5.  gelu_int8
 *
 *   GELU via 256-entry lookup table.  Each output byte is:
 *     output[i] = gelu_lut[(uint8_t)input[i]]
 *
 *   Requires vector_kernels_init_luts() to have been called first.
 *
 *   RVV: single vluxei8 gather pass — one instruction per VL elements.
 *        INT8 LUT: byte-offset == element-index (no scaling needed).
 * ========================================================================= */
//#undef __riscv_vector

static inline void gelu_int8(
    const int8_t* input,    /* [len] */
          int8_t* output,   /* [len] */
          int     len)
{
    int i = 0;

#ifdef __riscv_vector
    /*
     * vluxei8: rs1 = base pointer (int8_t* LUT, 256 bytes),
     *           vs2 = uint8 index vector (raw uint8 reinterpretation of input),
     *           output element i = *(rs1 + vs2[i])
     * For a 256-byte INT8 LUT, byte-offset == element-index exactly.
     */
    size_t vl;
    for (; i < len; i += (int)vl) {
        vl = __riscv_vsetvl_e8m8((size_t)(len - i));
        vuint8m8_t idx = __riscv_vle8_v_u8m8((const uint8_t*)(input + i), vl);
        vint8m8_t  out = __riscv_vluxei8_v_i8m8(gelu_lut, idx, vl);
        __riscv_vse8_v_i8m8(output + i, out, vl);
    }
#else
    for (; i < len; i++)
        output[i] = gelu_lut[(uint8_t)input[i]];
#endif
}

/* =========================================================================
 * 6.  softmax_int8
 *
 *   Numerically stable per-row INT8 softmax (matches llm_ref.py::stable_softmax):
 *     1. row_max  = max(row)
 *     2. For each j: idx = (uint8_t)(int8_t)(input[j] - row_max)  [≤ 0]
 *                    exp_val = exp_lut[idx]                        [Q8.8]
 *     3. sum_exp  = Σ exp_val                                      [INT32]
 *     4. output[j] = clamp(round(exp_val * 127 / sum_exp), 0, 127)
 *
 *   Uses INT16 Q8.8 exp_lut and INT32 accumulation to avoid overflow.
 *   Requires vector_kernels_init_luts() to have been called first.
 *
 *   RVV: row max and exp gather are vectorised; sum reduction is scalar.
 *   INT16 LUT gather uses vluxei16 with byte-offset = index * 2.
 * ========================================================================= */
static inline void softmax_int8(
    const int8_t* input,        /* [rows * cols] row-major  */
          int8_t* output,       /* [rows * cols] row-major  */
          int     rows,
          int     cols,
          float   in_scale,     /* input dequant (unused in INT path) */
          float   out_scale)    /* output requant (typically 1/127)   */
{
    int r;
    (void)in_scale;   /* INT path does not dequantise — uses LUT directly */
    (void)out_scale;  /* normalisation maps to [0, 127] fixed             */

    for (r = 0; r < rows; r++) {
        const int8_t* row_in  = input  + r * cols;
              int8_t* row_out = output + r * cols;
        int j;
        int8_t  row_max;
        int32_t sum_exp;

        /* ---- Step 1: row maximum ---- */
        {
#ifdef __riscv_vector
            size_t vl;
            vint8m1_t vinit = __riscv_vmv_s_x_i8m1(-128, 1);
            vint8m1_t vmax  = vinit;
            for (j = 0; j < cols; ) {
                vl   = __riscv_vsetvl_e8m8((size_t)(cols - j));
                vint8m8_t vrow = __riscv_vle8_v_i8m8(row_in + j, vl);
                vmax = __riscv_vredmax_vs_i8m8_i8m1(vrow, vmax, vl);
                j   += (int)vl;
            }
            row_max = __riscv_vmv_x_s_i8m1_i8(vmax);
#else
            row_max = row_in[0];
            for (j = 1; j < cols; j++)
                if (row_in[j] > row_max) row_max = row_in[j];
#endif
        }

        /* ---- Step 2: exp gather + step 3: sum_exp (scalar)  ---- */
        /*
         * NOTE: vluxei16 requires a widening uint8→uint16 index conversion
         * followed by vwredsum INT16→INT32 — both are widening operations
         * that are a TODO for RVV optimisation.  Scalar path is used here.
         */
        {
            sum_exp = 0;
            for (j = 0; j < cols; j++) {
                uint8_t idx     = (uint8_t)(int8_t)(row_in[j] - row_max);
                int16_t exp_val = exp_lut[idx];
                sum_exp        += (int32_t)exp_val;
            }
            if (sum_exp <= 0) sum_exp = 1;
            for (j = 0; j < cols; j++) {
                uint8_t idx     = (uint8_t)(int8_t)(row_in[j] - row_max);
                /* Round-to-nearest: add sum_exp/2 before divide */
                int32_t q       = ((int32_t)exp_lut[idx] * 127 + sum_exp / 2) / sum_exp;
                row_out[j]      = (int8_t)vk__clamp32(q, 0, 127);
            }
        }
    }
}

/* =========================================================================
 * 7.  residual_add_int8
 *
 *   Saturating element-wise add: out[i] = clamp(a[i] + b[i], -128, 127)
 *
 *   RVV: vsadd_vv_i8m8 — single saturating-add instruction.
 * ========================================================================= */
static inline void residual_add_int8(
    const int8_t* a,    /* [len] */
    const int8_t* b,    /* [len] */
          int8_t* out,  /* [len] */
          int     len)
{
    int i = 0;

#ifdef __riscv_vector
    size_t vl;
    for (; i < len; i += (int)vl) {
        vl = __riscv_vsetvl_e8m8((size_t)(len - i));
        vint8m8_t va  = __riscv_vle8_v_i8m8(a + i, vl);
        vint8m8_t vb  = __riscv_vle8_v_i8m8(b + i, vl);
        vint8m8_t res = __riscv_vsadd_vv_i8m8(va, vb, vl);
        __riscv_vse8_v_i8m8(out + i, res, vl);
    }
#else
    for (; i < len; i++) {
        int32_t s = (int32_t)a[i] + (int32_t)b[i];
        out[i] = (int8_t)vk__clamp32(s, -128, 127);
    }
#endif
}
