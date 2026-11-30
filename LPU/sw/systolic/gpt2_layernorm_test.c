/*
 * gpt2_layernorm_test.c — PR5 unit test for gpt2__layer_norm_i.
 *
 * Proves the integer LayerNorm reproduces the float gpt2__layer_norm
 *   xhat = (x - mean) / sqrt(var + 1e-5);  y = xhat*(g/256) + (b/256)
 *   out  = clamp(round(y / s_out), -128, 127)
 * within +/-2 LSB. Also checks the scale-invariance property: the integer
 * output is independent of s_in (the float output is too, up to negligible eps).
 *
 * Pure CPU math (no systolic RTL) — runs on core_mini_highmem_axi_sim.
 */

#include <stdint.h>
#include <stdio.h>
#include <math.h>

#include "gpt2_int_ops.h"
#include "gpt2_qparams.h"

#define D_MAX 768
static int g_fail = 0;
static int g_maxdiff = 0;

/* Float reference — byte-identical formula to gpt2__layer_norm(). */
static void ref_ln(const int8_t *in, int8_t *out, int d,
                   const int16_t *g, const int16_t *b, double s_in, double s_out)
{
    int    i;
    double sum = 0.0;
    for (i = 0; i < d; i++) sum += (double)in[i] * s_in;
    double mean = sum / (double)d;
    double var = 0.0;
    for (i = 0; i < d; i++) { double df = (double)in[i] * s_in - mean; var += df * df; }
    var /= (double)d;
    double inv = 1.0 / sqrt(var + 1e-5);
    for (i = 0; i < d; i++) {
        double xh = ((double)in[i] * s_in - mean) * inv;
        double y  = xh * ((double)g[i] / 256.0) + ((double)b[i] / 256.0);
        int32_t q = (int32_t)(y / s_out + (y >= 0.0 ? 0.5 : -0.5));
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[i] = (int8_t)q;
    }
}

static void check(const int8_t *in, int d, const int16_t *g, const int16_t *b,
                  double s_in, double s_out, const char *tag)
{
    int8_t      ref[D_MAX], got[D_MAX];
    gpt2_qmul_t m_out = gpt2_quantize_multiplier(1.0 / ((double)(1u << GPT2_LN_FRAC) * s_out));
    int         i;
    ref_ln(in, ref, d, g, b, s_in, s_out);
    gpt2__layer_norm_i(in, got, 1, d, g, b, m_out);
    for (i = 0; i < d; i++) {
        int diff = (int)got[i] - (int)ref[i];
        if (diff < 0) diff = -diff;
        if (diff > g_maxdiff) g_maxdiff = diff;
        if (diff > 2) {
            g_fail++;
            if (g_fail <= 8)
                printf("  FAIL %s i=%d in=%d got=%d ref=%d\n", tag, i, (int)in[i], (int)got[i], (int)ref[i]);
        }
    }
}

int main(void)
{
    static int8_t  in[D_MAX];
    static int16_t g[D_MAX], b[D_MAX];
    int i;

    printf("--- gpt2_layernorm_test (PR5) ---\n");

    /* gamma ~ 1.0 (Q8.8 = 256) with spread; beta small. */
    for (i = 0; i < D_MAX; i++) {
        g[i] = (int16_t)(256 + ((i * 7) % 97) - 48);   /* ~ 0.81..1.19 */
        b[i] = (int16_t)(((i * 5) % 41) - 20);          /* ~ -0.08..0.08 */
    }

    /* A spread-out row (decent variance). */
    for (i = 0; i < D_MAX; i++) in[i] = (int8_t)(((i * 53 + 17) % 255) - 127);
    check(in, 32,  g, b, 0.02,    0.02,    "d32");
    check(in, 64,  g, b, 0.02,    0.02,    "d64");
    check(in, 768, g, b, 0.02,    0.02,    "d768");
    /* scale-invariance: different s_in must give the SAME integer output. */
    check(in, 768, g, b, 0.005,   0.02,    "d768/sin=.005");
    check(in, 768, g, b, 0.05,    0.02,    "d768/sin=.05");
    check(in, 768, g, b, 0.035733,0.014056,"d768/embed");

    /* Low-variance row (small spread around a center). */
    for (i = 0; i < D_MAX; i++) in[i] = (int8_t)(10 + ((i * 3) % 7) - 3);
    check(in, 768, g, b, 0.02, 0.02, "lowvar");

    /* Constant row (var = 0 -> num = 0 -> xhat = 0 -> output = round(beta/256/s_out)). */
    for (i = 0; i < D_MAX; i++) in[i] = 42;
    check(in, 64, g, b, 0.02, 0.02, "const");

    printf("max |diff| = %d\n", g_maxdiff);
    if (g_fail == 0) printf("gpt2_layernorm_test: PASS\n");
    else             printf("gpt2_layernorm_test: FAIL (%d)\n", g_fail);
    return g_fail ? 1 : 0;
}
