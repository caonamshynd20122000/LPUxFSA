/*
 * gpt2_residual_test.c — PR4 unit test for gpt2__residual_add_i.
 *
 * Proves the integer residual add reproduces the float gpt2__residual_add
 *   out[i] = clamp(round((a[i]*s_a + b[i]*s_b) / s_out), -128, 127)
 * within +/-1 LSB, including INT8 saturation. Covers the two real residual
 * configurations (ra = s_in/s_act with rb = 1; and ra = rb = 1, which must be
 * EXACT) plus general both-ratios-non-1 cases.
 *
 * Pure CPU math (no systolic RTL) — runs on core_mini_highmem_axi_sim.
 */

#include <stdint.h>
#include <stdio.h>

#include "gpt2_int_ops.h"
#include "gpt2_qparams.h"

#define N 64
static int g_fail = 0;

/* Float reference — byte-identical formula to gpt2__residual_add(). */
static int8_t ref_resid_one(int8_t a, int8_t b, double sa, double sb, double sout)
{
    double  v = (double)a * sa + (double)b * sb;
    double  q = v / sout;
    int32_t r = (int32_t)(q >= 0.0 ? q + 0.5 : q - 0.5);
    if (r >  127) r =  127;
    if (r < -128) r = -128;
    return (int8_t)r;
}

static void check_case(double sa, double sb, double sout)
{
    int8_t      a[N], b[N], got[N];
    int         i;
    for (i = 0; i < N; i++) { a[i] = (int8_t)(i * 4 - 128); b[i] = (int8_t)(127 - i * 3); }

    gpt2_qmul_t ma = gpt2_quantize_multiplier(sa / sout);
    gpt2_qmul_t mb = gpt2_quantize_multiplier(sb / sout);
    gpt2__residual_add_i(a, b, got, N, ma, mb);

    for (i = 0; i < N; i++) {
        int8_t want = ref_resid_one(a[i], b[i], sa, sb, sout);
        int    d    = (int)got[i] - (int)want;
        if (d < 0) d = -d;
        if (d > 1) {
            g_fail++;
            printf("  FAIL sa/sout(e-9)=%ld sb/sout(e-9)=%ld a=%d b=%d got=%d want=%d\n",
                   (long)(sa / sout * 1e9), (long)(sb / sout * 1e9),
                   (int)a[i], (int)b[i], (int)got[i], (int)want);
        }
    }
}

int main(void)
{
    printf("--- gpt2_residual_test (PR4) ---\n");

    /* Residual #1 shape: ra = s_in/s_act, rb = 1. */
    check_case(0.05,     0.02,     0.02);       /* ra = 2.5,  rb = 1 */
    check_case(0.01,     0.02,     0.02);       /* ra = 0.5,  rb = 1 */
    check_case(0.035733, 0.014056, 0.014056);   /* embed->layer ratio, rb = 1 */
    /* Residual #2 shape: ra = rb = 1 (exact). */
    check_case(0.02,     0.02,     0.02);
    /* General: both ratios non-1 (must hold within +/-1). */
    check_case(0.013,    0.027,    0.02);
    check_case(0.05,     0.03,     0.02);

    /* Explicit ra=rb=1: out = clamp(a + b). */
    {
        int8_t      a[4]   = { 100, -100, 127, -128 };
        int8_t      b[4]   = {  50,  -50,  10,  -10 };
        int8_t      exp[4] = { 127, -128, 127, -128 };  /* 150,-150,137,-138 clamped */
        int8_t      got[4];
        gpt2_qmul_t one = gpt2_quantize_multiplier(1.0);
        int         i;
        gpt2__residual_add_i(a, b, got, 4, one, one);
        for (i = 0; i < 4; i++)
            if (got[i] != exp[i]) {
                g_fail++;
                printf("  FAIL unit-add i=%d got=%d exp=%d\n", i, (int)got[i], (int)exp[i]);
            }
    }

    if (g_fail == 0) printf("gpt2_residual_test: PASS\n");
    else             printf("gpt2_residual_test: FAIL (%d)\n", g_fail);
    return g_fail ? 1 : 0;
}
