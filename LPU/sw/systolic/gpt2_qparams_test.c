/*
 * gpt2_qparams_test.c — PR2 unit test for the integer requant metadata path.
 *
 * Validates that gpt2_quantize_multiplier() (float -> (mult,shift), init-time)
 * followed by gpt2_apply_qmul_i32() (pure integer, hot-path) reproduces the
 * float requant round(acc * real_multiplier) within +/-1 LSB, across
 * representative GPT-2 requant scales and INT32 accumulators.
 *
 * Pure CPU math — no systolic RTL — so it runs on core_mini_highmem_axi_sim.
 */

#include <stdint.h>
#include <stdio.h>

#include "gpt2_int_ops.h"
#include "gpt2_qparams.h"

static int g_fail = 0;

static void check_one(double real_mult, int32_t acc)
{
    gpt2_qmul_t q     = gpt2_quantize_multiplier(real_mult);
    int32_t     got   = gpt2_apply_qmul_i32(acc, q);
    double      exact = (double)acc * real_mult;
    int32_t     want  = (int32_t)(exact >= 0.0 ? exact + 0.5 : exact - 0.5);
    int32_t     d     = got - want;
    if (d < 0) d = -d;
    if (d > 1) {
        g_fail++;
        printf("  FAIL rm(e-9)=%ld acc=%ld got=%ld want=%ld diff=%ld mult=%ld shift=%ld\n",
               (long)(real_mult * 1e9), (long)acc, (long)got, (long)want,
               (long)d, (long)q.mult, (long)q.shift);
    }
}

int main(void)
{
    /* Representative requant ratios = GPT-2 weight scales (all < 1, drawn from
     * gpt2_weights.h SCL_*) plus boundary cases up to 1.0. */
    static const double rms[] = {
        0.000800, 0.002100, 0.003500, 0.012000, 0.014056, 0.022391,
        0.035733, 0.15, 0.5, 0.7071, 0.999, 1.0
    };
    /* Accumulators spanning the realistic INT32 MAC range (|acc| ~ 5e7 for
     * K=3072 INT8xINT8) plus sign/zero edges. */
    static const int32_t accs[] = {
        0, 1, -1, 2, -2, 127, -128, 1000, -1000, 32768, -32768,
        100000, -100000, 1000000, -1000000, 49467648, -49467648
    };

    const int nrm  = (int)(sizeof(rms)  / sizeof(rms[0]));
    const int nacc = (int)(sizeof(accs) / sizeof(accs[0]));
    int i, j;

    printf("--- gpt2_qparams_test (PR2) ---\n");

    /* 1. Normalisation: every nonzero multiplier lands in [2^30, 2^31). */
    for (i = 0; i < nrm; i++) {
        gpt2_qmul_t q = gpt2_quantize_multiplier(rms[i]);
        if (rms[i] > 0.0 && q.mult < (1 << 30)) {
            g_fail++;
            printf("  FAIL norm rm(e-9)=%ld mult=%ld below 2^30\n",
                   (long)(rms[i] * 1e9), (long)q.mult);
        }
    }

    /* 2. Apply round-trips vs float requant within +/-1 LSB. */
    for (i = 0; i < nrm; i++)
        for (j = 0; j < nacc; j++)
            check_one(rms[i], accs[j]);

    /* 3. Non-positive real_multiplier yields the {0,0} identity. */
    {
        gpt2_qmul_t qz = gpt2_quantize_multiplier(0.0);
        if (qz.mult != 0 || qz.shift != 0) { g_fail++; printf("  FAIL zero-mult\n"); }
        if (gpt2_apply_qmul_i32(12345, qz) != 0) { g_fail++; printf("  FAIL zero-apply\n"); }
    }

    if (g_fail == 0) printf("gpt2_qparams_test: PASS\n");
    else             printf("gpt2_qparams_test: FAIL (%d)\n", g_fail);
    return g_fail ? 1 : 0;
}
