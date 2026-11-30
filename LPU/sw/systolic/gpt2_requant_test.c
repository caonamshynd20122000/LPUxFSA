/*
 * gpt2_requant_test.c — PR3 unit test for gpt2__requant_i32.
 *
 * Proves the integer requant kernel reproduces the float gpt2__requant
 *   out[i] = clamp(round(in[i] * ratio), -128, 127)
 * within +/-1 LSB, including INT8 saturation and bias-added accumulators,
 * across representative GPT-2 weight scales (the static-path requant ratio).
 *
 * Pure CPU math (no systolic RTL) — runs on core_mini_highmem_axi_sim.
 */

#include <stdint.h>
#include <stdio.h>

#include "gpt2_int_ops.h"
#include "gpt2_qparams.h"

#define N_MAX 64
static int g_fail = 0;

/* Float reference — byte-identical formula to gpt2__requant() in gpt2_layer.h. */
static int8_t ref_requant_one(int32_t acc, double real_mult)
{
    double  v = (double)acc * real_mult;
    int32_t q = (int32_t)(v >= 0.0 ? v + 0.5 : v - 0.5);
    if (q >  127) q =  127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

static void check_vec(const int32_t *acc, int n, double real_mult)
{
    int8_t      got[N_MAX];
    gpt2_qmul_t q = gpt2_quantize_multiplier(real_mult);
    int         i;
    gpt2__requant_i32(acc, got, n, q);
    for (i = 0; i < n; i++) {
        int8_t want = ref_requant_one(acc[i], real_mult);
        int    d    = (int)got[i] - (int)want;
        if (d < 0) d = -d;
        if (d > 1) {
            g_fail++;
            printf("  FAIL rm(e-9)=%ld acc=%ld got=%d want=%d\n",
                   (long)(real_mult * 1e9), (long)acc[i], (int)got[i], (int)want);
        }
    }
}

int main(void)
{
    /* Requant ratio == weight scale on the static path; representative values. */
    static const double rms[] = {
        0.0008, 0.0021, 0.012, 0.014056, 0.022391, 0.035733, 0.15, 0.5
    };
    /* Accumulators (post-bias) incl. values that saturate INT8 after scaling,
     * plus sign/zero edges. Count (32) <= N_MAX. */
    static const int32_t acc[] = {
        0, 1, -1, 50, -50, 127, -128, 5000, -5000, 100000, -100000,
        2000000, -2000000, 49467648, -49467648, 3, -3, 8888, -8888,
        100, -100, 12345, -12345, 64, -64, 9000, -9000, 256, -256, 31, -31, 7
    };
    const int n   = (int)(sizeof(acc) / sizeof(acc[0]));
    const int nrm = (int)(sizeof(rms) / sizeof(rms[0]));
    int i;

    printf("--- gpt2_requant_test (PR3) ---\n");

    for (i = 0; i < nrm; i++)
        check_vec(acc, n, rms[i]);

    /* Explicit saturation: large |acc| * moderate scale must clamp to +/-127. */
    {
        int32_t     big[4] = { 49467648, -49467648, 2000000, -2000000 };
        int8_t      got[4];
        gpt2_qmul_t q = gpt2_quantize_multiplier(0.05);
        gpt2__requant_i32(big, got, 4, q);
        if (got[0] != 127 || got[1] != -128) {
            g_fail++;
            printf("  FAIL clamp got=[%d,%d] want=[127,-128]\n", (int)got[0], (int)got[1]);
        }
    }

    if (g_fail == 0) printf("gpt2_requant_test: PASS\n");
    else             printf("gpt2_requant_test: FAIL (%d)\n", g_fail);
    return g_fail ? 1 : 0;
}
