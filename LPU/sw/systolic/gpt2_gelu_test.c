/*
 * gpt2_gelu_test.c — PR6 unit test for gpt2__gelu_i.
 *
 * Replicates the GELU LUT bake (from gpt2_layer_init_qparams) and the float
 * gpt2__gelu() per-element op, then proves the integer LUT lookup reproduces
 * the float GELU bit-for-bit (max |diff| = 0) for all 256 INT8 inputs across
 * several activation scales.
 *
 * Self-contained (does not pull gpt2_layer.h, which carries RISC-V-only asm);
 * the LUT bake and the reference share the SAME gelu_f32 used by the firmware,
 * so the integer path is exact by construction. Runs on core_mini_highmem_axi_sim.
 */

#include <stdint.h>
#include <stdio.h>

#include "gpt2_int_ops.h"

/* Copy of gpt2__gelu_f32 from gpt2_layer.h (GPT-2 tanh approximation). */
static float gelu_f32(float x)
{
    float x3    = x * x * x;
    float inner = 0.7978845608f * (x + 0.044715f * x3);
    float ai    = inner < 0.0f ? -inner : inner;
    float t;
    if (ai >= 5.0f) t = inner >= 0.0f ? 1.0f : -1.0f;
    else { float i2 = inner * inner; t = inner * (27.0f + i2) / (27.0f + 9.0f * i2); }
    return 0.5f * x * (1.0f + t);
}

/* Copy of the float gpt2__gelu() per-element op — the reference. */
static int8_t gelu_ref(int8_t in, float s_in, float s_out)
{
    float   v = gelu_f32((float)in * s_in);
    int32_t q = (int32_t)(v / s_out + (v >= 0.0f ? 0.5f : -0.5f));
    if (q >  127) q =  127;
    if (q < -128) q = -128;
    return (int8_t)q;
}

/* Copy of the LUT bake in gpt2_layer_init_qparams (GPT2_INT_ONLY). */
static void build_lut(int8_t lut[256], float s)
{
    int k;
    for (k = 0; k < 256; k++) {
        int8_t  qin = (int8_t)(uint8_t)k;
        float   v   = gelu_f32((float)qin * s);
        int32_t q   = (int32_t)(v / s + (v >= 0.0f ? 0.5f : -0.5f));
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        lut[k] = (int8_t)q;
    }
}

int main(void)
{
    static const double scales[] = { 0.02, 0.05, 0.008, 0.014056 };
    int8_t lut[256];
    int    si, k, fail = 0, maxd = 0;

    printf("--- gpt2_gelu_test (PR6) ---\n");

    for (si = 0; si < (int)(sizeof(scales) / sizeof(scales[0])); si++) {
        float s = (float)scales[si];
        build_lut(lut, s);
        for (k = 0; k < 256; k++) {
            int8_t qin = (int8_t)(uint8_t)k;
            int8_t got, ref;
            gpt2__gelu_i(&qin, &got, 1, lut);   /* integer LUT lookup */
            ref = gelu_ref(qin, s, s);          /* float reference    */
            int d = (int)got - (int)ref;
            if (d < 0) d = -d;
            if (d > maxd) maxd = d;
            if (d > 0) {
                fail++;
                if (fail <= 8)
                    printf("  FAIL s(e-9)=%ld in=%d got=%d ref=%d\n",
                           (long)(s * 1e9), (int)qin, (int)got, (int)ref);
            }
        }
    }

    printf("max |diff| = %d\n", maxd);
    if (fail == 0) printf("gpt2_gelu_test: PASS\n");
    else           printf("gpt2_gelu_test: FAIL (%d)\n", fail);
    return fail ? 1 : 0;
}
