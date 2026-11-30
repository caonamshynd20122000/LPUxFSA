/*
 * gpt2_softmax_test.c — PR7 unit test for gpt2__attention_kv_i.
 *
 * Builds the exp LUT + per-layer attention multipliers via the real
 * gpt2_kvcache_init_int_params (GPT2_INT_ONLY), then proves the integer
 * softmax+attention reproduces the float gpt2__attention_kv within +/-2 LSB,
 * across head counts, cache lengths, and K/V/Q scales.
 *
 * Self-contained: includes gpt2_kvcache.h only (no gpt2_layer.h / RISC-V asm).
 * Runs on core_mini_highmem_axi_sim.
 */

#ifndef GPT2_INT_ONLY
#define GPT2_INT_ONLY
#endif
#define KV_CACHE_MAX_LAYERS   1
#define KV_CACHE_MAX_SEQ      16
#define KV_CACHE_MAX_D_MODEL  256

#include <stdint.h>
#include <stdio.h>

#include "gpt2_kvcache.h"

static int8_t k_store[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
static int8_t v_store[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];

static uint32_t g_rng = 0x1234567u;
static int rnd_i8(void) { g_rng = g_rng * 1103515245u + 12345u; return (int)(int8_t)(g_rng >> 16); }

int main(void)
{
    static kv_cache_t c;
    static const struct { int dm, nh, S; float skv, sact; } cfg[] = {
        {  64, 1,  5, 1.0f / 127.0f, 0.02f },
        { 128, 2,  8, 0.02f,         0.02f },
        { 256, 4, 16, 0.03f,         0.04f },
        {  32, 1,  1, 0.02f,         0.02f },   /* cur_len = 1: softmax = 1.0 */
        {  64, 2, 12, 0.0078f,       0.03f },
    };
    int ci, i, j, fail = 0, maxd = 0;

    printf("--- gpt2_softmax_test (PR7) ---\n");

    for (ci = 0; ci < (int)(sizeof(cfg) / sizeof(cfg[0])); ci++) {
        int   dm = cfg[ci].dm, nh = cfg[ci].nh, S = cfg[ci].S;
        float skv = cfg[ci].skv, sact = cfg[ci].sact;
        int8_t q[KV_CACHE_MAX_D_MODEL], ref[KV_CACHE_MAX_D_MODEL], got[KV_CACHE_MAX_D_MODEL];
        float  ls[1];
        int    cmax = 0;

        kv_cache_init(&c, k_store, v_store, 1, dm, nh, S, skv);
        for (j = 0; j < S; j++)
            for (i = 0; i < dm; i++) { c.k[0][j][i] = (int8_t)rnd_i8(); c.v[0][j][i] = (int8_t)rnd_i8(); }
        c.cur_len = S;
        for (i = 0; i < dm; i++) q[i] = (int8_t)rnd_i8();

        ls[0] = sact;
        gpt2_kvcache_init_int_params(&c, ls, nh);

        gpt2__attention_kv  (&c, 0, q, ref, sact, sact);
        gpt2__attention_kv_i(&c, 0, q, got, c.attn_m_idx[0], c.attn_m_av[0], c.exp_lut);

        for (i = 0; i < dm; i++) {
            int d = (int)got[i] - (int)ref[i];
            if (d < 0) d = -d;
            if (d > cmax) cmax = d;
            if (d > maxd) maxd = d;
            if (d > 2) {
                fail++;
                if (fail <= 8) printf("  FAIL cfg%d i=%d got=%d ref=%d\n", ci, i, (int)got[i], (int)ref[i]);
            }
        }
        printf("  cfg%d (dm=%d nh=%d S=%d): max|diff|=%d\n", ci, dm, nh, S, cmax);
    }

    printf("max |diff| = %d\n", maxd);
    if (fail == 0) printf("gpt2_softmax_test: PASS\n");
    else           printf("gpt2_softmax_test: FAIL (%d)\n", fail);
    return fail ? 1 : 0;
}
