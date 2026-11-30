/* gpt2_batch_prefill_test.c — Phase 3: validate gpt2_layer_forward_kv_batched.
 *
 * Runs MC prompt tokens through the BATCHED layer (one M=mc pass) and through MC
 * serial gpt2_layer_forward_kv() calls (fresh cache), and asserts the layer
 * OUTPUTS and the KV CACHES are bit-identical.  The batched layer is documented as
 * numerically identical to mc serial calls; this gates that claim end-to-end on the
 * real systolic RTL (cosim wires VAXISystolicWrapper), exercising the Phase-1
 * all-rows drainer accumulate + the Phase-2 M>1 HW-accumulate matmul through the
 * actual prefill code path.
 *
 * Target: cosim_gpt2_sim   (use_dma=0; the matmuls run on the real array RTL).
 */
#define GPT2_MAX_D_MODEL     128
#define GPT2_MAX_D_FF         64
#define KV_CACHE_MAX_LAYERS    1
#define KV_CACHE_MAX_SEQ       8
#define KV_CACHE_MAX_D_MODEL  32
#define GPT2_BATCH_PREFILL
#define GPT2_BATCH_SRAM      0x20040000u   /* SRAM scratch for the batched layer */

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "gpt2_layer.h"           /* pulls gpt2_kvcache.h + weight_loader.h */

#define DM   32
#define NH    1
#define DFF  64
#define MC    4                   /* batch size (== GPT2_BATCH_MC default) */

static int8_t s_stage0[1024] __attribute__((aligned(32)));
static int8_t s_stage1[1024] __attribute__((aligned(32)));

static int8_t s_wqkv_rm[DM*DM*3], s_wqkv_t[DM*DM*3];
static int8_t s_wproj_rm[DM*DM],  s_wproj_t[DM*DM];
static int8_t s_wfc1_rm[DM*DFF],  s_wfc1_t[DM*DFF];
static int8_t s_wfc2_rm[DFF*DM],  s_wfc2_t[DFF*DM];
static int16_t s_ln1_g[DM], s_ln1_b[DM], s_ln2_g[DM], s_ln2_b[DM];

static int8_t s_in[MC*DM];
static int8_t s_out_b[MC*DM];     /* batched output */
static int8_t s_out_s[MC*DM];     /* serial output  */

static int8_t kA[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
static int8_t vA[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
static int8_t kB[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
static int8_t vB[KV_CACHE_MAX_LAYERS][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];

static void setup_layer(gpt2_layer_t *lay)
{
    int i;
    memset(lay, 0, sizeof(*lay));
    wl_pack_tiled(s_wqkv_rm,  s_wqkv_t,  DM, DM*3);
    wl_pack_tiled(s_wproj_rm, s_wproj_t, DM, DM);
    wl_pack_tiled(s_wfc1_rm,  s_wfc1_t,  DM, DFF);
    wl_pack_tiled(s_wfc2_rm,  s_wfc2_t,  DFF, DM);
    lay->w_qkv.data  = s_wqkv_t;  lay->w_qkv.rows  = DM;  lay->w_qkv.cols  = DM*3;
    lay->w_qkv.scale = 1.0f/127.0f;
    lay->w_proj.data = s_wproj_t; lay->w_proj.rows = DM;  lay->w_proj.cols = DM;
    lay->w_proj.scale= 1.0f/127.0f;
    lay->w_fc1.data  = s_wfc1_t;  lay->w_fc1.rows  = DM;  lay->w_fc1.cols  = DFF;
    lay->w_fc1.scale = 1.0f/127.0f;
    lay->w_fc2.data  = s_wfc2_t;  lay->w_fc2.rows  = DFF; lay->w_fc2.cols  = DM;
    lay->w_fc2.scale = 1.0f/127.0f;
    for (i = 0; i < DM; i++) { s_ln1_g[i]=256; s_ln1_b[i]=0; s_ln2_g[i]=256; s_ln2_b[i]=0; }
    lay->ln1_gamma=s_ln1_g; lay->ln1_beta=s_ln1_b;
    lay->ln2_gamma=s_ln2_g; lay->ln2_beta=s_ln2_b;
    lay->d_model=DM; lay->n_head=NH; lay->d_ff=DFF;
    lay->scale_input=1.0f/127.0f; lay->scale_act=1.0f/127.0f;
#ifdef GPT2_INT_ONLY
    /* Integer path: derive rq_* requant multipliers + gelu LUT from the float
     * scales (no behaviour change to the float build, which ignores rq_*). */
    gpt2_layer_init_qparams(lay);
#endif
}

int main(void)
{
    gpt2_layer_t lay;
    kv_cache_t   cacheA = {0}, cacheB = {0};  /* zero-init: silence -Werror=maybe-uninitialized in the INT_ONLY build */
    int i, m, pass = 1;

    weight_loader_init((uint32_t)(uintptr_t)s_stage0,
                       (uint32_t)(uintptr_t)s_stage1, 0 /* use_dma=0 */);

    printf("=== gpt2 batched-prefill vs serial (cosim, MC=%d D=%d) ===\n", MC, DM);

    for (i = 0; i < DM*DM*3; i++) s_wqkv_rm[i]  = (int8_t)(i % 5 - 2);
    for (i = 0; i < DM*DM;   i++) s_wproj_rm[i] = (int8_t)(i % 3 - 1);
    for (i = 0; i < DM*DFF;  i++) s_wfc1_rm[i]  = (int8_t)(i % 3 - 1);
    for (i = 0; i < DFF*DM;  i++) s_wfc2_rm[i]  = (int8_t)(i % 5 - 2);
    for (i = 0; i < MC*DM;   i++) s_in[i]       = (int8_t)((i*7 + 3) % 17 - 8);

    setup_layer(&lay);

    /* ---- Batched: all MC tokens in one pass ---- */
    if (kv_cache_init(&cacheA, kA, vA, KV_CACHE_MAX_LAYERS, DM, NH,
                      KV_CACHE_MAX_SEQ, lay.scale_act) != 0) {
        printf("FAIL: kv_cache_init A\n"); return 1;
    }
    if (gpt2_layer_forward_kv_batched(&lay, &cacheA, 0, s_in, s_out_b, MC) != 0) {
        printf("FAIL: batched layer returned error\n"); return 1;
    }

    /* ---- Serial: MC tokens one at a time, fresh cache ---- */
    if (kv_cache_init(&cacheB, kB, vB, KV_CACHE_MAX_LAYERS, DM, NH,
                      KV_CACHE_MAX_SEQ, lay.scale_act) != 0) {
        printf("FAIL: kv_cache_init B\n"); return 1;
    }
    for (m = 0; m < MC; m++) {
        if (gpt2_layer_forward_kv(&lay, &cacheB, 0, s_in + m*DM, s_out_s + m*DM) != 0) {
            printf("FAIL: serial layer[%d] returned error\n", m); return 1;
        }
    }

    /* ---- Compare outputs (must be bit-identical) ---- */
    int out_mm = 0;
    for (i = 0; i < MC*DM; i++) {
        if (s_out_b[i] != s_out_s[i]) {
            if (out_mm < 8)
                printf("  OUT diff [tok %d, d %d] batched=%d serial=%d\n",
                       i / DM, i % DM, (int)s_out_b[i], (int)s_out_s[i]);
            out_mm++; pass = 0;
        }
    }
    /* ---- Compare KV caches (append order + values) ---- */
    int kv_mm = 0;
    for (m = 0; m < MC; m++)
        for (i = 0; i < DM; i++)
            if (kA[0][m][i] != kB[0][m][i] || vA[0][m][i] != vB[0][m][i]) { kv_mm++; pass = 0; }

    printf("out mismatches = %d / %d   kv mismatches = %d / %d   cur_len A=%d B=%d\n",
           out_mm, MC*DM, kv_mm, MC*DM, (int)cacheA.cur_len, (int)cacheB.cur_len);
    printf(pass ? "=== PASS: batched prefill bit-identical to serial ===\n"
                : "=== FAIL: batched != serial ===\n");
    return pass ? 0 : 1;
}
