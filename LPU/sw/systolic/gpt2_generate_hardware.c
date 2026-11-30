/*
 * gpt2_generate_hardware.c — Multi-token autoregressive GPT-2 124M generation
 * on ZCU102 (v87), building on the H3-E single-token pipeline.
 *
 * Prefills a baked-in prompt, then greedily generates N_NEW tokens with the
 * KV cache (gpt2_inference_generate), printing the token IDs over UART. The
 * host decodes the IDs to text (sw/ref/tokenize.py --decode) — the ~1.9 MB
 * BPE decode tables are not placed on-device for this v1.
 *
 * Carries the three H3-E hardware fixes (all in shared code):
 *   1. SRAM DMA buffers (descriptor + a_tile/c_tile/stage) — DMA can't reach DTCM
 *   2. K-strip chunking in systolic_wl_fc — WEIGHT_SRAM is only 64 tiles
 *   3. argmax over real vocab (50257) — gpt2_inference_generate, this build
 *
 * KNOWN (deferred to quality phase): multi-token INT8 quality is poor
 * (per-tensor static activation quant + single KV scale). The goal here is a
 * smooth end-to-end multi-token RUN on hardware, not accurate text.
 */

/* KV-cache buffer dims MUST be set before including gpt2_inference.h (which
 * pulls gpt2_layer.h -> gpt2_kvcache.h). Full GPT-2: d_model=768, 12 layers.
 * MAX_SEQ=16 → prompt_len + n_new ≤ 16 (enough for a short demo). Kept small so
 * both K and V slabs fit inside the 1 MB on-chip SRAM (see layout below):
 *   k/v each = 12*16*768 = 144 KB; the SRAM is only 0x100000 (1 MB), NOT 4 MB. */
#define KV_CACHE_MAX_D_MODEL  768
#define KV_CACHE_MAX_LAYERS   12
/* Overridable via -DKV_CACHE_MAX_SEQ; must be >= PROMPT_LEN + GPT2_GEN_N_NEW.
 * 44 = the SRAM-resident context target (input + output tokens combined).
 * k+v = 12*2*MAX_SEQ*768 B in SRAM (1 MB total); seq=44 -> 792 KB. This only
 * fits because F1 (streaming LM head, gpt2_inf__lm_head_argmax) replaced the
 * ~196 KB full-vocab logits buffer with a 2 KB chunk scratch — see the SRAM map
 * below. A _Static_assert there guards the 1 MiB bound. */
#ifndef KV_CACHE_MAX_SEQ
#define KV_CACHE_MAX_SEQ      44
#endif

#include <stdint.h>
#include <stdio.h>

#include "gpt2_inference.h"
#include "gpt2_weights.h"   /* gpt2_model_init_from_ddr */

#ifndef GPT2_GEN_N_NEW
#define GPT2_GEN_N_NEW 8     /* tokens to generate (latency-bound on HW) */
#endif

/* =========================================================================
 * Static / SRAM storage
 * ========================================================================= */
static gpt2_layer_t s_layers[12];
static gpt2_model_t s_model;
static kv_cache_t   s_cache;

/* Baked-in prompt (host-encoded via sw/ref/tokenize.py). 15496 = "Hello".
 * Override with -DGPT2_PROMPT=464,3139,286,4881,318 for multi-token prompts. */
#ifndef GPT2_PROMPT
#define GPT2_PROMPT 15496
#endif
static const int s_prompt[]   = { GPT2_PROMPT };
#define PROMPT_LEN ((int)(sizeof(s_prompt) / sizeof(s_prompt[0])))
static int s_out[GPT2_GEN_N_NEW];

/* ---- On-chip SRAM map (1 MiB: 0x20000000..0x20100000) -------------------
 * Full-buffer LM head (GPT2_INF_NO_STREAM_LMHEAD): the v94-proven path that
 * r1base/r1meas validated on HW. The ~196 KB full-vocab logits buffer AND the
 * 792 KB KV cache BOTH fit in the 1 MiB SRAM (196 + 792 + ~12 = ~1000 KB; 16 KB
 * headroom) — F1's streaming LM head was unnecessary (it was added on a SRAM
 * miscount that wrongly charged the separate 64 KB WEIGHT_SRAM BRAM against the
 * 1 MiB), and its multi-call chunk path hangs (see memory: project_kv44_f1_r1):
 *
 *   0x20000000  full-vocab logits (gpt2_inf__logits, 50272*4 = 196 KB) -> 0x20031180
 *   0x20032000  DMA buffers (desc/a_tile/c_tile/stage0/stage1, ~7 KB)
 *   0x20034000  aall resident packed-input (4 KB)
 *   0x20035000  perf/token mirror
 *   0x20036000  KV k slab (12*44*768 = 396 KB) -> 0x20099000
 *   0x20099000  KV v slab (396 KB)             -> 0x200FC000  (16 KB headroom)
 *
 * NOTE: tokens are printed over UART ("Generated IDs:"); the mirror is an
 * interactive debug_host (mrd 0x420035000) convenience only — no committed
 * script reads it, so relocating it is safe. */
/* DMA cannot reach DTCM on v87/v94 (see H3-E) — all DMA buffers live in SRAM. */
#define GPT2_DMA_SRAM        0x20032000u
#define GPT2_SRAM_DESC       (GPT2_DMA_SRAM + 0x0000u)  /* 32 B descriptor  */
#define GPT2_SRAM_ATILE      (GPT2_DMA_SRAM + 0x0040u)  /* 1 KB Phase-B src */
#define GPT2_SRAM_CTILE      (GPT2_DMA_SRAM + 0x0440u)  /* 4 KB Phase-C dst */
#define GPT2_SRAM_STAGE0     (GPT2_DMA_SRAM + 0x1440u)  /* 1 KB             */
#define GPT2_SRAM_STAGE1     (GPT2_DMA_SRAM + 0x1840u)  /* 1 KB             */
/* R3/R4: resident packed-input buffer (4 KB, >= K_max=3072). */
#define GPT2_GEN_AALL        (GPT2_DMA_SRAM + 0x2000u)  /* 0x20034000, 4 KB */
#define GPT2_GEN_MIRROR      0x20035000u                /* perf readback via debug_host */

/* ---- KV cache storage in SRAM -------------------------------------------
 * k and v are each 12 layer-slabs of [MAX_SEQ][D_MODEL] INT8; placed back to
 * back from GPT2_KV_BASE. The _Static_assert guards the 1 MiB SRAM bound so a
 * future MAX_SEQ bump fails the build instead of silently overrunning. */
#define GPT2_KV_BASE         0x20036000u
#define GPT2_SRAM_END        0x20100000u
/* Row dim is KV_ROW_BYTES (= d_model for INT8, d_model/2 for -DGPT2_KV_INT4),
 * so the slab + the assert below auto-halve when INT4 packing is enabled. */
typedef int8_t kv_slab_t[KV_CACHE_MAX_SEQ][KV_ROW_BYTES];
_Static_assert(GPT2_KV_BASE + 24u * (uint32_t)sizeof(kv_slab_t)
               <= GPT2_SRAM_END,
               "KV cache (k+v) overflows the 1 MiB on-chip SRAM");
static kv_slab_t *const s_k_storage = (kv_slab_t *)GPT2_KV_BASE;
static kv_slab_t *const s_v_storage =
    (kv_slab_t *)(GPT2_KV_BASE + 12u * sizeof(kv_slab_t));

#ifdef WL_PROFILE_SUBSTEP
/* Per-phase cycle accumulators consumed by weight_loader.h's WL_PS macro.
 * Profiles where generate's cycles go: fillA=Phase-A weight DMA (DDR4->WEIGHT_SRAM),
 * pack=input pack, loadB=Phase-B ifmap DMA, compC=systolic start+IRQ-wait+Phase-C
 * drain DMA, acc=output accumulate. Dumped to the SRAM mirror after generate. */
uint64_t wl__ps_fillA = 0, wl__ps_pack = 0, wl__ps_loadB = 0,
         wl__ps_compC = 0, wl__ps_acc = 0;
uint64_t gpt2__ps_elt = 0;   /* elementwise total: LN+requant+residual+GELU */
uint64_t gpt2__ps_ln = 0, gpt2__ps_rq = 0, gpt2__ps_res = 0, gpt2__ps_gelu = 0;
uint64_t wl__ps_mm = 0;   /* total time inside systolic_wl_fc (matmul + its glue) */
#endif

int main(void) {
    *(volatile uint32_t *)0x001000F0 = 0xCA000001U;  /* main() entered */
    gpt2_rvv_enable_vs();   /* enable mstatus.VS for the RVV build (no-op otherwise) */
    printf("--- LPU GPT-2 124M Autoregressive Generation ---\n");
    *(volatile uint32_t *)0x001000F4 = 0xCA000002U;

    /* DMA buffers → SRAM, then init weight loader in full-DMA mode + IRQ. */
    weight_loader_set_desc_buf((wl_dma_desc_t *)GPT2_SRAM_DESC);
    weight_loader_set_tile_bufs((int8_t  *)GPT2_SRAM_ATILE,
                                (int32_t *)GPT2_SRAM_CTILE);
    /* R3/R4: SRAM resident packed-input buffer enables the pack-hoist, array
     * K-tile accumulate, and (with -DWL_AUTO_SEQUENCE) the controller
     * auto-sequence + resident-ifmap loadB hoist on the generation matmuls. */
    weight_loader_set_aall_buf((int8_t *)GPT2_GEN_AALL);
    weight_loader_init(GPT2_SRAM_STAGE0, GPT2_SRAM_STAGE1, 2);
    systolic_plic_init();
    weight_loader_enable_irq();

    gpt2_model_init_from_ddr(&s_model, s_layers);
#ifdef GPT2_INT_ONLY
    /* Integer-only: bake model-level params (embed/final-LN) and resolve the
     * per-layer scale_input chain so rq_res1_a is correct (PR9). */
    gpt2_model_init_qparams(&s_model);
#endif
    printf("Model initialized from DDR4 (base 0x%08X)\n", GPT2_WEIGHTS_DDR_BASE);

    /* KV cache lives in SRAM; scale_kv is a single value (per-layer KV scales
     * are a quality-phase item). Use the embedding scale as a placeholder. */
    if (kv_cache_init(&s_cache, s_k_storage, s_v_storage,
                      s_model.n_layers, s_model.d_model,
                      s_model.layers[0].n_head, KV_CACHE_MAX_SEQ,
                      s_model.scale_act) != 0) {
        printf("ERROR: kv_cache_init failed!\n");
        return 1;
    }
#ifdef GPT2_INT_ONLY
    /* Integer-only: build the exp LUT + per-layer attention multipliers
     * (s_q == s_out == each layer's scale_act). */
    {
        static float s_layer_sact[12];
        int li;
        for (li = 0; li < s_model.n_layers; li++)
            s_layer_sact[li] = s_model.layers[li].scale_act;
        gpt2_kvcache_init_int_params(&s_cache, s_layer_sact, s_model.layers[0].n_head);
    }
#endif

    printf("Prompt tokens:");
    for (int i = 0; i < PROMPT_LEN; i++) printf(" %d", s_prompt[i]);
    printf("\nGenerating %d tokens...\n", GPT2_GEN_N_NEW);

    /* Measure multi-token generation throughput: prefill (PROMPT_LEN forwards)
     * + N_NEW decode forwards, each M=1 with KV cache. tok/s = N_NEW / time. */
    *(volatile uint32_t *)GPT2_GEN_MIRROR = 0x6E000001U;   /* started */
    uint64_t c0 = rdcycle64();
    int r = gpt2_inference_generate(&s_model, &s_cache,
                                    s_prompt, PROMPT_LEN,
                                    s_out, GPT2_GEN_N_NEW);
    uint64_t gen_cycles = rdcycle64() - c0;
    if (r < 0) {
        printf("ERROR: generate failed (%d)!\n", r);
        return 1;
    }
    /* Mirror perf to SRAM for debug_host readback (UART-independent):
     *   +0x00 done marker, +0x04 N_NEW, +0x08/0x0C gen_cycles lo/hi,
     *   +0x10 prompt_len, +0x14..0x14+4*N_NEW out token IDs. */
    *(volatile uint32_t *)(GPT2_GEN_MIRROR + 0x04) = (uint32_t)GPT2_GEN_N_NEW;
    *(volatile uint32_t *)(GPT2_GEN_MIRROR + 0x08) = (uint32_t)(gen_cycles & 0xFFFFFFFFu);
    *(volatile uint32_t *)(GPT2_GEN_MIRROR + 0x0C) = (uint32_t)(gen_cycles >> 32);
    *(volatile uint32_t *)(GPT2_GEN_MIRROR + 0x10) = (uint32_t)PROMPT_LEN;
    for (int i = 0; i < GPT2_GEN_N_NEW; i++)
        *(volatile uint32_t *)(GPT2_GEN_MIRROR + 0x14 + 4*i) = (uint32_t)s_out[i];
#ifdef WL_PROFILE_SUBSTEP
    /* Per-phase breakdown to mirror+0x200.. (lo,hi pairs): fillA,pack,loadB,compC,
     * acc,elt,ln,rq,res,gelu,mm. Sum approaches gen_cycles; the dominant term
     * localizes the slowdown. */
    {
        /* +0x200: clear of the out-token IDs at +0x14 (up to 122 tokens -> seq_len 123). */
        volatile uint32_t *pp = (volatile uint32_t *)(GPT2_GEN_MIRROR + 0x200);
        uint64_t cs[11] = { wl__ps_fillA, wl__ps_pack, wl__ps_loadB,
                            wl__ps_compC, wl__ps_acc, gpt2__ps_elt,
                            gpt2__ps_ln, gpt2__ps_rq, gpt2__ps_res, gpt2__ps_gelu,
                            wl__ps_mm };
        for (int i = 0; i < 11; i++) {
            pp[2*i]   = (uint32_t)(cs[i] & 0xFFFFFFFFu);
            pp[2*i+1] = (uint32_t)(cs[i] >> 32);
        }
    }
#endif
    *(volatile uint32_t *)GPT2_GEN_MIRROR = 0x6E000002U;   /* done */

    /* Print IDs for host-side decode (tokenize.py --decode). */
    printf("Generated IDs:");
    for (int i = 0; i < GPT2_GEN_N_NEW; i++) printf(" %d", s_out[i]);
    printf("\nDONE\n");

    /* Park the core (crt0 uses "tail main", ra is never set; see
     * gpt2_inference_hardware.c). */
    for (;;) { __asm__ volatile("wfi"); }
}
