/*
 * gpt2_inference.h — Full GPT-2 single-token inference pipeline for LPU.
 *
 * Implements the complete forward pass for seq_len=1 (no KV-cache):
 *
 *   token_id
 *     → token embedding lookup (wte[token_id])
 *     → position embedding add (wpe[0], pos=0)
 *     → re-quantise to scale_act
 *     → N × gpt2_layer_forward()          [systolic array]
 *     → final LayerNorm
 *     → LM head: [1, d_model] × [d_model, vocab] → logits   [systolic array]
 *     → greedy argmax → next_token
 *
 * USAGE
 * -----
 *   Override before inclusion to reduce static scratch for small-d testing:
 *
 *     #define GPT2_INF_MAX_D_MODEL   128   // ≥ d_model; default 768
 *     #define GPT2_INF_MAX_VOCAB      64   // ≥ vocab_size; default 50257
 *     #define GPT2_INF_MAX_LAYERS      2   // ≥ n_layers; default 12
 *     #include "gpt2_inference.h"
 *
 *   Include in exactly ONE .c file per binary (static storage inside header).
 *
 * WEIGHT LAYOUT
 * -------------
 *   wte, wpe    : row-major INT8, [vocab_size × d_model] and [max_pos × d_model]
 *   lm_head     : fc_layer_t with ddr_base pointing to TILED INT8
 *                 (convert with wl_pack_tiled() before use)
 *   layer weights: managed by gpt2_layer_t (see gpt2_layer.h)
 *
 * SEQ_LEN CONSTRAINT
 *   seq_len=1 only.  Multi-token generation (KV-cache) is future work.
 *   gpt2_inference_forward() returns -1 immediately if alignment checks fail.
 *
 * QUANTISATION CONVENTION
 *   float_value = int8_value × scale  (symmetric, zero_point = 0).
 *   Embedding add is done in float then re-quantised to scale_act.
 *
 * DEPENDENCIES
 *   gpt2_layer.h     — gpt2_layer_t, gpt2_layer_forward(), gpt2__layer_norm(),
 *                      gpt2__requant(), gpt2__residual_add(), gpt2__gelu()
 *   weight_loader.h  — fc_layer_t, systolic_wl_fc(), wl_pack_tiled()
 *   quantize.h       — qmatrix_t
 */

#pragma once

#include <stdint.h>
#include "gpt2_layer.h"   /* pulls in weight_loader.h + quantize.h */

#ifndef GPT2_RDCYCLE64
#define GPT2_RDCYCLE64
static inline uint64_t rdcycle64(void) {
#ifdef __riscv
    uint32_t lo, hi0, hi1;
    __asm__ volatile(
        "1:"
        "  csrr %0, mcycleh;"
        "  csrr %1, mcycle;"
        "  csrr %2, mcycleh;"
        "  bne  %0, %2, 1b;"
        : "=r"(hi0), "=r"(lo), "=r"(hi1)
        :);
    return ((uint64_t)hi0 << 32) | (uint64_t)lo;
#else
    return 0ULL;
#endif
}
#endif

/* Coarse progress marker for the generate path (localizes hangs on FPGA via a
 * DTCM read). No-op unless GPT2_GEN_MARK_ADDR is defined (e.g. 0x001000F8). */
#ifdef GPT2_GEN_MARK_ADDR
#define GPT2_GEN_MARK(v) (*(volatile uint32_t *)(GPT2_GEN_MARK_ADDR) = (uint32_t)(v))
#else
#define GPT2_GEN_MARK(v) ((void)0)
#endif

/* Cycle/MAC counters for a single-token GPT-2 forward pass.
 * embed_cycles      token embedding lookup + position add + requantise
 * layer_cycles      all transformer layer calls combined
 * final_ln_cycles   final LayerNorm
 * lm_head_cycles    LM-head zero-fill + systolic FC
 * argmax_cycles     greedy argmax over logits
 * total_cycles      full function wall time
 * total_macs        analytical MAC count for layers + LM head
 * tops              effective TOPS at 800 MHz using 2 ops per MAC
 * macs_per_cycle    achieved MAC throughput in MACs/cycle
 */
typedef struct {
    uint64_t embed_cycles;
    uint64_t layer_cycles;
    uint64_t final_ln_cycles;
    uint64_t lm_head_cycles;
    uint64_t argmax_cycles;
    uint64_t total_cycles;
    uint32_t total_macs;
    float    tops;
    float    macs_per_cycle;
} gpt2_perf_counters_t;

/* =========================================================================
 * Buffer-size configuration
 * Override before #include to reduce DTCM usage in small-d tests.
 * ========================================================================= */
#ifndef GPT2_INF_MAX_D_MODEL
#  define GPT2_INF_MAX_D_MODEL  768
#endif
#ifndef GPT2_INF_MAX_VOCAB
#  define GPT2_INF_MAX_VOCAB    50257
#endif
#ifndef GPT2_INF_MAX_LAYERS
#  define GPT2_INF_MAX_LAYERS   12
#endif
/* F1 (streaming LM head): vocab columns computed per systolic_wl_fc() call in
 * gpt2_inf__lm_head_argmax(). Must be a multiple of SYSTOLIC_N (32). The LM-head
 * scratch is GPT2_LM_CHUNK_COLS * 4 bytes (512 -> 2 KiB) instead of a full
 * vocab_size * 4 (~196 KiB) buffer — this is what lets the 44-token KV cache
 * fit in the 1 MiB on-chip SRAM. */
#ifndef GPT2_LM_CHUNK_COLS
#  define GPT2_LM_CHUNK_COLS    512
#endif

/* =========================================================================
 * gpt2_model_t — full model descriptor
 *
 * All weight pointers must be pre-loaded into addressable memory
 * (DTCM/SRAM for cosim; DDR4 for FPGA) before calling gpt2_inference_forward().
 *
 *   wte         Token embedding table [vocab_size × d_model], row-major INT8.
 *   scale_wte   Quantisation scale: float = int8 × scale_wte.
 *   wpe         Position embedding table [max_pos × d_model], row-major INT8.
 *               seq_len=1 uses only row 0 (wpe[0..d_model-1]).
 *   scale_wpe   Quantisation scale for wpe.
 *   n_layers    Number of transformer layers (≤ GPT2_INF_MAX_LAYERS).
 *   layers      Caller-allocated array of gpt2_layer_t [n_layers].
 *               All fields (w_*, ln*, d_model, n_head, d_ff, scale_act)
 *               must be fully populated.  scale_input is set by the pipeline.
 *   ln_f_gamma  Final LayerNorm gain [d_model], Q8.8 (float × 256).
 *   ln_f_beta   Final LayerNorm bias [d_model], Q8.8.
 *   lm_head     fc_layer_t for the LM head matmul:
 *                 .ddr_base  address of TILED INT8 weight data [d_model × vocab]
 *                 .K         d_model (accumulation depth)
 *                 .N         vocab_size (output width)
 *                 .scale     weight quantisation scale
 *               Use wl_pack_tiled(row_major, tiled, K, N) to prepare.
 *   d_model     Embedding dimension; must be a multiple of SYSTOLIC_N (32).
 *   vocab_size  Vocabulary size; must be a multiple of SYSTOLIC_N (32).
 *   scale_act   Common scale for all intermediate INT8 activation tensors.
 * ========================================================================= */
typedef struct {
    const int8_t  *wte;
    float          scale_wte;
    const int8_t  *wpe;
    float          scale_wpe;
    int            n_layers;
    gpt2_layer_t  *layers;
    int16_t       *ln_f_gamma;
    int16_t       *ln_f_beta;
    fc_layer_t     lm_head;
    int            d_model;
    int            vocab_size;     /* LM-head matmul width (padded to mult of 32) */
    int            real_vocab_size;/* valid token count for argmax; 0 => vocab_size.
                                    * GPT-2: 50257 real vs 50272 padded. Padded
                                    * LM-head rows give logit 0 and would win the
                                    * argmax over all-negative real logits, so the
                                    * argmax must stop at the real vocabulary. */
    float          scale_act;

    /* Integer-only (PR9) model-level requant params, set by gpt2_model_init_qparams:
     * token/pos embedding multipliers (scaled by 2^GPT2_EMBED_PFRAC) and the
     * final-LN output multiplier. Unused (and harmless) on the float path. */
    gpt2_qmul_t    rq_embed_tok;
    gpt2_qmul_t    rq_embed_pos;
    gpt2_qmul_t    rq_ln_f;
} gpt2_model_t;

/* Fixed-point fractional bits for the integer token+pos embedding accumulate. */
#define GPT2_EMBED_PFRAC 8

/* =========================================================================
 * gpt2_inf__embed — token + position embedding to scale_act, INT8 out.
 *   out[j] = clamp(round(wte[tok][j]*s_wte/s_act + wpe[pos][j]*s_wpe/s_act))
 * Integer path (GPT2_INT_ONLY) accumulates both scaled terms in
 * Q.GPT2_EMBED_PFRAC and rounds once (sub-LSB error vs the float single-round),
 * so it tracks the float embed to within rounding. Pure integer.
 * ========================================================================= */
#ifdef GPT2_INT_ONLY
static inline int8_t gpt2_inf__embed_one(int32_t tv, int32_t pv,
                                         gpt2_qmul_t rq_tok, gpt2_qmul_t rq_pos)
{
    int32_t acc = gpt2_apply_qmul_i32(tv, rq_tok)
                + gpt2_apply_qmul_i32(pv, rq_pos);  /* Q.PFRAC */
    int32_t o   = gpt2_rounding_shift_right_i32(acc, GPT2_EMBED_PFRAC);
    if (o >  127) o =  127;
    if (o < -128) o = -128;
    return (int8_t)o;
}

static inline void gpt2_inf__embed(const gpt2_model_t *m, int tok, int pos, int8_t *out)
{
    int j, D = m->d_model;
    const int8_t *tr = m->wte + (int32_t)tok * D;
    const int8_t *pr = m->wpe + (int32_t)pos * D;
    if ((((uintptr_t)tr | (uintptr_t)pr) & 3u) == 0u && (D & 3) == 0) {
        /* 32-bit word loads cut uncached DDR4 reads 4x (1,536 lb -> 384 lw). */
        const uint32_t *tr4 = (const uint32_t *)tr;
        const uint32_t *pr4 = (const uint32_t *)pr;
        int nw = D >> 2;
        for (j = 0; j < nw; j++) {
            uint32_t tw = tr4[j];
            uint32_t pw = pr4[j];
            int base = j << 2;
            out[base + 0] = gpt2_inf__embed_one((int32_t)(int8_t)(tw & 0xFFu),
                                                (int32_t)(int8_t)(pw & 0xFFu),
                                                m->rq_embed_tok, m->rq_embed_pos);
            out[base + 1] = gpt2_inf__embed_one((int32_t)(int8_t)((tw >> 8)  & 0xFFu),
                                                (int32_t)(int8_t)((pw >> 8)  & 0xFFu),
                                                m->rq_embed_tok, m->rq_embed_pos);
            out[base + 2] = gpt2_inf__embed_one((int32_t)(int8_t)((tw >> 16) & 0xFFu),
                                                (int32_t)(int8_t)((pw >> 16) & 0xFFu),
                                                m->rq_embed_tok, m->rq_embed_pos);
            out[base + 3] = gpt2_inf__embed_one((int32_t)(int8_t)((tw >> 24) & 0xFFu),
                                                (int32_t)(int8_t)((pw >> 24) & 0xFFu),
                                                m->rq_embed_tok, m->rq_embed_pos);
        }
    } else {
        for (j = 0; j < D; j++) {
            out[j] = gpt2_inf__embed_one((int32_t)tr[j], (int32_t)pr[j],
                                         m->rq_embed_tok, m->rq_embed_pos);
        }
    }
}
#else
static inline void gpt2_inf__embed(const gpt2_model_t *m, int tok, int pos, int8_t *out)
{
    int j, D = m->d_model;
    const int8_t *tr = m->wte + (int32_t)tok * D;
    const int8_t *pr = m->wpe + (int32_t)pos * D;
    for (j = 0; j < D; j++) {
        float   vf = (float)tr[j] * m->scale_wte + (float)pr[j] * m->scale_wpe;
        int32_t q  = (int32_t)(vf / m->scale_act + (vf >= 0.0f ? 0.5f : -0.5f));
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[j] = (int8_t)q;
    }
}
#endif

/* =========================================================================
 * gpt2_model_init_qparams — set the integer-only model-level requant params.
 * Call once after the model is populated (init-time float; never on the hot
 * path). Harmless to call on the float path. Per-layer params are set by
 * gpt2_layer_init_qparams (already invoked by gpt2_model_init_from_ddr).
 * ========================================================================= */
static inline void gpt2_model_init_qparams(gpt2_model_t *m)
{
    double pscale = (double)(1u << GPT2_EMBED_PFRAC);
    m->rq_embed_tok = gpt2_quantize_multiplier((double)m->scale_wte / (double)m->scale_act * pscale);
    m->rq_embed_pos = gpt2_quantize_multiplier((double)m->scale_wpe / (double)m->scale_act * pscale);
    m->rq_ln_f      = gpt2_quantize_multiplier(
        1.0 / ((double)(1u << GPT2_LN_FRAC) * (double)m->scale_act));

    /* Resolve each layer's input-scale chain (embedding scale -> layer scales)
     * and (re)compute the per-layer integer params. Critical: rq_res1_a depends
     * on scale_input, which is a RUNTIME value not known when
     * gpt2_model_init_from_ddr first called gpt2_layer_init_qparams (scale_input
     * was 0 -> a zeroed residual). For a given layer scale_input is constant
     * across the run, so bake it here. */
    {
        int   l;
        float prev = m->scale_act;   /* embedding output scale feeds layer 0 */
        for (l = 0; l < m->n_layers; l++) {
            m->layers[l].scale_input = prev;
            gpt2_layer_init_qparams(&m->layers[l]);
            prev = m->layers[l].scale_act;
        }
    }
}

/* =========================================================================
 * Internal scratch buffers — file-scope statics, one copy per binary.
 *
 * x0      current hidden state after embed / after each layer
 * x1      temporary output from gpt2_layer_forward / final LN
 * logits  raw INT32 LM-head accumulator output [vocab_size]
 * ========================================================================= */
static int8_t  gpt2_inf__x0    [GPT2_INF_MAX_D_MODEL];
static int8_t  gpt2_inf__x1    [GPT2_INF_MAX_D_MODEL];
/* gpt2_inf__logits is ~200 KB at full vocab — too large for the 256 KB
 * chisel DTCM in v72+. On the FPGA target, place it in NPU SRAM at
 * 0x20000000 (1 MB available). In cosim / DTCM-bound tests, keep the
 * normal static array placement. */
#ifdef GPT2_INF_LOGITS_AT_SRAM
static int32_t *const gpt2_inf__logits =
    (int32_t *)(uintptr_t)GPT2_INF_LOGITS_AT_SRAM;
#else
static int32_t gpt2_inf__logits[GPT2_INF_MAX_VOCAB];
#endif

static inline uint32_t gpt2_perf_calc_macs(const gpt2_model_t *m) {
    int D   = m->d_model;
    int DFF = m->layers[0].d_ff;
    uint32_t per_layer = (uint32_t)(4*D*D + 2*D*DFF);
    uint32_t lm        = (uint32_t)(D * m->vocab_size);
    return (uint32_t)m->n_layers * per_layer + lm;
}

/* =========================================================================
 * gpt2_inf__lm_head_argmax — F1: streaming LM head + greedy argmax.
 *
 * Computes the LM-head logits in vocab chunks of `chunk_cols` columns into the
 * caller's `scratch` buffer (>= chunk_cols int32) and tracks the running max, so
 * the full [vocab_size] INT32 logit vector is NEVER materialized. This drops the
 * ~196 KiB logits buffer to chunk_cols*4 bytes (2 KiB), freeing the on-chip SRAM
 * the 44-token KV cache needs.
 *
 * Correctness: argmax over the raw INT32 accumulators is scale-invariant (the
 * LM head uses a single per-tensor weight scale), so no requantization is needed
 * — this returns exactly the same token as the full-buffer argmax in
 * gpt2_inference_forward(). The argmax is taken over the REAL vocabulary only
 * (zero-padded LM-head rows give logit 0 and would otherwise win over all the
 * negative real logits).
 *
 * Weight slicing: tiled weights are N-tile-major (fc_layer_t.ddr_base +
 * (tj*(K/32)+tk)*1024), so columns [n0, n0+cols) are a contiguous ddr_base
 * offset — each chunk is a plain sub-layer view passed to systolic_wl_fc().
 *
 * @param lm_head     LM-head fc_layer_t (tiled weights, K=d_model, N=vocab).
 * @param x           Input activation [d_model] INT8 (post final-LN).
 * @param V           vocab_size (padded, multiple of SYSTOLIC_N).
 * @param real_vocab  Valid token count for argmax (<= V; <=0 => V).
 * @param scratch     Reusable INT32 buffer, >= chunk_cols entries, DMA-reachable.
 * @param chunk_cols  Vocab columns per call; multiple of SYSTOLIC_N (32).
 * @return            Greedy next-token id in [0, real_vocab).
 * ========================================================================= */
static inline int gpt2_inf__lm_head_argmax(
    const fc_layer_t *lm_head, const int8_t *x, int V, int real_vocab,
    int32_t *scratch, int chunk_cols)
{
    int RV = (real_vocab > 0 && real_vocab <= V) ? real_vocab : V;
    int D  = lm_head->K;
    int best_tok = 0;
    int32_t best = (int32_t)0x80000000;   /* INT32_MIN */
    int n0;
    for (n0 = 0; n0 < RV; n0 += chunk_cols) {
        int cols = V - n0;                              /* V is a mult of 32 */
        if (cols > chunk_cols) cols = chunk_cols;
        fc_layer_t sub = *lm_head;
        sub.ddr_base = lm_head->ddr_base +
            (uint32_t)(n0 / SYSTOLIC_N) * (uint32_t)(D / SYSTOLIC_N) * (uint32_t)(SYSTOLIC_N * SYSTOLIC_N);
        sub.N = cols;
        int j;
        for (j = 0; j < cols; j++) scratch[j] = 0;
        systolic_wl_fc(&sub, x, scratch, 1, D, cols);
        int jmax = cols;
        if (n0 + jmax > RV) jmax = RV - n0;             /* clamp to real vocab */
        for (j = 0; j < jmax; j++) {
            if (scratch[j] > best) { best = scratch[j]; best_tok = n0 + j; }
        }
    }
    return best_tok;
}

/* =========================================================================
 * gpt2_inference_forward — single-token forward pass
 *
 * @param m          Fully populated gpt2_model_t descriptor.
 * @param token_id   Input token index in [0, vocab_size).
 * @param logits_out If non-NULL, filled with raw INT32 LM-head accumulators
 *                   [vocab_size].  Caller must provide vocab_size × 4 bytes.
 *
 * @return  Greedy next-token ID (argmax over logits_out), or -1 on error.
 *          Error conditions:
 *            token_id out of [0, vocab_size)
 *            d_model or vocab_size not a multiple of SYSTOLIC_N
 *            n_layers out of [1, GPT2_INF_MAX_LAYERS]
 *            any gpt2_layer_forward() call returns non-zero
 * ========================================================================= */
static inline int gpt2_inference_forward(
    const gpt2_model_t *m,
    int                 token_id,
    int32_t            *logits_out)
{
    int i, l;
    int D = m->d_model;
    int V = m->vocab_size;

    /* ---- Input validation -------------------------------------------- */
    if (token_id < 0 || token_id >= V)                          return -1;
    if ((D % SYSTOLIC_N) != 0 || (V % SYSTOLIC_N) != 0)        return -1;
    if (m->n_layers <= 0 || m->n_layers > GPT2_INF_MAX_LAYERS) return -1;
    if (D > GPT2_INF_MAX_D_MODEL || V > GPT2_INF_MAX_VOCAB)    return -1;

    /* ---- Steps 1-2: Token + position embedding (pos=0) --------------- */
    gpt2_inf__embed(m, token_id, 0, gpt2_inf__x0);

    /* ---- Step 3: Transformer layers ---------------------------------- */
    /* scale_input is set to the previous layer's output scale; updated   */
    /* after each layer from layer.scale_act (calibrated per-layer).      */
    /* NOTE: plain scalar byte copy — avoids newlib memcpy emitting RVV   */
    /* vle8.v/vse8.v which fault when the vector unit is not initialised. */
    float cur_scale = m->scale_act;  /* embedding output scale; updated each layer */
    for (l = 0; l < m->n_layers; l++) {
        m->layers[l].scale_input = cur_scale;
        if (gpt2_layer_forward(&m->layers[l],
                               gpt2_inf__x0, gpt2_inf__x1, 1) != 0)
            return -1;
        for (i = 0; i < D; i++) gpt2_inf__x0[i] = gpt2_inf__x1[i];
        cur_scale = m->layers[l].scale_act;  /* output scale of this layer */
    }

    /* ---- Step 4: Final LayerNorm ------------------------------------- */
    GPT2_LAYERNORM(gpt2_inf__x0, gpt2_inf__x1, 1, D,
                   m->ln_f_gamma, m->ln_f_beta,
                   cur_scale, m->scale_act, m->rq_ln_f);

    /* ---- Step 5: LM head [1, D] × [D, V] → logits[V] --------------- */
    /* Uses systolic_wl_fc() exactly as gpt2_layer_forward() does for     */
    /* each of its four FC projections.                                    */
    for (i = 0; i < V; i++) gpt2_inf__logits[i] = 0;
    systolic_wl_fc(&m->lm_head, gpt2_inf__x1, gpt2_inf__logits, 1, D, V);

    /* ---- Deliver logits to caller ------------------------------------ */
    /* Scalar word copy — same rationale as above (avoid RVV memcpy).    */
    if (logits_out) {
        for (i = 0; i < V; i++) logits_out[i] = gpt2_inf__logits[i];
    }

    /* ---- Step 6: Greedy argmax (over REAL vocab, excluding padding) --- */
    int RV = m->real_vocab_size;
    if (RV <= 0 || RV > V) RV = V;
    int     next_token = 0;
    int32_t best       = gpt2_inf__logits[0];
    for (i = 1; i < RV; i++) {
        if (gpt2_inf__logits[i] > best) {
            best       = gpt2_inf__logits[i];
            next_token = i;
        }
    }
    return next_token;
}

/* =========================================================================
 * gpt2_inference_generate — multi-token autoregressive generation with KV cache.
 *
 * Performs token-by-token generation in two phases:
 *
 *   Prefill:  process each prompt token through N layers with KV cache.
 *             Logits are discarded; only K/V vectors accumulate in cache.
 *   Generate: for n_new steps, embed the previous token (or last prompt token
 *             on step 0), run N layers, apply final LN + LM head, argmax.
 *
 * Cache must be pre-initialised (kv_cache_init) and is reset at entry.
 * All weight pointers in m must be pre-tiled (wl_pack_tiled called by caller).
 *
 * @param m              Fully populated gpt2_model_t (same as gpt2_inference_forward).
 * @param cache          Pre-initialised kv_cache_t; reset at entry.
 * @param prompt_tokens  Input token IDs [prompt_len], each in [0, vocab_size).
 * @param prompt_len     Number of prompt tokens, in [1, cache->max_seq].
 * @param out_tokens     Output buffer for n_new generated token IDs.
 * @param n_new          Number of tokens to generate (> 0).
 *
 * @return  n_new on success, -1 on any error.
 *          Error conditions:
 *            m or cache or prompt_tokens or out_tokens == NULL
 *            prompt_len <= 0 or > cache->max_seq
 *            n_new <= 0
 *            prompt_len + n_new > cache->max_seq (cache overflow)
 *            any prompt_tokens[i] out of [0, vocab_size)
 *            any gpt2_layer_forward_kv() returns non-zero
 * ========================================================================= */
#ifdef GPT2_DYNAMIC_ACT_SCALE
/* Phase E: token+pos embedding with a per-token DYNAMIC output scale (returned).
 * Uses gpt2__dyn_scratch (defined in gpt2_layer.h, fully included above). */
static inline float gpt2_inf__embed_dyn(const gpt2_model_t *m, int tok, int pos,
                                        int8_t *out) {
    int D = m->d_model, j; float maxabs = 0.0f;
    const int8_t *tok_row = m->wte + (int32_t)tok * D;
    for (j = 0; j < D; j++) {
        float vf = (float)tok_row[j] * m->scale_wte
                 + (float)m->wpe[pos * D + j] * m->scale_wpe;
        gpt2__dyn_scratch[j] = vf;
        float a = vf < 0.0f ? -vf : vf;
        if (a > maxabs) maxabs = a;
    }
    float s = maxabs / 127.0f; if (!(s > 0.0f)) s = 1.0f;
    float inv = 1.0f / s;
    for (j = 0; j < D; j++) {
        float v = gpt2__dyn_scratch[j] * inv;
        int32_t q = (int32_t)(v >= 0.0f ? v + 0.5f : v - 0.5f);
        if (q >  127) q =  127;
        if (q < -128) q = -128;
        out[j] = (int8_t)q;
    }
    return s;
}
#endif

static inline int gpt2_inference_generate(
    const gpt2_model_t *m,
    kv_cache_t         *cache,
    const int          *prompt_tokens,
    int                 prompt_len,
    int                *out_tokens,
    int                 n_new)
{
    int i, l;
    int D = m->d_model;
    int V = m->vocab_size;

    /* ---- Input validation -------------------------------------------- */
    if (!m || !cache || !prompt_tokens || !out_tokens) return -1;
    if (prompt_len <= 0 || prompt_len > cache->max_seq) return -1;
    if (n_new <= 0)                                      return -1;
    if (prompt_len + n_new > cache->max_seq)             return -1;
    if ((D % SYSTOLIC_N) != 0 || (V % SYSTOLIC_N) != 0) return -1;
    if (m->n_layers <= 0 || m->n_layers > GPT2_INF_MAX_LAYERS) return -1;
    if (D > GPT2_INF_MAX_D_MODEL || V > GPT2_INF_MAX_VOCAB)    return -1;

    /* Validate all prompt tokens up front */
    for (i = 0; i < prompt_len; i++) {
        if (prompt_tokens[i] < 0 || prompt_tokens[i] >= V) return -1;
    }

    /* ---- Reset cache -------------------------------------------------- */
    kv_cache_reset(cache);

    /* ---- Prefill phase ------------------------------------------------ */
    /* Process prompt tokens 0..prompt_len-2 (KV cache only; logits discarded).
     * The LAST prompt token is processed by the first generation step below at
     * its correct position (prompt_len-1) — processing it here too would put it
     * in the KV cache TWICE (the model would see the prompt's last token
     * duplicated) and shift every prediction. For prompt_len==1 this loop is
     * empty and the first gen step processes the sole prompt token at pos 0,
     * matching the single-token gpt2_inference_forward (which gave token 11). */
#if defined(GPT2_BATCH_PREFILL) && !defined(GPT2_DYNAMIC_ACT_SCALE)
    /* Batched prefill: process prompt tokens 0..prompt_len-2 in chunks of
     * GPT2_BATCH_MC through gpt2_layer_forward_kv_batched (M=mc matmuls).
     * Numerically identical to the token-serial path (#else) — same scales, same
     * causal KV append order — but amortizes the weight/ifmap DMA over mc rows.
     * The mc hidden-state buffers reuse the idle logits SRAM (free in prefill). */
#  ifndef GPT2_BATCH_MC
#    define GPT2_BATCH_MC 4
#  endif
    {
        int8_t *bx0 = (int8_t *)(uintptr_t)(GPT2_BATCH_SRAM + 0x2A000u);
        int8_t *bx1 = (int8_t *)(uintptr_t)(GPT2_BATCH_SRAM + 0x2C000u);
        int cs;
        for (cs = 0; cs < prompt_len - 1; cs += GPT2_BATCH_MC) {
            int mc = (prompt_len - 1) - cs, mm;
            if (mc > GPT2_BATCH_MC) mc = GPT2_BATCH_MC;
            for (mm = 0; mm < mc; mm++)
                gpt2_inf__embed(m, prompt_tokens[cs + mm], cs + mm, bx0 + mm * D);
            {
                float   cur_scale = m->scale_act;
                int8_t *bin = bx0, *bout = bx1, *bt;
                for (l = 0; l < m->n_layers; l++) {
                    m->layers[l].scale_input = cur_scale;
                    if (gpt2_layer_forward_kv_batched(&m->layers[l], cache, l,
                                                      bin, bout, mc) != 0)
                        return -1;
                    bt = bin; bin = bout; bout = bt;
                    cur_scale = m->layers[l].scale_act;
                }
            }
            /* Logits discarded during prefill (KV cache is now populated). */
        }
    }
#else
    for (i = 0; i < prompt_len - 1; i++) {
        int j;
#ifdef GPT2_DYNAMIC_ACT_SCALE
        float cur_scale = gpt2_inf__embed_dyn(m, prompt_tokens[i], i, gpt2_inf__x0);
        for (l = 0; l < m->n_layers; l++) {
            GPT2_GEN_MARK(0x6E020000u | ((uint32_t)i << 8) | (uint32_t)l);
            if (gpt2_layer_forward_kv_dyn(&m->layers[l], cache, l,
                                          gpt2_inf__x0, gpt2_inf__x1,
                                          cur_scale, &cur_scale) != 0)
                return -1;
            for (j = 0; j < D; j++) gpt2_inf__x0[j] = gpt2_inf__x1[j];
        }
#else
        gpt2_inf__embed(m, prompt_tokens[i], i, gpt2_inf__x0);
        /* Per-layer calibrated activation scales (mirror gpt2_inference_forward):
         * track cur_scale across layers instead of a flat m->scale_act, else the
         * residual stream saturates in the middle layers. */
        {
            float cur_scale = m->scale_act;
            for (l = 0; l < m->n_layers; l++) {
                GPT2_GEN_MARK(0x6E020000u | ((uint32_t)i << 8) | (uint32_t)l); /* prefill tok i, layer l */
                m->layers[l].scale_input = cur_scale;
                if (gpt2_layer_forward_kv(&m->layers[l], cache, l,
                                          gpt2_inf__x0, gpt2_inf__x1) != 0)
                    return -1;
                for (j = 0; j < D; j++) gpt2_inf__x0[j] = gpt2_inf__x1[j];
                cur_scale = m->layers[l].scale_act;
            }
        }
#endif
        /* Logits discarded during prefill */
    }
#endif

    /* ---- Generation phase --------------------------------------------- */
    /* Prefill processed tokens 0..prompt_len-2 (cache has prompt_len-1 entries).
     * Step i: tok = (i==0) ? prompt_tokens[prompt_len-1] : out_tokens[i-1]
     *         pos = (prompt_len-1) + i   (the last prompt token sits at its true
     *         position prompt_len-1; the first generated token follows at prompt_len). */
    for (i = 0; i < n_new; i++) {
        int tok = (i == 0) ? prompt_tokens[prompt_len - 1] : out_tokens[i - 1];
        int pos = (prompt_len - 1) + i;   /* position for positional embedding */
        int j;
        float cur_scale;

#ifdef GPT2_DYNAMIC_ACT_SCALE
        cur_scale = gpt2_inf__embed_dyn(m, tok, pos, gpt2_inf__x0);
        for (l = 0; l < m->n_layers; l++) {
            GPT2_GEN_MARK(0x6E040000u | ((uint32_t)i << 8) | (uint32_t)l);
            if (gpt2_layer_forward_kv_dyn(&m->layers[l], cache, l,
                                          gpt2_inf__x0, gpt2_inf__x1,
                                          cur_scale, &cur_scale) != 0)
                return -1;
            for (j = 0; j < D; j++) gpt2_inf__x0[j] = gpt2_inf__x1[j];
        }
        GPT2_GEN_MARK(0x6E050000u | ((uint32_t)i << 8));
        /* Final LayerNorm with dynamic input scale (LM-head argmax is scale-invariant) */
        (void)gpt2__layer_norm_dyn(gpt2_inf__x0, gpt2_inf__x1, D,
                                   m->ln_f_gamma, m->ln_f_beta, cur_scale);
#else
        gpt2_inf__embed(m, tok, pos, gpt2_inf__x0);

        cur_scale = m->scale_act;
        for (l = 0; l < m->n_layers; l++) {
            GPT2_GEN_MARK(0x6E040000u | ((uint32_t)i << 8) | (uint32_t)l); /* gen step i, layer l */
            m->layers[l].scale_input = cur_scale;
            if (gpt2_layer_forward_kv(&m->layers[l], cache, l,
                                      gpt2_inf__x0, gpt2_inf__x1) != 0)
                return -1;
            for (j = 0; j < D; j++) gpt2_inf__x0[j] = gpt2_inf__x1[j];
            cur_scale = m->layers[l].scale_act;
        }

        /* Final LayerNorm (s_in = last layer output scale) */
        GPT2_GEN_MARK(0x6E050000u | ((uint32_t)i << 8));  /* gen step i: final LN + LM head */
        GPT2_LAYERNORM(gpt2_inf__x0, gpt2_inf__x1, 1, D,
                       m->ln_f_gamma, m->ln_f_beta,
                       cur_scale, m->scale_act, m->rq_ln_f);
#endif

#ifndef GPT2_INF_NO_STREAM_LMHEAD
        /* F1: streaming LM head [1,D]×[D,V] + greedy argmax over the real vocab.
         * Never materializes the full [V] logit vector — computes it in
         * GPT2_LM_CHUNK_COLS-wide chunks into the logits scratch (its first
         * GPT2_LM_CHUNK_COLS entries), freeing ~196 KiB so the 44-token KV cache
         * fits in the 1 MiB SRAM. argmax over raw INT32 is scale-invariant. */
        out_tokens[i] = gpt2_inf__lm_head_argmax(&m->lm_head, gpt2_inf__x1, V,
                                                 m->real_vocab_size,
                                                 gpt2_inf__logits,
                                                 GPT2_LM_CHUNK_COLS);
#else
        /* Full-buffer LM head (GPT2_INF_NO_STREAM_LMHEAD): the v94-proven path.
         * Needs vocab_size*4 of contiguous SRAM at GPT2_INF_LOGITS_AT_SRAM — use
         * only when it fits (small KV). Single systolic_wl_fc over the full vocab. */
#if !defined(WL_AUTO_SEQUENCE) && !defined(WL_ARRAY_ACCUMULATE)
        /* Legacy accumulate path only: systolic_wl_fc does output[...] += , so the
         * buffer must start zeroed. With R3 (array-accumulate) or R4 (auto-sequence)
         * the drainer ASSIGNS every N-tile and the matmul writes all V entries
         * (V=50272=1571x32, no partial tile), so this full-vocab uncached-SRAM
         * zero-fill is pure dead work each token. Skip it. */
        for (j = 0; j < V; j++) gpt2_inf__logits[j] = 0;
#endif
        systolic_wl_fc(&m->lm_head, gpt2_inf__x1, gpt2_inf__logits, 1, D, V);
        {
            int RV = m->real_vocab_size; if (RV <= 0 || RV > V) RV = V;
            int bt = 0; int32_t bv = gpt2_inf__logits[0];
            for (j = 1; j < RV; j++)
                if (gpt2_inf__logits[j] > bv) { bv = gpt2_inf__logits[j]; bt = j; }
            out_tokens[i] = bt;
        }
#endif
        GPT2_GEN_MARK(0x6E060000u | ((uint32_t)i << 8));  /* gen step i: LM head done */
    }

    return n_new;
}

static inline int gpt2_inference_forward_perf(
    const gpt2_model_t     *m,
    int                     token_id,
    int32_t                *logits_out,
    gpt2_perf_counters_t   *perf)
{
    int i, l;
    int D = m->d_model;
    int V = m->vocab_size;
    uint64_t t0, t1, t2;

    t0 = rdcycle64();

    /* ---- Input validation -------------------------------------------- */
    if (token_id < 0 || token_id >= V)                          return -1;
    if ((D % SYSTOLIC_N) != 0 || (V % SYSTOLIC_N) != 0)        return -1;
    if (m->n_layers <= 0 || m->n_layers > GPT2_INF_MAX_LAYERS) return -1;
    if (D > GPT2_INF_MAX_D_MODEL || V > GPT2_INF_MAX_VOCAB)    return -1;

    /* ---- Step 1: Token embedding lookup ------------------------------ */
    /* Row `token_id` of wte: shape [1, d_model] INT8                    */
    int8_t *cur = gpt2_inf__x0;
    int8_t *nxt = gpt2_inf__x1;
    (void)i;
    t1 = rdcycle64();
    gpt2_inf__embed(m, token_id, 0, cur);
    t2 = rdcycle64();

    if (perf) perf->embed_cycles = t2 - t1;

    /* ---- Step 3: Transformer layers (pointer swap, zero copy) -------- */
    float cur_scale = m->scale_act;  /* embedding output scale; updated each layer */
    t1 = rdcycle64();
    for (l = 0; l < m->n_layers; l++) {
        m->layers[l].scale_input = cur_scale;
        if (gpt2_layer_forward(&m->layers[l], cur, nxt, 1) != 0)
            return -1;
        int8_t *tmp = cur; cur = nxt; nxt = tmp;
        cur_scale = m->layers[l].scale_act;  /* output scale of this layer */
    }
    t2 = rdcycle64();

    if (perf) perf->layer_cycles = t2 - t1;

    /* ---- Step 4: Final LayerNorm (reads `cur`, writes `nxt`) --------- */
    t1 = rdcycle64();
    GPT2_LAYERNORM(cur, nxt, 1, D,
                   m->ln_f_gamma, m->ln_f_beta,
                   cur_scale, m->scale_act, m->rq_ln_f);
    t2 = rdcycle64();

    if (perf) perf->final_ln_cycles = t2 - t1;

    /* ---- Step 5 & 6: LM head [1, D] x [D, V] + greedy argmax --------- */
    int next_token;
    uint64_t argmax_cycles = 0;
#ifdef LPU_FSA
    if (!logits_out) {
        /* Fused LM head + argmax with Ping-Pong Store C (0x20080000 / 0x20080400):
         * hides ~370 cyc logit readback + argmax inside the FSA wait window. */
        t1 = rdcycle64();
        next_token = fsa_wl_fc_argmax(&m->lm_head, nxt, D, V, m->real_vocab_size);
        t2 = rdcycle64();
        if (perf) perf->lm_head_cycles = t2 - t1;
        argmax_cycles = 0;
    } else
#endif
    {
        t1 = rdcycle64();
#if !defined(WL_AUTO_SEQUENCE) && !defined(WL_ARRAY_ACCUMULATE)
        for (i = 0; i < V; i++) gpt2_inf__logits[i] = 0;
#endif
        systolic_wl_fc(&m->lm_head, nxt, gpt2_inf__logits, 1, D, V);
        t2 = rdcycle64();

        if (perf) perf->lm_head_cycles = t2 - t1;

        /* ---- Deliver logits to caller -------------------------------- */
        /* Scalar word copy — avoid newlib memcpy emitting RVV.          */
        if (logits_out) {
            for (i = 0; i < V; i++) logits_out[i] = gpt2_inf__logits[i];
        }

        /* ---- Greedy argmax (over REAL vocab, excluding padding) ------ */
        t1 = rdcycle64();
        int RV = m->real_vocab_size;
        if (RV <= 0 || RV > V) RV = V;
        next_token = 0;
        int32_t best = gpt2_inf__logits[0];
        for (i = 1; i < RV; i++) {
            if (gpt2_inf__logits[i] > best) {
                best       = gpt2_inf__logits[i];
                next_token = i;
            }
        }
        t2 = rdcycle64();
        argmax_cycles = t2 - t1;
    }

    if (perf) {
        uint32_t total_macs = gpt2_perf_calc_macs(m);
        uint64_t total_cycles = t2 - t0;
        perf->argmax_cycles = argmax_cycles;
        perf->total_cycles = total_cycles;
        perf->total_macs = total_macs;
        perf->macs_per_cycle = total_cycles ? ((float)total_macs / (float)total_cycles) : 0.0f;
        perf->tops = total_cycles ? ((2.0f * (float)total_macs * 800e6f)
                                     / ((float)total_cycles * 1.0e12f)) : 0.0f;
    }

    return next_token;
}
