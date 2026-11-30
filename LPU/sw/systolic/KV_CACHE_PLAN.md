# KV Cache — Development Plan (canonical spec)

> **Audience:** a fresh Agent View session picking up KV cache work cold.
> **Scope:** scalar-only first cut, `seq_len > 1` via incremental cache; no
> systolic for attention K^T·Q / PV in this iteration.
> **Branch:** `worktree-kv-cache-dev` (worktree at
> `.claude/worktrees/kv-cache-dev`); rebased onto `main@660b96c` (v77 H3 base).
> **Roadmap item:** L3 in CLAUDE.md ("KV-cache for autoregressive generation").

---

## 1. Why this exists

`gpt2_layer_forward()` and `gpt2_inference_forward()` currently accept
`seq_len == 1` only — attention is trivial because softmax of a length-1
vector is 1.0, so attention output is just `V` (see
`sw/systolic/gpt2_layer.h:283-287, 314-316`).

For autoregressive generation we need:

1. Per-layer storage for **K** and **V** of all previously generated tokens.
2. An attention path that does real `softmax(Q·K^T / √d_h) · V` over the
   cache, **only for the newest token's Q**.
3. An outer generation loop in `gpt2_inference.h` (or a sibling) that:
   - For prompt prefill: runs token 0 with empty cache, appends K0/V0.
   - For each subsequent step: runs one token, reads cache, appends new K/V.

The "only for the newest Q" property is what makes incremental KV cache cheap:
attention compute per step is **O(d_model · cache_len)** instead of
**O(d_model · seq²)** for full re-attention.

## 2. What "done" looks like (success criteria)

Numbered checkpoints. Each can be verified by a single passing cosim binary.

- [ ] **C1 — cache_init / cache_append correctness.** Unit-level: appending N
      vectors and reading them back returns identical bytes.
- [ ] **C2 — attention against cache matches a scalar reference.** Stand-alone
      attention kernel given `Q[1×d_h]`, `K_cache[len×d_h]`, `V_cache[len×d_h]`
      produces `out[1×d_h]` within ±2 INT8 of a pure-float scalar reference
      for `len ∈ {1, 2, 8, 32}` and `n_head ∈ {1, 2, 4}`.
- [ ] **C3 — single-layer multi-token forward matches scalar layer ref.**
      `gpt2_layer_forward_kv()` called 4 times in sequence with a fresh cache
      reproduces a scalar reference's `[4 × d_model]` output within ±4.
- [ ] **C4 — multi-layer multi-token matches scalar inference ref.**
      `gpt2_inference_generate(model, prompt_tokens, n_new)` matches a scalar
      reference within ±4 per logit position, and argmax matches exactly for
      patterned weights.
- [ ] **C5 — H1-compatible FPGA target builds.** A `*_fpga` variant of the
      inference test compiles (building suffices in this iteration — flashing
      depends on H3 progress).

C1–C4 are cosim tests against real RTL (`cosim_gpt2_sim`). They are the gates
for merging.

## 3. Non-goals (explicitly out of scope)

- Using the systolic array for `Q·K^T` or `softmax_out · V`. (These are
  `[1×d_h]·[d_h×len]` and `[1×len]·[len×d_h]` — not aligned to the 32×32 tile;
  defer to a follow-up after L3 lands.)
- Cache eviction / sliding-window attention.
- Cache placed in DDR4 (use DTCM in cosim; FPGA placement is a separate
  decision and is part of L5, not L3).
- KV cache quantisation drift study (use INT8 with `scale_act`, accept the
  rounding error; bench against scalar in fp32).
- Multi-batch (batch_size stays 1).
- Speculative decoding, beam search, top-k, top-p — only greedy argmax.

## 4. File map

New files (created by scaffolding step, filled in by Agent View):

| Path | Role |
|------|------|
| `sw/systolic/gpt2_kvcache.h` | Header-only: `kv_cache_t`, `kv_cache_init()`, `kv_cache_append()`, `gpt2__attention_kv()` |
| `sw/systolic/gpt2_kvcache_test.c` | Cosim test binary: C1, C2, C3 |
| `sw/systolic/gpt2_kvcache_inference_test.c` | Cosim test binary: C4 (multi-layer, multi-token) |

Modified files:

| Path | Change |
|------|--------|
| `sw/systolic/gpt2_layer.h` | **Add** `gpt2_layer_forward_kv()` next to existing `gpt2_layer_forward()`. **Do not** modify the existing function — keep seq_len=1 fast path intact. |
| `sw/systolic/gpt2_inference.h` | **Add** `gpt2_inference_generate()` next to existing `gpt2_inference_forward()`. Same rule: do not change the existing function. Note: `GPT2_INF_LOGITS_AT_SRAM` macro added in v75 (b9f0bca) for FPGA logits placement — leave that alone. |
| `sw/systolic/BUILD` | Add `gpt2_kvcache` cc_library and two `lpu_v2_binary` test targets. |

Surgical-changes rule (CLAUDE.md §3): touch only these files. No drive-by
refactors of existing layer/inference code.

## 5. Data structures

### 5.1 `kv_cache_t`

```c
/* sw/systolic/gpt2_kvcache.h */

#ifndef KV_CACHE_MAX_LAYERS
#  define KV_CACHE_MAX_LAYERS  12
#endif
#ifndef KV_CACHE_MAX_SEQ
#  define KV_CACHE_MAX_SEQ     64
#endif
#ifndef KV_CACHE_MAX_D_MODEL
#  define KV_CACHE_MAX_D_MODEL 128   /* tiny default; override for production */
#endif

typedef struct {
    int     n_layers;        /* active layer count                          */
    int     d_model;         /* must match gpt2_layer_t.d_model             */
    int     n_head;          /* must match gpt2_layer_t.n_head              */
    int     max_seq;         /* allocated capacity                          */
    int     cur_len;         /* number of valid tokens currently in cache   */

    /* Storage: K[layer][token][d_model], V[layer][token][d_model] INT8.
     * Logical view per layer: [max_seq × d_model] row-major.
     * Per-head slice: K_cache + h*d_h, stride = d_model bytes.            */
    int8_t (*k)[KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];
    int8_t (*v)[KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL];

    float   scale_kv;        /* common scale for K and V entries           */
} kv_cache_t;
```

**Storage decision: caller-allocated arrays.**
The header does **not** declare static storage — the cosim binary declares
`static int8_t k_storage[N_LAYERS][MAX_SEQ][D_MODEL]` and passes pointers via
`kv_cache_init()`. Rationale: each test wants different dims; static storage
inside the header forces every binary to pay max-dim DTCM cost.

### 5.2 New function signatures

```c
/* sw/systolic/gpt2_kvcache.h */

int  kv_cache_init   (kv_cache_t *c,
                      int8_t k_storage[][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL],
                      int8_t v_storage[][KV_CACHE_MAX_SEQ][KV_CACHE_MAX_D_MODEL],
                      int n_layers, int d_model, int n_head,
                      int max_seq, float scale_kv);

int  kv_cache_append (kv_cache_t *c, int layer,
                      const int8_t *k_new, const int8_t *v_new);

void kv_cache_reset  (kv_cache_t *c);

/* Scalar attention: out = softmax(Q·K^T / √d_h) · V over cache[layer][0..cur_len-1].
 * Q is the just-computed [1 × d_model] vector for the current token.       */
void gpt2__attention_kv(const kv_cache_t *c, int layer,
                        const int8_t *q_in, int8_t *out,
                        float s_q, float s_out);
```

```c
/* sw/systolic/gpt2_layer.h — NEW function, do not modify existing one */

int  gpt2_layer_forward_kv(const gpt2_layer_t *layer,
                           kv_cache_t         *cache,
                           int                 layer_idx,
                           const int8_t       *input,
                           int8_t             *output);
/* seq_len is implicit (1 per call); cache->cur_len grows by 1 on success. */
```

```c
/* sw/systolic/gpt2_inference.h — NEW function */

int gpt2_inference_generate(const gpt2_model_t *m,
                            kv_cache_t         *cache,
                            const int          *prompt_tokens,
                            int                 prompt_len,
                            int                *out_tokens,
                            int                 n_new);
/* Returns number of tokens generated (n_new on success), -1 on error.
 * Prompt is prefilled token-by-token (no parallel prefill in this iteration).
 * out_tokens receives the n_new newly generated token IDs. */
```

## 6. Implementation phases

Each phase has a RED→GREEN gate. Do not advance until the prior gate passes.

### Phase 1 — Cache primitives (C1)

Write `kv_cache_init`, `kv_cache_append`, `kv_cache_reset`. Pure data
movement, no math. Test in `gpt2_kvcache_test.c`:

```
test_cache_init        — fields set, cur_len=0
test_cache_append_one  — append [1,2,3,...]; readback matches
test_cache_append_full — append max_seq vectors; cur_len=max_seq; further
                         append returns -1 (no overflow)
test_cache_reset       — cur_len resets to 0; storage may be dirty (don't check)
```

### Phase 2 — Scalar attention kernel (C2)

Implement `gpt2__attention_kv` in `gpt2_kvcache.h`. Algorithm:

```
For each head h in [0, n_head):
  d_h = d_model / n_head
  q_h  = q_in[h*d_h : (h+1)*d_h]                  (INT8, scale s_q)
  Compute scores[len] for j in [0, cur_len):
    K_j_h = c->k[layer][j][h*d_h : (h+1)*d_h]
    s_j   = (Σ_i  q_h[i] * K_j_h[i]) * s_q * c->scale_kv  / sqrt(d_h)   (float)
  softmax(scores) → probs[len]                    (float)
  For i in [0, d_h):
    acc = Σ_j  probs[j] * V_j_h[i] * c->scale_kv  (float)
    out[h*d_h + i] = quantise(acc, s_out)
```

Notes:
- `√d_h` is a compile-time-known constant per descriptor; compute once.
- softmax must subtract `max(scores)` before `expf` for numerical stability.
- INT8 quantise: clamp(round(acc / s_out), -128, 127).

Tests in `gpt2_kvcache_test.c`:

```
test_attn_len1            — softmax([·])=1.0; out ≈ V * s_kv/s_out
test_attn_len_uniform_k   — all K identical → uniform softmax → out = mean V
test_attn_vs_scalar_ref   — n_head ∈ {1,2,4}, len ∈ {2,8,32};
                            ±2 INT8 of fp32 reference
```

### Phase 3 — Layer with KV path (C3)

`gpt2_layer_forward_kv()` is the seq_len=1 version of `gpt2_layer_forward()`
with two changes (lines 304-323 of `gpt2_layer.h` are the relevant section):

1. After Step 2 (QKV projection + requant), split `qkv_i8` into Q/K/V slices:
   - `q = qkv_i8 + 0*D`
   - `k = qkv_i8 + 1*D`
   - `v = qkv_i8 + 2*D`
2. **Replace** Steps 4–6 (the "attention seq=1 trivial" block) with:
   ```c
   if (kv_cache_append(cache, layer_idx, k, v) != 0) {
       memset(output, 0, D); return -1;
   }
   gpt2__attention_kv(cache, layer_idx, q, v_buf, s_act, s_act);
   ```

Everything else (LN, proj, residual, FFN) stays byte-for-byte identical.

Test: `gpt2_kvcache_test.c::test_layer_kv_4_tokens` — d_model=32, n_head=1,
d_ff=64, 4 sequential calls. Compare against a scalar reference layer
implementation (write it inline in the test file, ≤80 lines).

### Phase 4 — Inference loop (C4)

`gpt2_inference_generate()` body:

```
kv_cache_reset(cache)
for i in [0, prompt_len):
    x0 = embed(prompt_tokens[i]) + wpe[i]   (with re-quant to scale_act)
    for l in [0, n_layers):
        gpt2_layer_forward_kv(layers[l], cache, l, x0, x1)
        x0 ← x1
    # discard logits during prefill

for i in [0, n_new):
    pos = prompt_len + i - 1   # token to embed is the previous output
    tok = (i == 0) ? prompt_tokens[prompt_len-1] : out_tokens[i-1]
    x0 = embed(tok) + wpe[pos+1]
    for l in [0, n_layers):
        gpt2_layer_forward_kv(layers[l], cache, l, x0, x1)
        x0 ← x1
    # LN + LM head + argmax (copy from gpt2_inference_forward Steps 4-6)
    out_tokens[i] = argmax(logits)
```

Edge cases the test must cover:
- `prompt_len == 1, n_new == 1` (degenerate: cache=1 after prefill)
- `prompt_len == 1, n_new == 4` (clean autoregressive run)
- `prompt_len == 4, n_new == 4` (real prefill + generation)
- `prompt_len + n_new > max_seq` → returns -1 (clean overflow)

Test file: `gpt2_kvcache_inference_test.c`. Dimensions: d_model=32, n_head=1,
d_ff=64, vocab=64, n_layers=2, max_seq=8 — same shape as
`gpt2_inference_test.c`, plus the cache.

### Phase 5 — FPGA target (C5)

Add `gpt2_kvcache_inference_test_fpga` target in BUILD using `rom_boot_crt0`
and `rom_gloss` (pattern: see `gpt2_inference_hardware_rom` already in BUILD).
Confirm it builds; do not flash unless H1/H3 are unblocked.

## 7. Test invocation (cosim, the gates for C1–C4)

For every iteration:

```bash
# C1, C2, C3:
bazel build //sw/systolic:gpt2_kvcache_test
bazel build //tests/verilator_sim:cosim_gpt2_sim
SIM=bazel-bin/tests/verilator_sim/cosim_gpt2_sim
ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_kvcache_test.elf" \
            -not -path "*sandbox*" | head -1)
$SIM --binary $ELF

# C4:
bazel build //sw/systolic:gpt2_kvcache_inference_test
ELF=$(find /data/sonlm6/cache/bazel -name "gpt2_kvcache_inference_test.elf" \
            -not -path "*sandbox*" | head -1)
$SIM --binary $ELF
```

Note: `cosim_gpt2_sim` is the right sim because the layer-FC path runs through
real systolic RTL. Pure scalar attention works on `core_mini_highmem_axi_sim`
too but the layer mixes the two — stick with `cosim_gpt2_sim`.

## 8. Memory budget (for cosim BUILD targets)

For `gpt2_kvcache_test` (d_model=32, n_head=1, n_layers=1, max_seq=8):

| Item | Size |
|------|------|
| K storage (1 × 8 × 32) | 256 B |
| V storage (1 × 8 × 32) | 256 B |
| `gpt2_layer.h` scratch (static) | ~3 KB |
| Two weight matrix tiled copies | ~2 KB |
| Test code + printf | ~5 KB |
| Stack (4×FC inline) | 5 KB |

→ **`itcm_size_kbytes = 32`, `dtcm_size_kbytes = 64`, `stack_size_bytes = 8192`**

For `gpt2_kvcache_inference_test` (d_model=32, n_layers=2, max_seq=8, vocab=64):

| Item | Size |
|------|------|
| K + V storage (2 × 8 × 32 × 2) | 1 KB |
| Layer scratch (gpt2_layer.h) | ~3 KB |
| Embeddings + LM head + tiled weights | ~16 KB |
| Test + reference scalar inference code | ~8 KB |
| Stack | 16 KB |

→ **`itcm_size_kbytes = 64`, `dtcm_size_kbytes = 64`, `stack_size_bytes = 16384`**

## 9. Anti-patterns to avoid

1. **Do not modify `gpt2_layer_forward()` or `gpt2_inference_forward()`.**
   Existing tests (`gpt2_layer_test`, `gpt2_inference_test`) must remain
   green. Add sibling functions; don't refactor.
2. **Do not put cache storage inside the header.** Caller allocates; init
   takes pointers. Header-internal storage breaks the multi-test BUILD.
3. **Do not use `memcpy()` for inter-layer copies** — see
   `gpt2_inference.h:219` comment about RVV fault. Use scalar loops.
4. **Do not introduce `wl_pack_tiled` for K/V cache reads.** Attention is
   scalar; K/V stay row-major in cache.
5. **Do not add KV cache quantisation re-scaling per step.** Use `scale_act`
   throughout. Cache and activations share the same scale.
6. **Do not optimise softmax with INT8 tables yet.** Pure fp32, with max-shift
   stability. Optimisation is a follow-up.
7. **Do not introduce a CrossbarConfig change.** Cache lives in DTCM — no
   bus visibility needed.

## 10. Working-copy hygiene

This worktree is on branch `worktree-kv-cache-dev`, based on `main@660b96c`.
To exit cleanly when done:

```
ExitWorktree {"action": "keep"}     # if Agent View will resume the branch
ExitWorktree {"action": "remove"}   # if work is merged back to main
```

Commits should follow `feat:` for new code, `test:` for the cosim binaries.
Final merge plan: squash to a single `feat(sw/systolic): KV cache for
multi-token GPT-2 generation (L3)` commit before opening PR.

## 11. Open questions (defer or ask)

- **softmax in INT8 vs fp32:** plan says fp32 for clarity. If profiling later
  shows softmax dominates per-token cycles, revisit.
- **Cache location on FPGA:** DTCM works to seq=~256 at d_model=768 (~384 KB).
  Beyond that, cache moves to DDR4 — but this is L5 territory, not L3.
- **Parallel prefill:** the plan does prefill token-by-token. A future
  optimisation can do prefill as one [prompt_len × d_model] matmul through
  systolic. Out of scope for L3.
- **scale_kv vs scale_act:** the plan reuses `scale_act` (set
  `c->scale_kv = m->scale_act` at init). If the patterned-weights test shows
  saturation, this becomes the first dial to turn.

---

**Stop reading.** Pick up at Phase 1 and don't advance until C1 is green.
