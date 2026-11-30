# LPU LPU — Quantization Specification (FPGA bare-metal demo)

**Audience:** the quantization / model engineer producing INT8 models for the LPU
FPGA demo — including domain-specific-language (DSL) fine-tunes of GPT-2 and, going
forward, other LLMs deployed through the compiler flow.

**Scope:** everything you need to take a trained float32 model and emit a model the
bare-metal firmware can run bit-exactly on the 32×32 INT8 systolic array. The contract
below is **operator-level and model-agnostic** — GPT-2 124M is used as the running
example, but the same rules apply to any transformer the compiler flow targets.

**Status:** matches the firmware as of this commit (`sw/systolic/*.h`,
`hdl/verilog/systolic/rtl/pe.sv`). Single-token inference is bit-exact to the float32
baseline; see §9 for the multi-token caveat that drives the DSL recommendation.

---

## 0. TL;DR — what you must deliver per model

| Artifact | Format | Per | Source of truth |
|---|---|---|---|
| Weight tiles | INT8, symmetric, 32×32 tiled (§7) | tensor | `quantize_symmetric` + `wl_pack_tiled` |
| Weight scales `s_w` | float32, `f ≈ int8·s_w` | tensor (per-channel optional, §3) | `max(\|W\|)/127` |
| Activation scales `s_act` | float32 | **per layer** (static) — but see §9 | `collect_calib_scales.py` |
| INT32 biases | `round(bias_f / (s_act·s_w))` | tensor | pre-scaled into accumulator domain |
| Requant multipliers `(mult,shift)` | gemmlowp Q0.31 (§5) | per requant point | matmul → `quantize_multiplier(s_w)`; see §5 |
| LayerNorm γ, β | INT16, Q8.8 (`float·256`) | tensor | §6.4 |
| GELU LUT | 256× INT8 | **per layer** (baked at `s_act`) | §6.5 |
| Softmax exp-LUT | INT16 Q14 | shared | §6.6 |
| Vocab padding | pad to multiple of 32; argmax over **real** vocab | model | §7.3 |

**The one rule that matters most for DSL quality:** per-tensor **static** activation
quantization is bit-exact for a *single* token but **destroys multi-token generation**.
For any generative DSL demo, use **per-token dynamic** activation quant (W8A8-dynamic).
See **§9** — this is the single highest-leverage decision.

---

## 1. Hardware numeric contract (fixed — the compiler targets this)

The 32×32 systolic array (`hdl/verilog/systolic/rtl/pe.sv`) is the only thing that is
truly fixed. Every PE computes:

```
product (INT16) = signed(weight_int8) × signed(data_int8)     // both two's-complement INT8
acc_out (INT32) = acc_in (INT32) + sign_extend_32(product)    // running column sum
```

So one tile-matmul yields, per output column j:

```
acc[j] (INT32) = Σ_k  a_q[k] · w_q[k][j]        a_q, w_q ∈ [-128, 127]
```

Contract guarantees and limits:
- **Signed INT8 × signed INT8 → INT32 accumulate.** No saturation inside the array; the
  INT32 accumulator wraps only past ±2³¹. Worst-case term is 127·127 = 16 129, so the
  accumulator stays safe for K (accumulation depth) up to ~133 000. GPT-2's K ≤ 3072 is
  far inside that — **no accumulator-overflow concern for normal LLM dims.**
- **No zero-point.** The array has no input/weight offset path → quantization **must be
  symmetric (zero_point = 0)**. Asymmetric / affine quant is not representable.
- **Tile granularity 32×32.** K and N must be **multiples of 32** (pad with zeros). M
  (batch / sequence) is 1 for the demo (single-token decode); the firmware exploits M=1
  heavily (only output row 0 is real).
- Everything else (requant, LayerNorm, GELU, softmax, residual, embedding, argmax) runs
  on the **scalar RISC-V core as fixed-point integer** (`gpt2_int_ops.h`) under
  `-DGPT2_INT_ONLY`. The RVV vector unit is **not** used by the demo firmware. So those
  operators are defined by *software* and can evolve — but the formats below are what the
  current firmware expects.

---

## 2. Quantization scheme (symmetric, per-tensor INT8)

`sw/systolic/quantize.h`:

```
float_value ≈ int8_value · scale        (zero_point = 0, symmetric)
scale       = max(|float_values|) / 127.0
int8_value  = clamp( round_half_away_from_zero(float_value / scale), -128, 127 )
```

- `round_half_away_from_zero`: `q ≥ 0 ? floor(q+0.5) : ceil(q-0.5)`.
- Degenerate all-zero tensor → `scale = 1/127`.
- This is applied **per tensor** for weights and per-tensor (or per-layer for
  activations) — one float `scale` per quantized tensor.

The **dequant of a matmul** combines the activation and weight scales:

```
float_output[j] = acc[j] (INT32) · s_act · s_w
```

where `s_act` = the scale of the INT8 input activations and `s_w` = the scale of the
INT8 weight tensor. The firmware never materializes the float; it requantizes directly
(see §5).

---

## 3. Linear / matmul layers (the systolic path)

For every `y = x·W (+ bias)` mapped onto the array:

1. **Weights** `W[K][N]` → INT8 symmetric, `s_w = max(|W|)/127`. Then **tile-pack** to
   the array layout (§7). Default is **per-tensor** `s_w`. **Per-channel (per output
   column N)** weight scales are *supported by the requant kernel* (`gpt2_qmul_t` can be
   an array of N entries — see `gpt2_int_ops.h` §"Per-channel") and are recommended for
   weights with wide per-column dynamic range; they cost one `(mult,shift)` pair per N.
2. **Input activations** `x[K]` → INT8 at `s_act`. The activation scale is **per layer**
   in the current static pipeline (§8), or **per-tensor dynamic** at runtime (§9).
3. **MAC** on the array → `acc[N]` INT32 (§1).
4. **Bias** (if present): add the **pre-scaled INT32 bias** to `acc` *before* requant:
   `bias_int32 = round( bias_float / (s_act · s_w) )` — i.e. the bias is carried in the
   accumulator's own scale domain so it is a plain INT32 add. (GPT-2 Conv1D layers have
   biases; tied LM heads usually don't.)
5. **Requant** INT32 → INT8 at the next consumer's scale `s_out` (§5).

---

## 4. dims & padding (GPT-2 124M example)

| Symbol | GPT-2 124M | Constraint |
|---|---|---|
| d_model | 768 | multiple of 32 |
| n_head | 12 | d_model/n_head = head dim 64 |
| d_ff | 3072 | multiple of 32 |
| n_layers | 12 | — |
| vocab | 50257 → **padded 50272** | pad to multiple of 32; argmax over real 50257 (§7.3) |
| max_pos | 1024 | seq positions |

Matmul shapes per layer (K×N): QKV 768×2304, attn-proj 768×768, FC1 768×3072,
FC2 3072×768, LM-head 768×50272. K=3072 (FC2) exceeds the 64-tile on-chip weight SRAM,
so the firmware chunks the K-strip; this is transparent to quantization (partial sums
accumulate in INT32).

---

## 5. Requantization (gemmlowp / I-BERT fixed-point)

INT32 accumulator → INT8 output, with **no FPU on the hot path**. `gpt2_int_ops.h` +
`gpt2_qparams.h`:

```
real_multiplier = s_in / s_out          // s_in = s_act · s_w  (accumulator float scale)
                                         // s_out = next layer's activation scale
```

**★ Firmware convention (important):** each layer carries **one** activation scale
`scale_act` (`s_act`) that is used for **both** the INT8 input *and* the requantized INT8
output of every matmul in that block. So `s_out = s_act` for the matmuls and the `s_act`
**cancels**:
```
matmul real_multiplier = (s_act · s_w) / s_out = (s_act · s_w) / s_act = s_w
```
i.e. the QKV/proj/FC1/FC2/LM-head requant multiplier you deliver is simply
`quantize_multiplier(s_w)` (the weight scale). Cross-layer points do *not* cancel and use
the general ratio:
- **residual add** operand `a`: `scale_input / scale_act` (previous-layer scale ÷ this
  layer's act scale); operand `b` (the matmul output, already at `s_act`): ratio 1 (identity).
- **LayerNorm** output: `quantize_multiplier(1 / (2^16 · s_out))` (§6.4).

`scale_input` = the incoming activation scale (previous layer / embedding); `scale_act` =
this layer's activation scale. The pipeline threads `cur_scale` from layer to layer.

Decomposed **offline** (init-time, `gpt2_quantize_multiplier`) into a Q0.31 pair:

```
real_multiplier ≈ mult · 2^-31 · 2^shift ,   mult ∈ [2^30, 2^31)
shift ≤ 0  → right-shift by -shift   (the common case, real_multiplier < 1)
shift > 0  → left-shift the input    (real_multiplier > 1)
```

Applied at runtime (pure integer):
```
int8_out = clamp( RoundingShiftRight( SatRoundDoublingHighMul(acc, mult), -shift ), -128, 127 )
```
- `SatRoundDoublingHighMul` = `round(acc·mult / 2^31)` (the only overflow input,
  `INT32_MIN·INT32_MIN`, saturates to `INT32_MAX`).
- `RoundingShiftRight` rounds half away from zero (matches the float `±0.5` convention).
- `real_multiplier` so small that `shift < -31` underflows to `{mult=0, shift=0}` → 0.

**You deliver:** the float scales (weight `s_w` per tensor/channel, activation `scale_act`
per layer, `scale_input` chain). The firmware's init derives every `(mult,shift)` from them
(`gpt2_layer_init_qparams`): matmul → `quantize_multiplier(s_w)`, residual →
`quantize_multiplier(scale_input/scale_act)`, LN → `quantize_multiplier(1/(2^16·s_out))`.
Per-tensor weight = one pair; per-channel = N pairs. You do not need to precompute the
fixed-point pairs unless you bypass the init.

---

## 6. Non-matmul operators (scalar integer kernels)

All run on the scalar core; formats are what the firmware bakes/consumes.

### 6.1 Embedding (token + position)
Token + position embeddings are INT8 tables (`wte[vocab×d]`, `wpe[max_pos×d]`) with their
own scales `s_wte`, `s_wpe`. The add is done in **float then re-quantized to `s_act`** of
layer 0 (`gpt2_inference.h`): `x_q = quantize( wte[t]·s_wte + wpe[pos]·s_wpe , s_act0 )`.

### 6.2 Bias
INT32, pre-scaled to the accumulator domain: `b_int32 = round(b_float/(s_act·s_w))` (§3.4).

### 6.3 Residual add
`out = clamp( apply(a, m_a) + apply(b, m_b) )` with
`m_a = quantize_multiplier(s_a/s_out)`, `m_b = quantize_multiplier(s_b/s_out)`. When an
operand's ratio is 1 (common: residual `s_b/s_b`) it is the identity multiplier and the
result is exact; otherwise within ±1 LSB.

### 6.4 LayerNorm (scale-invariant integer)
Exploits that `xhat = (x-mean)/std` is independent of the input scale, so it is computed
from the raw INT8 values directly:
```
sum   = Σ q[i]
xhat  = (d·q[i] - sum) / sqrt(d·Σq² - sum²)         // carried in Q16
y     = xhat·(γ/256) + (β/256)                       // γ, β are INT16 Q8.8 = round(float·256)
out   = clamp( apply(y, m_out) )                     // m_out = quantize_multiplier(1/(2^16·s_out))
```
- **γ, β:** INT16, **Q8.8** (`round(float · 256)`), one vector of length d_model each.
- The float `1e-5` variance epsilon is dropped (negligible; constant rows give xhat=0).

### 6.5 GELU (256-entry INT8→INT8 LUT, per layer)
```
lut[k] = clamp( round( GELU( int8(k) · s_act ) / s_act ) ),   k ∈ [0, 256)
```
Baked at init from the **same float GELU** (tanh approximation,
`0.5x(1+tanh(√(2/π)(x+0.044715x³)))`) at that layer's activation scale `s_act` → the
integer path is bit-exact to the float path. **One LUT per layer** (because `s_act`
differs per layer). Index by `(uint8_t)in[i]`.

### 6.6 Softmax / attention (integer)
- Scores → max-shifted `delta ≤ 0` → `exp_lut[ round(-delta·256) ]`.
- `exp_lut[k] = round( exp(-k/256) · 16384 )`, **Q14**, `k ∈ [0, 2048)` (covers
  `-delta ∈ [0,8)`; beyond → exp=0).
- Prob-weighted V carried in Q8, then requantized.
- **KV cache** entries are stored INT8 with **per-token dynamic** scales (`max|·|/127`
  per token) — see §9; this is already dynamic and coherent.

### 6.7 LM head + argmax
LM head is a normal INT8 matmul (`d_model × vocab`). **argmax is scale-invariant** (no
requant needed), BUT it must run over the **real** vocab length, not the zero-padded
length — padded logit rows are 0 and would otherwise win on all-negative logits (§7.3).

---

## 7. Data layout & packing (what the firmware loads)

### 7.1 Weight tiling — "outer-N, inner-K"
Each weight matrix `B[K][N]` (INT8, row-major) is repacked into **32×32 INT8 tiles**,
1024 bytes each, with tile `(tk, tj)` (tk = K-tile, tj = N-tile) stored at:
```
tile(tk, tj) @  ddr_base + (tj·(K/32) + tk) · 1024
```
Use `wl_pack_tiled()` (host) to convert from row-major. The firmware streams tiles into
the on-chip WEIGHT_SRAM and selects the active tile by index; **no per-element addressing
at runtime.** Within a tile, byte `(r,c)` = element `[r][c]` row-major.

### 7.2 On-chip resource limits (per matmul, M=1)
| Resource | Size | Holds |
|---|---|---|
| WEIGHT_SRAM (`0x31000000`) | 64 KB | 64 weight tiles (K-strip chunk) |
| IFMAP SRAM (`0x32000000`) | 1 KB | activations: one 32×32 tile, or 32 packed M=1 vectors |
| OUTPUT SRAM (`0x33000000`) | 4 KB | 32×32 INT32 result tile |
K-strips longer than 64 tiles (e.g. FC2 K=3072 → 96 tiles) are processed in chunks; INT32
partials accumulate across chunks. This is invisible to the quantized model — you do **not**
pre-chunk; you just supply tiled weights.

### 7.3 Vocab / dimension padding
Pad K and N up to the next multiple of 32 with **zeros**. For the LM head, the vocab is
padded (50257 → 50272) but **argmax/top-k must use the real length**. If your DSL changes
the vocab (new tokenizer), keep this rule: pad to ×32, mask the padding in argmax.

### 7.4 Full offline pipeline
```
trained float32 model
  → export per-tensor float weights (.npy)
  → collect_calib_scales.py            (per-layer activation scales s_act, from float hooks)
  → quantize_symmetric                 (weights → INT8 + s_w; activations use s_act)
  → pre-scale biases to INT32, build γ/β (Q8.8), GELU LUTs, (mult,shift) pairs
  → wl_pack_tiled                      (32×32 tiled INT8 weight blob)
  → concatenate into the weight .bin loaded to PL-DDR4 (NPU 0xC0000000)
  → firmware reads tiles by ddr_base offsets in the model descriptor
```

---

## 8. Scale calibration (current = static, per layer)

`sw/ref/collect_calib_scales.py` runs a float32 forward pass with PyTorch hooks and
records, for **one calibration token**, the max-abs activation at:
- the embedding output (`s_act` for layer 0 input),
- each of the N transformer-block outputs (`s_act` per layer),
- the final LayerNorm output.

`s = max(|activation|)/127` per site → `calib_scales.json`. This **static per-layer**
calibration is what makes single-token inference bit-exact and prevents saturation in the
mid-stack residual path (GPT-2 accumulates activations up to ~2994 vs a naive ±1.0).

**Deliverable:** if you keep static calibration, run this on a representative DSL prompt
set (not one token) and take a robust max (e.g. 99.9th percentile abs, or max over a
calibration batch) per site. But read §9 first.

---

## 9. ★ Critical: static activation quant breaks multi-token generation

Measured finding (`sw/ref/gpt2_quant_experiment.py`, reproduced on hardware):

- **INT8 weights are fine.** Weight quantization is not the quality lever.
- **Per-tensor *static* activation quant** (one `s_act` per layer, calibrated offline)
  is **bit-exact for the first token** but produces **degenerate / garbage multi-token
  text**. Float activations on the same INT8 weights recover grammatical output.
- **Per-token *dynamic* activation quant** — recompute `s = max(|x|)/127` **per tensor at
  runtime**, INT8 the activation, accumulate, dequant with that per-token scale — restores
  coherent generation and matches float closely. This is standard **W8A8-dynamic**.
- KV-cache entries already use per-token dynamic scales and are coherent.

**Recommendation for the DSL demo:**
1. **Generative (multi-token) DSL output → use per-token dynamic activation quant.** The
   matmul stays INT8 on the array; only the activation scale becomes a per-forward
   `max/127` instead of a baked constant. (Firmware support for the dynamic path is the
   open SW item — Phase E; the math is `q_dyn` in `gpt2_quant_experiment.py`.)
2. **Single-shot / classification DSL output (one forward) → static per-layer is fine** and
   is already bit-exact.
3. If you must stay static for generation, mitigate with **per-channel weight scales** +
   **per-token activation** + possibly **INT16 activations** for the worst layers; per-tensor
   static alone will not give coherent text.
4. **Fine-tuning aid:** quantization-aware training (QAT) or activation-range regularization
   during the DSL fine-tune will tighten activation dynamic range and shrink the static-vs-
   dynamic gap. Penalize per-layer activation kurtosis / outliers; the residual-path blow-up
   (layers 2–10) is the main offender.

---

## 10. What is fixed vs tunable (for the compiler flow / multiple LLMs)

| Fixed by hardware (cannot change without RTL) | Tunable in SW / compiler / model |
|---|---|
| Signed INT8×INT8→INT32 MAC | requant mult/shift precision, per-tensor vs per-channel |
| Symmetric, zero_point = 0 | activation quant: static vs dynamic, INT8 vs INT16 |
| 32×32 tile granularity; K,N ×32 | LayerNorm/GELU/softmax kernels & LUT sizes |
| INT32 accumulator (~2³¹ headroom) | calibration data & method |
| No RVV in demo firmware | operator fusion, tiling order, KV-cache layout |

The contract that a **new LLM** must satisfy to run on this demo:
- decoder-only (or any) transformer expressible as INT8 matmuls + the §6 operators;
- all matmul K,N padded to multiples of 32 (vocab too);
- symmetric INT8 weights, per-tensor or per-channel scales;
- activations representable in INT8 (prefer dynamic per-token for generation);
- biases pre-scaled to INT32; LayerNorm γ/β in Q8.8; GELU/SiLU as a per-layer INT8 LUT
  (swap the LUT-builder's activation function to match the model);
- softmax via the Q14 exp-LUT (adjust range if scores exceed `-delta ∈ [0,8)`).

Operators **not** yet in the firmware (would need new SW kernels, not RTL): RMSNorm,
RoPE, SwiGLU/SiLU (LUT swap), grouped-query attention, non-tied embeddings — all are
integer-kernel additions, mechanically similar to §6.

---

## 11. Numeric ranges & gotchas checklist

- [ ] Weights/activations symmetric, zero_point = 0, clamp [-128,127], round half-away.
- [ ] K, N (and vocab) padded to multiples of 32 with zeros.
- [ ] Biases delivered as INT32 = `round(bias_f/(s_act·s_w))`, **not** float.
- [ ] LayerNorm γ, β as INT16 Q8.8 = `round(float·256)`.
- [ ] One GELU LUT **per layer**, built at that layer's `s_act`.
- [ ] argmax/top-k over **real** vocab, ignoring zero padding.
- [ ] Multi-token generation → **per-token dynamic** activation scales.
- [ ] Calibrate static scales on a **representative DSL set**, robust max (not one token).
- [ ] Weight blob packed 32×32 tiled, outer-N inner-K, 1024 B/tile.
- [ ] Bare-metal: no host runtime; the firmware reads a flat weight `.bin` from PL-DDR4
      (`0xC0000000`) by per-tensor `ddr_base` offsets in the model descriptor.

---

## 12. Source-of-truth files

| Concern | File |
|---|---|
| INT8 symmetric quant + `.qmat`/`.npy` | `sw/systolic/quantize.h` |
| Fixed-point requant, LayerNorm, GELU, residual, softmax LUT | `sw/systolic/gpt2_int_ops.h` |
| `(mult,shift)` producer (gemmlowp) | `sw/systolic/gpt2_qparams.h` |
| Operator dispatch (float vs INT, scales) | `sw/systolic/gpt2_layer.h` |
| Model descriptor, embedding, scales, vocab | `sw/systolic/gpt2_inference.h` |
| Weight tiling, `fc_layer_t`, HW constraints | `sw/systolic/weight_loader.h` |
| HW MAC contract (INT8×INT8→INT32) | `hdl/verilog/systolic/rtl/pe.sv` |
| Static calibration | `sw/ref/collect_calib_scales.py` |
| **Static vs dynamic activation experiment** | `sw/ref/gpt2_quant_experiment.py` |
| INT8 numeric reference (golden) | `sw/ref/gpt2_int8_ref.py` |
| Throughput / HW status context | `doc/AUDIT.md` |

---

## 13. ★ Producing the weight files (the matched `.bin` + header pair)

§7.4 describes the pipeline *conceptually* (with internal function names). This section
is the **runnable recipe** with the actual repo scripts. **The single most common cause
of garbage on hardware** (degenerate, repeating tokens such as `198, 262, 262, 262`
instead of the golden `11, …`) is delivering a weight `.bin` that does **not** match the
firmware's compiled-in header. Read §13.2 — it is the rule that prevents that failure.

### 13.1 The three scripts, in order

The weight artifacts are produced by **three** scripts that must run **in this order**.
`pack_gpt2_weights.py` consumes the outputs of *both* earlier scripts (the per-tensor INT8
`.bin`s + `manifest.json`, **and** `calib_scales.json`), so both must exist before you pack.

```bash
# run from the repo root; MODEL = a local HF GPT-2 checkpoint (safetensors/bin)
MODEL=/path/to/gpt2-124m
QDIR=/path/to/gpt2-124m-quantized        # scratch dir for per-tensor INT8 + manifest

# 1. Quantize weights → per-tensor INT8 .bin files + manifest.json  (symmetric, s_w = max|W|/127, §2)
python3 sw/systolic/quantize_weights.py --model "$MODEL" --output-dir "$QDIR"

# 2. Calibrate per-layer activation scales → sw/systolic/calib_scales.json  (§8; static path)
#    --token is the calibration token; 15496 ("Hello") is the validated golden.
python3 sw/ref/collect_calib_scales.py --model "$MODEL" --token 15496

# 3. Tile + pre-scale biases + pack → BOTH gpt2_weights.bin AND sw/systolic/gpt2_weights.h
GPT2_PACK_IN_DIR="$QDIR" \
GPT2_PACK_OUT_BIN="$QDIR/gpt2_weights.bin" \
GPT2_PACK_OUT_H="sw/systolic/gpt2_weights.h" \
  python3 sw/systolic/pack_gpt2_weights.py
```

What step 3 emits, and why they are **one unit**:

| Output | Consumed by | Contains |
|---|---|---|
| `gpt2_weights.bin` | loaded to PL-DDR4 (NPU `0xC0000000`) at board-test time | tiled INT8 weights, INT32 biases, Q8.8 LN γ/β, in packed order |
| `sw/systolic/gpt2_weights.h` | **compiled into the firmware** | every tensor's `OFF_*` byte offset, `SCL_*` weight scale, and per-layer `scale_act` |

`pack_gpt2_weights.py` writes both from the **same** packing pass: the `OFF_*` offsets in
the header are the byte positions of the tensors *in that exact `.bin`*. They are a matched
pair — the `.bin` is just bytes; the header is the only thing that tells the firmware where
each tensor is and at what scale.

### 13.2 The rule that prevents `198, 262, 262, …` garbage

> **If you regenerate `gpt2_weights.bin`, you MUST regenerate `sw/systolic/gpt2_weights.h`
> from the same `pack_gpt2_weights.py` run, and then rebuild the firmware.**

Failure modes if you break this coupling:

- **Reused the repo's committed `gpt2_weights.h` with a freshly-packed `.bin`** (different
  tensor order, alignment, or bias placement) → every `OFF_*`/`SCL_*` points at the wrong
  bytes → **wrong from token 0** (the classic degenerate repeat). This is the #1 cause.
- **Used a custom packer/quantizer** that diverges from the contract — e.g. forgot the
  `lm_head` transpose (HF stores `[vocab, d_model]`; the array needs `[d_model, vocab]`,
  see `pack_gpt2_weights.py`), used a different 32×32 tile order (`tile(tk,tj) @ (tj·K/32 +
  tk)·1024`, §7.1), packed biases as float instead of `round(bias_f/(s_act·s_w))` INT32
  (§3.4), or skipped/changed `calib_scales.json` → saturated mid-stack residual (§9) →
  garbage. A custom flow must match **every** rule in §11; prefer the repo scripts.
- **Repacked the `.bin` but did not rebuild the firmware** → the firmware still carries the
  old header offsets. Always rebuild (`bazel build //sw/systolic:gpt2_inference_hardware_int_fpga`)
  after step 3.

### 13.3 Verify before you flash

- **Diff the header** you just generated against the committed one — if they differ, the
  firmware **must** be rebuilt: `git diff -- sw/systolic/gpt2_weights.h`.
- **Numeric golden** (no board needed): `sw/ref/gpt2_int8_ref.py --token 15496` mirrors the
  C INT8 arithmetic and predicts the next token; it must agree with the firmware/golden
  before you spend a 12-minute DDR4 load.
- Board-side bring-up, weight load, run, and pass criteria: see
  **`doc/FPGA_TEST_GUIDE_ZCU102.md`** (§0.3 produces the `.bin`; §1b loads it).
