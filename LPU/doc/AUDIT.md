# Integer-Only GPT-2 on LPU LPU — Repository Audit & Implementation Roadmap

**Date:** 2026-06-03 · **Updated:** 2026-06-05 (Section L throughput work + full status reconciliation across K.3/K.4/K.6–K.8/A.7; v88 bitstream)
**Scope:** Make GPT-2 inference hardware-friendly (I-BERT-style integer-only) on the
LPU-derived LPU: keep the Transformer graph quantized/integer end-to-end, avoid
dequant/requant in the hot path, avoid FP32 fallback, and limit the scalar core to
sequencing/control. Tied to the **actual** repo (files, drivers, kernels, tests, build).

> Method: four parallel repo-audit agents (compiler/import path, RVV/vector kernels,
> tests/build inventory, systolic RTL + driver datapath) + direct reads of
> `gpt2_layer.h`, `gpt2_kvcache.h`, `sw/opt/vector_kernels.h`.

---

## Executive summary (read this first)

Three findings reframe the whole task:

1. **There is no compiler / graph-IR / model-import / quantization-annotation framework
   on the GPT-2 path, and no runtime/HAL dispatch layer.** The "compiler" is offline
   Python (`sw/ref/`, `quantize_weights.py`, `pack_gpt2_weights.py`) emitting an INT8
   weight blob + a generated header (`gpt2_weights.h`). The on-device "graph" is
   hand-written bare-metal C (`gpt2_inference.h → gpt2_layer.h → systolic_wl_fc() →
   systolic_driver.h → MMIO`). MPACT-Sim is an ISS (runs ELFs), not a compiler.
   TFLite-Micro / `litert-micro` is a *separate* runtime not on the GPT-2 path.
   **"Operator lowering / kernel selection / command-buffer generation" do not exist as
   code to modify — they exist as C call sites in `gpt2_layer.h`.** Changes are local
   and surgical, not a compiler rewrite.

2. **The matmuls are already off the scalar core; everything else is FP32 on the scalar
   core.** The 32×32 systolic array is a *pure* signed INT8×INT8→INT32 MAC (no
   bias/scale/requant/activation in HW — `pe.sv:85,103`). The INT32 bias add is integer.
   **Every other operator — requant, LayerNorm, GELU, residual, attention/softmax,
   embedding — runs in FP32 on the RV32 `F` FPU.** That FP32-to-apply-scales-and-nonlinears
   is exactly the I-BERT gap. The genuinely heavy GEMMs are *not* on the scalar core; the
   scalar core does O(d) elementwise + normalization + (for multi-token) O(seq·d) attention.

3. **An integer/RVV kernel library already exists but is unused: `sw/opt/vector_kernels.h`**
   (`layer_norm_int8`, `gelu_int8` LUT, `softmax_int8` LUT, `residual_add_int8`). GELU and
   Softmax there are already *integer-domain* (LUT + INT32). The GPT-2 path does not include
   it. So "integer GELU / integer Softmax" is largely **wire-in + validate**, not
   author-from-scratch.

**Strategic consequence:** "integer-only" and "no-scalar-fallback (run on RVV)" are
*orthogonal*. Integer-only can be done **on the scalar core's integer ALU**, needs **no new
bitstream**, and is **validatable on `cosim_gpt2_sim` today** (it already pairs the scalar
core with real systolic+DMA RTL). RVV offload needs an `enableRvv=True` core + a new
bitstream (current **v88 is scalar-only**). Sequence: **integer-first (numerics, no HW
change) → RVV-offload (throughput, new bitstream)**. (As of v88 the SoC is still scalar-only;
v88 adds the DMA read-ahead pipeline, not RVV — see Section L.)

---

## ✅ Implementation status (updated 2026-06-04)

Milestone 1 (integer-only on the scalar core) is **DONE and HARDWARE-VALIDATED**.
Branch `feature/int-only-gpt2`; every op behind a `GPT2_<OP>` dispatch macro so the
default build is byte-identical. The plan below is the *original* roadmap, annotated here
with what actually shipped.

| PR | Plan item | Status | Notes / deviation |
|---|---|---|---|
| 1 | FP detector + scaffold | ✅ `59b8eacf` | `tools/check_no_fp.sh` + `gpt2_int_ops.h`. **Did NOT** add a `#error` INT_ONLY build target (would break `bazel build //...`); the contract lives in the header. |
| 2 | Integer quant metadata | ✅ `fb3aab4e` | `gpt2_quantize_multiplier` in new `gpt2_qparams.h` (init-time float, kept out of the pure-int header). **Kept per-tensor** weight scales (not per-channel — preserves the golden hash; open-Q #1 deferred). |
| 3 | Integer requant | ✅ `218304d3` | `gpt2__requant_i32`; `GPT2_REQUANT` macro; vs gemmlowp ±1. |
| 4 | Integer residual | ✅ `54f33ce1` | `gpt2__residual_add_i`; exact when an operand ratio=1 (the real sites). |
| 5 | Integer LayerNorm | ✅ `ba076ccf` | `gpt2__layer_norm_i` exploits scale-invariance (xhat independent of s_in); integer `isqrt`; eps dropped (negligible). Host max\|diff\|=1. |
| 6 | Integer GELU | ✅ `0736f303` | per-layer 256-entry INT8→INT8 LUT baked from the float GELU → **bit-exact** (max\|diff\|=0). |
| 7 | Integer softmax + **attention compute** | ✅ `e1b53336` | `gpt2__attention_kv_i` (exp-LUT softmax, prototyped in Python first, ±1). **Attention math is integer but still on the scalar core, NOT yet on the systolic array** — that array-offload is PR8 below. |
| 9 | End-to-end (embed + final LN) + FPGA | ✅ `0229338e`,`34963b8e` | integer `gpt2_inf__embed` + `GPT2_LAYERNORM` at all sites; `gpt2_model_init_qparams` resolves the per-layer `scale_input` chain (fixes a latent zeroed-residual bug). Done **before PR8** (single-token doesn't need the array attention). |

**HW validation (ZCU102 v87, 2026-06-04):**
- **Single-token: `Next Token: 11`** for Input 15496 — **bit-exact** to the float-static
  golden. Proves the whole integer pipeline (embed→LN→requant→GELU→residual→systolic
  matmuls→argmax) correct on silicon.
- **Multi-token** (`gpt2_layer_forward_kv`, integer KV/attention): runs end-to-end,
  "Hello"→`1100 12 262 262` (degenerate static-quant text = the separate quality axis).

**MILESTONE:** `gpt2_layer_forward` and `gpt2_layer_forward_kv` emit **0 FP opcodes** under
`-DGPT2_INT_ONLY`. The only residual FP is benign float scale-register *moves* (`flw`/`fsw`,
no arithmetic) in the inference orchestration — guardable follow-up.

**Reordering vs the plan:** the original PR8 (attention→array) was deferred *after* PR9 so
single-token could be HW-validated first. PR7's "attention on systolic" was split — the
*integer math* shipped in PR7; the *array offload* is PR8. **PR8 is now architectural-only**
(no-scalar-fallback completeness): the throughput profiling (Section L.2) showed attention is
0.24% of MACs, so it has ~0 tok/s effect — it is *not* the throughput lever.

**Remaining:** PR8 (attention QK^T/×V on the systolic array — **architectural only**;
profiling confirmed it perf-irrelevant, Section L); PR10 (RVV offload + `enableRvv` bitstream);
the **L.5 inner-loop redesign** (R1→R3) toward the **~6.3 tok/s M=1 compute ceiling** (R4 — the
array-RTL rewrite needed to exceed it — is deferred); and — orthogonal to integer-only —
integerizing the **dynamic-act** path for multi-token text *quality* (open-Q #2).

**Throughput work (2026-06-04) — see Section L.** Single-token decode optimized **3.80×**
(0.0174 → 0.0663 tok/s, token 11 preserved): M=1 row-0 DMA reductions + a v88 DMA read-ahead
pipeline (HW-validated). The profiling pass that PR8 was gated on is **done** — the bottleneck
is the Phase-A weight DMA (81%), confirming PR8 (attention, 0.24% of MACs) is perf-irrelevant.
Section L.3 derives the **6.3 tok/s M=1 compute ceiling**, which is the **re-targeted goal** of
the L.5 redesign (R1→R3). Exceeding it (toward ~13 tok/s) requires R4's M=1 array-RTL rewrite,
now **deferred**; ~50 tok/s is physically infeasible on a 32×32 array @ 100 MHz.

---

## Section A — Current repo findings

### A.1 Relevant files / directories

| Area | Path | Role |
|---|---|---|
| GPT-2 graph (C) | `sw/systolic/gpt2_inference.h` (601 L) | Top pipeline: embed → N layers → final LN → LM head → argmax |
| Decoder layer | `sw/systolic/gpt2_layer.h` (718 L) | 12-step layer; **LN/GELU/residual/requant all FP32** |
| Attention/KV | `sw/systolic/gpt2_kvcache.h` (329 L) | KV cache + **scalar FP32 multi-head attention** (not on array) |
| Matmul driver | `sw/systolic/weight_loader.h` (814 L) | `systolic_wl_fc()` tiled FC (INT8→INT32); `wl_requantize_output()` **FP32** |
| Reg-level driver | `sw/systolic/systolic_driver.h` (466 L) | MMIO; returns **raw INT32**; optional FP32 (de)quant helpers |
| Quant utils | `sw/systolic/quantize.h` (374 L) | INT8 symmetric per-tensor, **float scale** |
| Unused int/RVV kernels | `sw/opt/vector_kernels.h` | `layer_norm_int8`/`gelu_int8`/`softmax_int8`/`residual_add_int8` — **not wired into GPT-2** |
| RVV memcpy | `sw/opt/rvv_opt.h` | RVV `Memcpy`/`Memset` |
| TFLM RVV ops (ref) | `sw/opt/litert-micro/{fully_connected,conv,pooling,logistic}.cc` | RVV INT8 op patterns — reference only |
| Systolic RTL | `hdl/verilog/systolic/rtl/{pe,systolic_array_32x32,…}.sv` | INT8×INT8→INT32 MAC; INT32 output SRAM @0x33000000 |
| RVV core RTL | `hdl/verilog/rvv/` | Full Zve32x integer vector backend (SEW 8/16/32, vredsum/vredmax/vsadd/vwmacc…) |
| Core config | `hdl/chisel/src/lpu/Parameters.scala:100` | `enableRvv` **defaults true**; `SoCChiselConfig` overrides to false (v87/v88+ SoC scalar-only). ⚠️ non-RVV cosim cores must pass `--enableRvv=False` — the rvv2p5 sync exposed this (the `VLEN-undefined build break) |
| Offline quant | `sw/systolic/quantize_weights.py`, `pack_gpt2_weights.py`; `sw/ref/*.py` | Export INT8 blob + scales → `gpt2_weights.{bin,h}` |
| Golden refs | `sw/ref/{llm_ref,gpt2_int8_ref,gpt2_generate,gpt2_greedy_golden}.py` | FP32 + firmware-mirror INT8 references |
| Cosim (scalar+RTL) | `tests/verilator_sim/cosim_gpt2_sim` | CPU + **real systolic + DMA RTL** (`VCoreMiniHighmemAxi`) |
| RVV sim (no systolic) | `tests/verilator_sim/rvv_core_mini_highmem_axi_sim` | RVV core, **no systolic/DMA RTL** |

### A.2 Current compiler flow
Offline (host Python): HF GPT-2 → `quantize_weights.py` (INT8 `.bin` + float scale +
`manifest.json`) → `collect_calib_scales.py` (`calib_scales.json` static per-layer activation
scales) → `pack_gpt2_weights.py` (32×32-tiled, concatenated → `gpt2_weights.bin` +
`gpt2_weights.h` with `OFF_*` offsets, `SCL_*` **float** scales). On-device: the
`lpu_v2_binary` rule (`rules/lpu_v2.bzl`) = plain C→ELF→bin.
**No graph IR, no lowering pass, no kernel-selection pass.**

### A.3 Current runtime / HAL flow
None. `gpt2_inference_hardware.c:85` calls `gpt2_inference_forward_perf(&model, token, …)`
directly; the header calls `systolic_wl_fc()` for each matmul; `systolic_driver.h:91-99`
writes raw MMIO (`*(volatile uint32_t*)`). No dispatch table, no op registry, no HAL.

### A.4 Current kernel/operator support

| Operator | Where | Engine | Numeric |
|---|---|---|---|
| QKV / proj / fc1 / fc2 matmul | `gpt2_layer.h:415,430,445,453` → `systolic_wl_fc` | **Systolic array** | INT8×INT8→INT32 ✅ |
| Bias add | `gpt2_layer.h:416,431,446,454` | Scalar | **INT32 integer ✅** |
| Requant INT32→INT8 | `gpt2__requant` `gpt2_layer.h:161` | Scalar | **FP32 ✗** |
| LayerNorm | `gpt2__layer_norm` `gpt2_layer.h:116` | Scalar | **FP32 (sqrtf) ✗** |
| GELU | `gpt2__gelu` `gpt2_layer.h:216` | Scalar | **FP32 tanh ✗** |
| Residual add | `gpt2__residual_add` `gpt2_layer.h:181` | Scalar | **FP32 ✗** |
| Attention QK^T / softmax / ×V | `gpt2__attention_kv` `gpt2_kvcache.h:187` | Scalar | **INT32 dot + FP32 softmax/×V ✗** (not on array) |
| Embedding + pos | `gpt2_inference.h` (`gpt2_inf__embed_dyn`) | Scalar | **FP32 ✗** |
| LM head + argmax | `gpt2_inference.h:264` + scalar loop | Systolic + scalar | matmul ✅ / argmax integer ✅ |

### A.5 Current fallback paths
There is no "fallback" mechanism (no dispatcher to fall back *from*). The "fallback" is
structural: **all non-matmul ops are authored only as scalar FP32 C.** See Section E.

### A.6 Current quantization support
Weights INT8 symmetric **per-tensor** float scale (`quantize.h:92`). Activations INT8
per-tensor — **static** calibrated `scale_act` or **per-token dynamic**
(`-DGPT2_DYNAMIC_ACT_SCALE`, `gpt2_layer.h:230-327`). Bias **INT32 pre-scaled** to
accumulator domain `round(b_f/(s_act·s_w))` (`gpt2_layer.h:89`). LN gamma/beta **Q8.8** in
`gpt2_layer.h` but **Q8.7** in `vector_kernels.h` ⚠️ discrepancy. KV cache INT8, single
`scale_kv` (static) or per-entry `ks[]/vs[]` (dynamic). **All scales are float32.**

### A.7 Gaps for GPT-2 (integer-only)
1. No integer fixed-point requant (the linchpin) — every requant is a float multiply.
2. LayerNorm/GELU/residual/softmax/embedding all FP32.
3. Attention not on the systolic array (scalar FP32) — biggest no-fallback gap.
4. Scales stored as float; no integer (M0+shift) representation in export or `qmatrix_t`.
5. `vector_kernels.h` exists but unused; LN there is still float; Q8.7/Q8.8 mismatch.
6. No RVV-enabled bitstream (v88 scalar-only); no single sim with **both** RVV core and systolic RTL.
7. No test asserting "no FP32 / no scalar fallback / integer-only."

> **Status (post-Milestone-1, see Status section + Section L):** gaps **1, 2, 4, 7 ✅ closed**
> (integer requant/LN/GELU/softmax/residual; integer M0+shift export; `tools/check_no_fp.sh`);
> gap **5 partial** (LN integerized in `gpt2_int_ops.h`, but `vector_kernels.h` still unused and
> the Q8.7/Q8.8 mismatch unreconciled); gaps **3, 6 remain** (attention-on-array = PR8, now known
> perf-irrelevant; RVV bitstream = PR10). Gap **4's per-channel** part was deferred (per-tensor kept).

---

## Section B — Target integer-only GPT-2 execution flow

Because there is no compiler/runtime stack, the "flow" is the C call graph plus offline
export. Target:

```
OFFLINE (host Python, sw/ref + sw/systolic/*.py)
  HF GPT-2 → per-tensor(/per-channel) INT8 weights
           → INT32 bias pre-scaled to (s_w·s_in)
           → REQUANT PARAMS AS INTEGER: for each matmul emit (M0:int32, shift:int) s.t.
             out = SaturatingRoundingDoublingHighMul(acc, M0) >> shift   [I-BERT/gemmlowp]
           → LN: integer gamma/beta (Qk.f), integer eps, integer rsqrt params
           → pack → gpt2_weights.bin + gpt2_qparams.h (integer fields alongside float SCL_*)

ON-DEVICE (bare-metal C; scalar core = sequencer)
  embed:    int8 token/pos lookup + integer scale-aligned add        (gpt2_inference.h)
  per layer (gpt2_layer.h, INT_ONLY path):
    LN1   : integer mean/var/rsqrt + Qk.f affine → int8              (gpt2_int_ops.h)
    QKV   : systolic INT8×INT8→INT32  + INT32 bias  + integer requant(M0,shift)
    attn  : QK^T on systolic (INT32) → integer score requant
            → i-exp softmax (exp_lut/poly, INT) → softmax×V on systolic → integer requant
    proj  : systolic + bias + integer requant
    res1  : integer scale-aligned saturating add
    LN2   : integer
    FC1   : systolic + bias + integer requant
    GELU  : LUT (int8→int8) or i-GELU polynomial (INT)
    FC2   : systolic + bias + integer requant
    res2  : integer add
  final LN  : integer
  LM head   : systolic INT8×INT8→INT32 ; argmax over INT32 logits (no requant needed)

  Engine assignment: systolic = all GEMM incl. attention; scalar core = control + integer
  elementwise (Phase 1) → RVV vector engine for elementwise (Phase 2); DMA = tensor movement.
```

Command-buffer/runtime/HAL: **keep direct C calls** (YAGNI — no dispatcher needed for one
model). The "package" is the ELF + `gpt2_weights.bin` flashed to PL-DDR4
(`fpga/scripts/weight_loader.tcl`), exactly as v87 does today.

---

## Section C — Quantization design

Convention: `f = q · s` (symmetric, zero-point 0) — keep it; asymmetric buys little for
GPT-2 (no ReLU; residual stream is ~zero-mean) and costs cross-terms. The change is **how
scales are applied: integer fixed-point, not float.**

| Tensor | dtype | sym/asym | per-tensor/channel | accum | scale handling | requant allowed? | HW impact |
|---|---|---|---|---|---|---|---|
| Token embed out | INT8 | sym | per-tensor | — | dynamic per-token `s=maxabs/127` (or static) | n/a (lookup) | none |
| Pos embed out | INT8 | sym | per-tensor | INT32 | align to embed scale via integer M0+shift, sat-add | yes (1×) | none |
| QKV weights | INT8 | sym | **per-channel (N)** recommended (was per-tensor) | — | offline | — | none (folded into per-col M0) |
| QKV activations | INT8 | sym | per-tensor (dynamic per-token) | INT32 | input scale threaded | — | none |
| Attention scores QK^T | **INT32→INT8** | sym | per-tensor (per-head) | INT32 | integer requant of dot by `M0_score` incl. `1/√d_h` | yes (1×/head) | uses array |
| Attention scale 1/√d_h | — | — | — | — | **fold into `M0_score`** (constant) | — | free |
| Causal mask | INT8/flag | — | — | — | additive `-INF` as INT32 min before softmax max-subtract | — | trivial |
| Softmax in/out | in INT8 (shifted), out **UQ0.7 (0..127)** | — | per-row | INT32 | i-exp (poly) or `exp_lut` Q8.8; integer divide | internal only | LUT 512 B |
| Attn ×V in/out | INT8 in (probs UQ0.7, V INT8) / INT8 out | sym | per-tensor | INT32 | integer requant `M0_av` | yes (1×) | uses array |
| MLP weights | INT8 | sym | **per-channel** | — | offline | — | none |
| MLP activations | INT8 | sym | per-tensor (dynamic) | INT32 | threaded | — | none |
| GELU in/out | INT8→INT8 | sym | per-tensor | — | **LUT** (gelu_lut) or i-GELU poly | LUT-internal | LUT 256 B |
| LayerNorm in/out | INT8→INT8 | sym | per-row | INT32 | **integer** mean/var/rsqrt; affine Qk.f | internal only | none |
| Residual add | INT8 | sym | per-tensor | INT32 | **two M0+shift** to common scale, then `vsadd` | yes | none |
| Bias | **INT32** | sym | per-channel | — | pre-scaled `round(b/(s_w·s_in))` (already!) | — | none |
| KV cache K/V | INT8 | sym | **per-entry dynamic** (`ks[]/vs[]`) | INT32 | per-token; integer M0 per entry | — | already in struct |
| Logits / head | **INT32** | — | per-tensor | INT32 | **none** — argmax on raw INT32 | **no** | none |

Key rules: (1) **per-channel weight scales** let you fold `s_w[n]·s_in/s_out` into a per-column
`(M0[n],shift)` so no float ever appears; (2) `1/√d_h` and softmax normalization fold into
integer constants; (3) logits need **no** requant — argmax is order-preserving on INT32.

---

## Section D — Operator-by-operator lowering

| Operator | Target engine | Rationale / note |
|---|---|---|
| Embedding lookup | DMA + scalar control | gather rows from DDR4; integer add of token+pos |
| QKV projection | **Systolic** ✅ (done) | + INT32 bias + integer requant |
| QK^T | **Systolic** (new) | currently scalar; tile 1×d_h with zero-pad to 32; for seq>1 batch |
| Scale + causal mask | scalar/vector (fused into requant) | fold 1/√d_h into M0; mask = INT32 −INF pre-softmax |
| Integer Softmax | **Vector engine** (Phase 2) / scalar (Phase 1) | i-exp poly or `exp_lut`; INT32 sum; integer divide → UQ0.7 |
| Softmax × V | **Systolic** (new) | probs UQ0.7 × V INT8 → INT32 → integer requant |
| Output projection | **Systolic** ✅ | + bias + integer requant |
| Residual add | **Vector** (Phase 2) / scalar | `vsadd` after scale-align; `residual_add_int8` exists |
| LayerNorm | **Vector**+scalar reductions (Phase 2) / scalar | integer mean/var via `vredsum`/`vwmacc`; integer rsqrt |
| FC1 | **Systolic** ✅ | + bias + integer requant |
| Integer GELU | **Vector** LUT gather (`gelu_int8`) | already vectorized (`vluxei8`) |
| FC2 | **Systolic** ✅ | + bias + integer requant |
| KV-cache update | DMA / scalar | INT8 store + per-entry integer scale (struct exists) |
| Final logits | **Systolic** ✅ | argmax INT32 scalar, no requant |
| Scalar core role | **sequencing, M0/shift bookkeeping, IRQ wait, debug** | per constraints 3–4 |

---

## Section E — Avoiding scalar fallback

There is no dispatcher; "fallback" = "authored only as scalar FP32." Replacement = integer
kernel (+ later RVV).

| # | File / function | Operator | Why scalar/float | Proposed replacement | Changes needed | Priority |
|---|---|---|---|---|---|---|
| E1 | `gpt2_layer.h:161 gpt2__requant` | requant | float `s_in/s_out` multiply | `gpt2__requant_i32(acc,M0,shift)` (gemmlowp) | new `gpt2_int_ops.h`; offline M0/shift export | **P0** |
| E2 | `gpt2_layer.h:116 gpt2__layer_norm` | LayerNorm | float mean/var/`sqrtf` | I-BERT integer LN (int mean/var, int rsqrt, Qk.f affine) | new kernel + integer gamma/beta export | **P0** |
| E3 | `gpt2_layer.h:216 gpt2__gelu` | GELU | float tanh | `gelu_int8` LUT (exists) or i-GELU poly | wire-in; reconcile scale | P1 |
| E4 | `gpt2_layer.h:181 gpt2__residual_add` | residual | float scale + add | integer scale-align + `vsadd` | `gpt2_int_ops.h` | P1 |
| E5 | `gpt2_kvcache.h:187 gpt2__attention_kv` | attention | scalar INT32 dot + FP32 softmax/×V, **not on array** | systolic QK^T + i-exp softmax + systolic ×V | new tiling in weight_loader + i-exp | **P0** (multi-token, no-fallback) |
| E6 | `gpt2_inference.h gpt2_inf__embed_dyn` | embedding | float scale add | integer scale-align add | small | P2 |
| E7 | `vector_kernels.h:161 layer_norm_int8` | LN (the "int" kernel) | still float mean/var/`vk__sqrtf` | make truly integer (shared with E2) | unify with E2 | P1 |

---

## Section F — Avoiding dequant/requant

The architecture is already requant-between-matmuls (no full dequant-to-float-graph). The
problem is the *requant arithmetic is float*, and LN/softmax/GELU build temporary float
buffers (`gpt2__dyn_scratch`).

| # | File / function | What | Hot path? | Integer replacement | Scale-prop removes it? | Test |
|---|---|---|---|---|---|---|
| F1 | `gpt2__requant` `:166-172` | float `(float)acc*ratio` + round | **yes** | `MultiplyByQuantizedMultiplier(acc,M0,shift)` | converts float→int, can't remove (1/matmul) | `gpt2_int_ops_test` requant vs gemmlowp |
| F2 | `weight_loader.h:661 wl_requantize_output` | float requant | yes | same M0/shift | — | `weight_loader_requant_test` (extend) |
| F3 | `systolic_driver.h:333-369` `systolic_dequant/requant_results` | float dequant/requant helpers | only if used | mark deprecated; not on hot path | n/a | grep no-callers |
| F4 | `gpt2__layer_norm` float `xhat/s_out` | per-element float requant | yes | integer LN output requant | — | LN golden ±1 |
| F5 | `gpt2_layer.h:242 gpt2__dyn_scratch[]` float | temp FP32 buffer (dynamic path) | yes | INT32 scratch + integer dynamic M0 (compute shift from clz(maxabs)) | — | dynamic-int golden |
| F6 | `gpt2__attention_kv` float `scores/probs` | temp FP32 | yes (multi-token) | INT32 scores + UQ0.7 probs | — | attention golden |

**Scale propagation principle to enforce:** the only legal requant points are immediately
after each systolic matmul (4/layer + attention's 2 + LM head) and after LN/GELU/residual
outputs. A test should assert the count of requant calls == expected, and that **zero**
`float`/FP opcodes appear in the integer build's `.text` for these functions.

---

## Section G — Integer-only kernels needed

All land in a new header `sw/systolic/gpt2_int_ops.h` (`cc_library gpt2_int_ops`, dep of
`gpt2_layer`). ⊕ = partially exists.

| # | Kernel | in→out | accum | scale handling | engine | API | lowering | runtime | unit test |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `gpt2__requant_i32` | INT32→INT8 | INT32 | `(M0,shift)` per-tensor or per-col | scalar→RVV | `void requant_i32(const int32_t*acc,const int32_t*M0,const int32_t*shift,int8_t*out,int n,int per_col)` | offline M0/shift | direct call | vs gemmlowp ref ±0 |
| 2 | `gpt2__residual_add_i` ⊕ | INT8,INT8→INT8 | INT32 | 2× M0+shift to common scale, `vsadd` | scalar→RVV | `(a,b,M0a,sa,M0b,sb,out,n)` | offline | — | scale-mix golden |
| 3 | `gpt2__layer_norm_i` | INT8→INT8 | INT32 | int mean/var, int rsqrt, Qk.f affine | scalar→RVV reductions | `(in,out,n,gamma_q,beta_q,M0_out,shift)` | int gamma/beta export | — | vs FP LN ±1 |
| 4 | `gpt2__gelu_i` ⊕ (`gelu_int8`) | INT8→INT8 | — | LUT or i-GELU poly | RVV `vluxei8` | `(in,out,n)` + `init_luts` | LUT gen offline | — | vs FP GELU ±1 |
| 5 | `gpt2__softmax_i` ⊕ (`softmax_int8`) | INT8→UQ0.7 | INT32 | i-exp/exp_lut + int divide | RVV redmax + scalar sum | `(scores,probs,n)` | LUT gen | — | vs FP softmax ±1/127 |
| 6 | `gpt2__attn_scale_mask_i` | INT32→INT32 | INT32 | fold 1/√d_h into M0; mask=−INF | scalar | `(scores,n,M0_score,shift,causal_len)` | offline | — | masked-row golden |
| 7 | KV read/write/update ⊕ | INT8 + per-entry M0 | — | per-entry dynamic | DMA/scalar | extend `kv_cache_append` w/ int scale | — | `gpt2_kvcache_test` |
| 8 | `gpt2__transpose_tile_i` | INT8→INT8 | — | none | DMA/scalar | `(in,out,r,c)` | — | for QK^T K-layout | tile golden |
| 9 | logits | INT8×INT8→INT32 ✅ | INT32 | none (argmax) | systolic | existing | — | — | exists |

---

## Section H — GPT-2 bring-up plan (mapped to existing assets)

- **Stage 1 — tiny block golden ref:** extend `sw/ref/gpt2_int8_ref.py` to emit *integer*
  M0/shift and per-op tensor dumps; `gpt2_layer_test.c` (d=32, d_ff=64) already compares a
  layer to the scalar ref. Add per-op dump compare.
- **Stage 2 — quantized operator tests:** new `gpt2_int_ops_test.c` (pattern of
  `weight_loader_requant_test.c`, runs on `core_mini_highmem_axi_sim`): requant vs gemmlowp,
  integer LN/GELU/softmax/residual vs FP refs within ±1.
- **Stage 3 — one block, no fallback:** add an `INT_ONLY` build of `gpt2_layer_test`
  (`-DGPT2_INT_ONLY`) on `cosim_gpt2_sim`; assert objdump has no FP opcodes (Section I.1) and
  output matches FP layer ±tol.
- **Stage 4 — multi-block 124M:** `gpt2_inference_test.c` / `gpt2_inference_hardware.c` with
  `INT_ONLY`; multi-layer (already supports up to 8 in cosim) within ±4 logits of
  `gpt2_int8_ref.py`. **This is H3-F's acceptance criterion.**
- **Stage 5 — FPGA demo:** `gpt2_inference_hardware_fpga` (single-token "Hello"→11,
  integer-only) on **v87** (no bitstream change). RVV-accelerated variant → new
  `enableRvv=True` bitstream as a follow-on.

---

## Section I — Tests & acceptance criteria

| # | Proves | How / test name | Location |
|---|---|---|---|
| 1 | No FP32 in hot path | `objdump -d` of integer layer fns has **zero** `f{add,sub,mul,div,sqrt,cvt}.s`/`fl[wd]`/`fs[wd]`; mirrors the existing `grep ecall` skill. CI script `tools/check_no_fp.sh` | new |
| 2 | No scalar fallback (Transformer ops) | RVV build: instruction trace / objdump shows vector ops in LN/GELU/softmax/residual; `test_int_ops_rvv` | `rvv_core_mini_highmem_axi_sim` |
| 3 | No dequant/requant between every op | assert requant-call count == matmul count + LN/act outputs; no float temp buffers | `gpt2_layer_test` INT_ONLY |
| 4 | Block matches reference | `gpt2_layer_test` int vs `gpt2_int8_ref.py` ±2; `gpt2_inference_test` ±4 logits | `cosim_gpt2_sim` |
| 5 | KV cache quantized & correct | `gpt2_kvcache_test.c` (exists) + per-entry int scale case | `cosim_gpt2_sim` |
| 6 | "Compiler" selects HW kernels | assert all 4 matmuls + attention go through `systolic_wl_fc` (cosim sees systolic MMIO) | `cosim_gpt2_sim` |
| 7 | Runtime dispatches LPU not CPU | cosim systolic-RTL hit counters > 0; attention now hits array | `cosim_gpt2_sim` |
| 8 | Deterministic prompt on FPGA/sim | `gpt2_inference_hardware_fpga` "Hello"(15496)→**11**, integer-only | v87 board |

---

## Section J — Concrete code changes (prioritized PRs)

| Order | File(s) | Purpose | API/data change | Risk | Difficulty | Validation |
|---|---|---|---|---|---|---|
| 1 | `tools/check_no_fp.sh` (new), `sw/systolic/BUILD` | FP-use detector / instrumentation | objdump-grep gate; `-DGPT2_INT_ONLY` that `#error`s on float paths | low | S | run on `gpt2_layer_test` ELF |
| 2 | `sw/systolic/quantize_weights.py`, `pack_gpt2_weights.py`, new `gpt2_qparams.h`; `qmatrix_t`/`gpt2_layer_t` | integer scale metadata (M0,shift; per-channel; int gamma/beta) | add `int32_t *M0,*shift` per matmul; `int16_t gamma_q/beta_q` | med (format) | M | regenerate `gpt2_weights.bin`; golden hash |
| 3 | new `sw/systolic/gpt2_int_ops.h` + `gpt2_int_ops_test.c` | integer requant (linchpin) | `gpt2__requant_i32` | med | M | vs gemmlowp ±0 |
| 4 | `gpt2_int_ops.h` | integer residual add | `gpt2__residual_add_i` | low | S | scale-mix golden |
| 5 | `gpt2_int_ops.h` (+ unify `vector_kernels.h` LN) | integer LayerNorm (int rsqrt) | `gpt2__layer_norm_i` | med | M | vs FP ±1 |
| 6 | `gpt2_int_ops.h` (wire `gelu_int8`) | integer GELU | LUT; reconcile Q8.7/Q8.8 | low | S | vs FP ±1 |
| 7 | `gpt2_int_ops.h` (wire `softmax_int8`) | integer Softmax + score requant/mask | i-exp/exp_lut | med | M | vs FP ±1/127 |
| 8 | `weight_loader.h`, `gpt2_kvcache.h` | **attention on systolic** (QK^T, ×V) + integer softmax | tile 1×d_h zero-pad; batch for seq>1 | **high** | L | attention golden; multi-token |
| 9 | `gpt2_layer.h`, `gpt2_inference.h` | thread integer path under `GPT2_INT_ONLY`; integer embed | swap float fns for `*_i` | med | M | `gpt2_inference_test` ±4 |
| 10 | `enableRvv` SoC gen + new bitstream; new cosim w/ RVV core + systolic RTL; `fpga/scripts/build_v89.tcl` (v88 is the DMA-pipeline bitstream) | RVV offload + FPGA demo | regen core, init `mstatus.VS`, resolve `zve32f`/`zve32x` march | **high** | L | board "Hello"→11 |
| R1–R3 | `tlul128_to_axi4_256bit_bridge.sv`, `weight_loader.h` | **L.5 inner-loop redesign** toward the **~6.3 tok/s M=1 ceiling** (bridge burst-prefetch → DMA/compute overlap → resident input+K-accumulate) | per phase | med | L | chisel/cosim per phase → vXX board fillA + token 11 |
| R4 (deferred) | `systolic_controller.sv` | M=1 array dataflow — only needed to exceed 6.3 tok/s toward ~13; high-risk array RTL, **out of scope for the ~6 tok/s target** | — | **high** | L | — |

---

## Section K — Consolidated outputs

### K.3 Missing GPT-2/Transformer support

| Capability | Status | Where to add |
|---|---|---|
| Integer fixed-point requant | ✅ DONE (PR3 `218304d3`) | `gpt2_int_ops.h::gpt2__requant_i32` |
| Integer LayerNorm (int rsqrt) | ✅ DONE (PR5 `ba076ccf`) | `gpt2_int_ops.h::gpt2__layer_norm_i` |
| Integer GELU | ✅ DONE (PR6 `0736f303`, LUT bit-exact) | `gpt2_int_ops.h::gpt2__gelu_i` |
| Integer Softmax | ✅ DONE (PR7 `e1b53336`) | `gpt2_kvcache.h::gpt2__attention_kv_i` |
| Attention on systolic array | ❌ (scalar INT32; PR8 — perf-irrelevant per L.2) | `weight_loader.h`/`gpt2_kvcache.h` (PR8) |
| Integer scale (M0/shift) in export | ✅ DONE (PR2 `fb3aab4e`) | `gpt2_qparams.h` |
| Per-channel weight scales | ❌ (kept per-tensor — golden-hash preserve, open-Q #1) | offline (deferred) |
| RVV-enabled bitstream | ❌ (v88 scalar) | `build_v89.tcl` (PR10; v88 = DMA pipeline) |
| Cosim with RVV core **and** systolic RTL | ❌ | `tests/verilator_sim/BUILD` (PR10) |
| KV cache (multi-token) | ✅ exists | `gpt2_kvcache.h` |
| INT8 GEMM on array | ✅ | `systolic_wl_fc` |
| FP-free assertion test | ✅ DONE (PR1 `59b8eacf`) | `tools/check_no_fp.sh` |
| Single-token throughput (DMA pipeline) | ✅ DONE (3.80×, v88 — Section L) | `DmaEngine.scala` + `weight_loader.h` |

### K.4 Fallback / dequant / requant risk table
See Sections E & F (E1–E7, F1–F6). Top risks: **F1/E1 float requant (hot, every matmul)**,
**E5 attention scalar FP32 (multi-token bottleneck + only non-array Transformer op)**,
**E2/F4 float LayerNorm sqrt**.
> ✅ **Milestone 1 resolved E1/F1 (integer requant), E2/F4 (integer LN — no `sqrtf`), E3/E4/E6
> (GELU LUT / integer residual / integer embed).** E5: the integer *math* shipped (PR7,
> `gpt2__attention_kv_i`) but the *array offload* (PR8) is pending — and the L.2 profile shows it
> is perf-irrelevant (attention = 0.24% of MACs). E7 (`vector_kernels.h` LN unification) open.

### K.5 Prioritized roadmap
- **Milestone 1 — Integer-only on scalar core (no new HW):** PR1→PR7 + PR9.
  ✅ **DONE + HW-validated** (2026-06-04): FPGA single-token "Hello"→11 (bit-exact) on
  **v87**; integer multi-token runs end-to-end. Closes I-BERT constraints 1,2,5,6.
  (Validated directly on the board, not cosim, since the binaries built and the board was
  available; the DMA/systolic matmul path is the unchanged validated v87 float path.)
- **Milestone 2 — Single-token throughput:** ✅ **profiling done + 3.80× shipped (Section L,
  2026-06-04).** The gating profile confirmed the bottleneck is the **Phase-A weight DMA
  (81%)**, not attention — so PR8 (attention→array) is **demoted to architectural-only,
  perf-irrelevant** (0.24% of MACs). Shipped: M=1 row-0 DMA reductions + the **v88 DMA
  read-ahead pipeline** (HW-validated, token 11 bit-exact, 0.0174→0.0663 tok/s). The hard
  **6.3 tok/s M=1 compute ceiling** (L.3) is the **re-targeted goal**: the **L.5 ground-up
  inner-loop redesign** (R1 bridge burst-prefetch → R2 DMA/compute overlap → R3 resident
  input+K-accumulate) closes the ~95× overhead to reach it. R4 (M=1 array dataflow, the only
  phase that exceeds 6.3 toward ~13 tok/s) is **deferred**; ~50 tok/s is physically infeasible
  on a 32×32 array @ 100 MHz.
- **Milestone 3 — RVV offload + bitstream:** PR10. Closes constraints 3,4 (scalar core →
  pure sequencer). Needs `enableRvv=True` core + new bitstream (**v89+**; v88 is the
  DMA-pipeline bitstream).
- **Orthogonal — multi-token text quality:** integerize the **dynamic-act** path
  (`GPT2_DYNAMIC_ACT_SCALE`) so coherent multi-token generation (per-token dynamic scales)
  runs integer-only. Independent of the throughput/RVV work.

### K.6 PR1 — "FP detector + INT_ONLY scaffold" — ✅ SHIPPED (`59b8eacf`)
Files: `tools/check_no_fp.sh` (objdump-grep for FP opcodes in named fns), `sw/systolic/BUILD`
(add `gpt2_layer_test_int_only` target with `-DGPT2_INT_ONLY`), stub `gpt2_int_ops.h` with
`#ifndef GPT2_INT_ONLY` guards. Deliverable: a failing baseline report showing exactly which
functions emit FP today. Risk low; no behavior change.

### K.7 PR2 — "Integer quant metadata" — ✅ SHIPPED (`fb3aab4e`; per-tensor kept, per-channel deferred)
Extend `quantize_weights.py`/`pack_gpt2_weights.py` to emit per-channel weight scales and
`(M0,shift)` per matmul (gemmlowp `QuantizeMultiplier`), integer `gamma_q/beta_q`; add
`gpt2_qparams.h`; add `int32_t *M0,*shift` to `gpt2_layer_t`; regenerate `gpt2_weights.bin`
and verify golden hash unchanged for the matmul path. Risk: format/compat — keep float
`SCL_*` for the legacy path.

### K.8 PR3 — "Integer requant kernel" — ✅ SHIPPED (`218304d3`)
`gpt2_int_ops.h::gpt2__requant_i32` (SaturatingRoundingDoublingHighMul + rounding shift) +
`gpt2_int_ops_test.c` vs gemmlowp reference (±0). Then swap `gpt2__requant` call sites under
`GPT2_INT_ONLY`. This single PR removes the dominant hot-path float op and is independently
shippable.

### K.9 Commands
```bash
# Integer operator unit test (cheap sim)
bazel build //sw/systolic:gpt2_int_ops_test
SIM=.../core_mini_highmem_axi_sim; ELF=$(find ... -name gpt2_int_ops_test.elf ...|head -1); $SIM --binary $ELF

# Layer / inference vs reference (real systolic+DMA RTL)
bazel build //sw/systolic:gpt2_layer_test //sw/systolic:gpt2_inference_test
SIM=.../cosim_gpt2_sim; $SIM --binary $(find ... -name gpt2_layer_test.elf ...|head -1)

# Python golden (integer M0/shift + per-op dumps)
python3 sw/ref/gpt2_int8_ref.py

# FP-free assertion (PR1)
tools/check_no_fp.sh bazel-bin/.../gpt2_layer_test_int_only.elf

# RVV operator validation (Milestone 3)
bazel build //sw/opt:vk_test   # run on rvv_core_mini_highmem_axi_sim
```

### K.10 Open questions (blockers to resolve before/within PRs)
> **Status:** Q1 **deferred** (PR2 kept per-tensor to preserve the golden hash); Q3 ✅ **resolved**
> (PR5 integer `isqrt`/Newton, host max|diff|=1). **Open:** Q2 (dynamic-act = multi-token quality),
> Q4 (Q8.7/Q8.8 unreconciled — `vector_kernels.h` still unused), Q5 (PR8 tiling), Q6 (RVV march), Q7 (cosim).
1. **Per-channel vs per-tensor weight scales** — per-channel gives clean integer folding but
   changes the export format and the M0 layout. Adopt now? (Recommend yes.)
2. **Dynamic vs static activation scales under integer-only** — Phase E's dynamic per-token
   scaling (HW-validated for token-0) needs a *runtime* `(M0,shift)` derived from
   `clz(maxabs)`. Integer-only must reproduce this; keep dynamic as default for multi-token
   quality? (Recommend yes — it's the H3-F coherence fix.)
3. **LayerNorm integer rsqrt** — bit-trick + Newton (fast, ~±1) vs exact integer sqrt.
   Acceptable to match FP within ±1 logit?
4. **Q8.7 vs Q8.8** gamma/beta mismatch (`vector_kernels.h` /128 vs `gpt2_layer.h` /256) —
   pick one (recommend Q8.8 to match current export).
5. **Attention tiling (PR8)** — 1×d_h (d_h=64 for 124M) zero-padded to 32-tiles wastes the
   array; batch across the KV sequence for seq>1. Confirm seq-batched layout is acceptable.
6. **`zve32f` vs `zve32x` march** (`cc_toolchain_config.bzl:163` = FP-vector; RTL/newlib =
   integer) — must resolve before any RVV claim (Milestone 3).
7. **No sim has both RVV core and systolic RTL** — build a new cosim binary, or validate
   integer-kernels (RVV sim) and integer-pipeline (cosim) separately? (Recommend separate
   validation first; combined cosim only if needed.)

---

## Section L — Performance, throughput ceiling, and the ~6 tok/s redesign

**Added 2026-06-04.** Milestone 1 made GPT-2 integer-only; this section is the throughput
work that followed (single-token decode, `gpt2_inference_hardware_int_fpga`, ZCU102 @ 100 MHz).

### L.1 Measured single-token latency (all HW-measured, token 11 preserved)

| Stage | tok/s | s/token | Gain | Commit |
|---|---|---|---|---|
| Integer-only baseline (v87) | 0.0174 | 57.4 | — | `92629382` |
| + M=1 pack writes only row 0 | 0.0240 | 41.6 | 1.38× | `cee5511a` |
| + M=1 Phase-B/C DMAs ship only row 0 | 0.0576 | 17.4 | 2.39× | `b5a6f618` |
| **+ HW: DMA depth-2 read-ahead pipeline (v88)** | **0.0663** | **15.1** | **1.15×** | `ad467f05` |
| **+ HW: R1 DDR4 read-bridge burst-prefetch (v89, 16-beat/512 B)** | **0.1169** | **8.554** | **1.76×** | (this work) |
| + HW: R5.2 DmaEngine depth-N reads (v90, 4 outstanding) | 0.1162 | 8.61 | ~1.00× (no change) | `dddbf4b9` |
| **+ HW: R6 dedicated DDR4→WEIGHT_SRAM streaming engine (v91)** | **0.352** | **2.842** | **3.01×** | (this work) |
| **+ HW: R3 array K-tile accumulate (v92, M=1 drain-once)** | **0.719** | **1.390** | **2.04×** | (this work) |
| **+ HW: R3 resident-input pack hoist (v92 fw, M=1 pack-once/call)** | **1.160** | **0.862** | **1.61×** | (this work) |
| **+ HW: R4 controller K-tile auto-sequence (v93, WL_AUTO_SEQUENCE)** | **2.500** | **0.400** | **2.16×** | (this work) |
| **+ HW: R4 resident-ifmap loadB hoist (v93 fw, load-once/matmul)** | **3.13** | **0.320** | **1.25×** | (this work) |
| **+ HW: LayerNorm Q12 hardware-divide (v93 fw, no __divdi3)** | **3.48** | **0.288** | **1.11×** | (this work) |
| **Cumulative (vs v87 integer baseline)** | | | **200×** | |

> **Multi-token generation HW result (2026-06-09, v93):** `gpt2_generate_hardware_int_fpga`
> (built `-DWL_WEIGHT_STREAM_ENGINE -DWL_ARRAY_ACCUMULATE -DWL_AUTO_SEQUENCE`, a_all + perf mirror
> wired in) — prompt "Hello" + 4 decode tokens with KV cache: `gen_cycles=159,480,808` for
> prefill(1) + 4 decode = 5 forwards. **Per-decode-token = 31.9M cyc ≈ 3.13 tok/s — identical to
> single-token** (each decode is M=1; the R6+R3+R4 optimizations carry over fully). KV-cache
> attention overhead is **negligible** (per-forward 31.9M vs single-token 31.95M; ≈0.24% of MACs).
> End-to-end rate = 4 tokens / 1.595 s = **2.51 tok/s** (the 1-token prefill amortizes toward 3.13
> with longer generation). NOTE: generated IDs are degenerate text — the INT8 multi-token *quality*
> issue (per-tensor static activation quant, see doc/Quantization.md §9), orthogonal to throughput.
>
> **Scaling with output length (does tok/s drop as you generate more?):** No, not in the feasible
> range — it *rises*. The measured **per-forward cost is constant** (159.48M / 5 forwards = 31.9M,
> = single-token), because each decode step is M=1 (same matmuls). So end-to-end
> `tok/s = N / ((PROMPT_LEN + N)·31.9M / 100 MHz)` *increases* toward the 3.13 per-decode ceiling as
> N grows (the fixed prefill amortizes): N=4 → 2.51 (measured), N=8 → 2.79, N=15 → 2.94, N→∞ → 3.13.
> The one per-token-growing term is the **KV-cache attention** (O(sequence length), scalar CPU) —
> negligible here (≈0.24% of MACs at seq 5; per-forward unchanged) and would only bend per-decode
> tok/s *down* at long contexts (hundreds of tokens). The current HW can't reach those anyway: the
> KV cache is on-chip SRAM, **capped at KV_CACHE_MAX_SEQ=16** (k+v = 2×144 KB in the 1 MB SRAM);
> longer contexts need the KV cache in DDR4 (a separate effort, cf. L3/L5).

> **★ BANKED MILESTONE (2026-06-09): 1.160 tok/s on v92, token 11 bit-exact, 66.7× over the
> v87 integer baseline.** R1 (bridge burst-prefetch) → R6 (DDR4→WEIGHT_SRAM streaming engine)
> → R3 (array K-tile accumulate + resident-input) are all HW-validated and shipped. The
> shippable firmware is `gpt2_inference_hardware_int_fpga` (copts `WL_WEIGHT_STREAM_ENGINE` +
> `WL_ARRAY_ACCUMULATE` + `WL_PROFILE_SUBSTEP`, **no** `WL_AUTO_SEQUENCE`) on bitstream **v92**.
> **R4 HW result (2026-06-09, v93): controller K-tile auto-sequence — 2.500 tok/s, token 11
> bit-exact, 143× over the v87 baseline (2.16× over R3).** `total_cycles 86.2M → 40.0M`. The v93
> routing-congestion wall (3 failed builds, pinned at 3,070 overlaps) was cleared by **halving
> WEIGHT_SRAM 64→32 tiles** (the auto-seq K-strip chunk only ever needs 32; freeing ~16 BRAM
> columns gave the placer room to spread the array region). v93 WHS=+0.005 hold-clean, WNS=−0.353
> (functional, like v87/v89/v91). Auto-seq cut **loadB 30.2M→10.3M** (one DMA/chunk not per-K-tile)
> and collapsed the per-tile IRQ/loop overhead (~29× fewer IRQs, IRQ-compliant: layer_cyc 63M→31M,
> lm_head 22M→7.3M). Firmware = `gpt2_inference_hardware_int_fpga` built with `-DWL_AUTO_SEQUENCE`
> on bitstream **v93**. **Next toward 3 tok/s:** hoist the per-N-tile ifmap `loadB` (still 10.3M /
> 26%) — the activation is identical across all N-tiles of a matmul (the LM head reloads it 1571×),
> so loading IFMAP once per matmul (K≤32 tiles → resident) should cut loadB ~10× → ~3.1 tok/s
> (firmware-only, same v93 bitstream). Then RVV on the 14.3M elementwise (36%) is the lever beyond.

> **R6 HW result (2026-06-07, v91):** the dedicated `weight_stream_engine` (native multi-outstanding
> 256-bit AXI burst master + direct 256-bit WEIGHT_SRAM write, via `ddr4_axi_mux`) crushed fillA:
> **fillA 580M → 4.36M cyc (133×)** = 124 MB / 4.36M cyc @100 MHz ≈ **2.84 GB/s** (~89% of the 3.2 GB/s
> 256-bit peak; vs the DmaEngine path's ~22 MB/s). total 855M → 284M (3.0×), `next_token=11` bit-exact,
> WNS −0.242 / WHS −0.002 (functional). This **validates the R5 root-cause** (DmaEngine path was
> TL-UL-fabric-bound, not read-depth-bound — R5.2/v90 confirmed depth-N alone did nothing) and lands
> exactly on L.3's "zeroing fillA → ~0.35 tok/s" floor. The bottleneck has **shifted to per-tile
> overhead**: acc 86M (30%) + compC 62M (22%) + pack 52M (18%) + loadB 29M (10%) = 229M (81%). fillA
> is now 1.5%. **R3 (resident input + array K-accumulate) is now the lever** toward ~1+ tok/s; then
> R4 (array dataflow) + clock for the rest toward 6.

> **R3 HW result (2026-06-07, v92):** `total_cycles=138,982,274` @100 MHz = **1.390 s/token =
> 0.719 tok/s, next_token=11 bit-exact** — **2.04× over v91**, **41.3× over the v87 baseline**. The
> K-tile partial-sum accumulate moved off the CPU into the `OutputSramDrainer` (CTRL bit5 →
> `reg_accumulate`, held level read at result capture): for M=1 the array sums each K-tile's result
> row in HW and the driver drains **once per N-tile** (assign, not read-add) instead of a Phase-C
> drain + CPU `acc` every K-tile. Measured exactly as predicted: **acc 86M → 0** and **compC 62M →
> 0** (≈148M removed; 284M−148M≈136M≈measured 139M). The bottleneck shifts again — new breakdown:
> **pack 51.4M (37%)**, unprofiled compute+drain ~54M (39%), **loadB 28.8M (21%)**, fillA 4.36M (3%).
> CPU weight/activation **pack** and Phase-B input DMA (**loadB**) are now the levers.
>
> Two bugs found en route: (1) cosim `gpt2_linear_wl` (all 8 cases PASS, commit `7a617e9b`) caught a
> drainer bug — `acc_reg` must gate on `capture_row==0` since `capture_en` fires for all N drained
> rows but only row 0 is the real M=1 result. (2) **FPGA-only IRQ double-wait** (`d`-fix this commit):
> the once-per-N-tile drain called `wl__dma_read_results_systolic`, which itself does
> `systolic_wait_irq()` — but the K-loop already consumed the final compute's IRQ, so the drain
> WFI-hung (frozen at tj=0,tk=23). cosim runs `use_dma=0` (no IRQ/DMA), so only the board exercised
> it. Fix: drain via a bare `wl__dma_fire`+`weight_tile_wait` (result is already resident in
> OUTPUT_SRAM; no fresh completion to wait for). The M>1 batch path is unchanged (per-tile drain +
> `wl__accumulate` fallback).

> **R3 resident-input HW result (2026-06-07, v92 firmware — no bitstream change):**
> `total_cycles=86,220,445` @100 MHz = **0.862 s/token = 1.160 tok/s, next_token=11 bit-exact** —
> **1.61× over R3-accumulate, 66.7× over the v87 baseline**. The M=1 packed input tile depends only
> on `tk` (not `tj`), so `systolic_wl_fc` now packs the WHOLE input **once per call** into a
> caller-provided SRAM buffer (`wl__a_all_sram`, 4 KB at 0x20042000) instead of re-packing it for
> each of the `tiles_n` N-tiles. **pack 51.4M → 0.86M (60×)**, exactly the predicted ~50M saved
> (139M−50.5M≈86M). Pure firmware (weight_loader.h + the two callers); runs on the v92 bitstream.
> cosim `gpt2_linear_wl` M=1 cases 1–6 PASS (Test 7 M=32 fallback PASS; Test 8 M=33 only timed out on
> wall-clock — unchanged fallback path). New breakdown: **loadB 30.2M (35%)**, unprofiled
> compute+drain+IRQ ~50.8M (59%), fillA 4.36M (5%), pack 0.86M (1%). The CPU pack wall is gone;
> **Phase-B input DMA (loadB) and per-tile compute/IRQ/loop overhead are the remaining levers** —
> both need RTL (IFMAP_SRAM caching / R4 M=1 dataflow) or the 100→200 MHz clock bump (2×); loadB
> can't be hoisted in SW without breaking the tj-outer order the single-accumulator drainer needs.

> **R5.2 negative result (v90, 2026-06-07):** depth-N reads did NOT improve fillA (580M vs 585M).
> Root cause: the DMA copies DDR4→WEIGHT_SRAM through one host socket that **serializes device
> switches** (TlulSocket1N) + **single-outstanding writes** — so each beat pays ~74.8 cyc
> regardless of read depth. Read-depth alone can't help. The bandwidth win needs a **dedicated
> DDR4→WEIGHT_SRAM streaming engine** (native AXI bursts, bypass the per-beat socket).
> R5.2 kept (no regression; PL_DEPTH=1≡R1).

> **R1 HW result (2026-06-06, v89 @ BURST_BEATS=16):** `total_cycles=855,442,437` @100 MHz
> = 8.554 s/token, `next_token=11` bit-exact. Bitstream WNS=−0.327 / WHS=0.000 (hold-clean;
> functional despite negative setup, like v87 −0.18). The 64-beat (2 KB) variant built
> hold-clean but WNS=−0.699 over-congested the design and **hung** at the first tile's Phase-B
> DMA on-board (timing, not logic — R1's own Phase-A weight DMA completed); 16-beat (512 B,
> 32× fewer DDR4 AR round-trips than pre-R1 single-beat) recovered timing to a functional point.
> Measured R1 fillA gain ≈2.2× (not the ~8× theoretical) — the DMA engine's per-chunk loop
> overhead and single-outstanding DDR4 latency still dominate, so weight streaming (fillA) remains
> the wall. Reaching the 6.3 tok/s ceiling needs fillA at ~GB/s (multi-outstanding DDR4 — the v70
> hang risk) plus R2/R3; R1 alone is 1.76×.

### L.2 Per-tile substep profile (v88, `-DWL_PROFILE_SUBSTEP`)
A token = **120,648 systolic tiles** (12 layers × {QKV,proj,FC1,FC2} + LM head, 32×32-tiled,
M=1 → 1 M-tile each). Per-tile cost is dominated by **DMA**, not compute or CPU↔SRAM:

| substep | % | what |
|---|---|---|
| **fillA** | **81.1%** | Phase-A weight DMA (DDR4→WEIGHT_SRAM) |
| acc | 5.7% | CPU accumulate of K-tile partials |
| compC | 4.1% | systolic start + IRQ wait + Phase-C output DMA |
| pack | 3.4% | CPU pack of input tile → IFMAP SRAM |
| loadB | 2.0% | Phase-B input DMA |
| other | 3.6% | LN/GELU/requant/residual + embed + argmax |

fillA streams ~124 MB of weights/token at only ~10 MB/s — **latency-bound**, because the
256-bit DDR4 read bridge (`tlul128_to_axi4_256bit_bridge.sv`) is *deliberately
single-outstanding, single-beat* (the v70 fix that cured the v70→v87 DMA-from-DDR4 hangs).

### L.3 The hard throughput ceiling (why ~13–50 tok/s is mostly infeasible for M=1 decode)
- **120,648 tiles × 132 cyc/tile (array spec) = 15.9M cyc/token → 6.3 tok/s at 100 MHz, even
  with ZERO overhead.** This is the M=1 compute ceiling (array is 0.76% utilized: 1×32 of
  32×32 PEs per tile).
- **13 tok/s ⇒ <64 cyc/tile — below the array's own 132-cyc spec.** Requires an M=1-optimized
  array dataflow *and* near-zero DMA/overhead.
- **50 tok/s ⇒ <20 cyc/tile — below the K=32 streaming floor (32 cyc just to stream 32
  weights). Physically impossible on this array.**
- The ~13–50 figure (VLA roadmap "77 ms/token") came from a **bandwidth-bound estimate** that
  assumed weight streaming is the only cost and the array is busy — it ignores the 0.76% M=1
  utilization and the per-tile overhead. Even zeroing fillA leaves ~2.3 s/token of
  pack/acc/compC → ~0.35 tok/s; the goal is the whole datapath, not one bottleneck.

### L.4 Safe HW win shipped — v88 DMA read-ahead pipeline (`ad467f05`, `867024f3`)
`DmaEngine.scala` gained an `sXfer` path (no-poll transfers): **depth-2 read-ahead**, ≤1 read
+ ≤1 write outstanding via distinct TL-UL source IDs (read=0/write=1), ping-pong buffers.
The overlap is *across the two separate bridges* (DDR4-read ∥ WEIGHT_SRAM-write), so **each
bridge still sees only 1 outstanding** — the v70 single-outstanding fix is untouched; worst
case is no speedup, not a hang. Validated by `dma_engine_test` (3 new concurrent + out-of-
order tests) → v88 bitstream (WNS −0.053, hold clean; no DMA paths failing) → board:
**fillA 1.434e9 → 1.224e9 cyc (1.17×)**, token 11 bit-exact. Why only 1.17×: the per-beat
round-trip is DDR4-read-dominated; the overlap hides the *shorter* SRAM-write latency. Hiding
the read latency needs multiple outstanding DDR4 reads = re-opening the v70 hang risk.

### L.5 The ~6 tok/s redesign (ground-up inner-loop rebuild) — IN PROGRESS
**Re-targeted goal: the 6.3 tok/s M=1 compute ceiling (L.3).** Reaching it requires getting
compute-bound — killing the ~95× per-token overhead so the array's own 132-cyc/tile spec is the
limit. R1→R3 do exactly that and are the scope. (Going *past* 6.3 toward ~13 tok/s additionally
needs beating the 132-cyc array spec via R4's M=1 dataflow — a high-risk array-RTL rewrite, now
**deferred / out of scope**.) Phased, each gated on chisel/cosim before a bitstream:

| Phase | Change | Target | Risk |
|---|---|---|---|
| R1 | **Bridge burst-prefetch** — `tlul128_to_axi4_256bit_bridge.sv` issues one AXI *burst* (arlen>0) per read miss, buffers N beats, serves consecutive DMA reads as hits. Stays **single-outstanding** (one burst at a time) → no v70 multi-outstanding risk. Brings fillA toward DDR4 bandwidth. | fillA ~10→~GB/s | med (touches v70 bridge, but keeps single-outstanding) |
| R2 | **Weight-DMA / compute overlap** — double-buffer WEIGHT_SRAM; prefetch tile N+1 weights while the array computes tile N (`weight_loader.h` use_dma=2 is synchronous today). | per-tile → max(DMA,compute) | low-med |
| R3 | **Resident input + array K-accumulate** — keep the M=1 input in IFMAP SRAM across K-tiles; accumulate K-tile partials in the array/output SRAM instead of CPU read-add per tile (kills `pack`+`acc`+`compC` = 13%). | overhead → ~0 | med (driver + controller) |
| R4 *(deferred)* | **M=1-optimized array dataflow** — `systolic_controller.sv` skips streaming the 31 empty ifmap rows for M=1; COMPUTE 97→~32 cyc. Needs a vector-matrix mode. **Out of scope for the ~6 tok/s target.** | 132→~64 cyc/tile → past 6.3 toward ~13 | high (array RTL) |

R1–R3 are the scope: they target the **6.3 tok/s M=1 compute ceiling** (~95× over current),
which is the re-targeted goal. R4 is **deferred** — it is only required to exceed the ceiling.
**50 tok/s remains physically out of reach** on this 32×32 array @ 100 MHz regardless.

> **Reality check after R1 HW measurement (2026-06-06).** R1 shipped 1.76× (0.117 tok/s). Two
> follow-ups proved the **~6 tok/s target is not reachable via R1–R3** as scoped:
> 1. **fillA is DDR4-transfer-bound, not overhead-bound.** Raising the weight-DMA chunk 1 KB→16 KB
>    (`WL_WEIGHT_DMA_CHUNK_TILES=16`) gave only **~2%** (855.4M→837.8M cyc) — the per-transaction
>    descriptor/start/wait overhead is negligible; the cost is the raw single-outstanding DDR4 read
>    time. R1's bridge burst already captured the achievable round-trip savings. Going faster on
>    fillA requires **multiple-outstanding DDR4 reads = the v70 hang risk** (R1/R2's whole premise
>    is to *avoid* that). So fillA is a hard floor at ~5.5 s/token here.
> 2. **Per-tile overhead caps us at ~0.35 tok/s even with zero fillA** (L.3): the non-fillA
>    pack/acc/compC + LN/GELU/argmax ≈ 287M cyc (2.9 s). R3 attacks pack/acc/compC (~13%) but the
>    remainder + the **0.76% M=1 array utilization** mean the **6.3 ceiling itself requires R4's
>    array rewrite** (vector-matrix mode), which is deferred. **Conclusion: ~6 tok/s needs R4 (and
>    likely multi-outstanding DDR4); R1–R3 realistically reach ~0.3–0.4 tok/s, not 6.** The honest
>    achievable near-term number is R1's **0.117 tok/s (1.76×)**, with R3 → ~0.3 as the next step.

---

## Appendix — Key file:line evidence

- Pure MAC, INT8→INT32: `hdl/verilog/systolic/rtl/pe.sv:85,103`; `systolic_array_32x32.sv:170`; widths `systolic_pkg.sv:43-44`.
- INT32 read-only output SRAM @0x33000000: `output_sram_drainer.sv:44,48,102,202`.
- Driver returns raw INT32: `systolic_driver.h:301-306,379,423`; optional float (de)requant helpers `:333-369`.
- Tiled FC INT8→INT32, no bias/requant: `weight_loader.h:679,725-814`; integer accumulate `:477,486`.
- Software float requant: `weight_loader.h:661-672`; `gpt2_layer.h:161-174`.
- Integer bias add (pre-scaled INT32): `gpt2_layer.h:89-94,416`.
- Per-tensor symmetric float-scale quant: `quantize.h:92-117,129-135,76`.
- FP32 LayerNorm/GELU/residual: `gpt2_layer.h:116-150,181-228`.
- Scalar FP32 attention + softmax: `gpt2_kvcache.h:187-256`.
- Existing (unused) integer/RVV kernels: `sw/opt/vector_kernels.h` (LN float; GELU/softmax LUT; residual `vsadd`).
- RVV core defaults off / v87 scalar-only: `hdl/chisel/src/lpu/Parameters.scala:96`, `Core.scala:63`.
- Toolchain march: `toolchain/cc_toolchain_config.bzl:163` (`rv32imf_zve32f_…`), newlib `zve32x`.
