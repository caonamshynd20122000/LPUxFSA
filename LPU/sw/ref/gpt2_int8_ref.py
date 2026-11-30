#!/usr/bin/env python3
"""
gpt2_int8_ref.py — Quantized INT8+bias reference inference for LPU FPGA validation.

Mirrors the exact arithmetic of the C firmware (gpt2_inference.h / gpt2_layer.h):
  - INT8×INT8 matmul → INT32 accumulation (exact integer math)
  - INT32 biases added before requantization (pre-scaled to accumulator space)
  - requant: clamp(round(y_i32 * s_in * s_w / s_act), -128, 127)
  - LayerNorm: float32 arithmetic on dequantized values (Q8.8 gamma/beta)
  - GELU: tanh approximation matching gpt2__gelu_f32()
  - seq_len=1: attention trivially = V (softmax([scalar])=1.0)

Expected output for Input Token 15496 ("Hello"):
  INT8+bias+calibrated scales → Next Token: 11  (',')   ← matches float32 baseline
  float32 baseline            → Next Token: 11  (',')

Calibrated per-layer activation scales (from float32 forward-pass activation ranges):
  S_EMBED=0.035  S_LAYER=[0.82, 4.66, 19.5, 20.8, 21.9, 22.6, 23.1, 23.3, 23.5, 23.6, 23.6, 2.83]

Without calibration (fixed S_ACT=1/127 for all layers), activations in layers 2-10
saturate catastrophically (float range up to 2994, represented range only ±1.0).

Usage:
    python3 sw/ref/gpt2_int8_ref.py --token 15496
    python3 sw/ref/gpt2_int8_ref.py --token 15496 --top 10 --verbose

weights dir: /data/claude-workspace/sonlm6/models/gpt2-124m-quantized/
"""

import argparse
import json
import math
import os
import sys

import numpy as np

WEIGHTS_DIR = "/data/claude-workspace/sonlm6/models/gpt2-124m-quantized"

# Calibrated per-layer activation scales — parsed from sw/systolic/gpt2_weights.h.
# Match exactly what gpt2_model_init_from_ddr() sets in the firmware.
# S_EMBED: embedding output scale (= m->scale_act in firmware)
# S_LAYER[l]: output scale of layer l (= layers[l].scale_act in firmware)
S_EMBED  = 0.034980683815    # embedding output → layer 0 input
S_LAYER  = [                  # calibrated from float32 activation ranges
    0.818529144047,   # layer 0
    4.657788374293,   # layer 1
    19.512272391732,  # layer 2
    20.751384104331,  # layer 3
    21.865074818529,  # layer 4
    22.605945497047,  # layer 5
    23.051090751107,  # layer 6
    23.320660448450,  # layer 7
    23.486660694513,  # layer 8
    23.570283664493,  # layer 9
    23.581245001845,  # layer 10
    2.828347273699,   # layer 11
]
S_ACT = S_EMBED  # alias for backward compat (embedding scale)


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def load_manifest(weights_dir):
    with open(os.path.join(weights_dir, "manifest.json")) as f:
        return {e["name"]: e for e in json.load(f)}


def load_weight(entry, weights_dir):
    path = os.path.join(weights_dir, entry["w_file"])
    if entry["dtype"] == "int8":
        dtype = np.int8
    elif entry["dtype"] == "int16":
        dtype = np.int16
    else:
        dtype = np.float32
    data = np.frombuffer(open(path, "rb").read(), dtype=dtype)
    return data.reshape(entry["shape"]), entry["scale"]


# ---------------------------------------------------------------------------
# Primitive kernels — exact mirror of gpt2_layer.h
# ---------------------------------------------------------------------------

def requant(y_i32, s_in_x_sw, s_out):
    """gpt2__requant: clamp(round(y * s_in*s_w / s_out), -128, 127)"""
    ratio = s_in_x_sw / s_out
    v = y_i32.astype(np.float32) * ratio
    q = np.where(v >= 0, (v + 0.5).astype(np.int32), (v - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


def layer_norm_i8(x_i8, s_in, gamma_i16, beta_i16, s_out, eps=1e-5):
    """gpt2__layer_norm: float LN on dequantized input, int16 gamma/beta (Q8.8)."""
    x = x_i8.astype(np.float32) * s_in
    mean = x.mean()
    var = ((x - mean) ** 2).mean()
    xhat = (x - mean) / math.sqrt(var + eps)
    g = gamma_i16.astype(np.float32) / 256.0
    b = beta_i16.astype(np.float32) / 256.0
    out_f = xhat * g + b
    q = np.where(out_f >= 0, (out_f / s_out + 0.5).astype(np.int32),
                              (out_f / s_out - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


def residual_add(a_i8, s_a, b_i8, s_b, s_out):
    """gpt2__residual_add: float-domain add, then requantize."""
    v = a_i8.astype(np.float32) * s_a + b_i8.astype(np.float32) * s_b
    q = np.where(v >= 0, (v / s_out + 0.5).astype(np.int32),
                          (v / s_out - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


def gelu_f32(x):
    """gpt2__gelu_f32: tanh approximation t*(27+t²)/(27+9t²)."""
    inner = 0.7978845608 * (x + 0.044715 * x ** 3)
    ai = np.abs(inner)
    i2 = inner * inner
    t = np.where(ai >= 5.0, np.sign(inner), inner * (27.0 + i2) / (27.0 + 9.0 * i2))
    return 0.5 * x * (1.0 + t)


def gelu_i8(x_i8, s_in, s_out):
    """gpt2__gelu: GELU on dequantized, requantize output."""
    v = gelu_f32(x_i8.astype(np.float32) * s_in)
    q = np.where(v >= 0, (v / s_out + 0.5).astype(np.int32),
                          (v / s_out - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


def fc_int8(x_i8, w_i8):
    """INT8×INT8 matmul → INT32. x: [M,K], w: [K,N] → [M,N]."""
    return x_i8.astype(np.int32) @ w_i8.astype(np.int32)


# ---------------------------------------------------------------------------
# Model load
# ---------------------------------------------------------------------------

def load_model(weights_dir):
    manifest = load_manifest(weights_dir)

    def get(name):
        return load_weight(manifest[name], weights_dir)

    def get_bias_i32(name, s_act_l, s_w):
        """Load float32 bias, pre-scale to INT32 accumulator space.
        bias_i32[k] = round(bias_f32[k] / (s_act_l * s_w))
        s_act_l is the calibrated scale for layer l (S_LAYER[l]).
        """
        e = manifest.get(name)
        if e is None or e["dtype"] != "float32":
            return None
        bf = np.frombuffer(open(os.path.join(weights_dir, e["w_file"]), "rb").read(),
                           dtype=np.float32)
        return np.round(bf / (s_act_l * s_w)).astype(np.int32)

    model = {}
    model["wte"],  model["s_wte"]  = get("transformer.wte.weight")
    model["wpe"],  model["s_wpe"]  = get("transformer.wpe.weight")
    model["ln_f_gamma"], _ = get("transformer.ln_f.weight")
    model["ln_f_beta"],  _ = get("transformer.ln_f.bias")

    model["layers"] = []
    for i in range(12):
        p = f"transformer.h.{i}"
        s_act_l = S_LAYER[i]   # calibrated per-layer scale
        w_qkv,  s_qkv  = get(f"{p}.attn.c_attn.weight")
        w_proj, s_proj = get(f"{p}.attn.c_proj.weight")
        w_fc1,  s_fc1  = get(f"{p}.mlp.c_fc.weight")
        w_fc2,  s_fc2  = get(f"{p}.mlp.c_proj.weight")
        ln1_g,  _      = get(f"{p}.ln_1.weight")
        ln1_b,  _      = get(f"{p}.ln_1.bias")
        ln2_g,  _      = get(f"{p}.ln_2.weight")
        ln2_b,  _      = get(f"{p}.ln_2.bias")
        model["layers"].append({
            "w_qkv":    w_qkv,  "s_qkv":  s_qkv,
            "w_proj":   w_proj, "s_proj": s_proj,
            "w_fc1":    w_fc1,  "s_fc1":  s_fc1,
            "w_fc2":    w_fc2,  "s_fc2":  s_fc2,
            "s_act":    s_act_l,  # calibrated scale for this layer
            "bias_qkv":  get_bias_i32(f"{p}.attn.c_attn.bias", s_act_l, s_qkv),
            "bias_proj": get_bias_i32(f"{p}.attn.c_proj.bias", s_act_l, s_proj),
            "bias_fc1":  get_bias_i32(f"{p}.mlp.c_fc.bias",   s_act_l, s_fc1),
            "bias_fc2":  get_bias_i32(f"{p}.mlp.c_proj.bias", s_act_l, s_fc2),
            "ln1_gamma": ln1_g, "ln1_beta": ln1_b,
            "ln2_gamma": ln2_g, "ln2_beta": ln2_b,
        })

    model["lm_head"] = model["wte"].T.copy()   # [D, vocab] INT8
    model["s_lmh"]   = model["s_wte"]
    return model


# ---------------------------------------------------------------------------
# Layer forward
# ---------------------------------------------------------------------------

def layer_forward(x_i8, s_in, lw, s_act):
    D  = x_i8.shape[0]
    DF = lw["w_fc1"].shape[1]
    w_qkv,  s_qkv  = lw["w_qkv"],  lw["s_qkv"]
    w_proj, s_proj = lw["w_proj"], lw["s_proj"]
    w_fc1,  s_fc1  = lw["w_fc1"],  lw["s_fc1"]
    w_fc2,  s_fc2  = lw["w_fc2"],  lw["s_fc2"]

    # Step 1: LayerNorm1
    ln1 = layer_norm_i8(x_i8, s_in, lw["ln1_gamma"], lw["ln1_beta"], s_act)

    # Step 2: QKV projection + bias
    qkv_i32 = fc_int8(ln1[None], w_qkv)[0]
    if lw["bias_qkv"] is not None:
        qkv_i32 = qkv_i32 + lw["bias_qkv"]
    qkv_i8 = requant(qkv_i32, s_act * s_qkv, s_act)

    # Step 3: Extract V  (seq_len=1: attention = V, softmax([scalar])=1.0)
    v_buf = qkv_i8[2*D:]

    # Step 7: Output projection + bias
    proj_i32 = fc_int8(v_buf[None], w_proj)[0]
    if lw["bias_proj"] is not None:
        proj_i32 = proj_i32 + lw["bias_proj"]
    proj_i8 = requant(proj_i32, s_act * s_proj, s_act)

    # Step 8: Residual
    res1 = residual_add(x_i8, s_in, proj_i8, s_act, s_act)

    # Step 9: LayerNorm2
    ln2 = layer_norm_i8(res1, s_act, lw["ln2_gamma"], lw["ln2_beta"], s_act)

    # Steps 10-11: FFN
    fc1_i32 = fc_int8(ln2[None], w_fc1)[0]
    if lw["bias_fc1"] is not None:
        fc1_i32 = fc1_i32 + lw["bias_fc1"]
    fc1_i8 = requant(fc1_i32, s_act * s_fc1, s_act)
    fc1_i8 = gelu_i8(fc1_i8, s_act, s_act)

    fc2_i32 = fc_int8(fc1_i8[None], w_fc2)[0]
    if lw["bias_fc2"] is not None:
        fc2_i32 = fc2_i32 + lw["bias_fc2"]
    fc2_i8 = requant(fc2_i32, s_act * s_fc2, s_act)

    # Step 12: Residual
    return residual_add(res1, s_act, fc2_i8, s_act, s_act)


# ---------------------------------------------------------------------------
# Full inference
# ---------------------------------------------------------------------------

def infer(model, token_id, verbose=False):
    wte, s_wte = model["wte"], model["s_wte"]
    wpe, s_wpe = model["wpe"], model["s_wpe"]

    # Embedding + position — requantize to embedding scale S_EMBED
    h_f = wte[token_id].astype(np.float32) * s_wte + wpe[0].astype(np.float32) * s_wpe
    q = np.where(h_f >= 0, (h_f / S_EMBED + 0.5).astype(np.int32),
                             (h_f / S_EMBED - 0.5).astype(np.int32))
    x = np.clip(q, -128, 127).astype(np.int8)

    # 12 transformer layers — each uses its own calibrated scale_act
    cur_scale = S_EMBED   # tracks current activation scale (= firmware cur_scale)
    for i, lw in enumerate(model["layers"]):
        s_act_l = lw["s_act"]   # calibrated scale for this layer
        x = layer_forward(x, cur_scale, lw, s_act_l)
        cur_scale = s_act_l     # output scale becomes next layer's input scale
        if verbose:
            sat = int((np.abs(x) == 128).sum())
            print(f"  layer {i:2d}: x[0..3]={x[:4].tolist()}  sat={sat}", flush=True)

    # Final LayerNorm: s_in=cur_scale (last layer output), s_out=S_EMBED (any works for argmax)
    x_ln = layer_norm_i8(x, cur_scale, model["ln_f_gamma"], model["ln_f_beta"], S_EMBED)

    # LM head: INT8×INT8 → INT32 (argmax is scale-invariant)
    logits = fc_int8(x_ln[None], model["lm_head"])[0]
    return logits


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token", type=int, default=15496,
                        help="Input token id (default: 15496 = 'Hello')")
    parser.add_argument("--top", type=int, default=5,
                        help="Show top-K predictions")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-layer activations and saturation counts")
    parser.add_argument("--weights-dir", default=WEIGHTS_DIR)
    args = parser.parse_args()

    print(f"Loading quantized weights from {args.weights_dir}...")
    model = load_model(args.weights_dir)
    V = model["wte"].shape[0]
    print(f"  vocab={V}  layers=12  s_embed={S_EMBED:.6f}  (calibrated per-layer scales)")
    print(f"Running INT8+bias inference for token {args.token}...", flush=True)

    logits = infer(model, args.token, verbose=args.verbose)
    real_logits = logits[:50257]   # exclude padding tokens

    top_ids = np.argsort(real_logits)[::-1][:args.top]
    print(f"\nTop-{args.top} predictions (real vocab only):")
    for rank, tid in enumerate(top_ids):
        print(f"  [{rank}] token {tid:6d}  logit={real_logits[tid]:+d}")

    next_token = int(top_ids[0])
    rank_11 = int(np.where(np.argsort(real_logits)[::-1] == 11)[0][0])
    print(f"\nnext_token : {next_token}")
    print(f"token 11 (float32 baseline) is rank {rank_11} in INT8 model")

    return 0


if __name__ == "__main__":
    sys.exit(main())
