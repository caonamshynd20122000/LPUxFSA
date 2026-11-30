#!/usr/bin/env python3
"""
gpt2_generate.py — Multi-token autoregressive GPT-2 generation with KV-cache.

Mirrors the C firmware pipeline (gpt2_kvcache.h / gpt2_inference.h):
  - INT8×INT8 matmul + calibrated per-layer activation scales
  - INT32 bias accumulation before requantization
  - KV cache: INT8 K/V per layer, scalar FP32 multi-head attention
  - GPT-2 BPE tokenizer via transformers (encode) / token-string table (decode)

Expected single-token result: token 15496 ("Hello") → token 11 (",")

Usage:
    python3 sw/ref/gpt2_generate.py --prompt "Hello" --n-tokens 20
    python3 sw/ref/gpt2_generate.py --prompt "The capital of France" --n-tokens 10 --verbose
"""

import argparse
import json
import math
import os
import sys

import numpy as np

WEIGHTS_DIR = "/data/claude-workspace/sonlm6/models/gpt2-124m-quantized"
MODEL_DIR   = "/data/claude-workspace/sonlm6/models/gpt2-124m"

# Calibrated per-layer activation scales — from calib_scales.json
_CALIB_PATH = os.path.join(os.path.dirname(__file__), "../systolic/calib_scales.json")
with open(_CALIB_PATH) as _f:
    _calib = json.load(_f)
S_EMBED  = _calib["embed"]
S_LAYER  = _calib["layers"]   # list of 12 floats

N_LAYERS = 12
N_HEAD   = 12
D_MODEL  = 768
D_FF     = 3072
VOCAB    = 50257


# ---------------------------------------------------------------------------
# Primitive kernels — exact mirror of gpt2_layer.h / gpt2_kvcache.h
# ---------------------------------------------------------------------------

def requant(y_i32, s_in_x_sw, s_out):
    ratio = float(s_in_x_sw) / float(s_out)
    v = y_i32.astype(np.float32) * ratio
    q = np.where(v >= 0, (v + 0.5).astype(np.int32), (v - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


def layer_norm_i8(x_i8, s_in, gamma_i16, beta_i16, s_out, eps=1e-5):
    x    = x_i8.astype(np.float32) * s_in
    mean = x.mean()
    var  = ((x - mean) ** 2).mean()
    xhat = (x - mean) / math.sqrt(var + eps)
    g    = gamma_i16.astype(np.float32) / 256.0
    b    = beta_i16.astype(np.float32)  / 256.0
    out_f = xhat * g + b
    q = np.where(out_f >= 0, (out_f / s_out + 0.5).astype(np.int32),
                              (out_f / s_out - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


def residual_add(a_i8, s_a, b_i8, s_b, s_out):
    v = a_i8.astype(np.float32) * s_a + b_i8.astype(np.float32) * s_b
    q = np.where(v >= 0, (v / s_out + 0.5).astype(np.int32),
                          (v / s_out - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


def gelu_f32(x):
    inner = 0.7978845608 * (x + 0.044715 * x ** 3)
    ai = np.abs(inner)
    i2 = inner * inner
    t  = np.where(ai >= 5.0, np.sign(inner), inner * (27.0 + i2) / (27.0 + 9.0 * i2))
    return 0.5 * x * (1.0 + t)


def gelu_i8(x_i8, s_in, s_out):
    v = gelu_f32(x_i8.astype(np.float32) * s_in)
    q = np.where(v >= 0, (v / s_out + 0.5).astype(np.int32),
                          (v / s_out - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


def fc_int8(x_i8, w_i8):
    """INT8×INT8 matmul → INT32. x: [K], w: [K,N] → [N]."""
    return x_i8.astype(np.int32) @ w_i8.astype(np.int32)


def attention_kv(q_i8, kv_cache_k, kv_cache_v, cur_len, layer, s_q, scale_kv, s_out):
    """Scalar multi-head attention over cached K/V — mirrors gpt2__attention_kv().

    q_i8:       [D_MODEL] INT8 query for current token
    kv_cache_k: [N_LAYERS, max_seq, D_MODEL] INT8
    kv_cache_v: [N_LAYERS, max_seq, D_MODEL] INT8
    cur_len:    number of valid tokens in cache (including current)
    """
    d_h = D_MODEL // N_HEAD
    inv_sqrt_dh = 1.0 / math.sqrt(d_h)
    out = np.zeros(D_MODEL, dtype=np.float32)

    for h in range(N_HEAD):
        base = h * d_h
        q_h  = q_i8[base:base + d_h].astype(np.int32)      # [d_h]
        K_h  = kv_cache_k[layer, :cur_len, base:base + d_h].astype(np.int32)  # [T, d_h]
        V_h  = kv_cache_v[layer, :cur_len, base:base + d_h].astype(np.float32) * scale_kv

        # scores[j] = dot(q, K[j]) * s_q * scale_kv / sqrt(d_h)
        scores = (K_h @ q_h).astype(np.float32) * s_q * scale_kv * inv_sqrt_dh  # [T]

        # stable softmax
        scores -= scores.max()
        probs = np.exp(scores)
        probs /= probs.sum()

        # weighted V sum
        out[base:base + d_h] = probs @ V_h   # [d_h]

    # requantize to INT8
    q = np.where(out >= 0, (out / s_out + 0.5).astype(np.int32),
                            (out / s_out - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


# ---------------------------------------------------------------------------
# Weight loading
# ---------------------------------------------------------------------------

def load_model(weights_dir):
    with open(os.path.join(weights_dir, "manifest.json")) as f:
        manifest = {e["name"]: e for e in json.load(f)}

    def get(name):
        e = manifest[name]
        path = os.path.join(weights_dir, e["w_file"])
        dtype = {"int8": np.int8, "int16": np.int16, "float32": np.float32}[e["dtype"]]
        data  = np.frombuffer(open(path, "rb").read(), dtype=dtype)
        return data.reshape(e["shape"]), e["scale"]

    def get_bias_i32(name, s_act_l, s_w):
        e = manifest.get(name)
        if e is None or e["dtype"] != "float32":
            return None
        bf = np.frombuffer(open(os.path.join(weights_dir, e["w_file"]), "rb").read(),
                           dtype=np.float32)
        return np.round(bf / (s_act_l * s_w)).astype(np.int32)

    m = {}
    m["wte"],        m["s_wte"]  = get("transformer.wte.weight")
    m["wpe"],        m["s_wpe"]  = get("transformer.wpe.weight")
    m["ln_f_gamma"], _           = get("transformer.ln_f.weight")
    m["ln_f_beta"],  _           = get("transformer.ln_f.bias")

    m["layers"] = []
    for i in range(N_LAYERS):
        p      = f"transformer.h.{i}"
        s_act  = S_LAYER[i]
        w_qkv,  s_qkv  = get(f"{p}.attn.c_attn.weight")
        w_proj, s_proj = get(f"{p}.attn.c_proj.weight")
        w_fc1,  s_fc1  = get(f"{p}.mlp.c_fc.weight")
        w_fc2,  s_fc2  = get(f"{p}.mlp.c_proj.weight")
        ln1_g,  _      = get(f"{p}.ln_1.weight")
        ln1_b,  _      = get(f"{p}.ln_1.bias")
        ln2_g,  _      = get(f"{p}.ln_2.weight")
        ln2_b,  _      = get(f"{p}.ln_2.bias")
        m["layers"].append({
            "w_qkv": w_qkv, "s_qkv": s_qkv,
            "w_proj": w_proj, "s_proj": s_proj,
            "w_fc1": w_fc1, "s_fc1": s_fc1,
            "w_fc2": w_fc2, "s_fc2": s_fc2,
            "s_act": s_act,
            "bias_qkv":  get_bias_i32(f"{p}.attn.c_attn.bias", s_act, s_qkv),
            "bias_proj": get_bias_i32(f"{p}.attn.c_proj.bias", s_act, s_proj),
            "bias_fc1":  get_bias_i32(f"{p}.mlp.c_fc.bias",   s_act, s_fc1),
            "bias_fc2":  get_bias_i32(f"{p}.mlp.c_proj.bias", s_act, s_fc2),
            "ln1_gamma": ln1_g, "ln1_beta": ln1_b,
            "ln2_gamma": ln2_g, "ln2_beta": ln2_b,
        })

    m["lm_head"] = m["wte"].T.copy()   # [D_MODEL, vocab] INT8
    m["s_lmh"]   = m["s_wte"]
    return m


# ---------------------------------------------------------------------------
# Layer forward — seq_len=1 without KV-cache (same as gpt2_int8_ref.py)
# ---------------------------------------------------------------------------

def layer_forward(x_i8, s_in, lw, s_act):
    w_qkv,  s_qkv  = lw["w_qkv"],  lw["s_qkv"]
    w_proj, s_proj = lw["w_proj"], lw["s_proj"]
    w_fc1,  s_fc1  = lw["w_fc1"],  lw["s_fc1"]
    w_fc2,  s_fc2  = lw["w_fc2"],  lw["s_fc2"]

    ln1      = layer_norm_i8(x_i8, s_in, lw["ln1_gamma"], lw["ln1_beta"], s_act)
    qkv_i32  = fc_int8(ln1, w_qkv)
    if lw["bias_qkv"] is not None:
        qkv_i32 = qkv_i32 + lw["bias_qkv"]
    qkv_i8   = requant(qkv_i32, s_act * s_qkv, s_act)
    v_buf    = qkv_i8[2 * D_MODEL:]          # seq=1: attention = V

    proj_i32 = fc_int8(v_buf, w_proj)
    if lw["bias_proj"] is not None:
        proj_i32 = proj_i32 + lw["bias_proj"]
    proj_i8  = requant(proj_i32, s_act * s_proj, s_act)
    res1     = residual_add(x_i8, s_in, proj_i8, s_act, s_act)

    ln2      = layer_norm_i8(res1, s_act, lw["ln2_gamma"], lw["ln2_beta"], s_act)
    fc1_i32  = fc_int8(ln2, w_fc1)
    if lw["bias_fc1"] is not None:
        fc1_i32 = fc1_i32 + lw["bias_fc1"]
    fc1_i8   = requant(fc1_i32, s_act * s_fc1, s_act)
    fc1_i8   = gelu_i8(fc1_i8, s_act, s_act)

    fc2_i32  = fc_int8(fc1_i8, w_fc2)
    if lw["bias_fc2"] is not None:
        fc2_i32 = fc2_i32 + lw["bias_fc2"]
    fc2_i8   = requant(fc2_i32, s_act * s_fc2, s_act)
    return residual_add(res1, s_act, fc2_i8, s_act, s_act)


# ---------------------------------------------------------------------------
# Layer forward with KV-cache — mirrors gpt2_layer_forward_kv()
# ---------------------------------------------------------------------------

def layer_forward_kv(x_i8, s_in, lw, s_act, kv_k, kv_v, layer_idx, cur_len):
    """Process one token through one layer, append K/V, run full attention.

    kv_k, kv_v: [N_LAYERS, max_seq, D_MODEL] INT8 (modified in-place)
    cur_len:    current cache length BEFORE this token's append
    Returns:    (out_i8 [D_MODEL], kv_k, kv_v)  — cur_len updated by caller
    """
    w_qkv,  s_qkv  = lw["w_qkv"],  lw["s_qkv"]
    w_proj, s_proj = lw["w_proj"], lw["s_proj"]
    w_fc1,  s_fc1  = lw["w_fc1"],  lw["s_fc1"]
    w_fc2,  s_fc2  = lw["w_fc2"],  lw["s_fc2"]

    ln1     = layer_norm_i8(x_i8, s_in, lw["ln1_gamma"], lw["ln1_beta"], s_act)
    qkv_i32 = fc_int8(ln1, w_qkv)
    if lw["bias_qkv"] is not None:
        qkv_i32 = qkv_i32 + lw["bias_qkv"]
    qkv_i8  = requant(qkv_i32, s_act * s_qkv, s_act)

    q = qkv_i8[:D_MODEL]
    k = qkv_i8[D_MODEL:2 * D_MODEL]
    v = qkv_i8[2 * D_MODEL:]

    # Append K and V to cache at slot cur_len
    kv_k[layer_idx, cur_len, :] = k
    kv_v[layer_idx, cur_len, :] = v

    # Full attention over cached positions 0..cur_len (inclusive)
    seq_now = cur_len + 1
    v_buf   = attention_kv(q, kv_k, kv_v, seq_now, layer_idx,
                            s_act, s_act, s_act)

    proj_i32 = fc_int8(v_buf, w_proj)
    if lw["bias_proj"] is not None:
        proj_i32 = proj_i32 + lw["bias_proj"]
    proj_i8  = requant(proj_i32, s_act * s_proj, s_act)
    res1     = residual_add(x_i8, s_in, proj_i8, s_act, s_act)

    ln2     = layer_norm_i8(res1, s_act, lw["ln2_gamma"], lw["ln2_beta"], s_act)
    fc1_i32 = fc_int8(ln2, w_fc1)
    if lw["bias_fc1"] is not None:
        fc1_i32 = fc1_i32 + lw["bias_fc1"]
    fc1_i8  = requant(fc1_i32, s_act * s_fc1, s_act)
    fc1_i8  = gelu_i8(fc1_i8, s_act, s_act)

    fc2_i32 = fc_int8(fc1_i8, w_fc2)
    if lw["bias_fc2"] is not None:
        fc2_i32 = fc2_i32 + lw["bias_fc2"]
    fc2_i8  = requant(fc2_i32, s_act * s_fc2, s_act)
    return residual_add(res1, s_act, fc2_i8, s_act, s_act)


# ---------------------------------------------------------------------------
# Embed one token at position pos
# ---------------------------------------------------------------------------

def embed_token(model, token_id, pos):
    wte, s_wte = model["wte"], model["s_wte"]
    wpe, s_wpe = model["wpe"], model["s_wpe"]
    h_f = (wte[token_id].astype(np.float32) * s_wte
         + wpe[pos].astype(np.float32) * s_wpe)
    q = np.where(h_f >= 0, (h_f / S_EMBED + 0.5).astype(np.int32),
                             (h_f / S_EMBED - 0.5).astype(np.int32))
    return np.clip(q, -128, 127).astype(np.int8)


# ---------------------------------------------------------------------------
# Greedy logits from activations
# ---------------------------------------------------------------------------

def lm_head_argmax(model, x_i8, cur_scale):
    ln_f = layer_norm_i8(x_i8, cur_scale,
                          model["ln_f_gamma"], model["ln_f_beta"], S_EMBED)
    logits = fc_int8(ln_f, model["lm_head"])[:VOCAB]
    return int(np.argmax(logits)), logits


# ---------------------------------------------------------------------------
# Autoregressive generate — mirrors gpt2_inference_generate()
# ---------------------------------------------------------------------------

def generate(model, prompt_tokens, n_new, max_seq=128, verbose=False):
    """Prefill prompt_tokens, then greedily generate n_new tokens.

    Prefill processes each prompt token at its position and updates KV cache.
    The first generated token comes from the prefill's last-position logits
    (no re-processing of the last prompt token), then each subsequent token
    is embedded at its actual position for generation.

    Returns: list of generated token IDs (length n_new).
    """
    total = len(prompt_tokens) + n_new
    assert total <= max_seq, f"prompt+n_new={total} > max_seq={max_seq}"

    kv_k = np.zeros((N_LAYERS, max_seq, D_MODEL), dtype=np.int8)
    kv_v = np.zeros((N_LAYERS, max_seq, D_MODEL), dtype=np.int8)

    cur_len = 0   # tokens committed to cache so far
    x         = None
    cur_scale = S_EMBED

    # ---- Prefill: process each prompt token; keep last residual x ----------
    for pos, tok in enumerate(prompt_tokens):
        x = embed_token(model, tok, pos)
        cur_scale = S_EMBED
        for li, lw in enumerate(model["layers"]):
            s_act = lw["s_act"]
            x = layer_forward_kv(x, cur_scale, lw, s_act, kv_k, kv_v, li, cur_len)
            cur_scale = s_act
        cur_len += 1
        if verbose:
            print(f"  prefill pos={pos} tok={tok}  cur_len={cur_len}", flush=True)

    # ---- First generated token from prefill's last-position logits ---------
    out_tokens = []
    next_tok, _ = lm_head_argmax(model, x, cur_scale)
    out_tokens.append(next_tok)
    if verbose:
        print(f"  gen   step=  0  pos={len(prompt_tokens)-1}→{len(prompt_tokens)}"
              f"  next_token={next_tok}", flush=True)

    # ---- Subsequent tokens: embed at positions L, L+1, ... ----------------
    prev_tok = next_tok
    for step in range(1, n_new):
        pos = len(prompt_tokens) + step - 1   # position of the token we embed
        x = embed_token(model, prev_tok, pos)
        cur_scale = S_EMBED
        for li, lw in enumerate(model["layers"]):
            s_act = lw["s_act"]
            x = layer_forward_kv(x, cur_scale, lw, s_act, kv_k, kv_v, li, cur_len)
            cur_scale = s_act
        cur_len += 1

        next_tok, _ = lm_head_argmax(model, x, cur_scale)
        out_tokens.append(next_tok)
        prev_tok = next_tok

        if verbose:
            print(f"  gen   step={step:3d}  pos={pos}  next_token={next_tok}", flush=True)

    return out_tokens


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt", default="Hello",
                        help="Input text to complete (default: 'Hello')")
    parser.add_argument("--n-tokens", type=int, default=20,
                        help="Number of tokens to generate (default: 20)")
    parser.add_argument("--max-seq", type=int, default=128,
                        help="KV cache capacity (default: 128)")
    parser.add_argument("--weights-dir", default=WEIGHTS_DIR)
    parser.add_argument("--model-dir",   default=MODEL_DIR,
                        help="HuggingFace model dir for tokenizer")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    # Tokenize prompt
    try:
        from transformers import GPT2Tokenizer
        tok = GPT2Tokenizer.from_pretrained(args.model_dir)
        prompt_ids = tok.encode(args.prompt)
    except Exception as e:
        print(f"Tokenizer error: {e}\nFallback: treating --prompt as comma-separated token IDs")
        prompt_ids = [int(x) for x in args.prompt.split(",")]

    print(f"Loading quantized weights from {args.weights_dir} ...")
    model = load_model(args.weights_dir)
    print(f"  vocab={model['wte'].shape[0]}  layers={N_LAYERS}  heads={N_HEAD}")
    print(f"Prompt: {repr(args.prompt)}  tokens={prompt_ids}")
    print(f"Generating {args.n_tokens} token(s) (max_seq={args.max_seq}) ...\n",
          flush=True)

    out_ids = generate(model, prompt_ids, args.n_tokens,
                       max_seq=args.max_seq, verbose=args.verbose)

    # Decode output
    try:
        from transformers import GPT2Tokenizer
        tok = GPT2Tokenizer.from_pretrained(args.model_dir)
        out_text = tok.decode(out_ids)
        prompt_text = tok.decode(prompt_ids)
    except Exception:
        out_text    = str(out_ids)
        prompt_text = str(prompt_ids)

    print(f"Prompt  : {prompt_text}")
    print(f"Output  : {out_text}")
    print(f"Full    : {prompt_text}{out_text}")
    print(f"\nGenerated token IDs: {out_ids}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
