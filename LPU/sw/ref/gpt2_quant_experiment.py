#!/usr/bin/env python3
"""
gpt2_quant_experiment.py — Phase E: find an activation-quant scheme that makes
multi-token GPT-2 generation coherent.

The project_multitoken_quality finding: INT8 *weights* are fine, but per-tensor
*static* activation quantization (scales calibrated on one token) destroys
multi-token text — float activations recover grammatical output. This script
compares, on the same INT8 weights and float attention (isolating the activation
quant variable):

  mode=float   : activations in float32            (upper bound)
  mode=static  : activations INT8 at static S_LAYER (current firmware)
  mode=dynamic : activations INT8 at per-tensor max_abs/127 (W8A8-dynamic)

Usage:
    python3 sw/ref/gpt2_quant_experiment.py --prompt "Hello" --n 12
"""

import argparse, math, sys, os
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import gpt2_generate as G   # load_model, scales, dims

D, NH, V = G.D_MODEL, G.N_HEAD, G.VOCAB
DH = D // NH


# ---- quantizers -----------------------------------------------------------
def q_static(real, s):
    q = np.clip(np.round(real / s), -128, 127).astype(np.int32)
    return q, s

def q_dyn(real):
    mx = float(np.abs(real).max())
    s = mx / 127.0 if mx > 0 else 1.0
    q = np.clip(np.round(real / s), -128, 127).astype(np.int32)
    return q, s


def matmul_real(x_real, w_i8, s_w, bias_f, mode, s_static):
    """x_real [K] float → y_real [N] float, via the chosen activation-quant mode.
    Weights always INT8 (dequant in float mode). bias_f added in float."""
    if mode == "float":
        y = x_real @ (w_i8.astype(np.float32) * s_w)
    else:
        if mode == "static":
            xq, sx = q_static(x_real, s_static)
        else:  # dynamic or dyn_kv8
            xq, sx = q_dyn(x_real)
        acc = xq @ w_i8.astype(np.int32)          # INT32 accumulate
        y = acc.astype(np.float32) * sx * s_w     # dequant
    if bias_f is not None:
        y = y + bias_f
    return y


def layer_norm(x, g_i16, b_i16, eps=1e-5):
    mu = x.mean(); var = ((x - mu) ** 2).mean()
    xhat = (x - mu) / math.sqrt(var + eps)
    return xhat * (g_i16.astype(np.float32) / 256.0) + (b_i16.astype(np.float32) / 256.0)


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


def bias_f(lw, key, s_w):
    """Recover float bias from the stored INT32 (= round(bias_f/(s_act*s_w)))."""
    bi = lw[key]
    return None if bi is None else bi.astype(np.float32) * (lw["s_act"] * s_w)


def layer_fwd(x_real, lw, mode, kc, vc, t):
    """One decoder layer (float residual stream; matmuls per `mode`).
    K/V cache kept in FLOAT to isolate the activation-quant variable."""
    s_act = lw["s_act"]
    ln1 = layer_norm(x_real, lw["ln1_gamma"], lw["ln1_beta"])
    qkv = matmul_real(ln1, lw["w_qkv"], lw["s_qkv"], bias_f(lw, "bias_qkv", lw["s_qkv"]), mode, s_act)
    q, k, v = qkv[:D], qkv[D:2*D], qkv[2*D:]
    if mode == "dyn_kv8":
        # store K/V as INT8 with per-token dynamic scales (round-trip on the grid)
        kq, sk = q_dyn(k); vq, sv = q_dyn(v)
        k = kq.astype(np.float32) * sk
        v = vq.astype(np.float32) * sv
    kc.append(k); vc.append(v)
    # multi-head attention in float over the cached history
    out = np.zeros(D, dtype=np.float32)
    Km = np.stack(kc); Vm = np.stack(vc)            # [T, D]
    for h in range(NH):
        sl = slice(h*DH, (h+1)*DH)
        sc = (Km[:, sl] @ q[sl]) / math.sqrt(DH)
        sc -= sc.max(); p = np.exp(sc); p /= p.sum()
        out[sl] = p @ Vm[:, sl]
    proj = matmul_real(out, lw["w_proj"], lw["s_proj"], bias_f(lw, "bias_proj", lw["s_proj"]), mode, s_act)
    x_real = x_real + proj
    ln2 = layer_norm(x_real, lw["ln2_gamma"], lw["ln2_beta"])
    f1 = matmul_real(ln2, lw["w_fc1"], lw["s_fc1"], bias_f(lw, "bias_fc1", lw["s_fc1"]), mode, s_act)
    f1 = gelu(f1)
    f2 = matmul_real(f1, lw["w_fc2"], lw["s_fc2"], bias_f(lw, "bias_fc2", lw["s_fc2"]), mode, s_act)
    return x_real + f2


def generate(m, prompt, n_new, mode):
    wte_f = m["wte"].astype(np.float32) * m["s_wte"]
    wpe_f = m["wpe"].astype(np.float32) * m["s_wpe"]
    lmh   = m["lm_head"]                # [D, V] int8
    s_lmh = m["s_lmh"]
    kcache = [[] for _ in range(G.N_LAYERS)]
    vcache = [[] for _ in range(G.N_LAYERS)]

    def step(tid, pos):
        x = wte_f[tid] + wpe_f[pos]
        for li, lw in enumerate(m["layers"]):
            x = layer_fwd(x, lw, mode, kcache[li], vcache[li], pos)
        return x

    for pos, t in enumerate(prompt):
        xl = step(t, pos)
    out = []
    # first token from prefill's last-position logits
    xln = layer_norm(xl, m["ln_f_gamma"], m["ln_f_beta"])
    logits = xln @ lmh.astype(np.float32)   # argmax scale-invariant
    nt = int(np.argmax(logits[:V])); out.append(nt)
    for s in range(1, n_new):
        xl = step(nt, len(prompt) + s - 1)
        xln = layer_norm(xl, m["ln_f_gamma"], m["ln_f_beta"])
        logits = xln @ lmh.astype(np.float32)
        nt = int(np.argmax(logits[:V])); out.append(nt)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="15496",
                    help="comma-separated prompt token IDs (default 15496='Hello')")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--weights-dir", default=G.WEIGHTS_DIR)
    args = ap.parse_args()

    ids = [int(x) for x in args.ids.split(",")]

    print(f"Loading {args.weights_dir} ...")
    m = G.load_model(args.weights_dir)
    print(f"Prompt tokens={ids}\n")

    # Emit IDs only (decode separately to avoid the transformers import flakiness
    # in this interpreter). Decode with:
    #   python3 -c "from transformers import GPT2Tokenizer as T; \
    #     print(T.from_pretrained('<model>').decode([...]))"
    for mode in ("float", "static", "dynamic", "dyn_kv8"):
        out = generate(m, ids, args.n, mode)
        print(f"[{mode:7s}] ids={out}")


if __name__ == "__main__":
    sys.exit(main())
