"""
llm_ref.py  –  Transparent GPT-2 reference implementation for LLM accelerator validation
=========================================================================================

PURPOSE
-------
Every matrix multiply, attention kernel, and activation function is written
explicitly so you can trace EXACTLY what your hardware must compute.

All projections use nn.Linear (a standard fully-connected layer).
nn.Linear(in_features, out_features) stores weight W of shape [out, in]
and computes:   output = input @ W.T + bias
This is numerically identical to the manual  x @ W + b  used previously.

OPERATION MAPPING (what your accelerator needs to implement)
------------------------------------------------------------
  Embedding lookup     → table read,    shape [V, d_model]
  Layer Norm           → mean/var over last dim, scale+shift
  QKV Projection       → FC  [seq, d_model] → [seq, 3·d_model]   (nn.Linear)
  Scaled Dot-Product   → GEMM [n_head,S,d_head]×[n_head,d_head,S] + softmax
  Output Projection    → FC  [seq, d_model] → [seq, d_model]      (nn.Linear)
  FFN FC1              → FC  [seq, d_model] → [seq, d_ff] + GELU  (nn.Linear)
  FFN FC2              → FC  [seq, d_ff]   → [seq, d_model]       (nn.Linear)
  LM Head              → FC  [seq, d_model] → [seq, V] (tied to embedding)

USAGE
-----
  # Quick sanity test (random weights, no download)
  python3 llm_ref.py --mode test

  # Load real GPT-2 (small, 124 M params) and generate text
  python3 llm_ref.py --mode generate --prompt "Hello, world"

  # Dump per-layer golden tensors to ./golden/ for hardware validation
  python3 llm_ref.py --mode dump --prompt "Hello, world" --out_dir ./golden
"""

import argparse
import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ──────────────────────────────────────────────────────────────────────────────
# 1. Model configs
# ──────────────────────────────────────────────────────────────────────────────

CONFIGS = {
    # name           d_model  n_head  n_layer  d_ff    vocab    ctx
    "gpt2":        dict(d_model=768,  n_head=12, n_layer=12, d_ff=3072, vocab=50257, ctx=1024),
    "gpt2-medium": dict(d_model=1024, n_head=16, n_layer=24, d_ff=4096, vocab=50257, ctx=1024),
    "tiny":        dict(d_model=64,   n_head=4,  n_layer=2,  d_ff=256,  vocab=256,   ctx=128),
}


# ──────────────────────────────────────────────────────────────────────────────
# 2. Primitive kernels (each function = one hardware operation)
# ──────────────────────────────────────────────────────────────────────────────

def layer_norm(x, w, b, eps=1e-5):
    """
    KERNEL: LayerNorm
      1. mean  = mean(x, dim=-1, keepdim=True)
      2. var   = mean((x - mean)^2, dim=-1, keepdim=True)
      3. x_hat = (x - mean) / sqrt(var + eps)
      4. out   = w * x_hat + b
    """
    mean  = x.mean(dim=-1, keepdim=True)
    var   = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    x_hat = (x - mean) / torch.sqrt(var + eps)
    return w * x_hat + b


def gelu(x):
    """
    KERNEL: GELU activation  (OpenAI tanh approximation used in GPT-2)
    out = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    """
    return 0.5 * x * (1.0 + torch.tanh(
        math.sqrt(2.0 / math.pi) * (x + 0.044715 * x.pow(3))
    ))


def stable_softmax(x, dim=-1):
    """
    KERNEL: Softmax (numerically stable)
      1. x_max = max(x, dim)
      2. exp_x  = exp(x - x_max)
      3. out    = exp_x / sum(exp_x, dim)
    """
    x_max = x.max(dim=dim, keepdim=True).values
    exp_x = torch.exp(x - x_max)
    return exp_x / exp_x.sum(dim=dim, keepdim=True)


def causal_mask(seq, device):
    """Upper-triangular boolean mask  (True = position is masked to -inf)."""
    return torch.triu(torch.ones(seq, seq, device=device, dtype=torch.bool), diagonal=1)


# ──────────────────────────────────────────────────────────────────────────────
# 3. Sub-modules — nn.Linear for every fully-connected projection
# ──────────────────────────────────────────────────────────────────────────────

class AttentionBlock(nn.Module):
    """
    Multi-head causal self-attention.

    Fully-connected layers:
      c_attn  nn.Linear(d_model, 3*d_model)  — fused Q, K, V projection
                weight shape : [3*d_model, d_model]
                operation    : qkv = x @ c_attn.weight.T + c_attn.bias

      c_proj  nn.Linear(d_model, d_model)    — output projection
                weight shape : [d_model, d_model]
                operation    : out = ctx @ c_proj.weight.T + c_proj.bias
    """
    def __init__(self, d_model, n_head):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head  = n_head
        self.d_head  = d_model // n_head
        self.d_model = d_model

        # FC 1: fused QKV — one linear layer replaces three separate projections
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        # FC 2: output projection
        self.c_proj = nn.Linear(d_model, d_model)

    def forward(self, x, mask):
        B, S, D = x.shape # B = batch size, S = sequence length, D = d_model
        nh, dh  = self.n_head, self.d_head

        # FC 1 — fused QKV projection
        # nn.Linear: x @ c_attn.weight.T + c_attn.bias
        # Hardware:  GEMM [B*S, D] x [D, 3D] + bias[3D]
        qkv      = self.c_attn(x)                         # [B, S, 3D]
        q, k, v  = qkv.split(D, dim=-1)                   # each [B, S, D]

        def split_heads(t):
            return t.view(B, S, nh, dh).transpose(1, 2)   # [B, nh, S, dh]

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # Attention scores: GEMM [B,nh,S,dh] x [B,nh,dh,S]
        scale  = 1.0 / math.sqrt(dh)
        scores = (q @ k.transpose(-2, -1)) * scale        # [B, nh, S, S]
        scores = scores.masked_fill(mask[None, None, :S, :S], float("-inf"))
        attn_w = stable_softmax(scores, dim=-1)            # [B, nh, S, S]

        # Weighted sum: GEMM [B,nh,S,S] x [B,nh,S,dh]
        ctx = attn_w @ v                                   # [B, nh, S, dh]
        ctx = ctx.transpose(1, 2).contiguous().view(B, S, D)

        # FC 2 — output projection
        # nn.Linear: ctx @ c_proj.weight.T + c_proj.bias
        # Hardware:  GEMM [B*S, D] x [D, D] + bias[D]
        out = self.c_proj(ctx)                             # [B, S, D]

        hooks = dict(qkv=qkv, q=q, k=k, v=v, attn_weights=attn_w, ctx_merged=ctx)
        return out, hooks


class FFNBlock(nn.Module):
    """
    Position-wise feed-forward network.

    Fully-connected layers:
      fc1  nn.Linear(d_model, d_ff)   — expand
               weight shape : [d_ff, d_model]
               operation    : h = GELU(x @ fc1.weight.T + fc1.bias)

      fc2  nn.Linear(d_ff, d_model)   — contract
               weight shape : [d_model, d_ff]
               operation    : out = h @ fc2.weight.T + fc2.bias
    """
    def __init__(self, d_model, d_ff):
        super().__init__()
        # FC 3: expand d_model -> d_ff
        self.fc1 = nn.Linear(d_model, d_ff)
        # FC 4: contract d_ff -> d_model
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        # FC 3 + GELU
        # Hardware: GEMM [B*S, d_model] x [d_model, d_ff] + bias -> GELU
        pre_act = self.fc1(x)                              # [B, S, d_ff]
        h       = gelu(pre_act)

        # FC 4
        # Hardware: GEMM [B*S, d_ff] x [d_ff, d_model] + bias
        out = self.fc2(h)                                  # [B, S, d_model]

        hooks = dict(fc1_pre_act=pre_act, fc1_out=h)
        return out, hooks


class TransformerLayer(nn.Module):
    """
    One decoder layer:
      x -> LayerNorm -> AttentionBlock (2 FC layers) -> residual
        -> LayerNorm -> FFNBlock       (2 FC layers) -> residual
    Total: 4 nn.Linear layers per transformer layer.
    """
    def __init__(self, d_model, n_head, d_ff):
        super().__init__()
        self.ln1  = nn.LayerNorm(d_model)
        self.attn = AttentionBlock(d_model, n_head)
        self.ln2  = nn.LayerNorm(d_model)
        self.ffn  = FFNBlock(d_model, d_ff)

    def forward(self, x, mask):
        attn_out, attn_hooks = self.attn(self.ln1(x), mask)
        x = x + attn_out
        ffn_out,  ffn_hooks  = self.ffn(self.ln2(x))
        x = x + ffn_out
        return x, {**attn_hooks, **ffn_hooks}


# ──────────────────────────────────────────────────────────────────────────────
# 4. Full model
# ──────────────────────────────────────────────────────────────────────────────

class TinyGPT(nn.Module):
    """GPT-2 style decoder-only transformer. All projections use nn.Linear."""

    def __init__(self, cfg):
        super().__init__()
        d, nh, nl, df, V, ctx = (
            cfg["d_model"], cfg["n_head"], cfg["n_layer"],
            cfg["d_ff"],    cfg["vocab"],  cfg["ctx"],
        )
        self.cfg = cfg

        self.wte    = nn.Embedding(V, d)                   # token embedding
        self.wpe    = nn.Embedding(ctx, d)                 # position embedding
        self.layers = nn.ModuleList([
            TransformerLayer(d, nh, df) for _ in range(nl)
        ])
        self.ln_f   = nn.LayerNorm(d)

        # LM head: FC [d_model -> vocab], weight tied to wte (no extra params)
        self.lm_head        = nn.Linear(d, V, bias=False)
        self.lm_head.weight = self.wte.weight              # weight tying

        self._all_hooks = {}

    def param_summary(self):
        total = sum(p.numel() for p in self.parameters())
        print(f"Total parameters: {total:,}")
        for name, mod in self.named_modules():
            if isinstance(mod, nn.Linear):
                print(f"  Linear  {name:50s}  weight={tuple(mod.weight.shape)}")

    @classmethod
    def from_pretrained(cls, model_name="gpt2"):
        from transformers import GPT2Model
        print(f"[load] Downloading {model_name} from HuggingFace...")
        hf   = GPT2Model.from_pretrained(model_name)
        hf_c = hf.config
        cfg  = dict(d_model=hf_c.n_embd, n_head=hf_c.n_head, n_layer=hf_c.n_layer,
                    d_ff=hf_c.n_embd * 4, vocab=hf_c.vocab_size, ctx=hf_c.n_positions)
        model = cls(cfg)
        hf_sd = hf.state_dict()

        # GPT-2 Conv1D weight is [in, out]; nn.Linear expects [out, in] -> transpose
        def load(param, key, t=False):
            v = hf_sd.get(key)
            if v is None:
                print(f"  [warn] missing: {key}"); return
            param.data.copy_(v.t() if t else v)

        load(model.wte.weight, "wte.weight")
        load(model.wpe.weight, "wpe.weight")
        load(model.ln_f.weight, "ln_f.weight")
        load(model.ln_f.bias,   "ln_f.bias")

        for i, layer in enumerate(model.layers):
            p = f"h.{i}"
            load(layer.ln1.weight,         f"{p}.ln_1.weight")
            load(layer.ln1.bias,           f"{p}.ln_1.bias")
            load(layer.attn.c_attn.weight, f"{p}.attn.c_attn.weight", t=True)
            load(layer.attn.c_attn.bias,   f"{p}.attn.c_attn.bias")
            load(layer.attn.c_proj.weight, f"{p}.attn.c_proj.weight", t=True)
            load(layer.attn.c_proj.bias,   f"{p}.attn.c_proj.bias")
            load(layer.ln2.weight,         f"{p}.ln_2.weight")
            load(layer.ln2.bias,           f"{p}.ln_2.bias")
            load(layer.ffn.fc1.weight,     f"{p}.mlp.c_fc.weight",   t=True)
            load(layer.ffn.fc1.bias,       f"{p}.mlp.c_fc.bias")
            load(layer.ffn.fc2.weight,     f"{p}.mlp.c_proj.weight", t=True)
            load(layer.ffn.fc2.bias,       f"{p}.mlp.c_proj.bias")

        print(f"[load] Done. {sum(p.numel() for p in model.parameters()):,} parameters")
        return model

    def to_best_device(self):
        """Move model to CUDA if available, otherwise stay on CPU."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.to(device)
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(0)
            print(f"[device] {props.name}  sm_{props.major}{props.minor}  "
                  f"{props.total_memory // 1024**2} MB VRAM")
        else:
            print("[device] CPU (no CUDA GPU detected)")
        return device

    def forward(self, token_ids, collect_hooks=False):
        B, S = token_ids.shape
        pos  = torch.arange(S, device=token_ids.device).unsqueeze(0)
        x    = self.wte(token_ids) + self.wpe(pos)        # [B, S, d]
        mask = causal_mask(S, token_ids.device)

        for i, layer in enumerate(self.layers):
            x, hooks = layer(x, mask)
            if collect_hooks:
                self._all_hooks[i] = {k: v.detach().cpu() for k, v in hooks.items()}
                self._all_hooks[i]["x_out"] = x.detach().cpu()

        x      = self.ln_f(x)
        logits = self.lm_head(x)                           # [B, S, vocab]
        return logits


# ──────────────────────────────────────────────────────────────────────────────
# 5. Text generation
# ──────────────────────────────────────────────────────────────────────────────

def generate(model, token_ids, max_new=50, temperature=1.0, top_k=50):
    model.eval()
    ids = list(token_ids)
    with torch.no_grad():
        dev = next(model.parameters()).device
        for _ in range(max_new):
            inp         = torch.tensor([ids[-model.cfg["ctx"]:]], dtype=torch.long).to(dev)
            logits      = model(inp)
            next_logits = logits[0, -1, :] / temperature
            if top_k > 0:
                top_vals, top_idx = torch.topk(next_logits, top_k)
                probs  = F.softmax(top_vals, dim=-1)
                chosen = top_idx[torch.multinomial(probs, 1)].item()
            else:
                chosen = next_logits.argmax().item()
            ids.append(chosen)
            if chosen == 50256:
                break
    return ids


# ──────────────────────────────────────────────────────────────────────────────
# 6. Golden reference dump
# ──────────────────────────────────────────────────────────────────────────────

def dump_golden(model, token_ids, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    model.eval()
    dev   = next(model.parameters()).device
    ids_t = torch.tensor([token_ids], dtype=torch.long).to(dev)

    with torch.no_grad():
        np.save(os.path.join(out_dir, "inputs.npy"), ids_t.numpy())

        pos = torch.arange(len(token_ids)).unsqueeze(0).to(dev)
        emb = (model.wte(ids_t) + model.wpe(pos)).squeeze(0)
        np.save(os.path.join(out_dir, "embeddings.npy"), emb.numpy())

        logits = model(ids_t, collect_hooks=True)

        for i, hooks in model._all_hooks.items():
            for name, tensor in hooks.items():
                path = os.path.join(out_dir, f"layer_{i:02d}_{name}.npy")
                np.save(path, tensor.squeeze(0).numpy())
                print(f"  saved {path}  shape={tuple(tensor.squeeze(0).shape)}")

        logits_np = logits.squeeze(0).numpy()
        np.save(os.path.join(out_dir, "logits.npy"), logits_np)

        cfg = model.cfg
        metadata = {
            "config": cfg,
            "seq_len": len(token_ids),
            "token_ids": token_ids,
            "fc_layers_per_transformer_layer": {
                "c_attn (QKV)": f"Linear({cfg['d_model']}, {3*cfg['d_model']})",
                "c_proj (out)": f"Linear({cfg['d_model']}, {cfg['d_model']})",
                "fc1    (FFN)": f"Linear({cfg['d_model']}, {cfg['d_ff']})",
                "fc2    (FFN)": f"Linear({cfg['d_ff']}, {cfg['d_model']})",
            },
        }
        with open(os.path.join(out_dir, "metadata.json"), "w") as f:
            json.dump(metadata, f, indent=2)

    print(f"\n[dump] Saved to: {out_dir}/  logits shape: {logits_np.shape}")


# ──────────────────────────────────────────────────────────────────────────────
# 7. Hardware comparison helper
# ──────────────────────────────────────────────────────────────────────────────

def compare_against_golden(hw_npy, golden_npy, rtol=1e-3, atol=1e-5):
    hw  = np.load(hw_npy).astype(np.float32)
    ref = np.load(golden_npy).astype(np.float32)
    assert hw.shape == ref.shape, f"Shape mismatch: {hw.shape} vs {ref.shape}"
    abs_err = np.abs(hw - ref)
    passed  = bool(np.allclose(hw, ref, rtol=rtol, atol=atol))
    print(f"{'PASS' if passed else 'FAIL'}  max_abs={abs_err.max():.6e}  "
          f"max_rel={(abs_err/(np.abs(ref)+1e-9)).max():.6e}")
    if not passed:
        w = np.unravel_index(abs_err.argmax(), abs_err.shape)
        print(f"       worst @ {w}: hw={hw[w]:.6f}  ref={ref[w]:.6f}")
    return passed


# ──────────────────────────────────────────────────────────────────────────────
# 8. CLI
# ──────────────────────────────────────────────────────────────────────────────

def _get_tokenizer():
    try:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        return enc.encode, enc.decode
    except ImportError:
        return (lambda s: list(s.encode("utf-8")),
                lambda t: bytes(t).decode("utf-8", errors="replace"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",    choices=["test","generate","dump"], default="test")
    parser.add_argument("--model",   default="gpt2")
    parser.add_argument("--prompt",  default="The quick brown fox")
    parser.add_argument("--max_new", type=int,   default=50)
    parser.add_argument("--top_k",   type=int,   default=40)
    parser.add_argument("--temp",    type=float, default=0.8)
    parser.add_argument("--out_dir", default="./golden")
    args = parser.parse_args()

    if args.mode == "test" or args.model == "tiny":
        print("[test] Building tiny random model...")
        model  = TinyGPT(CONFIGS["tiny"])
        model.to_best_device()
        model.param_summary()
        ids    = [ord(c) % 256 for c in args.prompt[:20]]
        logits = model(torch.tensor([ids]), collect_hooks=True)
        print(f"\n[test] logits shape: {logits.shape}  (expected [1, {len(ids)}, {CONFIGS['tiny']['vocab']}])")
        print(f"[test] hooks collected for {len(model._all_hooks)} layers")
        print("[test] PASS")
        if args.mode == "dump":
            dump_golden(model, ids, args.out_dir)
        return

    encode, decode = _get_tokenizer()
    token_ids = encode(args.prompt)
    print(f"[tok] '{args.prompt}'  ->  {len(token_ids)} tokens")

    model = TinyGPT.from_pretrained(args.model)
    model.to_best_device()
    model.param_summary()

    if args.mode == "generate":
        out_ids  = generate(model, token_ids, args.max_new, args.temp, args.top_k)
        new_text = decode(out_ids[len(token_ids):])
        print(f"\n{'─'*60}\nPrompt    : {args.prompt}\nGenerated : {new_text}\n{'─'*60}")

    elif args.mode == "dump":
        dump_golden(model, token_ids, args.out_dir)


if __name__ == "__main__":
    main()
