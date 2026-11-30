#!/usr/bin/env python3
"""
quantize_weights.py — Export GPT-2 124M nn.Linear weights as INT8 symmetric .bin files.

USAGE
-----
    python3 sw/systolic/quantize_weights.py [--output-dir DIR] [--model MODEL]

OUTPUT DIRECTORY (default: /data/sonlm6/models/gpt2-124m-int8/)
-----------------------------------------------------------------
    {stem}_w.bin    — flat row-major INT8 weight matrix (rows*cols bytes)
    {stem}_s.bin    — single float32 LE scale factor (4 bytes)
    manifest.json   — array of per-tensor descriptors (name, stem, shape, scale, errors)

QUANTISATION CONVENTION (matches quantize.h)
---------------------------------------------
    scale = max(|fp32_vals|) / 127.0
    q[i]  = clamp(round(fp32[i] / scale), -128, 127)
    fp32  ≈ int8 * scale                (zero_point = 0, symmetric)

WEIGHT LAYOUT NOTE
------------------
    HuggingFace GPT-2 uses transformers.modeling_gpt2.Conv1D for its projection
    layers.  Conv1D stores weights transposed relative to nn.Linear:
        Conv1D.weight  shape  [in_features, out_features]   (= W^T in math)
        nn.Linear.weight shape [out_features, in_features]  (= W in math)

    This script saves weights AS-IS (in [in, out] order for Conv1D layers).
    Consumers calling systolic_fc_int8(K, N, a, b.data, c) must treat:
        rows = in_features  (K — accumulation depth)
        cols = out_features (N — output width, must be multiple of 32)

SKIPPED TENSORS
---------------
    - 1-D tensors (bias, LayerNorm weight/bias) -> NOW INCLUDED as float32 or Q8.8

COMPILE/RUN CHECK
-----------------
    python3 sw/systolic/quantize_weights.py --output-dir /tmp/gpt2-int8-test
"""

import argparse
import json
import os
import struct
import sys

import numpy as np

try:
    from transformers import GPT2LMHeadModel
except ImportError:
    sys.exit("ERROR: transformers not installed — run: pip install transformers")


# ---------------------------------------------------------------------------
# Quantisation helpers
# ---------------------------------------------------------------------------

def quantize_symmetric(w: np.ndarray):
    """
    Symmetric per-tensor INT8 quantisation.

    Returns (q: np.ndarray[int8], scale: float).
    """
    absmax = float(np.abs(w).max())
    scale = absmax / 127.0 if absmax > 0.0 else 1.0 / 127.0
    q = np.round(w / scale).clip(-128, 127).astype(np.int8)
    return q, scale


# ---------------------------------------------------------------------------
# Parameter name → file stem
# ---------------------------------------------------------------------------

def _stem(name: str) -> str:
    """
    Derive a short filesystem-safe stem from a HuggingFace parameter name.

    Examples:
        transformer.h.0.attn.c_proj.weight  →  layer_00_attn_c_proj
        transformer.h.11.mlp.c_fc.weight    →  layer_11_mlp_c_fc
        lm_head.weight                      →  lm_head
    """
    # transformer.h.N.xxx → layer_NN_xxx
    parts = name.split(".")
    if len(parts) >= 3 and parts[0] == "transformer" and parts[1] == "h":
        layer_idx = int(parts[2])
        # Skip transformer.h.N.
        rest = "_".join(parts[3:])
        # Remove trailing .weight, .bias
        if rest.endswith(".weight"): rest = rest[:-7]
        if rest.endswith(".bias"):   rest = rest[:-5]
        return f"layer_{layer_idx:02d}_{rest}"

    # ln_f, wte, wpe
    s = name
    if s.startswith("transformer."): s = s[12:]
    if s.endswith(".weight"): s = s[:-7]
    if s.endswith(".bias"):   s = s[:-5]
    return s.replace(".", "_")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default="/data/claude-workspace/sonlm6/models/gpt2-124m-quantized/",
                        help="Directory to write .bin files and manifest.json")
    parser.add_argument("--model", default="/data/claude-workspace/sonlm6/models/gpt2-124m",
                        help="HuggingFace model name or local path "
                             "(default: /data/claude-workspace/sonlm6/models/gpt2-124m — local safetensors)")
    args = parser.parse_args()

    out_dir = args.output_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"Loading model '{args.model}' ...")
    model = GPT2LMHeadModel.from_pretrained(args.model)
    model.eval()

    manifest = []

    for name, param in model.named_parameters():
        w = param.detach().float().numpy()
        stem = _stem(name)
        
        # Determine format based on tensor type
        if "wte" in name or "lm_head" in name:
            # Vocabulary: pad to multiple of 32
            vocab_size, d_model = w.shape if "wte" in name else w.shape[::-1]
            new_vocab = (vocab_size + 31) // 32 * 32
            if new_vocab != vocab_size:
                print(f"  Pading vocab {vocab_size} -> {new_vocab} for {name}")
                if "wte" in name:
                    w_padded = np.zeros((new_vocab, d_model), dtype=np.float32)
                    w_padded[:vocab_size, :] = w
                else:
                    # lm_head.weight is [vocab, d_model]
                    w_padded = np.zeros((new_vocab, d_model), dtype=np.float32)
                    w_padded[:vocab_size, :] = w
                w = w_padded
            
            q, scale = quantize_symmetric(w)
            w_bytes = q.tobytes()
            dtype = "int8"
        elif w.ndim == 2:
            # Normal weights
            q, scale = quantize_symmetric(w)
            w_bytes = q.tobytes()
            dtype = "int8"
        else:
            # 1D tensors (bias, layernorm)
            # Use Q8.8 (int16) for LayerNorm gamma/beta to match gpt2_layer.h
            if "ln" in name:
                q = np.round(w * 256.0).clip(-32768, 32767).astype(np.int16)
                w_bytes = q.tobytes()
                scale = 1.0 / 256.0
                dtype = "int16"
            else:
                # Other biases: keep as float32 for now or quantize
                # Actually gpt2_layer.h doesn't support bias yet.
                # I'll save them as float32 just in case.
                w_bytes = w.astype(np.float32).tobytes()
                scale = 1.0
                dtype = "float32"

        # Write data
        w_file = f"{stem}_{'bias' if name.endswith('.bias') else 'weight'}.bin"
        with open(os.path.join(out_dir, w_file), "wb") as f:
            f.write(w_bytes)

        # Write scale if applicable
        s_file = f"{stem}_{'bias' if name.endswith('.bias') else 'weight'}_s.bin"
        if dtype != "float32":
            with open(os.path.join(out_dir, s_file), "wb") as f:
                f.write(struct.pack("<f", scale))

        manifest.append({
            "name":   name,
            "stem":   stem,
            "shape":  list(w.shape),
            "scale":  scale,
            "w_file": w_file,
            "s_file": s_file if dtype != "float32" else None,
            "dtype":  dtype
        })

        print(f"  {w.shape}  {dtype}  scale={scale:.6f}  {stem}")

    # Write manifest
    manifest_path = os.path.join(out_dir, "manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print()
    print(f"[quantize_weights] {len(manifest)} tensors → {out_dir}")
    print(f"  manifest: {manifest_path}")


if __name__ == "__main__":
    main()
