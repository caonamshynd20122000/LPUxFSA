#!/usr/bin/env python3
"""
collect_calib_scales.py — Collect per-layer activation scales for INT8 calibration.

Runs a float32 GPT-2 forward pass with PyTorch hooks, measures the max absolute
activation at each transformer block output and the embedding output, then writes
sw/systolic/calib_scales.json for use by pack_gpt2_weights.py.

The calibrated scales prevent saturation in layers 2-10 where GPT-2's residual
path accumulates activations up to 2994 (vs the fixed-scale max of ±1.0).

Usage:
    python3 sw/ref/collect_calib_scales.py
    python3 sw/ref/collect_calib_scales.py --token 15496 --model /path/to/gpt2
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import GPT2LMHeadModel

MODEL_DIR = "/data/claude-workspace/sonlm6/models/gpt2-124m"
OUT_PATH  = os.path.join(os.path.dirname(__file__), "../systolic/calib_scales.json")


def collect(token: int, model_dir: str) -> dict:
    model = GPT2LMHeadModel.from_pretrained(model_dir).eval()

    acts = {}

    def hook(name):
        def fn(m, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            acts[name] = t.detach().float().squeeze().numpy()
        return fn

    model.transformer.drop.register_forward_hook(hook("embed_out"))
    for l, blk in enumerate(model.transformer.h):
        blk.register_forward_hook(hook(f"L{l}"))
    model.transformer.ln_f.register_forward_hook(hook("ln_f"))

    with torch.no_grad():
        model(torch.tensor([[token]]))

    embed_s = float(np.abs(acts["embed_out"]).max()) / 127.0
    layer_s = [float(np.abs(acts[f"L{l}"]).max()) / 127.0 for l in range(12)]
    ln_f_s  = float(np.abs(acts["ln_f"]).max()) / 127.0

    return {"embed": embed_s, "layers": layer_s, "ln_f": ln_f_s, "token": token}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--token", type=int, default=15496,
                        help="Calibration token (default: 15496 = 'Hello')")
    parser.add_argument("--model", default=MODEL_DIR)
    args = parser.parse_args()

    print(f"Collecting activation scales for token {args.token}...")
    result = collect(args.token, args.model)

    out = os.path.abspath(OUT_PATH)
    with open(out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"embed:  {result['embed']:.8f}")
    for l, s in enumerate(result["layers"]):
        print(f"layer_{l:2d}: {s:.8f}  ({s/(1/127):.1f}× vs 1/127)")
    print(f"ln_f:   {result['ln_f']:.8f}")
    print(f"\nSaved → {out}")
    print("Next: python3 sw/systolic/pack_gpt2_weights.py")


if __name__ == "__main__":
    sys.exit(main())
