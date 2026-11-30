#!/usr/bin/env python3
"""Greedy next-token prediction for an arbitrary prompt.

Produces the expected single-token output for the FPGA gpt2_inference_hardware
binary, which does greedy argmax with no sampling. Replaces the broken
`llm_ref.py --temp 0` invocation (divide-by-zero in temperature scaling).

Usage:
    python3 sw/ref/gpt2_greedy_golden.py "Hello"
"""

import argparse
import sys

import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="Prompt string (e.g. 'Hello')")
    parser.add_argument("--model", default="gpt2", help="HuggingFace model id")
    args = parser.parse_args()

    tok = GPT2Tokenizer.from_pretrained(args.model)
    model = GPT2LMHeadModel.from_pretrained(args.model).eval()

    ids = tok.encode(args.prompt, return_tensors="pt")
    with torch.no_grad():
        logits = model(ids).logits
    next_token = int(logits[0, -1, :].argmax().item())

    print(f"prompt        : {args.prompt!r}")
    print(f"prompt tokens : {ids[0].tolist()}")
    print(f"next_token    : {next_token}")
    print(f"next decoded  : {tok.decode([next_token])!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
