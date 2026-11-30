#!/usr/bin/env python3
"""
tokenize.py — host-side GPT-2 tokenizer (encode / decode)

Usage:
    python3 sw/ref/tokenize.py encode "Hello, world"
        → prints token IDs, one per line

    python3 sw/ref/tokenize.py decode 15496 11 995
        → prints the decoded text

    python3 sw/ref/tokenize.py encode "Hello" --xsdb
        → prints an xsdb mwr command to write token IDs to DTCM

Requires: transformers (pip install transformers)
"""

import argparse
import sys


def _load_tokenizer():
    try:
        from transformers import GPT2Tokenizer
    except ImportError:
        print('transformers not installed: pip install transformers', file=sys.stderr)
        sys.exit(1)
    vocab = '/data/claude-workspace/sonlm6/models/gpt2-124m'
    return GPT2Tokenizer.from_pretrained(vocab)


def cmd_encode(args):
    tok = _load_tokenizer()
    text = ' '.join(args.text)
    ids = tok.encode(text)
    if args.xsdb:
        # Emit xsdb commands to write tokens to DTCM 0x00100000
        base = 0x00100000
        print(f'# Encoding: {repr(text)}  ({len(ids)} tokens)')
        for i, tid in enumerate(ids):
            print(f'mwr 0x{base + i*4:08x} 0x{tid:08x}')
        print(f'mwr 0x{base + len(ids)*4:08x} 0xffffffff  ;# sentinel')
    else:
        for tid in ids:
            print(tid)


def cmd_decode(args):
    tok = _load_tokenizer()
    ids = [int(x) for x in args.ids]
    text = tok.decode(ids)
    print(text)


def main():
    p = argparse.ArgumentParser(description='GPT-2 host-side tokenizer')
    sub = p.add_subparsers(dest='cmd', required=True)

    enc = sub.add_parser('encode', help='text → token IDs')
    enc.add_argument('text', nargs='+', help='input text (quote it)')
    enc.add_argument('--xsdb', action='store_true',
                     help='emit xsdb mwr commands for loading tokens to DTCM')

    dec = sub.add_parser('decode', help='token IDs → text')
    dec.add_argument('ids', nargs='+', help='token IDs')

    args = p.parse_args()
    {'encode': cmd_encode, 'decode': cmd_decode}[args.cmd](args)


if __name__ == '__main__':
    main()
