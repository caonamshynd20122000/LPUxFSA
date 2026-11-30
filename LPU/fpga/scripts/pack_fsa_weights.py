#!/usr/bin/env python3
"""pack_fsa_weights.py — pack a weight matrix W[K][N] into the tile layout read by fsa_wl_fc()
(sw/systolic/fsa_fc.h) on the FSA 32x32 INT8 array.

Layout: 32x32 INT8 tiles, 1024 B each, row-major inside a tile.
    tile (tj, tk) is stored at byte offset (tj * (K/32) + tk) * 1024           (outer N, inner K)
    and holds the TRANSPOSED block:  row n_l, column k_l = W[tk*32 + k_l][tj*32 + n_l]
The FSA computes C = M x S^T (M moving tile, S stationary tile), so the stationary tile has to be W^T.
This is the same layout pack_gpt2_weights.py:pack_tiled() writes.

  python3 pack_fsa_weights.py --in W.npy --out weights.bin        # W.npy: 2-D int8 array [K][N]
  python3 pack_fsa_weights.py --emit-test DIR M K N [seed]        # test vectors for fsa_fc_host_test.c
  python3 pack_fsa_weights.py --self-test                         # layout check against a naive loop
"""
import argparse
import os
import sys

import numpy as np

T = 32


def pack(W):
    """W: [K][N] int8 -> uint8 bytes, tiles in (tj, tk) order, each tile transposed to [n_l][k_l]."""
    W = np.asarray(W)
    if W.ndim != 2:
        raise ValueError("W must be 2-D [K][N]")
    if W.dtype != np.int8:
        raise ValueError("W must be int8, got %s" % W.dtype)
    K, N = W.shape
    if K % T or N % T:
        raise ValueError("K and N must be multiples of %d, got %dx%d" % (T, K, N))
    tk, tj = K // T, N // T
    # [K][N] -> [tk][k_l][tj][n_l] -> [tj][tk][n_l][k_l]
    tiles = W.reshape(tk, T, tj, T).transpose(2, 0, 3, 1)
    return np.ascontiguousarray(tiles).view(np.uint8).reshape(-1)


def naive_pack(W):
    K, N = W.shape
    out = bytearray()
    for tj in range(N // T):
        for tk in range(K // T):
            for n_l in range(T):
                for k_l in range(T):
                    out += int(W[tk * T + k_l][tj * T + n_l]).to_bytes(1, "little", signed=True)
    return bytes(out)


def self_test():
    rng = np.random.default_rng(1)
    for K, N in [(32, 32), (64, 32), (32, 96), (96, 64)]:
        W = rng.integers(-128, 128, size=(K, N)).astype(np.int8)
        a = pack(W).tobytes()
        b = naive_pack(W)
        assert a == b, "layout mismatch for %dx%d" % (K, N)
        assert len(a) == K * N
    print("self-test PASS (layout == naive loop for 4 shapes)")


def emit_test(directory, M, K, N, seed=0):
    os.makedirs(directory, exist_ok=True)
    rng = np.random.default_rng(seed)
    W = rng.integers(-128, 128, size=(K, N)).astype(np.int8)
    x = rng.integers(-128, 128, size=(M, K)).astype(np.int8)
    W.tofile(os.path.join(directory, "W.bin"))          # raw int8, row-major [K][N]
    x.tofile(os.path.join(directory, "x.bin"))          # raw int8, row-major [M][K]
    pack(W).tofile(os.path.join(directory, "packed.bin"))
    print("wrote %s  (M=%d K=%d N=%d, packed %d bytes)" % (directory, M, K, N, K * N))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp")
    ap.add_argument("--out")
    ap.add_argument("--emit-test", nargs="+", metavar=("DIR", "M_K_N_SEED"))
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.emit_test:
        d, M, K, N = a.emit_test[0], int(a.emit_test[1]), int(a.emit_test[2]), int(a.emit_test[3])
        emit_test(d, M, K, N, int(a.emit_test[4]) if len(a.emit_test) > 4 else 0)
    elif a.inp and a.out:
        pack(np.load(a.inp)).tofile(a.out)
        print("wrote", a.out)
    else:
        ap.print_help()
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
