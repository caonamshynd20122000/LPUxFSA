#!/usr/bin/env python3
"""check_wT_blob.py — check that a gpt2_weights.bin packed for the FSA (transposed 32x32 tiles) is the
old-layout blob with every weight tile transposed and nothing else changed.

  python3 fpga/scripts/check_wT_blob.py OLD.bin NEW.bin [gpt2_weights.h]

Per tensor region (offsets from the OFF_* defines of the header): identical bytes, or every 1 KB tile of NEW is
the 32x32 transpose of the same tile of OLD.  Expected for GPT-2 124M: 49 transposed regions (12 layers x 4
matrices + lm_head) and 100 identical regions.  Exit code 0 only if every region is one of the two.
"""
import os
import re
import sys

import numpy as np


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    old = np.memmap(sys.argv[1], dtype=np.uint8, mode="r")
    new = np.memmap(sys.argv[2], dtype=np.uint8, mode="r")
    hdr = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "sw", "systolic", "gpt2_weights.h")
    if old.size != new.size:
        print("FAIL: sizes differ (%d vs %d)" % (old.size, new.size))
        return 1
    text = open(hdr).read()
    offs = sorted((int(m.group(2), 16), m.group(1)) for m in re.finditer(r"define OFF_(\w+)\s+0x([0-9a-fA-F]+)", text))
    same = tiled = 0
    bad = []
    for i, (o, name) in enumerate(offs):
        end = offs[i + 1][0] if i + 1 < len(offs) else old.size
        a, b = np.array(old[o:end]), np.array(new[o:end])
        if np.array_equal(a, b):
            same += 1
            continue
        n = (end - o) // 1024 * 1024
        ta = a[:n].reshape(-1, 32, 32).transpose(0, 2, 1).reshape(-1)
        if np.array_equal(ta, b[:n]) and np.array_equal(a[n:], b[n:]):
            tiled += 1
        else:
            bad.append(name)
    print("regions: identical=%d  transposed-tiles=%d  other=%d" % (same, tiled, len(bad)))
    for n in bad[:10]:
        print("  not identical and not a tile transpose:", n)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
