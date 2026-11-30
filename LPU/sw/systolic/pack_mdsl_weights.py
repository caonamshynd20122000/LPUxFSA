#!/usr/bin/env python3
"""
pack_mdsl_weights.py — Pack Mission-DSL r6e quantized GPT-2 weights into FSA 32x32 W^T DDR4 blob + C header.

Source:  /data/anhhv14/mission_dsl_golden/data/weights/ (env: MDSL_WEIGHTS_DIR)
Outputs:
  - DDR4 blob : /data/namcv10/mission_dsl_r6e_weights_wT/mission_dsl_r6e_weights_wT.bin
  - C header  : /data/namcv10/LPU/sw/systolic/gpt2_weights_mdsl.h

Key differences handled vs stock pack_gpt2_weights.py:
  1. Zero-pads wte.weight from [50257, 768] -> [50272, 768] (multiple of 32 for FSA lm_head),
     giving the exact same 163,347,456-byte DDR4 layout and OFF_* map as gpt2_weights_wT.bin.
  2. Packs float32 biases into int32 using S_ACT_PACK = 0.001f (max |bias_i32| ~ 5.6e5 << 2^31,
     max reconstruction error < 1e-4) for dynamic-scale FSA firmware (126/126 verified).
  3. Runs a full round-trip readback check over every tensor in the written .bin blob.
"""

import json
import os
import sys
import numpy as np

SYSTOLIC_N = 32
VOCAB_REAL = 50257
VOCAB_PAD = 50272
S_ACT_PACK = 0.001  # fine per-layer scale for exact bias_f32 recovery in dynamic FSA firmware


def pack_tiled(src: np.ndarray, K: int, N: int) -> np.ndarray:
    """Pack [K, N] int8 into FSA 32x32 stationary tiles:
    tile (tj, tk) at offset (tj * tiles_k + tk) * 1024 holding W_tile^T [n_l, k_l].
    Bit-exact with pack_gpt2_weights.py:pack_tiled() and pack_fsa_weights.py:pack()."""
    assert src.dtype == np.int8, f"expected int8, got {src.dtype}"
    assert K % SYSTOLIC_N == 0 and N % SYSTOLIC_N == 0, f"bad shape ({K}, {N})"
    tiles_k = K // SYSTOLIC_N
    tiles_n = N // SYSTOLIC_N
    src_2d = src.reshape(K, N)
    # [K, N] -> [tk, 32, tj, 32] -> [tj, tk, n_l, k_l]
    tiled = src_2d.reshape(tiles_k, SYSTOLIC_N, tiles_n, SYSTOLIC_N).transpose(2, 0, 3, 1)
    return np.ascontiguousarray(tiled, dtype=np.int8).reshape(-1)


def unpack_tiled(packed: np.ndarray, K: int, N: int) -> np.ndarray:
    """Inverse of pack_tiled() for full round-trip verification."""
    tiles_k = K // SYSTOLIC_N
    tiles_n = N // SYSTOLIC_N
    t = packed.reshape(tiles_n, tiles_k, SYSTOLIC_N, SYSTOLIC_N).transpose(1, 3, 0, 2)
    return np.ascontiguousarray(t, dtype=np.int8).reshape(K, N)


def main() -> int:
    in_dir = os.environ.get(
        "MDSL_WEIGHTS_DIR",
        "/data/anhhv14/mission_dsl_golden/data/weights",
    )
    out_dir = os.environ.get(
        "MDSL_PACK_OUT_DIR",
        "/data/namcv10/mission_dsl_r6e_weights_wT",
    )
    out_bin = os.environ.get(
        "MDSL_PACK_OUT_BIN",
        os.path.join(out_dir, "mission_dsl_r6e_weights_wT.bin"),
    )
    out_h = os.environ.get(
        "MDSL_PACK_OUT_H",
        "/data/namcv10/LPU/sw/systolic/gpt2_weights_mdsl.h",
    )
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_h)), exist_ok=True)

    with open(os.path.join(in_dir, "manifest.json"), "r") as f:
        manifest = json.load(f)
    by_name = {t["name"]: t for t in manifest}

    with open(os.path.join(in_dir, "calib_scales_mission_dsl.json"), "r") as f:
        calib = json.load(f)
    embed_scale = float(calib["embed"])

    blob = bytearray()
    offsets = {}
    sizes = {}
    scales = {}
    packed_names = []

    def add_to_blob(name: str, data: np.ndarray, is_tiled: bool = False):
        while len(blob) % 64 != 0:
            blob.append(0)
        offset = len(blob)
        raw = data.tobytes()
        blob.extend(raw)
        offsets[name] = offset
        sizes[name] = len(raw)
        packed_names.append(name)
        print(f"  Packed {name:40s} offset=0x{offset:08x} size={len(raw):10d} {'(TILED)' if is_tiled else ''}")

    print(f"Packing Mission-DSL r6e weights from: {in_dir}")

    # 1. Embeddings (zero-pad wte [50257, 768] -> [50272, 768])
    t_wte = by_name["transformer.wte.weight"]
    wte_raw = np.fromfile(os.path.join(in_dir, t_wte["w_file"]), dtype=np.int8).reshape(t_wte["shape"])
    assert wte_raw.shape == (VOCAB_REAL, 768), f"unexpected wte shape {wte_raw.shape}"
    wte_pad = np.zeros((VOCAB_PAD, 768), dtype=np.int8)
    wte_pad[:VOCAB_REAL, :] = wte_raw
    add_to_blob("transformer.wte.weight", wte_pad)
    scales["transformer.wte.weight"] = float(t_wte["scale"])

    t_wpe = by_name["transformer.wpe.weight"]
    wpe_raw = np.fromfile(os.path.join(in_dir, t_wpe["w_file"]), dtype=np.int8).reshape(t_wpe["shape"])
    assert wpe_raw.shape == (1024, 768), f"unexpected wpe shape {wpe_raw.shape}"
    add_to_blob("transformer.wpe.weight", wpe_raw)
    scales["transformer.wpe.weight"] = float(t_wpe["scale"])

    # 2. Layers 0..11
    max_bias_i32 = 0
    max_bias_err = 0.0
    for l in range(12):
        for sub in ["ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias"]:
            fullname = f"transformer.h.{l}.{sub}"
            t = by_name[fullname]
            data = np.fromfile(os.path.join(in_dir, t["w_file"]), dtype=np.int16)
            assert data.shape == (768,)
            add_to_blob(fullname, data)

        for weight_sub, bias_sub in [
            ("attn.c_attn.weight", "attn.c_attn.bias"),
            ("attn.c_proj.weight", "attn.c_proj.bias"),
            ("mlp.c_fc.weight",    "mlp.c_fc.bias"),
            ("mlp.c_proj.weight",  "mlp.c_proj.bias"),
        ]:
            wname = f"transformer.h.{l}.{weight_sub}"
            bname = f"transformer.h.{l}.{bias_sub}"
            tw = by_name[wname]
            K, N = tw["shape"]
            w_raw = np.fromfile(os.path.join(in_dir, tw["w_file"]), dtype=np.int8)
            assert w_raw.size == K * N
            tiled = pack_tiled(w_raw, K, N)
            add_to_blob(wname, tiled, is_tiled=True)
            s_w = float(tw["scale"])
            scales[wname] = s_w

            tb = by_name[bname]
            assert tb["dtype"] == "float32"
            bias_f32 = np.fromfile(os.path.join(in_dir, tb["w_file"]), dtype=np.float32)
            assert bias_f32.size == N
            bgain = float(np.float32(S_ACT_PACK)) * float(np.float32(s_w))
            bias_f64 = np.round(bias_f32.astype(np.float64) / bgain)
            assert np.abs(bias_f64).max() < (2**31 - 1), f"int32 overflow on {bname}"
            bias_i32 = bias_f64.astype(np.int32)
            rec_f32 = bias_i32.astype(np.float32) * (np.float32(S_ACT_PACK) * np.float32(s_w))
            err = float(np.abs(bias_f32 - rec_f32).max())
            max_bias_i32 = max(max_bias_i32, int(np.abs(bias_i32).max()))
            max_bias_err = max(max_bias_err, err)
            add_to_blob(bname, bias_i32)

    # 3. Final LayerNorm + tied lm_head ([768, 50272] tiled W^T)
    for sub in ["ln_f.weight", "ln_f.bias"]:
        fullname = f"transformer.{sub}"
        t = by_name[fullname]
        data = np.fromfile(os.path.join(in_dir, t["w_file"]), dtype=np.int16)
        assert data.shape == (768,)
        add_to_blob(fullname, data)

    lm_kt = np.ascontiguousarray(wte_pad.T, dtype=np.int8)  # [768, 50272]
    lm_tiled = pack_tiled(lm_kt.reshape(-1), 768, VOCAB_PAD)
    add_to_blob("lm_head.weight", lm_tiled, is_tiled=True)
    scales["lm_head.weight"] = float(t_wte["scale"])

    # Write DDR4 blob
    with open(out_bin, "wb") as f:
        f.write(blob)

    # Generate C header
    with open(out_h, "w") as f:
        f.write("/* Auto-generated by pack_mdsl_weights.py (Mission-DSL r6e INT8 for FSA 32x32 W^T) */\n")
        f.write("#pragma once\n\n")
        f.write("#include <stdint.h>\n")
        f.write("#include \"gpt2_inference.h\"\n\n")
        f.write("#define GPT2_WEIGHTS_DDR_BASE 0xC0000000\n")
        f.write("#define GPT2_WEIGHTS_MODEL_TAG \"mission_dsl_r6e\"\n\n")

        for name in packed_names:
            stem = name.replace(".", "_")
            f.write(f"#define OFF_{stem:40s} 0x{offsets[name]:08x}\n")
            if name in scales:
                f.write(f"#define SCL_{stem:40s} {scales[name]:.12f}f\n")

        f.write("\n")
        f.write("static inline void gpt2_model_init_from_ddr(gpt2_model_t *m, gpt2_layer_t *layers) {\n")
        f.write("    m->n_layers = 12;\n")
        f.write("    m->layers = layers;\n")
        f.write("    m->d_model = 768;\n")
        f.write(f"    m->vocab_size = {VOCAB_PAD};       /* padded to multiple of 32 for LM-head matmul */\n")
        f.write(f"    m->real_vocab_size = {VOCAB_REAL};  /* real GPT-2 vocab; argmax excludes padding */\n")
        f.write(f"    m->scale_act = {embed_scale:.12f}f;  /* embedding output scale */\n\n")

        f.write("    m->wte = (const int8_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_wte_weight);\n")
        f.write("    m->scale_wte = SCL_transformer_wte_weight;\n")
        f.write("    m->wpe = (const int8_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_wpe_weight);\n")
        f.write("    m->scale_wpe = SCL_transformer_wpe_weight;\n")
        f.write("    m->ln_f_gamma = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_ln_f_weight);\n")
        f.write("    m->ln_f_beta  = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_ln_f_bias);\n\n")

        f.write("    m->lm_head.ddr_base = GPT2_WEIGHTS_DDR_BASE + OFF_lm_head_weight;\n")
        f.write("    m->lm_head.K = 768;\n")
        f.write(f"    m->lm_head.N = {VOCAB_PAD};\n")
        f.write("    m->lm_head.scale = SCL_lm_head_weight;\n\n")

        for l in range(12):
            f.write(f"    /* Layer {l} */\n")
            f.write(f"    layers[{l}].d_model = 768;\n")
            f.write(f"    layers[{l}].n_head = 12;\n")
            f.write(f"    layers[{l}].d_ff = 3072;\n")
            f.write(f"    layers[{l}].scale_act = {S_ACT_PACK:.12f}f;  /* fine bias_i32 packing scale */\n")

            f.write(f"    layers[{l}].w_qkv.data = (int8_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_attn_c_attn_weight);\n")
            f.write(f"    layers[{l}].w_qkv.scale = SCL_transformer_h_{l}_attn_c_attn_weight;\n")
            f.write(f"    layers[{l}].w_qkv.rows = 768; layers[{l}].w_qkv.cols = 2304;\n")

            f.write(f"    layers[{l}].w_proj.data = (int8_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_attn_c_proj_weight);\n")
            f.write(f"    layers[{l}].w_proj.scale = SCL_transformer_h_{l}_attn_c_proj_weight;\n")
            f.write(f"    layers[{l}].w_proj.rows = 768; layers[{l}].w_proj.cols = 768;\n")

            f.write(f"    layers[{l}].w_fc1.data = (int8_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_mlp_c_fc_weight);\n")
            f.write(f"    layers[{l}].w_fc1.scale = SCL_transformer_h_{l}_mlp_c_fc_weight;\n")
            f.write(f"    layers[{l}].w_fc1.rows = 768; layers[{l}].w_fc1.cols = 3072;\n")

            f.write(f"    layers[{l}].w_fc2.data = (int8_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_mlp_c_proj_weight);\n")
            f.write(f"    layers[{l}].w_fc2.scale = SCL_transformer_h_{l}_mlp_c_proj_weight;\n")
            f.write(f"    layers[{l}].w_fc2.rows = 3072; layers[{l}].w_fc2.cols = 768;\n")

            f.write(f"    layers[{l}].bias_qkv  = (const int32_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_attn_c_attn_bias);\n")
            f.write(f"    layers[{l}].bias_proj = (const int32_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_attn_c_proj_bias);\n")
            f.write(f"    layers[{l}].bias_fc1  = (const int32_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_mlp_c_fc_bias);\n")
            f.write(f"    layers[{l}].bias_fc2  = (const int32_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_mlp_c_proj_bias);\n")

            f.write(f"    layers[{l}].ln1_gamma = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_ln_1_weight);\n")
            f.write(f"    layers[{l}].ln1_beta  = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_ln_1_bias);\n")
            f.write(f"    layers[{l}].ln2_gamma = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_ln_2_weight);\n")
            f.write(f"    layers[{l}].ln2_beta  = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_ln_2_bias);\n")
            f.write(f"    gpt2_layer_init_qparams(&layers[{l}]);\n\n")

        f.write("}\n")

    # Also drop a copy of the header beside the .bin for self-contained packaging
    with open(out_h, "rb") as src_f, open(os.path.join(out_dir, "gpt2_weights_mdsl.h"), "wb") as dst_f:
        dst_f.write(src_f.read())

    # Full round-trip readback verification from disk
    print("\nRunning full round-trip readback verification...")
    disk = np.fromfile(out_bin, dtype=np.uint8)
    expected_bytes = 163347456
    assert disk.size == expected_bytes, f"size mismatch: got {disk.size}, expected {expected_bytes}"

    def slice_arr(name: str, dtype):
        off = offsets[name]
        sz = sizes[name]
        return disk[off : off + sz].view(dtype)

    # Verify wte + padding + wpe + ln_f
    wte_back = slice_arr("transformer.wte.weight", np.int8).reshape(VOCAB_PAD, 768)
    assert np.array_equal(wte_back[:VOCAB_REAL], wte_raw), "wte real rows mismatch!"
    assert np.all(wte_back[VOCAB_REAL:] == 0), "wte padding rows non-zero!"
    wpe_back = slice_arr("transformer.wpe.weight", np.int8).reshape(1024, 768)
    assert np.array_equal(wpe_back, wpe_raw), "wpe mismatch!"
    for sub in ["ln_f.weight", "ln_f.bias"]:
        nm = f"transformer.{sub}"
        ref = np.fromfile(os.path.join(in_dir, by_name[nm]["w_file"]), dtype=np.int16)
        assert np.array_equal(slice_arr(nm, np.int16), ref), f"{nm} mismatch!"

    # Verify all 12 layers
    for l in range(12):
        for sub in ["ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias"]:
            nm = f"transformer.h.{l}.{sub}"
            ref = np.fromfile(os.path.join(in_dir, by_name[nm]["w_file"]), dtype=np.int16)
            assert np.array_equal(slice_arr(nm, np.int16), ref), f"{nm} mismatch!"
        for wsub, bsub in [
            ("attn.c_attn.weight", "attn.c_attn.bias"),
            ("attn.c_proj.weight", "attn.c_proj.bias"),
            ("mlp.c_fc.weight",    "mlp.c_fc.bias"),
            ("mlp.c_proj.weight",  "mlp.c_proj.bias"),
        ]:
            wnm = f"transformer.h.{l}.{wsub}"
            bnm = f"transformer.h.{l}.{bsub}"
            K, N = by_name[wnm]["shape"]
            wref = np.fromfile(os.path.join(in_dir, by_name[wnm]["w_file"]), dtype=np.int8).reshape(K, N)
            wback = unpack_tiled(slice_arr(wnm, np.int8), K, N)
            assert np.array_equal(wback, wref), f"{wnm} unpack mismatch!"
            bref = np.fromfile(os.path.join(in_dir, by_name[bnm]["w_file"]), dtype=np.float32)
            bback_i32 = slice_arr(bnm, np.int32)
            brec = bback_i32.astype(np.float32) * (np.float32(S_ACT_PACK) * np.float32(scales[wnm]))
            assert float(np.abs(bref - brec).max()) < 1e-4, f"{bnm} bias recovery error too large!"

    # Verify lm_head (untiled back to [768, 50272] == wte_pad.T)
    lm_back = unpack_tiled(slice_arr("lm_head.weight", np.int8), 768, VOCAB_PAD)
    assert np.array_equal(lm_back, wte_pad.T), "lm_head unpack mismatch!"
    # Spot-check tile (tj=1570, tk=23) exact W^T layout against naive indexing
    lm_raw = slice_arr("lm_head.weight", np.int8)
    tile_off = (1570 * (768 // 32) + 23) * 1024
    tile_block = lm_raw[tile_off : tile_off + 1024].reshape(32, 32)
    ref_block = wte_pad.T[23 * 32 : 24 * 32, 1570 * 32 : 1571 * 32].T
    assert np.array_equal(tile_block, ref_block), "lm_head W^T tile layout check failed!"

    print(f"VERIFIED PASS:")
    print(f"  Blob       : {out_bin} ({disk.size:,} bytes — exact match to 163,347,456 B)")
    print(f"  Header     : {out_h} ({len(packed_names)} tensors)")
    print(f"  Bias stats : S_ACT_PACK={S_ACT_PACK}, max|bias_i32|={max_bias_i32:,}, max_abs_err={max_bias_err:.6e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
