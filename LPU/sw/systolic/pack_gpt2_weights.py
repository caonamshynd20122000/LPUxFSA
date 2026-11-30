#!/usr/bin/env python3
"""
pack_gpt2_weights.py — Pack quantized GPT-2 weights into a single binary blob and header.

This script takes the output of quantize_weights.py, applies tiling to matrices,
and concatenates everything into a single file for loading into DDR4.
"""

import json
import os
import struct
import numpy as np

SYSTOLIC_N = 32

def pack_tiled(src, K, N):
    """Replicate fsa_fc.h:fsa_pack_tiled in Python.

    Tile (tk, tj) is stored at (tj * tiles_k + tk) * 1024 and holds the TRANSPOSED 32x32 block
    (row n_l, column k_l = W[tk*32 + k_l][tj*32 + n_l]): the FSA computes C = M x S^T, so the
    stationary tile must be W^T.  Blobs packed before 2026-10-28 are NOT compatible."""
    tiles_k = K // SYSTOLIC_N
    tiles_n = N // SYSTOLIC_N
    dst = np.zeros((tiles_n * tiles_k * SYSTOLIC_N * SYSTOLIC_N,), dtype=np.int8)
    
    # src is expected to be [K, N] row-major
    src_2d = src.reshape(K, N)
    
    for tj in range(tiles_n):
        for tk in range(tiles_k):
            # Tile offset in bytes
            offset = (tj * tiles_k + tk) * SYSTOLIC_N * SYSTOLIC_N
            # Extract 32x32 slice
            tile = src_2d[tk*SYSTOLIC_N : (tk+1)*SYSTOLIC_N, 
                          tj*SYSTOLIC_N : (tj+1)*SYSTOLIC_N]
            dst[offset : offset + 1024] = tile.T.flatten()
            
    return dst

def main():
    # Paths are env-overridable so the header can be regenerated without
    # rewriting the real (large) blob — e.g. point OUT_BIN at a throwaway path.
    in_dir = os.environ.get(
        "GPT2_PACK_IN_DIR",
        "/data/claude-workspace/sonlm6/models/gpt2-124m-quantized/")
    out_bin = os.environ.get("GPT2_PACK_OUT_BIN",
                             os.path.join(in_dir, "gpt2_weights.bin"))
    out_h = os.environ.get("GPT2_PACK_OUT_H", "sw/systolic/gpt2_weights.h")
    
    with open(os.path.join(in_dir, "manifest.json"), "r") as f:
        manifest = json.load(f)

    import json as _json_mod
    _calib_path = os.path.join(os.path.dirname(__file__), "calib_scales.json")
    if not os.path.exists(_calib_path):
        raise FileNotFoundError(
            f"Calibration file not found: {_calib_path}\n"
            "Run: python3 sw/ref/collect_calib_scales.py to regenerate.")
    with open(_calib_path) as _cf:
        _calib = _json_mod.load(_cf)
    EMBED_SCALE = _calib["embed"]
    LAYER_SCALES = _calib["layers"]  # list of 12 floats
        
    blob = bytearray()
    offsets = {}
    scales = {}
    
    # We want to pack them in a predictable order
    # 1. wte, wpe
    # 2. layers 0..11
    # 3. ln_f, lm_head
    
    def get_tensor(name):
        for t in manifest:
            if t["name"] == name:
                return t
        return None

    packed_names = []
    
    # Helper to add to blob
    def add_to_blob(name, data, is_tiled=False):
        # Align to 64 bytes for DMA efficiency
        while len(blob) % 64 != 0:
            blob.append(0)
            
        offset = len(blob)
        blob.extend(data.tobytes())
        offsets[name] = offset
        packed_names.append(name)
        print(f"  Packed {name:40s} offset=0x{offset:08x} size={len(data.tobytes()):10d} {'(TILED)' if is_tiled else ''}")

    print("Packing weights...")
    
    # 1. Embeddings
    for name in ["transformer.wte.weight", "transformer.wpe.weight"]:
        t = get_tensor(name)
        with open(os.path.join(in_dir, t["w_file"]), "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.int8)
        add_to_blob(name, data)
        scales[name] = t["scale"]

    # 2. Layers
    for l in range(12):
        # LayerNorms (Q8.8 int16)
        for sub in ["ln_1.weight", "ln_1.bias", "ln_2.weight", "ln_2.bias"]:
            fullname = f"transformer.h.{l}.{sub}"
            t = get_tensor(fullname)
            with open(os.path.join(in_dir, t["w_file"]), "rb") as f:
                data = np.frombuffer(f.read(), dtype=np.int16)
            add_to_blob(fullname, data)
            
        # Matrices (TILED int8) + INT32 biases pre-scaled to accumulator space
        S_ACT = LAYER_SCALES[l]  # calibrated per-layer output scale
        for weight_sub, bias_sub in [
            ("attn.c_attn.weight", "attn.c_attn.bias"),
            ("attn.c_proj.weight", "attn.c_proj.bias"),
            ("mlp.c_fc.weight",    "mlp.c_fc.bias"),
            ("mlp.c_proj.weight",  "mlp.c_proj.bias"),
        ]:
            wname = f"transformer.h.{l}.{weight_sub}"
            bname = f"transformer.h.{l}.{bias_sub}"
            t = get_tensor(wname)
            with open(os.path.join(in_dir, t["w_file"]), "rb") as f:
                data = np.frombuffer(f.read(), dtype=np.int8)
            K, N = t["shape"]
            tiled = pack_tiled(data, K, N)
            add_to_blob(wname, tiled, is_tiled=True)
            scales[wname] = t["scale"]

            # Pack bias as INT32: bias_i32[k] = round(bias_f32[k] / (S_ACT * s_w))
            bt = get_tensor(bname)
            if bt is not None and bt["dtype"] == "float32":
                with open(os.path.join(in_dir, bt["w_file"]), "rb") as f:
                    bias_f32 = np.frombuffer(f.read(), dtype=np.float32)
                s_w = t["scale"]
                bias_i32 = np.round(bias_f32 / (S_ACT * s_w)).astype(np.int32)
                add_to_blob(bname, bias_i32)
                print(f"    bias {bias_sub}: max|b|={np.abs(bias_f32).max():.4f} → int32 max={np.abs(bias_i32).max()}")

    # 3. Final
    # ln_f
    for sub in ["ln_f.weight", "ln_f.bias"]:
        fullname = f"transformer.{sub}"
        t = get_tensor(fullname)
        with open(os.path.join(in_dir, t["w_file"]), "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.int16)
        add_to_blob(fullname, data)

    # lm_head
    t = get_tensor("lm_head.weight")
    if t is None:
        print("  lm_head.weight not found, using transformer.wte.weight (tied)")
        t = get_tensor("transformer.wte.weight")
        
    if t:
        with open(os.path.join(in_dir, t["w_file"]), "rb") as f:
            data = np.frombuffer(f.read(), dtype=np.int8)
        # HuggingFace lm_head.weight (or wte) is [vocab, d_model] = [out, in].
        # We need [d_model, vocab] = [K, N].
        V, D = t["shape"]
        data_2d = data.reshape(V, D)
        data_kt = data_2d.T # [D, V]
        tiled = pack_tiled(data_kt.flatten(), D, V)
        add_to_blob("lm_head.weight", tiled, is_tiled=True)
        scales["lm_head.weight"] = t["scale"]
    else:
        print("  ERROR: Could not find lm_head or wte weights!")

    # Write blob
    with open(out_bin, "wb") as f:
        f.write(blob)
        
    # Generate header
    with open(out_h, "w") as f:
        f.write("/* Auto-generated by pack_gpt2_weights.py */\n")
        f.write("#pragma once\n\n")
        f.write("#include <stdint.h>\n")
        f.write("#include \"gpt2_inference.h\"\n\n")
        f.write("#define GPT2_WEIGHTS_DDR_BASE 0xC0000000\n\n")
        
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
        f.write("    m->vocab_size = 50272;       /* padded to multiple of 32 for LM-head matmul */\n")
        f.write("    m->real_vocab_size = 50257;  /* real GPT-2 vocab; argmax excludes padding */\n")
        f.write(f"    m->scale_act = {EMBED_SCALE:.12f}f;  /* embedding output scale */\n\n")
        
        f.write("    m->wte = (const int8_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_wte_weight);\n")
        f.write("    m->scale_wte = SCL_transformer_wte_weight;\n")
        f.write("    m->wpe = (const int8_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_wpe_weight);\n")
        f.write("    m->scale_wpe = SCL_transformer_wpe_weight;\n")
        f.write("    m->ln_f_gamma = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_ln_f_weight);\n")
        f.write("    m->ln_f_beta  = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_ln_f_bias);\n\n")
        
        f.write("    m->lm_head.ddr_base = GPT2_WEIGHTS_DDR_BASE + OFF_lm_head_weight;\n")
        f.write("    m->lm_head.K = 768;\n")
        f.write("    m->lm_head.N = 50272;\n")
        f.write("    m->lm_head.scale = SCL_lm_head_weight;\n\n")
        
        for l in range(12):
            f.write(f"    /* Layer {l} */\n")
            f.write(f"    layers[{l}].d_model = 768;\n")
            f.write(f"    layers[{l}].n_head = 12;\n")
            f.write(f"    layers[{l}].d_ff = 3072;\n")
            f.write(f"    layers[{l}].scale_act = {LAYER_SCALES[l]:.12f}f;\n")
            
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
            
            # Biases (NULL if not packed)
            for bfield, btensor in [
                ("bias_qkv",  f"transformer.h.{l}.attn.c_attn.bias"),
                ("bias_proj", f"transformer.h.{l}.attn.c_proj.bias"),
                ("bias_fc1",  f"transformer.h.{l}.mlp.c_fc.bias"),
                ("bias_fc2",  f"transformer.h.{l}.mlp.c_proj.bias"),
            ]:
                bstem = btensor.replace(".", "_")
                if btensor in offsets:
                    f.write(f"    layers[{l}].{bfield} = (const int32_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_{bstem});\n")
                else:
                    f.write(f"    layers[{l}].{bfield} = (const int32_t *)0;\n")

            f.write(f"    layers[{l}].ln1_gamma = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_ln_1_weight);\n")
            f.write(f"    layers[{l}].ln1_beta  = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_ln_1_bias);\n")
            f.write(f"    layers[{l}].ln2_gamma = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_ln_2_weight);\n")
            f.write(f"    layers[{l}].ln2_beta  = (int16_t *)(GPT2_WEIGHTS_DDR_BASE + OFF_transformer_h_{l}_ln_2_bias);\n")
            # PR2: derive integer requant multipliers (rq_*) from the weight scales.
            f.write(f"    gpt2_layer_init_qparams(&layers[{l}]);\n\n")

        f.write("}\n")
        
    print(f"\nDone! Packed {len(packed_names)} tensors into {out_bin}")
    print(f"Header generated: {out_h}")

if __name__ == "__main__":
    main()
