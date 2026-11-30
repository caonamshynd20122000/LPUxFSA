import os
try:
    import torch
except ImportError:
    torch = None
import numpy as np
import fsa as F
import argparse
from fa_ref import *
from fsa.tensor import MTile, ATile, STile

@F.kernel
def scaled_dot_product_attention_2pass(Q: MTile, K: MTile, V_t: MTile, br: int, bc: int, causal: bool) -> MTile:
    """
    2-Pass K-Tiling Attention Kernel for d_head = 2 * bc (e.g. d=64 on 32x32 array).
    Splits Q, K, V into two halves along d:
      Pass 1: S0 = Q0 @ K0^T -> saved to AccRAM
      Pass 2: S = S0 + Q1 @ K1^T, rowmax & exp2 PWL in PEs, rowsum to L
      Value:  O0 = P @ V0, O1 = P @ V1
      Norm:   O0 = O0 / L, O1 = O1 / L
    """
    assert (len(Q.shape), len(K.shape), len(V_t.shape)) == (2, 2, 2)
    seq_q, d = Q.shape
    seq_k, dk = K.shape
    dv, seq_v = V_t.shape
    assert d == dk and d == dv and seq_k == seq_v
    assert d == 2 * bc, f"2-pass attention requires d == 2 * bc, got d={d}, bc={bc}"

    acc_dtype = F.int32 if F.get_config().e_type in (F.int8, "int8") else F.fp32
    O_t: MTile = F.alloc_mem((d, seq_q), acc_dtype)

    # Split O_t into top and bottom halves (each bc, seq_q)
    O0_t, O1_t = O_t.split(bc, dim=-2)
    O0_t_BLOCKS = O0_t.split(br, dim=-1)
    O1_t_BLOCKS = O1_t.split(br, dim=-1)

    Q_BLOCKS = Q.split(br, dim=-2)      # each [br, d]
    K_BLOCKS = K.split(bc, dim=-2)      # each [bc, d]
    # Split V_t along d dimension first so blocks remain contiguous
    V0_t, V1_t = V_t.split(bc, dim=-2)  # each [bc, seq_v]
    V0_t_BLOCKS = V0_t.split(bc, dim=-1)  # each [bc, bc]
    V1_t_BLOCKS = V1_t.split(bc, dim=-1)  # each [bc, bc]

    # SPAD tiles: 6 tiles = 6144 B (Q0, Q1, K0, K1, V0, V1) fitting exact SPAD capacity
    Q0_tile = F.alloc_spad((br, bc))
    Q1_tile = F.alloc_spad((br, bc))
    K0_tile = F.alloc_spad((bc, bc))
    K1_tile = F.alloc_spad((bc, bc))
    V0_t_tile = F.alloc_spad((bc, bc))
    V1_t_tile = F.alloc_spad((bc, bc))

    # AccRAM buffers
    S0_tile = F.alloc_accumulator((bc, br))
    L_tile = F.alloc_accumulator((1, br))
    O0_t_tile = F.alloc_accumulator((bc, br))
    O1_t_tile = F.alloc_accumulator((bc, br))

    sem_q0 = F.Semaphore(id=0, n=2)
    sem_q1 = F.Semaphore(id=1, n=2)
    sem_k0 = F.Semaphore(id=2, n=2)
    sem_k1 = F.Semaphore(id=3, n=2)
    sem_v0 = F.Semaphore(id=4, n=2)
    sem_v1 = F.Semaphore(id=5, n=2)
    sem_o0 = F.Semaphore(id=6, n=2)
    sem_o1 = F.Semaphore(id=7, n=2)

    for i, Q_i in enumerate(Q_BLOCKS):
        Q0_i, Q1_i = Q_i.split(bc, dim=-1)
        Q0_tile_rev = Q0_tile.reverse(dim=0)
        Q1_tile_rev = Q1_tile.reverse(dim=0)

        for j, K_j in enumerate(K_BLOCKS):
            if causal and j > i:
                break
            is_first_iter = (j == 0)

            K0_j, K1_j = K_j.split(bc, dim=-1)
            V0_t_j = V0_t_BLOCKS[j]
            V1_t_j = V1_t_BLOCKS[j]

            # Pass 1: S0 = Q0 @ K0^T
            F.load_tile(Q0_i, Q0_tile, sem_q0)
            F.mx_load_stationary(Q0_tile_rev, sem_q0)
            F.load_tile(K0_j, K0_tile, sem_k0)
            F.mx_attn_score_pre(K0_tile, S0_tile, sem_k0)

            # Pass 2: S = S0 + Q1 @ K1^T, softmax -> P in PEs, rowsum to L
            F.load_tile(Q1_i, Q1_tile, sem_q1)
            F.mx_load_stationary(Q1_tile_rev, sem_q1, waitPrevAcc=True)
            F.load_tile(K1_j, K1_tile, sem_k1)
            F.mx_attn_score(K1_tile, L_tile, accumulate=True, sem=sem_k1,
                            causal=(causal and i == j), s0=S0_tile, waitPrevAcc=True)

            # Value phase: O0 = P @ V0, O1 = P @ V1
            F.load_tile(V0_t_j, V0_t_tile, sem_v0)
            F.mx_attn_value(V0_t_tile, O0_t_tile, not is_first_iter, sem_v0, waitPrevAcc=True)

            F.load_tile(V1_t_j, V1_t_tile, sem_v1)
            F.mx_attn_value(V1_t_tile, O1_t_tile, not is_first_iter, sem_v1, waitPrevAcc=True)

        # Normalize with LSE sum
        F.mx_reciprocal(L_tile, None)
        F.mx_attn_lse_norm(O0_t_tile, sem_o0, aq=False, rl=True)
        F.store_tile(O0_t_tile, O0_t_BLOCKS[i], sem_o0)

        F.mx_attn_lse_norm(O1_t_tile, sem_o1, aq=False, rl=True)
        F.store_tile(O1_t_tile, O1_t_BLOCKS[i], sem_o1)

    F.fence(mx=True, dma=True, stop=True)
    return O_t

@F.kernel
def scaled_dot_product_attention(Q: MTile, K: MTile, V_t: MTile, br: int, bc: int, causal: bool) -> MTile:
    assert (len(Q.shape), len(K.shape), len(V_t.shape)) == (2, 2, 2)
    seq_q, d = Q.shape
    seq_k, dk = K.shape
    dv, seq_v = V_t.shape
    assert d == dk and d == dv and seq_k == seq_v
    assert bc == d, "FSA requires bc == d"
    
    acc_dtype = F.int32 if F.get_config().e_type in (F.int8, "int8") else F.fp32
    O_t: MTile = F.alloc_mem((d, seq_q), acc_dtype)
    Q_BLOCKS = Q.split(br, dim=-2) # [br, d]
    K_BLOCKS = K.split(bc, dim=-2) # [bc, d]
    V_t_BLOCKS = V_t.split(bc, dim=-1) # [d, bc]
    O_t_BLOCKS = O_t.split(br, dim=-1) # [d, br]

    # [Br, d]
    Q_tiles = [F.alloc_spad((br, d)) for _ in range(2)]
    # log exp sum [1, Br]
    L_tile = F.alloc_accumulator((1, br))
    # [d, Br]
    O_t_tile = F.alloc_accumulator((d, br))

    # double-buffer KV
    K_tiles = [F.alloc_spad((bc, d)) for _ in range(2)]
    V_t_tiles = [F.alloc_spad((d, bc)) for _ in range(2)]

    sem_q_lst = [F.Semaphore(id=0, n=2), F.Semaphore(id=1, n=2)]
    sem_k_lst = [F.Semaphore(id=2, n=2), F.Semaphore(id=3, n=2)]
    sem_v_lst = [F.Semaphore(id=4, n=2), F.Semaphore(id=5, n=2)]
    sem_o = F.Semaphore(id=6, n=2)

    for i, Q_i in enumerate(Q_BLOCKS):
        Q_tile = Q_tiles[i % 2]
        sem_q = sem_q_lst[i % 2]
        Q_tile_rev = Q_tile.reverse(dim=0)
        F.load_tile(Q_i, Q_tile, sem_q)
        for j, (K_j, V_t_j) in enumerate(zip(K_BLOCKS, V_t_BLOCKS)):
            if causal:
                is_last_iter = j == i
                if j > i:
                    break
            else:
                is_last_iter = j == len(K_BLOCKS) - 1

            is_first_iter = j == 0
            buffer = j % 2
            K_tile, V_t_tile = K_tiles[buffer], V_t_tiles[buffer]
            sem_k, sem_v = sem_k_lst[buffer], sem_v_lst[buffer]

            F.mx_load_stationary(Q_tile_rev, sem_q, aq=is_first_iter, rl=is_last_iter)

            F.load_tile(K_j, K_tile, sem_k)
            F.mx_attn_score(K_tile, L_tile, not is_first_iter, sem_k, causal and i == j)

            F.load_tile(V_t_j, V_t_tile, sem_v)
            F.mx_attn_value(V_t_tile, O_t_tile, not is_first_iter, sem_v)
        
        # End inner loop
        F.mx_reciprocal(L_tile, None)
        F.mx_attn_lse_norm(O_t_tile, sem_o, aq=False, rl=True)
        F.store_tile(O_t_tile, O_t_BLOCKS[i], sem_o)
    F.fence(mx=True, dma=True, stop=True)
    return O_t

@F.kernel
def standalone_gemm(A: MTile, B: MTile, C: MTile, rows: int, cols: int) -> MTile:
    """
    Computes standalone matrix multiplication D = A @ B using systolic array.
    """
    acc_dtype = F.int32 if F.get_config().e_type in (F.int8, "int8") else F.fp32
    D_t: MTile = F.alloc_mem((cols, rows), acc_dtype)

    A_tile = F.alloc_spad((cols, rows))
    B_tile = F.alloc_spad((rows, cols))
    D_tile = F.alloc_accumulator((cols, rows))

    sem_a = F.Semaphore(id=0, n=2)
    sem_b = F.Semaphore(id=1, n=2)

    A_tile_rev = A_tile.reverse(dim=0)

    # 1. Load stationary matrix A into SPAD then PEs
    F.load_tile(A, A_tile, sem_a)
    F.mx_load_stationary(A_tile_rev, sem_a, aq=True, rl=True)

    # 2. Load moving matrix B into SPAD
    F.load_tile(B, B_tile, sem_b)

    # 3. Execute GEMM
    F.mx_gemm(B_tile, D_tile, sem_b)

    # 4. Pipeline barrier: wait for Matrix Engine computation to drain
    F.fence(mx=True, dma=True, stop=False)

    # 5. Store result matrix D back to DRAM
    F.store_tile(D_tile, D_t, sem=None)
    F.fence(mx=True, dma=True, stop=True)
    return D_t

def ref_pyeasyfloat(Q_np: np.ndarray, K_np: np.ndarray, V_np: np.ndarray, br: int, bc: int, causal: bool, verbose: bool) -> np.ndarray:
    assert not causal, "PyEasyFloat reference does not support causal attention yet"
    row_blocks = Q_np.shape[0] // br
    col_blocks = K_np.shape[0] // bc
    d = Q_np.shape[-1]
    Q_BLOCKS = np.split(Q_np, row_blocks, axis=-2)
    K_BLOCKS = np.split(K_np, col_blocks, axis=-2)
    V_BLOCKS = np.split(V_np, col_blocks, axis=-2)
    backend = PyEasyFloatBackend()
    res = []
    for i, Q_i in enumerate(Q_BLOCKS):
        PrevO = np.full((br, d), np.float32(0))
        PrevRowMax = np.full((br, 1), np.float32(-np.inf))
        PrevRowSum = np.full((br, 1), np.float32(0))
        for j, (K_j, V_j) in enumerate(zip(K_BLOCKS, V_BLOCKS)):
            tile = FlashAttentionTile(
                Q_i, K_j, V_j,
                PrevRowMax, PrevRowSum, PrevO,
                mul_ew=5, mul_mw=10,
                acc_ew=8, acc_mw=23,
                backend=backend
            )
            if verbose:
                print(str(tile))
            PrevRowMax = tile.AccRowMaxS
            PrevRowSum = tile.AccRowSum
            PrevO = tile.AccO
        res.append(mat_to_numpy_array(tile.NormO))
    return np.concatenate(res, axis=0)

def ref_int8_hw(Q_in: np.ndarray, K_in: np.ndarray, V_in: np.ndarray, is_causal: bool) -> np.ndarray:
    """
    Bit-accurate software reference matching FSA INT8 hardware:
      - 2-pass K-tiling with int32 partial sums
      - Fixed-point Q1.7 attention scale: round(log2(e) / sqrt(d) * 128)
      - Piecewise-linear (PWL) base-2 exp2 with 16 segments over [-16.0, 0.0]
      - Probability quantized to int8 in [0, 127]
      - Pipeline integer reciprocal (2^24 // L) and fixed-point normalization (>> 24)
    """
    dim = Q_in.shape[-1]
    S = Q_in.astype(np.int64) @ K_in.astype(np.int64).T
    if is_causal:
        mask = np.triu(np.ones_like(S, dtype=bool), k=1)
        S[mask] = -2147483648

    # 1. Row max
    m = np.max(S, axis=-1, keepdims=True)
    diff = S - m

    # 2. Q1.7 Scale factor matching hardware: round(log2(e) / sqrt(dim) * 128)
    scale = int(round(1.0 / (np.log(2.0) * np.sqrt(dim)) * 128))
    s1_raw = diff * scale
    s1_clamped = np.clip(s1_raw, -2048, 0)

    # 3. 16-piece PWL base-2 exp2 matching Int8ArithmeticImpl
    exp2_intercepts = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768,
                       65536, 131072, 262144, 524288, 1048576, 2097152, 4194304, 8388608]
    exp2_slopes = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 2, 4, 8, 16, 32, 64]

    u = s1_clamped + 2048
    k_raw = u >> 7
    frac_raw = u & 127

    k = np.where(k_raw == 16, 15, k_raw & 15)
    frac = np.where(k_raw == 16, 128, frac_raw)

    intercept = np.array([exp2_intercepts[ki] for ki in k.flatten()]).reshape(k.shape)
    slope = np.array([exp2_slopes[ki] for ki in k.flatten()]).reshape(k.shape)

    pwl_raw = intercept + ((frac * slope) << 10)
    pwl = np.clip(pwl_raw, 0, 1 << 24)

    p_shifted = (pwl + (1 << 16)) >> 17
    P = np.clip(p_shifted, 0, 127).astype(np.int32)

    # 4. Row sum
    L = np.sum(P, axis=-1, keepdims=True)

    # 5. Value multiply
    O_raw = P @ V_in.astype(np.int32)

    # 6. Reciprocal & Norm
    s = (1 << 24) // np.maximum(1, L)
    O = (s * O_raw) >> 24
    return O

def ref_numpy(Q_in, K_in, V_in, is_causal):
    dim = Q_in.shape[-1]
    s = (Q_in.astype(np.float64) @ K_in.astype(np.float64).T) / np.sqrt(dim)
    if is_causal:
        mask = np.triu(np.ones_like(s, dtype=bool), k=1)
        s[mask] = -1e9
    e = np.exp(s - np.max(s, axis=-1, keepdims=True))
    p = e / np.sum(e, axis=-1, keepdims=True)
    return p @ V_in.astype(np.float64)

def ref_torch(Q_np: np.ndarray, K_np: np.ndarray, V_np: np.ndarray, causal: bool) -> np.ndarray:
    if torch is None:
        raise ImportError("PyTorch is not installed in the current environment")
    Q_torch = torch.from_numpy(Q_np).float() if Q_np.dtype == np.int8 else torch.from_numpy(Q_np)
    K_torch = torch.from_numpy(K_np).float() if K_np.dtype == np.int8 else torch.from_numpy(K_np)
    V_torch = torch.from_numpy(V_np).float() if V_np.dtype == np.int8 else torch.from_numpy(V_np)
    O_torch = torch.nn.functional.scaled_dot_product_attention(Q_torch, K_torch, V_torch, is_causal=causal)
    return O_torch.numpy()

def generate_matrix(shape, seed=None) -> np.ndarray:
    if seed is not None:
        np.random.seed(seed)
    base = np.random.normal(loc=0.0, scale=1.0, size=shape)
    mask = np.random.binomial(n=1, p=0.001, size=shape)
    noise = np.random.normal(loc=0.0, scale=10.0, size=shape)
    return base + noise * mask

def main(
        seq_q: int, seq_kv: int, d: int, br: int, bc: int, seed: int,
        engine: F.engine.BaseEngine,
        causal: bool = False,
        diff_easyfloat: bool = False,
        easyfloat_verbose: bool = False,
        run_gemm: bool = False
    ):
    cfg = F.get_config()
    is_int8 = (cfg.e_type in (F.int8, "int8"))

    if is_int8:
        np.random.seed(seed)
        # Scaled INT8 distribution matching real LayerNorm/PTQ activations
        # std ~ 3.0 keeps dot-product delta within the hardware PWL dynamic range [-16.0, 0.0]
        Q_np = np.clip(np.round(np.random.normal(loc=0.0, scale=3.0, size=(seq_q, d))), -16, 16).astype(np.int8)
        K_np = np.clip(np.round(np.random.normal(loc=0.0, scale=3.0, size=(seq_kv, d))), -16, 16).astype(np.int8)
        V_np = np.random.randint(-64, 64, size=(seq_kv, d), dtype=np.int8)
        print(f"[FSA] Running mode: INT8 (Array {cfg.sa_rows}x{cfg.sa_cols})")
    else:
        Q_np = generate_matrix((seq_q, d), seed=seed).astype(np.float16)
        K_np = generate_matrix((seq_kv, d), seed=seed).astype(np.float16)
        V_np = generate_matrix((seq_kv, d), seed=seed).astype(np.float16)
        print(f"[FSA] Running mode: FP16 (Array {cfg.sa_rows}x{cfg.sa_cols})")

    impls = {}
    if engine:
        Q = F.from_numpy(Q_np)
        K = F.from_numpy(K_np)
        V_t = F.from_numpy(V_np.T)
        
        if run_gemm:
            print("[FSA] Running standalone GEMM: ones @ identity (expected all ones)...")
            
            Q_np = np.ones((br, bc), dtype=np.int8)
            K_np = np.eye(bc, dtype=np.int8)
            
            Q = F.from_numpy(Q_np)
            K_T = F.from_numpy(K_np.T)

            D_t = engine.execute(standalone_gemm(Q, K_T, None, br, bc))
            O = F.to_numpy(D_t).T
            expected = Q_np.astype(np.int64) @ K_np.astype(np.int64).T

            print("\n================== GEMM ALL-ONES TEST RESULT ==================")
            print(f"Output shape: {O.shape}")
            print(O)
            print("Expected (all 1):")
            print(expected)
            print("Match:", np.array_equal(O, expected))
        else:
            if d == bc:
                O_t = engine.execute(scaled_dot_product_attention(Q, K, V_t, br, bc, causal))
            elif d == 2 * bc:
                O_t = engine.execute(scaled_dot_product_attention_2pass(Q, K, V_t, br, bc, causal))
            else:
                raise ValueError(f"Unsupported head dimension d={d} for bc={bc}. Expected bc or 2*bc.")
            O = F.to_numpy(O_t).T
            impls['FSA'] = O

    if not run_gemm:
        if diff_easyfloat:
            print("Comparing with PyEasyFloat...")
            if easyfloat_verbose:
                print("PyEasyFloat verbose mode enabled.")
            O_pyeasyfloat = ref_pyeasyfloat(Q_np, K_np, V_np, br, bc, causal, easyfloat_verbose)
            impls['PyEasyFloat'] = O_pyeasyfloat

        print(f"\n[FSA] Execution completed successfully! Output shape: {O.shape}, dtype: {O.dtype}")
        print("Sample output (first 4x4 block):\n", O[:4, :4])

        if torch is not None:
            try:
                print("Comparing with Torch...")
                O_torch = ref_torch(Q_np, K_np, V_np, causal)
                compare_matrices(('torch', O_torch), impls)
            except Exception as e:
                print(f"[Warning] Torch reference comparison skipped: {e}")
        else:
            if is_int8:
                print("Comparing with Bit-Accurate INT8 Reference (PWL + Fixed-Point HW Model)...")
                O_int8_ref = ref_int8_hw(Q_np, K_np, V_np, causal)
                print("Sample INT8 HW reference (first 4x4 block):\n", O_int8_ref[:4, :4])
                compare_matrices(('INT8_HW_Ref', O_int8_ref), impls)

            print("Comparing with Float64 NumPy reference (Ideal Softmax)...")
            O_np_ref = ref_numpy(Q_np, K_np, V_np, causal)
            print("Sample NumPy reference (first 4x4 block):\n", O_np_ref[:4, :4])
            compare_matrices(('numpy_float64', O_np_ref), impls)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seq_q', type=int, default=4, help='Sequence length for query')
    parser.add_argument('--seq_kv', type=int, default=4, help='Sequence length for key/value')
    parser.add_argument('--d', type=int, default=None, help='Head dimension d (default: sa_rows, or 2*sa_rows=64 for 2-pass)')
    parser.add_argument('--seed', type=int, default=0, help='Random seed for matrix generation')
    parser.add_argument('--causal', action='store_true', default=False, help='Whether to run causal attention')
    parser.add_argument('--config', type=str, default='FSA4X4Fp16Config', help='Chisel generation config')
    parser.add_argument('--engine', type=str, default='Verilator', choices=['Verilator', 'FPGA'])
    parser.add_argument('--build_dir', type=str, default=None)
    parser.add_argument('--output_dir', type=str, default='/tmp', help='Output directory')
    parser.add_argument('--diff', action='store_true', help='Compare result with PyEasyFloat')
    parser.add_argument('--diff_verbose', action='store_true', help='Enable verbose mode for PyEasyFloat')
    parser.add_argument('--diff_only', action='store_true', help='Only run PyEasyFloat, skip real hardware execution')
    parser.add_argument('--gemm', action='store_true', help='Run standalone all-ones GEMM test')
    parser.add_argument('--simulator_bin', type=str, default=None, help='[VerilatorOnly] Path to the simulator binary')
    parser.add_argument('--vcdfile', type=str, default=None, help='[VerilatorOnly] Path to the VCD file')
    parser.add_argument('--numactl', type=str, default=None, help='[VerilatorOnly] Command to run the simulator with NUMA control')
    parser.add_argument('--max_cycles', type=int, default=0, help='[VerilatorOnly] Maximum number of cycles to run the simulation')
    args = parser.parse_args()

    if args.build_dir is None:
        build_dir = os.path.join('..', '..', '..', 'sims', 'verilator')
    else:
        build_dir = args.build_dir
    long_name = 'chipyard.harness.TestHarness.' + args.config
    config_file = os.path.join(
        build_dir, 'generated-src', long_name,
        long_name + '.FSAConfig.json'
    )

    if args.diff_only:
        engine = None
    elif args.engine == 'Verilator':

        if args.simulator_bin is not None:
            simulator_bin = args.simulator_bin
        else:
            simulator_bin = os.path.join(build_dir, 'simulator-chipyard.harness-' + args.config + '-debug')
            if not os.path.isfile(simulator_bin):
                simulator_bin = os.path.join(build_dir, 'simulator-chipyard.harness-' + args.config)
        if os.path.isfile(simulator_bin):
            print(f"Using simulator binary: {simulator_bin}")
        else:
            raise FileNotFoundError(f"Simulator binary not found: {simulator_bin}")

        engine = F.VerilatorSimulator(
            simulator_bin,
            vcdfile=args.vcdfile,
            output_dir=args.output_dir,
            max_cycles=args.max_cycles,
            numactl_cmd=args.numactl
        )
    elif args.engine == 'FPGA':
        if args.build_dir is None:
            build_dir = os.path.join('..', '..', '..', 'fpga')
        else:
            build_dir = args.build_dir
        long_name = 'chipyard.fpga.u55c.U55CFPGATestHarness.' + args.config
        config_file = os.path.join(
            build_dir, 'generated-src', long_name,
            long_name + '.FSAConfig.json'
        )
        engine = F.FPGA()
    else:
        assert f"{args.engine} is not supported yet."


    if not os.path.isfile(config_file):
        print(f"Warning: Config file not found: {config_file}. Using default FSA config.")
    else:
        print(f"Loading config from: {config_file}")
        F.init(config_file)
        cfg = F.get_config()

    head_d = args.d if args.d is not None else cfg.sa_rows
    main(
        args.seq_q, args.seq_kv,
        d=head_d, br=cfg.sa_cols, bc=cfg.sa_rows, seed=args.seed,
        engine=engine,
        causal=args.causal,
        diff_easyfloat=args.diff, easyfloat_verbose=args.diff_verbose,
        run_gemm=args.gemm
    )