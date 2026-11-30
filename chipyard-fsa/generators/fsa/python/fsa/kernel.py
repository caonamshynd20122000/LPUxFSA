# from typing import Optional
from typing import Optional
from dataclasses import dataclass
from .instructions import *
from .tensor import MTile, STile, ATile
from .config import get_config, get_mem_manager

@dataclass
class Kernel:
    instructions: list[Instruction]
    input: list[MTile]
    output: list[MTile] | MTile | None

class KernelContext:
    def __init__(self):
        self.rows = get_config().sa_rows
        self.cols = get_config().sa_cols
        self.instructions: list[Instruction] = []

    def tile_row_addr(self, tile: ATile | STile) -> int:
        # on-chip SRAMs are not byte-addressed, they are row-addressed
        if isinstance(tile, STile):
            assert tile.shape[-1] == self.rows, f"Expected tile with {self.rows} rows, got {tile.shape[-1]} rows"
        else:
            assert tile.shape[-1] == self.cols, f"Expected tile with {self.cols} cols, got {tile.shape[-1]} cols"
        cols, itemsize = tile.shape[-1], tile.dtype.itemsize
        return tile.data_ptr // (cols * itemsize)

    def tile_stride(self, tile: ATile | STile) -> int:
        if isinstance(tile, STile):
            assert tile.shape[-1] == self.rows
        else:
            assert tile.shape[-1] == self.cols
        return tile.stride[-2] // tile.shape[-1]

    def push(self, inst: Instruction) -> None:
        self.instructions.append(inst)

__g_kernel_ctx: Optional[KernelContext] = None

def kernel(func):
    def wrapper(*args, **kwargs):
        global __g_kernel_ctx
        assert __g_kernel_ctx is None, "Nested kernels are not supported yet!"
        __g_kernel_ctx = KernelContext()
        ret = func(*args, **kwargs)
        assert (ret is None) or (isinstance(ret, MTile)) or (isinstance(ret, list)), \
            "the return type of FSA kernel function can only be one of MTile, list[MTile] or None"
        kernel = Kernel(
            __g_kernel_ctx.instructions,
            get_mem_manager().mem_tensor_list,
            ret
        )
        __g_kernel_ctx = None
        return kernel
    return wrapper

def check_kernel_ctx(func):
    def wrapper(*args, **kwargs):
        assert __g_kernel_ctx is not None, f"{func.__name__} can only be called within a FSA kernel!"
        func(*args, **kwargs)
    return wrapper

@check_kernel_ctx
def fence(mx: bool, dma: bool, stop: bool) -> None:
    __g_kernel_ctx.push(FenceInstruction(mx, dma, stop))

@check_kernel_ctx
def dma(func: int, mem: MTile, tile: ATile | STile, sem: Optional[Semaphore], aq: bool = True, rl: bool = True) -> None:
    assert mem.shape == tile.shape
    assert len(mem.shape) == 2
    assert mem.dtype == tile.dtype
    rows, cols = mem.shape
    mem_full_stride = mem.stride[-2] * mem.dtype.itemsize
    # check width
    inst_full_stride = InstructionField(mem_full_stride, 6 + 15 - 1, 0, signed=True)
    # split full stride into two parts
    # high 6 bits of full stride
    stride_1 = (inst_full_stride.value >> 15) & ((1 << 6) - 1)
    # low 15 bits of full stride
    stride_2 = inst_full_stride.value & ((1 << 15) - 1)

    mem = DMAInstrucionMem(mem.data_ptr, stride_2, cols * mem.dtype.itemsize)
    sram = DMAInstrucionSRAM(
        __g_kernel_ctx.tile_row_addr(tile),
        __g_kernel_ctx.tile_stride(tile),
        isAccum=isinstance(tile, ATile),
        mem_stride_1=stride_1
    )
    if sem is None:
        aq, rl = False, False
    header = DMAInstructionHeader(
        sem.id if sem else 0,
        acquireValid=aq, acquireSemValue=sem.value if sem and aq else 0,
        releaseValid=rl, releaseSemValue=sem.inc().value if rl else 0,
        func=func,
        repeat=rows
    )
    __g_kernel_ctx.push(DMAInstruction(header, sram, mem))

@check_kernel_ctx
def load_tile(mem: MTile, tile: STile, sem: Optional[Semaphore], aq: bool = True, rl: bool = True) -> None:
    dma(DMAFunc.LD_SRAM.value, mem, tile, sem, aq, rl)

@check_kernel_ctx
def store_tile(tile: ATile, mem: MTile, sem: Optional[Semaphore], aq: bool = True, rl: bool = True) -> None:
    dma(DMAFunc.ST_SRAM.value, mem, tile, sem, aq, rl)

def build_matrix_instruction_header(
        func: int, waitPrevAcc: bool,
        sem: Optional[Semaphore], aq: bool, rl: bool) -> MatrixInstructionHeader:
    if sem is None:
        aq, rl = False, False
    return MatrixInstructionHeader(
        sem.id if sem else 0,
        acquireValid=aq, acquireSemValue=sem.value if sem and aq else 0,
        releaseValid=rl, releaseSemValue=sem.inc().value if rl else 0,
        func=func,
        waitPrevAcc=waitPrevAcc
    )

@check_kernel_ctx
def mx_load_stationary(tile: STile, sem: Optional[Semaphore], aq: bool = True, rl: bool = True, waitPrevAcc: bool = False) -> None:
    assert len(tile.shape) == 2 and tile.shape[-1] == __g_kernel_ctx.rows
    header = build_matrix_instruction_header(MxFunc.LOAD_STATIONARY.value, waitPrevAcc, sem, aq, rl)
    spad = MatrixInstructionSpad(
        __g_kernel_ctx.tile_row_addr(tile),
        __g_kernel_ctx.tile_stride(tile),
        False, False, False
    )
    acc = MatrixInstrucionAcc(0, 0, False)
    __g_kernel_ctx.push(MatrixInstruction(header, spad, acc))

@check_kernel_ctx
def mx_attn_score_pre(k: STile, s0: ATile, sem: Optional[Semaphore], aq: bool = True, rl: bool = True, waitPrevAcc: bool = False) -> None:
    """Pass 1 for 2-pass K-tiling (d_head=64): compute S0 = Q0 @ K0^T and save into AccRAM"""
    assert len(k.shape) == 2 and len(s0.shape) == 2
    header = build_matrix_instruction_header(
        MxFunc.ATTN_SCORE_PRE.value, waitPrevAcc,
        sem, aq, rl
    )
    spad = MatrixInstructionSpad(
        __g_kernel_ctx.tile_row_addr(k),
        __g_kernel_ctx.tile_stride(k),
        True, True, True
    )
    acc = MatrixInstrucionAcc(
        __g_kernel_ctx.tile_row_addr(s0),
        __g_kernel_ctx.tile_stride(s0),
        True, False
    )
    __g_kernel_ctx.push(MatrixInstruction(header, spad, acc))

@check_kernel_ctx
def mx_attn_score(k: STile, l: ATile, accumulate: bool, sem: Optional[Semaphore], causal: bool, s0: Optional[ATile] = None, aq: bool = True, rl: bool = True, waitPrevAcc: Optional[bool] = None) -> None:
    assert len(k.shape) == 2 and l.shape == (1, __g_kernel_ctx.cols)
    func = MxFunc.ATTN_SCORE_ACCUM.value if accumulate else MxFunc.ATTN_SCORE.value
    wait_prev = accumulate if waitPrevAcc is None else waitPrevAcc
    header = build_matrix_instruction_header(
        func, wait_prev,
        sem, aq, rl
    )
    spad = MatrixInstructionSpad(
        __g_kernel_ctx.tile_row_addr(k),
        __g_kernel_ctx.tile_stride(k),
        True, True, True
    )
    acc_tile = s0 if (accumulate and s0 is not None) else l
    acc = MatrixInstrucionAcc(
        __g_kernel_ctx.tile_row_addr(acc_tile),
        __g_kernel_ctx.tile_stride(acc_tile),
        not accumulate,
        causal
    )
    __g_kernel_ctx.push(MatrixInstruction(header, spad, acc))

@check_kernel_ctx
def mx_attn_value(v_t: STile, o_t: ATile, accumulate: bool, sem: Optional[Semaphore], aq: bool = True, rl: bool = True, waitPrevAcc: Optional[bool] = None) -> None:
    assert len(v_t.shape) == 2 and len(o_t.shape) == 2
    wait_prev = accumulate if waitPrevAcc is None else waitPrevAcc
    header = build_matrix_instruction_header(
        MxFunc.ATTN_VALUE.value, wait_prev,
        sem, aq, rl
    )
    spad = MatrixInstructionSpad(
        __g_kernel_ctx.tile_row_addr(v_t),
        __g_kernel_ctx.tile_stride(v_t),
        True, False, True
    )
    acc = MatrixInstrucionAcc(
        __g_kernel_ctx.tile_row_addr(o_t),
        __g_kernel_ctx.tile_stride(o_t),
        not accumulate
    )
    __g_kernel_ctx.push(MatrixInstruction(header, spad, acc))

@check_kernel_ctx
def mx_reciprocal(tile: ATile, sem: Optional[Semaphore], aq: bool = True, rl: bool = True) -> None:
    assert tile.shape == (1, __g_kernel_ctx.cols)
    header = build_matrix_instruction_header(
        MxFunc.ACC_RECIPROCOL.value, True,
        sem, aq, rl
    )
    spad = MatrixInstructionSpad(0, 0, False, False, False)
    acc = MatrixInstrucionAcc(
        __g_kernel_ctx.tile_row_addr(tile),
        __g_kernel_ctx.tile_stride(tile),
        False
    )
    __g_kernel_ctx.push(MatrixInstruction(header, spad, acc))

@check_kernel_ctx
def mx_attn_lse_norm(tile: ATile, sem: Optional[Semaphore], aq: bool = True, rl: bool = True) -> None:
    assert len(tile.shape) == 2 and tile.shape[-1] == __g_kernel_ctx.cols
    header = build_matrix_instruction_header(
        MxFunc.ATTN_LSE_NORM.value, True,
        sem, aq, rl
    )
    spad = MatrixInstructionSpad(0, 0, False, False, False)
    acc = MatrixInstrucionAcc(
        __g_kernel_ctx.tile_row_addr(tile),
        __g_kernel_ctx.tile_stride(tile),
        False
    )
    __g_kernel_ctx.push(MatrixInstruction(header, spad, acc))

@check_kernel_ctx
def mx_gemm(b: STile, d: ATile, sem: Optional[Semaphore], accumulate: bool = False, aq: bool = True, rl: bool = True) -> None:
    assert len(b.shape) == 2 and len(d.shape) == 2
    # Opcode GEMM = 5 theo định nghĩa phần cứng (ISA.MxFunc.GEMM = 5.U)
    func_val = getattr(MxFunc, "GEMM", 5)
    if hasattr(func_val, "value"):
        func_val = func_val.value

    header = build_matrix_instruction_header(
        func_val, False,
        sem, aq, rl
    )
    spad = MatrixInstructionSpad(
        __g_kernel_ctx.tile_row_addr(b),
        __g_kernel_ctx.tile_stride(b),
        True, False, True
    )
    acc = MatrixInstrucionAcc(
        __g_kernel_ctx.tile_row_addr(d),
        __g_kernel_ctx.tile_stride(d),
        not accumulate
    )
    __g_kernel_ctx.push(MatrixInstruction(header, spad, acc))