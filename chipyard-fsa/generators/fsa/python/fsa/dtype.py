import numpy as np
from dataclasses import dataclass

@dataclass(frozen=True)
class dtype:
    itemsize: int

fp32 = dtype(4)
fp16 = dtype(2)
bf16 = dtype(2)
fp8 = dtype(1)

int8 = dtype(1)
int32 = dtype(4)

def get_dtype(ew: int, mw: int) -> dtype:
    match (ew, mw):
        case (8, 23):
            return fp32
        case (8, 7):
            return bf16
        case (5, 10):
            return fp16
        case (4, 3):
            return fp8
        case _:
            raise ValueError(f"Unknown dtype: e{ew}m{mw}")

def from_numpy_dtype(n_type: np.dtype):
    # Xử lý kiểu số nguyên trước (tránh gọi np.finfo gây lỗi)
    if n_type == np.int8 or n_type == np.dtype('int8'):
        return int8
    elif n_type == np.int32 or n_type == np.dtype('int32'):
        return int32
    info = np.finfo(n_type)
    return get_dtype(info.nexp, info.nmant)

def to_numpy_dtype(t: dtype):
    type_dict = {
        fp32: np.float32,
        fp16: np.float16,
        int8: np.int8,
        int32: np.int32,
    }
    return type_dict[t]