"""Single source of truth for the ftlc-torch-udf binary ABI (mirrors runtime/ftlc_udf_runtime.h)."""
from __future__ import annotations

from enum import IntEnum
import struct
from typing import Sequence

ARENA_MAGIC = b"FTLCUDF1"
REQ_MAGIC = 0x31465546  # "FUF1" little-endian
ABI_VERSION = 1
ALIGNMENT = 64
HEADER_SIZE = 64
SLOT_META_SIZE = 512
MAX_TENSORS = 8
MAX_NDIM = 4
TENSOR_FLAG_OUTPUT = 1
REQ_FLAG_ARROW_IPC = 1

ARENA_HDR_STRUCT = struct.Struct("<8sIIQIIIIQ2Q")  # 64 B
TENSOR_DESC_STRUCT = struct.Struct("<IIII4qQQ")    # 64 B
ARROW_SLOT_META_STRUCT = struct.Struct("<5Q3Q")    # 64 B
REQ_FRAME_STRUCT = struct.Struct("<IIIIIIQ")       # 32 B
RESP_FRAME_STRUCT = struct.Struct("<IiQ")          # 16 B

assert ARENA_HDR_STRUCT.size == HEADER_SIZE
assert TENSOR_DESC_STRUCT.size == 64
assert ARROW_SLOT_META_STRUCT.size == 64
assert REQ_FRAME_STRUCT.size == 32
assert RESP_FRAME_STRUCT.size == 16


class Dtype(IntEnum):
    NONE = 0
    F32 = 1
    F64 = 2
    I8 = 3
    I16 = 4
    I32 = 5
    I64 = 6
    U8 = 7
    U16 = 8
    U32 = 9
    U64 = 10
    BOOL = 11


DTYPE_SIZES: dict[Dtype, int] = {
    Dtype.I8: 1,
    Dtype.U8: 1,
    Dtype.BOOL: 1,
    Dtype.I16: 2,
    Dtype.U16: 2,
    Dtype.F32: 4,
    Dtype.I32: 4,
    Dtype.U32: 4,
    Dtype.F64: 8,
    Dtype.I64: 8,
    Dtype.U64: 8,
}


class Status(IntEnum):
    OK = 0
    ERR_BAD_MAGIC = -1
    ERR_BAD_SLOT = -2
    ERR_TOO_MANY_TENSORS = -3
    ERR_BAD_DTYPE = -4
    ERR_BAD_NDIM = -5
    ERR_UNALIGNED = -6
    ERR_OUT_OF_BOUNDS = -7
    ERR_BAD_FLAG = -8
    ERR_SIZE_MISMATCH = -9


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(f"alignment must be a positive power of two, got {alignment}")
    return (value + alignment - 1) & ~(alignment - 1)


def dtype_itemsize(dtype: Dtype) -> int:
    size = DTYPE_SIZES.get(Dtype(dtype))
    if size is None:
        raise ValueError(f"unsupported dtype: {dtype}")
    return size


def shape_numel(shape: Sequence[int]) -> int:
    if len(shape) > MAX_NDIM:
        raise ValueError(f"ndim {len(shape)} exceeds MAX_NDIM={MAX_NDIM}")
    n = 1
    for dim in shape:
        if dim < 0:
            raise ValueError(f"negative dimension in shape {shape}")
        n *= dim
    return n


def pack_arena_header(num_slots: int, payload_capacity: int) -> bytes:
    if num_slots <= 0:
        raise ValueError(f"num_slots must be >= 1, got {num_slots}")
    if payload_capacity <= 0 or (payload_capacity % ALIGNMENT) != 0:
        raise ValueError(f"payload_capacity must be positive multiple of {ALIGNMENT}")
    slot_size = SLOT_META_SIZE + payload_capacity
    return ARENA_HDR_STRUCT.pack(
        ARENA_MAGIC,
        ABI_VERSION,
        num_slots,
        slot_size,
        ALIGNMENT,
        HEADER_SIZE,
        SLOT_META_SIZE,
        MAX_TENSORS,
        payload_capacity,
        0,
        0,
    )


def pack_tensor_desc(
    dtype: Dtype,
    shape: Sequence[int],
    byte_offset: int,
    byte_length: int,
    *,
    is_output: bool = False,
) -> bytes:
    ndim = len(shape)
    if ndim > MAX_NDIM:
        raise ValueError(f"ndim {ndim} exceeds MAX_NDIM={MAX_NDIM}")
    if (byte_offset % ALIGNMENT) != 0:
        raise ValueError(f"byte_offset {byte_offset} must be {ALIGNMENT}-byte aligned")
    padded = list(shape) + [0] * (MAX_NDIM - ndim)
    flags = TENSOR_FLAG_OUTPUT if is_output else 0
    return TENSOR_DESC_STRUCT.pack(int(dtype), ndim, flags, 0, *padded, byte_offset, byte_length)


def pack_tensor_desc_into(
    buf: memoryview | bytearray,
    offset: int,
    dtype: Dtype,
    shape: Sequence[int],
    byte_offset: int,
    byte_length: int,
    *,
    is_output: bool = False,
) -> None:
    ndim = len(shape)
    if ndim > MAX_NDIM:
        raise ValueError(f"ndim {ndim} exceeds MAX_NDIM={MAX_NDIM}")
    if (byte_offset % ALIGNMENT) != 0:
        raise ValueError(f"byte_offset {byte_offset} must be {ALIGNMENT}-byte aligned")
    s0 = shape[0] if ndim > 0 else 0
    s1 = shape[1] if ndim > 1 else 0
    s2 = shape[2] if ndim > 2 else 0
    s3 = shape[3] if ndim > 3 else 0
    flags = TENSOR_FLAG_OUTPUT if is_output else 0
    TENSOR_DESC_STRUCT.pack_into(buf, offset, int(dtype), ndim, flags, 0, s0, s1, s2, s3, byte_offset, byte_length)


def pack_arrow_slot_meta_into(
    buf: memoryview | bytearray,
    offset: int,
    *,
    input_offset: int,
    input_length: int,
    output_offset: int,
    output_capacity: int,
) -> None:
    if (input_offset % ALIGNMENT) != 0 or (output_offset % ALIGNMENT) != 0:
        raise ValueError(f"Arrow IPC offsets must be {ALIGNMENT}-byte aligned")
    ARROW_SLOT_META_STRUCT.pack_into(
        buf, offset, input_offset, input_length, output_offset, output_capacity, 0, 0, 0, 0
    )


def unpack_arrow_output_length(buf: memoryview | bytearray, offset: int) -> int:
    # output_length is field index 4 (offset + 32)
    return struct.unpack_from("<Q", buf, offset + 32)[0]


def format_status(status_code: int) -> str:
    if status_code == 0:
        return "OK"
    if status_code > 0:
        return f"user kernel returned error code {status_code}"
    try:
        name = Status(status_code).name
    except ValueError:
        name = "UNKNOWN_RUNTIME_ERROR"
    return f"runtime error {name} ({status_code})"
