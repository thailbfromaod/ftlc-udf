#!/usr/bin/env python3
"""Phase 1 verification suite for runtime/ftlc_udf_runtime.h (stdlib only, no PyTorch yet)."""
import json
import mmap
import os
import signal
import struct
import subprocess
import sys
import tempfile

# Mirror C23 ABI structs exactly
ARENA_HDR_FMT = "<8sIIQIIIIQ2Q"   # 64 B
TENSOR_DESC_FMT = "<IIII4qQQ"     # 64 B
REQ_FRAME_FMT = "<IIIIIIQ"        # 32 B
RESP_FRAME_FMT = "<IiQ"           # 16 B

ARENA_MAGIC = b"FTLCUDF1"
REQ_MAGIC = 0x31465546
ABI_VERSION = 1
ALIGNMENT = 64
HEADER_SIZE = 64
SLOT_META_SIZE = 512
MAX_TENSORS = 8
TENSOR_FLAG_OUTPUT = 1

DTYPE_F32 = 1
DTYPE_F64 = 2
DTYPE_I64 = 6
DTYPE_U8 = 7

# Expected runtime error codes
FTLC_OK = 0
FTLC_ERR_BAD_MAGIC = -1
FTLC_ERR_BAD_SLOT = -2
FTLC_ERR_TOO_MANY_TENSORS = -3
FTLC_ERR_BAD_DTYPE = -4
FTLC_ERR_BAD_NDIM = -5
FTLC_ERR_UNALIGNED = -6
FTLC_ERR_OUT_OF_BOUNDS = -7
FTLC_ERR_BAD_FLAG = -8
FTLC_ERR_SIZE_MISMATCH = -9

assert struct.calcsize(ARENA_HDR_FMT) == HEADER_SIZE
assert struct.calcsize(TENSOR_DESC_FMT) == 64
assert struct.calcsize(REQ_FRAME_FMT) == 32
assert struct.calcsize(RESP_FRAME_FMT) == 16

TEST_KERNEL_SRC = r"""
#include "ftlc_udf_runtime.h"

int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;

    /* Control modes via user_param for testing */
    if (user_param == 999u) {
        return 42; /* positive user error code */
    }
    if (user_param == 666u) {
        volatile int* bad = nullptr;
        *bad = 1; /* deliberate SIGSEGV */
    }

    if (inputs.count != 1u || outputs.count != 1u) {
        return 1;
    }
    const FtlcTensorDesc* in_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* out_d = ftlc_span_get(outputs, 0u);
    if (!in_d || !out_d) {
        return 2;
    }
    if (in_d->dtype != FTLC_DTYPE_I64 || out_d->dtype != FTLC_DTYPE_I64) {
        return 3;
    }

    uint64_t n_in = 0u, n_out = 0u;
    if (!ftlc_desc_numel(in_d, &n_in) || !ftlc_desc_numel(out_d, &n_out) || n_in != n_out) {
        return 4;
    }

    const int64_t* src = (const int64_t*)ftlc_tensor_cdata(in_d, payload);
    int64_t* dst = (int64_t*)ftlc_tensor_data(out_d, payload);
    int64_t bias = (int64_t)user_param;
    for (uint64_t i = 0u; i < n_in; ++i) {
        dst[i] = src[i] * 2 + bias;
    }
    return FTLC_OK;
}
"""


def compile_worker(compiler_name: str, cmd_prefix: list[str], src: str, out_bin: str) -> None:
    cmd = cmd_prefix + ["-I", "runtime", "-o", out_bin, src]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{compiler_name} compile failed (rc={proc.returncode}):\n{proc.stderr}")


def check_abi(compiler_name: str, binary: str) -> None:
    proc = subprocess.run([binary, "--check-abi"], capture_output=True, text=True, check=True)
    abi = json.loads(proc.stdout)
    assert abi["abi_version"] == ABI_VERSION
    assert abi["alignment"] == ALIGNMENT
    assert abi["max_tensors"] == MAX_TENSORS
    assert abi["sizeof_arena_header"] == 64
    assert abi["sizeof_tensor_desc"] == 64
    assert abi["sizeof_slot_meta"] == 512
    assert abi["sizeof_request_frame"] == 32
    assert abi["sizeof_response_frame"] == 16
    assert abi["offsets"]["arena_header"]["payload_capacity"] == 40
    assert abi["offsets"]["tensor_desc"]["shape"] == 16
    assert abi["offsets"]["tensor_desc"]["byte_offset"] == 48
    assert abi["offsets"]["tensor_desc"]["byte_length"] == 56
    assert abi["offsets"]["request_frame"]["user_param"] == 24
    assert abi["offsets"]["response_frame"]["kernel_ns"] == 8
    print(f"[PASS] {compiler_name}: --check-abi matches Python struct layout")


def pack_desc(dtype: int, shape: tuple[int, ...], byte_offset: int, byte_length: int, is_output: bool) -> bytes:
    ndim = len(shape)
    padded = list(shape) + [0] * (4 - ndim)
    flags = TENSOR_FLAG_OUTPUT if is_output else 0
    return struct.pack(TENSOR_DESC_FMT, dtype, ndim, flags, 0, *padded, byte_offset, byte_length)


def write_arena_header(mm: mmap.mmap, num_slots: int, payload_cap: int) -> int:
    slot_size = SLOT_META_SIZE + payload_cap
    hdr = struct.pack(
        ARENA_HDR_FMT,
        ARENA_MAGIC,
        ABI_VERSION,
        num_slots,
        slot_size,
        ALIGNMENT,
        HEADER_SIZE,
        SLOT_META_SIZE,
        MAX_TENSORS,
        payload_cap,
        0,
        0,
    )
    mm[0:HEADER_SIZE] = hdr
    return slot_size


def test_runtime(compiler_name: str, binary: str) -> None:
    num_slots = 4
    payload_cap = 65536  # 64 KiB/slot (multiple of 64)
    slot_size = SLOT_META_SIZE + payload_cap
    total_size = HEADER_SIZE + num_slots * slot_size
    arena_path = f"/dev/shm/ftlc_udf_p1_{compiler_name}_{os.getpid()}"

    fd = os.open(arena_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    try:
        os.ftruncate(fd, total_size)
        mm = mmap.mmap(fd, total_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        try:
            write_arena_header(mm, num_slots, payload_cap)

            proc = subprocess.Popen(
                [binary, arena_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
            )
            assert proc.stdin is not None and proc.stdout is not None

            def send_recv(seq: int, slot: int, n_in: int, n_out: int, magic: int = REQ_MAGIC, user_param: int = 0):
                proc.stdin.write(struct.pack(REQ_FRAME_FMT, magic, seq, slot, n_in, n_out, 0, user_param))
                proc.stdin.flush()
                raw = proc.stdout.read(16)
                assert len(raw) == 16, f"short read {len(raw)} stderr={proc.stderr.read().decode()}"
                return struct.unpack(RESP_FRAME_FMT, raw)

            # 1. Happy path across all 4 ring slots + 0-element tensor
            for slot in range(num_slots):
                slot_off = HEADER_SIZE + slot * slot_size
                payload_off = slot_off + SLOT_META_SIZE
                count = 0 if slot == 3 else 128
                vals = [i - 50 + slot for i in range(count)]
                in_off = 0
                out_off = 4096
                nbytes = count * 8
                if count > 0:
                    struct.pack_into(f"<{count}q", mm, payload_off + in_off, *vals)
                mm[slot_off:slot_off + 64] = pack_desc(DTYPE_I64, (count,), in_off, nbytes, False)
                mm[slot_off + 64:slot_off + 128] = pack_desc(DTYPE_I64, (count,), out_off, nbytes, True)

                bias = 10 + slot
                r_seq, status, k_ns = send_recv(seq=slot + 1, slot=slot, n_in=1, n_out=1, user_param=bias)
                assert r_seq == slot + 1
                assert status == FTLC_OK, f"slot={slot} status={status}"
                assert k_ns >= 0
                if count > 0:
                    got = struct.unpack_from(f"<{count}q", mm, payload_off + out_off)
                    exp = tuple(x * 2 + bias for x in vals)
                    assert got == exp, f"mismatch on slot={slot}"

            # 2. Verify slot 0 was not overwritten by slots 1..3
            s0_payload = HEADER_SIZE + SLOT_META_SIZE
            got0 = struct.unpack_from("<128q", mm, s0_payload + 4096)
            exp0 = tuple((i - 50) * 2 + 10 for i in range(128))
            assert got0 == exp0, "slot 0 mutated!"

            # 3. Runtime validation errors
            _, st, _ = send_recv(100, 0, 1, 1, magic=0xDEADBEEF)
            assert st == FTLC_ERR_BAD_MAGIC, f"expected BAD_MAGIC got {st}"

            _, st, _ = send_recv(101, num_slots, 1, 1)
            assert st == FTLC_ERR_BAD_SLOT, f"expected BAD_SLOT got {st}"

            _, st, _ = send_recv(102, 0, 5, 4)
            assert st == FTLC_ERR_TOO_MANY_TENSORS, f"expected TOO_MANY_TENSORS got {st}"

            slot0_meta = HEADER_SIZE
            # Unaligned byte_offset
            mm[slot0_meta:slot0_meta + 64] = pack_desc(DTYPE_I64, (4,), 16, 32, False)
            mm[slot0_meta + 64:slot0_meta + 128] = pack_desc(DTYPE_I64, (4,), 4096, 32, True)
            _, st, _ = send_recv(103, 0, 1, 1)
            assert st == FTLC_ERR_UNALIGNED, f"expected UNALIGNED got {st}"

            # Out-of-bounds tensor
            mm[slot0_meta:slot0_meta + 64] = pack_desc(DTYPE_I64, (4,), payload_cap - 64, 32, False)
            mm[slot0_meta + 64:slot0_meta + 128] = pack_desc(DTYPE_I64, (4,), payload_cap, 32, True)
            _, st, _ = send_recv(104, 0, 1, 1)
            assert st == FTLC_ERR_OUT_OF_BOUNDS, f"expected OUT_OF_BOUNDS got {st}"

            # Wrong output flag
            mm[slot0_meta:slot0_meta + 64] = pack_desc(DTYPE_I64, (4,), 0, 32, False)
            mm[slot0_meta + 64:slot0_meta + 128] = pack_desc(DTYPE_I64, (4,), 4096, 32, False)
            _, st, _ = send_recv(105, 0, 1, 1)
            assert st == FTLC_ERR_BAD_FLAG, f"expected BAD_FLAG got {st}"

            # Size mismatch
            mm[slot0_meta:slot0_meta + 64] = pack_desc(DTYPE_I64, (4,), 0, 64, False)
            mm[slot0_meta + 64:slot0_meta + 128] = pack_desc(DTYPE_I64, (4,), 4096, 32, True)
            _, st, _ = send_recv(106, 0, 1, 1)
            assert st == FTLC_ERR_SIZE_MISMATCH, f"expected SIZE_MISMATCH got {st}"

            # Bad dtype
            mm[slot0_meta:slot0_meta + 64] = pack_desc(99, (4,), 0, 32, False)
            mm[slot0_meta + 64:slot0_meta + 128] = pack_desc(DTYPE_I64, (4,), 4096, 32, True)
            _, st, _ = send_recv(107, 0, 1, 1)
            assert st == FTLC_ERR_BAD_DTYPE, f"expected BAD_DTYPE got {st}"

            # Bad ndim
            mm[slot0_meta:slot0_meta + 64] = struct.pack(TENSOR_DESC_FMT, DTYPE_I64, 5, 0, 0, 1, 1, 1, 1, 0, 8)
            _, st, _ = send_recv(108, 0, 1, 1)
            assert st == FTLC_ERR_BAD_NDIM, f"expected BAD_NDIM got {st}"

            # 4. User kernel positive error code
            mm[slot0_meta:slot0_meta + 64] = pack_desc(DTYPE_I64, (4,), 0, 32, False)
            mm[slot0_meta + 64:slot0_meta + 128] = pack_desc(DTYPE_I64, (4,), 4096, 32, True)
            _, st, _ = send_recv(109, 0, 1, 1, user_param=999)
            assert st == 42, f"expected user error 42 got {st}"

            # 5. Clean EOF shutdown
            proc.stdin.close()
            rc = proc.wait(timeout=5)
            assert rc == 0, f"expected clean exit 0 got {rc}"

            # 6. Crash isolation: worker dies with SIGSEGV, Python survives
            crash_proc = subprocess.Popen(
                [binary, arena_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                close_fds=True,
            )
            crash_proc.stdin.write(struct.pack(REQ_FRAME_FMT, REQ_MAGIC, 200, 0, 1, 1, 0, 666))
            crash_proc.stdin.flush()
            crash_raw = crash_proc.stdout.read(16)
            assert crash_raw == b"", "expected EOF on SIGSEGV"
            crash_rc = crash_proc.wait(timeout=5)
            assert crash_rc == -signal.SIGSEGV or crash_rc == 128 + signal.SIGSEGV, (
                f"expected SIGSEGV, got rc={crash_rc}"
            )

            print(f"[PASS] {compiler_name}: ring slots, validation, user error, EOF exit, SIGSEGV({crash_rc})")
        finally:
            mm.close()
    finally:
        os.close(fd)
        if os.path.exists(arena_path):
            os.unlink(arena_path)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ftlc_p1_") as td:
        src = os.path.join(td, "test_kernel.c")
        with open(src, "w", encoding="utf-8") as f:
            f.write(TEST_KERNEL_SRC)

        compilers = [
            ("ftlc", ["ftlc", "-O3", "-DFTLC_UDF_DEBUG_BOUNDS"]),
            ("gcc", ["gcc", "-std=c23", "-O3", "-Wall", "-Wextra", "-Werror", "-DFTLC_UDF_DEBUG_BOUNDS"]),
        ]
        for name, prefix in compilers:
            out_bin = os.path.join(td, f"worker_{name}")
            compile_worker(name, prefix, src, out_bin)
            check_abi(name, out_bin)
            test_runtime(name, out_bin)

    # Verify no leaked /dev/shm files
    leftover = [x for x in os.listdir("/dev/shm") if x.startswith("ftlc_udf_p1_")]
    assert not leftover, f"leaked shm files: {leftover}"
    print("[PASS] /dev/shm clean (0 leaked files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
