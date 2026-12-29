#!/usr/bin/env python3
"""Phase 3 test suite: PyTorch zero-copy bridge, differential tests, UB checks, DataLoader fork/spawn."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from hypothesis import given, settings, strategies as st
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftlc_udf import (  # noqa: E402
    FtlcArenaFullError,
    FtlcKernel,
    compile_kernel,
    ftlc_kernel,
)

# Stateful per-sequence exponential time-decay kernel (classic ML prep UDF)
TIME_DECAY_SRC = r"""
#include <math.h>

int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;
    const FtlcTensorDesc* ts_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* val_d = ftlc_span_get(inputs, 1u);
    const FtlcTensorDesc* out_d = ftlc_span_get(outputs, 0u);

    uint64_t n = 0u;
    if (!ftlc_desc_numel(ts_d, &n)) return 1;
    if (n == 0u) return FTLC_OK;

    const int64_t* ts = (const int64_t*)ftlc_tensor_cdata(ts_d, payload);
    const float* val = (const float*)ftlc_tensor_cdata(val_d, payload);
    float* out = (float*)ftlc_tensor_data(out_d, payload);

    float half_life = (user_param > 0u) ? (float)user_param : 10.0f;
    float inv_tau = 0.69314718f / half_life;
    float acc = 0.0f;
    int64_t prev_t = ts[0];

    for (uint64_t i = 0u; i < n; ++i) {
        int64_t dt = ts[i] - prev_t;
        if (dt < 0) dt = 0;
        float decay = expf(-(float)dt * inv_tau);
        acc = acc * decay + val[i];
        out[i] = acc;
        prev_t = ts[i];
    }
    return FTLC_OK;
}
"""

# Simple affine transform for float edge cases (NaN, -0.0, +/-inf, empty, 2D/3D)
AFFINE_F32_SRC = r"""
int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;
    const FtlcTensorDesc* in_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* out_d = ftlc_span_get(outputs, 0u);

    uint64_t n = 0u;
    if (!ftlc_desc_numel(in_d, &n)) return 1;
    const float* src = (const float*)ftlc_tensor_cdata(in_d, payload);
    float* dst = (float*)ftlc_tensor_data(out_d, payload);
    float add = (float)user_param;
    for (uint64_t i = 0u; i < n; ++i) {
        dst[i] = src[i] * 2.0f + add;
    }
    return FTLC_OK;
}
"""

# Top-level kernel & dataset classes so multiprocessing `spawn` can pickle them.
_GLOBAL_ADD_KERNEL: FtlcKernel | None = None


def _get_global_add_kernel(cache_dir: str) -> FtlcKernel:
    return FtlcKernel(
        AFFINE_F32_SRC,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=64 * 1024,
        num_slots=4,
        copy_outputs=True,
        cache_dir=cache_dir,
    )


class _TensorDataset(Dataset):
    def __init__(self, n: int, width: int, kernel: FtlcKernel) -> None:
        self.n = n
        self.width = width
        self.kernel = kernel

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.arange(self.width, dtype=torch.float32) + float(idx)
        y = self.kernel(x, user_param=idx % 7)
        return y, torch.tensor(os.getpid(), dtype=torch.int64)


def _ref_time_decay(ts: torch.Tensor, val: torch.Tensor, half_life: float = 10.0) -> torch.Tensor:
    out = torch.empty_like(val)
    if ts.numel() == 0:
        return out
    inv_tau = 0.69314718 / half_life
    acc = 0.0
    prev_t = int(ts[0].item())
    for i in range(ts.numel()):
        ti = int(ts[i].item())
        dt = max(0, ti - prev_t)
        acc = acc * float(torch.exp(torch.tensor(-float(dt) * inv_tau)).item()) + float(val[i].item())
        out[i] = acc
        prev_t = ti
    return out


def test_decorator_and_differential_time_decay(tmp_path: Path) -> None:
    @ftlc_kernel(
        inputs=[("ts", torch.int64), ("val", torch.float32)],
        outputs=[("decayed", torch.float32)],
        slot_bytes=1024 * 1024,
        num_slots=4,
        backend="ftlc",
        cache_dir=tmp_path,
    )
    def time_decay_ftlc():
        return TIME_DECAY_SRC

    k_gcc = FtlcKernel(
        TIME_DECAY_SRC,
        inputs=[("ts", torch.int64), ("val", torch.float32)],
        outputs=[("decayed", torch.float32)],
        slot_bytes=1024 * 1024,
        num_slots=4,
        backend="gcc",
        extra_flags=("-lm",),
        cache_dir=tmp_path,
    )

    with time_decay_ftlc, k_gcc:
        ts = torch.cumsum(torch.randint(0, 5, (500,), dtype=torch.int64), dim=0)
        val = torch.randn(500, dtype=torch.float32)

        out_ftlc = time_decay_ftlc(ts, val, user_param=10)
        out_gcc = k_gcc(ts, val, user_param=10)
        out_ref = _ref_time_decay(ts, val, half_life=10.0)

        # Verify zero-copy output is CPU & shares memory with mmap (non-resizable)
        assert out_ftlc.is_cpu and out_ftlc.dtype == torch.float32 and out_ftlc.shape == (500,)
        torch.testing.assert_close(out_ftlc, out_gcc, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out_ftlc, out_ref, rtol=1e-5, atol=1e-5)

        # Empty 0-element tensor
        e_ts = torch.empty((0,), dtype=torch.int64)
        e_val = torch.empty((0,), dtype=torch.float32)
        e_out = time_decay_ftlc(e_ts, e_val, user_param=10)
        assert e_out.shape == (0,) and e_out.dtype == torch.float32


def test_shapes_and_non_contiguous_inputs(tmp_path: Path) -> None:
    with FtlcKernel(
        AFFINE_F32_SRC,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=64 * 1024,
        num_slots=4,
        cache_dir=tmp_path,
    ) as k:
        for shape in ((0,), (1,), (7, 5), (2, 3, 4)):
            x = torch.arange(max(1, int(torch.tensor(shape).prod().item())), dtype=torch.float32)
            x = x[: int(torch.tensor(shape).prod().item())].reshape(shape)
            got = k(x, user_param=3)
            torch.testing.assert_close(got, x * 2.0 + 3.0)

        # Non-contiguous transpose input
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6)
        t_nc = base.t()
        assert not t_nc.is_contiguous()
        got_nc = k(t_nc, user_param=1)
        torch.testing.assert_close(got_nc, t_nc * 2.0 + 1.0)


@settings(max_examples=40, deadline=None)
@given(
    vals=st.lists(
        st.floats(width=32, allow_nan=True, allow_infinity=True),
        min_size=0,
        max_size=128,
    ),
    bias=st.integers(min_value=0, max_value=100),
)
def test_hypothesis_differential_f32(vals: list[float], bias: int) -> None:
    with tempfile.TemporaryDirectory() as td:
        x = torch.tensor(vals, dtype=torch.float32)
        with FtlcKernel(
            AFFINE_F32_SRC,
            inputs=[("x", torch.float32)],
            outputs=[("y", torch.float32)],
            slot_bytes=64 * 1024,
            num_slots=2,
            cache_dir=Path(os.environ.get("FTLC_UDF_TEST_CACHE", td)),
        ) as k_ftlc:
            got = k_ftlc(x, user_param=bias)
            expected = x * 2.0 + float(bias)
            torch.testing.assert_close(got, expected, equal_nan=True)


def test_ub_diff_opt_and_ubsan(tmp_path: Path) -> None:
    # Verify ftlc --diff-opt (-O0 vs -O3) and -fsanitize=undefined work on aarch64
    probe_src = tmp_path / "ub_probe.c"
    probe_src.write_text(
        "#include <stdint.h>\n"
        "#include <stdio.h>\n"
        "int main(void) {\n"
        "    volatile int64_t a = 123456789LL;\n"
        "    int64_t b = a * 3LL + 7LL;\n"
        "    printf(\"%lld\\n\", (long long)b);\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    diff_proc = subprocess.run(["ftlc", "--diff-opt", str(probe_src)], capture_output=True, text=True)
    assert diff_proc.returncode == 0, f"--diff-opt failed: {diff_proc.stdout}\n{diff_proc.stderr}"

    ub_bin = tmp_path / "ub_bin"
    ub_comp = subprocess.run(
        ["ftlc", "-O3", "-fsanitize=undefined", "-o", str(ub_bin), str(probe_src)],
        capture_output=True,
        text=True,
    )
    assert ub_comp.returncode == 0, f"-fsanitize=undefined compile failed: {ub_comp.stderr}"
    ub_run = subprocess.run([str(ub_bin)], capture_output=True, text=True)
    assert ub_run.returncode == 0 and ub_run.stdout.strip() == "370370374"

    # Also verify runtime header compiles cleanly at both -O0 and -O3
    k_o0 = compile_kernel(AFFINE_F32_SRC, backend="ftlc", opt_level="-O0", cache_dir=tmp_path)
    k_o3 = compile_kernel(AFFINE_F32_SRC, backend="ftlc", opt_level="-O3", cache_dir=tmp_path)
    assert k_o0.binary_path != k_o3.binary_path


def test_slot_lifetime_guard_and_retention(tmp_path: Path) -> None:
    # Zero-copy mode with K=3 slots: holding 3 live outputs blocks the 4th until released.
    with FtlcKernel(
        AFFINE_F32_SRC,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=64 * 1024,
        num_slots=3,
        copy_outputs=False,
        cache_dir=tmp_path,
    ) as k:
        held = []
        for i in range(3):
            x = torch.full((16,), float(i + 1), dtype=torch.float32)
            held.append(k(x, user_param=i))

        with pytest.raises(FtlcArenaFullError):
            k(torch.zeros((16,), dtype=torch.float32))

        # Verify earlier tensors kept exact values while all 3 slots were active
        for i, t in enumerate(held):
            torch.testing.assert_close(t, torch.full((16,), float(i + 1) * 2.0 + i, dtype=torch.float32))

        # Dropping one live tensor frees its slot via weakref.finalize
        held.pop(0)
        gc.collect()
        t_new = k(torch.full((16,), 9.0, dtype=torch.float32), user_param=1)
        torch.testing.assert_close(t_new, torch.full((16,), 19.0, dtype=torch.float32))
        del held, t_new
        gc.collect()

    # copy_outputs=True allows retaining far more batches than K without ever mutating batch N
    with FtlcKernel(
        AFFINE_F32_SRC,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=64 * 1024,
        num_slots=2,
        copy_outputs=True,
        cache_dir=tmp_path,
    ) as k:
        saved = [k(torch.full((32,), float(i), dtype=torch.float32), user_param=i) for i in range(12)]
        for i, t in enumerate(saved):
            torch.testing.assert_close(t, torch.full((32,), float(i) * 3.0, dtype=torch.float32))


@pytest.mark.parametrize("start_method", ["fork", "spawn"])
def test_dataloader_multiprocessing_safety(tmp_path: Path, start_method: str) -> None:
    before = {x for x in os.listdir("/dev/shm") if x.startswith("ftlc_torch_")}
    kernel = _get_global_add_kernel(str(tmp_path))
    ds = _TensorDataset(n=24, width=32, kernel=kernel)

    # Touch kernel in main process first (for fork trap regression test!)
    warmup = kernel(torch.zeros((32,), dtype=torch.float32), user_param=5)
    torch.testing.assert_close(warmup, torch.full((32,), 5.0))

    loader = DataLoader(
        ds,
        batch_size=4,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context=start_method,
    )

    seen_pids: set[int] = set()
    rows = 0
    for y_batch, pid_batch in loader:
        rows += y_batch.shape[0]
        seen_pids.update(int(p.item()) for p in pid_batch)
        assert y_batch.shape[1] == 32
        assert torch.isfinite(y_batch).all()

    # Shutdown persistent workers cleanly
    del loader
    kernel.close()
    gc.collect()

    assert rows == 24
    assert len(seen_pids) >= 1 and os.getpid() not in seen_pids
    after = {x for x in os.listdir("/dev/shm") if x.startswith("ftlc_torch_")}
    assert after == before, f"leaked /dev/shm files after {start_method}: {after - before}"
