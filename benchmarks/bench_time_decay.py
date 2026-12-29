#!/usr/bin/env python3
"""Benchmark 2: Stateful Sequence Feature (per-user exponential time-decay + 90s burst counter)."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftlc_udf import FtlcKernel, compile_kernel  # noqa: E402

try:
    from numba import njit
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False

try:
    from torch.utils.cpp_extension import load_inline
    HAS_LOAD_INLINE = True
except Exception:
    HAS_LOAD_INLINE = False

# Pure C23 kernel: per-user exponential time-decay EMA + 90s burst-window anomaly counter.
TIME_DECAY_C23 = r"""
#include <math.h>

int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;
    (void)user_param;
    const FtlcTensorDesc* uid_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* ts_d  = ftlc_span_get(inputs, 1u);
    const FtlcTensorDesc* amt_d = ftlc_span_get(inputs, 2u);
    const FtlcTensorDesc* ema_d = ftlc_span_get(outputs, 0u);
    const FtlcTensorDesc* brs_d = ftlc_span_get(outputs, 1u);

    uint64_t n = 0u;
    if (!ftlc_desc_numel(uid_d, &n)) return 1;
    if (n == 0u) return FTLC_OK;

    const int64_t* uid = (const int64_t*)ftlc_tensor_cdata(uid_d, payload);
    const int64_t* ts  = (const int64_t*)ftlc_tensor_cdata(ts_d, payload);
    const float*   amt = (const float*)ftlc_tensor_cdata(amt_d, payload);
    float*         ema = (float*)ftlc_tensor_data(ema_d, payload);
    int32_t*       brs = (int32_t*)ftlc_tensor_data(brs_d, payload);

    const float inv_tau = 0.023104906f; /* ln(2) / 30s half-life */
    int64_t cur_uid = uid[0];
    int64_t prev_t = ts[0];
    int64_t burst_start = ts[0];
    int32_t burst_count = 0;
    float acc = 0.0f;

    for (uint64_t i = 0u; i < n; ++i) {
        int64_t u = uid[i];
        int64_t t = ts[i];
        if (u != cur_uid) {
            cur_uid = u;
            prev_t = t;
            burst_start = t;
            burst_count = 0;
            acc = 0.0f;
        }
        int64_t dt = t - prev_t;
        if (dt < 0) dt = 0;
        acc = acc * expf(-(float)dt * inv_tau) + amt[i];
        if (t - burst_start <= 90) {
            burst_count += 1;
        } else {
            burst_start = t;
            burst_count = 1;
        }
        ema[i] = acc;
        brs[i] = burst_count;
        prev_t = t;
    }
    return FTLC_OK;
}
"""

LOAD_INLINE_CPP = r"""
#include <torch/extension.h>
#include <cmath>
#include <tuple>

std::tuple<torch::Tensor, torch::Tensor> time_decay_cpp(
    torch::Tensor uid_t, torch::Tensor ts_t, torch::Tensor amt_t
) {
    auto uid_c = uid_t.contiguous();
    auto ts_c = ts_t.contiguous();
    auto amt_c = amt_t.contiguous();
    int64_t n = uid_c.numel();
    auto ema_t = torch::empty({n}, torch::dtype(torch::kFloat32));
    auto brs_t = torch::empty({n}, torch::dtype(torch::kInt32));
    if (n == 0) return {ema_t, brs_t};

    const int64_t* uid = uid_c.data_ptr<int64_t>();
    const int64_t* ts = ts_c.data_ptr<int64_t>();
    const float* amt = amt_c.data_ptr<float>();
    float* ema = ema_t.data_ptr<float>();
    int32_t* brs = brs_t.data_ptr<int32_t>();

    const float inv_tau = 0.023104906f;
    int64_t cur_uid = uid[0];
    int64_t prev_t = ts[0];
    int64_t burst_start = ts[0];
    int32_t burst_count = 0;
    float acc = 0.0f;

    for (int64_t i = 0; i < n; ++i) {
        int64_t u = uid[i];
        int64_t t = ts[i];
        if (u != cur_uid) {
            cur_uid = u;
            prev_t = t;
            burst_start = t;
            burst_count = 0;
            acc = 0.0f;
        }
        int64_t dt = t - prev_t;
        if (dt < 0) dt = 0;
        acc = acc * std::exp(-(float)dt * inv_tau) + amt[i];
        if (t - burst_start <= 90) {
            burst_count += 1;
        } else {
            burst_start = t;
            burst_count = 1;
        }
        ema[i] = acc;
        brs[i] = burst_count;
        prev_t = t;
    }
    return {ema_t, brs_t};
}
"""


def run_python(uid_l: list[int], ts_l: list[int], amt_l: list[float]) -> tuple[np.ndarray, np.ndarray]:
    n = len(uid_l)
    ema = np.empty(n, dtype=np.float32)
    brs = np.empty(n, dtype=np.int32)
    inv_tau = 0.023104906
    exp = math.exp
    cur_uid = uid_l[0]
    prev_t = ts_l[0]
    burst_start = ts_l[0]
    burst_count = 0
    acc = 0.0
    for i in range(n):
        u = uid_l[i]
        t = ts_l[i]
        if u != cur_uid:
            cur_uid = u
            prev_t = t
            burst_start = t
            burst_count = 0
            acc = 0.0
        dt = t - prev_t
        if dt < 0:
            dt = 0
        acc = acc * exp(-dt * inv_tau) + amt_l[i]
        if t - burst_start <= 90:
            burst_count += 1
        else:
            burst_start = t
            burst_count = 1
        ema[i] = acc
        brs[i] = burst_count
        prev_t = t
    return ema, brs


def make_dataset(n: int, num_users: int = 5000) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(42)
    uid = np.sort(rng.integers(0, num_users, size=n, dtype=np.int64))
    deltas = rng.integers(0, 60, size=n, dtype=np.int64)
    # Build monotone timestamps within each user
    ts = np.cumsum(deltas, dtype=np.int64)
    amt = rng.uniform(1.0, 500.0, size=n).astype(np.float32)
    return torch.from_numpy(uid), torch.from_numpy(ts), torch.from_numpy(amt)


def bench_size(
    n: int,
    k_ftlc: FtlcKernel,
    k_gcc: FtlcKernel,
    cpp_ext,
    nb_fn,
    *,
    iters: int,
) -> None:
    uid, ts, amt = make_dataset(n)
    bytes_in_out = n * (8 + 8 + 4 + 4 + 4)  # 28 B/event

    # Correctness check against Python (use 20k prefix if n is huge to keep verification fast)
    uid_chk, ts_chk, amt_chk = uid[:20_000], ts[:20_000], amt[:20_000]
    py_ema, py_brs = run_python(uid_chk.tolist(), ts_chk.tolist(), amt_chk.tolist())
    ft_ema, ft_brs = k_ftlc(uid_chk, ts_chk, amt_chk, copy_outputs=True)
    gc_ema, gc_brs = k_gcc(uid_chk, ts_chk, amt_chk, copy_outputs=True)
    torch.testing.assert_close(ft_ema, torch.from_numpy(py_ema), rtol=1e-4, atol=1e-3)
    torch.testing.assert_close(ft_brs, torch.from_numpy(py_brs))
    torch.testing.assert_close(ft_ema, gc_ema, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(ft_brs, gc_brs)

    print(f"\n--- Workload A: n={n:,} events ({bytes_in_out / 1e6:.2f} MB in+out/batch, {iters} iters) ---")
    print(f"  {'Implementation':<28} {'median ms':>10} {'kernel ms':>10} {'M ev/s':>9} {'MB/s':>9}")

    # Pure Python (time directly for 100k; extrapolate from 100k for 1M)
    if n <= 100_000:
        ul, tl, al = uid.tolist(), ts.tolist(), amt.tolist()
        t0 = time.perf_counter()
        run_python(ul, tl, al)
        py_ms = (time.perf_counter() - t0) * 1000.0
        print(f"  {'Pure Python loop':<28} {py_ms:>10.2f} {'-':>10} {n / (py_ms / 1e3) / 1e6:>9.3f} {(bytes_in_out / 1e6) / (py_ms / 1e3):>9.1f}")
    else:
        ul, tl, al = uid[:100_000].tolist(), ts[:100_000].tolist(), amt[:100_000].tolist()
        t0 = time.perf_counter()
        run_python(ul, tl, al)
        py_100k_ms = (time.perf_counter() - t0) * 1000.0
        py_est_ms = py_100k_ms * (n / 100_000)
        print(f"  {'Pure Python loop (est*)':<28} {py_est_ms:>10.2f} {'-':>10} {n / (py_est_ms / 1e3) / 1e6:>9.3f} {(bytes_in_out / 1e6) / (py_est_ms / 1e3):>9.1f}")

    # Numba @njit
    if nb_fn is not None:
        un, tn, an = uid.numpy(), ts.numpy(), amt.numpy()
        nb_fn(un, tn, an)
        ts_nb = []
        for _ in range(iters):
            t0 = time.perf_counter()
            nb_fn(un, tn, an)
            ts_nb.append((time.perf_counter() - t0) * 1000.0)
        med = sorted(ts_nb)[len(ts_nb) // 2]
        print(f"  {'Numba @njit':<28} {med:>10.3f} {'-':>10} {n / (med / 1e3) / 1e6:>9.2f} {(bytes_in_out / 1e6) / (med / 1e3):>9.1f}")

    # PyTorch load_inline (GCC/G++)
    if cpp_ext is not None:
        cpp_ext.time_decay_cpp(uid, ts, amt)
        ts_cpp = []
        for _ in range(iters):
            t0 = time.perf_counter()
            cpp_ext.time_decay_cpp(uid, ts, amt)
            ts_cpp.append((time.perf_counter() - t0) * 1000.0)
        med = sorted(ts_cpp)[len(ts_cpp) // 2]
        print(f"  {'torch load_inline (g++)':<28} {med:>10.3f} {'-':>10} {n / (med / 1e3) / 1e6:>9.2f} {(bytes_in_out / 1e6) / (med / 1e3):>9.1f}")

    # ftlc-udf (1-copy zero-copy output)
    for label, k in (("ftlc-udf (ftlc -O3, 0c out)", k_ftlc), ("ftlc-udf (gcc -O3, 0c out)", k_gcc)):
        for _ in range(5):
            out = k(uid, ts, amt, copy_outputs=False)
            del out
        wall_ms: list[float] = []
        kern_ms: list[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            out = k(uid, ts, amt, copy_outputs=False)
            wall_ms.append((time.perf_counter() - t0) * 1000.0)
            kern_ms.append(k.last_kernel_ns / 1e6)
            del out
        mw = sorted(wall_ms)[len(wall_ms) // 2]
        mk = sorted(kern_ms)[len(kern_ms) // 2]
        print(f"  {label:<28} {mw:>10.3f} {mk:>10.3f} {n / (mw / 1e3) / 1e6:>9.2f} {(bytes_in_out / 1e6) / (mw / 1e3):>9.1f}")


def main() -> None:
    print("=== Benchmark 2: Stateful Time-Decay + Burst Window (Workload A) ===")
    with tempfile.TemporaryDirectory(prefix="ftlc_b_td_") as td:
        td_path = Path(td)

        # Cold compile times (1-line edit -> compiled binary)
        c_ftlc = compile_kernel(TIME_DECAY_C23, backend="ftlc", cache_dir=td_path / "c1")
        c_gcc = compile_kernel(TIME_DECAY_C23, backend="gcc", extra_flags=("-lm",), cache_dir=td_path / "c2")
        c_mold = compile_kernel(TIME_DECAY_C23, backend="gcc-mold", extra_flags=("-lm",), cache_dir=td_path / "c3")

        # Numba cold compile
        nb_fn = None
        nb_cold_ms = None
        if HAS_NUMBA:
            @njit
            def _nb_decay(uid, ts, amt):
                n = uid.shape[0]
                ema = np.empty(n, dtype=np.float32)
                brs = np.empty(n, dtype=np.int32)
                inv_tau = 0.023104906
                cur_uid = uid[0]
                prev_t = ts[0]
                burst_start = ts[0]
                burst_count = 0
                acc = 0.0
                for i in range(n):
                    u = uid[i]
                    t = ts[i]
                    if u != cur_uid:
                        cur_uid = u
                        prev_t = t
                        burst_start = t
                        burst_count = 0
                        acc = 0.0
                    dt = t - prev_t
                    if dt < 0:
                        dt = 0
                    acc = acc * math.exp(-dt * inv_tau) + amt[i]
                    if t - burst_start <= 90:
                        burst_count += 1
                    else:
                        burst_start = t
                        burst_count = 1
                    ema[i] = acc
                    brs[i] = burst_count
                    prev_t = t
                return ema, brs
            u0, t0_arr, a0 = make_dataset(16)
            t_s = time.perf_counter()
            _nb_decay(u0.numpy(), t0_arr.numpy(), a0.numpy())
            nb_cold_ms = (time.perf_counter() - t_s) * 1000.0
            nb_fn = _nb_decay

        # torch.utils.cpp_extension.load_inline cold compile
        cpp_ext = None
        li_cold_ms = None
        if HAS_LOAD_INLINE:
            build_dir = td_path / "torch_ext"
            build_dir.mkdir()
            t_s = time.perf_counter()
            cpp_ext = load_inline(
                name="ftlc_bench_td_ext",
                cpp_sources=LOAD_INLINE_CPP,
                functions=["time_decay_cpp"],
                extra_cflags=["-O3"],
                build_directory=str(build_dir),
                verbose=False,
            )
            li_cold_ms = (time.perf_counter() - t_s) * 1000.0

        print("\nCold-Start Compile Time (edit kernel -> ready to execute):")
        print(f"  ftlc -O3 (ftlc-udf):         {c_ftlc.compile_time_ms:>9.2f} ms")
        print(f"  gcc -std=c23 -O3 (ld):       {c_gcc.compile_time_ms:>9.2f} ms  ({c_gcc.compile_time_ms / c_ftlc.compile_time_ms:.1f}x vs ftlc)")
        print(f"  gcc -std=c23 -O3 (mold):     {c_mold.compile_time_ms:>9.2f} ms  ({c_mold.compile_time_ms / c_ftlc.compile_time_ms:.1f}x vs ftlc)")
        if nb_cold_ms is not None:
            print(f"  Numba @njit first call:      {nb_cold_ms:>9.2f} ms  ({nb_cold_ms / c_ftlc.compile_time_ms:.1f}x vs ftlc)")
        else:
            print("  Numba @njit:                 (unavailable)")
        if li_cold_ms is not None:
            print(f"  torch load_inline (g++):     {li_cold_ms:>9.2f} ms  ({li_cold_ms / c_ftlc.compile_time_ms:.1f}x vs ftlc)")
        else:
            print("  torch load_inline:           (unavailable)")

        k_ftlc = FtlcKernel(
            TIME_DECAY_C23,
            inputs=[("uid", torch.int64), ("ts", torch.int64), ("amt", torch.float32)],
            outputs=[("ema", torch.float32), ("burst", torch.int32)],
            slot_bytes=48 * 1024 * 1024,
            num_slots=2,
            backend="ftlc",
            compiled=c_ftlc,
        )
        k_gcc = FtlcKernel(
            TIME_DECAY_C23,
            inputs=[("uid", torch.int64), ("ts", torch.int64), ("amt", torch.float32)],
            outputs=[("ema", torch.float32), ("burst", torch.int32)],
            slot_bytes=48 * 1024 * 1024,
            num_slots=2,
            backend="gcc",
            compiled=c_gcc,
        )

        with k_ftlc, k_gcc:
            bench_size(100_000, k_ftlc, k_gcc, cpp_ext, nb_fn, iters=30)
            bench_size(1_000_000, k_ftlc, k_gcc, cpp_ext, nb_fn, iters=15)


if __name__ == "__main__":
    main()
