#!/usr/bin/env python3
"""Benchmark 1: Null-kernel IPC round-trip latency and shared-memory copy bandwidth."""
from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import tempfile
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftlc_udf import Dtype, SharedArena, WorkerProcess, compile_kernel  # noqa: E402
from ftlc_udf.abi import REQ_FRAME_STRUCT, REQ_MAGIC, RESP_FRAME_STRUCT  # noqa: E402

NULL_KERNEL_SRC = r"""
int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)inputs;
    (void)outputs;
    (void)payload;
    (void)payload_capacity;
    (void)user_param;
    return FTLC_OK;
}
"""


def pct(vals: list[float], p: float) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, int(len(s) * p))
    return s[idx]


def bench_raw_rtt(binary: Path, arena: SharedArena, iters: int = 2000) -> dict[str, float]:
    # 1. Watchdog path (WorkerProcess with select.select per call)
    sel_us: list[float] = []
    with WorkerProcess(binary, arena, timeout_s=5.0) as w:
        for _ in range(100):
            w.execute_raw(0, 0, 0)
        for _ in range(iters):
            t0 = time.perf_counter_ns()
            w.execute_raw(0, 0, 0)
            sel_us.append((time.perf_counter_ns() - t0) / 1000.0)

        # 2. Fast-path without select.select (pure os.write + os.read)
        in_fd = w._stdin_fd
        out_fd = w._stdout_fd
        req = bytearray(REQ_FRAME_STRUCT.size)
        raw_us: list[float] = []
        for i in range(100):
            REQ_FRAME_STRUCT.pack_into(req, 0, REQ_MAGIC, i + 1, 0, 0, 0, 0, 0)
            os.write(in_fd, req)
            os.read(out_fd, 16)
        for i in range(iters):
            REQ_FRAME_STRUCT.pack_into(req, 0, REQ_MAGIC, i + 1000, 0, 0, 0, 0, 0)
            t0 = time.perf_counter_ns()
            os.write(in_fd, req)
            resp = os.read(out_fd, 16)
            raw_us.append((time.perf_counter_ns() - t0) / 1000.0)
            assert len(resp) == 16
        # Verify seq matches on last frame
        r_seq, status, _ = RESP_FRAME_STRUCT.unpack_from(resp, 0)
        assert r_seq == (iters - 1) + 1000 and status == 0

    return {
        "select_p50_us": pct(sel_us, 0.50),
        "select_p95_us": pct(sel_us, 0.95),
        "select_p99_us": pct(sel_us, 0.99),
        "raw_p50_us": pct(raw_us, 0.50),
        "raw_p95_us": pct(raw_us, 0.95),
        "raw_p99_us": pct(raw_us, 0.99),
    }


def bench_payload_sweep(binary: Path) -> list[dict[str, float]]:
    sizes = [
        ("4 KiB", 4 * 1024),
        ("64 KiB", 64 * 1024),
        ("1 MiB", 1 * 1024 * 1024),
        ("8 MiB", 8 * 1024 * 1024),
        ("32 MiB", 32 * 1024 * 1024),
        ("64 MiB", 64 * 1024 * 1024),
    ]
    rows: list[dict[str, float]] = []
    # Single slot sized for 64 MiB payload (fits comfortably inside 2 GiB /dev/shm)
    with SharedArena(num_slots=2, slot_bytes=64 * 1024 * 1024, name_prefix="ftlc_b_ipc") as arena:
        with WorkerProcess(binary, arena, timeout_s=5.0) as w:
            for label, nbytes in sizes:
                iters = 400 if nbytes <= 1 * 1024 * 1024 else (100 if nbytes <= 8 * 1024 * 1024 else 30)
                src = torch.ones((nbytes,), dtype=torch.uint8)
                src_np = src.numpy()

                copy_ms: list[float] = []
                ipc_ms: list[float] = []
                wrap_ms: list[float] = []
                tot_1c_ms: list[float] = []
                tot_0c_ms: list[float] = []

                # Warmup
                for _ in range(5):
                    with arena.acquire_slot() as lease:
                        off = lease.alloc_tensor(Dtype.U8, (nbytes,), nbytes, is_output=False)
                        lease.payload_view(off, nbytes)[:] = src_np
                        w.execute(lease)
                        _ = torch.frombuffer(arena.mm, dtype=torch.uint8, count=nbytes, offset=lease.abs_offset(off))

                # 1-copy pragmatic path (memcpy CPU tensor -> shm -> dispatch -> frombuffer wrap)
                for _ in range(iters):
                    with arena.acquire_slot() as lease:
                        off = lease.alloc_tensor(Dtype.U8, (nbytes,), nbytes, is_output=False)
                        t0 = time.perf_counter_ns()
                        lease.payload_view(off, nbytes)[:] = src_np
                        t1 = time.perf_counter_ns()
                        w.execute(lease)
                        t2 = time.perf_counter_ns()
                        view = torch.frombuffer(arena.mm, dtype=torch.uint8, count=nbytes, offset=lease.abs_offset(off))
                        t3 = time.perf_counter_ns()
                        del view
                        copy_ms.append((t1 - t0) / 1e6)
                        ipc_ms.append((t2 - t1) / 1e6)
                        wrap_ms.append((t3 - t2) / 1e6)
                        tot_1c_ms.append((t3 - t0) / 1e6)

                # 0-copy path (tensor already in shm -> dispatch -> frombuffer wrap)
                with arena.acquire_slot() as lease:
                    off = lease.alloc_tensor(Dtype.U8, (nbytes,), nbytes, is_output=False)
                    lease.payload_view(off, nbytes)[:] = src_np
                    for _ in range(iters):
                        t0 = time.perf_counter_ns()
                        w.execute(lease)
                        view = torch.frombuffer(arena.mm, dtype=torch.uint8, count=nbytes, offset=lease.abs_offset(off))
                        t1 = time.perf_counter_ns()
                        del view
                        tot_0c_ms.append((t1 - t0) / 1e6)

                med_copy = pct(copy_ms, 0.50)
                med_ipc = pct(ipc_ms, 0.50)
                med_wrap = pct(wrap_ms, 0.50)
                med_1c = pct(tot_1c_ms, 0.50)
                med_0c = pct(tot_0c_ms, 0.50)
                bw_gbs = (nbytes / 1e9) / (med_copy / 1e3) if med_copy > 0 else 0.0
                rows.append({
                    "label": label,
                    "nbytes": nbytes,
                    "copy_ms": med_copy,
                    "ipc_ms": med_ipc,
                    "wrap_ms": med_wrap,
                    "total_1copy_ms": med_1c,
                    "total_0copy_ms": med_0c,
                    "copy_gbs": bw_gbs,
                })
    return rows


def main() -> None:
    print("=== Benchmark 1: Null Kernel IPC Floor & Copy Bandwidth ===")
    with tempfile.TemporaryDirectory(prefix="ftlc_b_ipc_") as td:
        k_ftlc = compile_kernel(NULL_KERNEL_SRC, backend="ftlc", cache_dir=td)
        k_gcc = compile_kernel(NULL_KERNEL_SRC, backend="gcc", cache_dir=td)
        print(f"Compile (null kernel): ftlc={k_ftlc.compile_time_ms:.2f} ms | gcc={k_gcc.compile_time_ms:.2f} ms")

        with SharedArena(num_slots=2, slot_bytes=4096, name_prefix="ftlc_b_rtt") as arena:
            rtt_ftlc = bench_raw_rtt(k_ftlc.binary_path, arena)
            rtt_gcc = bench_raw_rtt(k_gcc.binary_path, arena)
        print("\nControl-Plane Round-Trip Latency (0 B, 2000 iters):")
        print(f"  {'Worker':<8} {'select p50':>11} {'select p95':>11} {'select p99':>11} | {'raw p50':>9} {'raw p95':>9} {'raw p99':>9}")
        for name, r in (("ftlc", rtt_ftlc), ("gcc", rtt_gcc)):
            print(
                f"  {name:<8} {r['select_p50_us']:>8.2f} us {r['select_p95_us']:>8.2f} us {r['select_p99_us']:>8.2f} us | "
                f"{r['raw_p50_us']:>6.2f} us {r['raw_p95_us']:>6.2f} us {r['raw_p99_us']:>6.2f} us"
            )

        rows = bench_payload_sweep(k_ftlc.binary_path)
        print("\nPayload Sweep (median ms, ftlc worker):")
        print(f"  {'Size':<8} {'memcpy':>10} {'IPC':>10} {'wrap':>10} {'1-copy tot':>12} {'0-copy tot':>12} {'copy GB/s':>10}")
        for r in rows:
            print(
                f"  {r['label']:<8} {r['copy_ms']:>7.4f} ms {r['ipc_ms']:>7.4f} ms {r['wrap_ms']:>7.4f} ms "
                f"{r['total_1copy_ms']:>9.4f} ms {r['total_0copy_ms']:>9.4f} ms {r['copy_gbs']:>10.2f}"
            )


if __name__ == "__main__":
    main()
