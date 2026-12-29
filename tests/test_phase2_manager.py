#!/usr/bin/env python3
"""Phase 2 verification suite: compiler cache, diagnostics, SharedArena, and WorkerProcess."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import struct
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftlc_udf import (  # noqa: E402
    ALIGNMENT,
    Dtype,
    FtlcArenaFullError,
    FtlcCompileError,
    FtlcKernelError,
    FtlcTimeoutError,
    FtlcWorkerCrashError,
    SharedArena,
    Status,
    WorkerProcess,
    compile_kernel,
)

KERNEL_SRC = r"""
int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;

    /* Chaos control codes */
    if (user_param == 1001u) return 7;
    if (user_param == 1002u) {
        volatile int* p = nullptr;
        *p = 1; /* SIGSEGV */
    }
    if (user_param == 1003u) {
        volatile uint32_t x = 0;
        for (;;) { x += 1u; } /* timeout hang */
    }
    if (user_param == 1004u) {
        return 0; /* null kernel for RTT measurement */
    }

    if (inputs.count != 1u || outputs.count != 1u) return 1;
    const FtlcTensorDesc* in_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* out_d = ftlc_span_get(outputs, 0u);
    uint64_t n = 0u;
    if (!ftlc_desc_numel(in_d, &n)) return 2;

    const int64_t* src = (const int64_t*)ftlc_tensor_cdata(in_d, payload);
    int64_t* dst = (int64_t*)ftlc_tensor_data(out_d, payload);
    int64_t add = (int64_t)user_param;
    for (uint64_t i = 0u; i < n; ++i) {
        dst[i] = src[i] * 3 + add;
    }
    return FTLC_OK;
}
"""

BAD_KERNEL_SRC = """int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    int missing = no_such_symbol_xyz;
    return missing;
}
"""


def test_compiler_cache_and_diagnostics(cache_dir: Path) -> dict[str, Path]:
    bins: dict[str, Path] = {}
    for backend in ("ftlc", "gcc", "gcc-mold"):
        res1 = compile_kernel(KERNEL_SRC, backend=backend, cache_dir=cache_dir, debug_bounds=True)
        assert not res1.cache_hit
        assert res1.binary_path.is_file()
        assert res1.compile_time_ms > 0

        res2 = compile_kernel(KERNEL_SRC, backend=backend, cache_dir=cache_dir, debug_bounds=True)
        assert res2.cache_hit
        assert res2.binary_path == res1.binary_path
        assert res2.cache_key == res1.cache_key

        # Changing flags invalidates cache key
        res3 = compile_kernel(KERNEL_SRC, backend=backend, cache_dir=cache_dir, debug_bounds=False)
        assert not res3.cache_hit
        assert res3.cache_key != res1.cache_key

        print(f"[PASS] compiler cache ({backend}): cold={res1.compile_time_ms:.2f} ms, hit={res2.cache_hit}")
        bins[backend] = res1.binary_path

    # Structured diagnostics with exact user line number (#line 1 "user_kernel.c")
    for backend in ("ftlc", "gcc"):
        try:
            compile_kernel(BAD_KERNEL_SRC, backend=backend, cache_dir=cache_dir)
            raise AssertionError(f"expected FtlcCompileError for {backend}")
        except FtlcCompileError as exc:
            assert exc.diagnostics, f"expected parsed diagnostics for {backend}: {exc}"
            err = exc.diagnostics[0]
            assert err.line == 8, f"{backend}: expected line 8, got {err.line} ({err})"
            assert "user_kernel.c" in err.file, f"{backend}: unexpected file {err.file}"
            assert "no_such_symbol_xyz" in err.message
            print(f"[PASS] compiler diagnostics ({backend}): {err.file}:{err.line}:{err.col} -> {err.message}")

    return bins


def test_arena_ring_and_lifetimes() -> None:
    class Holder:
        pass

    with SharedArena(num_slots=3, slot_bytes=4096, name_prefix="ftlc_p2_test") as arena:
        arena_path = arena.path
        if arena.is_unlinked:
            assert not os.path.exists(arena_path)
        else:
            assert os.path.exists(arena_path)

        l0 = arena.acquire_slot()
        l1 = arena.acquire_slot()
        l2 = arena.acquire_slot()
        assert {l0.slot_id, l1.slot_id, l2.slot_id} == {0, 1, 2}
        assert arena.in_use_slots == 3

        # 4th acquire must refuse instead of overwriting a live slot
        try:
            arena.acquire_slot()
            raise AssertionError("expected FtlcArenaFullError")
        except FtlcArenaFullError:
            pass

        # Alignment check on tensor allocations
        off_a = l0.alloc_tensor(Dtype.U8, (13,), 13, is_output=False)
        off_b = l0.alloc_tensor(Dtype.I64, (4,), 32, is_output=True)
        assert off_a == 0
        assert off_b == ALIGNMENT

        # Lifetime binding via weakref.finalize keeps slot pinned until GC
        h = Holder()
        l1.bind_lifetime(h)
        l1.release()
        assert arena.in_use_slots == 3  # still pinned by h
        del h
        gc.collect()
        assert arena.in_use_slots == 2  # released automatically

        reused = arena.acquire_slot()
        assert reused.slot_id == l1.slot_id
        l0.release()
        l2.release()
        reused.release()
        assert arena.in_use_slots == 0

    assert not os.path.exists(arena_path)
    print("[PASS] SharedArena: ring buffer, 64B alignment, full guard, weakref lifetime, cleanup")


def test_worker_execution_chaos_and_rtt(backend: str, binary: Path) -> None:
    with SharedArena(num_slots=4, slot_bytes=65536, name_prefix=f"ftlc_p2_{backend}") as arena:
        with WorkerProcess(binary, arena, timeout_s=0.25, auto_respawn=True) as worker:
            # 1. Normal execution
            with arena.acquire_slot() as lease:
                count = 64
                vals = list(range(-20, 44))
                nbytes = count * 8
                in_off = lease.alloc_tensor(Dtype.I64, (count,), nbytes, is_output=False)
                out_off = lease.alloc_tensor(Dtype.I64, (count,), nbytes, is_output=True)
                lease.write_bytes(in_off, struct.pack(f"<{count}q", *vals))
                resp = worker.execute(lease, user_param=5)
                assert resp.status_code == 0
                out_vals = struct.unpack(f"<{count}q", lease.payload_view(out_off, nbytes))
                assert out_vals == tuple(x * 3 + 5 for x in vals)

            # 2. User error code (positive) -> FtlcKernelError, worker stays alive
            orig_pid = worker.pid
            with arena.acquire_slot() as lease:
                try:
                    worker.execute(lease, user_param=1001)
                    raise AssertionError("expected FtlcKernelError")
                except FtlcKernelError as exc:
                    assert exc.status_code == 7
            assert worker.alive and worker.pid == orig_pid

            # 3. Runtime error code (negative) -> FtlcKernelError, worker stays alive
            try:
                worker.execute_raw(999, 0, 0)
                raise AssertionError("expected FtlcKernelError for BAD_SLOT")
            except FtlcKernelError as exc:
                assert exc.status_code == Status.ERR_BAD_SLOT
            assert worker.alive and worker.pid == orig_pid

            # 4. SIGSEGV -> FtlcWorkerCrashError, then auto-respawn succeeds
            with arena.acquire_slot() as lease:
                try:
                    worker.execute(lease, user_param=1002)
                    raise AssertionError("expected FtlcWorkerCrashError")
                except FtlcWorkerCrashError as exc:
                    assert exc.signal_name == "SIGSEGV", f"unexpected signal: {exc}"
            assert not worker.alive

            # Next call auto-respawns a fresh worker
            with arena.acquire_slot() as lease:
                resp = worker.execute(lease, user_param=1004)
                assert resp.status_code == 0
                assert worker.alive and worker.pid != orig_pid

            # 5. Infinite loop -> FtlcTimeoutError (watchdog kills worker), then auto-respawn
            hung_pid = worker.pid
            with arena.acquire_slot() as lease:
                t0 = time.monotonic()
                try:
                    worker.execute(lease, user_param=1003, timeout_s=0.15)
                    raise AssertionError("expected FtlcTimeoutError")
                except FtlcTimeoutError:
                    dt = time.monotonic() - t0
                    assert 0.10 <= dt < 1.0, f"unexpected timeout duration {dt:.3f}s"
            assert not worker.alive
            # Ensure hung child was reaped (no zombie/orphan)
            try:
                os.kill(hung_pid, 0)
                raise AssertionError(f"hung worker pid={hung_pid} still alive!")
            except ProcessLookupError:
                pass

            # Recover again via auto-respawn and measure raw-FD null-kernel RTT
            rtts_us: list[float] = []
            for _ in range(1000):
                t0 = time.perf_counter_ns()
                resp = worker.execute_raw(0, 0, 0, user_param=1004)
                rtts_us.append((time.perf_counter_ns() - t0) / 1000.0)
                assert resp.status_code == 0
            rtts_us.sort()
            p50 = rtts_us[len(rtts_us) // 2]
            p95 = rtts_us[int(len(rtts_us) * 0.95)]
            print(f"[PASS] worker ({backend}): ops, errors, SIGSEGV+respawn, timeout+reap, RTT p50={p50:.2f} us p95={p95:.2f} us")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="ftlc_p2_cache_") as td:
        bins = test_compiler_cache_and_diagnostics(Path(td))
        test_arena_ring_and_lifetimes()
        for backend in ("ftlc", "gcc"):
            test_worker_execution_chaos_and_rtt(backend, bins[backend])

    leftover = [x for x in os.listdir("/dev/shm") if x.startswith("ftlc_p2_")]
    assert not leftover, f"leaked shm files: {leftover}"
    print("[PASS] /dev/shm clean (0 leaked files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
