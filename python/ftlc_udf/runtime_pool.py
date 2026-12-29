"""Shared fork-safe, spawn-pickleable per-PID runtime pool for FtlcKernel & FtlcArrowKernel."""
from __future__ import annotations

import atexit
from dataclasses import dataclass
import os
import threading
from typing import Callable
import weakref

from .arena import SharedArena
from .compiler import CompiledKernel
from .worker import WorkerProcess


@dataclass(eq=False)
class _LocalRuntime:
    owner_pid: int
    arena: SharedArena
    worker: WorkerProcess

    def close(self) -> None:
        self.worker.close()
        self.arena.close()


_ALL_LOCAL_RUNTIMES: set[weakref.ReferenceType[_LocalRuntime]] = set()
_RUNTIME_REG_LOCK = threading.Lock()


def _cleanup_pid_runtimes() -> None:
    cur_pid = os.getpid()
    with _RUNTIME_REG_LOCK:
        refs = list(_ALL_LOCAL_RUNTIMES)
    for ref in refs:
        rt = ref()
        if rt is not None and rt.owner_pid == cur_pid:
            rt.close()


atexit.register(_cleanup_pid_runtimes)


class _WorkerInitCallable:
    """Pickleable DataLoader worker_init_fn that eagerly warms this PID's worker."""

    def __init__(self, kernel: "_ProcessLocalKernel") -> None:
        self._kernel = kernel

    def __call__(self, _worker_id: int) -> None:
        self._kernel._ensure_local_runtime()


class _ProcessLocalKernel:
    """Base class owning a lazily spawned, fork/spawn-safe (SharedArena, WorkerProcess) pair."""

    compiled: CompiledKernel
    num_slots: int
    slot_bytes: int
    timeout_s: float | None
    auto_respawn: bool
    _arena_prefix: str
    _local: _LocalRuntime | None
    _lock: threading.Lock
    last_kernel_ns: int

    def _init_runtime_pool(
        self,
        *,
        compiled: CompiledKernel,
        num_slots: int,
        slot_bytes: int,
        timeout_s: float | None,
        auto_respawn: bool,
        arena_prefix: str,
    ) -> None:
        self.compiled = compiled
        self.num_slots = num_slots
        self.slot_bytes = slot_bytes
        self.timeout_s = timeout_s
        self.auto_respawn = auto_respawn
        self._arena_prefix = arena_prefix
        self._local = None
        self._lock = threading.Lock()
        self.last_kernel_ns = 0

    def _ensure_local_runtime(self) -> _LocalRuntime:
        pid = os.getpid()
        rt = self._local
        if rt is not None and rt.owner_pid == pid and not rt.arena.closed:
            return rt
        with self._lock:
            rt = self._local
            if rt is not None and rt.owner_pid == pid and not rt.arena.closed:
                return rt
            # If inherited across fork(), intentionally drop reference without closing parent FDs.
            arena = SharedArena(
                num_slots=self.num_slots,
                slot_bytes=self.slot_bytes,
                name_prefix=self._arena_prefix,
            )
            try:
                worker = WorkerProcess(
                    self.compiled.binary_path,
                    arena,
                    timeout_s=self.timeout_s,
                    auto_respawn=self.auto_respawn,
                )
            except Exception:
                arena.close()
                raise
            rt = _LocalRuntime(owner_pid=pid, arena=arena, worker=worker)
            try:
                with _RUNTIME_REG_LOCK:
                    _ALL_LOCAL_RUNTIMES.add(weakref.ref(rt))
            except Exception:
                rt.close()
                raise
            self._local = rt
            return rt

    @property
    def current_worker_pid(self) -> int | None:
        rt = self._local
        if rt is None or rt.owner_pid != os.getpid():
            return None
        return rt.worker.pid

    @property
    def current_arena_path(self) -> str | None:
        rt = self._local
        if rt is None or rt.owner_pid != os.getpid():
            return None
        return rt.arena.path

    def make_worker_init_fn(self) -> Callable[[int], None]:
        """Return a pickleable DataLoader worker_init_fn that eagerly spawns the worker."""
        return _WorkerInitCallable(self)

    def close(self) -> None:
        with self._lock:
            rt = self._local
            self._local = None
        if rt is not None and rt.owner_pid == os.getpid():
            rt.close()

    def __enter__(self):
        self._ensure_local_runtime()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
