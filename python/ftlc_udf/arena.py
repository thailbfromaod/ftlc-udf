"""Shared-memory ring-buffer arena (/dev/shm + mmap) with slot lifetime tracking."""
from __future__ import annotations

import atexit
import ctypes
import itertools
import mmap
import os
from pathlib import Path
import tempfile
import threading
from typing import Sequence
import weakref

from .abi import (
    ALIGNMENT,
    HEADER_SIZE,
    MAX_TENSORS,
    SLOT_META_SIZE,
    Dtype,
    align_up,
    pack_arena_header,
    pack_tensor_desc_into,
)
from .exceptions import FtlcArenaFullError

_ARENA_SEQ = itertools.count()
_LIVE_ARENAS: set[weakref.ReferenceType["SharedArena"]] = set()
_LIVE_LOCK = threading.Lock()


def _cleanup_all_arenas() -> None:
    with _LIVE_LOCK:
        refs = list(_LIVE_ARENAS)
    for ref in refs:
        arena = ref()
        if arena is not None:
            arena.close()


atexit.register(_cleanup_all_arenas)


def _default_shm_dir() -> Path:
    shm = Path("/dev/shm")
    if shm.is_dir() and os.access(shm, os.W_OK | os.X_OK):
        return shm
    return Path(tempfile.gettempdir())


class _SlotPin:
    """Ref-counted RAII pin that releases a SharedArena slot when garbage-collected.

    Attach to a C++ buffer owner (e.g. ctypes array passed to torch.frombuffer, or
    `base=(mm, pin)` passed to pyarrow.foreign_buffer) so slices, views, and extracted
    columns keep the ring slot pinned until the LAST underlying buffer reference drops.
    """

    __slots__ = ("_arena", "_slot_id", "_released")

    def __init__(self, arena: "SharedArena", slot_id: int) -> None:
        self._arena = arena
        self._slot_id = slot_id
        self._released = False
        arena._inc_ref(slot_id)

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._arena._dec_ref(self._slot_id)

    def __del__(self) -> None:
        self.release()


class SlotLease:
    """Exclusive/ref-counted handle to one slot inside a SharedArena."""

    __slots__ = (
        "_arena",
        "slot_id",
        "meta_offset",
        "payload_offset",
        "payload_capacity",
        "_bump",
        "_num_inputs",
        "_num_outputs",
        "_released",
    )

    def __init__(
        self,
        arena: "SharedArena",
        slot_id: int,
        meta_offset: int,
        payload_offset: int,
        payload_capacity: int,
    ) -> None:
        self._arena = arena
        self.slot_id = slot_id
        self.meta_offset = meta_offset
        self.payload_offset = payload_offset
        self.payload_capacity = payload_capacity
        self._bump = 0
        self._num_inputs = 0
        self._num_outputs = 0
        self._released = False

    @property
    def num_inputs(self) -> int:
        return self._num_inputs

    @property
    def num_outputs(self) -> int:
        return self._num_outputs

    def alloc_tensor(
        self,
        dtype: Dtype,
        shape: Sequence[int],
        byte_length: int,
        *,
        is_output: bool = False,
    ) -> int:
        """Reserve a 64-byte-aligned region in the slot payload and write its TensorDesc.

        Returns the relative byte_offset within the slot payload.
        """
        idx = self._num_inputs + self._num_outputs
        if idx >= MAX_TENSORS:
            raise ValueError(f"slot supports at most {MAX_TENSORS} tensors")
        if not is_output and self._num_outputs > 0:
            raise ValueError("all input tensors must be allocated before output tensors")

        rel_offset = self._bump
        aligned_end = align_up(rel_offset + byte_length, ALIGNMENT)
        if aligned_end > self.payload_capacity:
            raise MemoryError(
                f"slot payload exhausted: need {aligned_end} B, capacity={self.payload_capacity} B"
            )

        if is_output:
            self._num_outputs += 1
        else:
            self._num_inputs += 1
        self._bump = aligned_end

        desc_offset = self.meta_offset + idx * 64
        pack_tensor_desc_into(
            self._arena._view,
            desc_offset,
            dtype,
            shape,
            rel_offset,
            byte_length,
            is_output=is_output,
        )
        return rel_offset

    def write_bytes(self, rel_offset: int, data: bytes | bytearray | memoryview) -> None:
        start = self.payload_offset + rel_offset
        end = start + len(data)
        self._arena._view[start:end] = data

    def abs_offset(self, rel_offset: int) -> int:
        return self.payload_offset + rel_offset

    def abs_address(self, rel_offset: int) -> int:
        return self._arena.base_address + self.payload_offset + rel_offset

    def payload_view(self, rel_offset: int, byte_length: int) -> memoryview:
        start = self.payload_offset + rel_offset
        return self._arena._view[start : start + byte_length]

    def make_pin(self) -> _SlotPin:
        """Create an RAII pin keeping this slot reserved until the pin is GC'd."""
        return _SlotPin(self._arena, self.slot_id)

    def pinned_ctypes_buffer(self, rel_offset: int, byte_length: int):
        """Return a ctypes uint8 array over the mmap slice pinned to this slot's lifetime."""
        abs_off = self.payload_offset + rel_offset
        buf = (ctypes.c_uint8 * byte_length).from_buffer(self._arena.mm, abs_off)
        buf._ftlc_slot_pin = self.make_pin()
        return buf

    def pin(self) -> None:
        self._arena._inc_ref(self.slot_id)

    def bind_lifetime(self, obj: object) -> None:
        """Keep this slot reserved until `obj` is garbage-collected."""
        self._arena._inc_ref(self.slot_id)
        weakref.finalize(obj, self._arena._dec_ref, self.slot_id)

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._arena._dec_ref(self.slot_id)

    def __enter__(self) -> "SlotLease":
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


class SharedArena:
    """Single MAP_SHARED arena file divided into a K-slot ring buffer."""

    def __init__(
        self,
        *,
        num_slots: int = 4,
        slot_bytes: int = 16 * 1024 * 1024,
        shm_dir: str | os.PathLike[str] | None = None,
        name_prefix: str = "ftlc_udf",
    ) -> None:
        if num_slots <= 0:
            raise ValueError(f"num_slots must be >= 1, got {num_slots}")
        if slot_bytes <= 0 or (slot_bytes % ALIGNMENT) != 0:
            raise ValueError(f"slot_bytes must be a positive multiple of {ALIGNMENT}")

        self.num_slots = num_slots
        self.payload_capacity = slot_bytes
        self.slot_size = SLOT_META_SIZE + slot_bytes
        self.total_size = HEADER_SIZE + num_slots * self.slot_size

        base_dir = Path(shm_dir) if shm_dir is not None else _default_shm_dir()
        arena_id = next(_ARENA_SEQ)
        self.path = str(base_dir / f"{name_prefix}_{os.getpid()}_{arena_id}.arena")

        self._lock = threading.Lock()
        self._refcounts = [0] * num_slots
        self._cursor = 0
        self._closed = False
        self._owner_pid = os.getpid()

        self._fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        self._unlinked = False
        try:
            os.ftruncate(self._fd, self.total_size)
            self.mm = mmap.mmap(self._fd, self.total_size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            # Capture mmap virtual base address without holding a persistent buffer export.
            _probe = ctypes.c_char.from_buffer(self.mm)
            self.base_address = ctypes.addressof(_probe)
            del _probe
            self._view = memoryview(self.mm)
            self._view[0:HEADER_SIZE] = pack_arena_header(num_slots, slot_bytes)
            # On Linux, unlink immediately so /dev/shm never leaks even on SIGKILL / os._exit().
            # Child workers reopen the same inode via pass_fds=(fd,) + /proc/self/fd/<fd>.
            if os.path.isdir("/proc/self/fd"):
                os.unlink(self.path)
                self._unlinked = True
        except Exception:
            os.close(self._fd)
            if not self._unlinked and os.path.exists(self.path):
                os.unlink(self.path)
            raise

        self._self_ref = weakref.ref(self)
        with _LIVE_LOCK:
            _LIVE_ARENAS.add(self._self_ref)

    @property
    def fd(self) -> int:
        return self._fd

    @property
    def is_unlinked(self) -> bool:
        return self._unlinked

    def worker_arena_arg(self) -> tuple[str, tuple[int, ...]]:
        """Return (argv_path, pass_fds) for spawning/respawning a child worker."""
        if self._unlinked:
            return f"/proc/self/fd/{self._fd}", (self._fd,)
        return self.path, ()

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def in_use_slots(self) -> int:
        with self._lock:
            return sum(1 for c in self._refcounts if c > 0)

    def _inc_ref(self, slot_id: int) -> None:
        with self._lock:
            self._refcounts[slot_id] += 1

    def _dec_ref(self, slot_id: int) -> None:
        with self._lock:
            if self._refcounts[slot_id] > 0:
                self._refcounts[slot_id] -= 1

    def acquire_slot(self) -> SlotLease:
        if self._closed:
            raise RuntimeError("SharedArena is closed")
        with self._lock:
            for offset in range(self.num_slots):
                slot_id = (self._cursor + offset) % self.num_slots
                if self._refcounts[slot_id] == 0:
                    self._refcounts[slot_id] = 1
                    self._cursor = (slot_id + 1) % self.num_slots
                    meta_offset = HEADER_SIZE + slot_id * self.slot_size
                    payload_offset = meta_offset + SLOT_META_SIZE
                    return SlotLease(
                        self,
                        slot_id,
                        meta_offset,
                        payload_offset,
                        self.payload_capacity,
                    )
        raise FtlcArenaFullError(
            f"All {self.num_slots} arena slots are currently pinned by live views"
        )

    def release_view_for_close(self) -> None:
        """Release internal memoryview before closing mmap (called by close())."""
        if hasattr(self, "_view") and self._view is not None:
            self._view.release()
            self._view = None  # type: ignore[assignment]

    def close(self, *, unlink: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True

        with _LIVE_LOCK:
            _LIVE_ARENAS.discard(self._self_ref)

        try:
            self.release_view_for_close()
        except BufferError:
            pass
        try:
            self.mm.close()
        except BufferError:
            pass
        try:
            os.close(self._fd)
        except OSError:
            pass

        if unlink and not self._unlinked and os.getpid() == self._owner_pid and os.path.exists(self.path):
            try:
                os.unlink(self.path)
                self._unlinked = True
            except OSError:
                pass

    def __enter__(self) -> "SharedArena":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
