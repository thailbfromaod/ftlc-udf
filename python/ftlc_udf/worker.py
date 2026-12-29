"""Persistent child worker process supervisor using raw OS pipe FDs + select watchdog."""
from __future__ import annotations

from dataclasses import dataclass
import errno
import os
from pathlib import Path
import select
import signal
import subprocess
import threading
import time

from .abi import REQ_FRAME_STRUCT, REQ_MAGIC, RESP_FRAME_STRUCT, format_status
from .arena import SharedArena, SlotLease
from .exceptions import FtlcKernelError, FtlcTimeoutError, FtlcWorkerCrashError

_UNSET = object()


@dataclass(frozen=True)
class WorkerResponse:
    seq_id: int
    status_code: int
    kernel_ns: int


def _signal_name(sig: int) -> str:
    try:
        return signal.Signals(sig).name
    except ValueError:
        return f"SIG{sig}"


def _write_all(fd: int, buf: bytes | bytearray | memoryview) -> None:
    mv = memoryview(buf)
    total = len(mv)
    sent = 0
    while sent < total:
        try:
            n = os.write(fd, mv[sent:])
        except InterruptedError:
            continue
        if n <= 0:
            raise BrokenPipeError("short write on worker stdin pipe")
        sent += n


def _drain_stderr(fd: int, max_bytes: int = 4096) -> str:
    chunks: list[bytes] = []
    total = 0
    while total < max_bytes:
        try:
            readable, _, _ = select.select([fd], [], [], 0.01)
        except (InterruptedError, ValueError, OSError):
            break
        if not readable:
            break
        try:
            data = os.read(fd, min(1024, max_bytes - total))
        except OSError:
            break
        if not data:
            break
        chunks.append(data)
        total += len(data)
    return b"".join(chunks).decode("utf-8", errors="replace").strip()


class WorkerProcess:
    """Manages a single warm persistent FTLC/GCC worker attached to a SharedArena."""

    def __init__(
        self,
        binary_path: str | os.PathLike[str],
        arena: SharedArena,
        *,
        timeout_s: float = 5.0,
        auto_respawn: bool = True,
    ) -> None:
        self.binary_path = str(Path(binary_path))
        self.arena = arena
        self.timeout_s = timeout_s
        self.auto_respawn = auto_respawn

        self._proc: subprocess.Popen[bytes] | None = None
        self._stdin_fd: int = -1
        self._stdout_fd: int = -1
        self._stderr_fd: int = -1
        self._seq_id = 0
        self._owner_pid = os.getpid()
        self._req_buf = bytearray(REQ_FRAME_STRUCT.size)
        self._req_view = memoryview(self._req_buf)
        self._resp_buf = bytearray(RESP_FRAME_STRUCT.size)
        self._io_lock = threading.Lock()
        self._closed = False

        self.spawn()

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def spawn(self) -> None:
        with self._io_lock:
            self._spawn_unlocked()

    def _spawn_unlocked(self) -> None:
        if self._proc is not None:
            self._force_cleanup()
        self._owner_pid = os.getpid()
        self._closed = False
        arena_arg, pass_fds = self.arena.worker_arena_arg()
        self._proc = subprocess.Popen(
            [self.binary_path, arena_arg],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            close_fds=True,
            pass_fds=pass_fds,
        )
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None
        assert self._proc.stderr is not None
        self._stdin_fd = self._proc.stdin.fileno()
        self._stdout_fd = self._proc.stdout.fileno()
        self._stderr_fd = self._proc.stderr.fileno()

    def _force_cleanup(self, *, graceful: bool = False) -> tuple[int | None, str]:
        proc = self._proc
        stderr_fd = self._stderr_fd
        stderr_text = ""

        self._proc = None
        self._stdin_fd = -1
        self._stdout_fd = -1
        self._stderr_fd = -1

        if proc is None:
            return None, ""

        if graceful and proc.stdin is not None and not proc.stdin.closed:
            try:
                proc.stdin.close()
            except OSError:
                pass
            try:
                proc.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                pass

        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                pass

        if stderr_fd >= 0:
            stderr_text = _drain_stderr(stderr_fd)

        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except OSError:
                    pass

        return proc.returncode, stderr_text

    def _raise_crash(self, reason: str) -> None:
        rc, stderr_text = self._force_cleanup(graceful=False)
        sig_num: int | None = None
        sig_name: str | None = None
        if rc is not None:
            if rc < 0:
                sig_num = -rc
                sig_name = _signal_name(sig_num)
            elif rc > 128:
                sig_num = rc - 128
                sig_name = _signal_name(sig_num)
        detail = f"{reason} (exit_code={rc}"
        if sig_name:
            detail += f", signal={sig_name}"
        detail += ")"
        if stderr_text:
            detail += f": {stderr_text}"
        raise FtlcWorkerCrashError(
            detail,
            returncode=-1 if rc is None else rc,
            signal_num=sig_num,
            signal_name=sig_name,
            stderr=stderr_text,
        )

    def _read_resp_into(self, timeout_s: float | None) -> None:
        fd = self._stdout_fd
        n = RESP_FRAME_STRUCT.size
        mv = memoryview(self._resp_buf)
        got = 0
        if timeout_s is None:
            # Fast path: skip select.select() syscall (~9.5 us saved per batch).
            while got < n:
                try:
                    chunk = os.read(fd, n - got)
                except InterruptedError:
                    continue
                if not chunk:
                    raise EOFError()
                mv[got : got + len(chunk)] = chunk
                got += len(chunk)
            return

        deadline = time.monotonic() + timeout_s
        while got < n:
            remaining = max(0.0, deadline - time.monotonic())
            if remaining <= 0.0:
                raise TimeoutError()
            try:
                readable, _, _ = select.select([fd], [], [], remaining)
            except InterruptedError:
                continue
            if not readable:
                raise TimeoutError()
            try:
                chunk = os.read(fd, n - got)
            except InterruptedError:
                continue
            if not chunk:
                raise EOFError()
            mv[got : got + len(chunk)] = chunk
            got += len(chunk)

    def execute_raw(
        self,
        slot_id: int,
        num_inputs: int,
        num_outputs: int,
        *,
        user_param: int = 0,
        flags: int = 0,
        magic: int = REQ_MAGIC,
        timeout_s: float | None | object = _UNSET,
        check_status: bool = True,
    ) -> WorkerResponse:
        with self._io_lock:
            if self._closed:
                raise RuntimeError("WorkerProcess is closed")
            if os.getpid() != self._owner_pid:
                # Fork safety: never share parent's pipe FDs in a forked child.
                raise RuntimeError("WorkerProcess used from a forked child PID; spawn a per-process worker")
            if not self.alive:
                if self.auto_respawn:
                    self._spawn_unlocked()
                else:
                    self._raise_crash("Worker process is not running")

            self._seq_id = (self._seq_id + 1) & 0xFFFFFFFF
            seq_id = self._seq_id
            REQ_FRAME_STRUCT.pack_into(
                self._req_buf, 0, magic, seq_id, slot_id, num_inputs, num_outputs, flags, user_param
            )

            try:
                _write_all(self._stdin_fd, self._req_view)
            except OSError as exc:
                if exc.errno in (errno.EPIPE, errno.EBADF) or isinstance(exc, BrokenPipeError):
                    self._raise_crash("Worker stdin pipe broken during dispatch")
                raise

            effective_timeout: float | None = (
                self.timeout_s if timeout_s is _UNSET else timeout_s  # type: ignore[assignment]
            )
            try:
                self._read_resp_into(effective_timeout)
            except TimeoutError:
                self._force_cleanup(graceful=False)
                raise FtlcTimeoutError(
                    0.0 if effective_timeout is None else effective_timeout, seq_id
                ) from None
            except EOFError:
                self._raise_crash("Worker exited unexpectedly while awaiting response")

            r_seq, status_code, kernel_ns = RESP_FRAME_STRUCT.unpack_from(self._resp_buf, 0)
            if r_seq != seq_id:
                self._raise_crash(f"Protocol desync: expected seq_id={seq_id}, got {r_seq}")
            if status_code != 0:
                # Drain stderr non-blockingly so repeated errors never fill the 64 KiB pipe buffer.
                stderr_text = _drain_stderr(self._stderr_fd) if self._stderr_fd >= 0 else ""
                if check_status:
                    raise FtlcKernelError(status_code, format_status(status_code), stderr=stderr_text)
            return WorkerResponse(seq_id=r_seq, status_code=status_code, kernel_ns=kernel_ns)

    def execute(
        self,
        lease: SlotLease,
        *,
        user_param: int = 0,
        flags: int = 0,
        timeout_s: float | None | object = _UNSET,
        check_status: bool = True,
    ) -> WorkerResponse:
        return self.execute_raw(
            lease.slot_id,
            lease.num_inputs,
            lease.num_outputs,
            user_param=user_param,
            flags=flags,
            timeout_s=timeout_s,
            check_status=check_status,
        )

    def close(self) -> None:
        with self._io_lock:
            if self._closed:
                return
            self._closed = True
            self._force_cleanup(graceful=True)

    def __enter__(self) -> "WorkerProcess":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
