"""Typed exceptions for ftlc-torch-udf."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


class FtlcUdfError(RuntimeError):
    """Base error for all ftlc-torch-udf failures."""


@dataclass(frozen=True)
class CompilerDiagnostic:
    severity: str
    file: str
    line: int
    col: int
    message: str


class FtlcCompileError(FtlcUdfError):
    """Raised when FTLC or GCC fails to compile a kernel."""

    def __init__(
        self,
        message: str,
        *,
        backend: str,
        returncode: int,
        stderr: str = "",
        diagnostics: Sequence[CompilerDiagnostic] = (),
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.returncode = returncode
        self.stderr = stderr
        self.diagnostics = tuple(diagnostics)


class FtlcTimeoutError(FtlcUdfError):
    """Raised when a worker kernel exceeds the watchdog timeout."""

    def __init__(self, timeout_s: float, seq_id: int) -> None:
        super().__init__(f"Worker timed out after {timeout_s:.3f}s (seq_id={seq_id})")
        self.timeout_s = timeout_s
        self.seq_id = seq_id


class FtlcWorkerCrashError(FtlcUdfError):
    """Raised when the worker child process crashes or exits unexpectedly."""

    def __init__(
        self,
        message: str,
        *,
        returncode: int,
        signal_num: int | None = None,
        signal_name: str | None = None,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.signal_num = signal_num
        self.signal_name = signal_name
        self.stderr = stderr


class FtlcKernelError(FtlcUdfError):
    """Raised when the runtime or user kernel returns a non-zero status code."""

    def __init__(self, status_code: int, message: str, *, stderr: str = "") -> None:
        full_msg = f"{message}: {stderr}" if stderr else message
        super().__init__(full_msg)
        self.status_code = status_code
        self.stderr = stderr


class FtlcArenaFullError(FtlcUdfError):
    """Raised when all K ring-buffer slots in SharedArena are currently in use."""
