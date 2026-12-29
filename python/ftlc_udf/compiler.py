"""Content-addressed C23 compiler driver for ftlc-torch-udf."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Sequence

from .exceptions import CompilerDiagnostic, FtlcCompileError

def _find_runtime_dir() -> Path:
    """Locate runtime headers/vendor dir in installed wheels or source checkouts."""
    bundled = Path(__file__).resolve().parent / "_runtime"
    if (bundled / "ftlc_udf_runtime.h").is_file():
        return bundled
    return Path(__file__).resolve().parents[2] / "runtime"


_DEFAULT_RUNTIME_DIR = _find_runtime_dir()
_DEFAULT_RUNTIME_HEADER = _DEFAULT_RUNTIME_DIR / "ftlc_udf_runtime.h"
_DEFAULT_NANOARROW_DIR = _DEFAULT_RUNTIME_DIR / "vendor" / "nanoarrow"
_DEFAULT_CACHE_DIR = Path(os.environ.get("FTLC_UDF_CACHE_DIR", Path.home() / ".cache" / "ftlc_udf"))

_GCC_DIAG_RE = re.compile(r"^(?P<file>.+?):(?P<line>\d+):(?P<col>\d+):\s*(?P<sev>fatal error|error|warning|note):\s*(?P<msg>.+)$")
_VERSION_CACHE: dict[str, str] = {}
_NANOARROW_DIGEST_CACHE: bytes | None = None

SUPPORTED_BACKENDS = ("ftlc", "gcc", "gcc-mold")


def _get_nanoarrow_digest(na_root: Path) -> bytes:
    global _NANOARROW_DIGEST_CACHE
    if _NANOARROW_DIGEST_CACHE is not None:
        return _NANOARROW_DIGEST_CACHE
    h = hashlib.sha256()
    for rel in (
        "src/nanoarrow.c",
        "src/nanoarrow_ipc.c",
        "src/flatcc.c",
        "include/nanoarrow/nanoarrow.h",
        "include/nanoarrow/nanoarrow_ipc.h",
    ):
        p = na_root / rel
        if p.is_file():
            h.update(rel.encode("utf-8"))
            h.update(b"\0")
            h.update(p.read_bytes())
            h.update(b"\0")
    _NANOARROW_DIGEST_CACHE = h.digest()
    return _NANOARROW_DIGEST_CACHE


@dataclass(frozen=True)
class CompiledKernel:
    binary_path: Path
    source_path: Path
    cache_key: str
    backend: str
    cache_hit: bool
    compile_time_ms: float


def _get_compiler_version(exe: str) -> str:
    cached = _VERSION_CACHE.get(exe)
    if cached is not None:
        return cached
    proc = subprocess.run([exe, "--version"], capture_output=True, text=True)
    # ftlc prints an experimental warning line on stderr; version is on stdout line 1.
    first_line = (proc.stdout or proc.stderr).splitlines()
    version = first_line[0].strip() if first_line else "unknown"
    _VERSION_CACHE[exe] = version
    return version


def _backend_exe(backend: str) -> str:
    if backend == "ftlc":
        return "ftlc"
    if backend in ("gcc", "gcc-mold"):
        return "gcc"
    raise ValueError(f"unsupported backend {backend!r}; expected one of {SUPPORTED_BACKENDS}")


def _wrap_source(user_source: str, source_name: str = "user_kernel.c") -> str:
    # Preserve exact 1-based line numbers from user_source in compiler diagnostics.
    if "ftlc_udf_runtime.h" in user_source:
        return user_source
    return f'#include "ftlc_udf_runtime.h"\n#line 1 "{source_name}"\n{user_source}'


def _parse_ftlc_json_diagnostics(stderr: str) -> list[CompilerDiagnostic]:
    diags: list[CompilerDiagnostic] = []
    for line in stderr.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        diags.append(
            CompilerDiagnostic(
                severity=str(obj.get("severity", "error")),
                file=str(obj.get("file", "")),
                line=int(obj.get("line", 0)),
                col=int(obj.get("col", 0)),
                message=str(obj.get("message", "")),
            )
        )
    return diags


def _parse_gcc_diagnostics(stderr: str) -> list[CompilerDiagnostic]:
    diags: list[CompilerDiagnostic] = []
    for line in stderr.splitlines():
        m = _GCC_DIAG_RE.match(line.strip())
        if not m:
            continue
        diags.append(
            CompilerDiagnostic(
                severity=m.group("sev"),
                file=m.group("file"),
                line=int(m.group("line")),
                col=int(m.group("col")),
                message=m.group("msg"),
            )
        )
    return diags


def _format_compile_error(
    backend: str,
    returncode: int,
    stderr: str,
    diagnostics: Sequence[CompilerDiagnostic],
) -> str:
    header = f"{backend} compilation failed (exit code {returncode})"
    if not diagnostics:
        tail = stderr.strip()
        return f"{header}:\n{tail}" if tail else header
    lines = [header + ":"]
    for d in diagnostics[:10]:
        loc = f"{d.file}:{d.line}:{d.col}" if d.line else d.file
        lines.append(f"  {loc}: {d.severity}: {d.message}")
    if len(diagnostics) > 10:
        lines.append(f"  ... ({len(diagnostics) - 10} more diagnostics)")
    return "\n".join(lines)


def _compute_cache_key(
    wrapped_source: str,
    runtime_header_bytes: bytes,
    compiler_version: str,
    backend: str,
    flags: tuple[str, ...],
    extra_digest: bytes = b"",
) -> str:
    h = hashlib.sha256()
    h.update(backend.encode("utf-8"))
    h.update(b"\0")
    h.update(compiler_version.encode("utf-8"))
    h.update(b"\0")
    h.update("\0".join(flags).encode("utf-8"))
    h.update(b"\0")
    h.update(runtime_header_bytes)
    h.update(b"\0")
    if extra_digest:
        h.update(extra_digest)
        h.update(b"\0")
    h.update(wrapped_source.encode("utf-8"))
    return h.hexdigest()


def compile_kernel(
    source: str,
    *,
    backend: str = "ftlc",
    extra_flags: Sequence[str] = (),
    opt_level: str = "-O3",
    debug_bounds: bool = False,
    arrow_ipc: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    runtime_header: str | os.PathLike[str] | None = None,
    source_name: str = "user_kernel.c",
    force_rebuild: bool = False,
) -> CompiledKernel:
    """Compile a C23 kernel source string with content-addressed caching."""
    exe = _backend_exe(backend)
    header_path = Path(runtime_header) if runtime_header is not None else _DEFAULT_RUNTIME_HEADER
    if not header_path.is_file():
        raise FileNotFoundError(f"runtime header not found: {header_path}")

    cache_root = Path(cache_dir) if cache_dir is not None else _DEFAULT_CACHE_DIR
    runtime_header_bytes = header_path.read_bytes()
    compiler_version = _get_compiler_version(exe)
    wrapped = _wrap_source(source, source_name=source_name)

    extra_sources: list[str] = []
    extra_includes: list[str] = ["-I", str(header_path.parent)]
    flags: list[str] = []
    if backend == "ftlc":
        flags.extend([opt_level, "--diagnostics-format=json"])
    elif backend == "gcc":
        flags.extend(["-std=c23", opt_level])
    elif backend == "gcc-mold":
        flags.extend(["-std=c23", opt_level, "-fuse-ld=mold"])

    if debug_bounds:
        flags.append("-DFTLC_UDF_DEBUG_BOUNDS")
    if arrow_ipc:
        na_inc = _DEFAULT_NANOARROW_DIR / "include"
        na_src = _DEFAULT_NANOARROW_DIR / "src"
        if not na_inc.is_dir() or not na_src.is_dir():
            raise FileNotFoundError(f"vendored nanoarrow not found at {_DEFAULT_NANOARROW_DIR}")
        flags.append("-DFTLC_UDF_ENABLE_ARROW_IPC")
        extra_includes.extend(["-I", str(na_inc)])
        extra_sources.extend(
            [
                str(na_src / "nanoarrow.c"),
                str(na_src / "nanoarrow_ipc.c"),
                str(na_src / "flatcc.c"),
            ]
        )
    flags.extend(extra_flags)
    flags_tuple = tuple(flags)

    extra_digest = _get_nanoarrow_digest(_DEFAULT_NANOARROW_DIR) if arrow_ipc else b""
    key = _compute_cache_key(
        wrapped, runtime_header_bytes, compiler_version, backend, flags_tuple, extra_digest=extra_digest
    )
    entry_dir = cache_root / key
    bin_path = entry_dir / "worker"
    src_path = entry_dir / "kernel.c"

    if not force_rebuild and bin_path.is_file() and os.access(bin_path, os.X_OK):
        return CompiledKernel(
            binary_path=bin_path,
            source_path=src_path,
            cache_key=key,
            backend=backend,
            cache_hit=True,
            compile_time_ms=0.0,
        )

    entry_dir.mkdir(parents=True, exist_ok=True)
    tmp_src = entry_dir / f"kernel.tmp.{os.getpid()}.c"
    tmp_bin = entry_dir / f"worker.tmp.{os.getpid()}"
    try:
        tmp_src.write_text(wrapped, encoding="utf-8")
        os.replace(tmp_src, src_path)

        # Place linker flags (e.g. -lm) after source files so GNU ld resolves symbols.
        compile_flags = [f for f in flags_tuple if not f.startswith(("-l", "-Wl,"))]
        link_flags = [f for f in flags_tuple if f.startswith(("-l", "-Wl,"))]
        cmd = [
            exe,
            *compile_flags,
            *extra_includes,
            "-o",
            str(tmp_bin),
            str(src_path),
            *extra_sources,
            *link_flags,
        ]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if proc.returncode != 0:
            diags = (
                _parse_ftlc_json_diagnostics(proc.stderr)
                if backend == "ftlc"
                else _parse_gcc_diagnostics(proc.stderr)
            )
            raise FtlcCompileError(
                _format_compile_error(backend, proc.returncode, proc.stderr, diags),
                backend=backend,
                returncode=proc.returncode,
                stderr=proc.stderr,
                diagnostics=diags,
            )

        os.replace(tmp_bin, bin_path)
    finally:
        for p in (tmp_src, tmp_bin):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass

    return CompiledKernel(
        binary_path=bin_path,
        source_path=src_path,
        cache_key=key,
        backend=backend,
        cache_hit=False,
        compile_time_ms=elapsed_ms,
    )
