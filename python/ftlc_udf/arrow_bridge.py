"""Arrow IPC bridge (PyArrow <-> SharedArena <-> zero-copy nanoarrow C23 worker).

Works seamlessly with PyArrow, Polars, DuckDB, Ray Data, PySpark (mapInArrow),
Delta Lake (delta-rs), Apache Iceberg (pyiceberg), and any Arrow PyCapsule producer.
"""
from __future__ import annotations

import os
from typing import Any, Callable, Sequence

import pyarrow as pa
import pyarrow.ipc as pa_ipc

from .abi import (
    ALIGNMENT,
    REQ_FLAG_ARROW_IPC,
    align_up,
    pack_arrow_slot_meta_into,
    unpack_arrow_output_length,
)
from .arena import SlotLease
from .compiler import CompiledKernel, compile_kernel
from .integrations import (
    PolarsBatchAdapter,
    PySparkArrowAdapter,
    RayBatchAdapter,
    map_record_batch_reader,
)
from .runtime_pool import _ProcessLocalKernel
from .worker import _UNSET


def _write_batch_into_slot(batch: pa.RecordBatch, lease: SlotLease) -> int:
    """Serialize an Arrow RecordBatch directly into shared-memory slot payload (1 copy)."""
    slot_mv = lease.payload_view(0, lease.payload_capacity)
    sink_buf = pa.py_buffer(slot_mv)
    writer_stream = pa.FixedSizeBufferWriter(sink_buf)
    writer = None
    try:
        try:
            with pa_ipc.new_stream(writer_stream, batch.schema) as writer:
                writer.write_batch(batch)
            return int(writer_stream.tell())
        except (OSError, pa.ArrowException) as exc:
            raise MemoryError(
                f"Arrow IPC input exceeded slot capacity ({lease.payload_capacity} B): {exc}"
            ) from exc
    finally:
        # Release writer & buffer views in reverse order before releasing slot_mv.
        del writer
        writer_stream.close()
        del writer_stream, sink_buf
        slot_mv.release()


class FtlcArrowKernel(_ProcessLocalKernel):
    """Compiled C23 Arrow IPC kernel using vendored Apache nanoarrow.

    Thread-safe, fork-safe, and pickleable for `spawn`, Ray Data, and PySpark workers.
    """

    def __init__(
        self,
        source: str,
        *,
        slot_mb: float = 16.0,
        slot_bytes: int | None = None,
        num_slots: int = 4,
        backend: str = "ftlc",
        opt_level: str = "-O3",
        extra_flags: Sequence[str] = (),
        timeout_s: float | None = 5.0,
        copy_outputs: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        source_name: str = "user_arrow_kernel.c",
        auto_respawn: bool = True,
        compiled: CompiledKernel | None = None,
    ) -> None:
        self.source = source
        if slot_bytes is None:
            raw_bytes = int(slot_mb * 1024 * 1024)
            slot_bytes = max(ALIGNMENT, (raw_bytes + ALIGNMENT - 1) & ~(ALIGNMENT - 1))
        elif slot_bytes <= 0 or (slot_bytes % ALIGNMENT) != 0:
            raise ValueError(f"slot_bytes must be a positive multiple of {ALIGNMENT}")

        self.backend = backend
        self.opt_level = opt_level
        self.extra_flags = tuple(extra_flags)
        self.copy_outputs = copy_outputs
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.source_name = source_name

        if compiled is None:
            compiled = compile_kernel(
                source,
                backend=backend,
                opt_level=opt_level,
                extra_flags=extra_flags,
                arrow_ipc=True,
                cache_dir=cache_dir,
                source_name=source_name,
            )

        self._init_runtime_pool(
            compiled=compiled,
            num_slots=num_slots,
            slot_bytes=slot_bytes,
            timeout_s=timeout_s,
            auto_respawn=auto_respawn,
            arena_prefix=f"ftlc_arrow_{backend}",
        )

    def __getstate__(self) -> dict:
        return {
            "source": self.source,
            "slot_bytes": self.slot_bytes,
            "num_slots": self.num_slots,
            "backend": self.backend,
            "opt_level": self.opt_level,
            "extra_flags": self.extra_flags,
            "timeout_s": self.timeout_s,
            "copy_outputs": self.copy_outputs,
            "cache_dir": self.cache_dir,
            "source_name": self.source_name,
            "auto_respawn": self.auto_respawn,
            "compiled": self.compiled,
        }

    def __setstate__(self, state: dict) -> None:
        self.__init__(**state)

    def _run_batch(
        self,
        batch: pa.RecordBatch,
        *,
        user_param: int,
        do_copy: bool,
        timeout_s: float | None | object,
    ) -> pa.RecordBatch:
        rt = self._ensure_local_runtime()
        lease = rt.arena.acquire_slot()
        try:
            in_len = _write_batch_into_slot(batch, lease)
            in_off = 0
            out_off = align_up(in_len, ALIGNMENT)
            if out_off >= self.slot_bytes:
                raise MemoryError(
                    f"Arrow IPC input ({in_len} B, aligned {out_off} B) leaves no room in slot ({self.slot_bytes} B)"
                )
            out_cap = self.slot_bytes - out_off

            pack_arrow_slot_meta_into(
                rt.arena._view,
                lease.meta_offset,
                input_offset=in_off,
                input_length=in_len,
                output_offset=out_off,
                output_capacity=out_cap,
            )

            resp = rt.worker.execute_raw(
                lease.slot_id,
                0,
                0,
                user_param=user_param,
                flags=REQ_FLAG_ARROW_IPC,
                timeout_s=timeout_s,
            )
            self.last_kernel_ns = resp.kernel_ns
            out_len = unpack_arrow_output_length(rt.arena._view, lease.meta_offset)
            if out_len == 0 or out_len > out_cap:
                raise RuntimeError(f"invalid Arrow IPC output_length={out_len} (capacity={out_cap})")

            if do_copy:
                out_mv = lease.payload_view(out_off, out_len)
                try:
                    out_buf = pa.py_buffer(bytes(out_mv))
                finally:
                    out_mv.release()
                return pa_ipc.open_stream(out_buf).read_next_batch()

            # Zero-copy output pinned to C++ arrow::Buffer refcount via pa.foreign_buffer.
            # Extracted columns (`col = batch.column(0); del batch`) and downstream engines
            # (Polars/DuckDB) keep this slot pinned until the LAST buffer reference drops.
            pin = lease.make_pin()
            out_buf = pa.foreign_buffer(
                lease.abs_address(out_off), out_len, base=(rt.arena.mm, pin)
            )
            return pa_ipc.open_stream(out_buf).read_next_batch()
        finally:
            lease.release()

    def __call__(
        self,
        data: Any,
        *,
        user_param: int = 0,
        copy_outputs: bool | None = None,
        timeout_s: float | None | object = _UNSET,
    ) -> pa.RecordBatch | pa.Table:
        do_copy = self.copy_outputs if copy_outputs is None else copy_outputs

        if isinstance(data, pa.RecordBatch):
            return self._run_batch(data, user_param=user_param, do_copy=do_copy, timeout_s=timeout_s)

        if isinstance(data, pa.Table):
            batches = data.to_batches()
            if not batches:
                empty_in = pa.RecordBatch.from_arrays(
                    [pa.array([], type=f.type) for f in data.schema],
                    schema=data.schema,
                )
                empty_out = self._run_batch(
                    empty_in, user_param=user_param, do_copy=do_copy, timeout_s=timeout_s
                )
                return pa.Table.from_batches([], schema=empty_out.schema)
            # Multi-chunk tables need copy_outputs=True if chunk count could exceed num_slots.
            batch_copy = True if (not do_copy and len(batches) > self.num_slots) else do_copy
            out_batches = [
                self._run_batch(b, user_param=user_param, do_copy=batch_copy, timeout_s=timeout_s)
                for b in batches
            ]
            return pa.Table.from_batches(out_batches)

        # Universal Arrow PyCapsule fallback (Polars DataFrame, DuckDB relation, nanoarrow, etc.)
        if hasattr(data, "__arrow_c_stream__"):
            return self(pa.table(data), user_param=user_param, copy_outputs=do_copy, timeout_s=timeout_s)
        if hasattr(data, "__arrow_c_array__"):
            return self(
                pa.record_batch(data), user_param=user_param, copy_outputs=do_copy, timeout_s=timeout_s
            )

        raise TypeError(
            f"expected pyarrow.RecordBatch, pyarrow.Table, or Arrow PyCapsule object; got {type(data).__name__}"
        )

    def as_polars_udf(
        self, *, user_param: int = 0, copy_outputs: bool = False
    ) -> PolarsBatchAdapter:
        """Return a pickleable adapter for `polars.DataFrame.map_batches(...)`."""
        return PolarsBatchAdapter(self, user_param=user_param, copy_outputs=copy_outputs)

    def as_ray_udf(
        self, *, user_param: int = 0, copy_outputs: bool = True
    ) -> RayBatchAdapter:
        """Return a pickleable adapter for `ray.data.Dataset.map_batches(..., batch_format='pyarrow')`."""
        return RayBatchAdapter(self, user_param=user_param, copy_outputs=copy_outputs)

    def as_pyspark_map_in_arrow(
        self, *, user_param: int = 0, copy_outputs: bool = True
    ) -> PySparkArrowAdapter:
        """Return a pickleable partition iterator adapter for `pyspark.DataFrame.mapInArrow(...)`."""
        return PySparkArrowAdapter(self, user_param=user_param, copy_outputs=copy_outputs)

    def map_reader(
        self,
        reader: pa.RecordBatchReader,
        *,
        output_schema: pa.Schema | None = None,
        user_param: int = 0,
        copy_outputs: bool = True,
    ) -> pa.RecordBatchReader:
        """Transform a RecordBatchReader lazily (DuckDB, Delta Lake, Apache Iceberg)."""
        return map_record_batch_reader(
            self,
            reader,
            output_schema=output_schema,
            user_param=user_param,
            copy_outputs=copy_outputs,
        )


def ftlc_arrow_kernel(
    *,
    slot_mb: float = 16.0,
    slot_bytes: int | None = None,
    num_slots: int = 4,
    backend: str = "ftlc",
    opt_level: str = "-O3",
    extra_flags: Sequence[str] = (),
    timeout_s: float | None = 5.0,
    copy_outputs: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    auto_respawn: bool = True,
) -> Callable[[Callable[[], str]], FtlcArrowKernel]:
    """Decorator turning a function returning C23 nanoarrow kernel source into FtlcArrowKernel."""
    def _decorator(fn: Callable[[], str]) -> FtlcArrowKernel:
        source = fn()
        if not isinstance(source, str):
            raise TypeError(f"@ftlc_arrow_kernel function {fn.__name__!r} must return a C23 source str")
        return FtlcArrowKernel(
            source,
            slot_mb=slot_mb,
            slot_bytes=slot_bytes,
            num_slots=num_slots,
            backend=backend,
            opt_level=opt_level,
            extra_flags=extra_flags,
            timeout_s=timeout_s,
            copy_outputs=copy_outputs,
            cache_dir=cache_dir,
            source_name=f"{fn.__name__}.c",
            auto_respawn=auto_respawn,
        )
    return _decorator
