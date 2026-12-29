#!/usr/bin/env python3
"""Phase 4 test suite: Arrow IPC bridge with vendored nanoarrow (compile, correctness, nulls, strings, lifetime, overflow)."""
from __future__ import annotations

import gc
import os
from pathlib import Path
import sys
import tempfile
import time

import pyarrow as pa
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftlc_udf import (  # noqa: E402
    FtlcArenaFullError,
    FtlcArrowKernel,
    FtlcKernelError,
    Status,
    compile_kernel,
    ftlc_arrow_kernel,
)

# Pure C23 Arrow IPC kernel:
# Input RecordBatch schema: (amount: float64 [nullable], tag: utf8 [nullable])
# Output RecordBatch schema: (scaled: float64 [nullable], tag_len: int64 [nullable])
ARROW_TRANSFORM_C23 = r"""
int ftlc_udf_arrow_kernel(
    const struct ArrowArrayView* in_view,
    const struct ArrowSchema* in_schema,
    struct ArrowSchema* out_schema,
    struct ArrowArray* out_array,
    struct ArrowError* error,
    uint64_t user_param
) {
    (void)in_schema;
    if (in_view->n_children != 2) {
        ArrowErrorSet(error, "expected exactly 2 input columns (amount: float64, tag: string)");
        return 1;
    }
    const struct ArrowArrayView* amt_col = in_view->children[0];
    const struct ArrowArrayView* tag_col = in_view->children[1];
    int64_t n = in_view->length;
    double factor = (user_param > 0u) ? (double)user_param : 2.0;

    ArrowSchemaInit(out_schema);
    if (ArrowSchemaSetTypeStruct(out_schema, 2) != NANOARROW_OK) return 2;
    if (ArrowSchemaSetType(out_schema->children[0], NANOARROW_TYPE_DOUBLE) != NANOARROW_OK) return 3;
    if (ArrowSchemaSetName(out_schema->children[0], "scaled") != NANOARROW_OK) return 4;
    if (ArrowSchemaSetType(out_schema->children[1], NANOARROW_TYPE_INT64) != NANOARROW_OK) return 5;
    if (ArrowSchemaSetName(out_schema->children[1], "tag_len") != NANOARROW_OK) return 6;

    if (ArrowArrayInitFromSchema(out_array, out_schema, error) != NANOARROW_OK) return 7;
    if (ArrowArrayStartAppending(out_array) != NANOARROW_OK) return 8;
    if (ArrowArrayReserve(out_array->children[0], n) != NANOARROW_OK) return 9;
    if (ArrowArrayReserve(out_array->children[1], n) != NANOARROW_OK) return 10;

    for (int64_t i = 0; i < n; ++i) {
        if (ArrowArrayViewIsNull(amt_col, i)) {
            if (ArrowArrayAppendNull(out_array->children[0], 1) != NANOARROW_OK) return 11;
        } else {
            double v = ArrowArrayViewGetDoubleUnsafe(amt_col, i) * factor;
            if (ArrowArrayAppendDouble(out_array->children[0], v) != NANOARROW_OK) return 12;
        }

        if (ArrowArrayViewIsNull(tag_col, i)) {
            if (ArrowArrayAppendNull(out_array->children[1], 1) != NANOARROW_OK) return 13;
        } else {
            struct ArrowStringView sv = ArrowArrayViewGetStringUnsafe(tag_col, i);
            if (ArrowArrayAppendInt(out_array->children[1], sv.size_bytes) != NANOARROW_OK) return 14;
        }
    }

    if (ArrowArrayFinishElement(out_array) != NANOARROW_OK && n > 0) {
        /* FinishElement is for nested rows; for struct arrays set length & finish children below. */
    }
    out_array->length = n;
    out_array->null_count = 0;
    if (ArrowArrayFinishBuildingDefault(out_array, error) != NANOARROW_OK) return 15;
    return FTLC_OK;
}
"""


def _make_batch(n: int) -> pa.RecordBatch:
    amounts = [None if i % 7 == 0 else float(i) * 0.5 for i in range(n)]
    tags = [None if i % 5 == 0 else f"user_{i}" for i in range(n)]
    return pa.record_batch(
        [pa.array(amounts, type=pa.float64()), pa.array(tags, type=pa.string())],
        names=["amount", "tag"],
    )


def _ref_transform(batch: pa.RecordBatch, factor: float = 2.0) -> pa.RecordBatch:
    amt = batch.column(0).to_pylist()
    tag = batch.column(1).to_pylist()
    scaled = [None if x is None else x * factor for x in amt]
    tag_len = [None if s is None else len(s.encode("utf-8")) for s in tag]
    return pa.record_batch(
        [pa.array(scaled, type=pa.float64()), pa.array(tag_len, type=pa.int64())],
        names=["scaled", "tag_len"],
    )


def test_arrow_compile_speed_and_differential(tmp_path: Path) -> None:
    c_ftlc = compile_kernel(ARROW_TRANSFORM_C23, backend="ftlc", arrow_ipc=True, cache_dir=tmp_path / "cf")
    c_gcc = compile_kernel(ARROW_TRANSFORM_C23, backend="gcc", arrow_ipc=True, cache_dir=tmp_path / "cg")
    c_mold = compile_kernel(ARROW_TRANSFORM_C23, backend="gcc-mold", arrow_ipc=True, cache_dir=tmp_path / "cm")

    print(
        f"\n[ARROW COMPILE 2.6 MB nanoarrow+flatcc] "
        f"ftlc={c_ftlc.compile_time_ms:.1f} ms | "
        f"gcc(ld)={c_gcc.compile_time_ms:.1f} ms ({c_gcc.compile_time_ms / c_ftlc.compile_time_ms:.1f}x) | "
        f"gcc(mold)={c_mold.compile_time_ms:.1f} ms ({c_mold.compile_time_ms / c_ftlc.compile_time_ms:.1f}x)"
    )

    @ftlc_arrow_kernel(slot_bytes=8 * 1024 * 1024, num_slots=4, backend="ftlc", cache_dir=tmp_path / "cf")
    def k_ftlc_dec():
        return ARROW_TRANSFORM_C23

    k_gcc = FtlcArrowKernel(
        ARROW_TRANSFORM_C23, slot_bytes=8 * 1024 * 1024, num_slots=4, backend="gcc", compiled=c_gcc
    )

    with k_ftlc_dec, k_gcc:
        # Nulls + strings + floats
        batch = _make_batch(1024)
        out_f = k_ftlc_dec(batch, user_param=3, copy_outputs=True)
        out_g = k_gcc(batch, user_param=3, copy_outputs=True)
        out_ref = _ref_transform(batch, factor=3.0)
        assert out_f.equals(out_ref)
        assert out_f.equals(out_g)

        # Empty 0-row RecordBatch
        empty_b = _make_batch(0)
        out_empty = k_ftlc_dec(empty_b, user_param=2, copy_outputs=True)
        assert out_empty.num_rows == 0
        assert out_empty.schema.names == ["scaled", "tag_len"]


def test_arrow_lifetime_and_capacity_guard(tmp_path: Path) -> None:
    with FtlcArrowKernel(
        ARROW_TRANSFORM_C23,
        slot_bytes=64 * 1024,
        num_slots=2,
        copy_outputs=False,
        cache_dir=tmp_path,
    ) as k:
        b1 = _make_batch(64)
        b2 = _make_batch(32)
        out1 = k(b1, user_param=2)
        out2 = k(b2, user_param=4)

        with pytest.raises(FtlcArenaFullError):
            k(b1, user_param=2)

        assert out1.equals(_ref_transform(b1, factor=2.0))
        assert out2.equals(_ref_transform(b2, factor=4.0))

        del out1
        gc.collect()
        out3 = k(b2, user_param=5)
        assert out3.equals(_ref_transform(b2, factor=5.0))
        del out2, out3
        gc.collect()

    # Tiny slot capacity overflow must return FTLC_ERR_OUT_OF_BOUNDS cleanly (no crash)
    with FtlcArrowKernel(
        ARROW_TRANSFORM_C23,
        slot_bytes=2048,
        num_slots=2,
        copy_outputs=True,
        cache_dir=tmp_path,
    ) as k_tiny:
        # Construct batch where input IPC fits (<2048 B) but output overflows
        # (Use a slightly larger string batch that still fits half the slot if needed.)
        big_enough = pa.record_batch(
            [pa.array([1.0] * 40, type=pa.float64()), pa.array(["x" * 20] * 40, type=pa.string())],
            names=["amount", "tag"],
        )
        # Input is ~1.5 KiB, leaving <500 B for output -> FTLC_ERR_OUT_OF_BOUNDS
        try:
            k_tiny(big_enough, user_param=2)
        except (FtlcKernelError, MemoryError) as exc:
            if isinstance(exc, FtlcKernelError):
                assert exc.status_code == Status.ERR_OUT_OF_BOUNDS
        else:
            raise AssertionError("expected overflow error on tiny slot")


def test_arrow_throughput_100k(tmp_path: Path) -> None:
    batch = _make_batch(100_000)
    k_ftlc = FtlcArrowKernel(
        ARROW_TRANSFORM_C23, slot_bytes=16 * 1024 * 1024, num_slots=2, backend="ftlc", cache_dir=tmp_path / "f"
    )
    k_gcc = FtlcArrowKernel(
        ARROW_TRANSFORM_C23, slot_bytes=16 * 1024 * 1024, num_slots=2, backend="gcc", cache_dir=tmp_path / "g"
    )
    with k_ftlc, k_gcc:
        t0 = time.perf_counter()
        _ref_transform(batch, factor=2.0)
        py_ms = (time.perf_counter() - t0) * 1000.0

        print(f"\n[ARROW IPC 100k rows (float64+utf8, nulls)]")
        print(f"  Pure Python/PyArrow: {py_ms:.2f} ms")
        for label, k in (("ftlc-udf Arrow (ftlc)", k_ftlc), ("ftlc-udf Arrow (gcc)", k_gcc)):
            for _ in range(3):
                r = k(batch, user_param=2, copy_outputs=False)
                del r
            ws, ks = [], []
            for _ in range(15):
                t0 = time.perf_counter()
                r = k(batch, user_param=2, copy_outputs=False)
                ws.append((time.perf_counter() - t0) * 1000.0)
                ks.append(k.last_kernel_ns / 1e6)
                del r
            mw = sorted(ws)[len(ws) // 2]
            mk = sorted(ks)[len(ks) // 2]
            print(f"  {label:<24}: wall={mw:.2f} ms (kernel={mk:.2f} ms, {py_ms / mw:.1f}x vs Python)")
