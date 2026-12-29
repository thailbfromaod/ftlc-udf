#!/usr/bin/env python3
"""Hardening & ecosystem integration test suite covering all 7 core fixes and adapters."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import os
from pathlib import Path
import pickle
import sys
import time

import pyarrow as pa
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftlc_udf import (  # noqa: E402
    FtlcArenaFullError,
    FtlcArrowKernel,
    FtlcKernel,
    FtlcKernelError,
)

AFFINE_C23 = r"""
int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;
    if (user_param == 9999u) {
        fprintf(stderr, "simulated kernel failure detail\n");
        fflush(stderr);
        return 17;
    }
    const FtlcTensorDesc* in_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* out_d = ftlc_span_get(outputs, 0u);
    uint64_t n = 0u;
    if (!ftlc_desc_numel(in_d, &n)) return 1;
    const float* src = (const float*)ftlc_tensor_cdata(in_d, payload);
    float* dst = (float*)ftlc_tensor_data(out_d, payload);
    float bias = (float)user_param;
    for (uint64_t i = 0u; i < n; ++i) {
        dst[i] = src[i] * 2.0f + bias;
    }
    return FTLC_OK;
}
"""

ARROW_C23 = r"""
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
        ArrowErrorSet(error, "expected 2 columns (amount, tag)");
        return 21;
    }
    const struct ArrowArrayView* amt = in_view->children[0];
    const struct ArrowArrayView* tag = in_view->children[1];
    int64_t n = in_view->length;
    double scale = (user_param > 0u) ? (double)user_param : 2.0;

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
        if (ArrowArrayViewIsNull(amt, i)) {
            if (ArrowArrayAppendNull(out_array->children[0], 1) != NANOARROW_OK) return 11;
        } else {
            if (ArrowArrayAppendDouble(out_array->children[0], ArrowArrayViewGetDoubleUnsafe(amt, i) * scale) != NANOARROW_OK) return 12;
        }
        if (ArrowArrayViewIsNull(tag, i)) {
            if (ArrowArrayAppendNull(out_array->children[1], 1) != NANOARROW_OK) return 13;
        } else {
            struct ArrowStringView sv = ArrowArrayViewGetStringUnsafe(tag, i);
            if (ArrowArrayAppendInt(out_array->children[1], sv.size_bytes) != NANOARROW_OK) return 14;
        }
    }
    out_array->length = n;
    out_array->null_count = 0;
    if (ArrowArrayFinishBuildingDefault(out_array, error) != NANOARROW_OK) return 15;
    return FTLC_OK;
}
"""


class _LabeledDataset(Dataset):
    def __init__(self, n: int) -> None:
        self.n = n

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.full((16,), float(idx), dtype=torch.float32)
        y = torch.tensor(idx % 4, dtype=torch.int64)
        return x, y


def _make_batch(n: int, start: int = 0) -> pa.RecordBatch:
    amounts = [None if (i + start) % 5 == 0 else float(i + start) for i in range(n)]
    tags = [None if (i + start) % 3 == 0 else f"u_{i + start}" for i in range(n)]
    return pa.record_batch(
        [pa.array(amounts, type=pa.float64()), pa.array(tags, type=pa.string())],
        names=["amount", "tag"],
    )


def test_thread_safety_concurrent_calls(tmp_path: Path) -> None:
    """Gap #1: Multiple threads sharing one FtlcKernel / FtlcArrowKernel must never desync."""
    with FtlcKernel(
        AFFINE_C23,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=64 * 1024,
        num_slots=8,
        copy_outputs=True,
        cache_dir=tmp_path,
    ) as k:
        def _job(i: int) -> None:
            x = torch.full((64,), float(i), dtype=torch.float32)
            out = k(x, user_param=i % 13)
            torch.testing.assert_close(out, x * 2.0 + float(i % 13))

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_job, i) for i in range(120)]
            for f in futs:
                f.result()

    with FtlcArrowKernel(
        ARROW_C23,
        slot_bytes=256 * 1024,
        num_slots=8,
        copy_outputs=True,
        cache_dir=tmp_path,
    ) as ka:
        def _ajob(i: int) -> None:
            b = _make_batch(32, start=i)
            out = ka(b, user_param=(i % 4) + 1)
            assert out.num_rows == 32
            assert out.schema.names == ["scaled", "tag_len"]

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_ajob, i) for i in range(40)]
            for f in futs:
                f.result()


def test_arrow_kernel_and_adapters_pickleable(tmp_path: Path) -> None:
    """Gap #2: FtlcArrowKernel and all adapters must survive pickle round-trips (Ray/Spark/spawn)."""
    k = FtlcArrowKernel(ARROW_C23, slot_bytes=256 * 1024, num_slots=2, cache_dir=tmp_path)
    # Warm in parent before pickling to ensure live FDs/locks are stripped
    with k:
        _ = k(_make_batch(8), copy_outputs=True)
        for obj in (
            k,
            k.as_polars_udf(user_param=3),
            k.as_ray_udf(user_param=3),
            k.as_pyspark_map_in_arrow(user_param=3),
            k.make_worker_init_fn(),
        ):
            restored = pickle.loads(pickle.dumps(obj))
            assert restored is not None

        ray_fn = pickle.loads(pickle.dumps(k.as_ray_udf(user_param=3)))
        out = ray_fn(_make_batch(10))
        assert out.num_rows == 10
        assert out.column("scaled")[1].as_py() == 3.0
        ray_fn.kernel.close()

        spark_fn = pickle.loads(pickle.dumps(k.as_pyspark_map_in_arrow(user_param=4)))
        outs = list(spark_fn(iter([_make_batch(5), _make_batch(7)])))
        assert [o.num_rows for o in outs] == [5, 7]
        assert outs[0].column("scaled")[1].as_py() == 4.0
        spark_fn.kernel.close()


def test_storage_pinned_slices_and_columns(tmp_path: Path) -> None:
    """Gap #3: Deleting parent Tensor/RecordBatch while a slice/column lives must keep slot pinned."""
    # PyTorch slice pinning
    with FtlcKernel(
        AFFINE_C23,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=64 * 1024,
        num_slots=2,
        copy_outputs=False,
        cache_dir=tmp_path,
    ) as k:
        t1 = k(torch.arange(16, dtype=torch.float32), user_param=1)
        t2 = k(torch.arange(16, dtype=torch.float32), user_param=2)
        s1 = t1[4:8]
        s2 = t2[4:8]
        del t1, t2
        gc.collect()

        # Both slots must STILL be pinned because s1 & s2 share their storage!
        with pytest.raises(FtlcArenaFullError):
            k(torch.zeros((16,), dtype=torch.float32))

        torch.testing.assert_close(s1, torch.arange(4, 8, dtype=torch.float32) * 2.0 + 1.0)
        torch.testing.assert_close(s2, torch.arange(4, 8, dtype=torch.float32) * 2.0 + 2.0)

        del s1
        gc.collect()
        t3 = k(torch.ones((16,), dtype=torch.float32), user_param=9)
        torch.testing.assert_close(t3, torch.full((16,), 11.0))
        # s2 must remain untouched
        torch.testing.assert_close(s2, torch.arange(4, 8, dtype=torch.float32) * 2.0 + 2.0)
        del s2, t3
        gc.collect()

    # PyArrow column pinning (C++ arrow::Buffer refcount via pa.foreign_buffer)
    with FtlcArrowKernel(
        ARROW_C23,
        slot_bytes=128 * 1024,
        num_slots=2,
        copy_outputs=False,
        cache_dir=tmp_path,
    ) as ka:
        rb1 = ka(_make_batch(16, start=1), user_param=2)
        rb2 = ka(_make_batch(16, start=10), user_param=3)
        col1 = rb1.column("scaled")
        col2 = rb2.column("tag_len")
        del rb1, rb2
        gc.collect()

        # Both slots MUST remain pinned while extracted columns are alive!
        with pytest.raises(FtlcArenaFullError):
            ka(_make_batch(8))

        assert col1[0].as_py() == 2.0
        assert col2[0].as_py() == len("u_10")

        del col1
        gc.collect()
        rb3 = ka(_make_batch(8, start=1), user_param=5)
        assert rb3.column("scaled")[0].as_py() == 5.0
        assert col2[0].as_py() == len("u_10")
        del col2, rb3
        gc.collect()


def test_stderr_drained_and_surfaced_without_deadlock(tmp_path: Path) -> None:
    """Gap #4: Kernel stderr messages appear in FtlcKernelError and never deadlock the 64 KiB pipe."""
    with FtlcKernel(
        AFFINE_C23,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=64 * 1024,
        num_slots=2,
        cache_dir=tmp_path,
    ) as k:
        x = torch.ones((8,), dtype=torch.float32)
        for _ in range(30):
            with pytest.raises(FtlcKernelError) as exc_info:
                k(x, user_param=9999)
            assert exc_info.value.status_code == 17
            assert "simulated kernel failure detail" in exc_info.value.stderr

    with FtlcArrowKernel(ARROW_C23, slot_bytes=64 * 1024, num_slots=2, cache_dir=tmp_path) as ka:
        bad_batch = pa.record_batch([pa.array([1.0, 2.0])], names=["only_one"])
        with pytest.raises(FtlcKernelError) as exc_info:
            ka(bad_batch)
        assert exc_info.value.status_code == 21
        assert "expected 2 columns" in exc_info.value.stderr


def test_fast_path_no_select_and_multi_chunk_table_and_reader(tmp_path: Path) -> None:
    """Gap #5 & #7: timeout_s=None fast path, multi-chunk pa.Table streaming, and RecordBatchReader."""
    with FtlcKernel(
        AFFINE_C23,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=64 * 1024,
        num_slots=2,
        timeout_s=None,
        cache_dir=tmp_path,
    ) as k:
        x = torch.ones((16,), dtype=torch.float32)
        t0 = time.perf_counter_ns()
        for _ in range(200):
            y = k(x, user_param=1, copy_outputs=True)
        fast_us = (time.perf_counter_ns() - t0) / 200.0 / 1000.0
        torch.testing.assert_close(y, torch.full((16,), 3.0))
        print(f"\n[FAST PATH timeout_s=None] FtlcKernel 16-elem call avg={fast_us:.2f} us")

    with FtlcArrowKernel(ARROW_C23, slot_bytes=128 * 1024, num_slots=2, cache_dir=tmp_path) as ka:
        # Multi-chunk Table with 5 chunks (> num_slots=2) works seamlessly without combine_chunks
        chunks = [_make_batch(10, start=i * 10) for i in range(5)]
        tbl = pa.Table.from_batches(chunks)
        out_tbl = ka(tbl, user_param=2)
        assert isinstance(out_tbl, pa.Table)
        assert out_tbl.num_rows == 50
        assert out_tbl.schema.names == ["scaled", "tag_len"]

        # RecordBatchReader streaming (DuckDB / Delta / Iceberg pattern)
        reader = pa.RecordBatchReader.from_batches(chunks[0].schema, chunks)
        out_reader = ka.map_reader(reader, user_param=3)
        out_from_reader = out_reader.read_all()
        assert out_from_reader.num_rows == 50
        assert out_from_reader.column("scaled")[1].as_py() == 3.0


def test_torch_collate_adapter_with_spawn_dataloader(tmp_path: Path) -> None:
    """Integration: 1-line DataLoader(..., collate_fn=k.as_collate_fn()) under spawn."""
    k = FtlcKernel(
        AFFINE_C23,
        inputs=[("x", torch.float32)],
        outputs=[("y", torch.float32)],
        slot_bytes=256 * 1024,
        num_slots=4,
        cache_dir=tmp_path,
    )
    ds = _LabeledDataset(24)
    loader = DataLoader(
        ds,
        batch_size=6,
        num_workers=2,
        persistent_workers=True,
        multiprocessing_context="spawn",
        collate_fn=k.as_collate_fn(user_param=5, copy_outputs=True),
        worker_init_fn=k.make_worker_init_fn(),
    )
    total = 0
    for x_out, y_label in loader:
        assert x_out.shape == (6, 16)
        assert y_label.shape == (6,)
        total += x_out.shape[0]
    del loader
    k.close()
    gc.collect()
    assert total == 24
