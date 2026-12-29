#!/usr/bin/env python3
"""End-to-end NYC Yellow Taxi (2025-01, 3.47M trips) ML Feature Engineering & PyTorch Training Benchmark.

Uses the installed `ftlc-udf` package (from GitHub) — no local sys.path hacks.
Compares:
  1. Without ftlc-udf: Pure Python stateful feature engineering + PyTorch MLP training
  2. With ftlc-udf:    PyTorch @ftlc_kernel (ftlc -O3 guarded / fast-path, gcc -O3)
  3. With ftlc-udf:    Apache Arrow IPC @ftlc_arrow_kernel via streaming map_reader()
  4. Full-month scale: All 3.47M real trips (zone-aligned chunking -> MLP training)
  5. Container/runtime tuning ablation
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import tempfile
import time

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.nn as nn

import ftlc_udf
from ftlc_udf import FtlcArrowKernel, FtlcKernel, compile_kernel

PARQUET_PATH = Path(os.environ.get("TAXI_PARQUET", "/data/yellow_tripdata_2025-01.parquet"))
RESULTS_JSON = Path(os.environ.get("E2E_RESULTS_JSON", "/workspace/examples/nyc_taxi_e2e/results.json"))

# ---------------------------------------------------------------------------
# Pure C23 Stateful Feature Engineering Kernel (PyTorch Tensor Bridge)
# Inputs:  zone_id (i64), pickup_ts (i64), dropoff_ts (i64), distance (f32), fare (f32)
# Output:  features (N, 6) f32:
#   [0] log1p(zone_demand_ema)        (10-min half-life demand velocity per pickup zone)
#   [1] zone_fare_per_mile_ema / 20.0 (15-min half-life rolling zone fare/mile)
#   [2] log1p(zone_burst_5m)          (5-min rolling burst count per pickup zone)
#   [3] log1p(clamped_duration_min)   (trip duration clamped to [0, 240] min)
#   [4] clamped_speed_mph / 80.0      (implied trip speed clamped to [0, 80] mph)
#   [5] log1p(clamped_fare)           (fare clamped to [0, 500] USD)
# ---------------------------------------------------------------------------
TAXI_TENSOR_C23 = r"""
#include <math.h>

static inline float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;
    (void)user_param;

    const FtlcTensorDesc* zone_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* pick_d = ftlc_span_get(inputs, 1u);
    const FtlcTensorDesc* drop_d = ftlc_span_get(inputs, 2u);
    const FtlcTensorDesc* dist_d = ftlc_span_get(inputs, 3u);
    const FtlcTensorDesc* fare_d = ftlc_span_get(inputs, 4u);
    const FtlcTensorDesc* out_d  = ftlc_span_get(outputs, 0u);

    uint64_t n = 0u;
    if (!ftlc_desc_numel(zone_d, &n)) return 1;
    if (n == 0u) return FTLC_OK;

    const int64_t* zone = (const int64_t*)ftlc_tensor_cdata(zone_d, payload);
    const int64_t* pick = (const int64_t*)ftlc_tensor_cdata(pick_d, payload);
    const int64_t* drop = (const int64_t*)ftlc_tensor_cdata(drop_d, payload);
    const float*   dist = (const float*)ftlc_tensor_cdata(dist_d, payload);
    const float*   fare = (const float*)ftlc_tensor_cdata(fare_d, payload);
    float*         out  = (float*)ftlc_tensor_data(out_d, payload);

    const float inv_tau_demand = 0.69314718f / 600.0f;  /* 10-min half-life */
    const float inv_tau_fpm    = 0.69314718f / 900.0f;  /* 15-min half-life */

    int64_t cur_zone = zone[0];
    int64_t prev_t = pick[0];
    int64_t burst_start = pick[0];
    int32_t burst_cnt = 0;
    float demand_ema = 0.0f;
    float fpm_ema = 5.0f; /* prior USD/mile */

    for (uint64_t i = 0u; i < n; ++i) {
        int64_t z = zone[i];
        int64_t t = pick[i];
        if (z != cur_zone) {
            cur_zone = z;
            prev_t = t;
            burst_start = t;
            burst_cnt = 0;
            demand_ema = 0.0f;
            fpm_ema = 5.0f;
        }
        int64_t dt = t - prev_t;
        if (dt < 0) dt = 0;

        float dt_f = (float)dt;
        demand_ema = demand_ema * expf(-dt_f * inv_tau_demand) + 1.0f;

        if (t - burst_start <= 300) {
            burst_cnt += 1;
        } else {
            burst_start = t;
            burst_cnt = 1;
        }

        float d = dist[i];
        float f = fare[i];
        if (d > 0.0625f && f > 0.0f) {
            float fpm = clampf(f / d, 0.5f, 50.0f);
            float alpha = 1.0f - expf(-dt_f * inv_tau_fpm);
            if (alpha < 0.0625f) alpha = 0.0625f;
            fpm_ema = fpm_ema * (1.0f - alpha) + fpm * alpha;
        }

        float dur_min = clampf((float)(drop[i] - t) / 60.0f, 0.0f, 240.0f);
        float dur_hr = (dur_min > 1.0f) ? (dur_min / 60.0f) : (1.0f / 60.0f);
        float speed = clampf((d > 0.0f ? d : 0.0f) / dur_hr, 0.0f, 80.0f);
        float fare_clamped = clampf(f, 0.0f, 500.0f);

        float* row = out + i * 6u;
        row[0] = log1pf(demand_ema);
        row[1] = fpm_ema * 0.05f;
        row[2] = log1pf((float)burst_cnt);
        row[3] = log1pf(dur_min);
        row[4] = speed * 0.0125f;
        row[5] = log1pf(fare_clamped);
        prev_t = t;
    }
    return FTLC_OK;
}
"""

# ---------------------------------------------------------------------------
# Pure C23 Stateful Feature Engineering Kernel (Apache Arrow IPC Bridge)
# Input RecordBatch:  (zone_id: i64, pickup_ts: i64, dropoff_ts: i64, dist: f32, fare: f32)
# Output RecordBatch: 6 float32 columns (f0..f5)
# ---------------------------------------------------------------------------
TAXI_ARROW_C23 = r"""
#include <math.h>

static inline float clampf_a(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

int ftlc_udf_arrow_kernel(
    const struct ArrowArrayView* in_view,
    const struct ArrowSchema* in_schema,
    struct ArrowSchema* out_schema,
    struct ArrowArray* out_array,
    struct ArrowError* error,
    uint64_t user_param
) {
    (void)in_schema;
    (void)user_param;
    if (in_view->n_children != 5) {
        ArrowErrorSet(error, "expected 5 columns: zone_id, pickup_ts, dropoff_ts, dist, fare");
        return 1;
    }

    int64_t n = in_view->length;
    const int64_t* zone = in_view->children[0]->buffer_views[1].data.as_int64;
    const int64_t* pick = in_view->children[1]->buffer_views[1].data.as_int64;
    const int64_t* drop = in_view->children[2]->buffer_views[1].data.as_int64;
    const float*   dist = in_view->children[3]->buffer_views[1].data.as_float;
    const float*   fare = in_view->children[4]->buffer_views[1].data.as_float;

    static const char* col_names[6] = {
        "demand_ema", "fpm_ema", "burst_5m", "log_dur", "speed_norm", "log_fare"
    };

    ArrowSchemaInit(out_schema);
    if (ArrowSchemaSetTypeStruct(out_schema, 6) != NANOARROW_OK) return 2;
    for (int c = 0; c < 6; ++c) {
        if (ArrowSchemaSetType(out_schema->children[c], NANOARROW_TYPE_FLOAT) != NANOARROW_OK) return 3;
        if (ArrowSchemaSetName(out_schema->children[c], col_names[c]) != NANOARROW_OK) return 4;
    }

    if (ArrowArrayInitFromSchema(out_array, out_schema, error) != NANOARROW_OK) return 5;
    float* cols[6];
    for (int c = 0; c < 6; ++c) {
        struct ArrowBuffer* buf = ArrowArrayBuffer(out_array->children[c], 1);
        if (ArrowBufferReserve(buf, n * (int64_t)sizeof(float)) != NANOARROW_OK) return 6;
        buf->size_bytes = n * (int64_t)sizeof(float);
        out_array->children[c]->length = n;
        out_array->children[c]->null_count = 0;
        cols[c] = (float*)buf->data;
    }

    if (n > 0) {
        const float inv_tau_demand = 0.69314718f / 600.0f;
        const float inv_tau_fpm    = 0.69314718f / 900.0f;
        int64_t cur_zone = zone[0];
        int64_t prev_t = pick[0];
        int64_t burst_start = pick[0];
        int32_t burst_cnt = 0;
        float demand_ema = 0.0f;
        float fpm_ema = 5.0f;

        for (int64_t i = 0; i < n; ++i) {
            int64_t z = zone[i];
            int64_t t = pick[i];
            if (z != cur_zone) {
                cur_zone = z;
                prev_t = t;
                burst_start = t;
                burst_cnt = 0;
                demand_ema = 0.0f;
                fpm_ema = 5.0f;
            }
            int64_t dt = t - prev_t;
            if (dt < 0) dt = 0;

            float dt_f = (float)dt;
            demand_ema = demand_ema * expf(-dt_f * inv_tau_demand) + 1.0f;
            if (t - burst_start <= 300) burst_cnt += 1;
            else { burst_start = t; burst_cnt = 1; }

            float d = dist[i];
            float f = fare[i];
            if (d > 0.0625f && f > 0.0f) {
                float fpm = clampf_a(f / d, 0.5f, 50.0f);
                float alpha = 1.0f - expf(-dt_f * inv_tau_fpm);
                if (alpha < 0.0625f) alpha = 0.0625f;
                fpm_ema = fpm_ema * (1.0f - alpha) + fpm * alpha;
            }

            float dur_min = clampf_a((float)(drop[i] - t) / 60.0f, 0.0f, 240.0f);
            float dur_hr = (dur_min > 1.0f) ? (dur_min / 60.0f) : (1.0f / 60.0f);
            float speed = clampf_a((d > 0.0f ? d : 0.0f) / dur_hr, 0.0f, 80.0f);
            float fare_clamped = clampf_a(f, 0.0f, 500.0f);

            cols[0][i] = log1pf(demand_ema);
            cols[1][i] = fpm_ema * 0.05f;
            cols[2][i] = log1pf((float)burst_cnt);
            cols[3][i] = log1pf(dur_min);
            cols[4][i] = speed * 0.0125f;
            cols[5][i] = log1pf(fare_clamped);
            prev_t = t;
        }
    }

    out_array->length = n;
    out_array->null_count = 0;
    if (ArrowArrayFinishBuildingDefault(out_array, error) != NANOARROW_OK) return 7;
    return FTLC_OK;
}
"""


def featurize_python(
    zone_l: list[int],
    pick_l: list[int],
    drop_l: list[int],
    dist_l: list[float],
    fare_l: list[float],
) -> torch.Tensor:
    """Baseline WITHOUT ftlc-udf: exact same 6 stateful features in pure Python."""
    n = len(zone_l)
    out = np.empty((n, 6), dtype=np.float32)
    if n == 0:
        return torch.from_numpy(out)

    inv_tau_demand = 0.69314718 / 600.0
    inv_tau_fpm = 0.69314718 / 900.0
    exp = math.exp
    log1p = math.log1p

    cur_zone = zone_l[0]
    prev_t = pick_l[0]
    burst_start = pick_l[0]
    burst_cnt = 0
    demand_ema = 0.0
    fpm_ema = 5.0

    for i in range(n):
        z = zone_l[i]
        t = pick_l[i]
        if z != cur_zone:
            cur_zone = z
            prev_t = t
            burst_start = t
            burst_cnt = 0
            demand_ema = 0.0
            fpm_ema = 5.0
        dt = t - prev_t
        if dt < 0:
            dt = 0

        demand_ema = demand_ema * exp(-dt * inv_tau_demand) + 1.0
        if t - burst_start <= 300:
            burst_cnt += 1
        else:
            burst_start = t
            burst_cnt = 1

        d = dist_l[i]
        f = fare_l[i]
        if d > 0.0625 and f > 0.0:
            fpm = f / d
            if fpm < 0.5:
                fpm = 0.5
            elif fpm > 50.0:
                fpm = 50.0
            alpha = 1.0 - exp(-dt * inv_tau_fpm)
            if alpha < 0.0625:
                alpha = 0.0625
            fpm_ema = fpm_ema * (1.0 - alpha) + fpm * alpha

        dur_min = (drop_l[i] - t) / 60.0
        if dur_min < 0.0:
            dur_min = 0.0
        elif dur_min > 240.0:
            dur_min = 240.0
        dur_hr = (dur_min / 60.0) if dur_min > 1.0 else (1.0 / 60.0)
        speed = (d if d > 0.0 else 0.0) / dur_hr
        if speed > 80.0:
            speed = 80.0
        fare_clamped = 0.0 if f < 0.0 else (500.0 if f > 500.0 else f)

        out[i, 0] = log1p(demand_ema)
        out[i, 1] = fpm_ema * 0.05
        out[i, 2] = log1p(burst_cnt)
        out[i, 3] = log1p(dur_min)
        out[i, 4] = speed * 0.0125
        out[i, 5] = log1p(fare_clamped)
        prev_t = t

    return torch.from_numpy(out)


class HighTipMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def load_and_sort_taxi_data(parquet_path: Path) -> tuple[dict[str, torch.Tensor], float]:
    t0 = time.perf_counter()
    cols = [
        "PULocationID",
        "tpep_pickup_datetime",
        "tpep_dropoff_datetime",
        "trip_distance",
        "fare_amount",
        "tip_amount",
    ]
    tbl = pq.read_table(parquet_path, columns=cols)
    # Convert timestamps -> epoch seconds (int64) and drop any nulls in required cols
    pick_s = pc.cast(pc.cast(tbl["tpep_pickup_datetime"], pa.timestamp("s")), pa.int64())
    drop_s = pc.cast(pc.cast(tbl["tpep_dropoff_datetime"], pa.timestamp("s")), pa.int64())
    zone = pc.cast(tbl["PULocationID"], pa.int64())
    dist = pc.cast(tbl["trip_distance"], pa.float32())
    fare = pc.cast(tbl["fare_amount"], pa.float32())
    tip = pc.cast(tbl["tip_amount"], pa.float32())

    clean = pa.table(
        {
            "zone_id": zone,
            "pickup_ts": pick_s,
            "dropoff_ts": drop_s,
            "dist": dist,
            "fare": fare,
            "tip": tip,
        }
    ).drop_null()

    # Sort chronologically within each pickup zone so stateful features are exact
    sort_idx = pc.sort_indices(clean, sort_keys=[("zone_id", "ascending"), ("pickup_ts", "ascending")])
    sorted_tbl = clean.take(sort_idx)

    # Convert to contiguous CPU PyTorch tensors (zero-copy from Arrow NumPy views where possible)
    zone_np = np.array(sorted_tbl["zone_id"].to_numpy(zero_copy_only=False), dtype=np.int64, copy=True)
    pick_np = np.array(sorted_tbl["pickup_ts"].to_numpy(zero_copy_only=False), dtype=np.int64, copy=True)
    drop_np = np.array(sorted_tbl["dropoff_ts"].to_numpy(zero_copy_only=False), dtype=np.int64, copy=True)
    dist_np = np.ascontiguousarray(
        np.nan_to_num(sorted_tbl["dist"].to_numpy(zero_copy_only=False), nan=0.0, posinf=0.0, neginf=0.0),
        dtype=np.float32,
    )
    fare_np = np.ascontiguousarray(
        np.nan_to_num(sorted_tbl["fare"].to_numpy(zero_copy_only=False), nan=0.0, posinf=0.0, neginf=0.0),
        dtype=np.float32,
    )
    tip_np = np.ascontiguousarray(
        np.nan_to_num(sorted_tbl["tip"].to_numpy(zero_copy_only=False), nan=0.0, posinf=0.0, neginf=0.0),
        dtype=np.float32,
    )

    label_np = ((fare_np > 0.0) & ((tip_np / np.maximum(fare_np, 1e-6)) >= 0.20)).astype(np.float32)

    dt_s = time.perf_counter() - t0
    return (
        {
            "zone": torch.from_numpy(zone_np),
            "pick": torch.from_numpy(pick_np),
            "drop": torch.from_numpy(drop_np),
            "dist": torch.from_numpy(dist_np),
            "fare": torch.from_numpy(fare_np),
            "label": torch.from_numpy(label_np),
        },
        dt_s,
    )


def zone_aligned_chunks(zone: torch.Tensor, target_chunk: int = 350_000) -> list[tuple[int, int]]:
    """Split sorted zone_id tensor strictly on zone boundaries so stateful history stays exact."""
    z_np = zone.numpy()
    n = len(z_np)
    chunks: list[tuple[int, int]] = []
    start = 0
    while start < n:
        end = min(n, start + target_chunk)
        if end < n:
            boundary_zone = z_np[end - 1]
            # Advance to end of this zone so a zone is never split across chunks
            while end < n and z_np[end] == boundary_zone:
                end += 1
        chunks.append((start, end))
        start = end
    return chunks


def train_one_epoch(
    features: torch.Tensor,
    labels: torch.Tensor,
    *,
    batch_size: int = 4096,
    seed: int = 42,
) -> dict[str, float]:
    torch.manual_seed(seed)
    n = features.shape[0]
    split = int(n * 0.8)
    x_tr, y_tr = features[:split], labels[:split]
    x_va, y_va = features[split:], labels[split:]

    model = HighTipMLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    steps = 0
    for start in range(0, split, batch_size):
        xb = x_tr[start : start + batch_size]
        yb = y_tr[start : start + batch_size]
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(model(xb), yb)
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
        steps += 1
    train_ms = (time.perf_counter() - t0) * 1000.0

    model.eval()
    with torch.no_grad():
        va_logits = model(x_va)
        va_loss = float(loss_fn(va_logits, y_va).item())
        va_acc = float(((va_logits > 0.0).float() == y_va).float().mean().item())

    return {
        "train_ms": train_ms,
        "steps": steps,
        "final_train_loss": last_loss,
        "val_loss": va_loss,
        "val_acc": va_acc,
    }


def make_arrow_table_slice(data: dict[str, torch.Tensor], start: int, end: int) -> pa.Table:
    return pa.table(
        {
            "zone_id": pa.array(data["zone"][start:end].numpy(), type=pa.int64()),
            "pickup_ts": pa.array(data["pick"][start:end].numpy(), type=pa.int64()),
            "dropoff_ts": pa.array(data["drop"][start:end].numpy(), type=pa.int64()),
            "dist": pa.array(data["dist"][start:end].numpy(), type=pa.float32()),
            "fare": pa.array(data["fare"][start:end].numpy(), type=pa.float32()),
        }
    )


def main() -> None:
    print(f"=== NYC Yellow Taxi 2025-01 End-to-End Benchmark (ftlc-udf {ftlc_udf.__version__}) ===")
    print(f"Package: {ftlc_udf.__file__}")
    print(f"Host: {platform.machine()} {platform.release()} | PyTorch {torch.__version__} (threads={torch.get_num_threads()}) | PyArrow {pa.__version__}")

    data, load_sort_s = load_and_sort_taxi_data(PARQUET_PATH)
    total_rows = int(data["zone"].shape[0])
    pos_rate = float(data["label"].mean().item())
    print(f"Loaded & sorted {total_rows:,} real trips in {load_sort_s:.2f} s (high-tip>=20% positive rate: {pos_rate*100:.1f}%)")

    results: dict = {
        "env": {
            "ftlc_udf_version": ftlc_udf.__version__,
            "ftlc_udf_file": ftlc_udf.__file__,
            "arch": platform.machine(),
            "kernel": platform.release(),
            "torch": torch.__version__,
            "pyarrow": pa.__version__,
            "cpus": os.cpu_count(),
            "torch_threads": torch.get_num_threads(),
        },
        "dataset": {
            "path": str(PARQUET_PATH),
            "file_size_mb": round(PARQUET_PATH.stat().st_size / (1024 * 1024), 2),
            "total_rows": total_rows,
            "high_tip_positive_rate": round(pos_rate, 4),
            "load_and_sort_s": round(load_sort_s, 3),
        },
    }

    with tempfile.TemporaryDirectory(prefix="ftlc_e2e_cache_") as td:
        td_path = Path(td)

        # -------------------------------------------------------------------
        # 1. Cold-Start Compile Benchmark
        # -------------------------------------------------------------------
        c_t_ftlc = compile_kernel(TAXI_TENSOR_C23, backend="ftlc", cache_dir=td_path / "t_ftlc")
        c_t_gcc = compile_kernel(TAXI_TENSOR_C23, backend="gcc", extra_flags=("-lm",), cache_dir=td_path / "t_gcc")
        c_a_ftlc = compile_kernel(TAXI_ARROW_C23, backend="ftlc", arrow_ipc=True, cache_dir=td_path / "a_ftlc")
        c_a_gcc = compile_kernel(TAXI_ARROW_C23, backend="gcc", extra_flags=("-lm",), arrow_ipc=True, cache_dir=td_path / "a_gcc")

        results["compile_ms"] = {
            "tensor_ftlc": round(c_t_ftlc.compile_time_ms, 2),
            "tensor_gcc": round(c_t_gcc.compile_time_ms, 2),
            "arrow_ftlc": round(c_a_ftlc.compile_time_ms, 2),
            "arrow_gcc": round(c_a_gcc.compile_time_ms, 2),
        }
        print("\n--- 1. Cold-Start Compile Time ---")
        print(f"  Tensor kernel: ftlc={c_t_ftlc.compile_time_ms:.2f} ms | gcc={c_t_gcc.compile_time_ms:.2f} ms ({c_t_gcc.compile_time_ms / c_t_ftlc.compile_time_ms:.1f}x)")
        print(f"  Arrow kernel:  ftlc={c_a_ftlc.compile_time_ms:.2f} ms | gcc={c_a_gcc.compile_time_ms:.2f} ms ({c_a_gcc.compile_time_ms / c_a_ftlc.compile_time_ms:.1f}x)")

        # -------------------------------------------------------------------
        # 2. Exact Head-to-Head on 500,000 Real Trips (No Extrapolation)
        # -------------------------------------------------------------------
        n_sub = 500_000
        z_s = data["zone"][:n_sub]
        p_s = data["pick"][:n_sub]
        d_s = data["drop"][:n_sub]
        dist_s = data["dist"][:n_sub]
        fare_s = data["fare"][:n_sub]
        y_s = data["label"][:n_sub]

        # 2a. Pure Python baseline (WITHOUT ftlc-udf)
        zl, pl_, dl, distl, farel = z_s.tolist(), p_s.tolist(), d_s.tolist(), dist_s.tolist(), fare_s.tolist()
        t0 = time.perf_counter()
        feat_py = featurize_python(zl, pl_, dl, distl, farel)
        py_feat_ms = (time.perf_counter() - t0) * 1000.0
        train_py = train_one_epoch(feat_py, y_s, batch_size=4096, seed=42)

        # 2b. ftlc-udf PyTorch Tensor kernels
        in_spec = [
            ("zone", torch.int64),
            ("pick", torch.int64),
            ("drop", torch.int64),
            ("dist", torch.float32),
            ("fare", torch.float32),
        ]
        out_spec = [("features", torch.float32)]
        shape_fn = lambda shapes: [(shapes[0][0], 6)]

        k_ftlc_guard = FtlcKernel(
            TAXI_TENSOR_C23, inputs=in_spec, outputs=out_spec, output_shape_fn=shape_fn,
            slot_mb=40, num_slots=2, timeout_s=5.0, backend="ftlc", compiled=c_t_ftlc,
        )
        k_ftlc_fast = FtlcKernel(
            TAXI_TENSOR_C23, inputs=in_spec, outputs=out_spec, output_shape_fn=shape_fn,
            slot_mb=40, num_slots=2, timeout_s=None, backend="ftlc", compiled=c_t_ftlc,
        )
        k_gcc_fast = FtlcKernel(
            TAXI_TENSOR_C23, inputs=in_spec, outputs=out_spec, output_shape_fn=shape_fn,
            slot_mb=40, num_slots=2, timeout_s=None, backend="gcc", compiled=c_t_gcc,
        )
        ka_ftlc = FtlcArrowKernel(
            TAXI_ARROW_C23, slot_mb=40, num_slots=2, timeout_s=None, backend="ftlc", compiled=c_a_ftlc,
        )

        with k_ftlc_guard, k_ftlc_fast, k_gcc_fast, ka_ftlc:
            # Verify exact numerical equivalence across all 3,000,000 floats
            feat_ftlc = k_ftlc_fast(z_s, p_s, d_s, dist_s, fare_s, copy_outputs=True)
            feat_gcc = k_gcc_fast(z_s, p_s, d_s, dist_s, fare_s, copy_outputs=True)

            diff_py = float((feat_ftlc - feat_py).abs().max().item())
            diff_gcc = float((feat_ftlc - feat_gcc).abs().max().item())
            assert diff_py < 1e-4, f"ftlc vs python max diff too large: {diff_py}"
            assert diff_gcc < 1e-5, f"ftlc vs gcc max diff too large: {diff_gcc}"

            # Steady-state timings (10 runs median)
            def measure_tensor(k: FtlcKernel, copy_out: bool, runs: int = 10) -> tuple[float, float]:
                for _ in range(3):
                    o = k(z_s, p_s, d_s, dist_s, fare_s, copy_outputs=copy_out)
                    del o
                ws, ks = [], []
                for _ in range(runs):
                    t0_ = time.perf_counter()
                    o = k(z_s, p_s, d_s, dist_s, fare_s, copy_outputs=copy_out)
                    ws.append((time.perf_counter() - t0_) * 1000.0)
                    ks.append(k.last_kernel_ns / 1e6)
                    del o
                ws.sort()
                ks.sort()
                return ws[len(ws) // 2], ks[len(ks) // 2]

            w_fg, k_fg = measure_tensor(k_ftlc_guard, False)
            w_ff, k_ff = measure_tensor(k_ftlc_fast, False)
            w_ff_cp, _ = measure_tensor(k_ftlc_fast, True)
            w_gf, k_gf = measure_tensor(k_gcc_fast, False)

            # Arrow IPC streaming via map_reader() across zone-aligned ~100k batches
            sub_chunks = zone_aligned_chunks(z_s, target_chunk=100_000)
            arrow_batches = [
                make_arrow_table_slice(data, s, e).to_batches()[0] for s, e in sub_chunks
            ]
            arrow_schema = arrow_batches[0].schema
            # Warmup + accuracy check
            out_r0 = ka_ftlc.map_reader(
                pa.RecordBatchReader.from_batches(arrow_schema, arrow_batches), copy_outputs=True
            ).read_all()
            arrow_np = np.column_stack([out_r0[c].to_numpy(zero_copy_only=False) for c in range(6)])
            diff_arrow = float(np.abs(arrow_np - feat_ftlc.numpy()).max())
            assert diff_arrow < 1e-5, f"arrow vs tensor diff: {diff_arrow}"

            a_ws = []
            for _ in range(5):
                rdr = pa.RecordBatchReader.from_batches(arrow_schema, arrow_batches)
                t0_ = time.perf_counter()
                _ = ka_ftlc.map_reader(rdr, copy_outputs=True).read_all()
                a_ws.append((time.perf_counter() - t0_) * 1000.0)
            a_ws.sort()
            w_arrow = a_ws[len(a_ws) // 2]

            # End-to-end training with ftlc-udf zero-copy features (same seed=42)
            t0 = time.perf_counter()
            feat_zc = k_ftlc_fast(z_s, p_s, d_s, dist_s, fare_s, copy_outputs=False)
            fe_ms_e2e = (time.perf_counter() - t0) * 1000.0
            train_ftlc = train_one_epoch(feat_zc, y_s, batch_size=4096, seed=42)
            del feat_zc

            results["head_to_head_500k"] = {
                "rows": n_sub,
                "max_abs_diff_vs_python": diff_py,
                "max_abs_diff_vs_gcc": diff_gcc,
                "max_abs_diff_arrow_vs_tensor": diff_arrow,
                "featurize_ms": {
                    "pure_python": round(py_feat_ms, 2),
                    "ftlc_tensor_guarded_0c": round(w_fg, 3),
                    "ftlc_tensor_guarded_kernel": round(k_fg, 3),
                    "ftlc_tensor_fast_0c": round(w_ff, 3),
                    "ftlc_tensor_fast_kernel": round(k_ff, 3),
                    "ftlc_tensor_fast_copy": round(w_ff_cp, 3),
                    "gcc_tensor_fast_0c": round(w_gf, 3),
                    "gcc_tensor_fast_kernel": round(k_gf, 3),
                    "ftlc_arrow_map_reader": round(w_arrow, 3),
                },
                "e2e_500k_without_ftlc": {
                    "featurize_ms": round(py_feat_ms, 2),
                    "train_ms": round(train_py["train_ms"], 2),
                    "total_ms": round(py_feat_ms + train_py["train_ms"], 2),
                    "val_acc": round(train_py["val_acc"], 5),
                    "val_loss": round(train_py["val_loss"], 5),
                },
                "e2e_500k_with_ftlc": {
                    "featurize_ms": round(fe_ms_e2e, 2),
                    "train_ms": round(train_ftlc["train_ms"], 2),
                    "total_ms": round(fe_ms_e2e + train_ftlc["train_ms"], 2),
                    "val_acc": round(train_ftlc["val_acc"], 5),
                    "val_loss": round(train_ftlc["val_loss"], 5),
                },
            }

            print(f"\n--- 2. Exact Head-to-Head on {n_sub:,} Real Trips (3.0M floats) ---")
            print(f"  Accuracy: max|ftlc-py|={diff_py:.2e}, max|ftlc-gcc|={diff_gcc:.2e}, max|arrow-tensor|={diff_arrow:.2e}")
            print(f"  Pure Python (NO ftlc-udf):        {py_feat_ms:>8.2f} ms  ({n_sub / (py_feat_ms / 1e3) / 1e6:.2f} M rows/s)")
            print(f"  ftlc-udf Tensor (ftlc, fast 0c):  {w_ff:>8.3f} ms  (kernel={k_ff:.3f} ms, {py_feat_ms / w_ff:.1f}x vs Python)")
            print(f"  ftlc-udf Tensor (ftlc, guarded):  {w_fg:>8.3f} ms  (kernel={k_fg:.3f} ms, {py_feat_ms / w_fg:.1f}x vs Python)")
            print(f"  ftlc-udf Tensor (ftlc, copy):     {w_ff_cp:>8.3f} ms  ({py_feat_ms / w_ff_cp:.1f}x vs Python)")
            print(f"  ftlc-udf Tensor (gcc, fast 0c):   {w_gf:>8.3f} ms  (kernel={k_gf:.3f} ms, {py_feat_ms / w_gf:.1f}x vs Python)")
            print(f"  ftlc-udf Arrow (map_reader 5x100k):{w_arrow:>7.3f} ms  ({py_feat_ms / w_arrow:.1f}x vs Python)")
            print(f"\n  E2E 500k Epoch (Featurize + 1 MLP Train Epoch):")
            print(f"    WITHOUT ftlc-udf: total={py_feat_ms + train_py['train_ms']:.1f} ms (fe={py_feat_ms:.1f} ms, train={train_py['train_ms']:.1f} ms, val_acc={train_py['val_acc']*100:.2f}%)")
            print(f"    WITH    ftlc-udf: total={fe_ms_e2e + train_ftlc['train_ms']:.1f} ms (fe={fe_ms_e2e:.1f} ms, train={train_ftlc['train_ms']:.1f} ms, val_acc={train_ftlc['val_acc']*100:.2f}%)")
            print(f"    E2E Speedup: {(py_feat_ms + train_py['train_ms']) / (fe_ms_e2e + train_ftlc['train_ms']):.2f}x")

            # -------------------------------------------------------------------
            # 3. Full-Month Scale: ALL 3,475,226 Real NYC Trips
            # -------------------------------------------------------------------
            chunks = zone_aligned_chunks(data["zone"], target_chunk=350_000)
            t_fe_start = time.perf_counter()
            chunk_feats = []
            total_kernel_ms = 0.0
            for s, e in chunks:
                cf = k_ftlc_fast(
                    data["zone"][s:e], data["pick"][s:e], data["drop"][s:e],
                    data["dist"][s:e], data["fare"][s:e], copy_outputs=True,
                )
                total_kernel_ms += k_ftlc_fast.last_kernel_ns / 1e6
                chunk_feats.append(cf)
            full_features = torch.cat(chunk_feats, dim=0)
            full_fe_ms = (time.perf_counter() - t_fe_start) * 1000.0
            del chunk_feats

            full_train = train_one_epoch(full_features, data["label"], batch_size=4096, seed=42)
            py_full_est_ms = py_feat_ms * (total_rows / n_sub)

            results["full_month_3_47m"] = {
                "rows": total_rows,
                "zone_aligned_chunks": len(chunks),
                "ftlc_featurize_wall_ms": round(full_fe_ms, 2),
                "ftlc_featurize_kernel_ms": round(total_kernel_ms, 2),
                "ftlc_rows_per_sec": int(total_rows / (full_fe_ms / 1e3)),
                "python_featurize_est_ms": round(py_full_est_ms, 1),
                "train_epoch_ms": round(full_train["train_ms"], 2),
                "val_acc": round(full_train["val_acc"], 5),
                "val_loss": round(full_train["val_loss"], 5),
                "e2e_with_ftlc_ms": round(full_fe_ms + full_train["train_ms"], 2),
                "e2e_without_ftlc_est_ms": round(py_full_est_ms + full_train["train_ms"], 1),
            }
            print(f"\n--- 3. Full-Month Scale: ALL {total_rows:,} Real Trips ({len(chunks)} zone-aligned chunks) ---")
            print(f"  ftlc-udf featurize:  {full_fe_ms:.2f} ms wall (kernel={total_kernel_ms:.2f} ms, {total_rows / (full_fe_ms / 1e3) / 1e6:.2f} M rows/s)")
            print(f"  Python est*:         {py_full_est_ms:.1f} ms")
            print(f"  PyTorch MLP epoch:   {full_train['train_ms']:.2f} ms (val_acc={full_train['val_acc']*100:.2f}%, val_loss={full_train['val_loss']:.4f})")
            print(f"  Full E2E (fe+train): WITH ftlc-udf={full_fe_ms + full_train['train_ms']:.1f} ms vs WITHOUT est*={py_full_est_ms + full_train['train_ms']:.1f} ms ({(py_full_est_ms + full_train['train_ms']) / (full_fe_ms + full_train['train_ms']):.2f}x)")

            # -------------------------------------------------------------------
            # 4. Thread-Count Tuning Ablation on 500k PyTorch Training
            # -------------------------------------------------------------------
            thread_ablation = {}
            for nt in (1, 2):
                torch.set_num_threads(nt)
                tr = train_one_epoch(feat_ftlc, y_s, batch_size=4096, seed=42)
                thread_ablation[f"torch_threads_{nt}_ms"] = round(tr["train_ms"], 2)
            torch.set_num_threads(2)
            results["tuning_ablation"] = {
                **thread_ablation,
                "guarded_vs_fast_delta_ms": round(w_fg - w_ff, 3),
                "zero_copy_vs_clone_delta_ms": round(w_ff_cp - w_ff, 3),
            }
            print(f"\n--- 4. Container & Runtime Tuning Ablation ---")
            print(f"  torch_threads=1: {thread_ablation['torch_threads_1_ms']:.2f} ms | torch_threads=2: {thread_ablation['torch_threads_2_ms']:.2f} ms")
            print(f"  zero-copy output saves: {w_ff_cp - w_ff:.3f} ms / 500k rows ({w_ff:.3f} ms vs {w_ff_cp:.3f} ms)")

    shm_files = [x for x in os.listdir("/dev/shm") if x.startswith("ftlc_")]
    assert not shm_files, f"leaked shm files: {shm_files}"
    results["shm_leaked_files"] = len(shm_files)

    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved structured metrics to {RESULTS_JSON} (/dev/shm leaks: 0)")


if __name__ == "__main__":
    main()
