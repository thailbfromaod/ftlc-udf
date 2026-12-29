# ftlc-udf

A crash-isolated, millisecond-compiled **C23** native UDF runner for **PyTorch** and **Apache Arrow** built on top of [`rysana-os/ftlc`](https://github.com/rysana-os/ftlc).

Because `ftlc` compiles C23/C++23 in milliseconds into standalone static executables (and does not emit `.so` shared libraries or support `dlopen`), `ftlc-udf` runs your kernel in a warm, persistent child process over a **K-slot `/dev/shm` `MAP_SHARED` ring arena** with a fixed 32 B / 16 B raw-pipe control plane.

- **Sub-15 ms cold compile** for tensor kernels (~869× faster than `torch.utils.cpp_extension.load_inline`)
- **~134 ms cold compile** for full Arrow IPC kernels with vendored `nanoarrow 0.10.0` + `flatcc` (~28.5× faster than GCC)
- **Zero-copy outputs** via `torch.frombuffer` and `pyarrow.foreign_buffer` pinned to underlying C++ buffer/storage refcounts
- **Crash & hang isolation** (`SIGSEGV`, `SIGFPE`, infinite loops kill only the child worker and auto-respawn on the next batch)
- **Zero `/dev/shm` leaks** on Linux via immediate `unlink()` + `pass_fds` (`/proc/self/fd/<fd>`)
- **Thread-safe, fork-safe, and `spawn`/pickle-safe** for PyTorch `DataLoader`, Polars, Ray Data, PySpark `mapInArrow`, DuckDB, Delta Lake, and Apache Iceberg

---

## Architecture

```text
Python Process (main or DataLoader / Ray / Spark worker PID)
  │
  ├── SHA-256 cached compile ──► ~/.cache/ftlc_udf/<hash>/worker (static ELF)
  │
  ├── Control Plane (raw unbuffered OS pipe FDs + optional select watchdog):
  │     stdin  ──► 32 B FtlcRequestFrame  (magic, seq_id, slot_id, n_in, n_out, flags, user_param)
  │     stdout ◄── 16 B FtlcResponseFrame (seq_id, status_code, kernel_ns)
  │
  └── Data Plane (/dev/shm MAP_SHARED, unlinked on Linux, passed via pass_fds):
        [0..63]              FtlcArenaHeader (64 B: "FTLCUDF1", abi=1, K slots, 64 B alignment)
        [64 + k*slot_size]   Slot k Metadata (512 B):
                               • Tensor mode (flags=0): 8 × 64 B FtlcTensorDesc
                               • Arrow mode  (flags=1): 1 × 64 B FtlcArrowSlotMeta
        [meta + 512 .. +cap] Slot k Payload (64-byte-aligned contiguous inputs & outputs)
```

---

## Prerequisites & Installation

### 1. Install `ftlc` (and optionally `gcc` for differential testing)
```bash
curl -fsSL https://ftlc.sh | bash
ftlc --version
```
> **Platform note:** Developed and benchmarked on **Ubuntu 26.04 LTS (`aarch64`)** with `ftlc 0.5.4 (a64-linux, experimental)`. Inside containers, make sure `/dev/shm` is sized for your ring arena (e.g. `--shm-size=2g`).

### 2. Install `ftlc-udf`
```bash
# Core (stdlib only — runtime, compiler cache, SharedArena, WorkerProcess)
pip install git+https://github.com/thailbfromaod/ftlc-udf.git

# With PyTorch and/or PyArrow bridges
pip install "ftlc-udf[torch,arrow] @ git+https://github.com/thailbfromaod/ftlc-udf.git"

# Editable local install with dev/test tools
pip install -e ".[all]"
```

The wheel bundles `runtime/ftlc_udf_runtime.h` and vendored `nanoarrow 0.10.0` (`runtime/vendor/nanoarrow/`) automatically, so non-editable installs work standalone.

---

## Quickstart

### PyTorch Tensor UDF (`@ftlc_kernel`)
```python
import torch
from ftlc_udf import ftlc_kernel

@ftlc_kernel(
    inputs=[("timestamps", torch.int64), ("values", torch.float32)],
    outputs=[("decayed", torch.float32)],
    slot_mb=16,
    num_slots=4,
)
def time_decay():
    return r"""
    #include <math.h>

    int ftlc_udf_kernel(
        FtlcTensorSpan inputs,
        FtlcTensorSpan outputs,
        uint8_t* payload,
        uint64_t payload_capacity,
        uint64_t user_param
    ) {
        (void)payload_capacity;
        const FtlcTensorDesc* ts_d  = ftlc_span_get(inputs, 0u);
        const FtlcTensorDesc* val_d = ftlc_span_get(inputs, 1u);
        const FtlcTensorDesc* out_d = ftlc_span_get(outputs, 0u);

        uint64_t n = 0u;
        if (!ftlc_desc_numel(ts_d, &n) || n == 0u) return FTLC_OK;

        const int64_t* ts = (const int64_t*)ftlc_tensor_cdata(ts_d, payload);
        const float*  val = (const float*)ftlc_tensor_cdata(val_d, payload);
        float*        out = (float*)ftlc_tensor_data(out_d, payload);

        float inv_tau = 0.69314718f / ((user_param > 0u) ? (float)user_param : 10.0f);
        float acc = 0.0f;
        int64_t prev_t = ts[0];
        for (uint64_t i = 0u; i < n; ++i) {
            int64_t dt = ts[i] - prev_t;
            if (dt < 0) dt = 0;
            acc = acc * expf(-(float)dt * inv_tau) + val[i];
            out[i] = acc;
            prev_t = ts[i];
        }
        return FTLC_OK;
    }
    """

with time_decay:
    ts = torch.cumsum(torch.randint(0, 5, (100_000,), dtype=torch.int64), dim=0)
    val = torch.randn(100_000, dtype=torch.float32)
    decayed = time_decay(ts, val, user_param=30)
```

### Apache Arrow IPC UDF (`@ftlc_arrow_kernel`)
```python
import pyarrow as pa
from ftlc_udf import ftlc_arrow_kernel

@ftlc_arrow_kernel(slot_mb=16, num_slots=4)
def scale_and_len():
    return r"""
    int ftlc_udf_arrow_kernel(
        const struct ArrowArrayView* in_view,
        const struct ArrowSchema* in_schema,
        struct ArrowSchema* out_schema,
        struct ArrowArray* out_array,
        struct ArrowError* error,
        uint64_t user_param
    ) {
        (void)in_schema;
        const struct ArrowArrayView* amt = in_view->children[0];
        const struct ArrowArrayView* tag = in_view->children[1];
        int64_t n = in_view->length;
        double scale = (user_param > 0u) ? (double)user_param : 2.0;

        ArrowSchemaInit(out_schema);
        ArrowSchemaSetTypeStruct(out_schema, 2);
        ArrowSchemaSetType(out_schema->children[0], NANOARROW_TYPE_DOUBLE);
        ArrowSchemaSetName(out_schema->children[0], "scaled");
        ArrowSchemaSetType(out_schema->children[1], NANOARROW_TYPE_INT64);
        ArrowSchemaSetName(out_schema->children[1], "tag_len");

        ArrowArrayInitFromSchema(out_array, out_schema, error);
        ArrowArrayStartAppending(out_array);
        ArrowArrayReserve(out_array->children[0], n);
        ArrowArrayReserve(out_array->children[1], n);
        for (int64_t i = 0; i < n; ++i) {
            if (ArrowArrayViewIsNull(amt, i)) ArrowArrayAppendNull(out_array->children[0], 1);
            else ArrowArrayAppendDouble(out_array->children[0], ArrowArrayViewGetDoubleUnsafe(amt, i) * scale);

            if (ArrowArrayViewIsNull(tag, i)) ArrowArrayAppendNull(out_array->children[1], 1);
            else ArrowArrayAppendInt(out_array->children[1], ArrowArrayViewGetStringUnsafe(tag, i).size_bytes);
        }
        out_array->length = n;
        out_array->null_count = 0;
        return ArrowArrayFinishBuildingDefault(out_array, error) == NANOARROW_OK ? FTLC_OK : 1;
    }
    """

batch = pa.record_batch([pa.array([1.5, None, 4.0]), pa.array(["alice", "bob", None])], names=["amount", "tag"])
with scale_and_len:
    out_batch = scale_and_len(batch, user_param=3)
```

### 1-Line Integrations with Existing Systems
```python
# PyTorch DataLoader (fork or spawn)
loader = DataLoader(
    dataset,
    batch_size=64,
    num_workers=2,
    persistent_workers=True,
    collate_fn=tensor_kernel.as_collate_fn(user_param=10),
    worker_init_fn=tensor_kernel.make_worker_init_fn(),
)

# Polars
out_df = df.map_batches(arrow_kernel.as_polars_udf())

# Ray Data
ds_out = ds.map_batches(arrow_kernel.as_ray_udf(), batch_format="pyarrow")

# PySpark (reuses 1 warm worker across the entire partition)
spark_out = spark_df.mapInArrow(arrow_kernel.as_pyspark_map_in_arrow(), schema=out_schema)

# DuckDB / Delta Lake / Apache Iceberg (streaming constant-memory RecordBatchReader)
out_reader = arrow_kernel.map_reader(in_reader)
# con.register("features", out_reader)  /  write_deltalake(path, out_reader)
```

---

## Benchmarks (`aarch64` Linux, Ubuntu 26.04, Colima VM on Apple M1, 2 vCPUs)

### Cold-Start Compile Time
| Workload | `ftlc -O3` | `gcc -std=c23 -O3 (ld)` | `gcc (mold)` | Numba `@njit` | PyTorch `load_inline` (`g++`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stateful Time-Decay (C23) | **12.27 ms** | 86.99 ms (7.1×) | 82.55 ms (6.7×) | 199.78 ms (16.3×) | 10,667.45 ms (**869.3×**) |
| Arrow IPC (`2.6 MB nanoarrow+flatcc`) | **133.5 ms** | 3,799.1 ms (**28.5×**) | 3,807.3 ms (28.5×) | — | — |

### Steady-State Throughput & IPC Floor
| Benchmark | Pure Python | `ftlc-udf` (`ftlc -O3`) | `ftlc-udf` (`gcc -O3`) | Notes |
| --- | ---: | ---: | ---: | --- |
| Null-kernel IPC floor (`0 B`) | — | `40.1 µs` (`30.7 µs` raw) | `40.8 µs` (`31.5 µs` raw) | Zero-copy total stays flat at `~45 µs` up to 64 MiB |
| Time-decay + 90s burst (`1M` events) | 289.8 ms | **3.33 ms** (**87×**) | 4.97 ms (58×) | Bit-for-bit identical vs GCC (`max_abs_diff = 0.0`); Numba `4.60 ms`, `load_inline` `4.20 ms` |
| Byte scrub + 3-gram FNV-1a (`8 MiB → 64 MiB`) | 3,409.7 ms | **11.62 ms** (**293×**) | 11.15 ms (306×) | `688.6 MB/s` input; GCC 4.0% faster on pure int loop |
| Arrow IPC (`100k` rows, `f64+utf8`, nulls) | 12.44 ms | **1.79 ms** (**6.9×**) | 1.64 ms (7.6×) | Direct shm write + zero-copy `nanoarrow` decode (`0.14 ms` IPC overhead) |
| End-to-end `EmbeddingBag` epoch (`2,048` docs) | 294.5 ms (`nw=0`) | **74.4 ms** (`nw=0`, **3.96×**) | — | Cuts data-wait from `78.8%` → `23.0%` |

### When to Use vs. When Not to Use
- **Great fit:** Stateful per-row loops, byte/UTF-8 parsing, custom domain features, rapid notebook/pipeline iteration where `load_inline` takes >10 s, and crash-isolated native UDFs.
- **Poor fit:** Tiny sub-50 µs kernels dominated by ~30–40 µs pipe RTT, or standard relational/BLAS ops already vectorized by Polars, DuckDB, or PyTorch.

---

## Running Tests & Benchmarks
```bash
python3 tests/test_phase1_runtime.py
python3 tests/test_phase2_manager.py
pytest -v tests/test_phase3_torch.py tests/test_phase4_arrow.py tests/test_hardening_and_integrations.py

python3 benchmarks/bench_ipc_floor.py
python3 benchmarks/bench_time_decay.py
python3 benchmarks/bench_ngram_hashing.py
```

---

## License
- Project code: **MIT** (see [LICENSE](LICENSE)).
- Vendored Apache Arrow `nanoarrow 0.10.0` + `flatcc` in `runtime/vendor/nanoarrow/`: **Apache-2.0**.
