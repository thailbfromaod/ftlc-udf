# End-to-End Benchmark Report: NYC Yellow Taxi Feature Engineering & PyTorch Training with `ftlc-udf`

> **Purpose:** Validate `ftlc-udf 0.1.0` (installed directly from GitHub as a standalone wheel) on a real-world, messy 3.47M-row Parquet ML pipeline, measure performance **with vs. without `ftlc-udf`**, verify exact numerical/model parity, and document container-level Linux tuning for deeper follow-up analysis.

---

## 1. Executive Summary

| Metric | Without `ftlc-udf` (Pure Python + PyTorch) | With `ftlc-udf` (`ftlc -O3`) | Speedup / Delta |
| --- | ---: | ---: | ---: |
| **Feature engineering (`500k` real trips, exact)** | `530.42 ms` (`0.94 M rows/s`) | **`12.43 ms`** (`40.2 M rows/s`) | **42.7× faster** |
| **Feature engineering (`3.47M` full month, 10 chunks)** | `3,686.7 ms` *(est from 500k)* | **`95.96 ms`** (`36.2 M rows/s`) | **38.4× faster** |
| **End-to-end 500k epoch (Featurize + MLP train)** | `635.4 ms` (`83.5%` prep / `16.5%` train) | **`116.5 ms`** (`10.9%` prep / `89.1%` train) | **5.45× faster** |
| **End-to-end 3.47M epoch (Featurize + MLP train)** | `4,401.5 ms` *(est)* | **`810.8 ms`** (`11.8%` prep / `88.2%` train) | **5.43× faster** |
| **Arrow IPC streaming (`500k`, `map_reader`)** | `530.42 ms` | **`14.79 ms`** (`33.8 M rows/s`) | **35.9× faster** |
| **Cold compile (6-feature C23 kernel)** | — | **`13.83 ms`** (vs GCC `93.37 ms`) | **6.8× faster** |
| **Cold compile (Arrow IPC + 2.6 MB `nanoarrow`)** | — | **`119.31 ms`** (vs GCC `3,455.69 ms`) | **29.0× faster** |
| **Numerical parity (`3.0M` floats, `ftlc` vs `gcc`)** | — | **`max_abs_diff = 0.00e+00`** | Bit-for-bit identical |
| **Model validation accuracy (`500k` / `3.47M`)** | `55.37%` / — | **`55.37%`** / **`62.82%`** | Exact convergence parity |
| **`/dev/shm` leaked files after run** | — | **`0`** | Zero leaks |

---

## 2. Environment & Container Performance Configuration

### Host & VM Specs
- **Host:** macOS on Apple M1 (`T8103`, ARMv8.4+ with LSE atomics)
- **VM:** Colima `0.10.3` (`Virtualization.Framework`, `containerd`, `aarch64`, **2 vCPUs**, **3.8 GiB RAM**)
- **Container OS:** `ubuntu:26.04` (Resolute Raccoon), Linux kernel `6.8.0-117-generic #117-Ubuntu SMP aarch64`
- **Toolchain:** `ftlc 0.5.4 (a64-linux, experimental)`, `gcc 15.2.0`, `Python 3.14.4`, `PyTorch 2.16.0+cpu`, `PyArrow 27.0.0`, `ftlc-udf 0.1.0` (installed via `pip install git+https://github.com/thailbfromaod/ftlc-udf.git`)

### Exact Container Configuration (`ftlc-udf-e2e`)
```bash
nerdctl run -d \
  --name ftlc-udf-e2e \
  --shm-size=2g \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1:-1 \
  --ulimit nofile=65536:65536 \
  -e OMP_NUM_THREADS=2 \
  -e OPENBLAS_NUM_THREADS=2 \
  -e MKL_NUM_THREADS=2 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e FTLC_UDF_CACHE_DIR=/opt/ftlc_cache \
  -v /Users/thailb/Documents/Studies/experiment-ftlc-udf:/workspace \
  -w /workspace \
  ubuntu:26.04 sleep infinity
```

### Verified Tuning Knobs & Measured Impact
| Knob | Verified State Inside Container | Why It Matters & Measured Effect |
| --- | --- | --- |
| `--shm-size=2g` | `tmpfs (size=2097152k)` on `/dev/shm` | Prevents `SIGBUS` when allocating `K=2..4` slots × 40 MiB (default container `/dev/shm` is only 64 MiB). |
| `--security-opt seccomp=unconfined` | `Seccomp: 0`, `Seccomp_filters: 0` (vs default `2` / `1`) | Eliminates BPF filter execution on every `read`/`write`/`mmap`/`select` IPC syscall and unlocks `io_uring` (`kernel.io_uring_disabled = 0`). |
| Container-local `/data` & `/opt/ftlc_cache` | VM `ext4` overlay (not macOS `virtiofs`) | Warm Parquet read: **`51.5 ms`** on container-local `ext4` vs **`58.7 ms`** on `virtiofs` (**14% faster**). |
| `OMP_NUM_THREADS=2` / `torch.set_num_threads(2)` | Matched to 2 vCPUs (`taskset -c 0,1`) | 500k PyTorch MLP epoch: **`102.99 ms`** (`threads=2`) vs **`140.73 ms`** (`threads=1`, **1.37× faster**). |
| `timeout_s=None` fast path | Skips `select.select()` per dispatch | Saves `~9.5 µs` per batch (critical for small batches; negligible `0.02 ms` on 500k-row batches). |
| `copy_outputs=False` (zero-copy `torch.frombuffer`) | Storage-pinned `ctypes` view into `arena.mm` | Saves **`0.480 ms`** per 500k batch (12 MB output copy avoided; `12.434 ms` vs `12.914 ms`). |
| Transparent Huge Pages (`THP`) | `always [madvise] never` (`ulimit -l: unlimited`) | Available for future `madvise(MADV_HUGEPAGE)` experimentation on large >64 MiB arenas. |

---

## 3. Dataset & End-to-End ML Workload

### Dataset
- **Source:** NYC TLC Yellow Taxi Trip Records, January 2025 (`yellow_tripdata_2025-01.parquet`)
  - URL: `https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet`
  - Size: **56.42 MiB** (`59,158,238` bytes), **3,475,226** rows, 4 Parquet row groups
- **Preprocessing:** Load 6 columns (`PULocationID`, `tpep_pickup_datetime`, `tpep_dropoff_datetime`, `trip_distance`, `fare_amount`, `tip_amount`), cast timestamps to `int64` epoch seconds, drop nulls, sort by `(PULocationID, pickup_ts)` (**`0.64 s`** total for all 3.47M rows).
- **Task:** Binary classification — predict high-tip trips (`tip_amount / fare_amount >= 0.20`; positive rate = **`54.6%`**) using a 3-layer PyTorch MLP (`Linear(6, 64) → ReLU → Linear(64, 32) → ReLU → Linear(32, 1)`, `BCEWithLogitsLoss`, `Adam(lr=1e-3)`, `batch_size=4096`).

### 6 Stateful Per-Zone Engineered Features (Row `i` Depends on Row `i - 1`)
Computed chronologically per `PULocationID` (resetting state on zone change, clamping real-world corrupt durations/fares):
1. `log1p(zone_demand_ema)` — 10-minute half-life exponential demand velocity (`expf(-dt * ln(2)/600)`)
2. `zone_fare_per_mile_ema * 0.05` — 15-minute half-life rolling zone fare-per-mile EMA (updated when `distance > 0.0625 mi` and `fare > 0`)
3. `log1p(zone_burst_5m)` — 5-minute (`300s`) sliding burst count per pickup zone
4. `log1p(clamp(duration_min, 0, 240))` — trip duration (handles real negative/corrupt NYC timestamps)
5. `clamp(speed_mph, 0, 80) / 80` — implied trip speed
6. `log1p(clamp(fare_amount, 0, 500))` — clamped log fare

> **Real-world engineering note (Train–Serve Skew Caught Live):** On our first run using threshold `0.05`, real NYC trips with `trip_distance == 0.05` diverged between C `float32` (`0.05f > 0.05f` → `false`) and Python `float64` (`0.050000000745 > 0.05` → `true`), producing a `2.47` feature divergence! Switching to a binary-exact threshold (`0.0625 = 1/16` mile) dropped `max|ftlc - Python|` across 3,000,000 floats to **`2.86e-06`**. Running the **same C23 kernel** in both offline training and online serving eliminates this entire class of skew.

---

## 4. Detailed Benchmark Results

Raw metrics saved in [results.json](file:///Users/thailb/Documents/Studies/experiment-ftlc-udf/examples/nyc_taxi_e2e/results.json); runnable script in [run_e2e_benchmark.py](file:///Users/thailb/Documents/Studies/experiment-ftlc-udf/examples/nyc_taxi_e2e/run_e2e_benchmark.py).

### 4.1 Cold-Start Compile Times
| Kernel | `ftlc -O3` | `gcc -std=c23 -O3 -lm` | `ftlc` Advantage |
| --- | ---: | ---: | ---: |
| PyTorch Tensor kernel (`TAXI_TENSOR_C23`) | **`13.83 ms`** | `93.37 ms` | **6.8× faster** |
| Arrow IPC kernel (`TAXI_ARROW_C23` + 2.6 MB `nanoarrow+flatcc`) | **`119.31 ms`** | `3,455.69 ms` | **29.0× faster** |

### 4.2 Exact Head-to-Head on 500,000 Real Trips (`28 MB` in+out, 10-run median)
| Implementation | Wall Time | Kernel Only | IPC + Copy Overhead | Throughput | Speedup vs Python |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pure Python loop *(without `ftlc-udf`)* | `530.42 ms` | — | — | `0.94 M rows/s` | `1.0×` |
| `ftlc-udf` Tensor (`ftlc -O3`, fast 0-copy) | **`12.434 ms`** | `11.573 ms` | `0.861 ms` (`6.9%`) | **`40.21 M rows/s`** | **42.7×** |
| `ftlc-udf` Tensor (`ftlc -O3`, guarded `select`) | `12.454 ms` | `11.584 ms` | `0.870 ms` (`7.0%`) | `40.15 M rows/s` | 42.6× |
| `ftlc-udf` Tensor (`ftlc -O3`, `.clone()` copy) | `12.914 ms` | `11.573 ms` | `1.341 ms` (`10.4%`) | `38.72 M rows/s` | 41.1× |
| `ftlc-udf` Tensor (`gcc -O3`, fast 0-copy) | **`11.639 ms`** | `10.699 ms` | `0.940 ms` (`8.1%`) | `42.96 M rows/s` | 45.6× |
| `ftlc-udf` Arrow IPC (`map_reader`, 5 zone chunks) | `14.793 ms` | — | — | `33.80 M rows/s` | **35.9×** |

### 4.3 End-to-End PyTorch Training Epoch (`HighTipMLP`, `batch_size=4096`, `seed=42`)
| Scale & Pipeline | Featurize | MLP Train | Total Epoch | Prep Share | Val Acc / Loss | E2E Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **500k — WITHOUT `ftlc-udf`** | `530.4 ms` | `105.0 ms` | `635.4 ms` | `83.5%` | `55.37%` / `0.6805` | `1.00×` |
| **500k — WITH `ftlc-udf`** | **`12.7 ms`** | `103.9 ms` | **`116.5 ms`** | **`10.9%`** | **`55.37%`** / `0.6805` | **5.45×** |
| **3.47M — WITHOUT `ftlc-udf`** *(est)* | `3,686.7 ms` | `714.9 ms` | `4,401.5 ms` | `83.8%` | — | `1.00×` |
| **3.47M — WITH `ftlc-udf`** *(10 chunks)* | **`95.96 ms`** | `714.85 ms` | **`810.8 ms`** | **`11.8%`** | **`62.82%`** / `0.6364` | **5.43×** |

---

## 5. Deep Systems Analysis (Key Findings for Later Optimization)

1. **Data-Prep Starvation Eliminated (Amdahl's Law in Action):**
   Without `ftlc-udf`, **83.5% of the training loop** was spent computing stateful features in Python. With `ftlc-udf`, feature engineering shrinks to **10.9%–11.8%**, shifting the bottleneck cleanly onto PyTorch linear algebra (`714.9 ms` for 3.47M rows on 2 CPU cores). On a GPU where MLP training takes ~20–40 ms instead of 715 ms, the end-to-end speedup would expand from **5.4× toward 25×–40×**.
2. **IPC + Shared-Memory Copy Overhead Is Only ~6.9%:**
   At 500k rows (`16 MB` inputs copied into `/dev/shm` + `12 MB` zero-copy output wrapped via `torch.frombuffer`), total non-kernel overhead is **`0.861 ms`** (`16 MB / 0.86 ms ≈ 18.6 GB/s` effective including Python validation + pipe RTT). For all 3.47M rows across 10 chunks (with `copy_outputs=True` + `torch.cat`), kernel compute is **`80.17 ms`** out of **`95.96 ms`** (`16.5%` total overhead including output cloning + concatenation).
3. **Honest Codegen Comparison (`ftlc 0.5.4` vs `gcc 15.2.0`):**
   On this kernel (2× `expf` + 3× `log1pf` + branches per row), `gcc -O3` executed the kernel **7.5% faster** (`10.699 ms` vs `11.573 ms`) while producing **bit-for-bit identical floats (`max_abs_diff = 0.0`)**. Meanwhile `ftlc -O3` compiled **6.8× faster** (tensor) and **29.0× faster** (Arrow IPC). *Operational takeaway:* use `ftlc` during development/notebooks/rapid iteration (or short-lived jobs where compile time dominates), and optionally switch `backend="gcc"` for long-running production batch jobs if that ~7.5% steady-state margin matters.
4. **Zone-Aligned Chunking Is Mandatory for Stateful Features:**
   Naively splitting `Arrow` batches at fixed `100,000`-row boundaries silently corrupted stateful zone EMAs (`max_diff = 3.50`) whenever a `PULocationID` spanned a chunk boundary. Aligning chunk boundaries to `PULocationID` transitions restored **`0.00e+00`** exact parity across all 3,000,000 values.
5. **Arrow IPC vs. PyTorch Tensor Bridge Overhead:**
   Streaming 5 zone-aligned Arrow batches through `FtlcArrowKernel.map_reader()` took **`14.79 ms`** vs **`12.43 ms`** for `FtlcKernel` (**only `+2.36 ms` / +19% overhead**) to gain full schema metadata, null-bitmap support, and zero-boilerplate interop with Polars, DuckDB, Ray Data, PySpark, Delta Lake, and Iceberg.
6. **Future Deep-Dive Opportunities:**
   - **True 0-copy input (`io_uring` / mmap Parquet/Feather reader):** Eliminate the remaining `~0.86 ms` input copy on 500k rows by reading uncompressed columnar shards directly into arena slots.
   - **Shared-memory futex/atomic spin control plane:** Reduce the `30–40 µs` pipe RTT floor to `<2 µs` for workloads with tiny batches (`<4 KiB`).
   - **SIMD / `madvise(MADV_HUGEPAGE)`:** Test explicit NEON intrinsics (`<arm_neon.h>`) and hugepage backing for multi-hundred-megabyte slots on bare-metal `aarch64` Linux (e.g., AWS Graviton4) where `perf stat` hardware counters are unrestricted.

---

## 6. Reproducing This Benchmark
```bash
# Inside ftlc-udf-e2e (after installing ftlc, torch, pyarrow, and ftlc-udf from GitHub):
taskset -c 0,1 /opt/venv/bin/python -B /workspace/examples/nyc_taxi_e2e/run_e2e_benchmark.py
```
