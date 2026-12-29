#!/usr/bin/env python3
"""Benchmark 3: Byte-level text scrubbing + 3-gram FNV-1a hashing (64 MB) & DataLoader training step."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from ftlc_udf import FtlcKernel, compile_kernel  # noqa: E402

# Single-pass byte-level scrub (lowercase ASCII, replace digits -> '#', strip simple email '@')
# + 3-gram FNV-1a hash into fixed-size bucket histogram/sequence tensor for nn.EmbeddingBag.
NGRAM_HASH_C23 = r"""
static inline uint8_t scrub_byte(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return (uint8_t)(c + 32u);
    if (c >= '0' && c <= '9') return (uint8_t)'#';
    if (c == '@') return (uint8_t)' ';
    return c;
}

int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;
    const FtlcTensorDesc* in_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* out_d = ftlc_span_get(outputs, 0u);

    uint64_t n = 0u, out_n = 0u;
    if (!ftlc_desc_numel(in_d, &n) || !ftlc_desc_numel(out_d, &out_n)) return 1;
    const uint8_t* raw = ftlc_tensor_cdata(in_d, payload);
    int64_t* out = (int64_t*)ftlc_tensor_data(out_d, payload);

    uint64_t mask = (user_param > 0u) ? (user_param - 1u) : 65535u;
    if (n < 3u || out_n == 0u) return FTLC_OK;

    uint64_t limit = n - 2u;
    if (limit > out_n) limit = out_n;

    uint8_t b0 = scrub_byte(raw[0]);
    uint8_t b1 = scrub_byte(raw[1]);
    for (uint64_t i = 0u; i < limit; ++i) {
        uint8_t b2 = scrub_byte(raw[i + 2u]);
        uint32_t h = 2166136261u;
        h = (h ^ b0) * 16777619u;
        h = (h ^ b1) * 16777619u;
        h = (h ^ b2) * 16777619u;
        out[i] = (int64_t)(h & (uint32_t)mask);
        b0 = b1;
        b1 = b2;
    }
    return FTLC_OK;
}
"""

# Standalone C23 chunk hash for PyTorch DataLoader step-time comparison (outputs K=128 hashed indices/doc)
DOC_HASH_C23 = r"""
static inline uint8_t scrub_byte_d(uint8_t c) {
    if (c >= 'A' && c <= 'Z') return (uint8_t)(c + 32u);
    if (c >= '0' && c <= '9') return (uint8_t)'#';
    if (c == '@') return (uint8_t)' ';
    return c;
}

int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)payload_capacity;
    const FtlcTensorDesc* in_d = ftlc_span_get(inputs, 0u);
    const FtlcTensorDesc* out_d = ftlc_span_get(outputs, 0u);
    if (!in_d || !out_d || in_d->ndim != 2u || out_d->ndim != 2u) return 1;

    uint64_t batch = (uint64_t)in_d->shape[0];
    uint64_t doc_len = (uint64_t)in_d->shape[1];
    uint64_t out_len = (uint64_t)out_d->shape[1];
    const uint8_t* raw = ftlc_tensor_cdata(in_d, payload);
    int64_t* out = (int64_t*)ftlc_tensor_data(out_d, payload);
    uint32_t mask = (user_param > 0u) ? (uint32_t)(user_param - 1u) : 65535u;

    for (uint64_t b = 0u; b < batch; ++b) {
        const uint8_t* doc = raw + b * doc_len;
        int64_t* dst = out + b * out_len;
        uint64_t limit = (doc_len >= 3u) ? (doc_len - 2u) : 0u;
        if (limit > out_len) limit = out_len;
        for (uint64_t i = 0u; i < limit; ++i) {
            uint32_t h = 2166136261u;
            h = (h ^ scrub_byte_d(doc[i])) * 16777619u;
            h = (h ^ scrub_byte_d(doc[i + 1u])) * 16777619u;
            h = (h ^ scrub_byte_d(doc[i + 2u])) * 16777619u;
            dst[i] = (int64_t)(h & mask);
        }
        for (uint64_t i = limit; i < out_len; ++i) {
            dst[i] = 0;
        }
    }
    return FTLC_OK;
}
"""


def scrub_hash_python(raw: bytes, mask: int = 65535) -> np.ndarray:
    n = len(raw)
    if n < 3:
        return np.empty(0, dtype=np.int64)
    limit = n - 2
    out = np.empty(limit, dtype=np.int64)

    def scrub(c: int) -> int:
        if 65 <= c <= 90:
            return c + 32
        if 48 <= c <= 57:
            return 35
        if c == 64:
            return 32
        return c

    b0 = scrub(raw[0])
    b1 = scrub(raw[1])
    for i in range(limit):
        b2 = scrub(raw[i + 2])
        h = 2166136261
        h = ((h ^ b0) * 16777619) & 0xFFFFFFFF
        h = ((h ^ b1) * 16777619) & 0xFFFFFFFF
        h = ((h ^ b2) * 16777619) & 0xFFFFFFFF
        out[i] = h & mask
        b0 = b1
        b1 = b2
    return out


class _DocDataset(Dataset):
    def __init__(self, docs: torch.Tensor, labels: torch.Tensor) -> None:
        self.docs = docs
        self.labels = labels

    def __len__(self) -> int:
        return self.docs.shape[0]

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.docs[idx], self.labels[idx]


def make_corpus_bytes(total_bytes: int) -> bytes:
    sample = (
        b"GET /api/v2/users/123456789/events?email=alice@example.com&ts=1735450000 HTTP/1.1\n"
        b"POST /checkout/order/987654321 user=Bob_Smith@CORP.NET amount=42.50 status=OK\n"
    )
    reps = (total_bytes // len(sample)) + 1
    return (sample * reps)[:total_bytes]


def bench_raw_64mb(td_path: Path) -> None:
    print("=== Benchmark 3A: Raw Byte Scrubbing + 3-Gram FNV-1a (8 MiB & 32 MiB) ===")
    # Note: 32 MiB input bytes -> 256 MiB int64 output exceeds 64 MiB slot; use 4 MiB & 16 MiB
    # or hash into 1/4 output stride. Here we hash every byte -> int64 on 4 MiB (32 MiB out)
    # and 8 MiB (64 MiB out) to stay well inside the 3.8 GiB Colima VM RAM!
    corpus_file = td_path / "corpus_8mb.bin"
    raw_8mb = make_corpus_bytes(8 * 1024 * 1024)
    corpus_file.write_bytes(raw_8mb)

    k_ftlc = FtlcKernel(
        NGRAM_HASH_C23,
        inputs=[("raw", torch.uint8)],
        outputs=[("hashes", torch.int64)],
        output_shape_fn=lambda shapes: [(max(0, shapes[0][0] - 2),)],
        slot_bytes=80 * 1024 * 1024,
        num_slots=2,
        backend="ftlc",
        cache_dir=td_path / "cf",
    )
    k_gcc = FtlcKernel(
        NGRAM_HASH_C23,
        inputs=[("raw", torch.uint8)],
        outputs=[("hashes", torch.int64)],
        output_shape_fn=lambda shapes: [(max(0, shapes[0][0] - 2),)],
        slot_bytes=80 * 1024 * 1024,
        num_slots=2,
        backend="gcc",
        cache_dir=td_path / "cg",
    )

    print(f"Compile: ftlc={k_ftlc.compiled.compile_time_ms:.2f} ms | gcc={k_gcc.compiled.compile_time_ms:.2f} ms")

    with k_ftlc, k_gcc:
        # Correctness check on 64 KiB
        small = raw_8mb[:65536]
        small_t = torch.frombuffer(bytearray(small), dtype=torch.uint8)
        ref = torch.from_numpy(scrub_hash_python(small))
        got_f = k_ftlc(small_t, user_param=65536, copy_outputs=True)
        got_g = k_gcc(small_t, user_param=65536, copy_outputs=True)
        torch.testing.assert_close(got_f, ref)
        torch.testing.assert_close(got_f, got_g)

        # Pure Python timing on 256 KiB slice (extrapolated to 8 MiB)
        slice_256k = raw_8mb[: 256 * 1024]
        t0 = time.perf_counter()
        scrub_hash_python(slice_256k)
        py_256k_ms = (time.perf_counter() - t0) * 1000.0
        py_8mb_est_ms = py_256k_ms * 32.0
        print(f"\n8 MiB UTF-8 -> 8M int64 3-gram hashes (64 MiB output, container-local shard):")
        print(f"  {'Implementation':<28} {'median ms':>10} {'kernel ms':>10} {'in MB/s':>10}")
        print(f"  {'Pure Python loop (est*)':<28} {py_8mb_est_ms:>10.1f} {'-':>10} {8.0 / (py_8mb_est_ms / 1e3):>10.1f}")

        raw_t = torch.frombuffer(bytearray(raw_8mb), dtype=torch.uint8)
        for label, k in (("ftlc-udf (ftlc -O3)", k_ftlc), ("ftlc-udf (gcc -O3)", k_gcc)):
            for _ in range(3):
                out = k(raw_t, user_param=65536, copy_outputs=False)
                del out
            ws, ks = [], []
            for _ in range(15):
                t0 = time.perf_counter()
                out = k(raw_t, user_param=65536, copy_outputs=False)
                ws.append((time.perf_counter() - t0) * 1000.0)
                ks.append(k.last_kernel_ns / 1e6)
                del out
            mw = sorted(ws)[len(ws) // 2]
            mk = sorted(ks)[len(ks) // 2]
            print(f"  {label:<28} {mw:>10.2f} {mk:>10.2f} {8.0 / (mw / 1e3):>10.1f}")


def bench_end_to_end_dataloader(td_path: Path) -> None:
    print("\n=== Benchmark 3B: End-to-End PyTorch Training Step (EmbeddingBag + Linear) ===")
    num_docs = 2048
    doc_len = 256
    out_len = 254
    batch_size = 64
    num_buckets = 65536

    raw = make_corpus_bytes(num_docs * doc_len)
    docs = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(num_docs, doc_len)
    labels = torch.randint(0, 4, (num_docs,), dtype=torch.long)
    ds = _DocDataset(docs, labels)

    model = nn.Sequential()
    emb = nn.EmbeddingBag(num_buckets, 32, mode="mean")
    head = nn.Linear(32, 4)
    opt = torch.optim.SGD(list(emb.parameters()) + list(head.parameters()), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()

    def make_py_collate():
        def _col(batch):
            d_batch = torch.stack([b[0] for b in batch])
            y_batch = torch.stack([b[1] for b in batch])
            rows = [torch.from_numpy(scrub_hash_python(bytes(row.tolist()))) for row in d_batch]
            return torch.stack(rows), y_batch
        return _col

    k_doc = FtlcKernel(
        DOC_HASH_C23,
        inputs=[("docs", torch.uint8)],
        outputs=[("hashes", torch.int64)],
        output_shape_fn=lambda shapes: [(shapes[0][0], shapes[0][1] - 2)],
        slot_bytes=4 * 1024 * 1024,
        num_slots=4,
        copy_outputs=True,
        backend="ftlc",
        cache_dir=td_path / "cdoc",
    )

    def make_ftlc_collate():
        def _col(batch):
            d_batch = torch.stack([b[0] for b in batch])
            y_batch = torch.stack([b[1] for b in batch])
            h_batch = k_doc(d_batch, user_param=num_buckets)
            return h_batch, y_batch
        return _col

    print(f"  Dataset: {num_docs} docs x {doc_len} B, batch_size={batch_size} ({num_docs // batch_size} steps/epoch)")
    print(f"  {'Pipeline':<30} {'epoch ms':>10} {'data-wait %':>12} {'compute ms':>11}")

    with k_doc:
        for name, collate_fn, nw in (
            ("Python collate (nw=0)", make_py_collate(), 0),
            ("Python collate (nw=2)", make_py_collate(), 2),
            ("ftlc-udf collate (nw=0)", make_ftlc_collate(), 0),
            ("ftlc-udf collate (nw=2)", make_ftlc_collate(), 2),
        ):
            kw = dict(batch_size=batch_size, collate_fn=collate_fn, num_workers=nw, shuffle=False)
            if nw > 0:
                kw["multiprocessing_context"] = "fork"
            loader = DataLoader(ds, **kw)
            wait_s = 0.0
            comp_s = 0.0
            t_epoch = time.perf_counter()
            t_prev = t_epoch
            for h_batch, y_batch in loader:
                t_got = time.perf_counter()
                wait_s += t_got - t_prev
                opt.zero_grad(set_to_none=True)
                logits = head(emb(h_batch))
                loss = loss_fn(logits, y_batch)
                loss.backward()
                opt.step()
                t_prev = time.perf_counter()
                comp_s += t_prev - t_got
            epoch_ms = (time.perf_counter() - t_epoch) * 1000.0
            wait_pct = 100.0 * wait_s / max(1e-9, wait_s + comp_s)
            print(f"  {name:<30} {epoch_ms:>10.1f} {wait_pct:>11.1f}% {comp_s * 1000.0:>11.1f}")
            del loader


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="ftlc_b_ngram_") as td:
        td_path = Path(td)
        bench_raw_64mb(td_path)
        bench_end_to_end_dataloader(td_path)


if __name__ == "__main__":
    main()
