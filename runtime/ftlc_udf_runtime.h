/*
 * ftlc_udf_runtime.h — Single-header pure C23 worker runtime for ftlc-torch-udf.
 *
 * Design:
 *   - Control plane: fixed 32-byte RequestFrame on stdin, 16-byte ResponseFrame on stdout.
 *   - Data plane:    MAP_SHARED arena file (e.g. /dev/shm/ftlc_udf_*) laid out as:
 *                      [0..63]                 FtlcArenaHeader (64 B)
 *                      [64 + k * slot_size]    FtlcSlotMeta    (512 B, 8 x 64 B TensorDesc)
 *                      [meta + 512 .. +cap]    64-byte-aligned slot payload
 *   - Zero external dependencies: designed to be #included directly alongside a
 *     user C23 kernel and compiled in a single `ftlc -O3` (or `gcc -std=c23 -O3`) command.
 *
 * User kernel contract:
 *   int ftlc_udf_kernel(
 *       FtlcTensorSpan inputs,
 *       FtlcTensorSpan outputs,
 *       uint8_t* payload,
 *       uint64_t payload_capacity,
 *       uint64_t user_param);
 *
 *   Return 0 on success, or a positive integer error code on user error.
 *   Negative status codes are reserved for runtime protocol/validation errors.
 *
 * Optional macros before #include:
 *   FTLC_UDF_NO_MAIN      — do not emit main() (e.g. for library/unit tests).
 *   FTLC_UDF_DEBUG_BOUNDS — enable bounds checks inside ftlc_view_at_* helpers.
 */

#ifndef FTLC_UDF_RUNTIME_H
#define FTLC_UDF_RUNTIME_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__has_include) && __has_include(<sys/stat.h>)
  #define FTLC_UDF_HAS_SYS_STAT 1
  #include <sys/stat.h>
#else
  #define FTLC_UDF_HAS_SYS_STAT 0
#endif

#if !defined(__STDC_VERSION__) || (__STDC_VERSION__ < 202311L)
  #if !defined(__cplusplus)
    #define FTLC_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
  #else
    #define FTLC_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
  #endif
#else
  #define FTLC_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* -------------------------------------------------------------------------
 * ABI Constants
 * ------------------------------------------------------------------------- */

#define FTLC_UDF_ARENA_MAGIC    "FTLCUDF1"
#define FTLC_UDF_ABI_VERSION    1u
#define FTLC_UDF_ALIGNMENT      64u
#define FTLC_UDF_HEADER_SIZE    64u
#define FTLC_UDF_SLOT_META_SIZE 512u
#define FTLC_UDF_MAX_TENSORS    8u
#define FTLC_UDF_MAX_NDIM       4u
#define FTLC_UDF_REQ_MAGIC      0x31465546u /* "FUF1" little-endian */

#define FTLC_TENSOR_FLAG_OUTPUT 1u
#define FTLC_REQ_FLAG_ARROW_IPC 1u

typedef enum FtlcDtype {
    FTLC_DTYPE_NONE  = 0,
    FTLC_DTYPE_F32   = 1,
    FTLC_DTYPE_F64   = 2,
    FTLC_DTYPE_I8    = 3,
    FTLC_DTYPE_I16   = 4,
    FTLC_DTYPE_I32   = 5,
    FTLC_DTYPE_I64   = 6,
    FTLC_DTYPE_U8    = 7,
    FTLC_DTYPE_U16   = 8,
    FTLC_DTYPE_U32   = 9,
    FTLC_DTYPE_U64   = 10,
    FTLC_DTYPE_BOOL  = 11,
    FTLC_DTYPE_COUNT = 12
} FtlcDtype;

typedef enum FtlcStatus {
    FTLC_OK                   = 0,
    FTLC_ERR_BAD_MAGIC        = -1,
    FTLC_ERR_BAD_SLOT         = -2,
    FTLC_ERR_TOO_MANY_TENSORS = -3,
    FTLC_ERR_BAD_DTYPE        = -4,
    FTLC_ERR_BAD_NDIM         = -5,
    FTLC_ERR_UNALIGNED        = -6,
    FTLC_ERR_OUT_OF_BOUNDS    = -7,
    FTLC_ERR_BAD_FLAG         = -8,
    FTLC_ERR_SIZE_MISMATCH    = -9
} FtlcStatus;

/* -------------------------------------------------------------------------
 * Fixed-width Binary ABI Structs
 * ------------------------------------------------------------------------- */

typedef struct FtlcArenaHeader {
    char     magic[8];          /* "FTLCUDF1" */
    uint32_t abi_version;       /* FTLC_UDF_ABI_VERSION */
    uint32_t num_slots;         /* K >= 1 */
    uint64_t slot_size;         /* 512 + payload_capacity (multiple of 64) */
    uint32_t alignment;         /* FTLC_UDF_ALIGNMENT (64) */
    uint32_t header_size;       /* FTLC_UDF_HEADER_SIZE (64) */
    uint32_t slot_meta_size;    /* FTLC_UDF_SLOT_META_SIZE (512) */
    uint32_t max_tensors;       /* FTLC_UDF_MAX_TENSORS (8) */
    uint64_t payload_capacity;  /* slot_size - slot_meta_size (multiple of 64) */
    uint64_t reserved[2];       /* must be 0 */
} FtlcArenaHeader;

typedef struct FtlcTensorDesc {
    uint32_t dtype;                        /* enum FtlcDtype */
    uint32_t ndim;                         /* 0..FTLC_UDF_MAX_NDIM */
    uint32_t flags;                        /* FTLC_TENSOR_FLAG_OUTPUT for outputs */
    uint32_t reserved;                     /* must be 0 */
    int64_t  shape[FTLC_UDF_MAX_NDIM];     /* unused dimensions are 0 */
    uint64_t byte_offset;                  /* offset relative to slot payload start (64 B aligned) */
    uint64_t byte_length;                  /* total tensor byte length */
} FtlcTensorDesc;

typedef struct FtlcSlotMeta {
    FtlcTensorDesc descs[FTLC_UDF_MAX_TENSORS];
} FtlcSlotMeta;

typedef struct FtlcArrowSlotMeta {
    uint64_t input_offset;    /* relative to slot payload start, 64 B aligned */
    uint64_t input_length;    /* input Arrow IPC stream byte length */
    uint64_t output_offset;   /* relative to slot payload start, 64 B aligned */
    uint64_t output_capacity; /* max bytes reserved for output Arrow IPC stream */
    uint64_t output_length;   /* written by runtime on success */
    uint64_t reserved[3];     /* must be 0 */
} FtlcArrowSlotMeta;

typedef struct FtlcRequestFrame {
    uint32_t magic;       /* FTLC_UDF_REQ_MAGIC */
    uint32_t seq_id;      /* caller sequence id echoed in response */
    uint32_t slot_id;     /* 0 .. num_slots - 1 */
    uint32_t num_inputs;  /* inputs occupy descs[0 .. num_inputs - 1] */
    uint32_t num_outputs; /* outputs occupy descs[num_inputs .. num_inputs + num_outputs - 1] */
    uint32_t flags;       /* reserved */
    uint64_t user_param;  /* optional scalar/flags passed through to user kernel */
} FtlcRequestFrame;

typedef struct FtlcResponseFrame {
    uint32_t seq_id;      /* echoed from RequestFrame */
    int32_t  status_code; /* 0 = OK, <0 = runtime error, >0 = user kernel error */
    uint64_t kernel_ns;   /* monotonic duration of kernel execution in ns */
} FtlcResponseFrame;

FTLC_STATIC_ASSERT(sizeof(FtlcArenaHeader) == FTLC_UDF_HEADER_SIZE, "FtlcArenaHeader must be 64 B");
FTLC_STATIC_ASSERT(sizeof(FtlcTensorDesc) == 64u, "FtlcTensorDesc must be 64 B");
FTLC_STATIC_ASSERT(sizeof(FtlcSlotMeta) == FTLC_UDF_SLOT_META_SIZE, "FtlcSlotMeta must be 512 B");
FTLC_STATIC_ASSERT(sizeof(FtlcArrowSlotMeta) == 64u, "FtlcArrowSlotMeta must be 64 B");
FTLC_STATIC_ASSERT(sizeof(FtlcRequestFrame) == 32u, "FtlcRequestFrame must be 32 B");
FTLC_STATIC_ASSERT(sizeof(FtlcResponseFrame) == 16u, "FtlcResponseFrame must be 16 B");

FTLC_STATIC_ASSERT(offsetof(FtlcArenaHeader, abi_version) == 8u, "abi_version offset");
FTLC_STATIC_ASSERT(offsetof(FtlcArenaHeader, slot_size) == 16u, "slot_size offset");
FTLC_STATIC_ASSERT(offsetof(FtlcArenaHeader, payload_capacity) == 40u, "payload_capacity offset");
FTLC_STATIC_ASSERT(offsetof(FtlcTensorDesc, shape) == 16u, "shape offset");
FTLC_STATIC_ASSERT(offsetof(FtlcTensorDesc, byte_offset) == 48u, "byte_offset offset");
FTLC_STATIC_ASSERT(offsetof(FtlcTensorDesc, byte_length) == 56u, "byte_length offset");
FTLC_STATIC_ASSERT(offsetof(FtlcRequestFrame, user_param) == 24u, "user_param offset");
FTLC_STATIC_ASSERT(offsetof(FtlcResponseFrame, kernel_ns) == 8u, "kernel_ns offset");

/* -------------------------------------------------------------------------
 * Lightweight C23 Tensor Span & View Helpers
 * ------------------------------------------------------------------------- */

typedef struct FtlcTensorSpan {
    const FtlcTensorDesc* ptr;
    uint32_t              count;
} FtlcTensorSpan;

typedef struct FtlcTensorView {
    uint8_t*              data;
    const FtlcTensorDesc* desc;
} FtlcTensorView;

static inline uint64_t ftlc_dtype_size(uint32_t dtype) {
    switch (dtype) {
        case FTLC_DTYPE_I8:
        case FTLC_DTYPE_U8:
        case FTLC_DTYPE_BOOL: return 1u;
        case FTLC_DTYPE_I16:
        case FTLC_DTYPE_U16:  return 2u;
        case FTLC_DTYPE_F32:
        case FTLC_DTYPE_I32:
        case FTLC_DTYPE_U32:  return 4u;
        case FTLC_DTYPE_F64:
        case FTLC_DTYPE_I64:
        case FTLC_DTYPE_U64:  return 8u;
        default:              return 0u;
    }
}

static inline bool ftlc_mul_u64_overflow(uint64_t a, uint64_t b, uint64_t* out) {
    if (a != 0u && b > UINT64_MAX / a) {
        return true;
    }
    *out = a * b;
    return false;
}

static inline bool ftlc_desc_numel(const FtlcTensorDesc* d, uint64_t* out_numel) {
    if (!d || d->ndim > FTLC_UDF_MAX_NDIM) {
        return false;
    }
    uint64_t n = 1u;
    for (uint32_t i = 0u; i < d->ndim; ++i) {
        if (d->shape[i] < 0) {
            return false;
        }
        if (ftlc_mul_u64_overflow(n, (uint64_t)d->shape[i], &n)) {
            return false;
        }
    }
    *out_numel = n;
    return true;
}

static inline const FtlcTensorDesc* ftlc_span_get(FtlcTensorSpan span, uint32_t idx) {
#ifdef FTLC_UDF_DEBUG_BOUNDS
    if (!span.ptr || idx >= span.count) {
        return nullptr;
    }
#endif
    return &span.ptr[idx];
}

static inline uint8_t* ftlc_tensor_data(const FtlcTensorDesc* d, uint8_t* payload) {
    return payload + d->byte_offset;
}

static inline const uint8_t* ftlc_tensor_cdata(const FtlcTensorDesc* d, const uint8_t* payload) {
    return payload + d->byte_offset;
}

static inline FtlcTensorView ftlc_make_view(const FtlcTensorDesc* d, uint8_t* payload) {
    FtlcTensorView v;
    v.data = payload + d->byte_offset;
    v.desc = d;
    return v;
}

#define FTLC_VIEW_AS(view, T)  ((T*)((view).data))
#define FTLC_VIEW_CAS(view, T) ((const T*)((view).data))
#define FTLC_SPAN_DATA(span, idx, payload, T) \
    ((T*)((payload) + (span).ptr[(idx)].byte_offset))
#define FTLC_SPAN_CDATA(span, idx, payload, T) \
    ((const T*)((payload) + (span).ptr[(idx)].byte_offset))

static inline uint8_t* ftlc_view_at_1d_bytes(
    FtlcTensorView v, uint64_t i0, uint64_t elem_size
) {
#ifdef FTLC_UDF_DEBUG_BOUNDS
    if (!v.desc || v.desc->ndim < 1u || (int64_t)i0 >= v.desc->shape[0]) {
        return nullptr;
    }
#endif
    return v.data + i0 * elem_size;
}

static inline uint8_t* ftlc_view_at_2d_bytes(
    FtlcTensorView v, uint64_t i0, uint64_t i1, uint64_t elem_size
) {
#ifdef FTLC_UDF_DEBUG_BOUNDS
    if (!v.desc || v.desc->ndim < 2u ||
        (int64_t)i0 >= v.desc->shape[0] ||
        (int64_t)i1 >= v.desc->shape[1]) {
        return nullptr;
    }
#endif
    uint64_t stride0 = (uint64_t)v.desc->shape[1];
    return v.data + (i0 * stride0 + i1) * elem_size;
}

#define FTLC_AT_1D(view, i0, T) \
    ((T*)ftlc_view_at_1d_bytes((view), (uint64_t)(i0), sizeof(T)))
#define FTLC_AT_2D(view, i0, i1, T) \
    ((T*)ftlc_view_at_2d_bytes((view), (uint64_t)(i0), (uint64_t)(i1), sizeof(T)))

/* -------------------------------------------------------------------------
 * User Kernel Entry Point (implemented by the user's C23 source)
 * ------------------------------------------------------------------------- */

#ifdef FTLC_UDF_ENABLE_ARROW_IPC
#include "nanoarrow/nanoarrow.h"
#include "nanoarrow/nanoarrow_ipc.h"

int ftlc_udf_arrow_kernel(
    const struct ArrowArrayView* in_view,
    const struct ArrowSchema* in_schema,
    struct ArrowSchema* out_schema,
    struct ArrowArray* out_array,
    struct ArrowError* error,
    uint64_t user_param
);

/* Stub tensor kernel symbol not required when compiling Arrow-only workers. */
#ifndef FTLC_UDF_WITH_TENSOR_KERNEL
static inline int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    (void)inputs; (void)outputs; (void)payload; (void)payload_capacity; (void)user_param;
    return FTLC_ERR_BAD_FLAG;
}
#else
int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
);
#endif

typedef struct FtlcArrowBufWriter {
    uint8_t* base;
    uint64_t capacity;
    uint64_t pos;
    bool     overflow;
} FtlcArrowBufWriter;

static inline ArrowErrorCode ftlc_arrow_write_cb(
    struct ArrowIpcOutputStream* stream,
    const void* buf,
    int64_t size_bytes,
    int64_t* bytes_written,
    struct ArrowError* error
) {
    FtlcArrowBufWriter* w = (FtlcArrowBufWriter*)stream->private_data;
    if (size_bytes < 0) {
        ArrowErrorSet(error, "negative write size");
        return EINVAL;
    }
    uint64_t n = (uint64_t)size_bytes;
    if (n > w->capacity - w->pos) {
        w->overflow = true;
        ArrowErrorSet(error, "Arrow IPC output exceeds slot capacity");
        return ENOSPC;
    }
    if (n > 0u) {
        memcpy(w->base + w->pos, buf, (size_t)n);
        w->pos += n;
    }
    if (bytes_written != nullptr) {
        *bytes_written = size_bytes;
    }
    return NANOARROW_OK;
}

static inline void ftlc_arrow_writer_release(struct ArrowIpcOutputStream* stream) {
    stream->private_data = nullptr;
    stream->release = nullptr;
}

static inline int ftlc_udf_dispatch_arrow(
    FtlcArrowSlotMeta* meta,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
) {
    if ((meta->input_offset % FTLC_UDF_ALIGNMENT) != 0u ||
        (meta->output_offset % FTLC_UDF_ALIGNMENT) != 0u) {
        return FTLC_ERR_UNALIGNED;
    }
    if (meta->input_offset > payload_capacity ||
        meta->input_length > payload_capacity - meta->input_offset ||
        meta->output_offset > payload_capacity ||
        meta->output_capacity > payload_capacity - meta->output_offset) {
        return FTLC_ERR_OUT_OF_BOUNDS;
    }

    /* Zero-copy input decode directly over shared-memory payload (0 heap copies for uncompressed LE). */
    const uint8_t* cursor = payload + meta->input_offset;
    uint64_t remaining = meta->input_length;

    struct ArrowIpcDecoder decoder;
    struct ArrowSchema in_schema;
    struct ArrowSchema out_schema;
    struct ArrowArray out_array;
    struct ArrowError err;
    memset(&in_schema, 0, sizeof(in_schema));
    memset(&out_schema, 0, sizeof(out_schema));
    memset(&out_array, 0, sizeof(out_array));
    ArrowErrorInit(&err);

    ArrowErrorCode rc = ArrowIpcDecoderInit(&decoder);
    if (rc != NANOARROW_OK) {
        return 200 + rc;
    }

    int status = FTLC_OK;
    bool have_schema = false;
    struct ArrowArrayView* in_view_ptr = nullptr;

    while (remaining > 0u) {
        /* Arrow IPC stream EOS marker is 8 bytes: 0xFFFFFFFF 0x00000000 (or 4-byte 0x00000000). */
        if (remaining >= 8u &&
            cursor[0] == 0xFFu && cursor[1] == 0xFFu && cursor[2] == 0xFFu && cursor[3] == 0xFFu &&
            cursor[4] == 0u && cursor[5] == 0u && cursor[6] == 0u && cursor[7] == 0u) {
            break;
        }
        if (remaining >= 4u &&
            cursor[0] == 0u && cursor[1] == 0u && cursor[2] == 0u && cursor[3] == 0u) {
            break;
        }

        struct ArrowBufferView msg_view;
        msg_view.data.data = cursor;
        msg_view.size_bytes = (int64_t)remaining;

        rc = ArrowIpcDecoderVerifyHeader(&decoder, msg_view, &err);
        if (rc != NANOARROW_OK) {
            status = 250 + rc;
            goto cleanup_decoder;
        }
        rc = ArrowIpcDecoderDecodeHeader(&decoder, msg_view, &err);
        if (rc != NANOARROW_OK) {
            status = 300 + rc;
            goto cleanup_decoder;
        }
        if (decoder.header_size_bytes < 0 || (uint64_t)decoder.header_size_bytes > remaining) {
            status = FTLC_ERR_OUT_OF_BOUNDS;
            goto cleanup_decoder;
        }
        cursor += (uint64_t)decoder.header_size_bytes;
        remaining -= (uint64_t)decoder.header_size_bytes;

        if (decoder.body_size_bytes < 0 || (uint64_t)decoder.body_size_bytes > remaining) {
            status = FTLC_ERR_OUT_OF_BOUNDS;
            goto cleanup_decoder;
        }
        struct ArrowBufferView body_view;
        body_view.data.data = cursor;
        body_view.size_bytes = decoder.body_size_bytes;
        cursor += (uint64_t)decoder.body_size_bytes;
        remaining -= (uint64_t)decoder.body_size_bytes;

        if (decoder.message_type == NANOARROW_IPC_MESSAGE_TYPE_SCHEMA) {
            if (in_schema.release) in_schema.release(&in_schema);
            rc = ArrowIpcDecoderDecodeSchema(&decoder, &in_schema, &err);
            if (rc != NANOARROW_OK) {
                status = 350 + rc;
                goto cleanup_decoder;
            }
            rc = ArrowIpcDecoderSetSchema(&decoder, &in_schema, &err);
            if (rc != NANOARROW_OK) {
                status = 360 + rc;
                goto cleanup_decoder;
            }
            ArrowIpcDecoderSetEndianness(&decoder, decoder.endianness);
            have_schema = true;
        } else if (decoder.message_type == NANOARROW_IPC_MESSAGE_TYPE_RECORD_BATCH) {
            if (!have_schema) {
                status = 400;
                goto cleanup_decoder;
            }
            rc = ArrowIpcDecoderDecodeArrayView(&decoder, body_view, -1, &in_view_ptr, &err);
            if (rc != NANOARROW_OK || in_view_ptr == nullptr) {
                status = 500 + rc;
                goto cleanup_decoder;
            }
            break;
        }
    }

    if (!have_schema || in_view_ptr == nullptr) {
        status = 401;
        ArrowErrorSet(&err, "Arrow IPC stream missing schema or record batch");
        goto cleanup_decoder;
    }

    status = ftlc_udf_arrow_kernel(in_view_ptr, &in_schema, &out_schema, &out_array, &err, user_param);
    if (status != FTLC_OK) {
        goto cleanup_decoder;
    }

    /* Encode output schema + batch + EOS directly into shared-memory slot payload. */
    FtlcArrowBufWriter bw = {
        .base = payload + meta->output_offset,
        .capacity = meta->output_capacity,
        .pos = 0u,
        .overflow = false
    };
    struct ArrowIpcOutputStream out_ipc;
    memset(&out_ipc, 0, sizeof(out_ipc));
    out_ipc.write = ftlc_arrow_write_cb;
    out_ipc.release = ftlc_arrow_writer_release;
    out_ipc.private_data = &bw;

    struct ArrowIpcWriter writer;
    rc = ArrowIpcWriterInit(&writer, &out_ipc);
    if (rc != NANOARROW_OK) {
        status = bw.overflow ? FTLC_ERR_OUT_OF_BOUNDS : (700 + rc);
        if (out_ipc.release) out_ipc.release(&out_ipc);
        goto cleanup_decoder;
    }

    struct ArrowArrayView out_view;
    memset(&out_view, 0, sizeof(out_view));
    rc = ArrowIpcWriterWriteSchema(&writer, &out_schema, &err);
    if (rc == NANOARROW_OK) {
        rc = ArrowArrayViewInitFromSchema(&out_view, &out_schema, &err);
    }
    if (rc == NANOARROW_OK) {
        rc = ArrowArrayViewSetArray(&out_view, &out_array, &err);
    }
    if (rc == NANOARROW_OK) {
        rc = ArrowIpcWriterWriteArrayView(&writer, &out_view, &err);
    }
    if (rc == NANOARROW_OK) {
        rc = ArrowIpcWriterWriteArrayView(&writer, nullptr, &err);
    }

    ArrowArrayViewReset(&out_view);
    ArrowIpcWriterReset(&writer);

    if (rc != NANOARROW_OK) {
        status = bw.overflow ? FTLC_ERR_OUT_OF_BOUNDS : (800 + rc);
        meta->output_length = 0u;
    } else {
        meta->output_length = bw.pos;
    }

cleanup_decoder:
    if (out_array.release) out_array.release(&out_array);
    if (out_schema.release) out_schema.release(&out_schema);
    if (in_schema.release) in_schema.release(&in_schema);
    ArrowIpcDecoderReset(&decoder);
    if (status != FTLC_OK && err.message[0] != '\0') {
        fprintf(stderr, "ftlc_udf_arrow: %s\n", err.message);
        fflush(stderr);
    }
    return status;
}
#else
int ftlc_udf_kernel(
    FtlcTensorSpan inputs,
    FtlcTensorSpan outputs,
    uint8_t* payload,
    uint64_t payload_capacity,
    uint64_t user_param
);
#endif

/* -------------------------------------------------------------------------
 * Runtime Helpers & Validation
 * ------------------------------------------------------------------------- */

static inline uint64_t ftlc_udf_now_ns(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
    }
    return 0u;
}

static inline int ftlc_udf_read_exact(int fd, void* buf, size_t n) {
    uint8_t* p = (uint8_t*)buf;
    size_t got = 0u;
    while (got < n) {
        ssize_t r = read(fd, p + got, n - got);
        if (r == 0) {
            return (got == 0u) ? 0 : -1; /* 0 = clean EOF, -1 = truncated */
        }
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        got += (size_t)r;
    }
    return 1;
}

static inline int ftlc_udf_write_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t put = 0u;
    while (put < n) {
        ssize_t w = write(fd, p + put, n - put);
        if (w < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        put += (size_t)w;
    }
    return 0;
}

static inline int ftlc_udf_validate_header(const FtlcArenaHeader* hdr, uint64_t file_size) {
    if (file_size < FTLC_UDF_HEADER_SIZE) {
        return FTLC_ERR_SIZE_MISMATCH;
    }
    if (memcmp(hdr->magic, FTLC_UDF_ARENA_MAGIC, 8u) != 0) {
        return FTLC_ERR_BAD_MAGIC;
    }
    if (hdr->abi_version != FTLC_UDF_ABI_VERSION) {
        return FTLC_ERR_BAD_MAGIC;
    }
    if (hdr->alignment != FTLC_UDF_ALIGNMENT ||
        hdr->header_size != FTLC_UDF_HEADER_SIZE ||
        hdr->slot_meta_size != FTLC_UDF_SLOT_META_SIZE ||
        hdr->max_tensors != FTLC_UDF_MAX_TENSORS) {
        return FTLC_ERR_BAD_MAGIC;
    }
    if (hdr->num_slots == 0u) {
        return FTLC_ERR_BAD_SLOT;
    }
    if (hdr->slot_size <= FTLC_UDF_SLOT_META_SIZE ||
        (hdr->slot_size % FTLC_UDF_ALIGNMENT) != 0u) {
        return FTLC_ERR_UNALIGNED;
    }
    if (hdr->payload_capacity != hdr->slot_size - FTLC_UDF_SLOT_META_SIZE ||
        (hdr->payload_capacity % FTLC_UDF_ALIGNMENT) != 0u) {
        return FTLC_ERR_SIZE_MISMATCH;
    }
    uint64_t slots_bytes = 0u;
    if (ftlc_mul_u64_overflow((uint64_t)hdr->num_slots, hdr->slot_size, &slots_bytes)) {
        return FTLC_ERR_OUT_OF_BOUNDS;
    }
    if (slots_bytes > UINT64_MAX - FTLC_UDF_HEADER_SIZE) {
        return FTLC_ERR_OUT_OF_BOUNDS;
    }
    uint64_t expected_total = FTLC_UDF_HEADER_SIZE + slots_bytes;
    if (file_size < expected_total) {
        return FTLC_ERR_SIZE_MISMATCH;
    }
    return FTLC_OK;
}

static inline int ftlc_udf_validate_desc(
    const FtlcTensorDesc* d, uint64_t payload_capacity, bool expect_output
) {
    uint64_t elem_size = ftlc_dtype_size(d->dtype);
    if (elem_size == 0u) {
        return FTLC_ERR_BAD_DTYPE;
    }
    if (d->ndim > FTLC_UDF_MAX_NDIM) {
        return FTLC_ERR_BAD_NDIM;
    }
    bool is_output = (d->flags & FTLC_TENSOR_FLAG_OUTPUT) != 0u;
    if (is_output != expect_output) {
        return FTLC_ERR_BAD_FLAG;
    }
    if ((d->byte_offset % FTLC_UDF_ALIGNMENT) != 0u) {
        return FTLC_ERR_UNALIGNED;
    }
    uint64_t numel = 0u;
    if (!ftlc_desc_numel(d, &numel)) {
        return FTLC_ERR_BAD_NDIM;
    }
    uint64_t expected_bytes = 0u;
    if (ftlc_mul_u64_overflow(numel, elem_size, &expected_bytes)) {
        return FTLC_ERR_OUT_OF_BOUNDS;
    }
    if (d->byte_length != expected_bytes) {
        return FTLC_ERR_SIZE_MISMATCH;
    }
    if (d->byte_offset > payload_capacity ||
        d->byte_length > payload_capacity - d->byte_offset) {
        return FTLC_ERR_OUT_OF_BOUNDS;
    }
    return FTLC_OK;
}

static inline void ftlc_udf_print_abi_json(void) {
    printf(
        "{"
        "\"abi_version\":%u,"
        "\"alignment\":%u,"
        "\"max_tensors\":%u,"
        "\"max_ndim\":%u,"
        "\"sizeof_arena_header\":%zu,"
        "\"sizeof_tensor_desc\":%zu,"
        "\"sizeof_slot_meta\":%zu,"
        "\"sizeof_arrow_slot_meta\":%zu,"
        "\"sizeof_request_frame\":%zu,"
        "\"sizeof_response_frame\":%zu,"
        "\"offsets\":{"
          "\"arena_header\":{"
            "\"magic\":%zu,\"abi_version\":%zu,\"num_slots\":%zu,\"slot_size\":%zu,"
            "\"alignment\":%zu,\"header_size\":%zu,\"slot_meta_size\":%zu,"
            "\"max_tensors\":%zu,\"payload_capacity\":%zu,\"reserved\":%zu"
          "},"
          "\"tensor_desc\":{"
            "\"dtype\":%zu,\"ndim\":%zu,\"flags\":%zu,\"reserved\":%zu,"
            "\"shape\":%zu,\"byte_offset\":%zu,\"byte_length\":%zu"
          "},"
          "\"request_frame\":{"
            "\"magic\":%zu,\"seq_id\":%zu,\"slot_id\":%zu,\"num_inputs\":%zu,"
            "\"num_outputs\":%zu,\"flags\":%zu,\"user_param\":%zu"
          "},"
          "\"response_frame\":{"
            "\"seq_id\":%zu,\"status_code\":%zu,\"kernel_ns\":%zu"
          "}"
        "}"
        "}\n",
        FTLC_UDF_ABI_VERSION,
        FTLC_UDF_ALIGNMENT,
        FTLC_UDF_MAX_TENSORS,
        FTLC_UDF_MAX_NDIM,
        sizeof(FtlcArenaHeader),
        sizeof(FtlcTensorDesc),
        sizeof(FtlcSlotMeta),
        sizeof(FtlcArrowSlotMeta),
        sizeof(FtlcRequestFrame),
        sizeof(FtlcResponseFrame),
        offsetof(FtlcArenaHeader, magic),
        offsetof(FtlcArenaHeader, abi_version),
        offsetof(FtlcArenaHeader, num_slots),
        offsetof(FtlcArenaHeader, slot_size),
        offsetof(FtlcArenaHeader, alignment),
        offsetof(FtlcArenaHeader, header_size),
        offsetof(FtlcArenaHeader, slot_meta_size),
        offsetof(FtlcArenaHeader, max_tensors),
        offsetof(FtlcArenaHeader, payload_capacity),
        offsetof(FtlcArenaHeader, reserved),
        offsetof(FtlcTensorDesc, dtype),
        offsetof(FtlcTensorDesc, ndim),
        offsetof(FtlcTensorDesc, flags),
        offsetof(FtlcTensorDesc, reserved),
        offsetof(FtlcTensorDesc, shape),
        offsetof(FtlcTensorDesc, byte_offset),
        offsetof(FtlcTensorDesc, byte_length),
        offsetof(FtlcRequestFrame, magic),
        offsetof(FtlcRequestFrame, seq_id),
        offsetof(FtlcRequestFrame, slot_id),
        offsetof(FtlcRequestFrame, num_inputs),
        offsetof(FtlcRequestFrame, num_outputs),
        offsetof(FtlcRequestFrame, flags),
        offsetof(FtlcRequestFrame, user_param),
        offsetof(FtlcResponseFrame, seq_id),
        offsetof(FtlcResponseFrame, status_code),
        offsetof(FtlcResponseFrame, kernel_ns)
    );
}

static inline int ftlc_udf_run_loop(const char* arena_path) {
    /* Ignore SIGPIPE so a dropped parent pipe produces a clean write error. */
    signal(SIGPIPE, SIG_IGN);

    int fd = open(arena_path, O_RDWR);
    if (fd < 0) {
        fprintf(stderr, "ftlc_udf_runtime: open('%s') failed: %s\n", arena_path, strerror(errno));
        return 10;
    }

    uint64_t file_size = 0u;
#if FTLC_UDF_HAS_SYS_STAT
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)FTLC_UDF_HEADER_SIZE) {
        fprintf(stderr, "ftlc_udf_runtime: fstat failed or arena too small\n");
        close(fd);
        return 11;
    }
    file_size = (uint64_t)st.st_size;
#else
    off_t end = lseek(fd, 0, SEEK_END);
    if (end < (off_t)FTLC_UDF_HEADER_SIZE) {
        fprintf(stderr, "ftlc_udf_runtime: arena too small\n");
        close(fd);
        return 11;
    }
    file_size = (uint64_t)end;
#endif

    void* base = mmap(nullptr, (size_t)file_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "ftlc_udf_runtime: mmap(%llu) failed: %s\n",
                (unsigned long long)file_size, strerror(errno));
        close(fd);
        return 12;
    }

    const FtlcArenaHeader* hdr = (const FtlcArenaHeader*)base;
    int hdr_rc = ftlc_udf_validate_header(hdr, file_size);
    if (hdr_rc != FTLC_OK) {
        fprintf(stderr, "ftlc_udf_runtime: invalid arena header (rc=%d)\n", hdr_rc);
        munmap(base, (size_t)file_size);
        close(fd);
        return 13;
    }

    const uint32_t num_slots = hdr->num_slots;
    const uint64_t slot_size = hdr->slot_size;
    const uint64_t payload_capacity = hdr->payload_capacity;
    uint8_t* bytes = (uint8_t*)base;

    FtlcRequestFrame req;
    for (;;) {
        int rrc = ftlc_udf_read_exact(STDIN_FILENO, &req, sizeof(req));
        if (rrc == 0) {
            break; /* clean EOF on parent pipe close */
        }
        if (rrc < 0) {
            fprintf(stderr, "ftlc_udf_runtime: truncated request frame\n");
            munmap(base, (size_t)file_size);
            close(fd);
            return 14;
        }

        FtlcResponseFrame resp;
        resp.seq_id = req.seq_id;
        resp.status_code = FTLC_OK;
        resp.kernel_ns = 0u;

        /* Ensure parent's metadata & input tensor writes are visible before validation. */
        atomic_thread_fence(memory_order_acquire);

        if (req.magic != FTLC_UDF_REQ_MAGIC) {
            resp.status_code = FTLC_ERR_BAD_MAGIC;
        } else if (req.slot_id >= num_slots) {
            resp.status_code = FTLC_ERR_BAD_SLOT;
        } else if ((req.flags & FTLC_REQ_FLAG_ARROW_IPC) != 0u) {
#ifdef FTLC_UDF_ENABLE_ARROW_IPC
            uint64_t slot_offset = FTLC_UDF_HEADER_SIZE + (uint64_t)req.slot_id * slot_size;
            FtlcArrowSlotMeta* ameta = (FtlcArrowSlotMeta*)(bytes + slot_offset);
            uint8_t* payload = bytes + slot_offset + FTLC_UDF_SLOT_META_SIZE;
            uint64_t t0 = ftlc_udf_now_ns();
            resp.status_code = ftlc_udf_dispatch_arrow(
                ameta, payload, payload_capacity, req.user_param
            );
            uint64_t t1 = ftlc_udf_now_ns();
            resp.kernel_ns = (t1 >= t0) ? (t1 - t0) : 0u;
#else
            resp.status_code = FTLC_ERR_BAD_FLAG;
#endif
        } else if (req.num_inputs > FTLC_UDF_MAX_TENSORS ||
                   req.num_outputs > FTLC_UDF_MAX_TENSORS - req.num_inputs) {
            resp.status_code = FTLC_ERR_TOO_MANY_TENSORS;
        } else {
            uint64_t slot_offset = FTLC_UDF_HEADER_SIZE + (uint64_t)req.slot_id * slot_size;
            const FtlcSlotMeta* meta = (const FtlcSlotMeta*)(bytes + slot_offset);
            uint8_t* payload = bytes + slot_offset + FTLC_UDF_SLOT_META_SIZE;

            int vrc = FTLC_OK;
            for (uint32_t i = 0u; i < req.num_inputs; ++i) {
                vrc = ftlc_udf_validate_desc(&meta->descs[i], payload_capacity, false);
                if (vrc != FTLC_OK) break;
            }
            if (vrc == FTLC_OK) {
                for (uint32_t i = 0u; i < req.num_outputs; ++i) {
                    vrc = ftlc_udf_validate_desc(&meta->descs[req.num_inputs + i], payload_capacity, true);
                    if (vrc != FTLC_OK) break;
                }
            }

            if (vrc != FTLC_OK) {
                resp.status_code = vrc;
            } else {
                FtlcTensorSpan inputs = {
                    .ptr = &meta->descs[0],
                    .count = req.num_inputs
                };
                FtlcTensorSpan outputs = {
                    .ptr = &meta->descs[req.num_inputs],
                    .count = req.num_outputs
                };
                uint64_t t0 = ftlc_udf_now_ns();
                resp.status_code = ftlc_udf_kernel(
                    inputs, outputs, payload, payload_capacity, req.user_param
                );
                uint64_t t1 = ftlc_udf_now_ns();
                resp.kernel_ns = (t1 >= t0) ? (t1 - t0) : 0u;
            }
        }

        /* Ensure kernel output tensor writes are visible before sending completion frame. */
        atomic_thread_fence(memory_order_release);

        if (ftlc_udf_write_exact(STDOUT_FILENO, &resp, sizeof(resp)) != 0) {
            munmap(base, (size_t)file_size);
            close(fd);
            return 15;
        }
    }

    munmap(base, (size_t)file_size);
    close(fd);
    return 0;
}

#ifndef FTLC_UDF_NO_MAIN
int main(int argc, char** argv) {
    if (argc == 2 && strcmp(argv[1], "--check-abi") == 0) {
        ftlc_udf_print_abi_json();
        return 0;
    }
    if (argc != 2) {
        fprintf(stderr, "usage: %s <arena_path> | --check-abi\n", argc > 0 ? argv[0] : "worker");
        return 2;
    }
    return ftlc_udf_run_loop(argv[1]);
}
#endif

#ifdef __cplusplus
}
#endif

#endif /* FTLC_UDF_RUNTIME_H */
