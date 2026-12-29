"""PyTorch zero-copy bridge (storage-pinned torch.frombuffer + fork/spawn-safe worker pool)."""
from __future__ import annotations

import os
from typing import Callable, Sequence

import torch

from .abi import MAX_NDIM, MAX_TENSORS, Dtype, dtype_itemsize
from .arena import SlotLease
from .compiler import CompiledKernel, compile_kernel
from .integrations import TorchCollateAdapter
from .runtime_pool import _ProcessLocalKernel
from .worker import _UNSET

TensorSpec = tuple[str, torch.dtype]
ShapeSpec = tuple[int, ...] | None
OutputShapeFn = Callable[[list[tuple[int, ...]]], list[tuple[int, ...]]]

_TORCH_TO_FTLC_DTYPE: dict[torch.dtype, Dtype] = {
    torch.float32: Dtype.F32,
    torch.float64: Dtype.F64,
    torch.int8: Dtype.I8,
    torch.int16: Dtype.I16,
    torch.int32: Dtype.I32,
    torch.int64: Dtype.I64,
    torch.uint8: Dtype.U8,
    torch.bool: Dtype.BOOL,
}
for _tname, _fdtype in (("uint16", Dtype.U16), ("uint32", Dtype.U32), ("uint64", Dtype.U64)):
    _td = getattr(torch, _tname, None)
    if _td is not None:
        _TORCH_TO_FTLC_DTYPE[_td] = _fdtype

_FTLC_TO_TORCH_DTYPE: dict[Dtype, torch.dtype] = {v: k for k, v in _TORCH_TO_FTLC_DTYPE.items()}


def torch_dtype_to_ftlc(dtype: torch.dtype) -> Dtype:
    ft = _TORCH_TO_FTLC_DTYPE.get(dtype)
    if ft is None:
        raise TypeError(f"unsupported PyTorch dtype for ftlc-udf: {dtype}")
    return ft


def _copy_tensor_into_view(tensor: torch.Tensor, dst_view: memoryview) -> None:
    """Copy contiguous CPU tensor bytes directly into a shared-memory memoryview."""
    nbytes = tensor.numel() * tensor.element_size()
    if nbytes == 0:
        return
    raw = tensor.reshape(-1).view(torch.uint8).numpy()
    dst_view[:nbytes] = raw


def _wrap_output_tensor(
    lease: SlotLease,
    *,
    dtype: torch.dtype,
    shape: tuple[int, ...],
    rel_offset: int,
    nbytes: int,
    copy_output: bool,
) -> torch.Tensor:
    """Wrap a slot payload region as a CPU torch.Tensor.

    In zero-copy mode, pins the ring slot to the ctypes buffer owned by PyTorch's
    UntypedStorage, so slicing/viewing (`sub = out[:10]; del out`) keeps the slot
    pinned until the LAST tensor sharing that storage is garbage-collected.
    """
    numel = 1
    for d in shape:
        numel *= d
    if numel == 0:
        return torch.empty(shape, dtype=dtype)
    if copy_output:
        raw = torch.frombuffer(
            lease._arena.mm, dtype=dtype, count=numel, offset=lease.abs_offset(rel_offset)
        )
        t = raw.view(*shape) if shape != (numel,) else raw
        return t.clone()
    pinned_buf = lease.pinned_ctypes_buffer(rel_offset, nbytes)
    t = torch.frombuffer(pinned_buf, dtype=dtype, count=numel)
    return t.view(*shape) if shape != (numel,) else t


class FtlcKernel(_ProcessLocalKernel):
    """Compiled C23 kernel callable on PyTorch CPU tensors.

    Thread-safe, fork-safe, and pickleable for `spawn` DataLoader workers.
    """

    def __init__(
        self,
        source: str,
        *,
        inputs: Sequence[TensorSpec],
        outputs: Sequence[TensorSpec],
        slot_mb: float = 16.0,
        slot_bytes: int | None = None,
        num_slots: int = 4,
        backend: str = "ftlc",
        opt_level: str = "-O3",
        debug_bounds: bool = False,
        extra_flags: Sequence[str] = (),
        timeout_s: float | None = 5.0,
        copy_outputs: bool = False,
        output_shape_fn: OutputShapeFn | None = None,
        output_shapes: Sequence[ShapeSpec] | None = None,
        always_tuple: bool = False,
        cache_dir: str | os.PathLike[str] | None = None,
        source_name: str = "user_kernel.c",
        auto_respawn: bool = True,
        compiled: CompiledKernel | None = None,
    ) -> None:
        if len(inputs) + len(outputs) > MAX_TENSORS:
            raise ValueError(f"total inputs + outputs ({len(inputs) + len(outputs)}) exceeds {MAX_TENSORS}")
        if not outputs:
            raise ValueError("at least one output tensor spec is required")

        self.source = source
        self.inputs = tuple((name, dt) for name, dt in inputs)
        self.outputs = tuple((name, dt) for name, dt in outputs)
        self._input_ftlc_dtypes = tuple(torch_dtype_to_ftlc(dt) for _, dt in self.inputs)
        self._output_ftlc_dtypes = tuple(torch_dtype_to_ftlc(dt) for _, dt in self.outputs)

        if slot_bytes is None:
            raw_bytes = int(slot_mb * 1024 * 1024)
            slot_bytes = max(64, (raw_bytes + 63) & ~63)
        elif slot_bytes <= 0 or (slot_bytes % 64) != 0:
            raise ValueError("slot_bytes must be a positive multiple of 64")

        self.backend = backend
        self.opt_level = opt_level
        self.debug_bounds = debug_bounds
        self.extra_flags = tuple(extra_flags)
        self.copy_outputs = copy_outputs
        self.output_shape_fn = output_shape_fn
        self.output_shapes = tuple(output_shapes) if output_shapes is not None else None
        self.always_tuple = always_tuple
        self.cache_dir = str(cache_dir) if cache_dir is not None else None
        self.source_name = source_name

        if compiled is None:
            compiled = compile_kernel(
                source,
                backend=backend,
                opt_level=opt_level,
                debug_bounds=debug_bounds,
                extra_flags=extra_flags,
                cache_dir=cache_dir,
                source_name=source_name,
            )

        self._init_runtime_pool(
            compiled=compiled,
            num_slots=num_slots,
            slot_bytes=slot_bytes,
            timeout_s=timeout_s,
            auto_respawn=auto_respawn,
            arena_prefix=f"ftlc_torch_{backend}",
        )

    def __getstate__(self) -> dict:
        return {
            "source": self.source,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "slot_bytes": self.slot_bytes,
            "num_slots": self.num_slots,
            "backend": self.backend,
            "opt_level": self.opt_level,
            "debug_bounds": self.debug_bounds,
            "extra_flags": self.extra_flags,
            "timeout_s": self.timeout_s,
            "copy_outputs": self.copy_outputs,
            "output_shape_fn": self.output_shape_fn,
            "output_shapes": self.output_shapes,
            "always_tuple": self.always_tuple,
            "cache_dir": self.cache_dir,
            "source_name": self.source_name,
            "auto_respawn": self.auto_respawn,
            "compiled": self.compiled,
        }

    def __setstate__(self, state: dict) -> None:
        self.__init__(**state)

    def _resolve_output_shapes(self, in_shapes: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
        if self.output_shape_fn is not None:
            resolved = [tuple(s) for s in self.output_shape_fn(in_shapes)]
            if len(resolved) != len(self.outputs):
                raise ValueError(
                    f"output_shape_fn returned {len(resolved)} shapes, expected {len(self.outputs)}"
                )
            return resolved
        if self.output_shapes is not None:
            if len(self.output_shapes) != len(self.outputs):
                raise ValueError(
                    f"output_shapes has {len(self.output_shapes)} entries, expected {len(self.outputs)}"
                )
            default_shape = in_shapes[0] if in_shapes else (0,)
            return [tuple(s) if s is not None else default_shape for s in self.output_shapes]
        default_shape = in_shapes[0] if in_shapes else (0,)
        return [default_shape for _ in self.outputs]

    def __call__(
        self,
        *tensors: torch.Tensor,
        user_param: int = 0,
        copy_outputs: bool | None = None,
        timeout_s: float | None | object = _UNSET,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if len(tensors) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} input tensors, got {len(tensors)}")

        do_copy = self.copy_outputs if copy_outputs is None else copy_outputs
        prepared: list[torch.Tensor] = []
        in_shapes: list[tuple[int, ...]] = []
        for idx, (t, (name, expected_dt)) in enumerate(zip(tensors, self.inputs)):
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"input {idx} ({name}) must be a torch.Tensor, got {type(t).__name__}")
            if not t.is_cpu:
                raise ValueError(f"input {idx} ({name}) must be a CPU tensor, got device={t.device}")
            if t.dtype != expected_dt:
                raise TypeError(
                    f"input {idx} ({name}) expected dtype {expected_dt}, got {t.dtype}"
                )
            if t.ndim > MAX_NDIM:
                raise ValueError(f"input {idx} ({name}) has ndim={t.ndim} > MAX_NDIM={MAX_NDIM}")
            if not t.is_contiguous():
                t = t.contiguous()
            prepared.append(t.detach() if t.requires_grad else t)
            in_shapes.append(tuple(t.shape))

        out_shapes = self._resolve_output_shapes(in_shapes)
        rt = self._ensure_local_runtime()

        lease = rt.arena.acquire_slot()
        try:
            for t, ft_dt, shape in zip(prepared, self._input_ftlc_dtypes, in_shapes):
                nbytes = t.numel() * t.element_size()
                rel_off = lease.alloc_tensor(ft_dt, shape, nbytes, is_output=False)
                if nbytes > 0:
                    _copy_tensor_into_view(t, lease.payload_view(rel_off, nbytes))

            out_specs: list[tuple[int, int, torch.dtype, tuple[int, ...]]] = []
            for (_, t_dt), ft_dt, shape in zip(self.outputs, self._output_ftlc_dtypes, out_shapes):
                numel = 1
                for d in shape:
                    numel *= d
                nbytes = numel * dtype_itemsize(ft_dt)
                rel_off = lease.alloc_tensor(ft_dt, shape, nbytes, is_output=True)
                out_specs.append((rel_off, nbytes, t_dt, shape))

            resp = rt.worker.execute(lease, user_param=user_param, timeout_s=timeout_s)
            self.last_kernel_ns = resp.kernel_ns

            results = [
                _wrap_output_tensor(
                    lease,
                    dtype=t_dt,
                    shape=shape,
                    rel_offset=rel_off,
                    nbytes=nbytes,
                    copy_output=do_copy,
                )
                for rel_off, nbytes, t_dt, shape in out_specs
            ]
        finally:
            lease.release()

        if len(results) == 1 and not self.always_tuple:
            return results[0]
        return tuple(results)

    def as_collate_fn(
        self,
        *,
        user_param: int = 0,
        copy_outputs: bool = True,
        input_indices: Sequence[int] | None = None,
    ) -> TorchCollateAdapter:
        """Return a pickleable DataLoader `collate_fn` wrapping this kernel."""
        return TorchCollateAdapter(
            self,
            user_param=user_param,
            copy_outputs=copy_outputs,
            input_indices=input_indices,
        )


def ftlc_kernel(
    *,
    inputs: Sequence[TensorSpec],
    outputs: Sequence[TensorSpec],
    slot_mb: float = 16.0,
    slot_bytes: int | None = None,
    num_slots: int = 4,
    backend: str = "ftlc",
    opt_level: str = "-O3",
    debug_bounds: bool = False,
    extra_flags: Sequence[str] = (),
    timeout_s: float | None = 5.0,
    copy_outputs: bool = False,
    output_shape_fn: OutputShapeFn | None = None,
    output_shapes: Sequence[ShapeSpec] | None = None,
    always_tuple: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    auto_respawn: bool = True,
) -> Callable[[Callable[[], str]], FtlcKernel]:
    """Decorator turning a function returning C23 kernel source into a compiled FtlcKernel."""
    def _decorator(fn: Callable[[], str]) -> FtlcKernel:
        source = fn()
        if not isinstance(source, str):
            raise TypeError(f"@ftlc_kernel function {fn.__name__!r} must return a C23 source str")
        return FtlcKernel(
            source,
            inputs=inputs,
            outputs=outputs,
            slot_mb=slot_mb,
            slot_bytes=slot_bytes,
            num_slots=num_slots,
            backend=backend,
            opt_level=opt_level,
            debug_bounds=debug_bounds,
            extra_flags=extra_flags,
            timeout_s=timeout_s,
            copy_outputs=copy_outputs,
            output_shape_fn=output_shape_fn,
            output_shapes=output_shapes,
            always_tuple=always_tuple,
            cache_dir=cache_dir,
            source_name=f"{fn.__name__}.c",
            auto_respawn=auto_respawn,
        )
    return _decorator
