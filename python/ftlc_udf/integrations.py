"""Pickleable 1-line adapters for PyTorch DataLoader, Polars, Ray Data, PySpark, DuckDB, Delta & Iceberg."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Iterator, Sequence

if TYPE_CHECKING:
    import pyarrow as pa
    from .arrow_bridge import FtlcArrowKernel
    from .torch_bridge import FtlcKernel


class TorchCollateAdapter:
    """Drop-in pickleable DataLoader `collate_fn` running an FtlcKernel on stacked batch tensors.

    Assumes each dataset item is a tuple/list of `(in_0, ..., in_{k-1}, *passthrough_items)`
    or a single tensor (when the kernel takes 1 input and there are no passthrough items).
    """

    def __init__(
        self,
        kernel: "FtlcKernel",
        *,
        user_param: int = 0,
        copy_outputs: bool = True,
        input_indices: Sequence[int] | None = None,
    ) -> None:
        self.kernel = kernel
        self.user_param = user_param
        self.copy_outputs = copy_outputs
        self.input_indices = tuple(input_indices) if input_indices is not None else None

    def __call__(self, batch: Sequence[Any]) -> Any:
        import torch

        if not batch:
            return batch
        first = batch[0]
        n_in = len(self.kernel.inputs)

        if isinstance(first, torch.Tensor):
            stacked = torch.stack(list(batch), dim=0)
            return self.kernel(stacked, user_param=self.user_param, copy_outputs=self.copy_outputs)

        if not isinstance(first, (tuple, list)):
            raise TypeError(
                f"TorchCollateAdapter expects Tensor or tuple/list items, got {type(first).__name__}"
            )

        cols = [torch.stack([item[i] for item in batch], dim=0) if isinstance(first[i], torch.Tensor)
                else [item[i] for item in batch]
                for i in range(len(first))]
        indices = self.input_indices if self.input_indices is not None else tuple(range(n_in))
        kernel_inputs = [cols[i] for i in indices]
        out = self.kernel(*kernel_inputs, user_param=self.user_param, copy_outputs=self.copy_outputs)

        passthrough = [cols[i] for i in range(len(cols)) if i not in indices]
        if not passthrough:
            return out
        if isinstance(out, tuple):
            return (*out, *passthrough)
        return (out, *passthrough)


class PolarsBatchAdapter:
    """Pickleable adapter for `polars.DataFrame.map_batches(...)` / `LazyFrame.map_batches(...)`."""

    def __init__(
        self,
        kernel: "FtlcArrowKernel",
        *,
        user_param: int = 0,
        copy_outputs: bool = False,
    ) -> None:
        self.kernel = kernel
        self.user_param = user_param
        self.copy_outputs = copy_outputs

    def __call__(self, df: Any) -> Any:
        import polars as pl

        out_arrow = self.kernel(
            df.to_arrow(), user_param=self.user_param, copy_outputs=self.copy_outputs
        )
        return pl.from_arrow(out_arrow)


class RayBatchAdapter:
    """Pickleable adapter for `ray.data.Dataset.map_batches(fn, batch_format='pyarrow')`."""

    def __init__(
        self,
        kernel: "FtlcArrowKernel",
        *,
        user_param: int = 0,
        copy_outputs: bool = True,
    ) -> None:
        self.kernel = kernel
        self.user_param = user_param
        self.copy_outputs = copy_outputs

    def __call__(self, batch: Any) -> Any:
        return self.kernel(batch, user_param=self.user_param, copy_outputs=self.copy_outputs)


class PySparkArrowAdapter:
    """Pickleable partition adapter for `pyspark.sql.DataFrame.mapInArrow(fn, schema=...)`."""

    def __init__(
        self,
        kernel: "FtlcArrowKernel",
        *,
        user_param: int = 0,
        copy_outputs: bool = True,
    ) -> None:
        self.kernel = kernel
        self.user_param = user_param
        self.copy_outputs = copy_outputs

    def __call__(self, batch_iter: Iterator["pa.RecordBatch"]) -> Iterator["pa.RecordBatch"]:
        for batch in batch_iter:
            yield self.kernel(batch, user_param=self.user_param, copy_outputs=self.copy_outputs)


def map_record_batch_reader(
    kernel: "FtlcArrowKernel",
    reader: "pa.RecordBatchReader",
    *,
    output_schema: "pa.Schema | None" = None,
    user_param: int = 0,
    copy_outputs: bool = True,
) -> "pa.RecordBatchReader":
    """Stream-transform a PyArrow RecordBatchReader in constant memory.

    Plugs directly into DuckDB (`con.register("t", reader)`), Delta Lake (`write_deltalake`),
    and Apache Iceberg (`table.append` / `scan.to_arrow_batch_reader()`).
    """
    import pyarrow as pa

    it = iter(reader)
    first_out: pa.RecordBatch | None = None
    if output_schema is None:
        try:
            first_in = next(it)
        except StopIteration:
            empty_in = pa.RecordBatch.from_arrays(
                [pa.array([], type=f.type) for f in reader.schema],
                schema=reader.schema,
            )
            first_out = kernel(empty_in, user_param=user_param, copy_outputs=copy_outputs)
            return pa.RecordBatchReader.from_batches(first_out.schema, [])
        first_out = kernel(first_in, user_param=user_param, copy_outputs=copy_outputs)
        output_schema = first_out.schema

    def _gen() -> Iterator[pa.RecordBatch]:
        if first_out is not None:
            yield first_out
        for batch in it:
            yield kernel(batch, user_param=user_param, copy_outputs=copy_outputs)

    return pa.RecordBatchReader.from_batches(output_schema, _gen())
