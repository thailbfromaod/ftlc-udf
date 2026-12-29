"""ftlc-udf: fast C23 native UDF runner on top of rysana-os/ftlc."""

__version__ = "0.1.0"

from .abi import ALIGNMENT, ABI_VERSION, Dtype, Status, align_up
from .arena import SharedArena, SlotLease
from .compiler import CompiledKernel, compile_kernel
from .exceptions import (
    CompilerDiagnostic,
    FtlcArenaFullError,
    FtlcCompileError,
    FtlcKernelError,
    FtlcTimeoutError,
    FtlcUdfError,
    FtlcWorkerCrashError,
)
from .integrations import (
    PolarsBatchAdapter,
    PySparkArrowAdapter,
    RayBatchAdapter,
    TorchCollateAdapter,
    map_record_batch_reader,
)
from .worker import WorkerProcess, WorkerResponse

__all__ = [
    "ABI_VERSION",
    "ALIGNMENT",
    "CompiledKernel",
    "CompilerDiagnostic",
    "Dtype",
    "FtlcArenaFullError",
    "FtlcArrowKernel",
    "FtlcCompileError",
    "FtlcKernel",
    "FtlcKernelError",
    "FtlcTimeoutError",
    "FtlcUdfError",
    "FtlcWorkerCrashError",
    "PolarsBatchAdapter",
    "PySparkArrowAdapter",
    "RayBatchAdapter",
    "SharedArena",
    "SlotLease",
    "Status",
    "TorchCollateAdapter",
    "WorkerProcess",
    "WorkerResponse",
    "align_up",
    "compile_kernel",
    "ftlc_arrow_kernel",
    "ftlc_kernel",
    "map_record_batch_reader",
]


def __getattr__(name: str):
    if name in ("FtlcKernel", "ftlc_kernel"):
        from .torch_bridge import FtlcKernel, ftlc_kernel
        return FtlcKernel if name == "FtlcKernel" else ftlc_kernel
    if name in ("FtlcArrowKernel", "ftlc_arrow_kernel"):
        from .arrow_bridge import FtlcArrowKernel, ftlc_arrow_kernel
        return FtlcArrowKernel if name == "FtlcArrowKernel" else ftlc_arrow_kernel
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
