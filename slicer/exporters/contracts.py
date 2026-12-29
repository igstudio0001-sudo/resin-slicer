"""Phase 0 frozen exporter contracts for slicer."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from slicer.model.contracts import (
    CancelFlag,
    EstimateInfo,
    PrinterProfile,
    PrintSettings,
    ProgressCallback,
    ResinProfile,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


@dataclass(frozen=True)
class ExporterInfo:
    """Static metadata describing an output format exporter."""

    id: str
    name: str
    extension: str  # e.g. ".goo", ".sl1s", ".pwmb", ".zip"
    description: str = ""
    supports_tsmc: bool = False
    supports_per_layer: bool = False
    supports_preview: bool = False
    supports_aa: bool = True
    is_directory: bool = False


@dataclass
class ExportRequest:
    """Complete input bundle passed to an Exporter."""

    slice_stack: Any  # SliceStack or sequence of EncodedLayer
    printer: PrinterProfile
    resin: ResinProfile
    settings: PrintSettings
    preview_rgb: NDArray[np.uint8] | None = None  # (H, W, 3) uint8 RGB
    output_path: Path = Path(".")
    estimate: EstimateInfo | None = None
    job_name: str = ""
    progress_cb: ProgressCallback | None = None
    cancel_flag: CancelFlag | None = None


@runtime_checkable
class Exporter(Protocol):
    """Protocol implemented by all resin print-file exporters (.goo, .sl1s, .pwmb, png)."""

    @property
    def info(self) -> ExporterInfo: ...

    def validate(self, req: ExportRequest) -> list[str]: ...

    def export(self, req: ExportRequest) -> Path: ...
