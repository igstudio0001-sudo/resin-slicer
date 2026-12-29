"""Exporter registry and format dispatch for `slicer`."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

from slicer.exporters.contracts import Exporter, ExporterInfo, ExportRequest
from slicer.exporters.goo import GooExporter
from slicer.exporters.png_stack import PngStackExporter
from slicer.exporters.pwmb import PwmbExporter
from slicer.exporters.sl1 import SL1Exporter, SL1SExporter


class ExporterRegistry:
    """Central registry for print-file exporters with id/extension lookup and dispatch."""

    def __init__(self) -> None:
        self._by_id: dict[str, Exporter] = {}
        self._by_ext: dict[str, Exporter] = {}

    def register(self, exporter: Exporter, *, aliases: Iterable[str] = ()) -> None:
        """Register an `Exporter` by its `info.id`, optional aliases, and extension."""
        info = exporter.info
        key = info.id.strip().lower()
        if not key:
            raise ValueError("Exporter info.id must be non-empty")
        self._by_id[key] = exporter
        for alias in aliases:
            ak = alias.strip().lower()
            if ak:
                self._by_id[ak] = exporter

        ext = info.extension.strip().lower()
        if ext:
            if not ext.startswith("."):
                ext = "." + ext
            self._by_ext[ext] = exporter

    def unregister(self, exporter_id: str) -> None:
        """Remove an exporter by id (and any extension pointing exclusively to it)."""
        key = exporter_id.strip().lower()
        exp = self._by_id.pop(key, None)
        if exp is None:
            return
        for ext, target in list(self._by_ext.items()):
            if target is exp:
                del self._by_ext[ext]
        for alias, target in list(self._by_id.items()):
            if target is exp:
                del self._by_id[alias]

    def has(self, exporter_id: str) -> bool:
        return exporter_id.strip().lower() in self._by_id

    def get(self, exporter_id: str) -> Exporter:
        """Lookup exporter by id (case-insensitive)."""
        key = exporter_id.strip().lower()
        if key not in self._by_id:
            avail = ", ".join(sorted({e.info.id for e in self._by_id.values()}))
            raise KeyError(f"Unknown exporter id {exporter_id!r}. Registered: {avail}")
        return self._by_id[key]

    def get_by_extension(self, ext: str) -> Exporter:
        """Lookup exporter by file extension (accepts `'.goo'` or `'goo'`)."""
        norm = ext.strip().lower()
        if not norm:
            if "png_stack" in self._by_id:
                return self._by_id["png_stack"]
            raise KeyError("Empty extension and no directory exporter registered")
        if not norm.startswith("."):
            norm = "." + norm
        if norm not in self._by_ext:
            avail = ", ".join(sorted(self._by_ext.keys()))
            raise KeyError(f"No exporter registered for extension {norm!r}. Known: {avail}")
        return self._by_ext[norm]

    def get_for_path(self, path: Path | str) -> Exporter:
        """Select exporter matching `path`'s suffix (or `png_stack` if directory/no suffix)."""
        p = Path(path)
        if p.suffix:
            return self.get_by_extension(p.suffix)
        return self.get("png_stack")

    def list_exporters(self) -> list[ExporterInfo]:
        """Return unique `ExporterInfo` metadata for all registered exporters."""
        seen: set[int] = set()
        result: list[ExporterInfo] = []
        for exp in self._by_id.values():
            oid = id(exp)
            if oid not in seen:
                seen.add(oid)
                result.append(exp.info)
        return result

    def export(
        self,
        req: ExportRequest,
        exporter_id: str | None = None,
    ) -> Path:
        """Validate `req` and dispatch to the requested or inferred exporter."""
        if exporter_id is not None:
            exporter = self.get(exporter_id)
        elif req.output_path and Path(req.output_path).suffix:
            exporter = self.get_by_extension(Path(req.output_path).suffix)
        elif req.printer.export_format and self.has(req.printer.export_format):
            exporter = self.get(req.printer.export_format)
        else:
            exporter = self.get("goo")

        errors = exporter.validate(req)
        if errors:
            raise ValueError(
                f"Validation failed for exporter {exporter.info.id!r}: " + "; ".join(errors)
            )
        return exporter.export(req)


def create_default_registry() -> ExporterRegistry:
    """Create an `ExporterRegistry` pre-populated with all built-in `slicer` exporters."""
    reg = ExporterRegistry()
    reg.register(GooExporter())
    reg.register(SL1SExporter())
    reg.register(SL1Exporter(model="SL1"))
    reg.register(PwmbExporter())
    reg.register(PngStackExporter(as_zip=False), aliases=("png", "folder"))
    reg.register(PngStackExporter(as_zip=True), aliases=("png_stack_zip",))
    return reg


_DEFAULT_REGISTRY: ExporterRegistry | None = None


def default_registry() -> ExporterRegistry:
    """Return the shared default `ExporterRegistry` instance."""
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = create_default_registry()
    return _DEFAULT_REGISTRY
