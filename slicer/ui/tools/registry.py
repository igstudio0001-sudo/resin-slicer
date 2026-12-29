"""Unified canonical ToolRegistry for all 24 slicer interactive tools.

Loads `SUPPORT_TOOLS` directly and lazily/safely resolves `PREPARE_TOOLS`,
`REPAIR_TOOLS`, and `ANALYSIS_TOOLS` so the registry works cleanly both before
and after peer tool packages are installed on disk.
"""
from __future__ import annotations

import importlib
import sys
import traceback
from typing import Final, Iterator

from PySide6.QtWidgets import QWidget

from slicer.ui.tools.supports import SUPPORT_TOOLS
from slicer.ui.tools.tool_base import ToolBase, ToolContext, ToolHost

CANONICAL_TOOL_IDS: Final[tuple[str, ...]] = (
    # Prepare (9)
    "copy_arrange",
    "auto_orient",
    "hollow_infill",
    "drain_holes",
    "cut_connectors",
    "boolean",
    "text_tag",
    "lay_flat",
    "measure",
    # Repair (1)
    "repair",
    # Supports (10)
    "support_magic",
    "support_auto",
    "support_manual",
    "support_edit",
    "support_batch",
    "support_mirror",
    "support_raft",
    "support_brace",
    "support_tree",
    "support_center",
    # Analysis (4)
    "overhangs",
    "suction",
    "collision",
    "islands",
)

TOOL_CATEGORY_MAP: Final[dict[str, tuple[str, ...]]] = {
    "prepare": (
        "copy_arrange",
        "auto_orient",
        "hollow_infill",
        "drain_holes",
        "cut_connectors",
        "boolean",
        "text_tag",
        "lay_flat",
        "measure",
    ),
    "repair": ("repair",),
    "supports": (
        "support_magic",
        "support_auto",
        "support_manual",
        "support_edit",
        "support_batch",
        "support_mirror",
        "support_raft",
        "support_brace",
        "support_tree",
        "support_center",
    ),
    "analysis": (
        "overhangs",
        "suction",
        "collision",
        "islands",
    ),
}

_LAZY_PACKS: Final[tuple[tuple[str, str], ...]] = (
    ("slicer.ui.tools.prepare", "PREPARE_TOOLS"),
    ("slicer.ui.tools.repair", "REPAIR_TOOLS"),
    ("slicer.ui.tools.analysis", "ANALYSIS_TOOLS"),
)


def _safe_load_pack(module_name: str, attr_name: str) -> dict[str, type[ToolBase]]:
    try:
        mod = importlib.import_module(module_name)
    except Exception:  # noqa: BLE001
        return {}
    mapping = getattr(mod, attr_name, None)
    if not isinstance(mapping, dict):
        return {}
    out: dict[str, type[ToolBase]] = {}
    for tid, cls in mapping.items():
        if isinstance(tid, str) and isinstance(cls, type) and issubclass(cls, ToolBase):
            out[tid] = cls
    return out


class ToolRegistry:
    """Registry mapping canonical tool IDs to `ToolBase` subclasses."""

    canonical_ids: Final[tuple[str, ...]] = CANONICAL_TOOL_IDS

    def __init__(self, *, autoload: bool = True) -> None:
        self._classes: dict[str, type[ToolBase]] = {}
        self._loaded_packs: set[str] = set()
        if autoload:
            self.register_many(SUPPORT_TOOLS)
            self._loaded_packs.add("slicer.ui.tools.supports")
            self.refresh(invalidate_caches=False)

    def register(self, tool_id: str, tool_cls: type[ToolBase]) -> None:
        if not tool_id:
            raise ValueError("tool_id must be a non-empty string")
        if not (isinstance(tool_cls, type) and issubclass(tool_cls, ToolBase)):
            raise TypeError(f"{tool_cls!r} must be a ToolBase subclass")
        self._classes[tool_id] = tool_cls

    def register_many(self, tools: dict[str, type[ToolBase]]) -> None:
        for tid, cls in tools.items():
            self.register(tid, cls)

    def refresh(self, *, invalidate_caches: bool = True) -> int:
        """Attempt to discover and register any not-yet-loaded peer tool packs."""
        if invalidate_caches:
            importlib.invalidate_caches()
        added = 0
        for mod_name, attr_name in _LAZY_PACKS:
            if mod_name in self._loaded_packs:
                continue
            loaded = _safe_load_pack(mod_name, attr_name)
            if loaded:
                for tid, cls in loaded.items():
                    if tid not in self._classes:
                        added += 1
                    self._classes[tid] = cls
                self._loaded_packs.add(mod_name)
        return added

    def _ensure_resolved(self, tool_id: str) -> None:
        if tool_id in self._classes:
            return
        if len(self._loaded_packs) < len(_LAZY_PACKS) + 1:
            self.refresh(invalidate_caches=True)

    def get(self, tool_id: str) -> type[ToolBase] | None:
        self._ensure_resolved(tool_id)
        return self._classes.get(tool_id)

    def has(self, tool_id: str) -> bool:
        return self.get(tool_id) is not None

    def create(
        self,
        tool_id: str,
        ctx: ToolContext,
        parent: QWidget | None = None,
    ) -> ToolBase | None:
        cls = self.get(tool_id)
        if cls is None:
            return None
        return cls(ctx, parent=parent)

    def available_ids(self) -> list[str]:
        self.refresh(invalidate_caches=False)
        ordered = [tid for tid in CANONICAL_TOOL_IDS if tid in self._classes]
        extras = [tid for tid in self._classes if tid not in ordered]
        return ordered + extras

    def tool_ids(self) -> list[str]:
        return self.available_ids()

    def missing_ids(self) -> list[str]:
        self.refresh(invalidate_caches=False)
        return [tid for tid in CANONICAL_TOOL_IDS if tid not in self._classes]

    def all_classes(self) -> dict[str, type[ToolBase]]:
        self.refresh(invalidate_caches=False)
        return dict(self._classes)

    def by_category(self, category: str) -> dict[str, type[ToolBase]]:
        self.refresh(invalidate_caches=False)
        cat = category.strip().lower()
        ids = TOOL_CATEGORY_MAP.get(cat, ())
        return {tid: self._classes[tid] for tid in ids if tid in self._classes}

    def register_all_into(
        self,
        host: ToolHost,
        ctx: ToolContext,
        parent: QWidget | None = None,
    ) -> list[str]:
        """Instantiate all available tools and register them into `host`."""
        self.refresh(invalidate_caches=True)
        registered: list[str] = []
        for tid in self.available_ids():
            try:
                tool = self.create(tid, ctx, parent=parent or host)
            except Exception:  # noqa: BLE001 — сбой одного инструмента не отключает остальные
                print(f"Инструмент «{tid}» не загрузился:", file=sys.stderr)
                traceback.print_exc()
                continue
            if tool is not None:
                host.register_tool(tool)
                registered.append(tid)
        return registered

    # Friendly aliases for shell callers
    register_all = register_all_into
    populate_host = register_all_into

    def __contains__(self, tool_id: object) -> bool:
        return isinstance(tool_id, str) and self.has(tool_id)

    def __len__(self) -> int:
        self.refresh(invalidate_caches=False)
        return len(self._classes)

    def __iter__(self) -> Iterator[str]:
        return iter(self.available_ids())


__all__ = [
    "CANONICAL_TOOL_IDS",
    "TOOL_CATEGORY_MAP",
    "ToolRegistry",
]
