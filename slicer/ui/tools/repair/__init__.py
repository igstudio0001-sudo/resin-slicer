"""Repair interactive tools package (`slicer.ui.tools.repair`)."""
from __future__ import annotations

from slicer.ui.tools.tool_base import ToolBase

from .repair_tool import RepairTool

REPAIR_TOOLS: dict[str, type[ToolBase]] = {
    RepairTool.tool_id: RepairTool,
}

__all__ = [
    "REPAIR_TOOLS",
    "RepairTool",
]
