"""Prepare interactive tools package (`slicer.ui.tools.prepare`)."""
from __future__ import annotations

from slicer.ui.tools.tool_base import ToolBase

from .auto_orient_tool import AutoOrientTool
from .boolean_tool import BooleanTool
from .copy_arrange import CopyArrangeTool
from .cut_connectors import CutConnectorsTool
from .drain_holes import DrainHolesTool
from .hollow_infill import HollowInfillTool
from .lay_flat import LayFlatTool
from .measure_tool import MeasureTool
from .text_tag import TextTagTool

PREPARE_TOOLS: dict[str, type[ToolBase]] = {
    CopyArrangeTool.tool_id: CopyArrangeTool,
    AutoOrientTool.tool_id: AutoOrientTool,
    HollowInfillTool.tool_id: HollowInfillTool,
    DrainHolesTool.tool_id: DrainHolesTool,
    CutConnectorsTool.tool_id: CutConnectorsTool,
    BooleanTool.tool_id: BooleanTool,
    TextTagTool.tool_id: TextTagTool,
    LayFlatTool.tool_id: LayFlatTool,
    MeasureTool.tool_id: MeasureTool,
}

__all__ = [
    "AutoOrientTool",
    "BooleanTool",
    "CopyArrangeTool",
    "CutConnectorsTool",
    "DrainHolesTool",
    "HollowInfillTool",
    "LayFlatTool",
    "MeasureTool",
    "PREPARE_TOOLS",
    "TextTagTool",
]
