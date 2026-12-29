"""Analysis interactive tools package (`slicer.ui.tools.analysis`)."""
from __future__ import annotations

from slicer.ui.tools.tool_base import ToolBase

from .collision_tool import CollisionTool
from .islands_tool import IslandsTool
from .overhangs_tool import OverhangsTool
from .suction_tool import SuctionTool

ANALYSIS_TOOLS: dict[str, type[ToolBase]] = {
    OverhangsTool.tool_id: OverhangsTool,
    SuctionTool.tool_id: SuctionTool,
    CollisionTool.tool_id: CollisionTool,
    IslandsTool.tool_id: IslandsTool,
}

__all__ = [
    "ANALYSIS_TOOLS",
    "CollisionTool",
    "IslandsTool",
    "OverhangsTool",
    "SuctionTool",
]
