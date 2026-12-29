"""Support Tool Suite (`slicer.ui.tools.supports`)."""
from __future__ import annotations

from slicer.ui.tools.tool_base import ToolBase

from .auto_magic_tool import SupportsAutoTool, SupportsMagicTool
from .batch_tool import SupportsBatchTool
from .brace_tool import SupportsBraceTool
from .edit_tool import SupportsEditTool
from .manual_tool import SupportsManualTool
from .mirror_tool import SupportsMirrorTool
from .profile_box import SupportProfileBox
from .raft_tool import RaftTool
from .support_center import SupportCenterTool, SupportSchematicWidget
from .tree_tool import SupportsTreeTool

SUPPORT_TOOLS: dict[str, type[ToolBase]] = {
    SupportsMagicTool.tool_id: SupportsMagicTool,
    SupportsAutoTool.tool_id: SupportsAutoTool,
    SupportsManualTool.tool_id: SupportsManualTool,
    SupportsEditTool.tool_id: SupportsEditTool,
    SupportsBatchTool.tool_id: SupportsBatchTool,
    SupportsMirrorTool.tool_id: SupportsMirrorTool,
    RaftTool.tool_id: RaftTool,
    SupportsBraceTool.tool_id: SupportsBraceTool,
    SupportsTreeTool.tool_id: SupportsTreeTool,
    SupportCenterTool.tool_id: SupportCenterTool,
}

__all__ = [
    "SUPPORT_TOOLS",
    "SupportProfileBox",
    "SupportSchematicWidget",
    "SupportCenterTool",
    "SupportsManualTool",
    "SupportsEditTool",
    "SupportsBatchTool",
    "SupportsAutoTool",
    "SupportsMagicTool",
    "SupportsMirrorTool",
    "RaftTool",
    "SupportsBraceTool",
    "SupportsTreeTool",
]
