"""Phase 0 frozen 3D viewport interface for slicer.

Isolates all OpenGL/rendering implementation details behind `ViewportController`
so shell panels and interactive tools have zero GL/VTK leakage.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from PySide6.QtCore import QObject, Signal

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


class ViewMode(StrEnum):
    SOLID = "solid"
    XRAY = "xray"
    CAVITY = "cavity"
    WIREFRAME = "wireframe"
    OVERHANG = "overhang"


class GizmoMode(StrEnum):
    NONE = "none"
    MOVE = "move"
    ROTATE = "rotate"
    SCALE = "scale"
    SUPPORT_EDIT = "support_edit"


class CameraPreset(StrEnum):
    ISO = "iso"
    TOP = "top"
    BOTTOM = "bottom"
    FRONT = "front"
    BACK = "back"
    LEFT = "left"
    RIGHT = "right"


class PickKind(StrEnum):
    NONE = "none"
    MODEL = "model"
    SUPPORT_NODE = "support_node"
    SUPPORT_EDGE = "support_edge"
    BED = "bed"
    GIZMO = "gizmo"


@dataclass
class PickResult:
    """Result of a 3D surface, support, bed, or gizmo pick query."""

    hit: bool = False
    kind: PickKind = PickKind.NONE
    node_id: str = ""
    sub_id: str = ""  # support node/edge id or gizmo handle name
    face_index: int = -1
    pos_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)
    distance: float = 0.0
    screen_xy: tuple[float, float] = (0.0, 0.0)
    modifiers: int = 0  # Qt.KeyboardModifier bitmask
    button: int = 0  # Qt.MouseButton bitmask


class ViewportSignals(QObject):
    """Typed Qt signals emitted by a `ViewportController` implementation."""

    pick = Signal(object)  # PickResult
    hover = Signal(object)  # PickResult
    drag = Signal(object, object)  # (start: PickResult, current: PickResult)
    drag_end = Signal(object, object)  # (start: PickResult, end: PickResult)
    gizmo_preview = Signal(list, object)  # (node_ids: list[str], transforms: dict[str, Transform])
    gizmo_commit = Signal(list, object)  # (node_ids: list[str], transforms: dict[str, Transform])
    marquee = Signal(tuple, list)  # (rect_xywh: tuple[int,int,int,int], hit_ids: list[str])
    camera_changed = Signal()
    context_menu = Signal(object, object)  # (PickResult, глобальная точка) — правый щелчок на месте


@runtime_checkable
class ViewportController(Protocol):
    """Facade implemented by the GPU viewport widget."""

    @property
    def signals(self) -> ViewportSignals: ...

    def widget(self) -> Any: ...

    def set_bed(self, size_xyz: tuple[float, float, float], grid_step_mm: float = 10.0) -> None: ...

    def sync_plate(self, plate: Any) -> None: ...

    def set_view_mode(self, mode: ViewMode) -> None: ...

    def set_model_opacity(self, opacity: float) -> None: ...

    def set_supports_visible(self, visible: bool) -> None: ...

    def set_ortho(self, ortho: bool) -> None: ...

    def set_camera_preset(self, preset: CameraPreset) -> None: ...

    def fit_view(self, node_ids: list[str] | None = None) -> None: ...

    def set_gizmo_mode(self, mode: GizmoMode) -> None: ...

    def set_selected_supports(self, node_id: str, sub_ids: Iterable[str]) -> None: ...

    def set_clip_z(self, z_mm: float | None) -> None: ...

    def set_slice_overlay(
        self,
        z_mm: float | None,
        mask_u8: NDArray[np.uint8] | None = None,
        crop: tuple[int, int, int, int] | None = None,
        pixel_mm: tuple[float, float] | None = None,
        res_xy: tuple[int, int] | None = None,
    ) -> None: ...

    def set_overhang_overlay(
        self,
        node_id: str,
        face_mask: NDArray[np.bool_] | None,
    ) -> None: ...

    def set_markers(
        self,
        group: str,
        points_xyz: list[tuple[float, float, float]],
        color_rgba: tuple[float, float, float, float] = (1.0, 0.18, 0.39, 1.0),
        size_px: float = 8.0,
    ) -> None: ...

    def set_ghost_mesh(
        self,
        key: str,
        verts: NDArray[np.float32] | None,
        faces: NDArray[np.uint32] | None,
        color_rgba: tuple[float, float, float, float] = (0.13, 0.78, 0.91, 0.35),
    ) -> None: ...

    def set_rings(
        self,
        key: str,
        centers_xyz: list[tuple[float, float, float]],
        radii_mm: list[float],
        color_rgba: tuple[float, float, float, float] = (0.96, 0.62, 0.04, 0.9),
    ) -> None: ...

    def set_marquee(self, rect_xywh: tuple[int, int, int, int] | None) -> None: ...

    def pick_surface(self, screen_x: float, screen_y: float, *, supports: bool = True) -> PickResult: ...

    def request_render(self) -> None: ...
