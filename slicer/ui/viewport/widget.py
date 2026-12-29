"""OpenGL 3.3 Core `GPUViewport(QOpenGLWidget)` implementing `ViewportController`.

Highlights:
- Zero mesh rebuild on Move / Rotate / Scale: source VBOs are cached by `mesh_sha256` and
  only the 4x4 `u_model` uniform updates per frame.
- Automatic VRAM eviction when models are removed from the plate.
- RMB orbit around cursor surface hit point (with green pivot indicator), MMB pan anchored
  to hit depth, scroll zoom toward cursor, View Cube presets, Ortho/Persp toggle.
- Under-bed camera (`eye.z < 0`) auto-fades the build plate and switches supports to
  contact-tips-only rendering & picking.
- Clean graceful fallback when run headless (`QT_QPA_PLATFORM=offscreen`) without GL 3.3.
"""
from __future__ import annotations

import ctypes
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import astuple, dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QSurfaceFormat,
    QWheelEvent,
)
from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
from PySide6.QtOpenGLWidgets import QOpenGLWidget
from PySide6.QtWidgets import QWidget

from slicer.engine.contracts import JobLane
from slicer.engine.jobs import JobManager
from slicer.engine.support_builder import raft_feet
from slicer.model.contracts import SupportEdgeKind, SupportGraph, SupportNodeKind, Transform
from slicer.model.scene import keeps_supports
from .camera import OrbitCamera
from .gizmos import (
    GizmoController,
    GizmoRenderer,
    SupportHandleInfo,
    transform_to_matrix,
)
from .interface import (
    CameraPreset,
    GizmoMode,
    PickKind,
    PickResult,
    ViewMode,
    ViewportSignals,
)
from .mesh_gpu import (
    MeshGPUCache,
    MeshGPUData,
    build_raft_buffer,
    SupportPickData,
    build_support_buffers,
    pick_support_graph,
    raycast_mesh,
    support_pick_data,
)
from .overlays import MeasureCallout, ViewportHUD
from .shaders import ShaderCompileError, ShaderLibrary

try:
    from OpenGL import GL as gl  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    gl = None  # type: ignore[assignment]


_SUPPORTED_DROP_EXTS = {".stl", ".obj", ".3mf", ".rproj"}
_VIEW_MODE_INT: dict[ViewMode, int] = {
    ViewMode.SOLID: 0,
    ViewMode.XRAY: 1,
    ViewMode.CAVITY: 2,
    ViewMode.WIREFRAME: 3,
    ViewMode.OVERHANG: 4,
}


# ---------------------------------------------------------------------------
# Internal Per-Node & Overlay Render Records
# ---------------------------------------------------------------------------


@dataclass
class _SupportGPUState:
    signature: tuple[Any, ...] = ()
    full_data: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 7), dtype=np.float32))
    tips_data: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 7), dtype=np.float32))
    raft_data: NDArray[np.float32] = field(default_factory=lambda: np.zeros((0, 7), dtype=np.float32))
    raft_key: tuple[Any, ...] | None = None  # какой рафт показан или сейчас строится
    pick_data: SupportPickData = field(default_factory=lambda: support_pick_data(None))  # те же опоры для мыши
    full_vao: int = 0
    full_vbo: int = 0
    tips_vao: int = 0
    tips_vbo: int = 0
    raft_vao: int = 0
    raft_vbo: int = 0
    dirty: bool = True


@dataclass
class _NodeRenderState:
    node_id: str
    mesh_key: str
    mesh_data: MeshGPUData
    transform: Transform
    model_matrix: NDArray[np.float32]
    visible: bool = True
    selected: bool = False
    locked: bool = False
    opacity: float = 1.0
    color_rgba: tuple[float, float, float, float] = (0.357, 0.553, 0.745, 1.0)  # #5B8DBE
    supports: SupportGraph | None = None
    support_gpu: _SupportGPUState = field(default_factory=_SupportGPUState)
    # Опоры едут вместе с моделью. Когда её наклонили, колонны уже неверны: видны одни кончики
    support_matrix: NDArray[np.float32] = field(default_factory=lambda: np.eye(4, dtype=np.float32))
    support_tips_only: bool = False
    scene_matrix: NDArray[np.float32] | None = None  # положение из проекта, пока модель тянут мышью
    scene_support_matrix: NDArray[np.float32] | None = None
    scene_tips_only: bool = False


@dataclass
class _MarkerGroup:
    points: NDArray[np.float32]
    color_rgba: tuple[float, float, float, float]
    size_px: float


@dataclass
class _GhostMesh:
    verts_colors: NDArray[np.float32]  # (3*F, 7) [x,y,z, r,g,b,a]
    color_rgba: tuple[float, float, float, float]


@dataclass
class _RingGroup:
    lines: NDArray[np.float32]  # (N, 7) [x,y,z, r,g,b,a]
    color_rgba: tuple[float, float, float, float]


def _support_signature(graph: SupportGraph | None, foot_d: float) -> tuple[Any, ...]:
    if graph is None or graph.is_empty():
        return (0, 0)
    return (
        foot_d,
        astuple(graph.raft),
        len(graph.nodes),
        len(graph.edges),
        tuple((n.id, n.pos, str(n.kind)) for n in graph.nodes),
        tuple((e.id, e.a, e.b, e.d_start, e.d_end) for e in graph.edges),
    )


def _normal_matrix(model_mat: NDArray[np.float32]) -> tuple[NDArray[np.float32], float]:
    """Compute `(transpose(inverse(M[:3,:3])), det(M[:3,:3]))` for lighting & winding."""
    m3 = model_mat[:3, :3].astype(np.float64)
    det = float(np.linalg.det(m3))
    if abs(det) < 1e-10:
        return np.eye(3, dtype=np.float32), 1.0
    nmat = np.linalg.inv(m3).T.astype(np.float32)
    return nmat, det


def _world_bbox_of_node(node: _NodeRenderState) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    lo = node.mesh_data.bounds_min
    hi = node.mesh_data.bounds_max
    corners = np.array(
        [[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
        dtype=np.float64,
    )
    w_pts = (corners @ node.model_matrix.astype(np.float64).T)[:, :3]
    return w_pts.min(axis=0), w_pts.max(axis=0)


# ---------------------------------------------------------------------------
# GPUViewport Widget
# ---------------------------------------------------------------------------


def slice_quad(
    crop: tuple[int, int, int, int],
    pixel_mm: tuple[float, float],
    res_xy: tuple[int, int],
    z_mm: float,
) -> NDArray[np.float32]:
    """Два треугольника `x, y, z, u, v` под картинку слоя, как её кладёт нарезка: середина картинки —
    середина стола, верхняя строка — дальний край (+Y)."""
    cx, cy, cw, ch = crop
    x0 = (cx - res_xy[0] / 2) * pixel_mm[0]
    x1 = x0 + cw * pixel_mm[0]
    top = (res_xy[1] / 2 - cy) * pixel_mm[1]
    low = top - ch * pixel_mm[1]
    a, b, c, d = (x0, top, z_mm, 0, 0), (x1, top, z_mm, 1, 0), (x1, low, z_mm, 1, 1), (x0, low, z_mm, 0, 1)
    return np.array([a, b, c, a, c, d], dtype=np.float32)


class GPUViewport(QOpenGLWidget):
    """Hardware-accelerated OpenGL 3.3 Core 3D viewport implementing `ViewportController`."""

    files_dropped = Signal(list)  # list[str] local paths (.stl/.obj/.3mf/.rproj)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        jobs: JobManager | None = None,
        foot_d: Callable[[], float] = lambda: 2.5,
    ) -> None:
        """`foot_d` — толщина ножек опор из профиля, от неё зависит рафт; `jobs` — где его строить (`None` — сразу)."""
        super().__init__(parent)
        self._jobs, self._foot_d = jobs, foot_d

        # Request clean OpenGL 3.3 Core profile with 4x MSAA + 24-bit depth
        fmt = QSurfaceFormat()
        fmt.setVersion(3, 3)
        fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
        fmt.setDepthBufferSize(24)
        fmt.setStencilBufferSize(8)
        fmt.setSamples(4)
        self.setFormat(fmt)

        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAcceptDrops(True)

        self._signals = ViewportSignals(self)
        self._camera = OrbitCamera()
        self._shaders = ShaderLibrary()
        self._mesh_cache = MeshGPUCache()
        self._gizmo = GizmoController()
        self._gizmo_renderer = GizmoRenderer()
        self._hud = ViewportHUD()

        # Scene & display state
        self._bed_size: tuple[float, float, float] = (143.0, 89.0, 165.0)
        self._grid_step_mm: float = 10.0
        self._view_mode: ViewMode = ViewMode.SOLID
        self._model_opacity: float = 1.0
        self._supports_visible: bool = True
        self._clip_z: float | None = None
        self._overhang_angle_deg: float = 45.0
        self._colliding_ids: set[str] = set()
        self._nodes: dict[str, _NodeRenderState] = {}
        self._node_order: list[str] = []

        # Dynamic overlays
        self._markers: dict[str, _MarkerGroup] = {}
        self._ghosts: dict[str, _GhostMesh] = {}
        self._rings: dict[str, _RingGroup] = {}
        self._slice_z: float | None = None
        self._slice_mask_u8: NDArray[np.uint8] | None = None
        self._slice_crop: tuple[int, int, int, int] | None = None
        self._slice_pixel_mm: tuple[float, float] | None = None
        self._slice_res_xy: tuple[int, int] | None = None
        self._slice_dirty: bool = False

        # GL resources (created lazily in initializeGL / paintGL)
        self._gl_ready: bool = False
        self._empty_vao: int = 0
        self._bed_vao: int = 0
        self._bed_vbo: int = 0
        self._bed_dirty: bool = True
        self._box_vao: int = 0
        self._box_vbo: int = 0
        self._box_vert_count: int = 0
        self._dyn_vao: int = 0
        self._dyn_vbo: int = 0
        self._slice_vao: int = 0
        self._slice_vbo: int = 0
        self._slice_tex: int = 0
        self._pending_delete_vaos: list[int] = []
        self._pending_delete_vbos: list[int] = []

        # Mouse / navigation state
        self._nav_mode: str = ""  # "", "orbit", "pan", "gizmo", "marquee", "tool_drag"
        self._last_mouse: QPointF = QPointF()
        self._press_mouse: QPointF = QPointF()
        self._press_pick: PickResult | None = None
        self._orbit_pivot: NDArray[np.float64] | None = None
        self._pan_depth: float | None = None
        self._drag_moved: bool = False
        self._last_frame_time: float = time.perf_counter()

        # Frame default build volume nicely
        self.set_bed(self._bed_size, self._grid_step_mm)
        self.fit_view()

    # ------------------------------------------------------------------
    # ViewportController Interface Implementation
    # ------------------------------------------------------------------

    @property
    def signals(self) -> ViewportSignals:
        return self._signals

    @property
    def camera(self) -> OrbitCamera:
        return self._camera

    def widget(self) -> GPUViewport:
        return self

    def set_bed(self, size_xyz: tuple[float, float, float], grid_step_mm: float = 10.0) -> None:
        self._bed_size = (
            max(10.0, float(size_xyz[0])),
            max(10.0, float(size_xyz[1])),
            max(10.0, float(size_xyz[2])),
        )
        self._grid_step_mm = max(1.0, float(grid_step_mm))
        self._bed_dirty = True
        self.request_render()

    def sync_plate(self, plate: Any) -> None:
        """Synchronize scene nodes from a `BuildPlate` without rebuilding unchanged mesh VBOs."""
        if plate is None:
            nodes_iter = []
            selected_ids: set[str] = set()
        else:
            nodes_iter = list(getattr(plate, "nodes", []))
            selected_ids = {str(i) for i in getattr(plate, "selected_ids", ())}
            if hasattr(plate, "colliding_ids"):
                self._colliding_ids = {str(i) for i in getattr(plate, "colliding_ids", ())}

        old_nodes = self._nodes
        new_nodes: dict[str, _NodeRenderState] = {}
        new_order: list[str] = []
        active_mesh_keys: set[str] = set()
        active_node_ids: set[str] = set()

        for raw in nodes_iter:
            node_id = str(getattr(raw, "node_id", getattr(raw, "id", id(raw))))
            src_mesh = getattr(raw, "source_mesh", getattr(raw, "source", None))
            if src_mesh is None:
                continue

            mesh_key = str(getattr(raw, "mesh_sha256", "") or f"mem_{id(src_mesh)}")
            entry = self._mesh_cache.get_or_register(mesh_key, src_mesh)
            active_mesh_keys.add(mesh_key)
            active_node_ids.add(node_id)

            tr = getattr(raw, "transform", None)
            if not isinstance(tr, Transform):
                tr = Transform()
            else:
                tr = replace(tr)

            # Compute or fetch 4x4 world matrix (uniform-only update!)
            world_fn = getattr(raw, "world_matrix", None)
            if callable(world_fn):
                mat = np.asarray(world_fn(), dtype=np.float32).reshape(4, 4)
            else:
                mat = transform_to_matrix(tr, entry.bounds_min, entry.bounds_max)

            raw_op = float(getattr(raw, "opacity", 1.0))
            if raw_op > 1.0:
                raw_op = raw_op / 100.0
            raw_op = float(np.clip(raw_op, 0.0, 1.0))

            raw_col = getattr(raw, "color_rgba", None)
            if raw_col is not None and len(raw_col) >= 3:
                col_rgba = (
                    float(raw_col[0]),
                    float(raw_col[1]),
                    float(raw_col[2]),
                    float(raw_col[3]) if len(raw_col) > 3 else 1.0,
                )
            else:
                col_rgba = (0.357, 0.553, 0.745, 1.0)

            supports = getattr(raw, "supports", None)
            if not isinstance(supports, SupportGraph):
                supports = None

            # Preserve existing support GPU state if SupportGraph didn't change
            prev = old_nodes.get(node_id)
            sup_gpu = prev.support_gpu if prev is not None else _SupportGPUState()
            sig = _support_signature(supports, float(self._foot_d()))
            if sig != sup_gpu.signature:
                full_buf, tips_buf = build_support_buffers(supports)
                sup_gpu.signature = sig
                sup_gpu.full_data = full_buf
                sup_gpu.tips_data = tips_buf
                sup_gpu.pick_data = support_pick_data(supports)
                sup_gpu.dirty = True
                self._sync_raft(node_id, supports, sup_gpu)

            delta_fn = getattr(raw, "supports_delta", None)
            delta = delta_fn() if callable(delta_fn) else None
            sup_mat = np.eye(4, dtype=np.float32) if delta is None else np.asarray(delta, dtype=np.float32)
            tips_only = delta is not None and not raw.only_holes_changed()

            new_nodes[node_id] = _NodeRenderState(
                node_id=node_id,
                mesh_key=mesh_key,
                mesh_data=entry,
                transform=tr,
                model_matrix=mat,
                visible=bool(getattr(raw, "visible", True)),
                selected=(node_id in selected_ids),
                locked=bool(getattr(raw, "locked", False)),
                opacity=raw_op,
                color_rgba=col_rgba,
                supports=supports,
                support_gpu=sup_gpu,
                support_matrix=sup_mat,
                support_tips_only=tips_only,
                scene_matrix=mat,
                scene_support_matrix=sup_mat,
                scene_tips_only=tips_only,
            )
            new_order.append(node_id)

        # Queue GL deletion for supports of removed nodes
        for old_id, old_st in old_nodes.items():
            if old_id not in new_nodes:
                self._queue_support_delete(old_st.support_gpu)

        self._nodes = new_nodes
        self._node_order = new_order

        # Evict unused meshes from GPU cache (zero VRAM leaks)
        self._mesh_cache.evict_unused(active_mesh_keys, active_node_ids)

        self._sync_gizmo_from_selection()
        self.request_render()

    def _sync_raft(self, node_id: str, graph: SupportGraph | None, gpu: _SupportGPUState) -> None:
        """Показать рафт, каким он пойдёт в печать.

        Строит его та же функция, что и при нарезке: сплошной готов сразу, «сетка» на весь стол — через несколько
        секунд. Поэтому это делается в фоне, а пока новый рафт не готов, виден прежний.
        """
        feet = raft_feet(graph) if graph is not None and graph.raft.enabled else []
        key = (feet, replace(graph.raft), float(self._foot_d())) if feet else None
        if key == gpu.raft_key:
            return
        gpu.raft_key = key

        def show(data: NDArray[np.float32]) -> None:
            if gpu.raft_key is key:  # иначе, пока строили, рафт снова изменили
                gpu.raft_data, gpu.dirty = data, True
                self.request_render()

        if key is None:
            show(np.zeros((0, 7), dtype=np.float32))
        elif self._jobs is None:
            show(build_raft_buffer(*key))
        else:
            self._jobs.submit(
                JobLane.INTERACTIVE, lambda _progress, stop: build_raft_buffer(*key, stop), label="Рафт",
                coalesce_key=f"raft_{node_id}", on_finished=show,
                on_error=lambda _exc: show(np.zeros((0, 7), dtype=np.float32)),
            )

    def set_view_mode(self, mode: ViewMode) -> None:
        self._view_mode = ViewMode(mode)
        self.request_render()

    def set_model_opacity(self, opacity: float) -> None:
        val = float(opacity)
        if val > 1.0:
            val = val / 100.0
        self._model_opacity = float(np.clip(val, 0.0, 1.0))
        self.request_render()

    def set_supports_visible(self, visible: bool) -> None:
        self._supports_visible = bool(visible)
        self.request_render()

    def set_ortho(self, ortho: bool) -> None:
        self._camera.set_ortho(bool(ortho))
        self._signals.camera_changed.emit()
        self.request_render()

    def set_camera_preset(self, preset: CameraPreset) -> None:
        self._camera.set_preset(CameraPreset(preset))
        self._signals.camera_changed.emit()
        self.request_render()

    def fit_view(self, node_ids: list[str] | None = None) -> None:
        targets: list[_NodeRenderState] = []
        if node_ids:
            targets = [self._nodes[nid] for nid in node_ids if nid in self._nodes and self._nodes[nid].visible]
        else:
            sel = [n for n in self._nodes.values() if n.selected and n.visible]
            targets = sel if sel else [n for n in self._nodes.values() if n.visible]

        if targets:
            mins = []
            maxs = []
            for n in targets:
                lo, hi = _world_bbox_of_node(n)
                mins.append(lo)
                maxs.append(hi)
            bmin = np.min(np.vstack(mins), axis=0)
            bmax = np.max(np.vstack(maxs), axis=0)
        else:
            bx, by, bz = self._bed_size
            bmin = np.array([-bx * 0.5, -by * 0.5, 0.0], dtype=np.float64)
            bmax = np.array([bx * 0.5, by * 0.5, min(bz, 80.0)], dtype=np.float64)

        self._camera.fit_bounds(bmin, bmax, margin=1.28)
        self._signals.camera_changed.emit()
        self.request_render()

    def set_gizmo_mode(self, mode: GizmoMode) -> None:
        self._gizmo.set_mode(GizmoMode(mode))
        self._sync_gizmo_from_selection()
        self.request_render()

    def set_selected_supports(self, node_id: str, sub_ids: Iterable[str]) -> None:
        """Узлы выбранных опор этой модели: в «Правке» их кубики белые."""
        self._gizmo.selected_supports = {(node_id, i) for i in sub_ids}
        self.request_render()

    def set_clip_z(self, z_mm: float | None) -> None:
        self._clip_z = None if z_mm is None else float(z_mm)
        self.request_render()

    def set_slice_overlay(
        self,
        z_mm: float | None,
        mask_u8: NDArray[np.uint8] | None = None,
        crop: tuple[int, int, int, int] | None = None,
        pixel_mm: tuple[float, float] | None = None,
        res_xy: tuple[int, int] | None = None,
    ) -> None:
        self._slice_z = None if z_mm is None else float(z_mm)
        self._slice_mask_u8 = None if mask_u8 is None else np.ascontiguousarray(mask_u8, dtype=np.uint8)
        self._slice_crop = crop
        self._slice_pixel_mm = pixel_mm
        self._slice_res_xy = res_xy
        self._slice_dirty = True
        self.request_render()

    def set_overhang_overlay(
        self,
        node_id: str,
        face_mask: NDArray[np.bool_] | None,
    ) -> None:
        st = self._nodes.get(node_id)
        if st is None:
            return
        self._mesh_cache.set_overhang_override(node_id, st.mesh_key, face_mask)
        self.request_render()

    def set_markers(
        self,
        group: str,
        points_xyz: list[tuple[float, float, float]],
        color_rgba: tuple[float, float, float, float] = (1.0, 0.18, 0.39, 1.0),
        size_px: float = 8.0,
    ) -> None:
        if not points_xyz:
            self._markers.pop(group, None)
        else:
            pts = np.ascontiguousarray(points_xyz, dtype=np.float32).reshape(-1, 3)
            self._markers[group] = _MarkerGroup(
                points=pts,
                color_rgba=(float(color_rgba[0]), float(color_rgba[1]), float(color_rgba[2]), float(color_rgba[3])),
                size_px=float(max(2.0, size_px)),
            )
        self.request_render()

    def set_ghost_mesh(
        self,
        key: str,
        verts: NDArray[np.float32] | None,
        faces: NDArray[np.uint32] | None,
        color_rgba: tuple[float, float, float, float] = (0.13, 0.78, 0.91, 0.35),
    ) -> None:
        if verts is None or faces is None or len(verts) == 0 or len(faces) == 0:
            self._ghosts.pop(key, None)
        else:
            v = np.asarray(verts, dtype=np.float32).reshape(-1, 3)
            f = np.asarray(faces, dtype=np.int32).reshape(-1, 3)
            tri_v = v[f].reshape(-1, 3)
            col = np.broadcast_to(np.array(color_rgba, dtype=np.float32), (len(tri_v), 4))
            packed = np.ascontiguousarray(np.hstack((tri_v, col)), dtype=np.float32)
            self._ghosts[key] = _GhostMesh(verts_colors=packed, color_rgba=color_rgba)
        self.request_render()

    def set_rings(
        self,
        key: str,
        centers_xyz: list[tuple[float, float, float]],
        radii_mm: list[float],
        color_rgba: tuple[float, float, float, float] = (0.96, 0.62, 0.04, 0.9),
    ) -> None:
        if not centers_xyz or not radii_mm:
            self._rings.pop(key, None)
        else:
            segs = 36
            ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
            ca, sa = np.cos(ang), np.sin(ang)
            col = np.array(color_rgba, dtype=np.float32)
            chunks: list[NDArray[np.float32]] = []
            for ctr, rad in zip(centers_xyz, radii_mm):
                cx, cy, cz = float(ctr[0]), float(ctr[1]), float(ctr[2])
                r = max(0.1, float(rad))
                pts = np.empty((segs, 3), dtype=np.float32)
                pts[:, 0] = cx + ca * r
                pts[:, 1] = cy + sa * r
                pts[:, 2] = cz
                lines = np.empty((segs * 2, 7), dtype=np.float32)
                for i in range(segs):
                    j = (i + 1) % segs
                    lines[i * 2, :3] = pts[i]
                    lines[i * 2 + 1, :3] = pts[j]
                lines[:, 3:] = col
                chunks.append(lines)
            packed = np.ascontiguousarray(np.concatenate(chunks, axis=0), dtype=np.float32) if chunks else np.zeros((0, 7), dtype=np.float32)
            self._rings[key] = _RingGroup(lines=packed, color_rgba=color_rgba)
        self.request_render()

    def set_marquee(self, rect_xywh: tuple[int, int, int, int] | None) -> None:
        self._hud.marquee_rect = rect_xywh
        self.request_render()

    def pick_surface(self, screen_x: float, screen_y: float, *, supports: bool = True) -> PickResult:
        """Ray-pick gizmos, models, supports, or the build plate at viewport pixel coords.

        `supports=False` — смотреть сквозь опоры и их кубики в «Правке»."""
        # 1. Check active gizmo handles first
        editing = self._gizmo.mode == GizmoMode.SUPPORT_EDIT
        cube = self._gizmo.support_handle_at(screen_x, screen_y, self._camera) if editing and supports else None
        if cube is not None:
            sh = self._gizmo.support_handles[cube]
            return PickResult(
                hit=True,
                kind=PickKind.SUPPORT_NODE,
                node_id=sh.node_id,
                sub_id=sh.sub_id,
                pos_xyz=(float(sh.pos[0]), float(sh.pos[1]), float(sh.pos[2])),
                normal_xyz=(float(sh.normal[0]), float(sh.normal[1]), float(sh.normal[2])),
                distance=float(np.linalg.norm(sh.pos - self._camera.eye())),
                screen_xy=(float(screen_x), float(screen_y)),
            )
        g_handle = None if editing else self._gizmo.hit_test(screen_x, screen_y, self._camera)
        if g_handle is not None:
            return PickResult(
                hit=True,
                kind=PickKind.GIZMO,
                sub_id=g_handle,
                pos_xyz=(float(self._gizmo.origin[0]), float(self._gizmo.origin[1]), float(self._gizmo.origin[2])),
                screen_xy=(float(screen_x), float(screen_y)),
            )

        ray_o, ray_d = self._camera.screen_to_ray(screen_x, screen_y)
        best = PickResult(hit=False, kind=PickKind.NONE, screen_xy=(float(screen_x), float(screen_y)))
        best_dist = float("inf")

        # 2. Raycast all visible models (vectorized CPU Möller–Trumbore)
        for nid in self._node_order:
            st = self._nodes[nid]
            if not st.visible:
                continue
            hit = raycast_mesh(st.mesh_data, st.model_matrix, ray_o, ray_d, clip_z=self._clip_z)
            if hit is not None and hit.distance < best_dist:
                best_dist = hit.distance
                best = PickResult(
                    hit=True,
                    kind=PickKind.MODEL,
                    node_id=nid,
                    face_index=hit.face_index,
                    pos_xyz=(float(hit.pos_world[0]), float(hit.pos_world[1]), float(hit.pos_world[2])),
                    normal_xyz=(float(hit.normal_world[0]), float(hit.normal_world[1]), float(hit.normal_world[2])),
                    distance=hit.distance,
                    screen_xy=(float(screen_x), float(screen_y)),
                )

        # 3. Raycast supports (switches to contact-tips-only when camera is under bed!)
        if self._supports_visible and supports:
            tips_only = self._camera.is_under_bed()
            for nid in self._node_order:
                st = self._nodes[nid]
                if not st.visible or st.supports is None or st.support_tips_only:
                    continue  # опоры перестраиваются: брать и удалять пока нечего
                found = pick_support_graph(st.support_gpu.pick_data, ray_o, ray_d, tips_only=tips_only)
                if found is not None:
                    kind, sub_id, dist, pos_w, nrm_w = found
                    if dist < best_dist:
                        best_dist = dist
                        best = PickResult(
                            hit=True,
                            kind=kind,
                            node_id=nid,
                            sub_id=sub_id,
                            pos_xyz=(float(pos_w[0]), float(pos_w[1]), float(pos_w[2])),
                            normal_xyz=(float(nrm_w[0]), float(nrm_w[1]), float(nrm_w[2])),
                            distance=dist,
                            screen_xy=(float(screen_x), float(screen_y)),
                        )

        if best.hit:
            return best

        # 4. Fallback: intersect build plate Z = 0 within bed bounds
        bed_pt = self._camera.ray_plane_z(screen_x, screen_y, z=0.0)
        if bed_pt is not None:
            hx, hy = self._bed_size[0] * 0.5, self._bed_size[1] * 0.5
            if abs(float(bed_pt[0])) <= hx and abs(float(bed_pt[1])) <= hy:
                dist = float(np.linalg.norm(bed_pt - ray_o))
                return PickResult(
                    hit=True,
                    kind=PickKind.BED,
                    pos_xyz=(float(bed_pt[0]), float(bed_pt[1]), 0.0),
                    normal_xyz=(0.0, 0.0, 1.0),
                    distance=dist,
                    screen_xy=(float(screen_x), float(screen_y)),
                )

        return best

    def _drag_pick(self, screen_x: float, screen_y: float) -> PickResult:
        """Куда мышь привела то, за что её взяли. Пятка опоры едет по столу, сама опора по модели, сквозь другие опоры."""
        held = self._press_pick
        if held is None or held.kind not in (PickKind.SUPPORT_NODE, PickKind.SUPPORT_EDGE):
            return self.pick_surface(screen_x, screen_y)
        st = self._nodes.get(held.node_id)
        nd = st.supports.node_map().get(held.sub_id) if st is not None and st.supports is not None else None
        if nd is None or nd.kind != SupportNodeKind.FOOT:
            return self.pick_surface(screen_x, screen_y, supports=False)
        at = self._camera.ray_plane_z(screen_x, screen_y, z=float(nd.pos[2]))
        if at is None:
            return PickResult(screen_xy=(float(screen_x), float(screen_y)))
        return PickResult(
            hit=True,
            kind=PickKind.BED,
            pos_xyz=(float(at[0]), float(at[1]), float(at[2])),
            screen_xy=(float(screen_x), float(screen_y)),
        )

    def request_render(self) -> None:
        self.update()

    # ------------------------------------------------------------------
    # Additional Public Helpers (Collisions, Measure, Overhangs, Thumbnails)
    # ------------------------------------------------------------------

    def set_colliding_nodes(self, node_ids: set[str] | list[str]) -> None:
        self._colliding_ids = {str(i) for i in node_ids}
        self.request_render()

    def set_overhang_angle(self, angle_deg: float) -> None:
        self._overhang_angle_deg = float(np.clip(angle_deg, 5.0, 89.0))
        self.request_render()

    def set_measure_callout(
        self,
        p1: tuple[float, float, float] | None,
        p2: tuple[float, float, float] | None = None,
        label: str = "",
    ) -> None:
        if p1 is None or p2 is None:
            self._hud.measure_callouts.clear()
        else:
            self._hud.measure_callouts = [
                MeasureCallout(
                    p1=np.asarray(p1, dtype=np.float64).reshape(3),
                    p2=np.asarray(p2, dtype=np.float64).reshape(3),
                    label=label,
                )
            ]
        self.request_render()

    def grab_preview_image(self, size: tuple[int, int] = (290, 290)) -> QImage:
        """Картинка всех видимых моделей для `.pwmb`/`.goo`/`.sl1s`/`.rproj`.

        Рисуется отдельно от окна: модель целиком, без среза, выделения, стола и надписей.
        """
        tw, th = max(16, int(size[0])), max(16, int(size[1]))
        img = self._render_thumbnail(tw, th)
        if img is not None:
            return img
        if self._gl_ready and self.width() > 0 and self.height() > 0 and self.context() is not None:
            try:
                img = self.grabFramebuffer()
                if not img.isNull():
                    return img.scaled(
                        tw,
                        th,
                        Qt.AspectRatioMode.KeepAspectRatio,
                        Qt.TransformationMode.SmoothTransformation,
                    )
            except Exception:
                pass

        # Clean fallback image when called headless / before GL context is realized
        fallback = QImage(tw, th, QImage.Format.Format_RGBA8888)
        fallback.fill(QColor("#16181D"))
        return fallback

    def adopt_mesh_data(self, entry: MeshGPUData) -> None:
        """Принять данные модели, подготовленные в фоновом потоке (см. `prepare_mesh_data`)."""
        self._mesh_cache.adopt(entry)

    def _render_thumbnail(self, tw: int, th: int) -> QImage | None:
        nodes = [n for n in self._nodes.values() if n.visible]
        if not (self._gl_ready and gl is not None and nodes and self.context() is not None):
            return None
        saved = (self._camera, self._clip_z, self._view_mode, self._model_opacity, self._colliding_ids)
        selected = [n for n in nodes if n.selected]
        self.makeCurrent()
        try:
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setAttachment(QOpenGLFramebufferObject.Attachment.CombinedDepthStencil)
            fmt.setSamples(4)
            fbo = QOpenGLFramebufferObject(tw, th, fmt)
            if not fbo.isValid():
                return None
            bounds = [_world_bbox_of_node(n) for n in nodes]
            self._camera = OrbitCamera(viewport_size=(tw, th), ortho=True)
            self._camera.fit_bounds(
                np.min([b[0] for b in bounds], axis=0), np.max([b[1] for b in bounds], axis=0), margin=1.06
            )
            self._clip_z, self._view_mode, self._model_opacity = None, ViewMode.SOLID, 1.0
            self._colliding_ids = set()
            for n in selected:
                n.selected = False

            fbo.bind()
            gl.glViewport(0, 0, tw, th)
            gl.glClearColor(0.094, 0.106, 0.133, 1.0)
            gl.glDepthMask(gl.GL_TRUE)
            gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
            gl.glEnable(gl.GL_DEPTH_TEST)
            view_mat, proj_mat = self._camera.view_matrix(), self._camera.projection_matrix()
            self._draw_models(view_mat, proj_mat)
            self._draw_supports(view_mat, proj_mat, tips_only=False)
            fbo.release()
            img = fbo.toImage()
            return None if img.isNull() else img.convertToFormat(QImage.Format.Format_RGB888)
        except Exception:
            return None
        finally:
            self._camera, self._clip_z, self._view_mode, self._model_opacity, self._colliding_ids = saved
            for n in selected:
                n.selected = True
            gl.glUseProgram(0)
            gl.glDisable(gl.GL_DEPTH_TEST)
            self.doneCurrent()
            self.request_render()

    # ------------------------------------------------------------------
    # Gizmo / Selection Sync
    # ------------------------------------------------------------------

    def _sync_gizmo_from_selection(self) -> None:
        sel_nodes = [n for n in self._nodes.values() if n.selected and n.visible and not n.locked]
        if sel_nodes:
            centers = []
            for n in sel_nodes:
                lo, hi = _world_bbox_of_node(n)
                centers.append(0.5 * (lo + hi))
            origin = np.mean(np.vstack(centers), axis=0)
            self._gizmo.set_origin(origin, visible=True)
        else:
            self._gizmo.set_origin(np.zeros(3), visible=False)

        # Populate support edit handles when in SUPPORT_EDIT mode
        handles: list[SupportHandleInfo] = []
        if self._gizmo.mode == GizmoMode.SUPPORT_EDIT:
            for nid in self._node_order:
                st = self._nodes[nid]
                if not st.visible or st.supports is None or st.support_tips_only:
                    continue  # опоры перестраиваются: брать пока нечего
                if sel_nodes and not st.selected:
                    continue
                posts = {i for e in st.supports.edges if e.kind != SupportEdgeKind.BRACE for i in (e.a, e.b)}
                for sn in st.supports.nodes:
                    if sn.id not in posts:
                        continue  # концы распорок не двигают
                    k = str(sn.kind.value if isinstance(sn.kind, SupportNodeKind) else sn.kind)
                    handles.append(
                        SupportHandleInfo(
                            node_id=nid,
                            sub_id=sn.id,
                            kind=k,
                            pos=np.asarray(sn.pos, dtype=np.float64),
                            normal=np.asarray(sn.normal, dtype=np.float64),
                        )
                    )
        self._gizmo.set_support_handles(handles)

    def _apply_preview_transforms(self, transforms: dict[str, Transform]) -> None:
        """Update ONLY 4x4 GPU model matrices during interactive gizmo drag (zero VBO rebuild)."""
        for nid, tr in transforms.items():
            st = self._nodes.get(nid)
            if st is None:
                continue
            st.transform = replace(tr)
            mesh = st.mesh_data
            st.model_matrix = transform_to_matrix(tr, mesh.bounds_min, mesh.bounds_max, mesh.verts)
            if st.supports is not None and st.scene_matrix is not None:
                delta = st.model_matrix.astype(np.float64) @ np.linalg.inv(st.scene_matrix.astype(np.float64))
                st.support_matrix = (delta @ st.scene_support_matrix).astype(np.float32)
                st.support_tips_only = st.scene_tips_only or not keeps_supports(delta)

    # ------------------------------------------------------------------
    # OpenGL 3.3 Core Lifecycle
    # ------------------------------------------------------------------

    def initializeGL(self) -> None:
        self._gl_ready = False
        if gl is None:
            self._hud.backend_label = "No PyOpenGL"
            return

        try:
            self._shaders.compile_all()
            self._empty_vao = int(gl.glGenVertexArrays(1))
            self._init_bed_gl()
            self._init_dynamic_gl()
            self._init_slice_gl()
            self._bed_dirty = True

            ver = gl.glGetString(gl.GL_VERSION)
            ren = gl.glGetString(gl.GL_RENDERER)
            ver_s = ver.decode("utf-8", errors="replace").split(" ")[0] if isinstance(ver, bytes) else str(ver or "3.3")
            ren_s = ren.decode("utf-8", errors="replace") if isinstance(ren, bytes) else str(ren or "GPU")
            if len(ren_s) > 22:
                ren_s = ren_s[:22].rstrip() + "…"
            self._hud.backend_label = f"GL {ver_s} · {ren_s}"
            self._gl_ready = True
        except (ShaderCompileError, Exception) as exc:
            self._hud.backend_label = f"GL Fallback ({type(exc).__name__})"
            self._gl_ready = False

        ctx = self.context()
        if ctx is not None:
            try:
                ctx.aboutToBeDestroyed.connect(self._cleanup_gl)
            except Exception:
                pass

    def resizeGL(self, w: int, h: int) -> None:
        self._camera.set_viewport_size(max(1, w), max(1, h))
        if gl is not None and self._gl_ready:
            dpr = float(self.devicePixelRatioF())
            gl.glViewport(0, 0, max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))

    def _count_frame(self, now: float) -> None:
        """Скорость показа для подписи внизу. Кадр после паузы не считается: окно рисует, только когда есть что менять."""
        dt = max(1e-4, now - self._last_frame_time)
        self._last_frame_time = now
        if dt < 0.5:
            inst_fps = min(240.0, 1.0 / dt)
            self._hud.fps = inst_fps if self._hud.fps <= 0.1 else (self._hud.fps * 0.85 + inst_fps * 0.15)

    def paintGL(self) -> None:
        self._count_frame(time.perf_counter())

        w, h = max(1, self.width()), max(1, self.height())
        self._camera.set_viewport_size(w, h)

        if self._gl_ready and gl is not None:
            try:
                dpr = float(self.devicePixelRatioF())
                gl.glViewport(0, 0, max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
                self._flush_pending_deletes()
                self._mesh_cache.flush_pending_deletes()
                if self._bed_dirty:
                    self._upload_bed_geometry()

                view_mat = self._camera.view_matrix()
                proj_mat = self._camera.projection_matrix()

                gl.glClearColor(0.071, 0.078, 0.102, 1.0)
                gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)

                # 1. Background gradient
                self._draw_background()

                # 2. Build volume wireframe box
                gl.glEnable(gl.GL_DEPTH_TEST)
                gl.glDepthMask(gl.GL_TRUE)
                gl.glEnable(gl.GL_BLEND)
                gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
                self._draw_build_box(view_mat, proj_mat)

                # 3. Build plate (opaque when above bed, auto-faded when camera is under bed)
                under_bed = self._camera.is_under_bed()
                if not under_bed:
                    self._draw_bed(view_mat, proj_mat)

                # 4. Models & Supports
                self._draw_models(view_mat, proj_mat)
                if self._supports_visible:
                    self._draw_supports(view_mat, proj_mat, tips_only=under_bed)

                # If under bed, draw translucent bed AFTER models/tips so tips remain crisp
                if under_bed:
                    gl.glDepthMask(gl.GL_FALSE)
                    self._draw_bed(view_mat, proj_mat)
                    gl.glDepthMask(gl.GL_TRUE)

                # 5. Slice texture quad, ghost previews, spacing rings, island/suction markers
                self._draw_slice_overlay(view_mat, proj_mat)
                self._draw_ghosts(view_mat, proj_mat)
                self._draw_rings(view_mat, proj_mat)
                self._draw_markers(view_mat, proj_mat)

                # 6. 3D Gizmos on top (depth cleared)
                if self._shaders.unlit is not None:
                    self._gizmo_renderer.render(self._gizmo, self._camera, self._shaders.unlit, view_mat, proj_mat)
            except Exception as exc:
                self._hud.backend_label = f"GL Error ({type(exc).__name__})"
            finally:
                # Reset GL state cleanly before QPainter HUD pass
                try:
                    gl.glUseProgram(0)
                    gl.glBindVertexArray(0)
                    gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
                    gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, 0)
                    gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
                    gl.glDisable(gl.GL_DEPTH_TEST)
                    gl.glDisable(gl.GL_CULL_FACE)
                    gl.glDisable(gl.GL_PROGRAM_POINT_SIZE)
                    gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
                except Exception:
                    pass

        # 7. 2D QPainter HUD Overlay
        painter = QPainter(self)
        if not self._gl_ready:
            painter.fillRect(0, 0, w, h, QColor("#16181D"))
        self._hud.paint(
            painter,
            w,
            h,
            self._camera,
            gizmo_delta_label=self._gizmo.delta_label if self._gizmo.is_dragging else "",
            gizmo_origin_world=self._gizmo.origin if self._gizmo.is_dragging else None,
        )
        painter.end()

    # ------------------------------------------------------------------
    # Internal GL Helpers
    # ------------------------------------------------------------------

    def _init_bed_gl(self) -> None:
        self._bed_vao = int(gl.glGenVertexArrays(1))
        self._bed_vbo = int(gl.glGenBuffers(1))
        gl.glBindVertexArray(self._bed_vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._bed_vbo)
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, 12, ctypes.c_void_p(0))
        gl.glBindVertexArray(0)

        self._box_vao = int(gl.glGenVertexArrays(1))
        self._box_vbo = int(gl.glGenBuffers(1))
        gl.glBindVertexArray(self._box_vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._box_vbo)
        stride = 7 * 4
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 4, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(12))
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def _init_dynamic_gl(self) -> None:
        self._dyn_vao = int(gl.glGenVertexArrays(1))
        self._dyn_vbo = int(gl.glGenBuffers(1))
        gl.glBindVertexArray(self._dyn_vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._dyn_vbo)
        stride = 7 * 4
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 4, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(12))
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def _init_slice_gl(self) -> None:
        self._slice_vao = int(gl.glGenVertexArrays(1))
        self._slice_vbo = int(gl.glGenBuffers(1))
        self._slice_tex = int(gl.glGenTextures(1))
        gl.glBindVertexArray(self._slice_vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._slice_vbo)
        stride = 5 * 4
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 2, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(12))
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def _upload_bed_geometry(self) -> None:
        bx, by, bz = self._bed_size
        hx, hy = bx * 0.5, by * 0.5

        quad = np.array(
            [
                [-hx, -hy, 0.0],
                [hx, -hy, 0.0],
                [hx, hy, 0.0],
                [-hx, -hy, 0.0],
                [hx, hy, 0.0],
                [-hx, hy, 0.0],
            ],
            dtype=np.float32,
        )
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._bed_vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, quad.nbytes, quad, gl.GL_STATIC_DRAW)

        # Build volume wireframe box (8 vertical/top edges + axis ticks along X/Y front edge)
        c_box = (0.24, 0.28, 0.36, 0.65)
        c_x = (0.85, 0.30, 0.30, 0.85)
        c_y = (0.24, 0.78, 0.45, 0.85)
        c_z = (0.26, 0.54, 0.94, 0.85)
        edges: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float, float]]] = [
            # Vertical pillars
            ((-hx, -hy, 0.0), (-hx, -hy, bz), c_z),
            ((hx, -hy, 0.0), (hx, -hy, bz), c_box),
            ((hx, hy, 0.0), (hx, hy, bz), c_box),
            ((-hx, hy, 0.0), (-hx, hy, bz), c_box),
            # Top frame
            ((-hx, -hy, bz), (hx, -hy, bz), c_box),
            ((hx, -hy, bz), (hx, hy, bz), c_box),
            ((hx, hy, bz), (-hx, hy, bz), c_box),
            ((-hx, hy, bz), (-hx, -hy, bz), c_box),
            # Corner origin axes (18 mm indicator)
            ((-hx, -hy, 0.05), (-hx + min(20.0, bx * 0.2), -hy, 0.05), c_x),
            ((-hx, -hy, 0.05), (-hx, -hy + min(20.0, by * 0.2), 0.05), c_y),
        ]
        # Subtle 10mm tick marks along front X edge and left Y edge
        step = max(5.0, self._grid_step_mm)
        c_tick = (0.38, 0.44, 0.56, 0.75)
        x_t = -hx
        while x_t <= hx + 1e-3:
            t_len = 2.8 if abs(round(x_t) % 50) < 1 else 1.4
            edges.append(((x_t, -hy, 0.02), (x_t, -hy - t_len, 0.02), c_tick))
            x_t += step
        y_t = -hy
        while y_t <= hy + 1e-3:
            t_len = 2.8 if abs(round(y_t) % 50) < 1 else 1.4
            edges.append(((-hx, y_t, 0.02), (-hx - t_len, y_t, 0.02), c_tick))
            y_t += step

        arr = np.empty((len(edges) * 2, 7), dtype=np.float32)
        for i, (p0, p1, col) in enumerate(edges):
            arr[i * 2, :3] = p0
            arr[i * 2, 3:] = col
            arr[i * 2 + 1, :3] = p1
            arr[i * 2 + 1, 3:] = col

        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._box_vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, arr.nbytes, arr, gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        self._box_vert_count = len(arr)
        self._bed_dirty = False

    def _draw_background(self) -> None:
        prog = self._shaders.bg
        if prog is None:
            return
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDepthMask(gl.GL_FALSE)
        prog.use()
        prog.set_vec3("u_top_color", 0.110, 0.125, 0.161)  # #1C2029
        prog.set_vec3("u_bot_color", 0.071, 0.078, 0.102)  # #12141A
        gl.glBindVertexArray(self._empty_vao)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 3)
        gl.glBindVertexArray(0)
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_bed(self, view_mat: NDArray[np.float32], proj_mat: NDArray[np.float32]) -> None:
        prog = self._shaders.bed
        if prog is None:
            return
        prog.use()
        prog.set_mat4("u_view", view_mat)
        prog.set_mat4("u_proj", proj_mat)
        prog.set_vec2("u_bed_size", self._bed_size[0], self._bed_size[1])
        prog.set_float("u_grid_step", self._grid_step_mm)
        prog.set_float("u_major_step", max(self._grid_step_mm * 5.0, 50.0))
        prog.set_float("u_alpha", self._camera.bed_fade_alpha())

        gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
        gl.glPolygonOffset(1.0, 1.0)
        gl.glBindVertexArray(self._bed_vao)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 6)
        gl.glBindVertexArray(0)
        gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)

    def _draw_build_box(self, view_mat: NDArray[np.float32], proj_mat: NDArray[np.float32]) -> None:
        prog = self._shaders.unlit
        if prog is None or self._box_vert_count == 0:
            return
        prog.use()
        prog.set_mat4("u_model", np.eye(4, dtype=np.float32))
        prog.set_mat4("u_view", view_mat)
        prog.set_mat4("u_proj", proj_mat)
        prog.set_vec4("u_tint", 1.0, 1.0, 1.0, self._camera.bed_fade_alpha())
        prog.set_int("u_use_vertex_color", 1)
        prog.set_int("u_point_circle", 0)
        prog.set_int("u_clip_enabled", 0)
        prog.set_float("u_point_size", 1.0)

        gl.glBindVertexArray(self._box_vao)
        gl.glDrawArrays(gl.GL_LINES, 0, self._box_vert_count)
        gl.glBindVertexArray(0)

    def _draw_models(self, view_mat: NDArray[np.float32], proj_mat: NDArray[np.float32]) -> None:
        prog = self._shaders.mesh
        if prog is None or not self._node_order:
            return

        cam_pos = self._camera.eye()
        mode_int = _VIEW_MODE_INT.get(self._view_mode, 0)
        translucent_mode = self._view_mode in (ViewMode.XRAY, ViewMode.CAVITY)

        prog.use()
        prog.set_mat4("u_view", view_mat)
        prog.set_mat4("u_proj", proj_mat)
        prog.set_vec3("u_cam_pos", float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        prog.set_int("u_view_mode", mode_int)
        prog.set_int("u_clip_enabled", 1 if self._clip_z is not None else 0)
        prog.set_float("u_clip_z", float(self._clip_z) if self._clip_z is not None else 1e6)
        prog.set_float("u_overhang_angle", self._overhang_angle_deg)

        # Draw opaque models first, then translucent models
        opaque_nodes: list[_NodeRenderState] = []
        alpha_nodes: list[_NodeRenderState] = []
        for nid in self._node_order:
            st = self._nodes[nid]
            if not st.visible or st.mesh_data.draw_count == 0:
                continue
            eff_alpha = st.opacity * self._model_opacity
            if translucent_mode or eff_alpha < 0.99:
                alpha_nodes.append(st)
            else:
                opaque_nodes.append(st)

        gl.glDisable(gl.GL_CULL_FACE)
        for is_alpha, group in ((False, opaque_nodes), (True, alpha_nodes)):
            if not group:
                continue
            if is_alpha:
                gl.glDepthMask(gl.GL_FALSE)
            else:
                gl.glDepthMask(gl.GL_TRUE)

            for st in group:
                nmat, det = _normal_matrix(st.model_matrix)
                # Keep gl_FrontFacing accurate even when model is mirrored (det < 0)
                gl.glFrontFace(gl.GL_CW if det < 0.0 else gl.GL_CCW)

                eff_alpha = st.opacity * self._model_opacity
                prog.set_mat4("u_model", st.model_matrix)
                prog.set_mat3("u_normal_mat", nmat)
                prog.set_vec4("u_base_color", *st.color_rgba)
                prog.set_float("u_opacity", eff_alpha)
                prog.set_int("u_selected", 1 if st.selected else 0)
                prog.set_int("u_colliding", 1 if st.node_id in self._colliding_ids else 0)
                prog.set_int("u_use_overhang_mask", 1 if self._mesh_cache.has_overhang_override(st.node_id) else 0)

                if self._view_mode == ViewMode.WIREFRAME:
                    # Subtle shaded core + crisp wireframe overlay
                    prog.set_int("u_is_wire_pass", 0)
                    prog.set_float("u_opacity", eff_alpha * 0.28)
                    gl.glEnable(gl.GL_POLYGON_OFFSET_FILL)
                    gl.glPolygonOffset(1.0, 1.0)
                    self._mesh_cache.bind_for_draw(st.mesh_data, st.node_id)
                    gl.glDisable(gl.GL_POLYGON_OFFSET_FILL)

                    gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_LINE)
                    prog.set_int("u_is_wire_pass", 1)
                    prog.set_float("u_opacity", eff_alpha)
                    self._mesh_cache.bind_for_draw(st.mesh_data, st.node_id)
                    gl.glPolygonMode(gl.GL_FRONT_AND_BACK, gl.GL_FILL)
                else:
                    prog.set_int("u_is_wire_pass", 0)
                    self._mesh_cache.bind_for_draw(st.mesh_data, st.node_id)

        gl.glFrontFace(gl.GL_CCW)
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_supports(
        self,
        view_mat: NDArray[np.float32],
        proj_mat: NDArray[np.float32],
        tips_only: bool,
    ) -> None:
        prog = self._shaders.mesh
        if prog is None:
            return
        cam_pos = self._camera.eye()

        prog.use()
        prog.set_mat4("u_view", view_mat)
        prog.set_mat4("u_proj", proj_mat)
        prog.set_vec3("u_cam_pos", float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]))
        prog.set_int("u_view_mode", 0)
        prog.set_int("u_selected", 0)
        prog.set_int("u_colliding", 0)
        prog.set_int("u_use_overhang_mask", 0)
        prog.set_int("u_is_wire_pass", 0)
        prog.set_int("u_clip_enabled", 1 if self._clip_z is not None else 0)
        prog.set_float("u_clip_z", float(self._clip_z) if self._clip_z is not None else 1e6)

        for nid in self._node_order:
            st = self._nodes[nid]
            if not st.visible or st.supports is None:
                continue
            sg = st.support_gpu
            if sg.dirty:
                self._upload_support_gpu(sg)
            only_tips = tips_only or st.support_tips_only
            parts = ((sg.tips_vao, sg.tips_data),) if only_tips else ((sg.full_vao, sg.full_data), (sg.raft_vao, sg.raft_data))

            prog.set_mat4("u_model", st.support_matrix)
            prog.set_mat3("u_normal_mat", _normal_matrix(st.support_matrix)[0])
            if only_tips:
                prog.set_vec4("u_base_color", 0.133, 0.784, 0.910, 1.0)  # bright cyan tips from under bed
            else:
                prog.set_vec4("u_base_color", 0.44, 0.52, 0.62, 1.0)     # cool slate pillars
            prog.set_float("u_opacity", 0.95)
            for vao, data in parts:
                if vao and len(data):
                    gl.glBindVertexArray(vao)
                    gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(data))
            gl.glBindVertexArray(0)

    def _upload_support_gpu(self, sg: _SupportGPUState) -> None:
        stride = 7 * 4
        for attr_vao, attr_vbo, arr in (
            ("full_vao", "full_vbo", sg.full_data),
            ("tips_vao", "tips_vbo", sg.tips_data),
            ("raft_vao", "raft_vbo", sg.raft_data),
        ):
            vao = getattr(sg, attr_vao)
            vbo = getattr(sg, attr_vbo)
            if len(arr) == 0:
                continue
            if not vao:
                vao = int(gl.glGenVertexArrays(1))
                vbo = int(gl.glGenBuffers(1))
                setattr(sg, attr_vao, vao)
                setattr(sg, attr_vbo, vbo)
            gl.glBindVertexArray(vao)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, arr.nbytes, arr, gl.GL_STATIC_DRAW)
            gl.glEnableVertexAttribArray(0)
            gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(0))
            gl.glEnableVertexAttribArray(1)
            gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(12))
            gl.glEnableVertexAttribArray(2)
            gl.glVertexAttribPointer(2, 1, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(24))
            gl.glBindVertexArray(0)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        sg.dirty = False

    def _queue_support_delete(self, sg: _SupportGPUState) -> None:
        for vao in (sg.full_vao, sg.tips_vao, sg.raft_vao):
            if vao:
                self._pending_delete_vaos.append(vao)
        for vbo in (sg.full_vbo, sg.tips_vbo, sg.raft_vbo):
            if vbo:
                self._pending_delete_vbos.append(vbo)
        sg.full_vao = sg.tips_vao = sg.raft_vao = sg.full_vbo = sg.tips_vbo = sg.raft_vbo = 0

    def _draw_slice_overlay(self, view_mat: NDArray[np.float32], proj_mat: NDArray[np.float32]) -> None:
        prog = self._shaders.slice
        if prog is None or self._slice_z is None or self._slice_mask_u8 is None:
            return
        if self._slice_mask_u8.size == 0:
            return

        if self._slice_dirty:
            self._upload_slice_texture()

        gl.glDepthMask(gl.GL_FALSE)
        prog.use()
        prog.set_mat4("u_view", view_mat)
        prog.set_mat4("u_proj", proj_mat)
        prog.set_int("u_mask_tex", 0)
        prog.set_vec3("u_lit_color", 0.133, 0.784, 0.910)
        prog.set_float("u_opacity", 0.85)

        gl.glActiveTexture(gl.GL_TEXTURE0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._slice_tex)
        gl.glBindVertexArray(self._slice_vao)
        gl.glDrawArrays(gl.GL_TRIANGLES, 0, 6)
        gl.glBindVertexArray(0)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)
        gl.glDepthMask(gl.GL_TRUE)

    def _upload_slice_texture(self) -> None:
        mask = self._slice_mask_u8
        if mask is None or mask.ndim != 2:
            self._slice_dirty = False
            return
        h, w = mask.shape
        gl.glBindTexture(gl.GL_TEXTURE_2D, self._slice_tex)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT, 1)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_NEAREST)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_S, gl.GL_CLAMP_TO_EDGE)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_WRAP_T, gl.GL_CLAMP_TO_EDGE)
        gl.glTexImage2D(gl.GL_TEXTURE_2D, 0, gl.GL_R8, w, h, 0, gl.GL_RED, gl.GL_UNSIGNED_BYTE, mask)
        gl.glBindTexture(gl.GL_TEXTURE_2D, 0)

        bx, by, _ = self._bed_size
        crop, pixel, res = self._slice_crop, self._slice_pixel_mm, self._slice_res_xy
        if crop is None or pixel is None:  # картинка на весь стол
            crop, pixel, res = (0, 0, w, h), (bx / w, by / h), (w, h)
        elif res is None:
            res = (round(bx / pixel[0]), round(by / pixel[1]))
        quad = slice_quad(crop, pixel, res, float(self._slice_z or 0.0) + 0.02)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._slice_vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, quad.nbytes, quad, gl.GL_DYNAMIC_DRAW)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        self._slice_dirty = False

    def _draw_ghosts(self, view_mat: NDArray[np.float32], proj_mat: NDArray[np.float32]) -> None:
        prog = self._shaders.unlit
        if prog is None or not self._ghosts:
            return
        gl.glDepthMask(gl.GL_FALSE)
        prog.use()
        prog.set_mat4("u_model", np.eye(4, dtype=np.float32))
        prog.set_mat4("u_view", view_mat)
        prog.set_mat4("u_proj", proj_mat)
        prog.set_vec4("u_tint", 1.0, 1.0, 1.0, 1.0)
        prog.set_int("u_use_vertex_color", 1)
        prog.set_int("u_point_circle", 0)
        prog.set_int("u_clip_enabled", 1 if self._clip_z is not None else 0)
        prog.set_float("u_clip_z", float(self._clip_z) if self._clip_z is not None else 1e6)

        gl.glBindVertexArray(self._dyn_vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._dyn_vbo)
        for ghost in self._ghosts.values():
            arr = ghost.verts_colors
            if len(arr) == 0:
                continue
            gl.glBufferData(gl.GL_ARRAY_BUFFER, arr.nbytes, arr, gl.GL_DYNAMIC_DRAW)
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, len(arr))
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        gl.glDepthMask(gl.GL_TRUE)

    def _draw_rings(self, view_mat: NDArray[np.float32], proj_mat: NDArray[np.float32]) -> None:
        prog = self._shaders.unlit
        if prog is None or not self._rings:
            return
        prog.use()
        prog.set_mat4("u_model", np.eye(4, dtype=np.float32))
        prog.set_mat4("u_view", view_mat)
        prog.set_mat4("u_proj", proj_mat)
        prog.set_vec4("u_tint", 1.0, 1.0, 1.0, 1.0)
        prog.set_int("u_use_vertex_color", 1)
        prog.set_int("u_point_circle", 0)
        prog.set_int("u_clip_enabled", 0)

        gl.glBindVertexArray(self._dyn_vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._dyn_vbo)
        for ring in self._rings.values():
            arr = ring.lines
            if len(arr) == 0:
                continue
            gl.glBufferData(gl.GL_ARRAY_BUFFER, arr.nbytes, arr, gl.GL_DYNAMIC_DRAW)
            gl.glDrawArrays(gl.GL_LINES, 0, len(arr))
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def _draw_markers(self, view_mat: NDArray[np.float32], proj_mat: NDArray[np.float32]) -> None:
        prog = self._shaders.unlit
        if prog is None or not self._markers:
            return
        gl.glEnable(gl.GL_PROGRAM_POINT_SIZE)
        prog.use()
        prog.set_mat4("u_model", np.eye(4, dtype=np.float32))
        prog.set_mat4("u_view", view_mat)
        prog.set_mat4("u_proj", proj_mat)
        prog.set_int("u_use_vertex_color", 0)
        prog.set_int("u_point_circle", 1)
        prog.set_int("u_clip_enabled", 0)

        dpr = float(self.devicePixelRatioF())
        gl.glBindVertexArray(self._dyn_vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._dyn_vbo)
        for grp in self._markers.values():
            n = len(grp.points)
            if n == 0:
                continue
            arr = np.zeros((n, 7), dtype=np.float32)
            arr[:, :3] = grp.points
            arr[:, 3:] = grp.color_rgba
            prog.set_vec4("u_tint", *grp.color_rgba)
            prog.set_float("u_point_size", grp.size_px * dpr)
            gl.glBufferData(gl.GL_ARRAY_BUFFER, arr.nbytes, arr, gl.GL_DYNAMIC_DRAW)
            gl.glDrawArrays(gl.GL_POINTS, 0, n)
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        gl.glDisable(gl.GL_PROGRAM_POINT_SIZE)

    def _flush_pending_deletes(self) -> None:
        if gl is None:
            self._pending_delete_vaos.clear()
            self._pending_delete_vbos.clear()
            return
        if self._pending_delete_vaos:
            arr = np.array(self._pending_delete_vaos, dtype=np.uint32)
            try:
                gl.glDeleteVertexArrays(len(arr), arr)
            except Exception:
                pass
            self._pending_delete_vaos.clear()
        if self._pending_delete_vbos:
            arr = np.array(self._pending_delete_vbos, dtype=np.uint32)
            try:
                gl.glDeleteBuffers(len(arr), arr)
            except Exception:
                pass
            self._pending_delete_vbos.clear()

    def _cleanup_gl(self) -> None:
        if not self._gl_ready or gl is None:
            return
        try:
            self.makeCurrent()
        except Exception:
            return
        try:
            for st in self._nodes.values():
                self._queue_support_delete(st.support_gpu)
            self._flush_pending_deletes()
            self._mesh_cache.dispose_all()
            self._gizmo_renderer.dispose()
            self._shaders.dispose()
            vaos = [v for v in (self._empty_vao, self._bed_vao, self._box_vao, self._dyn_vao, self._slice_vao) if v]
            vbos = [v for v in (self._bed_vbo, self._box_vbo, self._dyn_vbo, self._slice_vbo) if v]
            if vaos:
                gl.glDeleteVertexArrays(len(vaos), np.array(vaos, dtype=np.uint32))
            if vbos:
                gl.glDeleteBuffers(len(vbos), np.array(vbos, dtype=np.uint32))
            if self._slice_tex:
                gl.glDeleteTextures(1, np.array([self._slice_tex], dtype=np.uint32))
        except Exception:
            pass
        finally:
            self._empty_vao = self._bed_vao = self._box_vao = self._dyn_vao = self._slice_vao = 0
            self._bed_vbo = self._box_vbo = self._dyn_vbo = self._slice_vbo = self._slice_tex = 0
            self._gl_ready = False
            try:
                self.doneCurrent()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Mouse, Wheel, Keyboard & Drag-and-Drop Events
    # ------------------------------------------------------------------

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        pos = event.position()
        sx, sy = float(pos.x()), float(pos.y())
        self._last_mouse = pos
        self._press_mouse = pos
        self._drag_moved = False
        btn = event.button()
        mods = event.modifiers()

        # 1. LMB HUD hit test (View Cube / Ortho pill / ISO pill)
        if btn == Qt.MouseButton.LeftButton:
            hud_hit = self._hud.hit_test(sx, sy, max(1, self.width()), max(1, self.height()), self._camera)
            if hud_hit is not None:
                action, preset = hud_hit
                if action == "toggle_ortho":
                    self.set_ortho(not self._camera.ortho)
                elif action == "preset" and preset is not None:
                    self.set_camera_preset(preset)
                event.accept()
                return

        # 2. MMB Pan (or Shift+RMB / Alt+LMB)
        if (
            btn == Qt.MouseButton.MiddleButton
            or (btn == Qt.MouseButton.RightButton and bool(mods & Qt.KeyboardModifier.ShiftModifier))
            or (btn == Qt.MouseButton.LeftButton and bool(mods & Qt.KeyboardModifier.AltModifier))
        ):
            hit = self.pick_surface(sx, sy)
            self._pan_depth = hit.distance if (hit.hit and hit.distance > 1.0) else self._camera.distance
            self._nav_mode = "pan"
            event.accept()
            return

        # 3. RMB Orbit around cursor surface hit point
        if btn == Qt.MouseButton.RightButton:
            hit = self.pick_surface(sx, sy)
            self._press_pick = hit
            if hit.hit and hit.kind in (PickKind.MODEL, PickKind.SUPPORT_NODE, PickKind.SUPPORT_EDGE, PickKind.BED):
                self._orbit_pivot = np.array(hit.pos_xyz, dtype=np.float64)
            else:
                bed_pt = self._camera.ray_plane_z(sx, sy, z=0.0)
                self._orbit_pivot = bed_pt if bed_pt is not None else self._camera.target.copy()
            self._camera.pivot_world = self._orbit_pivot.copy()
            self._camera.pivot_visible = True
            self._nav_mode = "orbit"
            self.request_render()
            event.accept()
            return

        # 4. LMB Gizmo / Surface Pick / Marquee
        if btn == Qt.MouseButton.LeftButton:
            g_handle = self._gizmo.hit_test(sx, sy, self._camera)
            if g_handle is not None and not g_handle.startswith("support:"):
                init_tr = {
                    nid: replace(st.transform)
                    for nid, st in self._nodes.items()
                    if st.selected and not st.locked
                }
                if init_tr:
                    self._gizmo.begin_drag(g_handle, sx, sy, self._camera, init_tr)
                    self._nav_mode = "gizmo"
                    self.request_render()
                    event.accept()
                    return

            pick = self.pick_surface(sx, sy)
            pick.modifiers = int(mods.value)
            pick.button = int(btn.value)
            self._press_pick = pick

            free = pick.kind in (PickKind.NONE, PickKind.BED)
            if self._gizmo.mode == GizmoMode.SUPPORT_EDIT:
                free = free or pick.kind == PickKind.MODEL  # саму модель здесь не берут, рамка начинается и с неё
            if free and not bool(mods & Qt.KeyboardModifier.ControlModifier):
                self._nav_mode = "marquee"
            else:
                self._nav_mode = "tool_drag"
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        sx, sy = float(pos.x()), float(pos.y())
        dx = sx - float(self._last_mouse.x())
        dy = sy - float(self._last_mouse.y())
        self._last_mouse = pos
        mods = event.modifiers()

        if math.hypot(sx - float(self._press_mouse.x()), sy - float(self._press_mouse.y())) > 3.0:
            self._drag_moved = True

        if self._nav_mode == "orbit":
            self._camera.orbit(dx, dy, pivot=self._orbit_pivot)
            self._signals.camera_changed.emit()
            self.request_render()
            event.accept()
            return

        if self._nav_mode == "pan":
            self._camera.pan(dx, dy, anchor_depth=self._pan_depth)
            self._signals.camera_changed.emit()
            self.request_render()
            event.accept()
            return

        if self._nav_mode == "gizmo":
            shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
            updated = self._gizmo.update_drag(sx, sy, self._camera, shift_held=shift)
            self._apply_preview_transforms(updated)
            self._signals.gizmo_preview.emit(list(updated.keys()), updated)
            self.request_render()
            event.accept()
            return

        if self._nav_mode == "marquee" and self._drag_moved:
            x0, y0 = float(self._press_mouse.x()), float(self._press_mouse.y())
            rx = int(min(x0, sx))
            ry = int(min(y0, sy))
            rw = int(abs(sx - x0))
            rh = int(abs(sy - y0))
            self.set_marquee((rx, ry, rw, rh))
            event.accept()
            return

        if self._nav_mode == "tool_drag" and self._drag_moved and self._press_pick is not None:
            curr = self._drag_pick(sx, sy)
            curr.modifiers = int(mods.value)
            curr.button = int(event.buttons().value)
            self._signals.drag.emit(self._press_pick, curr)
            event.accept()
            return

        # Idle hover (no button pressed)
        hud_changed = self._hud.update_hover(sx, sy, max(1, self.width()), max(1, self.height()), self._camera)
        g_hov = self._gizmo.hit_test(sx, sy, self._camera)
        gizmo_changed = g_hov != self._gizmo.hovered_handle
        self._gizmo.hovered_handle = g_hov

        if hud_changed or gizmo_changed:
            self.request_render()

        if g_hov is not None or self._hud.hovered_preset is not None or self._hud.hovered_ortho or self._hud.hovered_iso:
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

        hov_pick = self.pick_surface(sx, sy)
        hov_pick.modifiers = int(mods.value)
        self._signals.hover.emit(hov_pick)
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        sx, sy = float(pos.x()), float(pos.y())
        mods = event.modifiers()
        btn = event.button()
        mode = self._nav_mode
        self._nav_mode = ""

        if mode == "orbit":
            self._camera.clear_pivot()
            self._orbit_pivot = None
            self.request_render()
            event.accept()
            hit, self._press_pick = self._press_pick, None
            if not self._drag_moved and hit is not None:
                self._signals.context_menu.emit(hit, event.globalPosition().toPoint())
            return

        if mode == "pan":
            self._pan_depth = None
            event.accept()
            return

        if mode == "gizmo":
            committed = self._gizmo.end_drag()
            self._apply_preview_transforms(committed)
            self._sync_gizmo_from_selection()
            self._signals.gizmo_commit.emit(list(committed.keys()), committed)
            self.request_render()
            event.accept()
            return

        if mode == "marquee":
            if self._drag_moved and self._hud.marquee_rect is not None:
                rect = self._hud.marquee_rect
                hit_ids = self._nodes_in_marquee(rect)
                self.set_marquee(None)
                self._signals.marquee.emit(rect, hit_ids)
            else:
                self.set_marquee(None)
                if self._press_pick is not None:
                    self._signals.pick.emit(self._press_pick)
            self._press_pick = None
            event.accept()
            return

        if mode == "tool_drag":
            if self._drag_moved and self._press_pick is not None:
                end_pick = self._drag_pick(sx, sy)
                end_pick.modifiers = int(mods.value)
                end_pick.button = int(btn.value)
                self._signals.drag_end.emit(self._press_pick, end_pick)
            elif self._press_pick is not None:
                self._signals.pick.emit(self._press_pick)
            self._press_pick = None
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta == 0:
            return
        steps = float(delta) / 120.0
        pos = event.position()
        sx, sy = float(pos.x()), float(pos.y())

        hit = self.pick_surface(sx, sy)
        hit_world = np.array(hit.pos_xyz, dtype=np.float64) if hit.hit else self._camera.ray_plane_z(sx, sy, z=0.0)
        self._camera.zoom(steps, cursor_xy=(sx, sy), hit_world=hit_world)
        self._signals.camera_changed.emit()
        self.request_render()
        event.accept()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        if key == Qt.Key.Key_Escape:
            if self._gizmo.is_dragging:
                reverted = self._gizmo.cancel_drag()
                self._apply_preview_transforms(reverted)
                self._sync_gizmo_from_selection()
                self._nav_mode = ""
                self._signals.gizmo_preview.emit(list(reverted.keys()), reverted)
                self.request_render()
                event.accept()
                return
            if self._hud.marquee_rect is not None:
                self.set_marquee(None)
                self._nav_mode = ""
                event.accept()
                return

        if key == Qt.Key.Key_W:
            self.set_gizmo_mode(GizmoMode.MOVE)
            event.accept()
            return
        if key == Qt.Key.Key_E:
            self.set_gizmo_mode(GizmoMode.ROTATE)
            event.accept()
            return
        if key == Qt.Key.Key_R:
            self.set_gizmo_mode(GizmoMode.SCALE)
            event.accept()
            return
        if key == Qt.Key.Key_Q:
            self.set_gizmo_mode(GizmoMode.NONE)
            event.accept()
            return
        if key == Qt.Key.Key_F:
            self.fit_view()
            event.accept()
            return
        if key in (Qt.Key.Key_5, Qt.Key.Key_O):
            self.set_ortho(not self._camera.ortho)
            event.accept()
            return
        if key == Qt.Key.Key_1:
            self.set_camera_preset(CameraPreset.FRONT)
            event.accept()
            return
        if key == Qt.Key.Key_3:
            self.set_camera_preset(CameraPreset.RIGHT)
            event.accept()
            return
        if key == Qt.Key.Key_7:
            self.set_camera_preset(CameraPreset.TOP)
            event.accept()
            return
        if key == Qt.Key.Key_0:
            self.set_camera_preset(CameraPreset.ISO)
            event.accept()
            return

        super().keyPressEvent(event)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        md = event.mimeData()
        if md is not None and md.hasUrls():
            for url in md.urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in _SUPPORTED_DROP_EXTS:
                    event.acceptProposedAction()
                    return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        md = event.mimeData()
        if md is None or not md.hasUrls():
            return
        paths = [
            url.toLocalFile()
            for url in md.urls()
            if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in _SUPPORTED_DROP_EXTS
        ]
        if paths:
            self.files_dropped.emit(paths)
            event.acceptProposedAction()

    def _nodes_in_marquee(self, rect_xywh: tuple[int, int, int, int]) -> list[str]:
        """Модели, чья середина в рамке. В «Правке» вместо них опоры (`модель:узел`): узел или середина стойки в рамке."""
        rx, ry, rw, rh = rect_xywh
        x0, y0, x1, y1 = float(rx), float(ry), float(rx + rw), float(ry + rh)
        hits: list[str] = []
        if self._gizmo.mode == GizmoMode.SUPPORT_EDIT:
            names = [f"{h.node_id}:{h.sub_id}" for h in self._gizmo.support_handles]
            spots = [self._gizmo.handle_centers]
            for nid in {h.node_id for h in self._gizmo.support_handles}:
                d = self._nodes[nid].support_gpu.pick_data
                names += [f"{nid}:{sub}" for sub, brace in zip(d.edge_ids, d.is_brace) if not brace]
                spots.append((d.starts + 0.5 * d.runs)[~d.is_brace])
            at = self._camera.points_to_screen(np.concatenate(spots))
            inside = (at >= (x0, y0, -1.0)).all(axis=1) & (at <= (x1, y1, 1.0)).all(axis=1)
            return [name for name, yes in zip(names, inside) if yes]
        for nid in self._node_order:
            st = self._nodes[nid]
            if not st.visible:
                continue
            lo, hi = _world_bbox_of_node(st)
            center = 0.5 * (lo + hi)
            sx, sy, sz = self._camera.world_to_screen(center)
            if -1.0 <= sz <= 1.0 and x0 <= sx <= x1 and y0 <= sy <= y1:
                hits.append(nid)
        return hits
