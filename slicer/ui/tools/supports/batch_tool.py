"""Batch / Marquee Region Support Tool (`SupportsBatchTool`) with async preview."""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, hole_specs
from slicer.engine.support_builder import add_manual_support, build_graph_mesh, clear_holes, contacts
from slicer.model.contracts import SupportGraph
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow, LabeledRow, SegmentedControl, SliderSpin
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.interface import PickKind, PickResult

from ._common import (
    active_plate,
    commit_support_graph,
    contact_spots,
    current_profile,
    delete_support_selection,
    inside_circle,
    node_mesh_arrays,
    submit_compute_job,
    target_node,
)

_BATCH_GHOST_KEY = "batch_support_preview"
_BATCH_MARKERS = "batch_support_markers"


class SupportsBatchTool(ToolBase):
    """Marquee / region batch support add & remove tool (`tool_id='support_batch'`)."""

    tool_id = "support_batch"
    title = "Кисть / область поддержек"
    category = "supports"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._pending_node_id: str = ""
        self._pending_graph: SupportGraph | None = None
        self._pending_count: int = 0
        self._active_job: JobHandle | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self.action_seg = SegmentedControl(
            [("add", "Добавить"), ("remove", "Удалить")],
            parent=self,
        )
        root.addWidget(self.action_seg)

        self.region_seg = SegmentedControl(
            [("area", "Область"), ("contour", "Контур"), ("border", "Граница")],
            parent=self,
        )
        root.addWidget(self.region_seg)

        sec = CollapsibleSection("Параметры области", expanded=True, parent=self)
        prof = current_profile(ctx)
        self.sp_spacing = SliderSpin(0.8, 15.0, prof.spacing, step=0.25, decimals=2, suffix=" мм")
        self.sp_angle = SliderSpin(15.0, 75.0, prof.angle, step=1.0, decimals=0, suffix=" °")
        self.cb_only_overhangs = QCheckBox("Только свесы (ниже угла)", sec)
        self.cb_only_overhangs.setChecked(True)

        sec.add_widget(LabeledRow("Шаг опор:", self.sp_spacing, label_width=102))
        sec.add_widget(LabeledRow("Угол свеса:", self.sp_angle, label_width=102))
        sec.add_widget(self.cb_only_overhangs)
        root.addWidget(sec)

        self.kv_preview = KVRow("В предпросмотре:", "0 опор", tone="accent")
        root.addWidget(self.kv_preview)

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.btn_cancel_job = QPushButton("Отменить расчёт", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_active_job)
        root.addWidget(self.btn_cancel_job)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_apply = QPushButton("Применить", self)
        self.btn_apply.setIcon(load_icon("check", size=14))
        self.btn_apply.setProperty("accent", True)
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self.apply)

        self.btn_discard = QPushButton("Сбросить", self)
        self.btn_discard.setIcon(load_icon("close", size=14))
        self.btn_discard.setEnabled(False)
        self.btn_discard.clicked.connect(self.discard_preview)

        btn_row.addWidget(self.btn_apply, 1)
        btn_row.addWidget(self.btn_discard, 1)
        root.addLayout(btn_row)

        hint = QLabel(
            "Выделите область рамкой во вьюпорте (или кликните по поверхности).\n"
            "Проверьте предпросмотр и нажмите «Применить».",
            self,
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        root.addWidget(hint)
        root.addStretch(1)

    # ------------------------------------------------------------------
    # Public Helpers & Lifecycle
    # ------------------------------------------------------------------

    def has_preview(self) -> bool:
        return self._pending_graph is not None

    def _cancel_active_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None

    def _clear_overlays(self) -> None:
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_ghost_mesh(_BATCH_GHOST_KEY, None, None)
            vp.set_markers(_BATCH_MARKERS, [])

    def activate(self) -> None:
        super().activate()
        self.ctx.set_status("Область поддержек: выделите рамкой зону на модели", 0)

    def deactivate(self) -> None:
        self._cancel_active_job()
        self.discard_preview()
        super().deactivate()

    def discard_preview(self) -> None:
        self._pending_graph = None
        self._pending_node_id = ""
        self._pending_count = 0
        self.btn_apply.setEnabled(False)
        self.btn_discard.setEnabled(False)
        self.kv_preview.set_value("0 опор", tone="muted")
        self._clear_overlays()

    def apply(self) -> None:
        if self._pending_graph is None or not self._pending_node_id:
            return
        plate = active_plate(self.ctx)
        if plate is None:
            return
        node = plate.get_node(self._pending_node_id)
        if node is None:
            self.discard_preview()
            return
        before = copy.deepcopy(node.supports)
        after = copy.deepcopy(self._pending_graph)
        label = "Добавить область поддержек" if self.action_seg.current_key() == "add" else "Удалить область поддержек"
        note = commit_support_graph(self.ctx, node, before, after, label=label)
        self.discard_preview()
        self.ctx.set_status(f"Изменения области поддержек применены{note}", 3000)

    # ------------------------------------------------------------------
    # Region Selection & Async Preview Generation
    # ------------------------------------------------------------------

    def on_pick(self, result: PickResult) -> None:
        """Click-brush shortcut: builds a small square region around `result.pos_xyz`."""
        if not result.hit or result.kind != PickKind.MODEL:
            return
        r = max(2.0, self.sp_spacing.value() * 2.5)
        cx, cy = float(result.pos_xyz[0]), float(result.pos_xyz[1])
        self.generate_region_preview(
            node_id=result.node_id,
            world_xy_bounds=(cx - r, cy - r, cx + r, cy + r),
        )

    def on_marquee(self, rect_xywh: tuple[int, int, int, int], hit_ids: list[str]) -> None:
        node = None
        plate = active_plate(self.ctx)
        if plate is not None:
            for hid in hit_ids:
                cand = plate.get_node(hid)
                if cand is not None:
                    node = cand
                    break
        if node is None:
            node = target_node(self.ctx)
        if node is None:
            return

        # Compute world XY bounds from marquee screen rect if viewport has a camera,
        # otherwise fall back to full node XY bounds.
        lo, hi = node.bbox()
        bounds_xy = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        vp = self.ctx.viewport
        if vp is not None and hasattr(vp, "camera"):
            rx, ry, rw, rh = rect_xywh
            cam = getattr(vp, "camera")
            z_mid = 0.5 * float(lo[2] + hi[2])
            pts = []
            for sx, sy in ((rx, ry), (rx + rw, ry), (rx, ry + rh), (rx + rw, ry + rh)):
                pt = cam.ray_plane_z(float(sx), float(sy), z=z_mid)
                if pt is not None:
                    pts.append(pt)
            if len(pts) >= 2:
                arr = np.asarray(pts, dtype=np.float64)
                bounds_xy = (
                    float(arr[:, 0].min()),
                    float(arr[:, 1].min()),
                    float(arr[:, 0].max()),
                    float(arr[:, 1].max()),
                )

        self.generate_region_preview(
            node_id=node.node_id,
            world_xy_bounds=bounds_xy,
            hit_ids=hit_ids,
        )

    def generate_region_preview(
        self,
        *,
        node_id: str | None = None,
        world_xy_bounds: tuple[float, float, float, float] | None = None,
        hit_ids: list[str] | None = None,
    ) -> JobHandle | None:
        """Compute batch add/remove preview asynchronously via `JobManager`."""
        plate = active_plate(self.ctx)
        if plate is None:
            return None
        node = plate.get_node(node_id) if node_id else target_node(self.ctx)
        if node is None:
            return None

        self._cancel_active_job()

        action = self.action_seg.current_key() or "add"
        region_mode = self.region_seg.current_key() or "area"
        spacing = max(0.8, float(self.sp_spacing.value()))
        angle_deg = float(self.sp_angle.value())
        only_overhangs = self.cb_only_overhangs.isChecked()
        prof = current_profile(self.ctx)
        prof.spacing = spacing
        prof.angle = angle_deg

        base_graph = copy.deepcopy(node.supports)
        verts, faces = node_mesh_arrays(node)
        lo, hi = node.bbox()
        x0, y0, x1, y1 = (
            world_xy_bounds
            if world_xy_bounds is not None
            else (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        )
        nid = node.node_id
        hit_set = set(hit_ids or ())
        taken = contact_spots(node)
        holes = hole_specs(node) if node.supports_delta() is None else []

        def _worker(progress_cb, cancel_flag) -> dict[str, Any]:
            if action == "remove":
                progress_cb(0.2, "Отбор опор в области удаления")
                to_remove: set[str] = set()
                for n in base_graph.nodes:
                    if n.id in hit_set or (x0 <= n.pos[0] <= x1 and y0 <= n.pos[1] <= y1):
                        to_remove.add(n.id)
                new_graph, removed = delete_support_selection(base_graph, to_remove)
                mesh = build_graph_mesh(new_graph, prof, include_raft=False)
                gv = np.ascontiguousarray(mesh.vertices, dtype=np.float32) if mesh is not None else None
                gf = np.ascontiguousarray(mesh.faces, dtype=np.uint32) if mesh is not None else None
                progress_cb(1.0, "Предпросмотр удаления готов")
                return {
                    "node_id": nid,
                    "graph": new_graph,
                    "count": removed,
                    "ghost": (gv, gf),
                    "markers": [],
                    "action": "remove",
                }

            progress_cb(0.1, "Поиск точек поверхности в области")
            candidates = _sample_region_points(
                verts,
                faces,
                (x0, y0, x1, y1),
                spacing=spacing,
                angle_deg=angle_deg,
                only_overhangs=only_overhangs,
                region_mode=region_mode,
                taken=taken,
            )
            if cancel_flag.is_set():
                return {}

            new_graph = prof.empty_graph() if base_graph.is_empty() else copy.deepcopy(base_graph)
            total = max(1, len(candidates))
            for idx, (pos, nrm) in enumerate(candidates):
                if cancel_flag.is_set():
                    return {}
                new_graph = add_manual_support(verts, faces, pos, nrm, prof, new_graph, allow_tilt=True)
                if idx % 4 == 0 or idx == total - 1:
                    progress_cb(0.2 + 0.65 * ((idx + 1) / total), f"Генерация опоры {idx + 1}/{total}")

            new_graph, _at_holes = clear_holes(verts, faces, new_graph, holes, prof)
            stood = {n.id for n in base_graph.nodes}
            added_pts = [n.pos for n in contacts(new_graph) if n.id not in stood]
            progress_cb(0.9, "Построение предпросмотра")
            mesh = build_graph_mesh(new_graph, prof, include_raft=False)
            gv = np.ascontiguousarray(mesh.vertices, dtype=np.float32) if mesh is not None else None
            gf = np.ascontiguousarray(mesh.faces, dtype=np.uint32) if mesh is not None else None
            progress_cb(1.0, "Предпросмотр готов")
            return {
                "node_id": nid,
                "graph": new_graph,
                "count": len(added_pts),
                "ghost": (gv, gf),
                "markers": added_pts,
                "action": "add",
            }

        def _on_done(res: dict[str, Any]) -> None:
            self._active_job = None
            if not res or "graph" not in res:
                return
            self._pending_node_id = res["node_id"]
            self._pending_graph = res["graph"]
            self._pending_count = int(res["count"])
            self.btn_apply.setEnabled(True)
            self.btn_discard.setEnabled(True)

            act = res.get("action", "add")
            if act == "remove":
                self.kv_preview.set_value(f"-{self._pending_count} элем.", tone="danger")
                ghost_col = (0.94, 0.27, 0.27, 0.38)
            else:
                self.kv_preview.set_value(f"+{self._pending_count} опор", tone="ok")
                ghost_col = (0.13, 0.78, 0.91, 0.40)

            vp = self.ctx.viewport
            if vp is not None:
                gv, gf = res["ghost"]
                vp.set_ghost_mesh(_BATCH_GHOST_KEY, gv, gf, ghost_col)
                vp.set_markers(_BATCH_MARKERS, res["markers"], (0.18, 0.80, 0.44, 1.0), size_px=7.0)

        self._active_job = submit_compute_job(
            self.ctx,
            _worker,
            label="Область поддержек",
            on_finished=_on_done,
            progress_bar=self.progress,
            cancel_btn=self.btn_cancel_job,
        )
        return self._active_job


def _sample_region_points(
    verts: np.ndarray,
    faces: np.ndarray,
    bounds_xy: tuple[float, float, float, float],
    *,
    spacing: float,
    angle_deg: float,
    only_overhangs: bool,
    region_mode: str,
    taken: np.ndarray,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Sample candidate support contact points within `bounds_xy` for `area`/`contour`/`border`.

    `taken` — где опоры уже касаются модели: внутри их кругов новых не ставим."""
    if len(faces) == 0 or len(verts) == 0:
        return []

    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    tris = V[F]  # (M, 3, 3)
    centroids = tris.mean(axis=1)
    e1 = tris[:, 1] - tris[:, 0]
    e2 = tris[:, 2] - tris[:, 0]
    nrms = np.cross(e1, e2)
    lens = np.linalg.norm(nrms, axis=1, keepdims=True)
    valid = lens[:, 0] > 1e-10
    nrms = np.where(valid[:, None], nrms / np.maximum(lens, 1e-10), 0.0)

    x0, y0, x1, y1 = bounds_xy
    in_box = (
        valid
        & (centroids[:, 0] >= x0)
        & (centroids[:, 0] <= x1)
        & (centroids[:, 1] >= y0)
        & (centroids[:, 1] <= y1)
        & (centroids[:, 2] > 0.25)
    )
    if only_overhangs:
        lim = -math.cos(math.radians(angle_deg))
        in_box &= nrms[:, 2] < lim
    else:
        in_box &= nrms[:, 2] <= 0.15

    idxs = np.nonzero(in_box)[0]
    if len(idxs) == 0:
        return []

    pts = centroids[idxs]
    ns = nrms[idxs]

    if region_mode in ("contour", "border"):
        # Filter to points near the XY perimeter of the selected region
        px0, py0 = float(pts[:, 0].min()), float(pts[:, 1].min())
        px1, py1 = float(pts[:, 0].max()), float(pts[:, 1].max())
        band = max(spacing * 0.75, 0.8)
        on_edge = (
            (pts[:, 0] <= px0 + band)
            | (pts[:, 0] >= px1 - band)
            | (pts[:, 1] <= py0 + band)
            | (pts[:, 1] >= py1 - band)
        )
        if np.any(on_edge):
            pts = pts[on_edge]
            ns = ns[on_edge]

    if len(taken):
        free = ~inside_circle(cKDTree(taken).query(pts)[0], spacing)
        pts, ns = pts[free], ns[free]

    # Greedy XY spacing decimation preferring lowest Z points first
    order = np.argsort(pts[:, 2])
    chosen: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    chosen_xy: list[tuple[float, float]] = []
    min_d = max(0.6, spacing)
    for k in order.tolist():
        p = pts[k]
        n = ns[k]
        if any(math.hypot(p[0] - cx, p[1] - cy) < min_d for cx, cy in chosen_xy):
            continue
        chosen.append(
            (
                (float(p[0]), float(p[1]), float(p[2])),
                (float(n[0]), float(n[1]), float(n[2])),
            )
        )
        chosen_xy.append((float(p[0]), float(p[1])))
        if len(chosen) >= 120:
            break
    return chosen
