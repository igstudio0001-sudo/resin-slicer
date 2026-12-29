"""Arbitrary-angle Plane Cut + Parametric Connectors (Pin / Dovetail) tool."""
from __future__ import annotations

import copy
from dataclasses import replace
from typing import Literal

import numpy as np
import trimesh
from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from scipy.spatial.transform import Rotation

from slicer.engine.contracts import HoleSpec, JobHandle, JobLane
from slicer.model.contracts import ModifierKind, ModifierSpec
from slicer.model.scene import ModelNode
from slicer.model.undo import AddNodeCommand, CompositeCommand, RemoveNodeCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import (
    CollapsibleSection,
    LabeledRow,
    SegmentedControl,
    SliderSpin,
)
from slicer.ui.tools.prepare._helpers import (
    about,
    catch_up,
    model_state,
    outdated,
    selected_or_first_node,
    sync_viewport,
    world_mesh_to_node_transform,
)
from slicer.ui.tools.tool_base import ToolBase, ToolContext


def _part_modifiers(
    mods: list[ModifierSpec], origin: np.ndarray, normal: np.ndarray, upper: bool
) -> list[ModifierSpec]:
    """Что достаётся половине модели: полость и заполнение — обеим, отверстие — той, которую оно задевает."""
    out = []
    for m in mods:
        if m.kind == ModifierKind.HOLE:
            h = HoleSpec.from_params(m.params)
            start = float(np.dot(np.asarray(h.pos_xyz) - origin, normal))
            end = start - h.depth_mm * float(np.dot(h.normal_xyz, normal))
            r = h.diameter_mm / 2
            if (max(start, end) < -r) if upper else (min(start, end) > r):
                continue
        out.append(replace(copy.deepcopy(m), id=f"{m.id}_{2 if upper else 1}"))
    return out


class CutConnectorsTool(ToolBase):
    """Arbitrary plane cut (X/Y/Z + pitch/yaw + offset) with Pin/Dovetail connectors via JobManager."""

    tool_id = "cut_connectors"
    title = "Разрез и коннекторы"
    category = "prepare"
    follows = ("selection_changed", "scene_changed", "transform_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self._shown: tuple[str, str] | None = None  # на какой модели стоит плоскость
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # --- Plane section ---
        sec_plane = CollapsibleSection("Плоскость разреза", expanded=True, parent=self)

        self.axis_seg = SegmentedControl(
            [
                ("z", "Z (гориз.)"),
                ("x", "X"),
                ("y", "Y"),
            ],
            parent=self,
        )
        self.axis_seg.current_changed.connect(self._on_axis_changed)
        sec_plane.add_widget(LabeledRow("Ось", self.axis_seg, label_width=60, parent=self))

        self.pitch_spin = SliderSpin(-90.0, 90.0, 0.0, step=1.0, decimals=1, suffix="°", parent=self)
        self.pitch_spin.value_changed.connect(lambda _: self._update_plane_preview())
        sec_plane.add_widget(LabeledRow("Наклон (Pitch)", self.pitch_spin, label_width=105, parent=self))

        self.yaw_spin = SliderSpin(-180.0, 180.0, 0.0, step=1.0, decimals=1, suffix="°", parent=self)
        self.yaw_spin.value_changed.connect(lambda _: self._update_plane_preview())
        sec_plane.add_widget(LabeledRow("Поворот (Yaw)", self.yaw_spin, label_width=105, parent=self))

        self.offset_spin = SliderSpin(-100.0, 100.0, 0.0, step=0.5, decimals=2, suffix=" мм", parent=self)
        self.offset_spin.value_changed.connect(lambda _: self._update_plane_preview())
        sec_plane.add_widget(LabeledRow("Смещение", self.offset_spin, label_width=105, parent=self))

        root.addWidget(sec_plane)

        # --- Connectors section ---
        sec_conn = CollapsibleSection("Коннекторы (замки)", expanded=True, parent=self)

        self.conn_seg = SegmentedControl(
            [
                ("none", "Нет"),
                ("pin", "Штифт"),
                ("dovetail", "Ласт. хвост"),
            ],
            parent=self,
        )
        self.conn_seg.current_changed.connect(self._on_conn_type_changed)
        sec_conn.add_widget(self.conn_seg)

        self.conn_count_spin = QSpinBox(self)
        self.conn_count_spin.setRange(1, 8)
        self.conn_count_spin.setValue(2)
        sec_conn.add_widget(LabeledRow("Количество", self.conn_count_spin, label_width=115, parent=self))

        self.conn_diam_spin = SliderSpin(1.0, 20.0, 4.0, step=0.2, decimals=2, suffix=" мм", parent=self)
        sec_conn.add_widget(LabeledRow("Диаметр / шир.", self.conn_diam_spin, label_width=115, parent=self))

        self.conn_height_spin = SliderSpin(1.0, 15.0, 3.0, step=0.2, decimals=2, suffix=" мм", parent=self)
        sec_conn.add_widget(LabeledRow("Высота", self.conn_height_spin, label_width=115, parent=self))

        self.conn_tol_spin = SliderSpin(0.0, 0.6, 0.15, step=0.01, decimals=2, suffix=" мм", parent=self)
        sec_conn.add_widget(LabeledRow("Допуск зазора", self.conn_tol_spin, label_width=115, parent=self))

        root.addWidget(sec_conn)

        # --- Action ---
        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_cut = QPushButton("Выполнить разрез", self)
        self.btn_cut.setProperty("accent", True)
        self.btn_cut.setIcon(load_icon("cut", size=15))
        self.btn_cut.setIconSize(QSize(15, 15))
        self.btn_cut.clicked.connect(self.start_cut)
        btn_row.addWidget(self.btn_cut, 1)

        self.btn_cancel_job = QPushButton("Стоп", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_job)
        btn_row.addWidget(self.btn_cancel_job, 0)
        root.addLayout(btn_row)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        self.info_label = QLabel("", self)
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        root.addWidget(self.info_label)

        root.addStretch(1)
        self._on_conn_type_changed(self.conn_seg.current_key())

    def activate(self) -> None:
        super().activate()
        self._update_offset_range()
        self.refresh()

    def refresh(self) -> None:
        """Плоскость всегда там, где пройдёт разрез."""
        node = selected_or_first_node(self.ctx.project)
        target = (node.node_id, node.mesh_sha256) if node is not None else None
        if target != self._shown and self._active_job is None:
            self.info_label.clear()  # сообщение было о другой модели или о разрезе, которого уже нет
        self._shown = target
        self._update_offset_range(keep=abs(self.offset_spin.value()))
        self._update_plane_preview()

    def deactivate(self) -> None:
        self._cancel_job()
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_ghost_mesh("cut_plane", None, None)
        super().deactivate()

    def _on_axis_changed(self, _key: str) -> None:
        self.pitch_spin.set_value(0.0, emit=False)
        self.yaw_spin.set_value(0.0, emit=False)
        self.offset_spin.set_value(0.0, emit=False)
        self._update_offset_range()
        self._update_plane_preview()

    def _on_conn_type_changed(self, key: str) -> None:
        en = key != "none"
        self.conn_count_spin.setEnabled(en)
        self.conn_diam_spin.setEnabled(en)
        self.conn_height_spin.setEnabled(en)
        self.conn_tol_spin.setEnabled(en)

    def _update_offset_range(self, keep: float = 0.0) -> None:
        """Смещение в пределах модели; `keep` — уже набранное, которое нельзя обрезать."""
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            return
        ex, ey, ez = node.extents_xyz()
        span = max(round(max(ex, ey, ez, 10.0) * 0.6, 1), keep)
        self.offset_spin.set_range(-span, span)

    def current_plane(self, node: ModelNode) -> tuple[np.ndarray, np.ndarray]:
        """Compute `(plane_origin, plane_normal)` in world space for `node`."""
        axis = self.axis_seg.current_key() or "z"
        base_n = {
            "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
        }.get(axis, np.array([0.0, 0.0, 1.0], dtype=np.float64))

        pitch = float(self.pitch_spin.value())
        yaw = float(self.yaw_spin.value())
        rot = Rotation.from_euler("zx", [yaw, pitch], degrees=True).as_matrix()
        normal = rot @ base_n
        ln = float(np.linalg.norm(normal))
        normal = normal / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)

        lo, hi = node.bbox()
        center = 0.5 * (lo + hi)
        origin = center + normal * float(self.offset_spin.value())
        return origin, normal

    def _update_plane_preview(self) -> None:
        vp = self.ctx.viewport
        if vp is None:
            return
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            vp.set_ghost_mesh("cut_plane", None, None)
            return
        origin, n = self.current_plane(node)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
        u = np.cross(ref, n)
        u /= max(1e-9, float(np.linalg.norm(u)))
        v = np.cross(n, u)

        ex, ey, ez = node.extents_xyz()
        half = max(ex, ey, ez, 12.0) * 0.65
        corners = np.array(
            [
                origin - half * u - half * v,
                origin + half * u - half * v,
                origin + half * u + half * v,
                origin - half * u + half * v,
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]], dtype=np.uint32)
        vp.set_ghost_mesh("cut_plane", corners, faces, color_rgba=(0.0, 0.71, 0.85, 0.30))

    def _cancel_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.btn_cut.setEnabled(not busy)
        self.btn_cancel_job.setVisible(busy)
        self.progress_bar.setVisible(busy)
        if busy:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)

    def start_cut(self) -> JobHandle | None:
        """Execute arbitrary-plane cut asynchronously via `JobManager`, replacing node with 2 halves."""
        self._cancel_job()
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            self.ctx.set_status("Выберите модель для разреза", 3000)
            return None

        plate = self.ctx.project.active_plate()
        plate_id = plate.plate_id
        node_id = node.node_id
        node_name = node.name

        placed = node.placed_mesh().copy()
        before, start_m = model_state(node), node.world_matrix_f64().copy()
        carved = [copy.deepcopy(m) for m in node.active_modifiers()]
        origin, normal = self.current_plane(node)
        conn_type = self.conn_seg.current_key() or "none"
        conn_count = int(self.conn_count_spin.value()) if conn_type != "none" else 0
        conn_kind: Literal["pin", "dovetail", "snap"] = "dovetail" if conn_type == "dovetail" else "pin"
        conn_diam = float(self.conn_diam_spin.value())
        conn_depth = float(self.conn_height_spin.value())
        conn_tol = float(self.conn_tol_spin.value())
        engine = self.ctx.engine

        def _worker(progress_cb, cancel_flag):
            progress_cb(0.2, "Выполняется разрез модели…")
            res = engine.plane_cut(
                placed,
                origin,
                normal,
                auto_place_count=conn_count,
                connector_kind=conn_kind,
                connector_diameter_mm=conn_diam,
                connector_depth_mm=conn_depth,
                connector_tolerance_mm=conn_tol,
            )
            progress_cb(1.0, "Разрез завершён")
            return res

        def _on_done(res):
            self._active_job = None
            self._set_busy(False)
            why = outdated(self.ctx, plate_id, node_id, before)
            if why:
                msg = about(self.ctx, node) + why
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return
            if res is None or (res.part_lower is None and res.part_upper is None):
                msg = f"{about(self.ctx, node)}Плоскость не пересекает модель — разрез не выполнен."
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return

            p = self.ctx.project.get_plate(plate_id)
            nd = p.get_node(node_id)
            cmds = [RemoveNodeCommand(self.ctx.project, plate_id, [node_id], label="Удалить исходную модель")]
            new_ids: list[str] = []
            parts = []
            if res.part_lower is not None and len(res.part_lower.faces) > 0:
                parts.append((f"{node_name} (часть 1)", res.part_lower))
            if res.part_upper is not None and len(res.part_upper.faces) > 0:
                parts.append((f"{node_name} (часть 2)", res.part_upper))

            if len(parts) < 2:
                msg = f"{about(self.ctx, node)}Плоскость разреза проходит за пределами модели (получена только 1 часть)."
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return

            # Slight separation along cut normal so both halves are visibly distinct
            sep = normal * 1.0
            for idx, (pname, pmesh) in enumerate(parts):
                m_copy = pmesh.copy()
                if idx == 1:
                    m_copy.apply_translation(sep)
                if not catch_up(nd, start_m, m_copy):
                    msg = f"{about(self.ctx, node)}Модель растянули, пока шёл разрез, — разрежьте её ещё раз"
                    self.info_label.setText(msg)
                    self.ctx.set_status(msg, 4000)
                    return
                new_node = ModelNode(
                    name=pname, source_mesh=m_copy, transform=world_mesh_to_node_transform(m_copy), own_cavity=nd.own_cavity
                )
                new_node.modifier_stack = _part_modifiers(carved, origin, normal, upper=idx == 1)
                shift = trimesh.transformations.translation_matrix(sep if idx == 1 else (0.0, 0.0, 0.0))
                new_node.carry_holes(nd.world_matrix_f64() @ np.linalg.inv(start_m) @ shift)
                new_ids.append(new_node.node_id)
                cmds.append(AddNodeCommand(self.ctx.project, plate_id, new_node, select=False, label="Добавить часть"))

            self.ctx.undo_stack.push(CompositeCommand(cmds, label="Разрез модели"))
            p.select(new_ids, replace=True)
            self.ctx.project.signals.selection_changed.emit(sorted(p.selected_ids))
            if self.ctx.viewport is not None:
                self.ctx.viewport.set_ghost_mesh("cut_plane", None, None)
            self._refresh_timer.stop()  # плоскость не закрывает готовый разрез, пока с частями ничего не делают
            self._shown = None
            sync_viewport(self.ctx)

            n_conn = len(res.connectors)
            msg = f"Модель разрезана на 2 части" + (f" (коннекторов: {n_conn})" if n_conn else "")
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4000)

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            msg = f"{about(self.ctx, node)}Ошибка разреза: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 5000)

        def _on_cancel():
            self._active_job = None
            self._set_busy(False)
            self.info_label.setText("Разрез отменён.")

        self._set_busy(True)
        self.info_label.setText(f"Выполняется CSG-разрез: {node_name}…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Разрез модели",
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=_on_cancel,
        )
        return self._active_job

    def apply(self) -> None:
        self.start_cut()
