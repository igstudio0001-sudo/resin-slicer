"""3D Text Tag (Emboss / Engrave) tool using Qt-free `make_text_mesh`."""
from __future__ import annotations

import manifold3d as m3d
import numpy as np
import trimesh
from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, JobLane
from slicer.model.scene import ModelNode
from slicer.model.undo import AddNodeCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import (
    CollapsibleSection,
    LabeledRow,
    SegmentedControl,
    SliderSpin,
)
from slicer.ui.tools.prepare._helpers import (
    ReplaceMeshCommand,
    catch_up,
    selected_or_first_node,
    sync_viewport,
    world_mesh_to_node_transform,
)
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.interface import PickKind, PickResult


def _orient_text_to_surface(
    text_mesh: trimesh.Trimesh,
    pos_xyz: tuple[float, float, float],
    normal_xyz: tuple[float, float, float],
    depth_mm: float,
    engrave: bool,
) -> trimesh.Trimesh:
    """Transform `text_mesh` (resting on Z=0..depth) onto picked surface `(pos, normal)`."""
    n = np.asarray(normal_xyz, dtype=np.float64)
    ln = float(np.linalg.norm(n))
    n = n / ln if ln > 1e-9 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64) if abs(n[2]) > 0.92 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    u = np.cross(up_hint, n)
    u_len = float(np.linalg.norm(u))
    if u_len < 1e-9:
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        u /= u_len
    v = np.cross(n, u)

    out = text_mesh.copy()
    # Slight overlap with surface so emboss fuses cleanly and engrave cuts cleanly through the skin
    shift_n = (-depth_mm + 0.15) if engrave else -min(0.25, depth_mm * 0.25)
    origin = np.asarray(pos_xyz, dtype=np.float64) + n * shift_n

    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = u
    M[:3, 1] = v
    M[:3, 2] = n
    M[:3, 3] = origin
    out.apply_transform(M)
    return out


def _try_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold | None:
    try:
        mm = m3d.Mesh(
            vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint32),
        )
        mm.merge()
        mf = m3d.Manifold(mm)
        if mf.status() == m3d.Error.NoError and not mf.is_empty():
            return mf
    except Exception:
        return None
    return None


class TextTagTool(ToolBase):
    """Place embossed or engraved 3D text tags onto model surfaces via `on_pick`."""

    tool_id = "text_tag"
    title = "Текст и маркировка"
    category = "prepare"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        hint = QLabel("Кликните по поверхности модели для нанесения текста.", self)
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        root.addWidget(hint)

        sec = CollapsibleSection("Параметры текста", expanded=True, parent=self)

        self.text_edit = QLineEdit("TAG-01", self)
        self.text_edit.setPlaceholderText("Введите маркировку…")
        sec.add_widget(LabeledRow("Текст", self.text_edit, label_width=85, parent=self))

        self.mode_seg = SegmentedControl(
            [
                ("emboss", "Выпуклый (Emboss)"),
                ("engrave", "Гравировка (Engrave)"),
            ],
            parent=self,
        )
        sec.add_widget(self.mode_seg)

        self.height_spin = SliderSpin(2.0, 50.0, 8.0, step=0.5, decimals=1, suffix=" мм", parent=self)
        sec.add_widget(LabeledRow("Высота", self.height_spin, label_width=85, parent=self))

        self.depth_spin = SliderSpin(0.2, 10.0, 1.2, step=0.1, decimals=2, suffix=" мм", parent=self)
        sec.add_widget(LabeledRow("Глубина", self.depth_spin, label_width=85, parent=self))

        self.bold_cb = QCheckBox("Жирный шрифт", self)
        self.bold_cb.setChecked(True)
        sec.add_widget(self.bold_cb)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_place_bed = QPushButton("Добавить текст на стол", self)
        self.btn_place_bed.setIcon(load_icon("text", size=15))
        self.btn_place_bed.setIconSize(QSize(15, 15))
        self.btn_place_bed.clicked.connect(self.place_standalone_on_bed)
        btn_row.addWidget(self.btn_place_bed, 1)
        sec.add_layout(btn_row)

        root.addWidget(sec)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        self.info_label = QLabel("", self)
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        root.addWidget(self.info_label)

        root.addStretch(1)

    def deactivate(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None
        self.progress_bar.setVisible(False)
        if self.ctx.viewport is not None:
            self.ctx.viewport.set_markers("text_tag_hover", [])
        super().deactivate()

    def on_hover(self, result: PickResult) -> None:
        vp = self.ctx.viewport
        if vp is None:
            return
        if result.hit and result.kind == PickKind.MODEL:
            vp.set_markers("text_tag_hover", [result.pos_xyz], color_rgba=(0.13, 0.78, 0.91, 1.0), size_px=8.0)
        else:
            vp.set_markers("text_tag_hover", [])

    def on_pick(self, result: PickResult) -> None:
        if not result.hit or result.kind != PickKind.MODEL:
            return
        plate = self.ctx.project.active_plate()
        node = plate.get_node(result.node_id) if result.node_id else selected_or_first_node(self.ctx.project)
        if node is None:
            return
        self.apply_text_to_surface(node, result.pos_xyz, result.normal_xyz)

    def place_standalone_on_bed(self) -> ModelNode | None:
        """Create standalone 3D text mesh on the build plate via Qt-free `make_text_mesh`."""
        text = self.text_edit.text().strip()
        if not text:
            self.ctx.set_status("Введите текст маркировки", 3000)
            return None
        size_mm = float(self.height_spin.value())
        depth_mm = float(self.depth_spin.value())
        bold = bool(self.bold_cb.isChecked())

        tm = self.ctx.engine.make_text_mesh(text, size_mm=size_mm, depth_mm=depth_mm, bold=bold)
        if tm is None or len(tm.faces) == 0:
            self.ctx.set_status("Не удалось построить 3D-текст", 3500)
            return None

        plate = self.ctx.project.active_plate()
        node = ModelNode(
            name=f"Текст: {text[:16]}",
            source_mesh=tm,
            transform=world_mesh_to_node_transform(tm),
        )
        self.ctx.undo_stack.push(AddNodeCommand(self.ctx.project, plate.plate_id, node, select=True, label="Добавить 3D-текст"))
        sync_viewport(self.ctx)
        msg = f"3D-текст «{text}» добавлен на стол"
        self.info_label.setText(msg)
        self.ctx.set_status(msg, 3000)
        return node

    def apply_text_to_surface(
        self,
        node: ModelNode,
        pos_xyz: tuple[float, float, float],
        normal_xyz: tuple[float, float, float],
    ) -> JobHandle | None:
        """Build 3D text and emboss/engrave it onto `node` asynchronously via `JobManager`."""
        text = self.text_edit.text().strip()
        if not text:
            self.ctx.set_status("Введите текст маркировки", 3000)
            return None

        plate = self.ctx.project.active_plate()
        plate_id = plate.plate_id
        node_id = node.node_id
        placed = node.placed_mesh().copy()
        start_m = node.world_matrix_f64().copy()
        size_mm = float(self.height_spin.value())
        depth_mm = float(self.depth_spin.value())
        bold = bool(self.bold_cb.isChecked())
        engrave = (self.mode_seg.current_key() == "engrave")
        engine = self.ctx.engine

        def _worker(progress_cb, cancel_flag):
            progress_cb(0.2, "Генерация 3D-текста…")
            raw_text = engine.make_text_mesh(text, size_mm=size_mm, depth_mm=depth_mm, bold=bold)
            if raw_text is None or len(raw_text.faces) == 0:
                return None, False
            oriented = _orient_text_to_surface(raw_text, pos_xyz, normal_xyz, depth_mm, engrave=engrave)
            if cancel_flag is not None and cancel_flag.is_set():
                return None, False

            progress_cb(0.6, "Нанесение на поверхность…")
            mf_model = _try_manifold(placed)
            mf_text = _try_manifold(oriented)
            if mf_model is not None and mf_text is not None:
                res_mf = (mf_model - mf_text) if engrave else (mf_model + mf_text)
                if not res_mf.is_empty():
                    out = res_mf.to_mesh()
                    v = np.asarray(out.vert_properties, dtype=np.float64)[:, :3]
                    f = np.asarray(out.tri_verts, dtype=np.int64)
                    if len(f) > 0:
                        return trimesh.Trimesh(v, f, process=False), True

            # Fallback for non-manifold meshes: concatenate for emboss, or return standalone oriented text
            if not engrave:
                return trimesh.util.concatenate([placed, oriented]), True
            return oriented, False

        def _on_done(payload):
            self._active_job = None
            self.progress_bar.setVisible(False)
            res_mesh, merged_into_model = payload
            if res_mesh is None or len(res_mesh.faces) == 0:
                msg = "Не удалось нанести текст на модель."
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 3500)
                return

            p = self.ctx.project.get_plate(plate_id)
            nd = p.get_node(node_id) if p is not None else None
            if nd is None:
                return
            if not catch_up(nd, start_m, res_mesh):
                msg = "Модель растянули, пока наносился текст, — нанесите его ещё раз"
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return

            if merged_into_model:
                tf = world_mesh_to_node_transform(res_mesh)
                lbl = "Гравировка текста" if engrave else "Выпуклый текст"
                self.ctx.undo_stack.push(
                    ReplaceMeshCommand(
                        self.ctx.project,
                        plate_id,
                        node_id,
                        res_mesh,
                        new_transform=tf,
                        label=lbl,
                    )
                )
            else:
                # Non-manifold engrave fallback: add text mesh as separate node so user sees placement
                tf = world_mesh_to_node_transform(res_mesh)
                t_node = ModelNode(name=f"Текст: {text[:16]}", source_mesh=res_mesh, transform=tf)
                self.ctx.undo_stack.push(
                    AddNodeCommand(self.ctx.project, plate_id, t_node, select=False, label="Добавить текст")
                )

            sync_viewport(self.ctx)
            mode_ru = "Гравировка" if engrave else "Рельефный текст"
            msg = f"{mode_ru} «{text}» применён"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 3500)

        def _on_err(exc: Exception):
            self._active_job = None
            self.progress_bar.setVisible(False)
            msg = f"Ошибка нанесения текста: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4500)

        self.progress_bar.setVisible(True)
        self.info_label.setText("Нанесение 3D-текста…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="3D-текст",
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=lambda: self.progress_bar.setVisible(False),
        )
        return self._active_job
