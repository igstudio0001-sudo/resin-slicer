"""Async 3D Boolean tool (Union / Difference / Intersection) on 2 selected models."""
from __future__ import annotations

import manifold3d as m3d
import numpy as np
import trimesh
from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, JobLane
from slicer.model.scene import ModelNode
from slicer.model.undo import AddNodeCommand, CompositeCommand, RemoveNodeCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow, SegmentedControl
from slicer.ui.tools.prepare._helpers import (
    agree_to_lose_cavities,
    model_state,
    outdated,
    sync_viewport,
    world_mesh_to_node_transform,
)
from slicer.ui.tools.tool_base import ToolBase, ToolContext


def _to_manifold(mesh: trimesh.Trimesh, engine) -> m3d.Manifold | None:
    def _conv(m: trimesh.Trimesh) -> m3d.Manifold | None:
        if len(m.faces) == 0 or len(m.vertices) == 0:
            return None
        try:
            mm = m3d.Mesh(
                vert_properties=np.ascontiguousarray(m.vertices, dtype=np.float32),
                tri_verts=np.ascontiguousarray(m.faces, dtype=np.uint32),
            )
            mm.merge()
            mf = m3d.Manifold(mm)
            if mf.status() == m3d.Error.NoError and not mf.is_empty():
                return mf
        except Exception:
            return None
        return None

    mf = _conv(mesh)
    if mf is not None:
        return mf
    try:
        repaired, _ = engine.repair_mesh(mesh)
        return _conv(repaired)
    except Exception:
        return None


def _from_manifold(mf: m3d.Manifold) -> trimesh.Trimesh | None:
    if mf.is_empty():
        return None
    out = mf.to_mesh()
    verts = np.asarray(out.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(out.tri_verts, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        return None
    return trimesh.Trimesh(verts, faces, process=False)


class BooleanTool(ToolBase):
    """Async CSG Union / Difference / Intersection operating on 2 selected ModelNodes."""

    tool_id = "boolean"
    title = "Булевы операции"
    category = "prepare"
    follows = ("selection_changed", "scene_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self._swapped: bool = False
        self._shown: tuple[str, str] | None = None  # какая пара A и B показана
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        hint = QLabel("Выберите 2 модели на столе для булевой операции (A и B).", self)
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        root.addWidget(hint)

        sec_op = CollapsibleSection("Операция", expanded=True, parent=self)

        self.op_seg = SegmentedControl(
            [
                ("union", "Объединение"),
                ("difference", "Вычитание"),
                ("intersection", "Пересечение"),
            ],
            parent=self,
        )
        sec_op.add_widget(self.op_seg)

        self.row_a = KVRow("Объект A (база)", "—", mono=False, parent=self)
        self.row_b = KVRow("Объект B (инстр.)", "—", mono=False, parent=self)
        sec_op.add_widget(self.row_a)
        sec_op.add_widget(self.row_b)

        self.btn_swap = QPushButton("Поменять местами A ↔ B", self)
        self.btn_swap.clicked.connect(self._swap_operands)
        sec_op.add_widget(self.btn_swap)

        self.keep_orig_cb = QCheckBox("Сохранить исходные модели", self)
        self.keep_orig_cb.setChecked(False)
        sec_op.add_widget(self.keep_orig_cb)

        root.addWidget(sec_op)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_apply = QPushButton("Выполнить операцию", self)
        self.btn_apply.setProperty("accent", True)
        self.btn_apply.setIcon(load_icon("boolean", size=15))
        self.btn_apply.setIconSize(QSize(15, 15))
        self.btn_apply.clicked.connect(self.start_boolean)
        btn_row.addWidget(self.btn_apply, 1)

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

    def activate(self) -> None:
        super().activate()
        self.refresh_operands()

    def deactivate(self) -> None:
        self._cancel_job()
        super().deactivate()

    def _resolve_pair(self) -> tuple[ModelNode, ModelNode] | None:
        plate = self.ctx.project.active_plate()
        sel = plate.selected_nodes()
        if len(sel) < 2:
            return None
        a, b = sel[0], sel[1]
        return (b, a) if self._swapped else (a, b)

    def _swap_operands(self) -> None:
        self._swapped = not self._swapped
        self.refresh_operands()

    def refresh(self) -> None:
        self.refresh_operands()

    def refresh_operands(self) -> None:
        pair = self._resolve_pair()
        ids = (pair[0].node_id, pair[1].node_id) if pair is not None else None
        if ids != self._shown and self._active_job is None:
            self.info_label.clear()  # сообщение было о прежней паре
        self._shown = ids
        if pair is None:
            self.row_a.set_value("Не выбрано", tone="muted")
            self.row_b.set_value("Нужно 2 модели", tone="warn")
        else:
            self.row_a.set_value(pair[0].name, tone="accent")
            self.row_b.set_value(pair[1].name, tone="default")

    def _about(self, *nodes: ModelNode) -> str:
        """Начало сообщения о готовом расчёте: имена моделей, если за это время выбрали другие."""
        now = self._resolve_pair() or ()
        same = {n.node_id for n in now} == {n.node_id for n in nodes}
        return "" if same else f"{' и '.join(n.name for n in nodes)}: "

    def _cancel_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.btn_apply.setEnabled(not busy)
        self.btn_cancel_job.setVisible(busy)
        self.progress_bar.setVisible(busy)
        if busy:
            self.progress_bar.setRange(0, 0)
        else:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)

    def start_boolean(self) -> JobHandle | None:
        """Run Union / Difference / Intersection asynchronously on `JobLane.COMPUTE`."""
        self._cancel_job()
        self.refresh_operands()
        pair = self._resolve_pair()
        if pair is None:
            msg = "Выберите ровно 2 модели для булевой операции."
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 3500)
            return None

        node_a, node_b = pair
        if not agree_to_lose_cavities(self, [node_a, node_b], "Булева операция", "в общей модели"):
            return None
        plate = self.ctx.project.active_plate()
        plate_id = plate.plate_id
        id_a, id_b = node_a.node_id, node_b.node_id
        name_a, name_b = node_a.name, node_b.name
        own_cavity = node_a.own_cavity or node_b.own_cavity
        before = [(n, model_state(n), n.world_matrix_f64().copy()) for n in pair]
        mesh_a = node_a.placed_mesh().copy()
        mesh_b = node_b.placed_mesh().copy()
        op = self.op_seg.current_key() or "union"
        keep_orig = bool(self.keep_orig_cb.isChecked())
        engine = self.ctx.engine

        def _worker(progress_cb, cancel_flag):
            progress_cb(0.2, "Подготовка геометрии (Manifold3D)…")
            mf_a = _to_manifold(mesh_a, engine)
            mf_b = _to_manifold(mesh_b, engine)
            if mf_a is None or mf_b is None:
                raise RuntimeError("Не удалось преобразовать одну из моделей в замкнутый manifold.")
            if cancel_flag is not None and cancel_flag.is_set():
                return None
            progress_cb(0.6, f"Выполняется операция ({op})…")
            if op == "union":
                res_mf = mf_a + mf_b
            elif op == "difference":
                res_mf = mf_a - mf_b
            elif op == "intersection":
                res_mf = mf_a ^ mf_b
            else:
                raise ValueError(f"Unknown boolean op: {op!r}")
            progress_cb(1.0, "Готово")
            return _from_manifold(res_mf)

        def _on_done(result_mesh: trimesh.Trimesh | None):
            self._active_job = None
            self._set_busy(False)
            why = next(filter(None, (outdated(self.ctx, plate_id, n.node_id, state) for n, state, _ in before)), "")
            if not why and not all(np.array_equal(n.world_matrix_f64(), place) for n, _, place in before):
                why = "Модели сдвинули, пока шёл расчёт, — запустите его ещё раз"
            if why:
                msg = self._about(*pair) + why
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return
            if result_mesh is None or len(result_mesh.faces) == 0:
                msg = f"{self._about(*pair)}Результат булевой операции пустой (модели не пересекаются или полностью вычтены)."
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return

            op_ru = {
                "union": "Объединение",
                "difference": "Вычитание",
                "intersection": "Пересечение",
            }.get(op, op)
            tf = world_mesh_to_node_transform(result_mesh)
            new_node = ModelNode(
                name=f"{name_a} ({op_ru})",
                source_mesh=result_mesh,
                transform=tf,
                own_cavity=own_cavity,
            )
            cmds = []
            if not keep_orig:
                cmds.append(RemoveNodeCommand(self.ctx.project, plate_id, [id_a, id_b], label="Удалить исходные"))
            cmds.append(AddNodeCommand(self.ctx.project, plate_id, new_node, select=True, label=op_ru))
            self.ctx.undo_stack.push(CompositeCommand(cmds, label=f"Булева: {op_ru}"))
            sync_viewport(self.ctx)
            self.refresh_operands()
            msg = f"Булева операция «{op_ru}» выполнена ({len(result_mesh.faces)} граней)"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4000)

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            msg = f"{self._about(*pair)}Ошибка булевой операции: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 5000)

        def _on_cancel():
            self._active_job = None
            self._set_busy(False)
            self.info_label.setText("Операция отменена.")

        self._set_busy(True)
        self.info_label.setText(f"Выполняется булева операция: {name_a} и {name_b}…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label=f"Булева ({op})",
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=_on_cancel,
        )
        return self._active_job

    def apply(self) -> None:
        self.start_boolean()
