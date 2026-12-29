"""Async multi-objective Auto-Orientation tool with live candidate preview & TransformCommand."""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.auto_orient import poses_on_bed
from slicer.engine.contracts import AutoOrientResult, JobHandle, JobLane
from slicer.model.contracts import Transform
from slicer.model.scene import ModelNode
from slicer.model.undo import TransformCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, LabeledRow, SliderSpin
from slicer.ui.tools.prepare._helpers import selected_or_first_node, sync_viewport
from slicer.ui.tools.tool_base import ToolBase, ToolContext


class AutoOrientTool(ToolBase):
    """Multi-objective Auto-Orientation optimizer running asynchronously on `JobLane.COMPUTE`."""

    tool_id = "auto_orient"
    title = "Авто-ориентация"
    category = "prepare"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self._target_node_id: str = ""
        self._target_plate_id: str = ""
        self._original_tf: Transform | None = None
        self._results: list[AutoOrientResult] = []
        self._preview_applied: bool = False
        self._summary: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # --- Parameters ---
        sec_params = CollapsibleSection("Параметры оптимизации", expanded=True, parent=self)

        self.candidates_spin = QSpinBox(self)
        self.candidates_spin.setRange(12, 256)
        self.candidates_spin.setSingleStep(12)
        self.candidates_spin.setValue(48)
        sec_params.add_widget(LabeledRow("Кандидатов", self.candidates_spin, label_width=120, parent=self))

        self.angle_spin = SliderSpin(20.0, 75.0, 45.0, step=1.0, decimals=0, suffix="°", parent=self)
        sec_params.add_widget(LabeledRow("Угол нависания", self.angle_spin, label_width=120, parent=self))

        self.w_overhang = SliderSpin(0.0, 5.0, 1.0, step=0.1, decimals=2, parent=self)
        sec_params.add_widget(LabeledRow("Вес нависаний", self.w_overhang, label_width=120, parent=self))

        self.w_peel = SliderSpin(0.0, 5.0, 0.35, step=0.05, decimals=2, parent=self)
        sec_params.add_widget(LabeledRow("Вес отрыва (FEP)", self.w_peel, label_width=120, parent=self))

        self.w_height = SliderSpin(0.0, 5.0, 0.25, step=0.05, decimals=2, parent=self)
        sec_params.add_widget(LabeledRow("Вес высоты Z", self.w_height, label_width=120, parent=self))

        run_row = QHBoxLayout()
        run_row.setSpacing(6)
        self.btn_compute = QPushButton("Подобрать ориентацию", self)
        self.btn_compute.setProperty("accent", True)
        self.btn_compute.setIcon(load_icon("auto_orient", size=15))
        self.btn_compute.setIconSize(QSize(15, 15))
        self.btn_compute.clicked.connect(self.start_compute)
        run_row.addWidget(self.btn_compute, 1)

        self.btn_cancel_job = QPushButton("Стоп", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_job)
        run_row.addWidget(self.btn_cancel_job, 0)
        sec_params.add_layout(run_row)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        sec_params.add_widget(self.progress_bar)

        root.addWidget(sec_params)

        # --- Results list ---
        sec_res = CollapsibleSection("Лучшие варианты", expanded=True, parent=self)
        self.results_list = QListWidget(self)
        self.results_list.setMinimumHeight(140)
        self.results_list.currentRowChanged.connect(self._on_candidate_selected)
        sec_res.add_widget(self.results_list)

        self.info_label = QLabel("Выберите модель и нажмите «Подобрать ориентацию».", self)
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        sec_res.add_widget(self.info_label)

        act_row = QHBoxLayout()
        act_row.setSpacing(6)
        self.btn_apply = QPushButton("Применить", self)
        self.btn_apply.setProperty("accent", True)
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self.apply)
        act_row.addWidget(self.btn_apply, 1)

        self.btn_revert = QPushButton("Сбросить", self)
        self.btn_revert.setEnabled(False)
        self.btn_revert.clicked.connect(self.revert_preview)
        act_row.addWidget(self.btn_revert, 0)
        sec_res.add_layout(act_row)

        root.addWidget(sec_res)
        root.addStretch(1)

    def deactivate(self) -> None:
        self._cancel_job()
        self.revert_preview()
        super().deactivate()

    def _cancel_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.btn_compute.setEnabled(not busy)
        self.btn_cancel_job.setVisible(busy)
        self.progress_bar.setVisible(busy)
        if not busy:
            self.progress_bar.setValue(0)

    def start_compute(self) -> JobHandle | None:
        """Launch async auto-orient search on `JobLane.COMPUTE`."""
        self._cancel_job()
        self.revert_preview()

        node = selected_or_first_node(self.ctx.project)
        if node is None:
            self.ctx.set_status("Нет модели для авто-ориентации", 3000)
            return None
        if node.locked:
            self.ctx.set_status("Модель закреплена: сначала снимите замок в списке моделей", 5000)
            return None

        plate = self.ctx.project.active_plate()
        self._target_node_id = node.node_id
        self._target_plate_id = plate.plate_id
        self._original_tf = copy.deepcopy(node.transform)
        self._preview_applied = False
        self._results.clear()
        self.results_list.clear()
        self.btn_apply.setEnabled(False)
        self.btn_revert.setEnabled(False)

        # Copy scaled source geometry (without rotation) for thread-safe computation
        tf = node.transform
        sx = (-1.0 if tf.mirror_xyz[0] else 1.0) * (tf.scale_pct_xyz[0] / 100.0)
        sy = (-1.0 if tf.mirror_xyz[1] else 1.0) * (tf.scale_pct_xyz[1] / 100.0)
        sz = (-1.0 if tf.mirror_xyz[2] else 1.0) * (tf.scale_pct_xyz[2] / 100.0)
        verts = np.asarray(node.source_mesh.vertices, dtype=np.float64) * np.array([sx, sy, sz], dtype=np.float64)
        faces = np.asarray(node.source_mesh.faces, dtype=np.int64).copy()

        candidates = int(self.candidates_spin.value())
        angle_deg = float(self.angle_spin.value())
        w_ov = float(self.w_overhang.value())
        w_peel = float(self.w_peel.value())
        w_h = float(self.w_height.value())
        engine = self.ctx.engine
        width, depth, height = self.ctx.project.printer.size_xyz
        room = (width, depth, height - tf.lift_mm - tf.pos_xyz[2])

        def _worker(progress_cb, cancel_flag):
            ranked = engine.auto_orient(
                verts,
                faces,
                candidates=candidates,
                overhang_angle_deg=angle_deg,
                w_overhang=w_ov,
                w_suction=w_peel,
                w_height=w_h,
                progress_cb=progress_cb,
                cancel_flag=cancel_flag,
            )
            return poses_on_bed(verts, ranked, room), len(ranked)

        self._set_busy(True)
        self.info_label.setText("Идёт поиск оптимальной ориентации…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Авто-ориентация",
            on_progress=self._on_progress,
            on_finished=self._on_finished,
            on_error=self._on_error,
            on_cancelled=self._on_cancelled,
        )
        return self._active_job

    def _on_progress(self, frac: float, msg: str) -> None:
        self.progress_bar.setValue(int(round(frac * 100)))
        if msg:
            self.info_label.setText(msg)

    def _say(self, msg: str) -> None:
        """Сообщение под списком и в строке состояния: список длинный, и подпись под ним видна только после прокрутки."""
        self.info_label.setText(msg)
        self.ctx.set_status(msg, 5000)

    def _on_finished(self, found: tuple[list[tuple[int, AutoOrientResult]], int]) -> None:
        self._active_job = None
        self._set_busy(False)
        poses, tried = found
        node = self._get_target_node()
        if node is None:
            return
        now, start = node.transform, self._original_tf
        if (now.scale_pct_xyz, now.mirror_xyz) != (start.scale_pct_xyz, start.mirror_xyz):
            self._say("Модель изменили, пока шёл подбор. Запустите его ещё раз.")
            return
        self._original_tf = copy.deepcopy(now)  # пока шёл подбор, модель могли подвинуть
        self._results = [res for _i, res in poses]

        if not self._results:
            self._say(f"Ни одно из положений ({tried}) не влезает на стол, модель оставлена как стояла.")
            return
        self._summary = f"Найдено вариантов: {len(self._results)}."
        if poses[0][0]:
            self._summary += f" Положений получше, но не для этого стола: {poses[0][0]}."

        for idx, res in enumerate(self._results):
            rx, ry, rz = res.rot_deg_xyz
            text = (
                f"#{idx + 1} · Навис. {res.overhang_area_mm2:.1f} мм² · "
                f"Отрыв {res.suction_score:.1f} · H={res.height_mm:.1f} мм "
                f"({rx:.0f}°, {ry:.0f}°, {rz:.0f}°)"
            )
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.results_list.addItem(item)

        self.btn_apply.setEnabled(True)
        self.btn_revert.setEnabled(True)
        self.results_list.setCurrentRow(0)

    def _on_error(self, exc: Exception) -> None:
        self._active_job = None
        self._set_busy(False)
        self._say(f"Ошибка авто-ориентации: {exc}")

    def _on_cancelled(self) -> None:
        self._active_job = None
        self._set_busy(False)
        self.info_label.setText("Расчёт отменён.")

    def _get_target_node(self):
        plate = self.ctx.project.get_plate(self._target_plate_id)
        if plate is None:
            return None
        return plate.get_node(self._target_node_id)

    def _placed(self, node: ModelNode, cand: AutoOrientResult) -> tuple[Transform, str]:
        """Положение `cand` на том же месте стола, а если там тесно — рядом. И что сказать об этом."""
        node.set_transform(copy.deepcopy(self._original_tf))  # тесно ли, решается по прежнему месту
        tf = replace(self._original_tf, rot_deg_xyz=tuple(float(a) for a in cand.rot_deg_xyz))
        turned = ModelNode(name=node.name, source_mesh=node.source_mesh, mesh_sha256=node.mesh_sha256, transform=tf)
        plate = self.ctx.project.get_plate(self._target_plate_id)
        dx, dy, crowded = plate.place_after_turn(node, [turned.bbox()], self.ctx.project.printer)
        note = ""
        if crowded:
            note = " Свободного места на столе нет, модели пересекаются: нужна авто-расстановка."
        elif np.hypot(dx, dy) > 1e-6:
            note = " Модель сдвинута: на прежнем месте тесно."
        x, y, z = tf.pos_xyz
        return replace(tf, pos_xyz=(x + dx, y + dy, z)), note

    def _on_candidate_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._results) or self._original_tf is None:
            return
        node = self._get_target_node()
        if node is None:
            return
        preview_tf, note = self._placed(node, self._results[row])
        node.set_transform(preview_tf)
        self._preview_applied = True
        self._say(f"{self._summary} Предпросмотр варианта #{row + 1}.{note}")
        sync_viewport(self.ctx)

    def revert_preview(self) -> None:
        if not self._preview_applied or self._original_tf is None:
            return
        node = self._get_target_node()
        if node is not None:
            node.set_transform(copy.deepcopy(self._original_tf))
            sync_viewport(self.ctx)
        self._preview_applied = False

    def apply(self) -> None:
        """Commit currently previewed orientation via undoable `TransformCommand`."""
        row = self.results_list.currentRow()
        if row < 0 or row >= len(self._results) or self._original_tf is None:
            return
        node = self._get_target_node()
        if node is None:
            return
        after_tf, note = self._placed(node, self._results[row])  # модель при этом возвращается на прежнее место
        self._preview_applied = False

        self.ctx.undo_stack.push(
            TransformCommand(
                self.ctx.project,
                self._target_plate_id,
                {node.node_id: self._original_tf},
                {node.node_id: after_tf},
                label="Авто-ориентация",
            )
        )
        self._original_tf = copy.deepcopy(after_tf)
        sync_viewport(self.ctx)
        self._say(f"Применён вариант #{row + 1}.{note}")
