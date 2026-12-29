"""Mesh Diagnostics, Repair, Quad Remesh (+ Quad OBJ export), Split & Merge tool."""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, JobLane
from slicer.model.contracts import SupportGraph
from slicer.model.scene import ModelNode
from slicer.model.undo import AddNodeCommand, CompositeCommand, RemoveNodeCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.saving import carved_note, file_stem
from slicer.ui.common.widgets import CollapsibleSection, KVRow, LabeledRow
from slicer.ui.tools.prepare._helpers import (
    ReplaceMeshCommand,
    about,
    agree_to_lose_cavities,
    catch_up,
    model_state,
    outdated,
    selected_or_first_node,
    sync_viewport,
    world_mesh_to_node_transform,
)
from slicer.ui.tools.repair.quad_obj import export_quad_obj, print_scale
from slicer.ui.tools.tool_base import ToolBase, ToolContext


_HEALTHY = "Сетка исправна и готова к нарезке."
_CHECKING = "Проверяю сетку…"


def _count_shells(mesh: trimesh.Trimesh) -> int:
    if len(mesh.faces) == 0:
        return 0
    try:
        from slicer.algorithms.mesh_repair import split_shells

        _, ncomp = split_shells(np.asarray(mesh.faces, dtype=np.int64))
        return int(ncomp)
    except Exception:
        return len(mesh.split(only_watertight=False))


def _merged_supports(nodes: list[ModelNode]) -> SupportGraph:
    """Опоры нескольких моделей одним набором. Имена узлов разводятся: у моделей они могут совпадать."""
    standing = [n.supports for n in nodes if not n.supports.is_empty()]
    if not standing:
        return SupportGraph()
    out = SupportGraph(raft=copy.deepcopy(standing[0].raft), profile_name=standing[0].profile_name)
    for k, g in enumerate(standing):
        out.nodes += [replace(s, id=f"{s.id}~{k}") for s in g.nodes]
        out.edges += [replace(e, id=f"{e.id}~{k}", a=f"{e.a}~{k}", b=f"{e.b}~{k}") for e in g.edges]
    return out


class RepairTool(ToolBase):
    """Mesh health analyzer and async repair / Quad Remesh / hole-fill / split / merge suite."""

    tool_id = "repair"
    title = "Ремонт сетки"
    category = "repair"
    follows = ("selection_changed", "scene_changed", "transform_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self.last_health: dict[str, Any] = {}
        self._known: dict[str, dict[str, Any]] = {}  # уже проверенные сетки по их отпечатку
        self._checking = ""  # отпечаток сетки, которая проверяется в фоне
        self._shown: tuple | None = None  # о какой модели и сетке говорит панель
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        # --- Diagnostics ---
        sec_diag = CollapsibleSection("Диагностика сетки", expanded=True, parent=self)
        self.row_model = KVRow("Модель", "—", mono=False, parent=self)
        self.row_open = KVRow("Открытые рёбра", "—", parent=self)
        self.row_nonman = KVRow("Неманифолдные", "—", parent=self)
        self.row_winding = KVRow("Обход нормалей", "—", parent=self)
        self.row_watertight = KVRow("Герметичность", "—", parent=self)
        self.row_shells = KVRow("Оболочки (Shells)", "—", parent=self)
        self.row_faces = KVRow("Грани / Вершины", "—", parent=self)
        for row in (
            self.row_model,
            self.row_open,
            self.row_nonman,
            self.row_winding,
            self.row_watertight,
            self.row_shells,
            self.row_faces,
        ):
            sec_diag.add_widget(row)

        self.btn_analyze = QPushButton("Проверить сетку", self)
        self.btn_analyze.setIcon(load_icon("repair", size=14))
        self.btn_analyze.setIconSize(QSize(14, 14))
        self.btn_analyze.clicked.connect(self.analyze_selected)
        sec_diag.add_widget(self.btn_analyze)
        root.addWidget(sec_diag)

        # --- Auto-repair & mesh ops ---
        sec_ops = CollapsibleSection("Инструменты ремонта", expanded=True, parent=self)

        self.btn_auto_repair = QPushButton("Авторемонт", self)
        self.btn_auto_repair.setProperty("accent", True)
        self.btn_auto_repair.setIcon(load_icon("auto_repair", size=15))
        self.btn_auto_repair.setIconSize(QSize(15, 15))
        self.btn_auto_repair.clicked.connect(self.start_auto_repair)
        sec_ops.add_widget(self.btn_auto_repair)

        grid = QGridLayout()
        grid.setSpacing(3)

        self.btn_fill_holes = QPushButton("Заделать дыры", self)
        self.btn_fill_holes.setIcon(load_icon("fill_holes", size=14))
        self.btn_fill_holes.setIconSize(QSize(14, 14))
        self.btn_fill_holes.clicked.connect(self.start_fill_holes)
        grid.addWidget(self.btn_fill_holes, 0, 0)

        self.btn_flip_normals = QPushButton("Вывернуть нормали", self)
        self.btn_flip_normals.setIcon(load_icon("flip_normals", size=14))
        self.btn_flip_normals.setIconSize(QSize(14, 14))
        self.btn_flip_normals.clicked.connect(self.flip_normals)
        grid.addWidget(self.btn_flip_normals, 0, 1)

        self.btn_split_shells = QPushButton("Разделить оболочки", self)
        self.btn_split_shells.setIcon(load_icon("split", size=14))
        self.btn_split_shells.setIconSize(QSize(14, 14))
        self.btn_split_shells.clicked.connect(self.start_split_shells)
        grid.addWidget(self.btn_split_shells, 1, 0)

        self.btn_merge = QPushButton("Объединить", self)
        self.btn_merge.setIcon(load_icon("merge", size=14))
        self.btn_merge.setIconSize(QSize(14, 14))
        self.btn_merge.clicked.connect(self.merge_selected)
        grid.addWidget(self.btn_merge, 1, 1)

        for b in (self.btn_fill_holes, self.btn_flip_normals, self.btn_split_shells, self.btn_merge):
            b.setStyleSheet("padding: 5px 1px;")
        sec_ops.add_layout(grid)
        root.addWidget(sec_ops)

        # --- Quad Remesh ---
        sec_quad = CollapsibleSection("Quad Remesh (с допуском)", expanded=True, parent=self)

        self.tol_spin = QDoubleSpinBox(self)
        self.tol_spin.setRange(0.005, 0.500)
        self.tol_spin.setSingleStep(0.005)
        self.tol_spin.setDecimals(3)
        self.tol_spin.setValue(0.020)
        self.tol_spin.setSuffix(" мм")
        sec_quad.add_widget(LabeledRow("Допуск точности", self.tol_spin, label_width=115, parent=self))

        q_row = QHBoxLayout()
        q_row.setSpacing(6)
        self.btn_quad_remesh = QPushButton("Quad Remesh", self)
        self.btn_quad_remesh.setIcon(load_icon("remesh", size=15))
        self.btn_quad_remesh.setIconSize(QSize(15, 15))
        self.btn_quad_remesh.clicked.connect(self.start_quad_remesh)
        q_row.addWidget(self.btn_quad_remesh, 1)

        self.btn_export_quad = QPushButton("Quad OBJ…", self)
        self.btn_export_quad.setIcon(load_icon("export", size=14))
        self.btn_export_quad.setIconSize(QSize(14, 14))
        self.btn_export_quad.clicked.connect(self._prompt_export_quad_obj)
        q_row.addWidget(self.btn_export_quad, 0)
        sec_quad.add_layout(q_row)

        root.addWidget(sec_quad)

        # --- Progress & status ---
        prog_row = QHBoxLayout()
        prog_row.setSpacing(6)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        prog_row.addWidget(self.progress_bar, 1)

        self.btn_cancel_job = QPushButton("Стоп", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_job)
        prog_row.addWidget(self.btn_cancel_job, 0)
        root.addLayout(prog_row)

        self.info_label = QLabel("", self)
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        root.addWidget(self.info_label)

        root.addStretch(1)

    def activate(self) -> None:
        super().activate()
        self.analyze_selected()

    def deactivate(self) -> None:
        self._cancel_job()
        super().deactivate()

    def _cancel_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        for btn in (
            self.btn_auto_repair,
            self.btn_quad_remesh,
            self.btn_fill_holes,
            self.btn_flip_normals,
            self.btn_split_shells,
            self.btn_merge,
        ):
            btn.setEnabled(not busy)
        self.btn_cancel_job.setVisible(busy)
        self.progress_bar.setVisible(busy)
        if not busy:
            self.progress_bar.setValue(0)

    def _job_done(self, plate_id: str, node: ModelNode, before: tuple) -> bool:
        """Расчёт кончился, кнопки свободны. `False` — прикладывать его уже не к чему, об этом сказано."""
        self._active_job = None
        self._set_busy(False)
        why = outdated(self.ctx, plate_id, node.node_id, before)
        if why:
            msg = about(self.ctx, node) + why
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4000)
        return not why

    def _state_of(self, node: ModelNode | None) -> tuple | None:
        """Всё, от чего зависит сказанное в панели. Сдвига здесь нет: он ничего не меняет."""
        if node is None:
            return None
        chosen = len(self.ctx.project.active_plate().selected_nodes())
        return node.node_id, node.name, node.mesh_sha256, print_scale(node), chosen

    def refresh(self) -> None:
        """Панель говорит о той модели, на которую подействуют кнопки."""
        node = selected_or_first_node(self.ctx.project)
        if self._state_of(node) == self._shown:
            return
        if node is None or node.mesh_sha256 in self._known:
            self._show_health(node)
        else:
            self._check_in_background(node)

    def analyze_selected(self) -> dict[str, Any]:
        """Run `engine.analyze_mesh` on the selected node and update health readouts."""
        node = selected_or_first_node(self.ctx.project)
        if node is not None:
            self._known[node.mesh_sha256] = self._check(node.source_mesh)
        self._show_health(node)
        return self.last_health

    def _check(self, mesh: trimesh.Trimesh) -> dict[str, Any]:
        return {**self.ctx.engine.analyze_mesh(mesh), "shells": _count_shells(mesh)}

    def _check_in_background(self, node: ModelNode) -> None:
        """Большая сетка проверяется больше секунды: окно на это время не замирает."""
        sha, mesh = node.mesh_sha256, node.source_mesh
        self._shown = self._state_of(node)
        self._clear_rows(node.name, "…")
        if self._active_job is None:
            self.info_label.setText(_CHECKING)
        if self._checking == sha:
            return  # уже проверяется
        self._checking = sha

        def _on_done(health: dict[str, Any]) -> None:
            self._known[sha] = health
            now = selected_or_first_node(self.ctx.project)
            waiting = self.is_active and not self.last_health  # в строках ещё «…»
            if waiting and now is not None and now.mesh_sha256 == sha:
                self._show_health(now, speak=self.info_label.text() == _CHECKING)

        def _on_err(exc: Exception) -> None:
            if self._checking != sha:
                return
            self._checking = ""
            if self.info_label.text() == _CHECKING:
                self.info_label.setText(f"Не удалось проверить сетку: {exc}")

        self.ctx.job_manager.submit(
            JobLane.INTERACTIVE, lambda _progress, _stop: self._check(mesh),
            label="Проверка сетки", coalesce_key="mesh_health", on_finished=_on_done, on_error=_on_err,
        )

    def _clear_rows(self, name: str, value: str) -> None:
        self.last_health = {}
        self.row_model.set_value(name, tone="muted")
        for r in (self.row_open, self.row_nonman, self.row_winding, self.row_watertight, self.row_shells, self.row_faces):
            r.set_value(value, tone="muted")

    def _show_health(self, node: ModelNode | None, speak: bool = True) -> None:
        """Показать уже готовую проверку; `speak` — и вывод под кнопками, если там не идёт речь о расчёте."""
        self._shown = self._state_of(node)
        speak = speak and self._active_job is None
        if node is None:
            self._clear_rows("Не выбрано", "—")
            if speak:
                self.info_label.clear()
            return

        self.last_health = health = dict(self._known[node.mesh_sha256])
        shells = health["shells"]
        self.row_model.set_value(node.name, tone="accent")
        oe = int(health.get("open_edges", 0))
        nm = int(health.get("nonmanifold_edges", 0))
        winding = "Ошибка" if not health.get("winding_ok", True) else "Наизнанку" if health.get("inside_out") else "ОК"
        wt = bool(health.get("watertight", False))
        fc = int(health.get("face_count", len(node.source_mesh.faces)))
        vc = int(health.get("vertex_count", len(node.source_mesh.vertices)))

        self.row_open.set_value(str(oe), tone="ok" if oe == 0 else "danger")
        self.row_nonman.set_value(str(nm), tone="ok" if nm == 0 else "warn")
        self.row_winding.set_value(winding, tone="ok" if winding == "ОК" else "danger")
        self.row_watertight.set_value("Да" if wt else "Нет", tone="ok" if wt else "warn")
        self.row_shells.set_value(str(shells), tone="ok" if shells <= 1 else "accent")
        self.row_faces.set_value(f"{fc:,} / {vc:,}".replace(",", " "))

        if not speak:
            return
        if health.get("needs_repair"):
            self.info_label.setText("Обнаружены дефекты сетки — рекомендуется «Авторемонт».")
        else:
            self.info_label.setText(_HEALTHY)
            if shells > 1 and not node.own_cavity:
                self._warn_thin_walls(node)

    def _warn_thin_walls(self, node: ModelNode) -> None:
        """Предупредить о полостях, которые «Авторемонт» зальёт. На большой модели это около секунды, поэтому в фоне."""
        engine, mesh, scale, health = self.ctx.engine, node.source_mesh, print_scale(node), self.last_health

        def _on_done(found: int) -> None:
            if found and self.last_health is health and self.info_label.text() == _HEALTHY:
                health["thin_cavities"] = found
                self.row_shells.set_value(f"{health['shells']}, тонких полостей: {found}", tone="warn")
                self.info_label.setText(
                    f"Сетка исправна, но есть полости со стенкой тоньше 1 мм: {found}. «Авторемонт» их зальёт."
                )

        self.ctx.job_manager.submit(
            JobLane.INTERACTIVE, lambda _progress, _stop: engine.fill_thin_cavities(mesh, scale)[1],
            label="Толщина стенок", coalesce_key="thin_walls", on_finished=_on_done,
        )

    def start_auto_repair(self) -> JobHandle | None:
        """Run `engine.repair_mesh` asynchronously on `JobLane.COMPUTE`."""
        self._cancel_job()
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            self.ctx.set_status("Нет модели для ремонта", 3000)
            return None

        plate_id = self.ctx.project.active_plate().plate_id
        node_id, before = node.node_id, model_state(node)
        src_copy = node.source_mesh.copy()
        scale, keep_thin = print_scale(node), node.own_cavity
        engine = self.ctx.engine

        def _worker(progress_cb, cancel_flag):
            return engine.repair_mesh(src_copy, progress_cb=progress_cb, scale=scale, keep_thin=keep_thin)

        def _on_done(payload):
            if not self._job_done(plate_id, node, before):
                return
            repaired, rep = payload
            self.ctx.undo_stack.push(
                ReplaceMeshCommand(
                    self.ctx.project,
                    plate_id,
                    node_id,
                    repaired,
                    label="Авторемонт сетки",
                )
            )
            sync_viewport(self.ctx)
            self.analyze_selected()
            summary = about(self.ctx, node) + (rep.get("summary") or "Сетка отремонтирована")
            self.info_label.setText(summary)
            self.ctx.set_status(summary, 4000)

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            msg = f"{about(self.ctx, node)}Ошибка ремонта: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 5000)

        self._set_busy(True)
        self.info_label.setText(f"Выполняется авторемонт: {node.name}…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Авторемонт",
            on_progress=lambda f, m: self.progress_bar.setValue(int(round(f * 100))),
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=lambda: self._set_busy(False),
        )
        return self._active_job

    def start_quad_remesh(self) -> JobHandle | None:
        """Run tolerance-guaranteed Quad Remesh asynchronously on `JobLane.COMPUTE`."""
        self._cancel_job()
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            self.ctx.set_status("Нет модели для Quad Remesh", 3000)
            return None

        plate_id = self.ctx.project.active_plate().plate_id
        node_id, before = node.node_id, model_state(node)
        src_copy = node.source_mesh.copy()
        scale, keep_thin = print_scale(node), node.own_cavity
        tol = float(self.tol_spin.value())
        engine = self.ctx.engine

        def _worker(progress_cb, cancel_flag):
            return engine.quad_remesh(
                src_copy,
                tol=tol,
                progress_cb=progress_cb,
                cancel_flag=cancel_flag,
                scale=scale,
                keep_thin=keep_thin,
            )

        def _on_done(payload):
            if not self._job_done(plate_id, node, before):
                return
            if payload is None:
                self.info_label.setText("Quad Remesh отменён.")
                return
            remeshed, rep = payload
            self.ctx.undo_stack.push(
                ReplaceMeshCommand(
                    self.ctx.project,
                    plate_id,
                    node_id,
                    remeshed,
                    label="Quad Remesh",
                )
            )
            sync_viewport(self.ctx)
            self.analyze_selected()
            nq = len(remeshed.metadata.get("quads", ())) if isinstance(remeshed.metadata, dict) else 0
            msg = f"{about(self.ctx, node)}Quad Remesh завершён: {nq} четырёхугольников (допуск {tol:.3f} мм)"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4500)

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            msg = f"{about(self.ctx, node)}Ошибка Quad Remesh: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 5000)

        self._set_busy(True)
        self.info_label.setText(f"Выполняется Quad Remesh: {node.name}…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Quad Remesh",
            on_progress=lambda f, m: self.progress_bar.setValue(int(round(f * 100))),
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=lambda: self._set_busy(False),
        )
        return self._active_job

    def export_quad_obj(self, path: str | Path) -> str | None:
        """Export currently selected node as Quad OBJ to `path`; `None` - cancelled or failed."""
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            raise ValueError("Нет модели для экспорта")
        named, tol = [(file_stem(node.name), node)], float(self.tol_spin.value())
        summary = None
        try:
            summary = export_quad_obj(self, self.ctx.engine, self.ctx.job_manager, named, path, tol)
            msg = "Экспорт отменён"
            if summary is not None:
                msg = f"Экспортировано в {Path(path).name}: {summary}.{carved_note([node], 'OBJ')}"
        except Exception as exc:  # noqa: BLE001 — нет места, нет прав на папку: сказать, а не промолчать
            msg = f"Ошибка экспорта Quad OBJ: {exc}"
        self.info_label.setText(msg)
        self.ctx.set_status(msg, 4000)
        return summary

    def _prompt_export_quad_obj(self) -> None:
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            self.ctx.set_status("Нет модели для экспорта Quad OBJ", 3000)
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Экспорт Quad OBJ",
            f"{file_stem(node.name)}_quad.obj",
            "Wavefront OBJ (*.obj)",
        )
        if path:
            self.export_quad_obj(path)

    def start_fill_holes(self) -> JobHandle | None:
        """Close open boundary loops asynchronously on `JobLane.COMPUTE`."""
        self._cancel_job()
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            return None

        plate_id = self.ctx.project.active_plate().plate_id
        node_id, before = node.node_id, model_state(node)
        src_copy = node.source_mesh.copy()

        def _worker(progress_cb, cancel_flag):
            from slicer.algorithms.mesh_repair import boundary_loops, cap_loops, edge_table

            progress_cb(0.25, "Поиск открытых контуров…")
            mesh = src_copy.copy()
            mesh.merge_vertices()
            trimesh.repair.fill_holes(mesh)
            if not mesh.is_watertight:
                progress_cb(0.6, "Заделка сложных отверстий…")
                V = np.asarray(mesh.vertices, dtype=np.float64)
                F = np.asarray(mesh.faces, dtype=np.int64)
                centers, caps = cap_loops(V, boundary_loops(F))
                if len(caps):
                    mesh = trimesh.Trimesh(np.vstack([V, centers]), np.vstack([F, caps]), process=False)
            progress_cb(1.0, "Готово")
            return mesh, int((edge_table(mesh.faces)[3] == 1).sum())

        def _on_done(result: tuple[trimesh.Trimesh, int]):
            filled, still_open = result
            if not self._job_done(plate_id, node, before):
                return
            self.ctx.undo_stack.push(
                ReplaceMeshCommand(
                    self.ctx.project,
                    plate_id,
                    node_id,
                    filled,
                    label="Заделать дыры",
                )
            )
            sync_viewport(self.ctx)
            self.analyze_selected()
            msg = "Открытые контуры заделаны"
            if still_open:
                msg = f"Закрыто не всё, открытых краёв осталось: {still_open}. Попробуйте «Авторемонт»"
            msg = f"{about(self.ctx, node)}{msg}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 3500)

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            msg = f"{about(self.ctx, node)}Ошибка заделки дыр: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4500)

        self._set_busy(True)
        self.info_label.setText(f"Заделка открытых отверстий: {node.name}…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Заделать дыры",
            on_progress=lambda f, m: self.progress_bar.setValue(int(round(f * 100))),
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=lambda: self._set_busy(False),
        )
        return self._active_job

    def flip_normals(self) -> bool:
        """Invert triangle winding / normals of selected model (undoable)."""
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            return False
        plate_id = self.ctx.project.active_plate().plate_id
        flipped = node.source_mesh.copy()
        flipped.invert()
        self.ctx.undo_stack.push(
            ReplaceMeshCommand(
                self.ctx.project,
                plate_id,
                node.node_id,
                flipped,
                label="Вывернуть нормали",
            )
        )
        sync_viewport(self.ctx)
        self.analyze_selected()
        self.info_label.setText("Нормали модели вывернуты.")
        self.ctx.set_status("Нормали вывернуты", 3000)
        return True

    def start_split_shells(self) -> JobHandle | None:
        """Split disconnected shells into separate `ModelNode`s asynchronously via `JobManager`."""
        self._cancel_job()
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            return None

        plate_id = self.ctx.project.active_plate().plate_id
        node_id, before = node.node_id, model_state(node)
        node_name = node.name
        had_supports = not node.supports.is_empty()
        placed, start_m = node.placed_mesh().copy(), node.world_matrix_f64().copy()

        def _worker(progress_cb, cancel_flag):
            progress_cb(0.3, "Разделение связных оболочек…")
            parts = placed.split(only_watertight=False)
            progress_cb(1.0, "Готово")
            return parts

        def _on_done(parts: list[trimesh.Trimesh]):
            if not self._job_done(plate_id, node, before):
                return
            if not parts or len(parts) <= 1:
                msg = f"{about(self.ctx, node)}Модель состоит из одной связной оболочки — разделять нечего."
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 3500)
                return

            plate = self.ctx.project.get_plate(plate_id)
            if not all(catch_up(plate.get_node(node_id), start_m, part) for part in parts):
                msg = f"{about(self.ctx, node)}Модель растянули, пока она делилась, — разделите её ещё раз"
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 4000)
                return

            cmds = [RemoveNodeCommand(self.ctx.project, plate_id, [node_id], label="Удалить исходную")]
            new_ids: list[str] = []
            for idx, part in enumerate(parts, start=1):
                if len(part.faces) == 0:
                    continue
                tf = world_mesh_to_node_transform(part)
                new_node = ModelNode(name=f"{node_name} (оболочка {idx})", source_mesh=part, transform=tf)
                new_ids.append(new_node.node_id)
                cmds.append(AddNodeCommand(self.ctx.project, plate_id, new_node, select=False, label="Добавить оболочку"))

            self.ctx.undo_stack.push(CompositeCommand(cmds, label=f"Разделить оболочки ({len(new_ids)})"))
            plate.select(new_ids, replace=True)
            self.ctx.project.signals.selection_changed.emit(sorted(plate.selected_ids))
            sync_viewport(self.ctx)
            self.analyze_selected()
            msg = f"Модель разделена на части: {len(new_ids)}" + (". Опоры сняты — расставьте их заново" if had_supports else "")
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4000)

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            msg = f"{about(self.ctx, node)}Ошибка разделения оболочек: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4500)

        self._set_busy(True)
        self.info_label.setText(f"Разделение оболочек: {node.name}…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Разделить оболочки",
            on_progress=lambda f, m: self.progress_bar.setValue(int(round(f * 100))),
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=lambda: self._set_busy(False),
        )
        return self._active_job

    def merge_selected(self) -> ModelNode | None:
        """Merge >= 2 selected nodes into a single combined `ModelNode` (undoable)."""
        plate = self.ctx.project.active_plate()
        sel = plate.selected_nodes()
        if len(sel) < 2:
            msg = "Выберите минимум 2 модели для объединения."
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 3500)
            return None

        if any(n.supports_delta() is not None for n in sel):
            msg = "Опоры ещё перестраиваются после поворота — объедините модели через пару секунд"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 3500)
            return None

        if not agree_to_lose_cavities(self, sel, "Объединить модели", "при объединении"):
            return None

        meshes = [n.placed_mesh() for n in sel]
        merged = trimesh.util.concatenate(meshes)
        tf = world_mesh_to_node_transform(merged)
        new_node = ModelNode(
            name=f"{sel[0].name} + {len(sel) - 1}",
            source_mesh=merged,
            transform=tf,
            supports=_merged_supports(sel),
            supports_stale=any(n.supports_stale for n in sel),
            own_cavity=any(n.own_cavity for n in sel),
        )
        cmds = [
            RemoveNodeCommand(self.ctx.project, plate.plate_id, [n.node_id for n in sel], label="Удалить исходные"),
            AddNodeCommand(self.ctx.project, plate.plate_id, new_node, select=True, label="Объединить модели"),
        ]
        self.ctx.undo_stack.push(CompositeCommand(cmds, label="Объединить модели"))
        sync_viewport(self.ctx)
        self.analyze_selected()
        msg = f"Объединено моделей: {len(sel)} → {new_node.name}"
        self.info_label.setText(msg)
        self.ctx.set_status(msg, 3500)
        return new_node
