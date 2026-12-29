"""Post-Slice Islands Inspector with layer navigation (◀ / ▶), 3D markers & async Support All."""
from __future__ import annotations

import copy

import numpy as np
from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, JobLane, hole_specs
from slicer.engine.slice_state import models_unchanged
from slicer.engine.support_builder import support_islands
from slicer.model.contracts import ISLAND_SAFE_MM, IslandHit, SupportGraph
from slicer.model.undo import CompositeCommand, SupportsCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow
from slicer.ui.tools.prepare._helpers import sync_viewport
from slicer.ui.tools.tool_base import ToolBase, ToolContext

_ISLAND_RED_RGBA = (1.0, 0.18, 0.39, 1.0)
_ISLAND_FOCUS_RGBA = (1.0, 0.80, 0.15, 1.0)


class IslandsTool(ToolBase):
    """Groups post-slice `IslandHit`s by layer, jumps with ◀ / ▶, and supports all asynchronously."""

    tool_id = "islands"
    title = "Островки (после нарезки)"
    category = "analysis"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None
        self._all: list[IslandHit] = []
        self._by_layer: dict[int, list[IslandHit]] = {}
        self._layer_indices: list[int] = []
        self._current_layer_pos: int = -1
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        sec_sum = CollapsibleSection("Сводка островков", expanded=True, parent=self)
        self.row_total = KVRow("Всего островков", "0", parent=self)
        self.row_danger = KVRow("Из них опасных", "0", parent=self)
        self.row_layers = KVRow("Слоёв в списке", "0", parent=self)
        sec_sum.add_widget(self.row_total)
        sec_sum.add_widget(self.row_danger)
        sec_sum.add_widget(self.row_layers)

        self.cb_small = QCheckBox("Показывать и мелкие", self)
        self.cb_small.setToolTip(
            f"Мелкий остров висит не дольше {ISLAND_SAFE_MM:g} мм и сам срастается с деталью —\n"
            "опора ему обычно не нужна, а след на поверхности от неё останется."
        )
        self.cb_small.toggled.connect(lambda _on: self._refill())
        sec_sum.add_widget(self.cb_small)

        # Layer jump navigator ◀ / ▶
        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.btn_prev = QPushButton("◀", self)
        self.btn_prev.setFixedWidth(36)
        self.btn_prev.setToolTip("Предыдущий слой с островками")
        self.btn_prev.clicked.connect(self.prev_layer)
        nav_row.addWidget(self.btn_prev, 0)

        self.layer_label = QLabel("Слой — / —", self)
        self.layer_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.layer_label.setProperty("mono", True)
        nav_row.addWidget(self.layer_label, 1)

        self.btn_next = QPushButton("▶", self)
        self.btn_next.setFixedWidth(36)
        self.btn_next.setToolTip("Следующий слой с островками")
        self.btn_next.clicked.connect(self.next_layer)
        nav_row.addWidget(self.btn_next, 0)
        sec_sum.add_layout(nav_row)

        root.addWidget(sec_sum)

        # Grouped tree
        sec_tree = CollapsibleSection("Список по слоям", expanded=True, parent=self)
        self.tree = QTreeWidget(self)
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumHeight(160)
        self.tree.itemClicked.connect(self._on_tree_clicked)
        sec_tree.add_widget(self.tree)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_support_all = QPushButton("Подпереть все острова", self)
        self.btn_support_all.setProperty("accent", True)
        self.btn_support_all.setIcon(load_icon("support_auto", size=15))
        self.btn_support_all.setIconSize(QSize(15, 15))
        self.btn_support_all.clicked.connect(self.start_support_all)
        btn_row.addWidget(self.btn_support_all, 1)

        self.btn_cancel_job = QPushButton("Стоп", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_job)
        btn_row.addWidget(self.btn_cancel_job, 0)
        sec_tree.add_layout(btn_row)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        sec_tree.add_widget(self.progress_bar)

        self.info_label = QLabel("", self)
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        sec_tree.add_widget(self.info_label)

        root.addWidget(sec_tree)
        root.addStretch(1)

    def activate(self) -> None:
        super().activate()
        self.refresh_from_slice_stack()

    def deactivate(self) -> None:
        self._cancel_job()
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_markers("islands", [])
            vp.set_markers("island_focus", [])
            vp.set_clip_z(None)
        super().deactivate()

    def _cancel_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None
        self._set_busy(False)

    def _set_busy(self, busy: bool) -> None:
        self.btn_support_all.setEnabled(not busy and bool(self._layer_indices))
        self.btn_cancel_job.setVisible(busy)
        self.progress_bar.setVisible(busy)
        if not busy:
            self.progress_bar.setValue(0)

    def refresh_from_slice_stack(self) -> int:
        """Load `IslandHit`s from the active plate's `SliceStack` and group them by layer."""
        stack = self.ctx.project.get_slice_stack()
        islands: list[IslandHit] = list(stack.islands) if stack is not None else []
        self.set_islands(islands)
        return len(islands)

    def set_islands(self, islands: list[IslandHit]) -> None:
        """Populate tree grouped by layer and place 3D red markers in viewport."""
        self._all = list(islands)
        self._refill()

    def _refill(self) -> None:
        self.tree.clear()
        self._by_layer.clear()
        shown = [h for h in self._all if h.dangerous or self.cb_small.isChecked()]
        for hit in shown:
            self._by_layer.setdefault(int(hit.layer_index), []).append(hit)

        self._layer_indices = sorted(self._by_layer.keys())
        self._current_layer_pos = 0 if self._layer_indices else -1

        danger = sum(h.dangerous for h in self._all)
        n_layers = len(self._layer_indices)
        self.row_total.set_value(str(len(self._all)))
        self.row_danger.set_value(str(danger), tone="danger" if danger else "ok")
        self.row_layers.set_value(str(n_layers))
        what = "все" if self.cb_small.isChecked() else "опасные"
        self.btn_support_all.setText(f"Подпереть {what} ({len(shown)})" if shown else "Подпереть острова")

        for lidx in self._layer_indices:
            hits = self._by_layer[lidx]
            z_mm = hits[0].z_mm
            parent_item = QTreeWidgetItem([f"Слой {lidx} (Z = {z_mm:.2f} мм) — {len(hits)} шт."])
            parent_item.setData(0, Qt.ItemDataRole.UserRole, ("layer", lidx, None))
            for hi, hit in enumerate(hits):
                x, y = hit.centroid_xy_mm
                hangs = "" if hit.float_mm is None else f" · висит {hit.float_mm:.2f} мм"
                child = QTreeWidgetItem([f"({x:.1f}, {y:.1f}) мм · {hit.area_mm2:.2f} мм²{hangs}"])
                child.setData(0, Qt.ItemDataRole.UserRole, ("hit", lidx, hi))
                parent_item.addChild(child)
            self.tree.addTopLevelItem(parent_item)
        self.tree.expandAll()

        has_any = bool(self._layer_indices)
        self.btn_prev.setEnabled(has_any)
        self.btn_next.setEnabled(has_any)
        self.btn_support_all.setEnabled(has_any and self._active_job is None)

        if has_any:
            self.jump_to_layer_pos(0)
            self.info_label.setText(f"В списке {len(shown)} островков на {n_layers} слоях.")
        else:
            self.layer_label.setText("Слой — / —")
            if self.ctx.viewport is not None:
                self.ctx.viewport.set_markers("islands", [])
                self.ctx.viewport.set_markers("island_focus", [])
            if self._all:
                self.info_label.setText(
                    f"Опасных островков нет. Мелких {len(self._all)}: они сами срастаются с деталью, опоры не нужны."
                )
            elif self.ctx.project.get_slice_stack() is None:
                self.info_label.setText("Островки ищутся по слоям: сначала нарежьте модель.")
            else:
                self.info_label.setText("Островков нет: каждому слою есть за что держаться.")

    def jump_to_layer_pos(self, pos: int) -> None:
        if not self._layer_indices:
            return
        pos = max(0, min(len(self._layer_indices) - 1, int(pos)))
        self._current_layer_pos = pos
        lidx = self._layer_indices[pos]
        hits = self._by_layer[lidx]
        z_mm = float(hits[0].z_mm)

        self.layer_label.setText(f"Слой {lidx} ({pos + 1}/{len(self._layer_indices)})")
        pts = [(float(h.centroid_xy_mm[0]), float(h.centroid_xy_mm[1]), float(h.z_mm)) for h in hits]
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_clip_z(z_mm)
            vp.set_markers("islands", pts, color_rgba=_ISLAND_RED_RGBA, size_px=10.0)
            vp.set_markers("island_focus", [], color_rgba=_ISLAND_FOCUS_RGBA, size_px=14.0)

        top_item = self.tree.topLevelItem(pos)
        if top_item is not None:
            self.tree.setCurrentItem(top_item)

    def prev_layer(self) -> None:
        if not self._layer_indices:
            return
        nxt = (self._current_layer_pos - 1) % len(self._layer_indices)
        self.jump_to_layer_pos(nxt)

    def next_layer(self) -> None:
        if not self._layer_indices:
            return
        nxt = (self._current_layer_pos + 1) % len(self._layer_indices)
        self.jump_to_layer_pos(nxt)

    def _on_tree_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        data = item.data(0, Qt.ItemDataRole.UserRole)
        if not data:
            return
        kind, lidx, hit_idx = data
        if lidx in self._layer_indices:
            self.jump_to_layer_pos(self._layer_indices.index(lidx))
        if kind == "hit" and hit_idx is not None:
            hit = self._by_layer[lidx][hit_idx]
            pt = (float(hit.centroid_xy_mm[0]), float(hit.centroid_xy_mm[1]), float(hit.z_mm))
            if self.ctx.viewport is not None:
                self.ctx.viewport.set_markers("island_focus", [pt], color_rgba=_ISLAND_FOCUS_RGBA, size_px=14.0)

    def start_support_all(self) -> JobHandle | None:
        """Asynchronously add manual supports to every detected island via `JobManager`."""
        self._cancel_job()
        all_hits = [h for lidx in self._layer_indices for h in self._by_layer[lidx]]
        if not all_hits:
            self.ctx.set_status("Нет островков для добавления поддержек", 3000)
            return None

        if self.ctx.project.get_slice_stack() is not None and not models_unchanged(self.ctx.project):
            self.ctx.set_status("Модель сдвинута или изменена после нарезки — сначала нарежьте заново", 5000)
            return None

        plate = self.ctx.project.active_plate()
        visible = [n for n in plate.nodes if n.visible and not n.locked]
        if not visible:
            self.ctx.set_status("Нет доступных моделей на столе", 3000)
            return None

        plate_id = plate.plate_id
        profile = copy.deepcopy(self.ctx.project.support_profile)

        stack = self.ctx.project.get_slice_stack()
        heights = list(getattr(stack, "layer_heights_mm", None) or ())
        layer_h = float(heights[0]) if heights else float(self.ctx.project.settings.layer_height_mm)

        models: dict[str, tuple[np.ndarray, np.ndarray, SupportGraph]] = {}
        for nd in visible:
            placed = nd.placed_mesh()
            graph = profile.empty_graph() if nd.supports.is_empty() else copy.deepcopy(nd.supports)
            models[nd.node_id] = (
                np.asarray(placed.vertices, dtype=np.float64).copy(),
                np.asarray(placed.faces, dtype=np.int64).copy(),
                graph,
            )

        holes = {nd.node_id: hole_specs(nd) for nd in visible}

        def _worker(progress_cb, cancel_flag):
            return support_islands(
                models, all_hits, layer_h, profile, progress_cb=progress_cb, cancel_flag=cancel_flag, holes=holes
            )

        def _on_done(payload: tuple[dict[str, SupportGraph], int, dict[str, int]]):
            updated_graphs, n_placed, reasons = payload
            self._active_job = None
            self._set_busy(False)
            failed = "; ".join(f"{k} — {v}" for k, v in reasons.items())
            if not updated_graphs:
                msg = "Опоры под острова не поставлены" + (f": {failed}" if failed else "")
                self.info_label.setText(msg)
                self.ctx.set_status(msg, 5000)
                return
            p = self.ctx.project.get_plate(plate_id)
            if p is None:
                return
            cmds = []
            for nid, new_graph in updated_graphs.items():
                nd = p.get_node(nid)
                if nd is None:
                    continue
                cmds.append(
                    SupportsCommand(
                        self.ctx.project,
                        plate_id,
                        nid,
                        before=nd.supports,
                        after=new_graph,
                        after_stale=False,
                        label="Подпереть островки",
                    )
                )
            if cmds:
                if len(cmds) == 1:
                    self.ctx.undo_stack.push(cmds[0])
                else:
                    self.ctx.undo_stack.push(CompositeCommand(cmds, label="Подпереть все острова"))
                sync_viewport(self.ctx)
            msg = f"Под островки поставлено опор: {n_placed}. Нарежьте заново, чтобы проверить"
            if failed:
                msg += f". Без опоры: {failed}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 4000)

        def _on_err(exc: Exception):
            self._active_job = None
            self._set_busy(False)
            msg = f"Ошибка поддержки островков: {exc}"
            self.info_label.setText(msg)
            self.ctx.set_status(msg, 5000)

        self._set_busy(True)
        self.info_label.setText(f"Добавление поддержек для {len(all_hits)} островков…")
        self._active_job = self.ctx.job_manager.submit(
            JobLane.COMPUTE,
            _worker,
            label="Подпереть все острова",
            on_progress=lambda f, m: self.progress_bar.setValue(int(round(f * 100))),
            on_finished=_on_done,
            on_error=_on_err,
            on_cancelled=lambda: self._set_busy(False),
        )
        return self._active_job
