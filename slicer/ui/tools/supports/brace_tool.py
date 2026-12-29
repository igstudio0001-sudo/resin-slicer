"""Cross-Bracing tool (`SupportsBraceTool`) for standalone pillars AND merged tree trunks."""
from __future__ import annotations

import copy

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
from slicer.engine.support_builder import add_tree_and_pillar_braces, drop_blockers
from slicer.model.contracts import SupportGraph
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, LabeledRow, SliderSpin
from slicer.ui.tools.tool_base import ToolBase, ToolContext

from ._common import (
    active_plate,
    clear_braces_in_graph,
    commit_support_graph,
    current_profile,
    kind_str,
    node_mesh_arrays,
    submit_compute_job,
    target_node,
)
from .support_center import SupportSchematicWidget


class SupportsBraceTool(ToolBase):
    """Async cross-brace generator & cleaner (`tool_id='support_brace'`)."""

    tool_id = "support_brace"
    title = "Поперечные связи"
    category = "supports"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        prof = current_profile(ctx)
        self.schematic = SupportSchematicWidget("brace", prof, self)
        root.addWidget(self.schematic)

        sec = CollapsibleSection("Параметры связей", expanded=True, parent=self)
        self.sp_start = SliderSpin(0.5, 50.0, prof.brace_start, step=0.5, decimals=1, suffix=" мм")
        self.sp_dz = SliderSpin(0.5, 20.0, prof.brace_dz, step=0.5, decimals=1, suffix=" мм")
        self.sp_xy = SliderSpin(4.0, 80.0, prof.brace_xy, step=1.0, decimals=0, suffix=" мм")
        self.sp_diam = SliderSpin(0.3, 3.0, prof.brace_d, step=0.05, decimals=2, suffix=" мм")
        self.cb_replace = QCheckBox("Заменить существующие связи", sec)
        self.cb_replace.setChecked(True)

        for sp in (self.sp_start, self.sp_dz, self.sp_xy, self.sp_diam):
            sp.value_changed.connect(self._update_schematic)

        sec.add_widget(LabeledRow("Высота старта:", self.sp_start, label_width=106))
        sec.add_widget(LabeledRow("Мин. шаг dZ:", self.sp_dz, label_width=106))
        sec.add_widget(LabeledRow("Макс. шаг XY:", self.sp_xy, label_width=106))
        sec.add_widget(LabeledRow("Ø распорки:", self.sp_diam, label_width=106))
        sec.add_widget(self.cb_replace)
        root.addWidget(sec)

        self.progress = QProgressBar(self)
        self.progress.setRange(0, 100)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        self.btn_cancel_job = QPushButton("Отменить", self)
        self.btn_cancel_job.setVisible(False)
        self.btn_cancel_job.clicked.connect(self._cancel_active_job)
        root.addWidget(self.btn_cancel_job)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_generate = QPushButton("Сгенерировать связи", self)
        self.btn_generate.setIcon(load_icon("support_brace", size=15))
        self.btn_generate.setProperty("accent", True)
        self.btn_generate.clicked.connect(self.generate_braces)

        self.btn_clear = QPushButton("Очистить", self)
        self.btn_clear.setIcon(load_icon("delete", size=14))
        self.btn_clear.setProperty("danger", True)
        self.btn_clear.clicked.connect(self.clear_braces)

        btn_row.addWidget(self.btn_generate, 1)
        btn_row.addWidget(self.btn_clear, 0)
        root.addLayout(btn_row)

        hint = QLabel(
            "Строит жёсткую X-ферму между всеми стойками и стволами деревьев.",
            self,
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        root.addWidget(hint)
        root.addStretch(1)

    def _update_schematic(self, *_args) -> None:
        prof = current_profile(self.ctx)
        prof.brace_start = self.sp_start.value()
        prof.brace_dz = self.sp_dz.value()
        prof.brace_xy = self.sp_xy.value()
        prof.brace_d = self.sp_diam.value()
        self.schematic.set_profile(prof)

    def _cancel_active_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None

    def activate(self) -> None:
        super().activate()
        prof = current_profile(self.ctx)
        self.sp_start.set_value(prof.brace_start, emit=False)
        self.sp_dz.set_value(prof.brace_dz, emit=False)
        self.sp_xy.set_value(prof.brace_xy, emit=False)
        self.sp_diam.set_value(prof.brace_d, emit=False)
        self._update_schematic()

    def deactivate(self) -> None:
        self._cancel_active_job()
        super().deactivate()

    def generate_braces(self) -> JobHandle | None:
        """Asynchronously generate cross-braces (including tree trunks) via `JobManager`."""
        node = target_node(self.ctx)
        plate = active_plate(self.ctx)
        if node is None or plate is None or node.supports.is_empty():
            self.ctx.set_status("Нет поддержек для построения связей", 3000)
            return None

        self._cancel_active_job()
        prof = current_profile(self.ctx)
        prof.brace_start = float(self.sp_start.value())
        prof.brace_dz = float(self.sp_dz.value())
        prof.brace_xy = float(self.sp_xy.value())
        prof.brace_d = float(self.sp_diam.value())
        replace = self.cb_replace.isChecked()

        before = copy.deepcopy(node.supports)
        verts, faces = node_mesh_arrays(node)
        nid = node.node_id
        pid = plate.plate_id
        holes = hole_specs(node) if node.supports_delta() is None else []

        def _worker(progress_cb, cancel_flag) -> SupportGraph:
            progress_cb(0.2, "Расчёт X-связей (стойки + деревья)")
            if cancel_flag.is_set():
                return before
            after = add_tree_and_pillar_braces(before, prof, replace_existing=replace, verts=verts, faces=faces)
            after = drop_blockers(after, holes)
            progress_cb(1.0, "Связи построены")
            return after

        def _on_done(after: SupportGraph) -> None:
            self._active_job = None
            pl = self.ctx.project.get_plate(pid) if self.ctx.project is not None else None
            nd = pl.get_node(nid) if pl is not None else None
            if nd is None:
                return
            commit_support_graph(self.ctx, nd, before, after, label="Поперечные связи")
            n_br = sum(1 for e in after.edges if kind_str(e.kind) == "brace")
            if n_br:
                self.ctx.set_status(f"Построено поперечных связей: {n_br}", 3500)
            else:
                self.ctx.set_status(
                    f"Связей не построено: стойки ниже {prof.brace_start:.0f} мм или стоят слишком далеко друг от друга",
                    6000,
                )

        self._active_job = submit_compute_job(
            self.ctx,
            _worker,
            label="Поперечные связи",
            on_finished=_on_done,
            progress_bar=self.progress,
            cancel_btn=self.btn_cancel_job,
        )
        return self._active_job

    def clear_braces(self) -> None:
        node = target_node(self.ctx)
        if node is None or node.supports.is_empty():
            return
        before = copy.deepcopy(node.supports)
        after = clear_braces_in_graph(before)
        commit_support_graph(self.ctx, node, before, after, label="Очистить связи")
        self.ctx.set_status("Поперечные связи удалены", 2500)

    def apply(self) -> None:
        self.generate_braces()
