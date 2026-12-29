"""Tree Support Merge / Split tool (`SupportsTreeTool`) running asynchronously via `JobManager`."""
from __future__ import annotations

import copy

from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import JobHandle, hole_specs
from slicer.engine.adapters import merge_trees as merge_trees_py
from slicer.engine.support_builder import clear_holes
from slicer.model.contracts import SupportGraph
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, LabeledRow, SliderSpin
from slicer.ui.tools.tool_base import ToolBase, ToolContext

from ._common import (
    active_plate,
    commit_support_graph,
    current_profile,
    hole_note,
    kind_str,
    node_mesh_arrays,
    split_trees_in_graph,
    submit_compute_job,
    target_node,
)
from .support_center import SupportSchematicWidget


class SupportsTreeTool(ToolBase):
    """Merge nearby pillars into trees or split trees back into pillars (`tool_id='support_tree'`)."""

    tool_id = "support_tree"
    title = "Деревья поддержек"
    category = "supports"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._active_job: JobHandle | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        prof = current_profile(ctx)
        self.schematic = SupportSchematicWidget("tree", prof, self)
        root.addWidget(self.schematic)

        sec = CollapsibleSection("Параметры слияния", expanded=True, parent=self)
        self.sp_max_branches = SliderSpin(2.0, 12.0, float(prof.tree_max), step=1.0, decimals=0, suffix=" шт")
        self.sp_merge_radius = SliderSpin(2.0, 30.0, prof.tree_r, step=0.5, decimals=1, suffix=" мм")
        self.sp_max_angle = SliderSpin(10.0, 65.0, prof.tree_angle, step=1.0, decimals=0, suffix=" °")
        self.sp_trunk_d = SliderSpin(0.8, 5.0, prof.tree_d, step=0.1, decimals=2, suffix=" мм")

        for sp in (self.sp_max_branches, self.sp_merge_radius, self.sp_max_angle, self.sp_trunk_d):
            sp.value_changed.connect(self._update_schematic)

        sec.add_widget(LabeledRow("Макс. ветвей:", self.sp_max_branches, label_width=104))
        sec.add_widget(LabeledRow("Радиус слияния:", self.sp_merge_radius, label_width=104))
        sec.add_widget(LabeledRow("Макс. угол:", self.sp_max_angle, label_width=104))
        sec.add_widget(LabeledRow("Ø ствола:", self.sp_trunk_d, label_width=104))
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
        self.btn_merge = QPushButton("Объединить в деревья", self)
        self.btn_merge.setIcon(load_icon("support_tree", size=15))
        self.btn_merge.setProperty("accent", True)
        self.btn_merge.clicked.connect(self.merge_trees)

        self.btn_split = QPushButton("Разъединить", self)
        self.btn_split.setIcon(load_icon("split", size=14))
        self.btn_split.clicked.connect(self.split_trees)

        for b in (self.btn_merge, self.btn_split):
            b.setStyleSheet("padding: 5px 6px;")
        btn_row.addWidget(self.btn_merge, 1)
        btn_row.addWidget(self.btn_split, 0)
        root.addLayout(btn_row)

        hint = QLabel(
            "Объединяет близкие стойки в общие стволы для экономии смолы и уменьшения числа оснований на столе.",
            self,
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        root.addWidget(hint)
        root.addStretch(1)

    def _update_schematic(self, *_args) -> None:
        prof = current_profile(self.ctx)
        prof.tree_max = int(round(self.sp_max_branches.value()))
        prof.tree_r = self.sp_merge_radius.value()
        prof.tree_angle = self.sp_max_angle.value()
        prof.tree_d = self.sp_trunk_d.value()
        self.schematic.set_profile(prof)

    def _cancel_active_job(self) -> None:
        if self._active_job is not None:
            self._active_job.cancel()
            self._active_job = None

    def activate(self) -> None:
        super().activate()
        prof = current_profile(self.ctx)
        self.sp_max_branches.set_value(float(prof.tree_max), emit=False)
        self.sp_merge_radius.set_value(prof.tree_r, emit=False)
        self.sp_max_angle.set_value(prof.tree_angle, emit=False)
        self.sp_trunk_d.set_value(prof.tree_d, emit=False)
        self._update_schematic()

    def deactivate(self) -> None:
        self._cancel_active_job()
        super().deactivate()

    def merge_trees(self) -> JobHandle | None:
        """Asynchronously merge nearby bed-landing pillars into tree trunks via `JobManager`."""
        node = target_node(self.ctx)
        plate = active_plate(self.ctx)
        if node is None or plate is None or node.supports.is_empty():
            self.ctx.set_status("Нет поддержек для объединения в деревья", 3000)
            return None

        self._cancel_active_job()
        prof = current_profile(self.ctx)
        prof.tree_max = int(round(self.sp_max_branches.value()))
        prof.tree_r = float(self.sp_merge_radius.value())
        prof.tree_angle = float(self.sp_max_angle.value())
        prof.tree_d = float(self.sp_trunk_d.value())

        before = copy.deepcopy(node.supports)
        verts, faces = node_mesh_arrays(node)
        nid = node.node_id
        pid = plate.plate_id
        engine = self.ctx.engine
        holes = hole_specs(node) if node.supports_delta() is None else []
        at_holes: dict[str, int] = {}

        def _worker(progress_cb, cancel_flag) -> SupportGraph:
            progress_cb(0.2, "Кластеризация опор в деревья")
            if cancel_flag.is_set():
                return before
            if engine is not None and hasattr(engine, "merge_trees"):
                after = engine.merge_trees(before, prof, verts=verts, faces=faces)
            else:
                after = merge_trees_py(before, prof, verts=verts, faces=faces)
            after, info = clear_holes(verts, faces, after, holes, prof)  # ствол мог встать перед отверстием
            at_holes.update(info)
            progress_cb(1.0, "Деревья построены")
            return after

        def _on_done(after: SupportGraph) -> None:
            self._active_job = None
            pl = self.ctx.project.get_plate(pid) if self.ctx.project is not None else None
            nd = pl.get_node(nid) if pl is not None else None
            if nd is None:
                return
            commit_support_graph(self.ctx, nd, before, after, label="Объединить в деревья")
            n_tree = sum(1 for e in after.edges if kind_str(e.kind) == "tree")
            self.ctx.set_status(f"Слияние завершено: {n_tree} сегм. деревьев{hole_note(at_holes)}", 3500)

        self._active_job = submit_compute_job(
            self.ctx,
            _worker,
            label="Деревья поддержек",
            on_finished=_on_done,
            progress_bar=self.progress,
            cancel_btn=self.btn_cancel_job,
        )
        return self._active_job

    def split_trees(self) -> None:
        """Split merged tree trunks back into standalone vertical pillars."""
        node = target_node(self.ctx)
        if node is None or node.supports.is_empty():
            return
        before = copy.deepcopy(node.supports)
        prof = current_profile(self.ctx)
        after = split_trees_in_graph(before, prof)
        note = commit_support_graph(self.ctx, node, before, after, label="Разъединить деревья")
        self.ctx.set_status(f"Деревья разъединены на отдельные стойки{note}", 3000)

    def apply(self) -> None:
        self.merge_trees()
