"""Build-plate Raft configuration tool (`RaftTool`) with 4 shapes & bevel slope."""
from __future__ import annotations

import copy

from PySide6.QtWidgets import (
    QCheckBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.model.contracts import RaftConfig
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, LabeledRow, SegmentedControl, SliderSpin
from slicer.ui.tools.tool_base import ToolBase, ToolContext

from ._common import commit_support_graph, current_profile, kind_str, target_node
from .support_center import SupportSchematicWidget

_SHAPE_TO_MODEL = {
    "contour": "contour",
    "skate": "skate",
    "rectangle": "plate",
    "plate": "plate",
    "cross_grid": "cross_grid",
}
_MODEL_TO_UI = {
    "contour": "contour",
    "skate": "skate",
    "plate": "rectangle",
    "rectangle": "rectangle",
    "cross_grid": "cross_grid",
}


class RaftTool(ToolBase):
    """Multi-shape raft editor (`tool_id='support_raft'`) with 45° bevel slope & live diagram."""

    tool_id = "support_raft"
    title = "Рафт (подошва)"
    category = "supports"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._syncing = False

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        prof = current_profile(ctx)
        self.schematic = SupportSchematicWidget("raft", prof, self)
        root.addWidget(self.schematic)

        sec = CollapsibleSection("Параметры рафта", expanded=True, parent=self)
        self.cb_enabled = QCheckBox("Включить рафт под поддержками", sec)
        self.cb_enabled.setChecked(bool(prof.raft))
        self.cb_enabled.stateChanged.connect(self._on_control_changed)

        self.shape_seg = SegmentedControl(
            [
                ("contour", "Контур"),
                ("skate", "Skate"),
                ("rectangle", "Прямоуг."),
                ("cross_grid", "Сетка"),
            ],
            parent=sec,
        )
        self.shape_seg.set_current_key(_MODEL_TO_UI.get(prof.raft_shape, "skate"), emit=False)
        self.shape_seg.current_changed.connect(self._on_control_changed)

        self.sp_height = SliderSpin(0.2, 5.0, prof.raft_h, step=0.1, decimals=2, suffix=" мм")
        self.sp_margin = SliderSpin(0.0, 10.0, prof.raft_margin, step=0.25, decimals=2, suffix=" мм")
        self.sp_slope = SliderSpin(15.0, 90.0, prof.raft_slope, step=1.0, decimals=0, suffix=" °")
        self.sp_density = SliderSpin(20.0, 100.0, 65.0, step=5.0, decimals=0, suffix=" %")

        for sp in (self.sp_height, self.sp_margin, self.sp_slope, self.sp_density):
            sp.value_changed.connect(self._on_control_changed)

        sec.add_widget(self.cb_enabled)
        sec.add_widget(LabeledRow("Форма:", self.shape_seg, label_width=44))
        sec.add_widget(LabeledRow("Высота:", self.sp_height, label_width=92))
        sec.add_widget(LabeledRow("Отступ:", self.sp_margin, label_width=92))
        sec.add_widget(LabeledRow("Угол фаски:", self.sp_slope, label_width=92))
        self._density_row = LabeledRow("Плотн. сетки:", self.sp_density, label_width=92)
        sec.add_widget(self._density_row)
        root.addWidget(sec)

        self.btn_apply = QPushButton("Применить рафт", self)
        self.btn_apply.setIcon(load_icon("support_raft", size=15))
        self.btn_apply.setProperty("accent", True)
        self.btn_apply.clicked.connect(self.apply)
        root.addWidget(self.btn_apply)

        hint = QLabel(
            "Skate с фаской 45° облегчает снятие модели шпателем.\n"
            "Сетка Cross-Grid экономит смолу и снижает усилие отрыва.",
            self,
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        root.addWidget(hint)
        root.addStretch(1)

        self._update_controls_state()

    def set_shape(self, shape: str) -> None:
        ui_key = _MODEL_TO_UI.get(shape, "skate")
        self.shape_seg.set_current_key(ui_key, emit=True)

    def shape_model_key(self) -> str:
        return _SHAPE_TO_MODEL.get(self.shape_seg.current_key(), "skate")

    def build_raft_config(self) -> RaftConfig:
        return RaftConfig(
            enabled=self.cb_enabled.isChecked(),
            shape=self.shape_model_key(),  # type: ignore[arg-type]
            thickness_mm=float(self.sp_height.value()),
            margin_mm=float(self.sp_margin.value()),
            slope_deg=float(self.sp_slope.value()),
            density_pct=float(self.sp_density.value()) if self.shape_model_key() == "cross_grid" else 100.0,
        )

    def _update_controls_state(self) -> None:
        en = self.cb_enabled.isChecked()
        for w in (self.shape_seg, self.sp_height, self.sp_margin, self.sp_slope, self._density_row):
            w.setEnabled(en)
        self._density_row.setVisible(self.shape_model_key() == "cross_grid")

    def _on_control_changed(self, *_args) -> None:
        if self._syncing:
            return
        self._update_controls_state()
        prof = current_profile(self.ctx)
        cfg = self.build_raft_config()
        prof.raft = cfg.enabled
        prof.raft_shape = cfg.shape
        prof.raft_h = cfg.thickness_mm
        prof.raft_margin = cfg.margin_mm
        prof.raft_slope = cfg.slope_deg
        self.schematic.set_profile(prof)

    def _load_from_scene(self) -> None:
        self._syncing = True
        try:
            node = target_node(self.ctx)
            if node is not None and not node.supports.is_empty():
                r = node.supports.raft
                self.cb_enabled.setChecked(bool(r.enabled))
                self.shape_seg.set_current_key(_MODEL_TO_UI.get(r.shape, "skate"), emit=False)
                self.sp_height.set_value(r.thickness_mm, emit=False)
                self.sp_margin.set_value(r.margin_mm, emit=False)
                self.sp_slope.set_value(r.slope_deg, emit=False)
                self.sp_density.set_value(r.density_pct, emit=False)
            else:
                prof = current_profile(self.ctx)
                self.cb_enabled.setChecked(bool(prof.raft))
                self.shape_seg.set_current_key(_MODEL_TO_UI.get(prof.raft_shape, "skate"), emit=False)
                self.sp_height.set_value(prof.raft_h, emit=False)
                self.sp_margin.set_value(prof.raft_margin, emit=False)
                self.sp_slope.set_value(prof.raft_slope, emit=False)
        finally:
            self._syncing = False
        self._on_control_changed()

    def activate(self) -> None:
        super().activate()
        self._load_from_scene()

    def apply(self) -> None:
        cfg = self.build_raft_config()

        # Always keep project's active support profile synchronized
        if self.ctx.project is not None:
            prof = current_profile(self.ctx)
            prof.raft = cfg.enabled
            prof.raft_shape = cfg.shape
            prof.raft_h = cfg.thickness_mm
            prof.raft_margin = cfg.margin_mm
            prof.raft_slope = cfg.slope_deg
            self.ctx.project.set_support_profile(prof)

        node = target_node(self.ctx)
        if node is None:
            self.ctx.set_status("Настройки рафта сохранены в профиле", 2500)
            return

        before = copy.deepcopy(node.supports)
        after = copy.deepcopy(before)
        after.raft = copy.deepcopy(cfg)

        # Keep foot node Z heights seated cleanly on top of the raft (or Z=0 if disabled)
        base_z = float(cfg.thickness_mm if cfg.enabled else 0.0)
        for sn in after.nodes:
            if kind_str(sn.kind) == "foot":
                sn.pos = (sn.pos[0], sn.pos[1], base_z)

        commit_support_graph(self.ctx, node, before, after, label="Настроить рафт")
        self.ctx.set_status(
            f"Рафт обновлён ({cfg.shape}, {cfg.thickness_mm:.2f} мм, {cfg.slope_deg:.0f}°)"
            if cfg.enabled
            else "Рафт отключён",
            3000,
        )
