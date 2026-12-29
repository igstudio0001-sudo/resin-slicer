"""3D Point-to-Point Measure tool with total distance, dX/dY/dZ readout & viewport callout."""
from __future__ import annotations

import math

from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow
from slicer.ui.tools.prepare._helpers import safe_vp_call
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.interface import PickResult


class MeasureTool(ToolBase):
    """2-click 3D ruler showing total distance (mm), ΔX, ΔY, ΔZ, markers, and HUD callout."""

    tool_id = "measure"
    title = "Линейка (3D)"
    category = "prepare"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self.point_a: tuple[float, float, float] | None = None
        self.point_b: tuple[float, float, float] | None = None
        self.last_distance_mm: float = 0.0
        self.last_delta_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        hint = QLabel("Кликните 2 точки в 3D-сцене (на модели или столе) для измерения.", self)
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        root.addWidget(hint)

        sec_val = CollapsibleSection("Измерение", expanded=True, parent=self)
        self.row_dist = KVRow("Расстояние", "— мм", tone="accent", parent=self)
        self.row_dx = KVRow("ΔX", "— мм", parent=self)
        self.row_dy = KVRow("ΔY", "— мм", parent=self)
        self.row_dz = KVRow("ΔZ", "— мм", parent=self)
        self.row_pa = KVRow("Точка A", "—", parent=self)
        self.row_pb = KVRow("Точка B", "—", parent=self)
        for row in (self.row_dist, self.row_dx, self.row_dy, self.row_dz, self.row_pa, self.row_pb):
            sec_val.add_widget(row)

        self.btn_clear = QPushButton("Очистить измерение", self)
        self.btn_clear.setIcon(load_icon("reset", size=14))
        self.btn_clear.setIconSize(QSize(14, 14))
        self.btn_clear.clicked.connect(self.clear_measurement)
        sec_val.add_widget(self.btn_clear)
        root.addWidget(sec_val)

        sec_hist = CollapsibleSection("История измерений", expanded=True, parent=self)
        self.history_list = QListWidget(self)
        self.history_list.setMinimumHeight(100)
        sec_hist.add_widget(self.history_list)
        root.addWidget(sec_hist)

        root.addStretch(1)

    def deactivate(self) -> None:
        self._clear_viewport_overlays()
        super().deactivate()

    def _clear_viewport_overlays(self) -> None:
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_markers("measure_pts", [])
        safe_vp_call(self.ctx, "set_measure_callout", None, None, "")

    def clear_measurement(self) -> None:
        self.point_a = None
        self.point_b = None
        self.last_distance_mm = 0.0
        self.last_delta_xyz = (0.0, 0.0, 0.0)
        self.row_dist.set_value("— мм", tone="accent")
        self.row_dx.set_value("— мм")
        self.row_dy.set_value("— мм")
        self.row_dz.set_value("— мм")
        self.row_pa.set_value("—")
        self.row_pb.set_value("—")
        self._clear_viewport_overlays()

    def reset(self) -> None:
        self.clear_measurement()
        self.history_list.clear()

    def _update_readout(
        self,
        pa: tuple[float, float, float],
        pb: tuple[float, float, float],
        commit_history: bool,
    ) -> float:
        dx = abs(pb[0] - pa[0])
        dy = abs(pb[1] - pa[1])
        dz = abs(pb[2] - pa[2])
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)

        self.last_distance_mm = dist
        self.last_delta_xyz = (dx, dy, dz)

        self.row_dist.set_value(f"{dist:.2f} мм", tone="accent")
        self.row_dx.set_value(f"{dx:.2f} мм")
        self.row_dy.set_value(f"{dy:.2f} мм")
        self.row_dz.set_value(f"{dz:.2f} мм")
        self.row_pa.set_value(f"({pa[0]:.1f}, {pa[1]:.1f}, {pa[2]:.1f})")
        self.row_pb.set_value(f"({pb[0]:.1f}, {pb[1]:.1f}, {pb[2]:.1f})")

        label = f"{dist:.2f} мм  (Δ {dx:.1f} / {dy:.1f} / {dz:.1f})"
        safe_vp_call(self.ctx, "set_measure_callout", pa, pb, label)

        if commit_history:
            self.history_list.insertItem(0, label)
            self.ctx.set_status(f"Измерение: {label}", 4000)
        return dist

    def on_hover(self, result: PickResult) -> None:
        if not result.hit or self.point_a is None or self.point_b is not None:
            return
        self._update_readout(self.point_a, result.pos_xyz, commit_history=False)

    def on_pick(self, result: PickResult) -> None:
        if not result.hit:
            return
        pt = (float(result.pos_xyz[0]), float(result.pos_xyz[1]), float(result.pos_xyz[2]))
        vp = self.ctx.viewport

        if self.point_a is None or self.point_b is not None:
            # Start new 2-point measurement
            self.point_a = pt
            self.point_b = None
            self.row_pa.set_value(f"({pt[0]:.1f}, {pt[1]:.1f}, {pt[2]:.1f})")
            self.row_pb.set_value("выберите точку B…")
            if vp is not None:
                vp.set_markers("measure_pts", [pt], color_rgba=(0.13, 0.78, 0.91, 1.0), size_px=10.0)
            safe_vp_call(self.ctx, "set_measure_callout", None, None, "")
            self.ctx.set_status("Точка A задана. Кликните точку B.", 3000)
        else:
            # Finish 2-point measurement
            self.point_b = pt
            if vp is not None:
                vp.set_markers("measure_pts", [self.point_a, self.point_b], color_rgba=(0.13, 0.78, 0.91, 1.0), size_px=10.0)
            self._update_readout(self.point_a, self.point_b, commit_history=True)
