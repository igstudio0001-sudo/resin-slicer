"""Overhang Analysis tool: angle threshold slider, ViewMode.OVERHANG overlay & area readout."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QCheckBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow, LabeledRow, SliderSpin
from slicer.ui.tools.prepare._helpers import safe_vp_call
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.interface import ViewMode


class OverhangsTool(ToolBase):
    """Highlights downward-facing overhangs steeper than threshold angle and computes total area."""

    tool_id = "overhangs"
    title = "Анализ нависаний"
    category = "analysis"
    follows = ("scene_changed", "transform_changed", "plate_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self.total_overhang_area_mm2: float = 0.0
        self.total_overhang_faces: int = 0
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        sec_cfg = CollapsibleSection("Параметры нависаний", expanded=True, parent=self)

        self.angle_slider = SliderSpin(
            minimum=20.0,
            maximum=75.0,
            value=45.0,
            step=1.0,
            decimals=0,
            suffix="°",
            parent=self,
        )
        self.angle_slider.value_changed.connect(self._on_angle_changed)
        sec_cfg.add_widget(LabeledRow("Порог угла", self.angle_slider, label_width=95, parent=self))

        self.show_mode_cb = QCheckBox("Режим подсветки нависаний", self)
        self.show_mode_cb.setChecked(True)
        self.show_mode_cb.toggled.connect(self._on_mode_toggled)
        sec_cfg.add_widget(self.show_mode_cb)

        self.btn_refresh = QPushButton("Обновить анализ", self)
        self.btn_refresh.setIcon(load_icon("overhang", size=14))
        self.btn_refresh.setIconSize(QSize(14, 14))
        self.btn_refresh.clicked.connect(self.recompute)
        sec_cfg.add_widget(self.btn_refresh)

        root.addWidget(sec_cfg)

        sec_res = CollapsibleSection("Результаты", expanded=True, parent=self)
        self.row_area = KVRow("Площадь нависаний", "0.00 мм²", tone="danger", parent=self)
        self.row_faces = KVRow("Граней с нависанием", "0", parent=self)
        self.row_pct = KVRow("Доля поверхности", "0.0 %", parent=self)
        sec_res.add_widget(self.row_area)
        sec_res.add_widget(self.row_faces)
        sec_res.add_widget(self.row_pct)

        self.info_label = QLabel(
            "Красным выделяются грани, угол наклона которых превышает заданный порог.",
            self,
        )
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        sec_res.add_widget(self.info_label)
        root.addWidget(sec_res)

        root.addStretch(1)

    def activate(self) -> None:
        super().activate()
        vp = self.ctx.viewport
        if vp is not None and self.show_mode_cb.isChecked():
            vp.set_view_mode(ViewMode.OVERHANG)
        self.recompute()

    def deactivate(self) -> None:
        vp = self.ctx.viewport
        if vp is not None:
            for node in self.ctx.project.active_plate().nodes:
                vp.set_overhang_overlay(node.node_id, None)
            vp.set_view_mode(ViewMode.SOLID)
        super().deactivate()

    def _on_mode_toggled(self, checked: bool) -> None:
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_view_mode(ViewMode.OVERHANG if checked else ViewMode.SOLID)

    def _on_angle_changed(self, _val: float) -> None:
        self.recompute()

    def recompute(self) -> float:
        """Compute overhang masks & total area (mm²) for all visible nodes on the active plate."""
        self.refresh()
        self.ctx.set_status(f"Нависания (>{self.angle_slider.value():.0f}°): {self.total_overhang_area_mm2:.2f} мм²", 3000)
        return self.total_overhang_area_mm2

    def refresh(self) -> None:
        """Пересчитать площадь и подсветку, не трогая строку сообщений внизу окна."""
        angle = float(self.angle_slider.value())
        safe_vp_call(self.ctx, "set_overhang_angle", angle)

        plate = self.ctx.project.active_plate()
        vp = self.ctx.viewport

        total_ov_area = 0.0
        total_area = 0.0
        total_ov_faces = 0

        for node in plate.nodes:
            if not node.visible:
                if vp is not None:
                    vp.set_overhang_overlay(node.node_id, None)
                continue

            placed = node.placed_mesh()
            verts = np.asarray(placed.vertices, dtype=np.float32)
            faces = np.asarray(placed.faces, dtype=np.uint32)
            if len(faces) == 0:
                continue

            mask = self.ctx.engine.detect_overhangs(verts, faces, angle_deg=angle)
            face_areas = np.asarray(placed.area_faces, dtype=np.float64)
            ov_area = float(face_areas[mask].sum()) if len(face_areas) == len(mask) else 0.0
            total_ov_area += ov_area
            total_area += float(face_areas.sum())
            total_ov_faces += int(np.count_nonzero(mask))

            if vp is not None:
                vp.set_overhang_overlay(node.node_id, mask)

        self.total_overhang_area_mm2 = total_ov_area
        self.total_overhang_faces = total_ov_faces
        pct = (100.0 * total_ov_area / total_area) if total_area > 1e-6 else 0.0

        tone = "ok" if total_ov_area < 1.0 else ("warn" if total_ov_area < 50.0 else "danger")
        self.row_area.set_value(f"{total_ov_area:.2f} мм²", tone=tone)
        self.row_faces.set_value(str(total_ov_faces))
        self.row_pct.set_value(f"{pct:.1f} %")
