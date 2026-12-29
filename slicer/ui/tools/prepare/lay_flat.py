"""Lay Flat on Face interactive tool: click any face to orient its normal to -Z and drop to bed."""
from __future__ import annotations

import copy
import math

import numpy as np
import trimesh
from PySide6.QtCore import QSize
from PySide6.QtWidgets import (
    QGridLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from scipy.spatial.transform import Rotation

from slicer.model.scene import ModelNode
from slicer.model.undo import TransformCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow
from slicer.ui.tools.prepare._helpers import selected_or_first_node, sync_viewport
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.interface import PickKind, PickResult


def _rotation_vec_to_down(vec: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix mapping unit vector `vec` onto `(0, 0, -1)`."""
    n = np.asarray(vec, dtype=np.float64)
    ln = float(np.linalg.norm(n))
    if ln < 1e-9:
        return np.eye(3, dtype=np.float64)
    n = n / ln
    target = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    dot = float(np.clip(n @ target, -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        return np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    axis = np.cross(n, target)
    axis /= np.linalg.norm(axis)
    angle = math.acos(dot)
    return Rotation.from_rotvec(axis * angle).as_matrix()


class LayFlatTool(ToolBase):
    """Click any mesh face (`on_pick`) to align its outward normal to `-Z` and drop to bed."""

    tool_id = "lay_flat"
    title = "Положить на грань"
    category = "prepare"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        hint = QLabel(
            "Кликните по любой грани модели в 3D-окне — её нормаль развернётся вниз (-Z), "
            "а модель опустится на стол (Z = 0).",
            self,
        )
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        root.addWidget(hint)

        sec_info = CollapsibleSection("Последняя операция", expanded=True, parent=self)
        self.row_normal = KVRow("Нормаль грани", "—", parent=self)
        self.row_rot = KVRow("Поворот (XYZ)", "—", parent=self)
        sec_info.add_widget(self.row_normal)
        sec_info.add_widget(self.row_rot)
        root.addWidget(sec_info)

        sec_quick = CollapsibleSection("Быстрая ориентация стороны вниз", expanded=True, parent=self)
        grid = QGridLayout()
        grid.setSpacing(4)
        presets = [
            ("Дно (-Z)", (0.0, 0.0, -1.0), 0, 0),
            ("Верх (+Z)", (0.0, 0.0, 1.0), 0, 1),
            ("Спереди (-Y)", (0.0, -1.0, 0.0), 1, 0),
            ("Сзади (+Y)", (0.0, 1.0, 0.0), 1, 1),
            ("Слева (-X)", (-1.0, 0.0, 0.0), 2, 0),
            ("Справа (+X)", (1.0, 0.0, 0.0), 2, 1),
        ]
        for label, vec, r, c in presets:
            btn = QPushButton(label, self)
            btn.clicked.connect(lambda _=False, v=vec: self._lay_selected_by_normal(v))
            grid.addWidget(btn, r, c)
        sec_quick.add_layout(grid)

        self.btn_drop = QPushButton("Опустить на стол (Z = 0)", self)
        self.btn_drop.setIcon(load_icon("drop_bed", size=14))
        self.btn_drop.setIconSize(QSize(14, 14))
        self.btn_drop.clicked.connect(self._drop_selected)
        sec_quick.add_widget(self.btn_drop)

        root.addWidget(sec_quick)
        root.addStretch(1)

    def deactivate(self) -> None:
        if self.ctx.viewport is not None:
            self.ctx.viewport.set_markers("lay_flat_hover", [])
        super().deactivate()

    def on_hover(self, result: PickResult) -> None:
        vp = self.ctx.viewport
        if vp is None:
            return
        if result.hit and result.kind == PickKind.MODEL:
            vp.set_markers("lay_flat_hover", [result.pos_xyz], color_rgba=(0.13, 0.78, 0.91, 1.0), size_px=9.0)
        else:
            vp.set_markers("lay_flat_hover", [])

    def on_pick(self, result: PickResult) -> None:
        if not result.hit or result.kind != PickKind.MODEL:
            return
        plate = self.ctx.project.active_plate()
        node = plate.get_node(result.node_id) if result.node_id else selected_or_first_node(self.ctx.project)
        if node is None:
            return
        self.lay_node_on_normal(node, result.normal_xyz)

    def _lay_selected_by_normal(self, normal_xyz: tuple[float, float, float]) -> None:
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            self.ctx.set_status("Нет выбранной модели", 3000)
            return
        self.lay_node_on_normal(node, normal_xyz)

    def _drop_selected(self) -> None:
        node = selected_or_first_node(self.ctx.project)
        if node is None:
            return
        plate = self.ctx.project.active_plate()
        before = copy.deepcopy(node.transform)
        after = copy.deepcopy(before)
        after.lift_mm = 0.0
        after.pos_xyz = (after.pos_xyz[0], after.pos_xyz[1], 0.0)
        self.ctx.undo_stack.push(
            TransformCommand(
                self.ctx.project,
                plate.plate_id,
                {node.node_id: before},
                {node.node_id: after},
                label="Опустить на стол",
            )
        )
        sync_viewport(self.ctx)

    def lay_node_on_normal(
        self,
        node: ModelNode,
        world_normal_xyz: tuple[float, float, float],
    ) -> tuple[float, float, float]:
        """Rotate `node` so `world_normal_xyz` points straight down (`-Z`) and drop to `Z = 0`."""
        plate = self.ctx.project.active_plate()
        before = copy.deepcopy(node.transform)

        n = np.asarray(world_normal_xyz, dtype=np.float64)
        R_delta = _rotation_vec_to_down(n)

        rx, ry, rz = np.radians(before.rot_deg_xyz)
        R_cur = trimesh.transformations.euler_matrix(rx, ry, rz, "sxyz")[:3, :3]
        R_new = R_delta @ R_cur

        R4 = np.eye(4, dtype=np.float64)
        R4[:3, :3] = R_new
        ex, ey, ez = trimesh.transformations.euler_from_matrix(R4, "sxyz")
        rot_deg = tuple(round(0.0 if abs(math.degrees(a)) < 1e-4 else math.degrees(a), 3) for a in (ex, ey, ez))

        after = copy.deepcopy(before)
        after.rot_deg_xyz = (rot_deg[0], rot_deg[1], rot_deg[2])
        after.lift_mm = 0.0
        after.pos_xyz = (after.pos_xyz[0], after.pos_xyz[1], 0.0)

        self.ctx.undo_stack.push(
            TransformCommand(
                self.ctx.project,
                plate.plate_id,
                {node.node_id: before},
                {node.node_id: after},
                label="Положить на грань",
            )
        )
        sync_viewport(self.ctx)

        self.row_normal.set_value(f"({n[0]:.2f}, {n[1]:.2f}, {n[2]:.2f})")
        self.row_rot.set_value(f"({rot_deg[0]:.1f}°, {rot_deg[1]:.1f}°, {rot_deg[2]:.1f}°)", tone="accent")
        self.ctx.set_status(f"Модель «{node.name}» уложена на грань и опущена на стол", 3000)
        return (rot_deg[0], rot_deg[1], rot_deg[2])
