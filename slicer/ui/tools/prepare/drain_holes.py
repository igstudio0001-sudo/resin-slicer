"""Drain Holes interactive placement tool with Retain Plug generation & hole list management."""
from __future__ import annotations

import copy
import uuid
from typing import Literal

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import HoleSpec
from slicer.model.contracts import ModifierKind, ModifierSpec, Transform
from slicer.model.scene import ModelNode
from slicer.model.undo import AddNodeCommand, CompositeCommand, ModifierCommand
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import (
    CollapsibleSection,
    LabeledRow,
    SegmentedControl,
    SliderSpin,
)
from slicer.ui.tools.prepare._helpers import selected_or_first_node, sync_viewport
from slicer.ui.tools.tool_base import ToolBase, ToolContext
from slicer.ui.viewport.interface import PickKind, PickResult


class DrainHolesTool(ToolBase):
    """Click-on-surface drain hole placement (circle/hexagon/square) + Retain Plug on bed."""

    tool_id = "drain_holes"
    title = "Дренажные отверстия"
    category = "prepare"
    follows = ("modifiers_changed", "scene_changed", "plate_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self._highlighted: tuple[str, str] | None = None  # модель и отверстие: у копии модели те же id отверстий
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        hint = QLabel("Кликните по поверхности модели, чтобы просверлить дренажное отверстие.", self)
        hint.setProperty("muted", True)
        hint.setWordWrap(True)
        root.addWidget(hint)

        # --- Hole parameters ---
        sec_cfg = CollapsibleSection("Параметры отверстия", expanded=True, parent=self)

        self.shape_seg = SegmentedControl(
            [
                ("circle", "Круг"),
                ("hexagon", "Шестигр."),
                ("square", "Квадрат"),
            ],
            parent=self,
        )
        sec_cfg.add_widget(LabeledRow("Форма", self.shape_seg, label_width=70, parent=self))

        self.diameter_spin = SliderSpin(0.8, 25.0, 3.5, step=0.1, decimals=2, suffix=" мм", parent=self)
        sec_cfg.add_widget(LabeledRow("Диаметр", self.diameter_spin, label_width=95, parent=self))

        self.penetrating_cb = QCheckBox("Сквозное отверстие", self)
        self.penetrating_cb.setChecked(False)
        self.penetrating_cb.toggled.connect(self._on_penetrating_toggled)
        sec_cfg.add_widget(self.penetrating_cb)

        self.depth_spin = SliderSpin(0.5, 50.0, 5.0, step=0.5, decimals=1, suffix=" мм", parent=self)
        sec_cfg.add_widget(LabeledRow("Глубина", self.depth_spin, label_width=95, parent=self))

        self.retain_plug_cb = QCheckBox("Сохранить пробку на столе (Retain Plug)", self)
        self.retain_plug_cb.setChecked(False)
        self.retain_plug_cb.toggled.connect(self._on_retain_toggled)
        sec_cfg.add_widget(self.retain_plug_cb)

        self.clearance_spin = SliderSpin(0.0, 1.0, 0.15, step=0.01, decimals=2, suffix=" мм", parent=self)
        self.clearance_spin.setEnabled(False)
        sec_cfg.add_widget(LabeledRow("Зазор пробки", self.clearance_spin, label_width=95, parent=self))

        root.addWidget(sec_cfg)

        # --- Placed holes list ---
        sec_list = CollapsibleSection("Установленные отверстия", expanded=True, parent=self)
        self.holes_list = QListWidget(self)
        self.holes_list.setMinimumHeight(140)
        self.holes_list.currentRowChanged.connect(self._on_hole_row_selected)
        sec_list.add_widget(self.holes_list)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.btn_clear_all = QPushButton("Удалить все отверстия", self)
        self.btn_clear_all.setProperty("danger", True)
        self.btn_clear_all.setIcon(load_icon("delete", size=14))
        self.btn_clear_all.setIconSize(QSize(14, 14))
        self.btn_clear_all.clicked.connect(self.clear_all_holes)
        btn_row.addWidget(self.btn_clear_all, 1)
        sec_list.add_layout(btn_row)

        root.addWidget(sec_list)
        root.addStretch(1)

    def _on_penetrating_toggled(self, checked: bool) -> None:
        self.depth_spin.setEnabled(not checked)

    def _on_retain_toggled(self, checked: bool) -> None:
        self.clearance_spin.setEnabled(checked)

    def activate(self) -> None:
        super().activate()
        self._followed.transform_changed.connect(self._on_model_moved)
        self.refresh_holes_list()

    def refresh(self) -> None:
        self.refresh_holes_list()

    def _on_model_moved(self, *_args: object) -> None:
        self.refresh()  # кольца едут вместе с моделью, без ожидания

    def deactivate(self) -> None:
        if self._followed is not None:
            self._followed.transform_changed.disconnect(self._on_model_moved)
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_rings("drain_hole_hover", [], [])
            vp.set_rings("drain_holes", [], [])
            vp.set_markers("drain_hole_focus", [])
        super().deactivate()

    def on_hover(self, result: PickResult) -> None:
        vp = self.ctx.viewport
        if vp is None:
            return
        if result.hit and result.kind == PickKind.MODEL:
            vp.set_rings(
                "drain_hole_hover",
                [result.pos_xyz],
                [0.5 * float(self.diameter_spin.value())],
                color_rgba=(0.13, 0.78, 0.91, 0.95),
            )
        else:
            vp.set_rings("drain_hole_hover", [], [])

    def on_pick(self, result: PickResult) -> None:
        if not result.hit or result.kind != PickKind.MODEL:
            return
        plate = self.ctx.project.active_plate()
        node = plate.get_node(result.node_id) if result.node_id else selected_or_first_node(self.ctx.project)
        if node is None:
            return
        self.place_hole(node, result.pos_xyz, result.normal_xyz)

    def place_hole(
        self,
        node: ModelNode,
        pos_xyz: tuple[float, float, float],
        normal_xyz: tuple[float, float, float],
    ) -> ModifierSpec:
        """Place a drain hole modifier on `node` and optionally spawn a printable plug on the bed."""
        plate = self.ctx.project.active_plate()
        shape: Literal["circle", "hexagon", "square"] = self.shape_seg.current_key() or "circle"  # type: ignore[assignment]
        diameter = float(self.diameter_spin.value())
        penetrating = bool(self.penetrating_cb.isChecked())
        if penetrating:
            ex, ey, ez = node.extents_xyz()
            depth = float((ex * ex + ey * ey + ez * ez) ** 0.5) + 2.0
        else:
            depth = float(self.depth_spin.value())

        retain_plug = bool(self.retain_plug_cb.isChecked())
        clearance = float(self.clearance_spin.value())
        hole_id = f"hole_{uuid.uuid4().hex[:8]}"

        pos_t = (float(pos_xyz[0]), float(pos_xyz[1]), float(pos_xyz[2]))
        nrm_t = (float(normal_xyz[0]), float(normal_xyz[1]), float(normal_xyz[2]))

        shape_ru = {"circle": "Круг", "hexagon": "Шестигр.", "square": "Квадрат"}.get(shape, shape)
        mod = ModifierSpec(
            id=hole_id,
            kind=ModifierKind.HOLE,
            params={
                "pos_xyz": list(pos_t),
                "normal_xyz": list(nrm_t),
                "shape": shape,
                "diameter_mm": diameter,
                "depth_mm": depth,
                "penetrating": penetrating,
                "retain_plug": retain_plug,
                "plug_clearance_mm": clearance,
            },
            enabled=True,
            label=f"{shape_ru} Ø{diameter:.1f} мм × {depth:.1f} мм",
        )

        before = [copy.deepcopy(m) for m in node.modifier_stack]
        after = before + [mod]
        mod_cmd = ModifierCommand(
            self.ctx.project,
            plate.plate_id,
            node.node_id,
            before,
            after,
            label="Добавить дренажное отверстие",
        )

        if retain_plug:
            spec = HoleSpec(
                pos_xyz=pos_t,
                normal_xyz=nrm_t,
                diameter_mm=diameter,
                depth_mm=min(depth, 12.0),
                shape=shape,
                retain_plug=True,
                plug_clearance_mm=clearance,
                id=hole_id,
            )
            _, plug_mesh = self.ctx.engine.make_hole_and_plug(spec)
            if plug_mesh is not None and len(plug_mesh.faces) > 0:
                lo, hi = node.bbox()
                plug_x = float(hi[0]) + diameter * 0.75 + 4.0
                plug_y = float(0.5 * (lo[1] + hi[1]))
                plug_node = ModelNode(
                    name=f"Пробка Ø{diameter:.1f} ({node.name})",
                    source_mesh=plug_mesh,
                    transform=Transform(pos_xyz=(plug_x, plug_y, 0.0), lift_mm=0.0),
                )
                add_plug_cmd = AddNodeCommand(
                    self.ctx.project,
                    plate.plate_id,
                    plug_node,
                    select=False,
                    label="Добавить пробку отверстия",
                )
                self.ctx.undo_stack.push(
                    CompositeCommand([mod_cmd, add_plug_cmd], label="Отверстие + пробка")
                )
                sync_viewport(self.ctx)
                self._highlighted = (node.node_id, hole_id)
                self.refresh_holes_list()
                self.ctx.set_status(f"Отверстие Ø{diameter:.1f} мм и пробка добавлены на стол", 3500)
                return mod

        self.ctx.undo_stack.push(mod_cmd)
        self._highlighted = (node.node_id, hole_id)
        self.refresh_holes_list()
        self.ctx.set_status(f"Добавлено отверстие Ø{diameter:.1f} мм", 3000)
        return mod

    def delete_hole(self, node_id: str, hole_id: str) -> bool:
        plate = self.ctx.project.active_plate()
        node = plate.get_node(node_id)
        if node is None:
            return False
        before = [copy.deepcopy(m) for m in node.modifier_stack]
        after = [m for m in before if m.id != hole_id]
        if len(after) == len(before):
            return False
        self.ctx.undo_stack.push(
            ModifierCommand(
                self.ctx.project,
                plate.plate_id,
                node.node_id,
                before,
                after,
                label="Удалить дренажное отверстие",
            )
        )
        if self._highlighted == (node_id, hole_id):
            self._highlighted = None
        self.refresh_holes_list()
        self.ctx.set_status("Отверстие удалено", 2500)
        return True

    def clear_all_holes(self) -> None:
        plate = self.ctx.project.active_plate()
        cmds = []
        for node in plate.nodes:
            before = [copy.deepcopy(m) for m in node.modifier_stack]
            after = [m for m in before if m.kind != ModifierKind.HOLE]
            if len(after) != len(before):
                cmds.append(
                    ModifierCommand(
                        self.ctx.project,
                        plate.plate_id,
                        node.node_id,
                        before,
                        after,
                        label="Удалить все отверстия",
                    )
                )
        if cmds:
            self.ctx.undo_stack.push(CompositeCommand(cmds, label="Удалить все отверстия"))
        self._highlighted = None
        self.refresh_holes_list()

    def refresh_holes_list(self) -> None:
        """Rebuild the UI list of placed drain holes and refresh 3D ring overlays."""
        self._refresh_timer.stop()
        scroll = self.holes_list.verticalScrollBar()
        top = scroll.value()
        self.holes_list.blockSignals(True)  # при очистке Qt сам переводит отметку на соседнюю строку
        self.holes_list.clear()
        plate = self.ctx.project.active_plate()

        centers: list[tuple[float, float, float]] = []
        radii: list[float] = []
        focus_pts: list[tuple[float, float, float]] = []
        focus_item: QListWidgetItem | None = None

        for node in plate.nodes:
            for mod in node.active_modifiers(ModifierKind.HOLE):
                p = mod.params
                pos = p.get("pos_xyz", (0.0, 0.0, 0.0))
                pt = (float(pos[0]), float(pos[1]), float(pos[2]))
                diam = float(p.get("diameter_mm", 3.0))
                centers.append(pt)
                radii.append(0.5 * diam)
                item = QListWidgetItem(self.holes_list)
                if (node.node_id, mod.id) == self._highlighted:
                    focus_pts.append(pt)
                    focus_item = item
                item.setData(Qt.ItemDataRole.UserRole, (node.node_id, mod.id, pt))
                item.setSizeHint(QSize(0, 30))

                row_w = QWidget(self.holes_list)
                hl = QHBoxLayout(row_w)
                hl.setContentsMargins(6, 2, 4, 2)
                hl.setSpacing(6)
                lbl = QLabel(
                    f"{mod.label or f'Ø{diam:.1f} мм'} · ({pt[0]:.1f}, {pt[1]:.1f}, {pt[2]:.1f})",
                    row_w,
                )
                lbl.setProperty("dense", True)
                del_btn = QPushButton(row_w)
                del_btn.setIcon(load_icon("delete", size=13))
                del_btn.setIconSize(QSize(13, 13))
                del_btn.setFixedSize(22, 22)
                del_btn.setToolTip("Удалить отверстие")
                del_btn.setProperty("hole", [node.node_id, mod.id])
                del_btn.clicked.connect(self._on_delete_clicked)  # не lambda: она держала бы панель из её же строки
                hl.addWidget(lbl, 1)
                hl.addWidget(del_btn, 0)
                self.holes_list.addItem(item)
                self.holes_list.setItemWidget(item, row_w)

        if focus_item is not None:
            self.holes_list.setCurrentItem(focus_item)
        self.holes_list.blockSignals(False)
        scroll.setValue(top)  # список остаётся там, где его листали

        vp = self.ctx.viewport
        if vp is not None:
            vp.set_rings("drain_holes", centers, radii, color_rgba=(0.96, 0.62, 0.04, 0.9))
            vp.set_markers("drain_hole_focus", focus_pts, color_rgba=(0.13, 0.78, 0.91, 1.0), size_px=12.0)

    def _on_delete_clicked(self) -> None:
        self.delete_hole(*self.sender().property("hole"))

    def _on_hole_row_selected(self, row: int) -> None:
        item = self.holes_list.item(row)
        if item is None:
            return
        data = item.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        nid, hid, pt = data
        self._highlighted = (nid, hid)
        vp = self.ctx.viewport
        if vp is not None:
            vp.set_markers("drain_hole_focus", [pt], color_rgba=(0.13, 0.78, 0.91, 1.0), size_px=12.0)
