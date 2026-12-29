"""Collision Detection tool: highlights colliding pairs in red and focuses camera on click."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtWidgets import (
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.model.contracts import CollisionPair
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, KVRow
from slicer.ui.tools.prepare._helpers import safe_vp_call, sync_viewport
from slicer.ui.tools.tool_base import ToolBase, ToolContext


class CollisionTool(ToolBase):
    """Detects mesh-mesh, mesh-bed, and support-mesh collisions and highlights colliding nodes."""

    tool_id = "collision"
    title = "Проверка коллизий"
    category = "analysis"

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)
        self.pairs: list[CollisionPair] = []
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        sec = CollapsibleSection("Коллизии на столе", expanded=True, parent=self)

        self.btn_check = QPushButton("Проверить коллизии", self)
        self.btn_check.setProperty("accent", True)
        self.btn_check.setIcon(load_icon("collision", size=15))
        self.btn_check.setIconSize(QSize(15, 15))
        self.btn_check.clicked.connect(self.check_collisions)
        sec.add_widget(self.btn_check)

        self.row_count = KVRow("Обнаружено коллизий", "0", parent=self)
        sec.add_widget(self.row_count)

        self.pairs_list = QListWidget(self)
        self.pairs_list.setMinimumHeight(140)
        self.pairs_list.itemClicked.connect(self._on_pair_clicked)
        sec.add_widget(self.pairs_list)

        self.info_label = QLabel("Кликните по строке списка для фокусировки камеры на коллизии.", self)
        self.info_label.setProperty("muted", True)
        self.info_label.setWordWrap(True)
        sec.add_widget(self.info_label)

        root.addWidget(sec)
        root.addStretch(1)

    def activate(self) -> None:
        super().activate()
        self.check_collisions()

    def deactivate(self) -> None:
        safe_vp_call(self.ctx, "set_colliding_nodes", set())
        if self.ctx.viewport is not None:
            self.ctx.viewport.set_markers("collisions", [])
        super().deactivate()

    def check_collisions(self) -> list[CollisionPair]:
        """Run `project.detect_collisions()` and highlight colliding nodes in red in viewport."""
        plate = self.ctx.project.active_plate()
        pairs = self.ctx.project.detect_collisions(plate.plate_id)
        self.pairs = list(pairs)
        self.pairs_list.clear()

        colliding_ids: set[str] = set()
        marker_pts: list[tuple[float, float, float]] = []

        for idx, pair in enumerate(self.pairs):
            na = plate.get_node(pair.node_a_id)
            nb = plate.get_node(pair.node_b_id) if pair.node_b_id != "__bed__" else None
            name_a = na.name if na is not None else pair.node_a_id
            name_b = nb.name if nb is not None else ("граница стола" if pair.node_b_id == "__bed__" else pair.node_b_id)

            if na is not None:
                colliding_ids.add(na.node_id)
            if nb is not None:
                colliding_ids.add(nb.node_id)

            if pair.kind == "mesh_bed":
                text = f"Вне стола: {name_a} (+{pair.overlap_mm:.2f} мм)"
            elif pair.kind == "support_mesh":
                text = f"Поддержка ↔ модель: {name_a} → {name_b} ({pair.overlap_mm:.2f} мм)"
            else:
                text = f"Пересечение: {name_a} ↔ {name_b} ({pair.overlap_mm:.2f} мм)"

            if na is not None:
                lo, hi = na.bbox()
                c = 0.5 * (lo + hi)
                marker_pts.append((float(c[0]), float(c[1]), float(c[2])))

            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.pairs_list.addItem(item)

        self.row_count.set_value(str(len(self.pairs)), tone="ok" if not self.pairs else "danger")
        safe_vp_call(self.ctx, "set_colliding_nodes", colliding_ids)
        if self.ctx.viewport is not None:
            self.ctx.viewport.set_markers("collisions", marker_pts, color_rgba=(0.94, 0.27, 0.27, 1.0), size_px=10.0)

        if self.pairs:
            msg = f"Найдено коллизий: {len(self.pairs)}"
        else:
            msg = "Коллизий и выходов за границы стола не обнаружено."
        self.info_label.setText(msg)
        self.ctx.set_status(msg, 3500)
        return self.pairs

    def focus_pair(self, index: int) -> None:
        if not (0 <= index < len(self.pairs)):
            return
        pair = self.pairs[index]
        plate = self.ctx.project.active_plate()
        ids = [nid for nid in (pair.node_a_id, pair.node_b_id) if nid != "__bed__" and plate.get_node(nid) is not None]
        if ids:
            plate.select(ids, replace=True)
            self.ctx.project.signals.selection_changed.emit(sorted(plate.selected_ids))
            sync_viewport(self.ctx)
            if self.ctx.viewport is not None:
                self.ctx.viewport.fit_view(ids)

    def _on_pair_clicked(self, item: QListWidgetItem) -> None:
        idx = item.data(Qt.ItemDataRole.UserRole)
        if idx is not None:
            self.focus_pair(int(idx))
