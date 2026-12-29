"""Mirror Supports tool (`SupportsMirrorTool`) across X or Y plane."""
from __future__ import annotations

import copy

import numpy as np
from PySide6.QtWidgets import (
    QCheckBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.support_builder import build_graph_mesh
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.widgets import CollapsibleSection, LabeledRow, SegmentedControl
from slicer.ui.tools.tool_base import ToolBase, ToolContext

from ._common import (
    commit_support_graph,
    current_profile,
    mirror_support_graph,
    target_node,
)

_MIRROR_GHOST_KEY = "mirror_support_preview"


class SupportsMirrorTool(ToolBase):
    """Mirror existing supports across X or Y plane with replace/append (`tool_id='support_mirror'`)."""

    tool_id = "support_mirror"
    title = "Зеркало поддержек"
    category = "supports"
    follows = ("selection_changed", "scene_changed", "transform_changed", "supports_changed")

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(ctx, parent)

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        sec = CollapsibleSection("Настройки зеркалирования", expanded=True, parent=self)

        self.plane_seg = SegmentedControl(
            [("x", "Плоскость X"), ("y", "Плоскость Y")],
            parent=sec,
        )
        self.plane_seg.current_changed.connect(self.refresh)

        self.center_seg = SegmentedControl(
            [("model", "Центр модели"), ("bed", "Центр стола")],
            parent=sec,
        )
        self.center_seg.current_changed.connect(self.refresh)

        self.mode_seg = SegmentedControl(
            [("append", "Добавить"), ("replace", "Заменить")],
            parent=sec,
        )
        self.mode_seg.current_changed.connect(self.refresh)

        self.cb_preview = QCheckBox("Показать предпросмотр во вьюпорте", sec)
        self.cb_preview.setChecked(True)
        self.cb_preview.stateChanged.connect(self.refresh)

        sec.add_widget(LabeledRow("Плоскость:", self.plane_seg, label_width=70))
        sec.add_widget(LabeledRow("Ось симм.:", self.center_seg, label_width=70))
        sec.add_widget(LabeledRow("Режим:", self.mode_seg, label_width=70))
        sec.add_widget(self.cb_preview)
        root.addWidget(sec)

        self.btn_apply = QPushButton("Отразить поддержки", self)
        self.btn_apply.setIcon(load_icon("support_mirror", size=15))
        self.btn_apply.setProperty("accent", True)
        self.btn_apply.clicked.connect(self.apply)
        root.addWidget(self.btn_apply)

        hint = QLabel(
            "«Добавить» создаёт симметричную копию всех текущих опор.\n"
            "«Заменить» переносит опоры на противоположную сторону.",
            self,
        )
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        root.addWidget(hint)
        root.addStretch(1)

    def axis(self) -> str:
        return self.plane_seg.current_key() or "x"

    def set_axis(self, axis: str) -> None:
        self.plane_seg.set_current_key(axis.lower(), emit=True)

    def replace_mode(self) -> bool:
        return self.mode_seg.current_key() == "replace"

    def set_replace_mode(self, replace: bool) -> None:
        self.mode_seg.set_current_key("replace" if replace else "append", emit=True)

    def _plane_coord_for(self, node) -> float:
        if self.center_seg.current_key() == "bed":
            return 0.0
        lo, hi = node.bbox()
        ax = 0 if self.axis() == "x" else 1
        return 0.5 * float(lo[ax] + hi[ax])

    def _clear_preview(self) -> None:
        if self.ctx.viewport is not None:
            self.ctx.viewport.set_ghost_mesh(_MIRROR_GHOST_KEY, None, None)

    def refresh(self, *_args) -> None:
        """Призрачные опоры там, куда их сейчас поставила бы кнопка."""
        vp = self.ctx.viewport
        if vp is None or not self.cb_preview.isChecked():
            self._clear_preview()
            return
        node = target_node(self.ctx)
        if node is None or node.supports.is_empty():
            self._clear_preview()
            return
        plane_c = self._plane_coord_for(node)
        mir = mirror_support_graph(node.supports, self.axis(), replace=True, plane_coord=plane_c)
        mesh = build_graph_mesh(mir, current_profile(self.ctx), include_raft=False)
        if mesh is None or len(mesh.faces) == 0:
            self._clear_preview()
            return
        vp.set_ghost_mesh(
            _MIRROR_GHOST_KEY,
            np.ascontiguousarray(mesh.vertices, dtype=np.float32),
            np.ascontiguousarray(mesh.faces, dtype=np.uint32),
            (0.13, 0.78, 0.91, 0.38),
        )

    def activate(self) -> None:
        super().activate()
        self.refresh()

    def deactivate(self) -> None:
        self._clear_preview()
        super().deactivate()

    def apply(self) -> None:
        node = target_node(self.ctx)
        if node is None or node.supports.is_empty():
            self.ctx.set_status("У выбранной модели нет поддержек для зеркалирования", 3000)
            return
        before = copy.deepcopy(node.supports)
        plane_c = self._plane_coord_for(node)
        after = mirror_support_graph(
            before,
            axis=self.axis(),
            replace=self.replace_mode(),
            plane_coord=plane_c,
        )
        note = commit_support_graph(
            self.ctx,
            node,
            before,
            after,
            label=f"Зеркало поддержек ({self.axis().upper()})",
        )
        self._refresh_timer.stop()  # опоры уже отражены, призрачные только мешали бы их разглядеть
        self._clear_preview()
        self.ctx.set_status(
            f"Поддержки отражены по оси {self.axis().upper()} ({len(after.edges)} сегм.){note}",
            3000,
        )
