"""Scene Tree panel (`SceneTreePanel`).

Displays all `ModelNode` instances on the active `BuildPlate` with:
- Visibility eye toggle (`visible`)
- Lock toggle (`locked`)
- Inline modifier & warning badges (`[H]` hollow, `[O]` holes, `[S]` supports, `⚠` out-of-bed)
- Bidirectional multi-selection synchronized with `Project`
- Context menu: Duplicate, Move to Plate ->, Export STL / Quad OBJ, Delete
"""
from __future__ import annotations

from typing import Iterable

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QToolButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from slicer.model.contracts import ModifierKind
from slicer.model.scene import ModelNode, Project
from slicer.ui.common.i18n import tr_ru
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import TOKENS, mono_font, ui_font

_ROLE_NODE_ID = int(Qt.ItemDataRole.UserRole) + 1


class _SceneRowControls(QWidget):
    """Inline visibility + lock icon buttons rendered in each tree row."""

    visibility_toggled = Signal(str, bool)
    lock_toggled = Signal(str, bool)

    def __init__(
        self,
        node_id: str,
        visible: bool,
        locked: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._node_id = node_id

        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 0, 2, 0)
        layout.setSpacing(2)

        self.vis_btn = QToolButton(self)
        self.vis_btn.setCheckable(True)
        self.vis_btn.setChecked(visible)
        self.vis_btn.setFixedSize(22, 22)
        self.vis_btn.setIconSize(QSize(14, 14))
        self.vis_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.vis_btn.setToolTip("Показать / Скрыть")
        self.vis_btn.clicked.connect(self._on_vis_clicked)

        self.lock_btn = QToolButton(self)
        self.lock_btn.setCheckable(True)
        self.lock_btn.setChecked(locked)
        self.lock_btn.setFixedSize(22, 22)
        self.lock_btn.setIconSize(QSize(14, 14))
        self.lock_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lock_btn.setToolTip("Заблокировать / Разблокировать")
        self.lock_btn.clicked.connect(self._on_lock_clicked)

        layout.addWidget(self.vis_btn)
        layout.addWidget(self.lock_btn)

        self._sync_icons()

    def _sync_icons(self) -> None:
        vis = self.vis_btn.isChecked()
        locked = self.lock_btn.isChecked()
        self.vis_btn.setIcon(
            load_icon("eye" if vis else "eye_off", TOKENS["text.primary"] if vis else TOKENS["text.disabled"], size=14)
        )
        self.lock_btn.setIcon(
            load_icon("lock" if locked else "unlock", TOKENS["status.warn"] if locked else TOKENS["text.muted"], size=14)
        )

    def _on_vis_clicked(self, checked: bool) -> None:
        self._sync_icons()
        self.visibility_toggled.emit(self._node_id, bool(checked))

    def _on_lock_clicked(self, checked: bool) -> None:
        self._sync_icons()
        self.lock_toggled.emit(self._node_id, bool(checked))


def _format_badges(node: ModelNode, project: Project) -> tuple[str, str]:
    """Return `(badge_text, tone_color)` summarizing node modifiers, supports, and bed bounds."""
    tags: list[str] = []
    has_warn = False
    if node.has_modifier(ModifierKind.HOLLOW):
        tags.append("[H]")
    if node.has_modifier(ModifierKind.HOLE):
        tags.append("[O]")
    if not node.supports.is_empty():
        tags.append("[S!]" if node.supports_stale else "[S]")
        if node.supports_stale:
            has_warn = True
    if node.visible and not node.fits_on_bed(project.printer):
        tags.append("⚠")
        has_warn = True
    text = " ".join(tags)
    color = TOKENS["status.danger"] if "⚠" in tags else (TOKENS["status.warn"] if has_warn else TOKENS["accent.hover"])
    return text, color


class SceneTreePanel(QWidget):
    """Dockable Scene Tree showing active plate models, badges, toggles, and context actions."""

    selection_changed = Signal(list)  # list[str] node_ids
    copy_requested = Signal(list)  # list[str] node_ids
    paste_requested = Signal()
    rename_requested = Signal(str)  # node_id
    split_requested = Signal()
    merge_requested = Signal()
    duplicate_requested = Signal(list)  # list[str] node_ids
    delete_requested = Signal(list)  # list[str] node_ids
    move_to_plate_requested = Signal(list, str)  # (node_ids, target_plate_id)
    export_mesh_requested = Signal(list, str)  # (node_ids, "stl" | "quad_obj")
    visibility_changed = Signal(str, bool)  # (node_id, visible)
    lock_changed = Signal(str, bool)  # (node_id, locked)

    def __init__(self, project: Project | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._project: Project | None = None
        self._syncing: bool = False
        self._item_by_id: dict[str, QTreeWidgetItem] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 4)
        root.setSpacing(4)

        # Header bar
        hdr = QFrame(self)
        hdr_layout = QHBoxLayout(hdr)
        hdr_layout.setContentsMargins(2, 0, 2, 0)
        hdr_layout.setSpacing(6)

        self._title_lbl = QLabel(tr_ru("scene.tree"), hdr)
        self._title_lbl.setFont(ui_font(9.0, bold=True))

        self._count_badge = QLabel("0", hdr)
        self._count_badge.setFont(mono_font(8.0, bold=True))
        self._count_badge.setStyleSheet(
            f"background-color: {TOKENS['bg.active']}; color: {TOKENS['text.primary']};"
            f" border-radius: 8px; padding: 1px 6px;"
        )

        self._select_all_btn = QToolButton(hdr)
        self._select_all_btn.setIcon(load_icon("select", size=14))
        self._select_all_btn.setFixedSize(22, 22)
        self._select_all_btn.setToolTip("Выбрать все модели (Ctrl+A)")
        self._select_all_btn.clicked.connect(self._on_select_all_clicked)

        self._show_all_btn = QToolButton(hdr)
        self._show_all_btn.setIcon(load_icon("eye", size=14))
        self._show_all_btn.setFixedSize(22, 22)
        self._show_all_btn.setToolTip("Показать все модели")
        self._show_all_btn.clicked.connect(self._on_show_all_clicked)

        hdr_layout.addWidget(self._title_lbl, 1)
        hdr_layout.addWidget(self._count_badge, 0)
        hdr_layout.addWidget(self._select_all_btn, 0)
        hdr_layout.addWidget(self._show_all_btn, 0)
        root.addWidget(hdr)

        # Tree widget: Col 0 = Name, Col 1 = Badges, Col 2 = Eye/Lock buttons
        self.tree = QTreeWidget(self)
        self.tree.setColumnCount(3)
        self.tree.setHeaderHidden(True)
        self.tree.setRootIsDecorated(False)
        self.tree.setIndentation(4)
        self.tree.setTextElideMode(Qt.TextElideMode.ElideMiddle)  # у копий отличается только конец имени
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._show_context_menu)
        self.tree.itemSelectionChanged.connect(self._on_tree_selection_changed)

        header = self.tree.header()
        header.setStretchLastSection(False)
        header.resizeSection(1, 78)
        header.resizeSection(2, 52)
        try:
            from PySide6.QtWidgets import QHeaderView

            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        except Exception:
            pass

        root.addWidget(self.tree, 1)

        if project is not None:
            self.set_project(project)

    def set_project(self, project: Project | None) -> None:
        if self._project is not None:
            self._disconnect_project(self._project)
        self._project = project
        if self._project is not None:
            self._connect_project(self._project)
        self.refresh()

    def _connect_project(self, project: Project) -> None:
        sig = project.signals
        sig.plate_changed.connect(self._on_project_refresh)
        sig.scene_changed.connect(self._on_project_refresh)
        sig.selection_changed.connect(self._on_project_selection_changed)
        sig.transform_changed.connect(self._on_nodes_mutated)
        sig.modifiers_changed.connect(self._on_node_mutated)
        sig.supports_changed.connect(self._on_node_mutated)
        sig.profile_changed.connect(self._on_project_refresh)

    def _disconnect_project(self, project: Project) -> None:
        sig = project.signals
        for s, slot in (
            (sig.plate_changed, self._on_project_refresh),
            (sig.scene_changed, self._on_project_refresh),
            (sig.selection_changed, self._on_project_selection_changed),
            (sig.transform_changed, self._on_nodes_mutated),
            (sig.modifiers_changed, self._on_node_mutated),
            (sig.supports_changed, self._on_node_mutated),
            (sig.profile_changed, self._on_project_refresh),
        ):
            try:
                s.disconnect(slot)
            except (RuntimeError, TypeError):
                pass

    def _on_project_refresh(self, *_args: object) -> None:
        self.refresh()

    def _on_nodes_mutated(self, _node_ids: list[str]) -> None:
        self._refresh_badges_only()

    def _on_node_mutated(self, _node_id: str) -> None:
        self._refresh_badges_only()

    def _refresh_badges_only(self) -> None:
        if self._project is None:
            return
        plate = self._project.active_plate()
        for node in plate.nodes:
            item = self._item_by_id.get(node.node_id)
            if item is None:
                self.refresh()
                return
            badges, color = _format_badges(node, self._project)
            item.setText(1, badges)
            from PySide6.QtGui import QColor

            item.setForeground(1, QColor(color))

    def refresh(self) -> None:
        """Rebuild rows for the active plate while preserving selection."""
        self._syncing = True
        try:
            self.tree.clear()
            self._item_by_id.clear()
            if self._project is None:
                self._count_badge.setText("0")
                return

            plate = self._project.active_plate()
            self._count_badge.setText(str(len(plate.nodes)))
            from PySide6.QtGui import QColor

            for node in plate.nodes:
                item = QTreeWidgetItem(self.tree)
                item.setData(0, _ROLE_NODE_ID, node.node_id)
                item.setText(0, node.name)
                if not node.visible:
                    item.setForeground(0, QColor(TOKENS["text.disabled"]))
                elif node.locked:
                    item.setForeground(0, QColor(TOKENS["text.muted"]))

                badges, badge_color = _format_badges(node, self._project)
                item.setText(1, badges)
                item.setFont(1, mono_font(8.0, bold=True))
                item.setForeground(1, QColor(badge_color))
                item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

                ext = node.extents_xyz()
                tip = f"{node.name}\n{ext[0]:.1f} × {ext[1]:.1f} × {ext[2]:.1f} мм"
                if not node.fits_on_bed(self._project.printer):
                    tip += "\n⚠ Выходит за пределы стола!"
                item.setToolTip(0, tip)
                item.setToolTip(1, tip)

                controls = _SceneRowControls(
                    node.node_id,
                    visible=node.visible,
                    locked=node.locked,
                    parent=self.tree,
                )
                controls.visibility_toggled.connect(self._on_row_visibility_toggled)
                controls.lock_toggled.connect(self._on_row_lock_toggled)
                item.setSizeHint(2, QSize(0, 28))  # строка ниже кнопок обрезала значки
                self.tree.setItemWidget(item, 2, controls)

                self._item_by_id[node.node_id] = item
                if node.node_id in plate.selected_ids:
                    item.setSelected(True)
        finally:
            self._syncing = False

    def selected_node_ids(self) -> list[str]:
        ids: list[str] = []
        for item in self.tree.selectedItems():
            nid = item.data(0, _ROLE_NODE_ID)
            if nid:
                ids.append(str(nid))
        return ids

    def _on_project_selection_changed(self, node_ids: Iterable[str]) -> None:
        if self._syncing:
            return
        wanted = set(node_ids)
        self._syncing = True
        try:
            self.tree.clearSelection()
            for nid, item in self._item_by_id.items():
                if nid in wanted:
                    item.setSelected(True)
        finally:
            self._syncing = False

    def _on_tree_selection_changed(self) -> None:
        if self._syncing or self._project is None:
            return
        ids = self.selected_node_ids()
        plate = self._project.active_plate()
        if set(ids) == plate.selected_ids:
            return
        self._syncing = True
        try:
            selected = plate.select(ids, replace=True)
            self._project.signals.selection_changed.emit(selected)
            self.selection_changed.emit(selected)
        finally:
            self._syncing = False

    def _on_row_visibility_toggled(self, node_id: str, visible: bool) -> None:
        if self._project is None:
            return
        plate = self._project.active_plate()
        node = plate.get_node(node_id)
        if node is None:
            return
        node.visible = bool(visible)
        self._project.mark_dirty(True)
        self._project.signals.scene_changed.emit(plate.plate_id)
        self._project.signals.estimate_changed.emit(self._project.estimate_plate(plate.plate_id))
        self.visibility_changed.emit(node_id, bool(visible))

    def _on_row_lock_toggled(self, node_id: str, locked: bool) -> None:
        if self._project is None:
            return
        plate = self._project.active_plate()
        node = plate.get_node(node_id)
        if node is None:
            return
        node.locked = bool(locked)
        self._project.mark_dirty(True)
        self._project.signals.scene_changed.emit(plate.plate_id)
        self.lock_changed.emit(node_id, bool(locked))

    def _on_select_all_clicked(self) -> None:
        if self._project is None:
            return
        plate = self._project.active_plate()
        selected = plate.select_all()
        self._project.signals.selection_changed.emit(selected)

    def _on_show_all_clicked(self) -> None:
        if self._project is None:
            return
        plate = self._project.active_plate()
        changed = False
        for node in plate.nodes:
            if not node.visible:
                node.visible = True
                changed = True
        if changed:
            self._project.mark_dirty(True)
            self._project.signals.scene_changed.emit(plate.plate_id)
            self._project.signals.estimate_changed.emit(self._project.estimate_plate(plate.plate_id))

    def _show_context_menu(self, pos) -> None:
        if self._project is None:
            return
        item = self.tree.itemAt(pos)
        if item is not None and not item.isSelected():
            self.tree.clearSelection()
            item.setSelected(True)
        ids = self.selected_node_ids()
        if ids:
            self.build_context_menu(ids).exec(self.tree.viewport().mapToGlobal(pos))

    def build_context_menu(self, ids: list[str]) -> QMenu:
        """Меню правой кнопки для моделей `ids` — одно и то же в списке и в 3D-виде."""
        menu = QMenu(self)

        copy_act = QAction(load_icon("copy", size=14), "Копировать (Ctrl+C)", menu)
        copy_act.triggered.connect(lambda: self.copy_requested.emit(ids))
        menu.addAction(copy_act)
        menu.addAction("Вставить (Ctrl+V)").triggered.connect(lambda _=False: self.paste_requested.emit())

        dup_act = QAction(load_icon("copy", size=14), "Дублировать (Ctrl+D)", menu)
        dup_act.triggered.connect(lambda: self.duplicate_requested.emit(ids))
        menu.addAction(dup_act)

        if len(ids) == 1:
            menu.addAction("Переименовать… (F2)").triggered.connect(lambda _=False: self.rename_requested.emit(ids[0]))
            menu.addAction(load_icon("split", size=14), "Разделить на отдельные части").triggered.connect(
                lambda _=False: self.split_requested.emit()
            )
        else:
            menu.addAction(load_icon("merge", size=14), "Объединить в одну модель").triggered.connect(
                lambda _=False: self.merge_requested.emit()
            )

        # Move to Plate submenu
        active_id = self._project.active_plate_id
        other_plates = [p for p in self._project.plates if p.plate_id != active_id]
        move_menu = menu.addMenu("Переместить на стол")
        if other_plates:
            for p in other_plates:
                act = QAction(p.name, move_menu)
                act.triggered.connect(lambda _=False, pid=p.plate_id: self.move_to_plate_requested.emit(ids, pid))
                move_menu.addAction(act)
        else:
            empty_act = QAction("(нет других столов)", move_menu)
            empty_act.setEnabled(False)
            move_menu.addAction(empty_act)

        menu.addSeparator()

        exp_stl = QAction(load_icon("export", size=14), "Экспорт STL...", menu)
        exp_stl.triggered.connect(lambda: self.export_mesh_requested.emit(ids, "stl"))
        menu.addAction(exp_stl)

        plate = self._project.active_plate()
        if any(n is not None and not n.supports.is_empty() for n in map(plate.get_node, ids)):
            exp_sup = QAction(load_icon("support_auto", size=14), "Экспорт STL вместе с опорами...", menu)
            exp_sup.triggered.connect(lambda: self.export_mesh_requested.emit(ids, "stl_supports"))
            menu.addAction(exp_sup)

        exp_obj = QAction(load_icon("remesh", size=14), "Экспорт Quad OBJ...", menu)
        exp_obj.triggered.connect(lambda: self.export_mesh_requested.emit(ids, "quad_obj"))
        menu.addAction(exp_obj)

        menu.addSeparator()

        del_act = QAction(load_icon("delete", TOKENS["status.danger"], size=14), "Удалить (Delete)", menu)
        del_act.triggered.connect(lambda: self.delete_requested.emit(ids))
        menu.addAction(del_act)
        return menu


__all__ = ["SceneTreePanel"]
