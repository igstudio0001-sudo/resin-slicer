"""Central `ActionRegistry` and context-aware keyboard shortcut router for `slicer`.

Rules:
- `Delete` / `Backspace` is routed to `ToolHost` (`handle_key_press` / `route_key_press`)
  FIRST before falling back to deleting selected scene models, so editing/deleting
  supports in Support Edit mode NEVER deletes the model!
- Single-key shortcuts (`W/E/R/Q/F/O/Home/Delete`) are never stolen when focus is inside
  an editable text/number input (`QLineEdit`, `QSpinBox`, `QDoubleSpinBox`, `QTextEdit`, etc.).
- `Ctrl+Z` / `Ctrl+Y` / `Ctrl+Shift+Z` delegate to `Layer2DCanvas` when it has focus,
  otherwise invoke global scene `CommandStack` undo/redo.
"""
from __future__ import annotations

from typing import Any, Callable

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QAction, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSlider,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QLineEdit,
    QPlainTextEdit,
    QTextEdit,
    QWidget,
)

from slicer.ui.common.icons import icon as load_icon


def is_text_input_widget(widget: QWidget | None) -> bool:
    """Return True if `widget` accepts direct keyboard text/number editing."""
    if widget is None:
        return False
    if isinstance(widget, (QLineEdit, QAbstractSpinBox, QTextEdit, QPlainTextEdit)):
        return True
    if isinstance(widget, QComboBox) and widget.isEditable():
        return True
    return False


def route_key_to_tool_host(tool_host: Any, event: QKeyEvent) -> bool:
    """Route `event` to `ToolHost` using either `handle_key_press` or `route_key_press`."""
    if tool_host is None:
        return False
    handler = getattr(tool_host, "handle_key_press", None)
    if callable(handler):
        return bool(handler(event))
    router = getattr(tool_host, "route_key_press", None)
    if callable(router):
        return bool(router(event))
    return False


class ActionRegistry(QObject):
    """Named `QAction` registry + context-aware shortcut event filter."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._actions: dict[str, QAction] = {}
        self._callbacks: dict[str, Callable[[], None]] = {}
        self._tool_host: Any = None
        self._layer_canvas: Any = None
        self._viewport: Any = None

    def bind_context(
        self,
        *,
        tool_host: Any = None,
        layer_canvas: Any = None,
        viewport: Any = None,
    ) -> None:
        """Bind context targets consulted before global fallbacks."""
        if tool_host is not None:
            self._tool_host = tool_host
        if layer_canvas is not None:
            self._layer_canvas = layer_canvas
        if viewport is not None:
            self._viewport = viewport

    def register(
        self,
        action_id: str,
        text: str,
        callback: Callable[[], None],
        *,
        shortcut: str | None = None,
        icon_name: str = "",
        tooltip: str = "",
        checkable: bool = False,
        add_shortcut_to_action: bool = False,
    ) -> QAction:
        """Register a named `QAction` and store its callback."""
        act = QAction(text, self)
        if icon_name:
            act.setIcon(load_icon(icon_name, size=16))
        if tooltip:
            act.setToolTip(tooltip)
        elif shortcut:
            act.setToolTip(f"{text} ({shortcut})")
        act.setCheckable(checkable)
        if shortcut and add_shortcut_to_action:
            act.setShortcut(QKeySequence(shortcut))
        elif shortcut:
            # Display shortcut hint in menus without Qt stealing context-aware routing
            act.setShortcut(QKeySequence(shortcut))
            act.setShortcutContext(Qt.ShortcutContext.WidgetShortcut)
        act.triggered.connect(lambda _checked=False, cb=callback: cb())
        self._actions[action_id] = act
        self._callbacks[action_id] = callback
        return act

    def get(self, action_id: str) -> QAction | None:
        return self._actions.get(action_id)

    def trigger(self, action_id: str) -> bool:
        cb = self._callbacks.get(action_id)
        if cb is not None:
            act = self._actions.get(action_id)
            if act is not None and not act.isEnabled():
                return False
            return cb() is not False  # `False` — действию сейчас нечего делать, клавиша свободна
        return False

    def all_actions(self) -> dict[str, QAction]:
        return dict(self._actions)

    # ------------------------------------------------------------------
    # Context-Aware Shortcut Event Filter
    # ------------------------------------------------------------------

    def install_on(self, target: QObject) -> None:
        """Install this registry as an event filter on `MainWindow` or `QApplication`."""
        target.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            if self.handle_key_event(event):
                event.accept()
                return True
        return super().eventFilter(watched, event)

    def handle_key_event(self, event: QKeyEvent) -> bool:
        """Dispatch a `QKeyEvent` with strict context priority. Return True if consumed."""
        key = event.key()
        mods = event.modifiers()
        ctrl = bool(mods & Qt.KeyboardModifier.ControlModifier)
        shift = bool(mods & Qt.KeyboardModifier.ShiftModifier)
        alt = bool(mods & Qt.KeyboardModifier.AltModifier)

        focus_w = QApplication.focusWidget()
        in_text = is_text_input_widget(focus_w)

        # 1. Ctrl-modified global shortcuts (work everywhere except copy/paste inside text boxes)
        if ctrl and not alt:
            if key == Qt.Key.Key_O:
                return self.trigger("file.open")
            if key == Qt.Key.Key_S:
                return self.trigger("file.save_as" if shift else "file.save")
            if key == Qt.Key.Key_Z:
                if self._layer_canvas is not None and focus_w is self._layer_canvas:
                    return bool(self._layer_canvas.redo() if shift else self._layer_canvas.undo())
                if in_text:
                    return False
                return self.trigger("edit.redo" if shift else "edit.undo")
            if key == Qt.Key.Key_Y:
                if self._layer_canvas is not None and focus_w is self._layer_canvas:
                    return bool(self._layer_canvas.redo())
                if in_text:
                    return False
                return self.trigger("edit.redo")
            if key == Qt.Key.Key_D and not in_text:
                return self.trigger("edit.duplicate")
            if key == Qt.Key.Key_A and not in_text:  # в правке опор выбираются опоры, а не модели
                return route_key_to_tool_host(self._tool_host, event) or self.trigger("edit.select_all")
            if key == Qt.Key.Key_C and not in_text:
                return self.trigger("edit.copy")
            if key == Qt.Key.Key_X and not in_text:
                return self.trigger("edit.cut")
            if key == Qt.Key.Key_V and not in_text:
                return self.trigger("edit.paste")
            views = {Qt.Key.Key_1: "view.back", Qt.Key.Key_3: "view.left", Qt.Key.Key_7: "view.bottom"}
            if key in views and not in_text:
                return self.trigger(views[key])

        if key == Qt.Key.Key_F1:
            return self.trigger("help.hotkeys")

        # Never hijack plain typing inside line edits / spin boxes
        if in_text:
            return False

        # 2. Delete / Backspace: ALWAYS route to ToolHost FIRST, or editing supports would delete the model
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and not ctrl and not alt:
            if route_key_to_tool_host(self._tool_host, event):
                return True
            return self.trigger("edit.delete")

        # 3. Escape: let active viewport gizmo drag cancel, else ToolHost, else close tool / clear selection
        if key == Qt.Key.Key_Escape:
            if self._viewport is not None:
                gizmo = getattr(self._viewport, "_gizmo", None)
                if gizmo is not None and getattr(gizmo, "is_dragging", False):
                    return False  # let viewport.keyPressEvent cancel gizmo drag
            if route_key_to_tool_host(self._tool_host, event):
                return True
            return self.trigger("nav.escape")

        # 4. Let active ToolHost inspect any remaining non-Ctrl key first
        if not ctrl and not alt and route_key_to_tool_host(self._tool_host, event):
            return True

        # 5. Single-key viewport / gizmo shortcuts
        if not ctrl and not alt:
            if key == Qt.Key.Key_W:
                return self.trigger("gizmo.move")
            if key == Qt.Key.Key_E:
                return self.trigger("gizmo.rotate")
            if key == Qt.Key.Key_R:
                return self.trigger("gizmo.scale")
            if key == Qt.Key.Key_Q:
                return self.trigger("gizmo.select")
            if key == Qt.Key.Key_F:
                return self.trigger("view.fit")
            if key == Qt.Key.Key_Home:
                return self.trigger("view.reset_camera")
            if key in (Qt.Key.Key_O, Qt.Key.Key_5):
                return self.trigger("view.toggle_ortho")
            if key == Qt.Key.Key_F2:
                return self.trigger("edit.rename")
            views = {Qt.Key.Key_1: "view.front", Qt.Key.Key_3: "view.right", Qt.Key.Key_7: "view.top"}
            if key in views:
                return self.trigger(views[key])
            if key == Qt.Key.Key_0:
                return self.trigger("view.reset_camera")
            steps = {
                Qt.Key.Key_Up: "layer.up", Qt.Key.Key_Down: "layer.down",
                Qt.Key.Key_PageUp: "layer.up10", Qt.Key.Key_PageDown: "layer.down10",
            }
            if key in steps and not isinstance(focus_w, (QAbstractItemView, QAbstractSlider, QComboBox)):
                return self.trigger(steps[key])

        return False


__all__ = [
    "ActionRegistry",
    "is_text_input_widget",
    "route_key_to_tool_host",
]
