"""Phase 0 frozen interactive tool framework (`ToolContext`, `ToolBase`, `ToolHost`)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from PySide6.QtCore import QSize, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from slicer.ui.viewport.interface import PickResult, ViewportController


@dataclass
class ToolContext:
    """Dependency container injected into every interactive tool."""

    project: Any
    viewport: ViewportController | None
    engine: Any
    job_manager: Any
    undo_stack: Any
    status_cb: Callable[[str, int], None] | None = None

    def set_status(self, message: str, timeout_ms: int = 0) -> None:
        if self.status_cb is not None:
            self.status_cb(message, timeout_ms)


class ToolBase(QWidget):
    """Base widget & interaction controller for all Prepare/Repair/Support/Analysis tools."""

    tool_id: str = ""
    title: str = ""
    category: str = ""
    # Сигналы `ProjectSignals`, после которых открытой панели пора обновиться. Смена стола шлёт и `selection_changed`.
    follows: tuple[str, ...] = ()

    finished = Signal()
    status_message = Signal(str)

    def __init__(self, ctx: ToolContext, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self._active = False
        self._followed: Any = None  # сигналы проекта, пока панель открыта
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self.refresh)

    @property
    def is_active(self) -> bool:
        return self._active

    def activate(self) -> None:
        """Called when the tool becomes the active tool in `ToolHost`."""
        self._active = True
        self._unfollow()
        if self.follows:
            self._followed = self.ctx.project.signals
            for name in self.follows:
                getattr(self._followed, name).connect(self._queue_refresh)

    def deactivate(self) -> None:
        """Called before another tool activates or the tool panel closes."""
        self._active = False
        self._unfollow()

    def _unfollow(self) -> None:
        self._refresh_timer.stop()
        if self._followed is not None:
            for name in self.follows:
                getattr(self._followed, name).disconnect(self._queue_refresh)
            self._followed = None

    def _queue_refresh(self, *_args: object) -> None:
        """Одно действие шлёт сигнал за каждую модель, а панель обновляется один раз, когда оно закончится."""
        self._refresh_timer.start()

    def refresh(self) -> None:
        """Показать то, что в модели сейчас: её меняют и мимо панели (отмена, сдвиг, выбор другой модели)."""

    def on_pick(self, result: PickResult) -> None:
        """Handle a 3D viewport click pick."""

    def on_hover(self, result: PickResult) -> None:
        """Handle a 3D viewport hover pick."""

    def on_drag(self, start: PickResult, current: PickResult) -> None:
        """Handle a 3D viewport drag update."""

    def on_drag_end(self, start: PickResult, end: PickResult) -> None:
        """Handle completion of a 3D viewport drag."""

    def on_marquee(self, rect_xywh: tuple[int, int, int, int], hit_ids: list[str]) -> None:
        """Handle a 2D marquee box selection."""

    def on_key_press(self, event: QKeyEvent) -> bool:
        """Handle keyboard shortcut while active. Return True if consumed."""
        return False

    def apply(self) -> None:
        """Commit pending tool operation."""

    def cancel(self) -> None:
        """Abort pending tool operation and close."""
        self.finished.emit()

    def reset(self) -> None:
        """Reset tool inputs to default values."""


class _CurrentPageStack(QStackedWidget):
    """Стопка, размер которой задаёт открытая страница, а не самая широкая из всех."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.currentChanged.connect(lambda _i: self.updateGeometry())

    def sizeHint(self) -> QSize:
        page = self.currentWidget()
        return page.sizeHint() if page is not None else super().sizeHint()

    def minimumSizeHint(self) -> QSize:
        page = self.currentWidget()
        return page.minimumSizeHint() if page is not None else super().minimumSizeHint()


class ToolHost(QWidget):
    """Dockable panel hosting registered `ToolBase` instances and routing viewport/key events."""

    active_tool_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._tools: dict[str, ToolBase] = {}
        self._current_id: str = ""
        self._header_shown = True
        self._viewport: ViewportController | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)

        self._header = QWidget(self)
        hdr_layout = QHBoxLayout(self._header)
        hdr_layout.setContentsMargins(6, 4, 6, 4)
        self._title_label = QLabel("", self._header)
        self._close_btn = QPushButton("×", self._header)
        self._close_btn.setFixedSize(22, 22)
        self._close_btn.setStyleSheet("padding: 0px; min-height: 0px;")
        self._close_btn.setToolTip("Закрыть инструмент")
        self._close_btn.clicked.connect(self.deactivate_current)
        hdr_layout.addWidget(self._title_label, 1)
        hdr_layout.addWidget(self._close_btn, 0)
        self._header.setVisible(False)

        self._stack = _CurrentPageStack(self)
        self._empty_page = QWidget(self._stack)
        self._stack.addWidget(self._empty_page)

        root.addWidget(self._header)
        root.addWidget(self._stack, 1)

    def set_header_shown(self, shown: bool) -> None:
        """Показывать ли собственную строку с названием и крестиком."""
        self._header_shown = bool(shown)
        self._header.setVisible(self._header_shown and bool(self._current_id))

    def register_tool(self, tool: ToolBase) -> None:
        if not tool.tool_id:
            raise ValueError(f"Tool {tool.__class__.__name__} must define a non-empty tool_id")
        if tool.tool_id in self._tools:
            old = self._tools[tool.tool_id]
            self._stack.removeWidget(old)
        self._tools[tool.tool_id] = tool
        self._stack.addWidget(tool)
        tool.finished.connect(self._on_tool_finished)

    def get_tool(self, tool_id: str) -> ToolBase | None:
        return self._tools.get(tool_id)

    def current_tool(self) -> ToolBase | None:
        return self._tools.get(self._current_id) if self._current_id else None

    def activate_tool(self, tool_id: str) -> ToolBase | None:
        if tool_id == self._current_id:
            return self.current_tool()
        tool = self._tools.get(tool_id)
        if tool is None:
            return None
        prev = self.current_tool()
        if prev is not None:
            prev.deactivate()
        self._current_id = tool_id
        self._title_label.setText(tool.title or tool.tool_id)
        self._header.setVisible(self._header_shown)
        self._stack.setCurrentWidget(tool)
        tool.activate()
        self.active_tool_changed.emit(tool_id)
        return tool

    def deactivate_current(self) -> None:
        prev = self.current_tool()
        if prev is None:
            return
        self._current_id = ""
        prev.deactivate()
        self._stack.setCurrentWidget(self._empty_page)
        self._header.setVisible(False)
        self._title_label.setText("")
        self.active_tool_changed.emit("")

    def route_key_press(self, event: QKeyEvent) -> bool:
        tool = self.current_tool()
        if tool is not None:
            return bool(tool.on_key_press(event))
        return False

    def connect_viewport(self, viewport: ViewportController) -> None:
        self.disconnect_viewport()
        self._viewport = viewport
        sig = viewport.signals
        sig.pick.connect(self._dispatch_pick)
        sig.hover.connect(self._dispatch_hover)
        sig.drag.connect(self._dispatch_drag)
        sig.drag_end.connect(self._dispatch_drag_end)
        sig.marquee.connect(self._dispatch_marquee)

    def disconnect_viewport(self) -> None:
        if self._viewport is None:
            return
        sig = self._viewport.signals
        for signal_obj, slot in (
            (sig.pick, self._dispatch_pick),
            (sig.hover, self._dispatch_hover),
            (sig.drag, self._dispatch_drag),
            (sig.drag_end, self._dispatch_drag_end),
            (sig.marquee, self._dispatch_marquee),
        ):
            try:
                signal_obj.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        self._viewport = None

    def _on_tool_finished(self) -> None:
        sender = self.sender()
        if sender is not None and sender is self.current_tool():
            self.deactivate_current()

    def _dispatch_pick(self, result: PickResult) -> None:
        tool = self.current_tool()
        if tool is not None:
            tool.on_pick(result)

    def _dispatch_hover(self, result: PickResult) -> None:
        tool = self.current_tool()
        if tool is not None:
            tool.on_hover(result)

    def _dispatch_drag(self, start: PickResult, current: PickResult) -> None:
        tool = self.current_tool()
        if tool is not None:
            tool.on_drag(start, current)

    def _dispatch_drag_end(self, start: PickResult, end: PickResult) -> None:
        tool = self.current_tool()
        if tool is not None:
            tool.on_drag_end(start, end)

    def _dispatch_marquee(self, rect_xywh: tuple[int, int, int, int], hit_ids: list[str]) -> None:
        tool = self.current_tool()
        if tool is not None:
            tool.on_marquee(rect_xywh, hit_ids)
