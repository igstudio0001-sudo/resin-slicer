"""Reusable Qt6 widgets for slicer."""
from __future__ import annotations

from typing import Sequence

from PySide6.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPainter, QPaintEvent
from PySide6.QtWidgets import (
    QButtonGroup,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from slicer.ui.common.i18n import tr_ru
from slicer.ui.common.icons import icon as load_icon, pixmap as icon_pixmap
from slicer.ui.common.theme import TOKENS, mono_font, qcolor, ui_font

# ---------------------------------------------------------------------------
# CollapsibleSection
# ---------------------------------------------------------------------------


class CollapsibleSection(QWidget):
    """Collapsible card section with chevron and optional badge."""

    toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        expanded: bool = True,
        badge: str = "",
        badge_tone: str = "default",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._expanded = bool(expanded)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._card = QFrame(self)
        self._card.setObjectName("CollapsibleCard")
        self._card.setStyleSheet(
            f"#CollapsibleCard {{"
            f" background-color: {TOKENS['bg.card']};"
            f" border: 1px solid {TOKENS['border.subtle']};"
            f" border-radius: {TOKENS['radius.md']};"
            f"}}"
        )
        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)

        # Header button bar
        self._header_btn = QPushButton(self._card)
        self._header_btn.setFlat(True)
        self._header_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._header_btn.setFixedHeight(30)
        self._header_btn.setStyleSheet(
            f"QPushButton {{"
            f" background: transparent; border: none; border-radius: {TOKENS['radius.md']};"
            f" padding: 0px;"
            f"}}"
            f"QPushButton:hover {{ background-color: {TOKENS['bg.hover']}; }}"
        )
        self._header_btn.clicked.connect(self.toggle)

        hdr_layout = QHBoxLayout(self._header_btn)
        hdr_layout.setContentsMargins(8, 0, 8, 0)
        hdr_layout.setSpacing(6)

        self._chevron = QLabel(self._header_btn)
        self._chevron.setFixedSize(14, 14)
        self._chevron.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self._title_label = QLabel(title, self._header_btn)
        self._title_label.setFont(ui_font(9.0, bold=True))
        self._title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        self._badge_label = QLabel(self._header_btn)
        self._badge_label.setFont(mono_font(8.0, bold=True))
        self._badge_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._badge_label.setVisible(False)

        hdr_layout.addWidget(self._chevron, 0)
        hdr_layout.addWidget(self._title_label, 1)
        hdr_layout.addWidget(self._badge_label, 0)

        # Divider between header and body
        self._divider = QFrame(self._card)
        self._divider.setFixedHeight(1)
        self._divider.setStyleSheet(f"background-color: {TOKENS['border.subtle']};")

        # Body container
        self._body = QWidget(self._card)
        self._body_layout = QVBoxLayout(self._body)
        self._body_layout.setContentsMargins(8, 8, 8, 8)
        self._body_layout.setSpacing(6)

        card_layout.addWidget(self._header_btn)
        card_layout.addWidget(self._divider)
        card_layout.addWidget(self._body)
        root.addWidget(self._card)

        if badge:
            self.set_badge(badge, badge_tone)
        self._sync_visuals()

    def content_layout(self) -> QVBoxLayout:
        return self._body_layout

    def add_widget(self, widget: QWidget, stretch: int = 0) -> None:
        self._body_layout.addWidget(widget, stretch)

    def add_layout(self, layout: QLayout, stretch: int = 0) -> None:
        self._body_layout.addLayout(layout, stretch)

    def set_content_layout(self, layout: QLayout) -> None:
        while self._body_layout.count():
            item = self._body_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
        self._body_layout.addLayout(layout)

    def set_title(self, title: str) -> None:
        self._title_label.setText(title)

    def title(self) -> str:
        return self._title_label.text()

    def set_badge(self, text: str, tone: str = "default") -> None:
        if not text:
            self._badge_label.setVisible(False)
            self._badge_label.setText("")
            return
        bg_map = {
            "default": (TOKENS["bg.active"], TOKENS["text.primary"]),
            "accent": (TOKENS["accent.primary"], TOKENS["text.on_accent"]),
            "ok": (TOKENS["status.ok"], TOKENS["text.on_accent"]),
            "warn": (TOKENS["status.warn"], TOKENS["text.on_accent"]),
            "danger": (TOKENS["status.danger"], "#FFFFFF"),
        }
        bg, fg = bg_map.get(tone, bg_map["default"])
        self._badge_label.setText(text)
        self._badge_label.setStyleSheet(
            f"background-color: {bg}; color: {fg};"
            f" border-radius: 8px; padding: 1px 6px;"
        )
        self._badge_label.setVisible(True)

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool, emit: bool = True) -> None:
        expanded = bool(expanded)
        if expanded == self._expanded:
            return
        self._expanded = expanded
        self._sync_visuals()
        if emit:
            self.toggled.emit(self._expanded)

    def toggle(self) -> None:
        self.set_expanded(not self._expanded, emit=True)

    def _sync_visuals(self) -> None:
        icon_name = "chevron_down" if self._expanded else "chevron_right"
        pm = load_icon(icon_name, TOKENS["text.muted"], size=14).pixmap(14, 14)
        self._chevron.setPixmap(pm)
        self._divider.setVisible(self._expanded)
        self._body.setVisible(self._expanded)


# ---------------------------------------------------------------------------
# SegmentedControl
# ---------------------------------------------------------------------------


class SegmentedControl(QFrame):
    """Pill-style mutually-exclusive segmented toggle group."""

    current_changed = Signal(str)
    index_changed = Signal(int)

    def __init__(
        self,
        items: Sequence[str | tuple[str, str] | tuple[str, str, str]] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SegmentedControl")
        self.setStyleSheet(
            f"#SegmentedControl {{"
            f" background-color: {TOKENS['bg.input']};"
            f" border: 1px solid {TOKENS['border.subtle']};"
            f" border-radius: {TOKENS['radius.md']};"
            f"}}"
        )
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(2, 2, 2, 2)
        self._layout.setSpacing(2)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._group.idClicked.connect(self._on_id_clicked)

        self._keys: list[str] = []
        self._buttons: list[QPushButton] = []

        if items:
            self.set_items(items)

    def set_items(
        self,
        items: Sequence[str | tuple[str, str] | tuple[str, str, str]],
    ) -> None:
        for btn in self._buttons:
            self._group.removeButton(btn)
            self._layout.removeWidget(btn)
            btn.deleteLater()
        self._buttons.clear()
        self._keys.clear()

        btn_qss = (
            f"QPushButton {{"
            f" background-color: transparent; color: {TOKENS['text.muted']};"
            f" border: none; border-radius: {TOKENS['radius.sm']};"
            f" padding: 3px 6px; min-height: 20px; font-weight: 500;"
            f"}}"
            f"QPushButton:hover {{"
            f" color: {TOKENS['text.primary']}; background-color: {TOKENS['bg.hover']};"
            f"}}"
            f"QPushButton:checked {{"
            f" background-color: {TOKENS['accent.primary']};"
            f" color: {TOKENS['text.on_accent']};"  # без жирного: он шире и обрезал надпись
            f"}}"
        )

        for idx, item in enumerate(items):
            if isinstance(item, str):
                key, label, icon_name = item, item, ""
            elif len(item) == 2:
                key, label = item[0], item[1]
                icon_name = ""
            else:
                key, label, icon_name = item[0], item[1], item[2]

            btn = QPushButton(label, self)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(btn_qss)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            if icon_name:
                # У нажатой кнопки фон акцентный — значок рисуем цветом текста на нём
                seg_icon = QIcon()
                seg_icon.addPixmap(icon_pixmap(icon_name, size=14), QIcon.Mode.Normal, QIcon.State.Off)
                seg_icon.addPixmap(
                    icon_pixmap(icon_name, TOKENS["text.on_accent"], 14), QIcon.Mode.Normal, QIcon.State.On
                )
                btn.setIcon(seg_icon)
                btn.setIconSize(QSize(14, 14))
            self._group.addButton(btn, idx)
            self._layout.addWidget(btn)
            self._keys.append(key)
            self._buttons.append(btn)

        if self._buttons:
            self._buttons[0].setChecked(True)

    def current_index(self) -> int:
        return self._group.checkedId()

    def current_key(self) -> str:
        idx = self.current_index()
        if 0 <= idx < len(self._keys):
            return self._keys[idx]
        return ""

    def set_current_index(self, index: int, emit: bool = True) -> None:
        if not (0 <= index < len(self._buttons)):
            return
        if index == self.current_index():
            return
        self._buttons[index].setChecked(True)
        if emit:
            self.index_changed.emit(index)
            self.current_changed.emit(self._keys[index])

    def set_current_key(self, key: str, emit: bool = True) -> None:
        try:
            idx = self._keys.index(key)
        except ValueError:
            return
        self.set_current_index(idx, emit=emit)

    def _on_id_clicked(self, idx: int) -> None:
        if 0 <= idx < len(self._keys):
            self.index_changed.emit(idx)
            self.current_changed.emit(self._keys[idx])


# ---------------------------------------------------------------------------
# SliderSpin
# ---------------------------------------------------------------------------


class SliderSpin(QWidget):
    """Linked horizontal QSlider + numeric spinbox with optional label & unit suffix."""

    value_changed = Signal(float)
    editing_finished = Signal()

    def __init__(
        self,
        minimum: float = 0.0,
        maximum: float = 100.0,
        value: float = 0.0,
        step: float = 1.0,
        decimals: int = 2,
        suffix: str = "",
        label: str = "",
        label_width: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._min = float(minimum)
        self._max = float(maximum)
        self._step = max(1e-6, float(step))
        self._decimals = max(0, int(decimals))
        self._syncing = False
        self._slider_max = 1000

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self._label: QLabel | None = None
        if label:
            self._label = QLabel(label, self)
            self._label.setProperty("muted", True)
            if label_width is not None:
                self._label.setFixedWidth(label_width)
            layout.addWidget(self._label, 0)

        self.slider = QSlider(Qt.Orientation.Horizontal, self)
        self.slider.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        layout.addWidget(self.slider, 1)

        if self._decimals == 0:
            self.spin: QSpinBox | QDoubleSpinBox = QSpinBox(self)
            self.spin.setSingleStep(max(1, int(round(self._step))))
        else:
            spin_d = QDoubleSpinBox(self)
            spin_d.setDecimals(self._decimals)
            spin_d.setSingleStep(self._step)
            self.spin = spin_d

        self.spin.setFixedWidth(78)
        if suffix:
            self.spin.setSuffix(suffix)
        layout.addWidget(self.spin, 0)

        self._apply_range()
        self.set_value(value, emit=False)

        self.slider.valueChanged.connect(self._on_slider_changed)
        self.slider.sliderReleased.connect(self.editing_finished.emit)
        self.spin.valueChanged.connect(self._on_spin_changed)
        self.spin.editingFinished.connect(self.editing_finished.emit)

    def _apply_range(self) -> None:
        span = max(1e-9, self._max - self._min)
        steps = max(1, min(10000, int(round(span / self._step))))
        self._slider_max = steps
        self.slider.setRange(0, steps)
        if isinstance(self.spin, QSpinBox):
            self.spin.setRange(int(round(self._min)), int(round(self._max)))
        else:
            self.spin.setRange(self._min, self._max)

    def value(self) -> float:
        return float(self.spin.value())

    def set_value(self, value: float, emit: bool = True) -> None:
        clamped = max(self._min, min(self._max, float(value)))
        self._syncing = True
        try:
            if isinstance(self.spin, QSpinBox):
                self.spin.setValue(int(round(clamped)))
            else:
                self.spin.setValue(clamped)
            self.slider.setValue(self._val_to_slider(clamped))
        finally:
            self._syncing = False
        if emit:
            self.value_changed.emit(self.value())

    def set_range(self, minimum: float, maximum: float) -> None:
        self._min = float(minimum)
        self._max = max(self._min, float(maximum))
        cur = self.value()
        self._syncing = True
        try:
            self._apply_range()
        finally:
            self._syncing = False
        self.set_value(cur, emit=False)

    def set_step(self, step: float) -> None:
        self._step = max(1e-6, float(step))
        if isinstance(self.spin, QSpinBox):
            self.spin.setSingleStep(max(1, int(round(self._step))))
        else:
            self.spin.setSingleStep(self._step)
        self._apply_range()

    def set_suffix(self, suffix: str) -> None:
        self.spin.setSuffix(suffix)

    def _val_to_slider(self, val: float) -> int:
        span = self._max - self._min
        if span <= 1e-9:
            return 0
        ratio = (val - self._min) / span
        return max(0, min(self._slider_max, int(round(ratio * self._slider_max))))

    def _slider_to_val(self, pos: int) -> float:
        if self._slider_max <= 0:
            return self._min
        raw = self._min + (pos / self._slider_max) * (self._max - self._min)
        if self._decimals == 0:
            return float(int(round(raw)))
        return round(raw, self._decimals)

    def _on_slider_changed(self, pos: int) -> None:
        if self._syncing:
            return
        val = self._slider_to_val(pos)
        self._syncing = True
        try:
            if isinstance(self.spin, QSpinBox):
                self.spin.setValue(int(round(val)))
            else:
                self.spin.setValue(val)
        finally:
            self._syncing = False
        self.value_changed.emit(self.value())

    def _on_spin_changed(self, val: float | int) -> None:
        if self._syncing:
            return
        fval = float(val)
        self._syncing = True
        try:
            self.slider.setValue(self._val_to_slider(fval))
        finally:
            self._syncing = False
        self.value_changed.emit(fval)


# ---------------------------------------------------------------------------
# LabeledRow & KVRow
# ---------------------------------------------------------------------------


class LabeledRow(QWidget):
    """Aligned property inspector form row (muted label + right control)."""

    def __init__(
        self,
        label: str,
        widget: QWidget,
        tooltip: str = "",
        label_width: int = 110,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.label = QLabel(label, self)
        self.label.setProperty("muted", True)
        self.label.setFixedWidth(label_width)
        self.label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        if tooltip:
            self.label.setToolTip(tooltip)
            widget.setToolTip(tooltip)

        self.widget = widget
        layout.addWidget(self.label, 0)
        layout.addWidget(widget, 1)


class KVRow(QWidget):
    """Aligned key-value inspector readout row with monospace value styling."""

    def __init__(
        self,
        key: str,
        value: str = "—",
        mono: bool = True,
        tone: str = "default",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        layout.setSpacing(8)

        self.key_label = QLabel(key, self)
        self.key_label.setProperty("muted", True)

        self.value_label = QLabel(value, self)
        self.value_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if mono:
            self.value_label.setFont(mono_font(8.5))
        self.set_value(value, tone=tone)

        layout.addWidget(self.key_label, 1)
        layout.addWidget(self.value_label, 0)

    def set_value(self, value: str, tone: str | None = None) -> None:
        self.value_label.setText(value)
        if tone is not None:
            color_map = {
                "default": TOKENS["text.primary"],
                "muted": TOKENS["text.muted"],
                "accent": TOKENS["accent.hover"],
                "ok": TOKENS["status.ok"],
                "warn": TOKENS["status.warn"],
                "danger": TOKENS["status.danger"],
            }
            fg = color_map.get(tone, TOKENS["text.primary"])
            self.value_label.setStyleSheet(f"color: {fg};")


# ---------------------------------------------------------------------------
# RibbonButton & RailButton
# ---------------------------------------------------------------------------


class RibbonButton(QToolButton):
    """Vertical icon + short label button for the top contextual ribbon."""

    def __init__(
        self,
        icon_name: str,
        text: str,
        tooltip: str = "",
        checkable: bool = False,
        icon_size: int = 18,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._icon_size = icon_size

        self.setText(text.replace("&", "&&"))
        self.setCheckable(checkable)
        self.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
        self.setIcon(load_icon(icon_name, size=icon_size))
        self.setIconSize(QSize(icon_size, icon_size))
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumWidth(56)
        self.setFixedHeight(46)  # ниже — у букв «р», «у» обрезаны хвостики
        if tooltip:
            self.setToolTip(tooltip)
        self.setStyleSheet(
            f"QToolButton {{"
            f" background: transparent; color: {TOKENS['text.primary']};"
            f" border: 1px solid transparent; border-radius: {TOKENS['radius.md']};"
            f" padding: 2px 6px; font-size: {TOKENS['font.size_dense']};"
            f"}}"
            f"QToolButton:hover {{"
            f" background-color: {TOKENS['bg.hover']};"
            f" border-color: {TOKENS['border.subtle']};"
            f"}}"
            f"QToolButton:checked {{"
            f" background-color: {TOKENS['bg.active']};"
            f" border-color: {TOKENS['accent.primary']};"
            f" color: {TOKENS['accent.hover']};"
            f"}}"
            f"QToolButton:disabled {{ color: {TOKENS['text.disabled']}; }}"
        )

    def set_icon_name(self, icon_name: str) -> None:
        self._icon_name = icon_name
        self.setIcon(load_icon(icon_name, size=self._icon_size))


class RailButton(QToolButton):
    """Compact 40x40 left-rail tool button with painted shortcut badge & active rail bar."""

    def __init__(
        self,
        icon_name: str,
        tooltip: str = "",
        shortcut_badge: str = "",
        checkable: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._icon_name = icon_name
        self._shortcut_badge = shortcut_badge
        self.setCheckable(checkable)
        self.setFixedSize(40, 40)
        self.setIcon(load_icon(icon_name, size=20))
        self.setIconSize(QSize(20, 20))
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        tip = tooltip
        if shortcut_badge and shortcut_badge not in tip:
            tip = f"{tip} ({shortcut_badge})" if tip else shortcut_badge
        if tip:
            self.setToolTip(tip)

        self.setStyleSheet(
            f"QToolButton {{"
            f" background: transparent; border: 1px solid transparent;"
            f" border-radius: {TOKENS['radius.md']}; padding: 0px;"
            f"}}"
            f"QToolButton:hover {{ background-color: {TOKENS['bg.hover']}; }}"
            f"QToolButton:checked {{"
            f" background-color: {TOKENS['bg.active']};"
            f" border-color: {TOKENS['border.subtle']};"
            f"}}"
        )

    def shortcut_badge(self) -> str:
        return self._shortcut_badge

    def set_shortcut_badge(self, text: str) -> None:
        self._shortcut_badge = text
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        # Left cyan indicator bar when active
        if self.isChecked():
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor("accent.primary"))
            painter.drawRoundedRect(1, 7, 3, self.height() - 14, 1.5, 1.5)

        # Compact bottom-right shortcut badge
        if self._shortcut_badge:
            font = mono_font(6.8, bold=True)
            painter.setFont(font)
            color = qcolor("accent.hover") if self.isChecked() else qcolor("text.muted")
            painter.setPen(color)
            rect = QRect(0, self.height() - 13, self.width() - 3, 12)
            painter.drawText(rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom, self._shortcut_badge)

        painter.end()


# ---------------------------------------------------------------------------
# ProcessBar (workflow progress bar)
# ---------------------------------------------------------------------------


DEFAULT_PROCESS_STAGES: tuple[tuple[str, str], ...] = (
    ("models", "stage.models"),
    ("prepare", "stage.prepare"),
    ("supports", "stage.supports"),
    ("analyze", "stage.analyze"),
    ("slice", "stage.slice"),
    ("project", "stage.project"),
    ("export", "stage.export"),
)


class ProcessBar(QFrame):
    """Workflow breadcrumb/progress bar with live stage states."""

    stage_clicked = Signal(str)
    stage_index_clicked = Signal(int)

    def __init__(
        self,
        stages: Sequence[tuple[str, str]] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ProcessBar")
        self.setFixedHeight(30)
        self.setStyleSheet(
            f"#ProcessBar {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-bottom: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )

        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(10, 2, 10, 2)
        self._layout.setSpacing(4)

        self._stage_keys: list[str] = []
        self._stage_labels: dict[str, str] = {}
        self._states: dict[str, str] = {}
        self._buttons: dict[str, QPushButton] = {}
        self._active_key: str = ""

        resolved = (
            [(k, tr_ru(i18n_key)) for k, i18n_key in DEFAULT_PROCESS_STAGES]
            if stages is None
            else list(stages)
        )
        self._build_stages(resolved)

    def _build_stages(self, stages: Sequence[tuple[str, str]]) -> None:
        for idx, (key, label) in enumerate(stages):
            if idx > 0:
                sep = QLabel("›", self)
                sep.setStyleSheet(f"color: {TOKENS['text.disabled']}; font-size: 13px;")
                sep.setAlignment(Qt.AlignmentFlag.AlignCenter)
                self._layout.addWidget(sep, 0)

            btn = QPushButton(label, self)
            btn.setFlat(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFixedHeight(24)
            btn.clicked.connect(lambda _=False, k=key, i=idx: self._on_stage_clicked(k, i))

            self._stage_keys.append(key)
            self._stage_labels[key] = label
            self._states[key] = "pending"
            self._buttons[key] = btn
            self._layout.addWidget(btn, 0)

        self._layout.addStretch(1)
        if self._stage_keys:
            self.set_active(self._stage_keys[0], mark_previous_done=False)

    def stage_keys(self) -> tuple[str, ...]:
        return tuple(self._stage_keys)

    def active_stage(self) -> str:
        return self._active_key

    def stage_state(self, key: str) -> str:
        return self._states.get(key, "pending")

    def set_stage_state(self, key: str, state: str) -> None:
        if key not in self._states:
            return
        if state not in ("pending", "active", "done", "warning", "error"):
            raise ValueError(f"Unsupported process bar state: {state!r}")
        self._states[key] = state
        if state == "active":
            self._active_key = key
        self._apply_button_style(key)

    def set_active(self, key: str, mark_previous_done: bool = True) -> None:
        if key not in self._states:
            return
        target_idx = self._stage_keys.index(key)
        self._active_key = key
        for idx, k in enumerate(self._stage_keys):
            if k == key:
                self._states[k] = "active"
            elif mark_previous_done and idx < target_idx and self._states[k] not in ("warning", "error"):
                self._states[k] = "done"
            elif self._states[k] == "active":
                self._states[k] = "pending"
            self._apply_button_style(k)

    def reset_states(self) -> None:
        for k in self._stage_keys:
            self._states[k] = "pending"
            self._apply_button_style(k)
        self._active_key = ""

    def _on_stage_clicked(self, key: str, index: int) -> None:
        self.stage_clicked.emit(key)
        self.stage_index_clicked.emit(index)

    def _apply_button_style(self, key: str) -> None:
        btn = self._buttons[key]
        state = self._states[key]
        base_label = self._stage_labels[key]

        prefix_map = {
            "pending": "○ ",
            "active": "● ",
            "done": "✓ ",
            "warning": "▲ ",
            "error": "✕ ",
        }
        btn.setText(prefix_map.get(state, "") + base_label)

        if state == "active":
            qss = (
                f"QPushButton {{"
                f" background-color: {TOKENS['bg.active']};"
                f" color: {TOKENS['accent.hover']};"
                f" border: 1px solid {TOKENS['accent.primary']};"
                f" border-radius: {TOKENS['radius.md']};"
                f" padding: 1px 9px; font-weight: 700; font-size: {TOKENS['font.size_dense']};"
                f"}}"
            )
        elif state == "done":
            qss = (
                f"QPushButton {{"
                f" background-color: transparent; color: {TOKENS['status.ok']};"
                f" border: 1px solid transparent; border-radius: {TOKENS['radius.md']};"
                f" padding: 1px 8px; font-weight: 600; font-size: {TOKENS['font.size_dense']};"
                f"}}"
                f"QPushButton:hover {{ background-color: {TOKENS['bg.hover']}; }}"
            )
        elif state == "warning":
            qss = (
                f"QPushButton {{"
                f" background-color: rgba(245, 158, 11, 0.14); color: {TOKENS['status.warn']};"
                f" border: 1px solid {TOKENS['status.warn']}; border-radius: {TOKENS['radius.md']};"
                f" padding: 1px 8px; font-weight: 600; font-size: {TOKENS['font.size_dense']};"
                f"}}"
            )
        elif state == "error":
            qss = (
                f"QPushButton {{"
                f" background-color: rgba(239, 68, 68, 0.16); color: {TOKENS['status.danger']};"
                f" border: 1px solid {TOKENS['status.danger']}; border-radius: {TOKENS['radius.md']};"
                f" padding: 1px 8px; font-weight: 700; font-size: {TOKENS['font.size_dense']};"
                f"}}"
            )
        else:
            qss = (
                f"QPushButton {{"
                f" background-color: transparent; color: {TOKENS['text.muted']};"
                f" border: 1px solid transparent; border-radius: {TOKENS['radius.md']};"
                f" padding: 1px 8px; font-size: {TOKENS['font.size_dense']};"
                f"}}"
                f"QPushButton:hover {{ background-color: {TOKENS['bg.hover']}; color: {TOKENS['text.primary']}; }}"
            )
        btn.setStyleSheet(qss)


# ---------------------------------------------------------------------------
# ToastBanner (Non-blocking bottom overlay notification)
# ---------------------------------------------------------------------------


class ToastBanner(QFrame):
    """Non-blocking bottom-centered notification overlay with auto-dismiss timer."""

    dismissed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ToastBanner")
        self.setVisible(False)
        self._tone = "info"

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 7, 8, 7)
        layout.setSpacing(8)

        self._icon_label = QLabel(self)
        self._icon_label.setFixedSize(16, 16)

        self._msg_label = QLabel("", self)
        self._msg_label.setWordWrap(False)

        self._close_btn = QToolButton(self)
        self._close_btn.setIcon(load_icon("close", TOKENS["text.muted"], size=12))
        self._close_btn.setIconSize(QSize(12, 12))
        self._close_btn.setFixedSize(20, 20)
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self.dismiss)

        layout.addWidget(self._icon_label, 0)
        layout.addWidget(self._msg_label, 1)
        layout.addWidget(self._close_btn, 0)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.dismiss)

        if parent is not None:
            parent.installEventFilter(self)

    def show_toast(
        self,
        message: str,
        tone: str = "info",
        duration_ms: int = 3500,
    ) -> None:
        """Display toast message with tone (`info` | `ok` | `warn` | `error`)."""
        self._tone = tone
        accent_map = {
            "info": (TOKENS["accent.primary"], "info"),
            "ok": (TOKENS["status.ok"], "check"),
            "warn": (TOKENS["status.warn"], "warning"),
            "error": (TOKENS["status.danger"], "warning"),
        }
        accent, icon_name = accent_map.get(tone, accent_map["info"])

        self.setStyleSheet(
            f"#ToastBanner {{"
            f" background-color: {TOKENS['bg.card']};"
            f" border: 1px solid {TOKENS['border.subtle']};"
            f" border-left: 3px solid {accent};"
            f" border-radius: {TOKENS['radius.md']};"
            f"}}"
        )
        self._icon_label.setPixmap(load_icon(icon_name, accent, size=16).pixmap(16, 16))
        self._msg_label.setText(message)
        self.adjustSize()
        self._reposition()
        self.show()
        self.raise_()

        self._timer.stop()
        if duration_ms > 0:
            self._timer.start(int(duration_ms))

    def dismiss(self) -> None:
        self._timer.stop()
        if not self.isHidden():
            self.hide()
            self.dismissed.emit()

    def message(self) -> str:
        return self._msg_label.text()

    def tone(self) -> str:
        return self._tone

    def _reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        max_w = max(200, parent.width() - 48)
        w = min(max_w, max(220, self.sizeHint().width() + 8))
        h = max(32, self.sizeHint().height())
        self.resize(w, h)
        x = max(12, (parent.width() - w) // 2)
        y = max(12, parent.height() - h - 18)
        self.move(x, y)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize and self.isVisible():
            self._reposition()
        return super().eventFilter(watched, event)


__all__ = [
    "CollapsibleSection",
    "DEFAULT_PROCESS_STAGES",
    "KVRow",
    "LabeledRow",
    "ProcessBar",
    "RailButton",
    "RibbonButton",
    "SegmentedControl",
    "SliderSpin",
    "ToastBanner",
]
