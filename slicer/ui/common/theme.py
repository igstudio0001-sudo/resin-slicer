"""Dark slate/charcoal + cyan visual design system.

Provides the canonical `TOKENS` palette/typography/spacing dictionary, color
helpers, and a complete Qt6 QSS stylesheet generator (`build_stylesheet`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Final

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

# ---------------------------------------------------------------------------
# Design Tokens
# ---------------------------------------------------------------------------

# Стрелки полей — картинками: «треугольники из рамок» Qt рисует чёрточками
_ASSETS: Final[str] = (Path(__file__).resolve().parent / "assets").as_posix()

TOKENS: Final[dict[str, str]] = {
    # Surfaces
    "bg.window": "#16181D",
    "bg.panel": "#1E2128",
    "bg.card": "#262A33",
    "bg.input": "#191C22",
    "bg.hover": "#2E3340",
    "bg.active": "#343B4A",
    # Borders
    "border.subtle": "#2D323E",
    "border.focus": "#00B4D8",
    # Accents
    "accent.primary": "#00B4D8",
    "accent.hover": "#22C8E8",
    "accent.pressed": "#0096B4",
    "accent.secondary": "#2D7FF9",
    # Text
    "text.primary": "#E6E9EF",
    "text.muted": "#8C95A6",
    "text.disabled": "#565E70",
    "text.on_accent": "#0B1117",
    # Status
    "status.ok": "#2ECC71",
    "status.warn": "#F59E0B",
    "status.danger": "#EF4444",
    "status.danger_hover": "#F87171",
    # Viewport
    "viewport.bg_top": "#1C2029",
    "viewport.bg_bot": "#12141A",
    "viewport.bed": "#232834",
    "viewport.grid": "#323949",
    # Mesh & Analysis overlays
    "mesh.default": "#5B8DBE",
    "mesh.selected": "#22C8E8",
    "mesh.overhang": "#EF4444",
    "mesh.cavity": "#A855F7",
    "mesh.island": "#FF2E63",
    # Typography & metrics
    "font.ui": "Inter, 'Segoe UI', sans-serif",
    "font.mono": "'JetBrains Mono', Consolas, 'Cascadia Mono', monospace",
    "font.size_ui": "12px",
    "font.size_dense": "11px",
    "font.size_mono": "11px",
    "radius.sm": "3px",
    "radius.md": "4px",
    "spacing.grid": "4px",
    "spacing.panel": "6px",
}


def qcolor(key: str, alpha: int | None = None) -> QColor:
    """Return a `QColor` from a design token key or raw hex string."""
    color = QColor(TOKENS.get(key, key))
    if alpha is not None:
        color.setAlpha(max(0, min(255, int(alpha))))
    return color


def ui_font(point_size: float = 9.0, bold: bool = False) -> QFont:
    """Return standard UI font (`Inter` / `Segoe UI`)."""
    font = QFont("Inter")
    font.setFamilies(["Inter", "Segoe UI", "Arial"])
    font.setPointSizeF(point_size)
    font.setBold(bold)
    return font


def mono_font(point_size: float = 8.5, bold: bool = False) -> QFont:
    """Return monospace numeric readout font (`JetBrains Mono` / `Consolas`)."""
    font = QFont("JetBrains Mono")
    font.setFamilies(["JetBrains Mono", "Consolas", "Courier New"])
    font.setPointSizeF(point_size)
    font.setBold(bold)
    return font


def build_palette() -> QPalette:
    """Build a dark Qt `QPalette` synchronized with `TOKENS` to eliminate OS glitches."""
    p = QPalette()
    bg_win = QColor(TOKENS["bg.window"])
    bg_panel = QColor(TOKENS["bg.panel"])
    bg_input = QColor(TOKENS["bg.input"])
    bg_card = QColor(TOKENS["bg.card"])
    text_pri = QColor(TOKENS["text.primary"])
    text_mut = QColor(TOKENS["text.muted"])
    text_dis = QColor(TOKENS["text.disabled"])
    accent = QColor(TOKENS["accent.primary"])
    on_accent = QColor(TOKENS["text.on_accent"])

    p.setColor(QPalette.ColorRole.Window, bg_win)
    p.setColor(QPalette.ColorRole.WindowText, text_pri)
    p.setColor(QPalette.ColorRole.Base, bg_input)
    p.setColor(QPalette.ColorRole.AlternateBase, bg_panel)
    p.setColor(QPalette.ColorRole.ToolTipBase, bg_card)
    p.setColor(QPalette.ColorRole.ToolTipText, text_pri)
    p.setColor(QPalette.ColorRole.Text, text_pri)
    p.setColor(QPalette.ColorRole.Button, bg_card)
    p.setColor(QPalette.ColorRole.ButtonText, text_pri)
    p.setColor(QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
    p.setColor(QPalette.ColorRole.Link, accent)
    p.setColor(QPalette.ColorRole.Highlight, accent)
    p.setColor(QPalette.ColorRole.HighlightedText, on_accent)
    p.setColor(QPalette.ColorRole.PlaceholderText, text_mut)

    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.WindowText, text_dis)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text, text_dis)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.ButtonText, text_dis)
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(TOKENS["bg.active"]))
    p.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.HighlightedText, text_dis)
    return p


def build_stylesheet() -> str:
    """Generate the complete Qt6 QSS stylesheet."""
    t = TOKENS
    return f"""
/* ==================== Global Base ==================== */
* {{
    font-family: {t["font.ui"]};
    font-size: {t["font.size_ui"]};
    color: {t["text.primary"]};
    selection-background-color: {t["accent.primary"]};
    selection-color: {t["text.on_accent"]};
    outline: none;
}}

QWidget {{
    background-color: transparent;
}}

/* После правила для QWidget: иначе оно побеждает, и фон окон становится чёрным */
QMainWindow, QDialog {{
    background-color: {t["bg.window"]};
    color: {t["text.primary"]};
}}

QWidget[surface="window"] {{
    background-color: {t["bg.window"]};
}}

QWidget[surface="panel"] {{
    background-color: {t["bg.panel"]};
}}

QWidget[surface="card"] {{
    background-color: {t["bg.card"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
}}

QLabel[muted="true"] {{
    color: {t["text.muted"]};
}}

QLabel[mono="true"] {{
    font-family: {t["font.mono"]};
    font-size: {t["font.size_mono"]};
}}

QLabel[dense="true"] {{
    font-size: {t["font.size_dense"]};
}}

/* ==================== Menu Bar & Menus ==================== */
QMenuBar {{
    background-color: {t["bg.panel"]};
    color: {t["text.primary"]};
    border-bottom: 1px solid {t["border.subtle"]};
    padding: 2px 4px;
    spacing: 2px;
}}

QMenuBar::item {{
    background: transparent;
    padding: 4px 10px;
    border-radius: {t["radius.md"]};
}}

QMenuBar::item:selected {{
    background-color: {t["bg.hover"]};
    color: {t["text.primary"]};
}}

QMenuBar::item:pressed {{
    background-color: {t["bg.active"]};
}}

QMenu {{
    background-color: {t["bg.panel"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    padding: 4px;
}}

QMenu::item {{
    padding: 5px 24px 5px 12px;
    border-radius: {t["radius.sm"]};
    color: {t["text.primary"]};
}}

QMenu::item:selected {{
    background-color: {t["bg.hover"]};
    color: {t["accent.hover"]};
}}

QMenu::item:disabled {{
    color: {t["text.disabled"]};
}}

QMenu::separator {{
    height: 1px;
    background: {t["border.subtle"]};
    margin: 4px 6px;
}}

/* ==================== Tabs ==================== */
QTabWidget::pane {{
    background-color: {t["bg.panel"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    top: -1px;
}}

QTabBar {{
    background-color: transparent;
    qproperty-drawBase: 0;
}}

QTabBar::tab {{
    background-color: {t["bg.panel"]};
    color: {t["text.muted"]};
    border: 1px solid transparent;
    border-bottom: 2px solid transparent;
    padding: 6px 12px;
    margin-right: 2px;
    border-top-left-radius: {t["radius.md"]};
    border-top-right-radius: {t["radius.md"]};
}}

QTabBar::tab:hover {{
    color: {t["text.primary"]};
    background-color: {t["bg.hover"]};
}}

QTabBar::tab:selected {{
    color: {t["text.primary"]};
    background-color: {t["bg.card"]};
    border-bottom: 2px solid {t["accent.primary"]};
    font-weight: 600;
}}

QTabBar::tab:disabled {{
    color: {t["text.disabled"]};
}}

/* ==================== Buttons ==================== */
QPushButton {{
    background-color: {t["bg.card"]};
    color: {t["text.primary"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    padding: 5px 12px;
    min-height: 22px;
}}

QPushButton:hover {{
    background-color: {t["bg.hover"]};
    border-color: {t["bg.active"]};
}}

QPushButton:pressed {{
    background-color: {t["bg.active"]};
}}

QPushButton:checked {{
    background-color: {t["bg.active"]};
    border-color: {t["accent.primary"]};
    color: {t["accent.hover"]};
}}

QPushButton:focus {{
    border-color: {t["border.focus"]};
}}

QPushButton:disabled {{
    background-color: {t["bg.input"]};
    color: {t["text.disabled"]};
    border-color: {t["border.subtle"]};
}}

/* Primary Cyan CTA */
QPushButton[accent="true"] {{
    background-color: {t["accent.primary"]};
    color: {t["text.on_accent"]};
    border: 1px solid {t["accent.primary"]};
    font-weight: 700;
}}

QPushButton[accent="true"]:hover {{
    background-color: {t["accent.hover"]};
    border-color: {t["accent.hover"]};
}}

QPushButton[accent="true"]:pressed {{
    background-color: {t["accent.pressed"]};
    border-color: {t["accent.pressed"]};
}}

QPushButton[accent="true"]:disabled {{
    background-color: {t["bg.active"]};
    color: {t["text.disabled"]};
    border-color: {t["border.subtle"]};
}}

/* Secondary Blue Button */
QPushButton[secondary="true"] {{
    background-color: {t["accent.secondary"]};
    color: #FFFFFF;
    border: 1px solid {t["accent.secondary"]};
    font-weight: 600;
}}

QPushButton[secondary="true"]:hover {{
    background-color: #4690FA;
    border-color: #4690FA;
}}

/* Danger Button */
QPushButton[danger="true"] {{
    background-color: {t["status.danger"]};
    color: #FFFFFF;
    border: 1px solid {t["status.danger"]};
    font-weight: 600;
}}

QPushButton[danger="true"]:hover {{
    background-color: {t["status.danger_hover"]};
    border-color: {t["status.danger_hover"]};
}}

QPushButton[danger="true"]:pressed {{
    background-color: #DC2626;
    border-color: #DC2626;
}}

QPushButton[danger="true"]:disabled {{
    background-color: {t["bg.input"]};
    color: {t["text.disabled"]};
    border-color: {t["border.subtle"]};
}}

/* Ghost / Flat Button */
QPushButton[ghost="true"] {{
    background-color: transparent;
    border: 1px solid transparent;
    padding: 4px 8px;
}}

QPushButton[ghost="true"]:hover {{
    background-color: {t["bg.hover"]};
    border-color: {t["border.subtle"]};
}}

/* ==================== Tool Buttons ==================== */
QToolButton {{
    background-color: transparent;
    color: {t["text.primary"]};
    border: 1px solid transparent;
    border-radius: {t["radius.md"]};
    padding: 4px;
}}

QToolButton:hover {{
    background-color: {t["bg.hover"]};
    border-color: {t["border.subtle"]};
}}

QToolButton:pressed {{
    background-color: {t["bg.active"]};
}}

QToolButton:checked {{
    background-color: {t["bg.active"]};
    border-color: {t["accent.primary"]};
    color: {t["accent.hover"]};
}}

QToolButton:disabled {{
    color: {t["text.disabled"]};
}}

QToolButton::menu-indicator {{
    image: none;
    width: 0px;
}}

/* ==================== Splitters ==================== */
QSplitter::handle {{
    background-color: {t["border.subtle"]};
}}

QSplitter::handle:horizontal {{
    width: 2px;
}}

QSplitter::handle:vertical {{
    height: 2px;
}}

QSplitter::handle:hover {{
    background-color: {t["accent.primary"]};
}}

/* ==================== Trees, Lists & Tables ==================== */
QTreeWidget, QTreeView, QListWidget, QListView, QTableWidget, QTableView {{
    background-color: {t["bg.input"]};
    alternate-background-color: {t["bg.panel"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    color: {t["text.primary"]};
    font-size: {t["font.size_dense"]};
    show-decoration-selected: 1;
}}

QTreeWidget::item, QTreeView::item, QListWidget::item {{
    padding: 4px 6px;
    border-radius: {t["radius.sm"]};
}}

QTreeWidget::item:hover, QTreeView::item:hover, QListWidget::item:hover {{
    background-color: {t["bg.hover"]};
}}

QTreeWidget::item:selected, QTreeView::item:selected, QListWidget::item:selected {{
    background-color: {t["bg.active"]};
    color: {t["accent.hover"]};
}}

QHeaderView::section {{
    background-color: {t["bg.panel"]};
    color: {t["text.muted"]};
    border: none;
    border-right: 1px solid {t["border.subtle"]};
    border-bottom: 1px solid {t["border.subtle"]};
    padding: 4px 8px;
    font-size: {t["font.size_dense"]};
    font-weight: 600;
}}

/* ==================== Inputs & SpinBoxes ==================== */
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {t["bg.input"]};
    color: {t["text.primary"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    padding: 3px 6px;
    min-height: 20px;
}}

QSpinBox, QDoubleSpinBox {{
    font-family: {t["font.mono"]};
    font-size: {t["font.size_mono"]};
    padding-right: 18px;
}}

QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    border-color: {t["bg.active"]};
}}

QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus,
QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {t["border.focus"]};
    background-color: #161920;
}}

QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {t["text.disabled"]};
    background-color: {t["bg.window"]};
}}

QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border;
    subcontrol-position: top right;
    width: 16px;
    border-left: 1px solid {t["border.subtle"]};
    border-bottom: 1px solid {t["border.subtle"]};
    border-top-right-radius: {t["radius.md"]};
    background-color: {t["bg.card"]};
}}

QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border;
    subcontrol-position: bottom right;
    width: 16px;
    border-left: 1px solid {t["border.subtle"]};
    border-bottom-right-radius: {t["radius.md"]};
    background-color: {t["bg.card"]};
}}

QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {t["bg.hover"]};
}}

QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{_ASSETS}/arrow_up.svg");
    width: 8px;
    height: 7px;
}}

QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{_ASSETS}/arrow_down.svg");
    width: 8px;
    height: 7px;
}}

/* ==================== ComboBox ==================== */
QComboBox {{
    background-color: {t["bg.input"]};
    color: {t["text.primary"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    padding: 3px 24px 3px 8px;
    min-height: 20px;
}}

QComboBox:hover {{
    border-color: {t["bg.active"]};
}}

QComboBox:focus, QComboBox:on {{
    border-color: {t["border.focus"]};
}}

QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 20px;
    border-left: 1px solid {t["border.subtle"]};
    background-color: {t["bg.card"]};
    border-top-right-radius: {t["radius.md"]};
    border-bottom-right-radius: {t["radius.md"]};
}}

QComboBox::down-arrow {{
    image: url("{_ASSETS}/arrow_down.svg");
    width: 8px;
    height: 7px;
}}

QComboBox QAbstractItemView {{
    background-color: {t["bg.panel"]};
    color: {t["text.primary"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    selection-background-color: {t["bg.active"]};
    selection-color: {t["accent.hover"]};
    padding: 2px;
}}

/* ==================== Sliders ==================== */
QSlider::groove:horizontal {{
    height: 4px;
    background-color: {t["bg.input"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: 2px;
}}

QSlider::sub-page:horizontal {{
    background-color: {t["accent.primary"]};
    border-radius: 2px;
}}

QSlider::handle:horizontal {{
    background-color: {t["text.primary"]};
    border: 2px solid {t["accent.primary"]};
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}}

QSlider::handle:horizontal:hover {{
    background-color: #FFFFFF;
    border-color: {t["accent.hover"]};
}}

QSlider::groove:vertical {{
    width: 4px;
    background-color: {t["bg.input"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: 2px;
}}

QSlider::add-page:vertical {{
    background-color: {t["accent.primary"]};
    border-radius: 2px;
}}

QSlider::handle:vertical {{
    background-color: {t["text.primary"]};
    border: 2px solid {t["accent.primary"]};
    width: 12px;
    height: 12px;
    margin: 0 -5px;
    border-radius: 7px;
}}

/* ==================== Progress Bar ==================== */
QProgressBar {{
    background-color: {t["bg.input"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    text-align: center;
    color: {t["text.primary"]};
    font-family: {t["font.mono"]};
    font-size: {t["font.size_dense"]};
    min-height: 16px;
}}

QProgressBar::chunk {{
    background-color: {t["accent.primary"]};
    border-radius: {t["radius.sm"]};
}}

/* ==================== CheckBox & RadioButton ==================== */
QCheckBox, QRadioButton {{
    spacing: 6px;
    color: {t["text.primary"]};
}}

QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: {t["radius.sm"]};
    border: 1px solid {t["border.subtle"]};
    background-color: {t["bg.input"]};
}}

QCheckBox::indicator:hover {{
    border-color: {t["accent.primary"]};
}}

QCheckBox::indicator:checked {{
    background-color: {t["accent.primary"]};
    border-color: {t["accent.primary"]};
}}

QRadioButton::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 7px;
    border: 1px solid {t["border.subtle"]};
    background-color: {t["bg.input"]};
}}

QRadioButton::indicator:checked {{
    background-color: {t["accent.primary"]};
    border: 3px solid {t["bg.input"]};
}}

/* ==================== Scroll Areas & ScrollBars ==================== */
QScrollArea {{
    background-color: transparent;
    border: none;
}}

QScrollBar:vertical {{
    background-color: {t["bg.window"]};
    width: 8px;
    margin: 0px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical {{
    background-color: {t["bg.active"]};
    min-height: 24px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background-color: {t["text.muted"]};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
    height: 0px;
}}

QScrollBar:horizontal {{
    background-color: {t["bg.window"]};
    height: 8px;
    margin: 0px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal {{
    background-color: {t["bg.active"]};
    min-width: 24px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal:hover {{
    background-color: {t["text.muted"]};
}}

QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
    width: 0px;
}}

/* ==================== GroupBox & Frames ==================== */
QGroupBox {{
    background-color: {t["bg.card"]};
    border: 1px solid {t["border.subtle"]};
    border-radius: {t["radius.md"]};
    margin-top: 10px;
    padding: 8px 6px 6px 6px;
    font-weight: 600;
}}

QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 8px;
    padding: 0 4px;
    color: {t["text.muted"]};
}}

QFrame[frameShape="4"], QFrame[frameShape="5"] {{
    color: {t["border.subtle"]};
}}

/* ==================== Status Bar & Tooltips ==================== */
QStatusBar {{
    background-color: {t["bg.panel"]};
    color: {t["text.muted"]};
    border-top: 1px solid {t["border.subtle"]};
    font-size: {t["font.size_dense"]};
    min-height: 24px;
}}

QStatusBar::item {{
    border: none;
}}

QToolTip {{
    background-color: {t["bg.card"]};
    color: {t["text.primary"]};
    border: 1px solid {t["accent.primary"]};
    border-radius: {t["radius.md"]};
    padding: 4px 8px;
    font-size: {t["font.size_dense"]};
}}
""".strip()


def apply_theme(app: QApplication) -> None:
    """Apply Fusion style, dark palette, default font, and QSS to `QApplication`."""
    app.setStyle("Fusion")
    app.setPalette(build_palette())
    app.setFont(ui_font(9.0))
    app.setStyleSheet(build_stylesheet())


__all__ = [
    "TOKENS",
    "apply_theme",
    "build_palette",
    "build_stylesheet",
    "mono_font",
    "qcolor",
    "ui_font",
]
