"""Common UI design system, icons, localization, and widgets."""
from __future__ import annotations

from slicer.ui.common.i18n import (
    STRINGS,
    get_language,
    set_language,
    tr,
    tr_ru,
)
from slicer.ui.common.icons import (
    ICON_NAMES,
    available_icons,
    clear_icon_cache,
    has_icon,
    icon,
    pixmap,
    svg_source,
)
from slicer.ui.common.theme import (
    TOKENS,
    apply_theme,
    build_palette,
    build_stylesheet,
    mono_font,
    qcolor,
    ui_font,
)
from slicer.ui.common.widgets import (
    DEFAULT_PROCESS_STAGES,
    CollapsibleSection,
    KVRow,
    LabeledRow,
    ProcessBar,
    RailButton,
    RibbonButton,
    SegmentedControl,
    SliderSpin,
    ToastBanner,
)

__all__ = [
    "CollapsibleSection",
    "DEFAULT_PROCESS_STAGES",
    "ICON_NAMES",
    "KVRow",
    "LabeledRow",
    "ProcessBar",
    "RailButton",
    "RibbonButton",
    "STRINGS",
    "SegmentedControl",
    "SliderSpin",
    "TOKENS",
    "ToastBanner",
    "apply_theme",
    "available_icons",
    "build_palette",
    "build_stylesheet",
    "clear_icon_cache",
    "get_language",
    "has_icon",
    "icon",
    "mono_font",
    "pixmap",
    "qcolor",
    "set_language",
    "svg_source",
    "tr",
    "tr_ru",
    "ui_font",
]
