"""Self-contained vector SVG icon factory for slicer.

Zero OS font dependencies — every icon is rendered directly from clean 24x24
stroke-based vector SVG paths via `QtSvg.QSvgRenderer`, eliminating missing-glyph
`?` artifacts across all Windows/Linux/macOS systems and HiDPI scales.
"""
from __future__ import annotations

from typing import Final

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from slicer.ui.common.theme import TOKENS

_SVG_TEMPLATE: Final[str] = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
    'fill="none" stroke="{color}" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
)

# 24x24 crisp minimalist CAD/slicer vector primitives
_ICON_BODIES: Final[dict[str, str]] = {
    # --- File / App / Project ---
    "open": (
        '<path d="M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v1H3V7z"/>'
        '<path d="M3 10h18l-1.6 8.2A2 2 0 0 1 17.4 20H6.6a2 2 0 0 1-2-1.8L3 10z"/>'
    ),
    "save": (
        '<path d="M5 4h11l4 4v11a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z"/>'
        '<path d="M8 4v5h7V4"/>'
        '<rect x="7" y="13" width="10" height="7" rx="1"/>'
    ),
    "save_project": (
        '<path d="M5 4h11l4 4v11a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z"/>'
        '<path d="M12 10l4 2.2v4.3L12 19l-4-2.5v-4.3L12 10z"/>'
        '<path d="M12 10v9"/>'
    ),
    "undo": (
        '<path d="M9 7H4v5"/>'
        '<path d="M4 12a8 8 0 1 1 2.3 5.6"/>'
    ),
    "redo": (
        '<path d="M15 7h5v5"/>'
        '<path d="M20 12a8 8 0 1 0-2.3 5.6"/>'
    ),
    "settings": (
        '<circle cx="12" cy="12" r="3"/>'
        '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06'
        'a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09'
        'a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06'
        'a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09'
        'a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06'
        'a1.65 1.65 0 0 0 1.82.33h.08a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09'
        'a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06'
        'a1.65 1.65 0 0 0-.33 1.82v.08a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09'
        'a1.65 1.65 0 0 0-1.51 1z"/>'
    ),
    "slice": (
        '<path d="M12 3l8 4-8 4-8-4 8-4z"/>'
        '<path d="M4 12l8 4 8-4"/>'
        '<path d="M4 17l8 4 8-4"/>'
    ),
    "export": (
        '<path d="M12 3v12"/>'
        '<path d="M8 7l4-4 4 4"/>'
        '<path d="M4 15v4a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-4"/>'
    ),
    "lan_send": (
        '<path d="M5 12.5a10 10 0 0 1 14 0"/>'
        '<path d="M8.5 16a5.5 5.5 0 0 1 7 0"/>'
        '<circle cx="12" cy="19.5" r="1.2" fill="{color}"/>'
        '<path d="M12 4v5"/>'
        '<path d="M9.5 6.5L12 4l2.5 2.5"/>'
    ),
    "plate_add": (
        '<path d="M3 14l9 4 9-4-9-4-9 4z"/>'
        '<path d="M18 4v6"/>'
        '<path d="M15 7h6"/>'
    ),
    # --- Selection & Transforms ---
    "select": (
        '<path d="M5 3l6 17 2.5-6.5L20 11 5 3z"/>'
        '<path d="M13.5 13.5L19 19"/>'
    ),
    "move": (
        '<path d="M12 3v18"/>'
        '<path d="M3 12h18"/>'
        '<path d="M9 6l3-3 3 3"/>'
        '<path d="M9 18l3 3 3-3"/>'
        '<path d="M6 9l-3 3 3 3"/>'
        '<path d="M18 9l3 3-3 3"/>'
    ),
    "rotate": (
        '<path d="M20 12a8 8 0 1 1-2.3-5.6"/>'
        '<path d="M20 4v5h-5"/>'
        '<circle cx="12" cy="12" r="2"/>'
    ),
    "scale": (
        '<rect x="4" y="10" width="10" height="10" rx="1"/>'
        '<path d="M14 4h6v6"/>'
        '<path d="M20 4l-7 7"/>'
    ),
    "mirror": (
        '<path d="M12 3v18" stroke-dasharray="2 2"/>'
        '<path d="M9 7l-6 5 6 5V7z"/>'
        '<path d="M15 7l6 5-6 5V7z"/>'
    ),
    "lay_flat": (
        '<path d="M3 19h18"/>'
        '<path d="M6 15l6-10 6 10H6z"/>'
        '<path d="M12 10v6"/>'
        '<path d="M10 14l2 2 2-2"/>'
    ),
    "drop_bed": (
        '<path d="M3 20h18"/>'
        '<rect x="7" y="4" width="10" height="7" rx="1"/>'
        '<path d="M12 11v6"/>'
        '<path d="M9.5 14.5L12 17l2.5-2.5"/>'
    ),
    "center": (
        '<circle cx="12" cy="12" r="7"/>'
        '<circle cx="12" cy="12" r="1.5" fill="{color}"/>'
        '<path d="M12 2v3M12 19v3M2 12h3M19 12h3"/>'
    ),
    "reset": (
        '<path d="M4 12a8 8 0 1 0 2.5-5.8"/>'
        '<path d="M4 5v4h4"/>'
    ),
    "copy": (
        '<rect x="9" y="9" width="11" height="11" rx="2"/>'
        '<path d="M5 15H4a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h10a1 1 0 0 1 1 1v1"/>'
    ),
    "delete": (
        '<path d="M4 7h16"/>'
        '<path d="M9 7V4h6v3"/>'
        '<path d="M6 7l1 13a1 1 0 0 0 1 1h8a1 1 0 0 0 1-1l1-13"/>'
        '<path d="M10 11v6M14 11v6"/>'
    ),
    "arrange": (
        '<rect x="3" y="3" width="7" height="7" rx="1"/>'
        '<rect x="14" y="3" width="7" height="7" rx="1"/>'
        '<rect x="3" y="14" width="7" height="7" rx="1"/>'
        '<rect x="14" y="14" width="7" height="7" rx="1"/>'
    ),
    "auto_orient": (
        '<path d="M12 4l6 3.5v7L12 18l-6-3.5v-7L12 4z"/>'
        '<path d="M3 12a9 9 0 0 1 3-6.7"/>'
        '<path d="M21 12a9 9 0 0 1-3 6.7"/>'
        '<path d="M12 2v2"/>'
    ),
    # --- Prepare / Modifiers ---
    "hollow": (
        '<rect x="3" y="3" width="18" height="18" rx="3"/>'
        '<rect x="8" y="8" width="8" height="8" rx="1" stroke-dasharray="2 2"/>'
    ),
    "infill": (
        '<rect x="3" y="3" width="18" height="18" rx="2"/>'
        '<path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>'
    ),
    "hole": (
        '<rect x="3" y="5" width="18" height="14" rx="2"/>'
        '<circle cx="12" cy="12" r="3.5"/>'
        '<path d="M12 2v3"/>'
    ),
    "cut": (
        '<path d="M3 12h18" stroke-dasharray="3 2"/>'
        '<path d="M7 4l10 4v2H7V4z"/>'
        '<path d="M7 14h10v6l-10-4v-2z"/>'
    ),
    "split": (
        '<rect x="3" y="5" width="7" height="14" rx="1"/>'
        '<rect x="14" y="5" width="7" height="14" rx="1"/>'
        '<path d="M10 12h-2M14 12h2"/>'
    ),
    "merge": (
        '<circle cx="9.5" cy="12" r="5.5"/>'
        '<circle cx="14.5" cy="12" r="5.5"/>'
    ),
    "boolean": (
        '<rect x="3" y="3" width="12" height="12" rx="2"/>'
        '<rect x="9" y="9" width="12" height="12" rx="2"/>'
    ),
    "text": (
        '<path d="M4 6V4h16v2"/>'
        '<path d="M12 4v16"/>'
        '<path d="M9 20h6"/>'
    ),
    "measure": (
        '<path d="M3 15L15 3l6 6L9 21l-6-6z"/>'
        '<path d="M7 11l2 2M10 8l2 2M13 5l2 2"/>'
    ),
    # --- Repair ---
    "repair": (
        '<path d="M14.7 6.3a4 4 0 0 0-5.4 5.4L4 17l3 3 5.3-5.3a4 4 0 0 0 5.4-5.4l-2.2 2.2-2-2 2.2-2.2z"/>'
    ),
    "auto_repair": (
        '<path d="M14.5 6.5a3.5 3.5 0 0 0-4.8 4.8L5 16l3 3 4.7-4.7a3.5 3.5 0 0 0 4.8-4.8"/>'
        '<path d="M18 3v4M16 5h4"/>'
    ),
    "remesh": (
        '<polygon points="12 3 21 19 3 19"/>'
        '<path d="M12 3v16M7.5 11h9M12 11l-4.5 8M12 11l4.5 8"/>'
    ),
    "fill_holes": (
        '<circle cx="12" cy="12" r="8" stroke-dasharray="3 2"/>'
        '<path d="M9 12l2 2 4-4"/>'
    ),
    "flip_normals": (
        '<polygon points="4 16 12 8 20 16"/>'
        '<path d="M12 3v5M10 5l2-2 2 2"/>'
        '<path d="M12 16v5M10 19l2 2 2-2"/>'
    ),
    # --- Supports ---
    "support_magic": (
        '<path d="M4 20L15 9"/>'
        '<path d="M15 4v3M15 11v3M11 7.5h3M17 7.5h3"/>'
        '<path d="M12 20h8"/>'
    ),
    "support_auto": (
        '<path d="M4 20h16"/>'
        '<path d="M7 20V8l2-3M12 20V6M17 20V8l-2-3"/>'
        '<path d="M6 12h12"/>'
    ),
    "support_manual": (
        '<path d="M5 20h14"/>'
        '<path d="M12 20V9"/>'
        '<circle cx="12" cy="6" r="2.5"/>'
        '<path d="M17 5v4M15 7h4"/>'
    ),
    "support_edit": (
        '<path d="M6 20V12l6-7"/>'
        '<circle cx="6" cy="20" r="1.5" fill="{color}"/>'
        '<circle cx="6" cy="12" r="2"/>'
        '<circle cx="12" cy="5" r="2"/>'
        '<path d="M15 14l5-5 2 2-5 5-3 1 1-3z"/>'
    ),
    "support_batch": (
        '<circle cx="8" cy="8" r="2"/>'
        '<circle cx="15" cy="7" r="2"/>'
        '<circle cx="12" cy="13" r="2"/>'
        '<path d="M8 10v10M15 9v11M12 15v5M5 20h14"/>'
    ),
    "support_mirror": (
        '<path d="M12 3v18" stroke-dasharray="2 2"/>'
        '<path d="M6 20V9l2-3M18 20V9l-2-3"/>'
        '<path d="M4 20h5M15 20h5"/>'
    ),
    "support_raft": (
        '<path d="M3 18l3-4h12l3 4H3z"/>'
        '<path d="M6 18v2h12v-2"/>'
        '<path d="M8 14V7M16 14V7"/>'
    ),
    "support_brace": (
        '<path d="M6 4v16M18 4v16"/>'
        '<path d="M6 7l12 10M18 7L6 17"/>'
    ),
    "support_tree": (
        '<path d="M12 20v-7"/>'
        '<path d="M12 13L7 6M12 13l5-7M12 11V5"/>'
        '<path d="M8 20h8"/>'
    ),
    "support_profiles": (
        '<path d="M4 7h16M4 12h16M4 17h16"/>'
        '<circle cx="9" cy="7" r="2" fill="{color}"/>'
        '<circle cx="15" cy="12" r="2" fill="{color}"/>'
        '<circle cx="10" cy="17" r="2" fill="{color}"/>'
    ),
    # --- Analysis ---
    "overhang": (
        '<path d="M4 19h16"/>'
        '<path d="M5 10h11l-3 5H5v-5z"/>'
        '<path d="M13 15v3M16 12v5"/>'
        '<circle cx="16" cy="19" r="0.8" fill="{color}"/>'
    ),
    "suction": (
        '<path d="M5 8a7 7 0 0 1 14 0v6H5V8z"/>'
        '<path d="M9 17l3 3 3-3"/>'
        '<path d="M12 14v6"/>'
    ),
    "collision": (
        '<path d="M12 3l2.2 5.3L20 7l-3.5 4.5L21 15l-5.8.5L14 21l-3-4.8L5 19l2-5.5L3 10l5.5-1.2L12 3z"/>'
    ),
    "islands": (
        '<path d="M3 19h18"/>'
        '<ellipse cx="12" cy="10" rx="5" ry="2.5"/>'
        '<circle cx="18" cy="6" r="1.5"/>'
        '<path d="M12 13v3" stroke-dasharray="1.5 1.5"/>'
    ),
    # --- Viewport / Visibility / Camera ---
    "view_solid": (
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z" fill="{color}" fill-opacity="0.22"/>'
        '<path d="M12 12l8-4.5M12 12v9M12 12L4 7.5"/>'
    ),
    "view_xray": (
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/>'
        '<path d="M12 3v18M4 7.5l16 9M20 7.5l-16 9" stroke-dasharray="2 2"/>'
    ),
    "view_cavity": (
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/>'
        '<circle cx="12" cy="12" r="3.5" stroke-dasharray="2 1.5"/>'
    ),
    "view_wire": (
        '<path d="M12 3l8 4.5v9L12 21l-8-4.5v-9L12 3z"/>'
        '<path d="M12 12l8-4.5M12 12v9M12 12L4 7.5M4 16.5l8-4.5 8 4.5"/>'
    ),
    "eye": (
        '<path d="M2 12s3.8-6 10-6 10 6 10 6-3.8 6-10 6-10-6-10-6z"/>'
        '<circle cx="12" cy="12" r="3"/>'
    ),
    "eye_off": (
        '<path d="M3 3l18 18"/>'
        '<path d="M10.6 10.6a3 3 0 0 0 2.8 2.8"/>'
        '<path d="M9.4 6.3A10.7 10.7 0 0 1 12 6c6.2 0 10 6 10 6a16.8 16.8 0 0 1-3.3 3.9"/>'
        '<path d="M6.2 7.5A16.5 16.5 0 0 0 2 12s3.8 6 10 6a10.4 10.4 0 0 0 3.7-.7"/>'
    ),
    "lock": (
        '<rect x="5" y="11" width="14" height="9" rx="2"/>'
        '<path d="M8 11V7a4 4 0 0 1 8 0v4"/>'
    ),
    "unlock": (
        '<rect x="5" y="11" width="14" height="9" rx="2"/>'
        '<path d="M8 11V7a4 4 0 0 1 7.6-1.6"/>'
    ),
    "history": (
        '<path d="M4 12a8 8 0 1 0 2.6-5.9"/>'
        '<path d="M4 4v4.5h4.5"/>'
        '<path d="M12 8v4.5l3 2"/>'
    ),
    "camera": (
        '<path d="M4 8h3.5l1.7-2.5h5.6L16.5 8H20a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/>'
        '<circle cx="12" cy="13.3" r="3.4"/>'
    ),
    "ortho": (
        '<rect x="4" y="4" width="11" height="11" rx="1"/>'
        '<rect x="9" y="9" width="11" height="11" rx="1"/>'
        '<path d="M4 4l5 5M15 4l5 5M4 15l5 5"/>'
    ),
    "home": (
        '<path d="M3 11l9-7 9 7"/>'
        '<path d="M5 10v10h14V10"/>'
        '<path d="M9 20v-6h6v6"/>'
    ),
    "fit": (
        '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>'
        '<rect x="9" y="9" width="6" height="6" rx="1"/>'
    ),
    # --- Playback & 2D Pixel Editor ---
    "play": (
        '<polygon points="7 5 19 12 7 19 7 5" fill="{color}" fill-opacity="0.25"/>'
    ),
    "pause": (
        '<rect x="6" y="5" width="4" height="14" rx="1" fill="{color}" fill-opacity="0.25"/>'
        '<rect x="14" y="5" width="4" height="14" rx="1" fill="{color}" fill-opacity="0.25"/>'
    ),
    "brush": (
        '<path d="M18 3l3 3-9.5 9.5-3.5.5.5-3.5L18 3z"/>'
        '<path d="M8 16c-1.8 0-3 1.2-3 3 0 .8-.5 1.5-1.5 2 2.5 0 5.5-.5 6.5-2.5.4-.8.2-2.5-2-2.5z"/>'
    ),
    "eraser": (
        '<path d="M15 4l6 6-9 9H6l-3-3 12-12z"/>'
        '<path d="M10 9l6 6M12 19h9"/>'
    ),
    "rect_tool": (
        '<rect x="4" y="5" width="16" height="14" rx="1.5" stroke-dasharray="3 2"/>'
        '<rect x="3" y="4" width="2.5" height="2.5" fill="{color}"/>'
        '<rect x="18.5" y="17.5" width="2.5" height="2.5" fill="{color}"/>'
    ),
    "zoom_in": (
        '<circle cx="10.5" cy="10.5" r="6.5"/>'
        '<path d="M15.5 15.5L21 21"/>'
        '<path d="M10.5 7.5v6M7.5 10.5h6"/>'
    ),
    "zoom_out": (
        '<circle cx="10.5" cy="10.5" r="6.5"/>'
        '<path d="M15.5 15.5L21 21"/>'
        '<path d="M7.5 10.5h6"/>'
    ),
    "zoom_fit": (
        '<path d="M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5"/>'
        '<circle cx="12" cy="12" r="2.5"/>'
    ),
    "calibrator": (
        '<rect x="3" y="4" width="18" height="16" rx="2"/>'
        '<path d="M7 16V12M11 16V9M15 16V7M19 16v-3"/>'
        '<path d="M5 16h14"/>'
    ),
    # --- Extra UI chrome icons ---
    "chevron_down": '<path d="M6 9l6 6 6-6"/>',
    "chevron_right": '<path d="M9 6l6 6-6 6"/>',
    "chevron_left": '<path d="M15 6l-6 6 6 6"/>',
    "chevron_up": '<path d="M6 15l6-6 6 6"/>',
    "close": '<path d="M6 6l12 12M18 6L6 18"/>',
    "warning": (
        '<path d="M12 3L2.5 19.5h19L12 3z"/>'
        '<path d="M12 9v5"/>'
        '<circle cx="12" cy="16.8" r="0.8" fill="{color}"/>'
    ),
    "check": '<path d="M5 12.5l4.5 4.5L19 7"/>',
    "info": (
        '<circle cx="12" cy="12" r="9"/>'
        '<path d="M12 11v5"/>'
        '<circle cx="12" cy="8" r="0.8" fill="{color}"/>'
    ),
    "plus": '<path d="M12 5v14M5 12h14"/>',
    "minus": '<path d="M5 12h14"/>',
}

_FALLBACK_BODY: Final[str] = (
    '<rect x="4" y="4" width="16" height="16" rx="3"/>'
    '<circle cx="12" cy="12" r="2" fill="{color}"/>'
)

ICON_NAMES: Final[tuple[str, ...]] = tuple(_ICON_BODIES.keys())

_PIXMAP_CACHE: dict[tuple[str, str, int, int], QPixmap] = {}
_ICON_CACHE: dict[tuple[str, str | None, int], QIcon] = {}


def has_icon(name: str) -> bool:
    """Return True if `name` is a registered vector icon."""
    return name in _ICON_BODIES


def available_icons() -> tuple[str, ...]:
    """Return tuple of all built-in icon names."""
    return ICON_NAMES


def svg_source(name: str, color: str | None = None) -> str:
    """Build raw SVG XML string for `name` tinted with `color`."""
    stroke = color or TOKENS["text.primary"]
    body_tpl = _ICON_BODIES.get(name, _FALLBACK_BODY)
    body = body_tpl.replace("{color}", stroke)
    return _SVG_TEMPLATE.format(color=stroke, body=body)


def pixmap(name: str, color: str | None = None, size: int = 20, dpr: int = 2) -> QPixmap:
    """Render vector icon `name` to a crisp HiDPI `QPixmap`."""
    stroke = color or TOKENS["text.primary"]
    px_size = max(8, int(size))
    scale = max(1, int(dpr))
    key = (name, stroke, px_size, scale)
    cached = _PIXMAP_CACHE.get(key)
    if cached is not None:
        return cached

    raw = svg_source(name, stroke).encode("utf-8")
    renderer = QSvgRenderer(QByteArray(raw))

    pm = QPixmap(px_size * scale, px_size * scale)
    pm.fill(Qt.GlobalColor.transparent)
    pm.setDevicePixelRatio(float(scale))
    painter = QPainter(pm)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    # Явные границы: без них Qt берёт размер в физических пикселях и рисует в dpr раз крупнее
    renderer.render(painter, QRectF(0, 0, px_size, px_size))
    painter.end()

    _PIXMAP_CACHE[key] = pm
    return pm


def icon(name: str, color: str | None = None, size: int = 20) -> QIcon:
    """Return a cached multi-state `QIcon` rendered from built-in vector SVG."""
    cache_key = (name, color, max(8, int(size)))
    cached = _ICON_CACHE.get(cache_key)
    if cached is not None:
        return cached

    base_color = color or TOKENS["text.primary"]
    qicon = QIcon()
    qicon.addPixmap(pixmap(name, base_color, size), QIcon.Mode.Normal, QIcon.State.Off)
    qicon.addPixmap(
        pixmap(name, TOKENS["accent.hover"] if color is None else base_color, size),
        QIcon.Mode.Active,
        QIcon.State.Off,
    )
    qicon.addPixmap(
        pixmap(name, TOKENS["accent.primary"] if color is None else base_color, size),
        QIcon.Mode.Normal,
        QIcon.State.On,
    )
    qicon.addPixmap(
        pixmap(name, TOKENS["accent.hover"] if color is None else base_color, size),
        QIcon.Mode.Selected,
        QIcon.State.On,
    )
    qicon.addPixmap(
        pixmap(name, TOKENS["text.disabled"], size),
        QIcon.Mode.Disabled,
        QIcon.State.Off,
    )
    qicon.addPixmap(
        pixmap(name, TOKENS["text.disabled"], size),
        QIcon.Mode.Disabled,
        QIcon.State.On,
    )

    _ICON_CACHE[cache_key] = qicon
    return qicon


def clear_icon_cache() -> None:
    """Clear rendered pixmap/icon caches (useful on theme change or tests)."""
    _PIXMAP_CACHE.clear()
    _ICON_CACHE.clear()


__all__ = [
    "ICON_NAMES",
    "available_icons",
    "clear_icon_cache",
    "has_icon",
    "icon",
    "pixmap",
    "svg_source",
]
