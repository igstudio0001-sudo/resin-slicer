"""2D QPainter HUD overlays rendered cleanly over the OpenGL 3D viewport.

Includes:
- Interactive clickable View Cube / Orientation Triad (top-right)
- Ortho / Persp pill toggle & ISO quick reset pill
- Marquee box selection rectangle
- Live measure dimension callouts
- Active RMB orbit pivot crosshair ring (green) & live gizmo delta badge
- FPS / GL backend & Under-Bed indicator badges
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
)

from .camera import OrbitCamera
from .interface import CameraPreset


@dataclass
class MeasureCallout:
    """World-space 3D measurement line & label projected into the 2D HUD."""

    p1: NDArray[np.float64]
    p2: NDArray[np.float64]
    label: str = ""

    @property
    def display_label(self) -> str:
        if self.label:
            return self.label
        dist = float(np.linalg.norm(self.p2 - self.p1))
        return f"{dist:.2f} mm"


# Cube face geometry in unit [-1, 1]^3 space (counter-clockwise outward winding)
_CUBE_FACES: list[tuple[CameraPreset, str, NDArray[np.float64], list[NDArray[np.float64]]]] = [
    (
        CameraPreset.TOP,
        "TOP",
        np.array([0.0, 0.0, 1.0]),
        [
            np.array([-1.0, -1.0, 1.0]),
            np.array([1.0, -1.0, 1.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([-1.0, 1.0, 1.0]),
        ],
    ),
    (
        CameraPreset.BOTTOM,
        "BOT",
        np.array([0.0, 0.0, -1.0]),
        [
            np.array([-1.0, 1.0, -1.0]),
            np.array([1.0, 1.0, -1.0]),
            np.array([1.0, -1.0, -1.0]),
            np.array([-1.0, -1.0, -1.0]),
        ],
    ),
    (
        CameraPreset.FRONT,
        "FRONT",
        np.array([0.0, -1.0, 0.0]),
        [
            np.array([-1.0, -1.0, -1.0]),
            np.array([1.0, -1.0, -1.0]),
            np.array([1.0, -1.0, 1.0]),
            np.array([-1.0, -1.0, 1.0]),
        ],
    ),
    (
        CameraPreset.BACK,
        "BACK",
        np.array([0.0, 1.0, 0.0]),
        [
            np.array([1.0, 1.0, -1.0]),
            np.array([-1.0, 1.0, -1.0]),
            np.array([-1.0, 1.0, 1.0]),
            np.array([1.0, 1.0, 1.0]),
        ],
    ),
    (
        CameraPreset.RIGHT,
        "RIGHT",
        np.array([1.0, 0.0, 0.0]),
        [
            np.array([1.0, -1.0, -1.0]),
            np.array([1.0, 1.0, -1.0]),
            np.array([1.0, 1.0, 1.0]),
            np.array([1.0, -1.0, 1.0]),
        ],
    ),
    (
        CameraPreset.LEFT,
        "LEFT",
        np.array([-1.0, 0.0, 0.0]),
        [
            np.array([-1.0, 1.0, -1.0]),
            np.array([-1.0, -1.0, -1.0]),
            np.array([-1.0, -1.0, 1.0]),
            np.array([-1.0, 1.0, 1.0]),
        ],
    ),
]


def _point_in_poly(x: float, y: float, poly: list[QPointF]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i].x(), poly[i].y()
        xj, yj = poly[j].x(), poly[j].y()
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


class ViewportHUD:
    """Manages 2D overlay geometry, hit-testing, and QPainter rendering."""

    CUBE_SIZE_PX: int = 86
    MARGIN_PX: int = 14

    def __init__(self) -> None:
        self.hovered_preset: CameraPreset | None = None
        self.hovered_ortho: bool = False
        self.hovered_iso: bool = False

        self._visible_faces: list[tuple[CameraPreset, str, list[QPointF], float]] = []
        self._ortho_rect: QRectF = QRectF()
        self._iso_rect: QRectF = QRectF()

        self.marquee_rect: tuple[int, int, int, int] | None = None
        self.measure_callouts: list[MeasureCallout] = []
        self.backend_label: str = "GL 3.3 Core"
        self.fps: float = 0.0

    # ------------------------------------------------------------------
    # Layout & Projection of View Cube
    # ------------------------------------------------------------------

    def _compute_cube_layout(self, width: int, height: int, camera: OrbitCamera) -> tuple[float, float, float]:
        cx = float(width - self.MARGIN_PX - self.CUBE_SIZE_PX // 2)
        cy = float(self.MARGIN_PX + self.CUBE_SIZE_PX // 2)
        scale = float(self.CUBE_SIZE_PX) * 0.27

        pill_y = cy + self.CUBE_SIZE_PX * 0.5 + 8.0
        self._ortho_rect = QRectF(cx - 43.0, pill_y, 50.0, 20.0)
        self._iso_rect = QRectF(cx + 11.0, pill_y, 32.0, 20.0)

        right, up, forward = camera.basis()
        back = -forward

        visible: list[tuple[CameraPreset, str, list[QPointF], float]] = []
        for preset, label, normal, corners in _CUBE_FACES:
            facing = float(np.dot(normal, back))
            if facing <= 0.03:
                continue
            pts_2d: list[QPointF] = []
            z_sum = 0.0
            for c in corners:
                px = float(np.dot(c, right))
                py = float(np.dot(c, up))
                pz = float(np.dot(c, back))
                pts_2d.append(QPointF(cx + px * scale, cy - py * scale))
                z_sum += pz
            visible.append((preset, label, pts_2d, z_sum * 0.25))

        # Sort back-to-front for painter's algorithm
        visible.sort(key=lambda item: item[3])
        self._visible_faces = visible
        return cx, cy, scale

    # ------------------------------------------------------------------
    # Hit Testing (Hover & Click)
    # ------------------------------------------------------------------

    def hit_test(
        self,
        x: float,
        y: float,
        width: int,
        height: int,
        camera: OrbitCamera,
    ) -> tuple[str, CameraPreset | None] | None:
        """Return `("preset", CameraPreset)`, `("toggle_ortho", None)`, or `None`."""
        self._compute_cube_layout(width, height, camera)

        if self._ortho_rect.contains(QPointF(x, y)):
            return ("toggle_ortho", None)
        if self._iso_rect.contains(QPointF(x, y)):
            return ("preset", CameraPreset.ISO)

        # Check front-most visible cube face first
        for preset, _label, poly, _depth in reversed(self._visible_faces):
            if _point_in_poly(x, y, poly):
                return ("preset", preset)

        return None

    def update_hover(
        self,
        x: float,
        y: float,
        width: int,
        height: int,
        camera: OrbitCamera,
    ) -> bool:
        """Update hover highlight flags; returns True if visual state changed."""
        old = (self.hovered_preset, self.hovered_ortho, self.hovered_iso)
        self.hovered_preset = None
        self.hovered_ortho = False
        self.hovered_iso = False

        hit = self.hit_test(x, y, width, height, camera)
        if hit is not None:
            action, preset = hit
            if action == "toggle_ortho":
                self.hovered_ortho = True
            elif action == "preset":
                if self._iso_rect.contains(QPointF(x, y)):
                    self.hovered_iso = True
                else:
                    self.hovered_preset = preset

        return old != (self.hovered_preset, self.hovered_ortho, self.hovered_iso)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def paint(
        self,
        painter: QPainter,
        width: int,
        height: int,
        camera: OrbitCamera,
        gizmo_delta_label: str = "",
        gizmo_origin_world: NDArray[np.float64] | None = None,
    ) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        self._paint_pivot_indicator(painter, camera)
        self._paint_measure_callouts(painter, camera)
        self._paint_gizmo_badge(painter, camera, gizmo_delta_label, gizmo_origin_world)
        self._paint_marquee(painter)
        self._paint_view_cube(painter, width, height, camera)
        self._paint_status_badges(painter, width, height, camera)

        painter.restore()

    def _paint_pivot_indicator(self, painter: QPainter, camera: OrbitCamera) -> None:
        if not camera.pivot_visible or camera.pivot_world is None:
            return
        sx, sy, sz = camera.world_to_screen(camera.pivot_world)
        if sz < -1.0 or sz > 1.0:
            return
        green = QColor("#2ECC71")
        painter.setPen(QPen(green, 1.5))
        painter.setBrush(QColor(46, 204, 113, 35))
        painter.drawEllipse(QPointF(sx, sy), 8.0, 8.0)
        painter.setBrush(green)
        painter.drawEllipse(QPointF(sx, sy), 2.2, 2.2)

    def _paint_measure_callouts(self, painter: QPainter, camera: OrbitCamera) -> None:
        if not self.measure_callouts:
            return
        cyan = QColor("#22C8E8")
        line_pen = QPen(cyan, 1.6, Qt.PenStyle.DashLine)
        font = QFont("Consolas", 9)
        font.setStyleHint(QFont.StyleHint.Monospace)
        painter.setFont(font)
        fm = painter.fontMetrics()

        for mc in self.measure_callouts:
            x1, y1, z1 = camera.world_to_screen(mc.p1)
            x2, y2, z2 = camera.world_to_screen(mc.p2)
            if (z1 < -1.0 or z1 > 1.0) and (z2 < -1.0 or z2 > 1.0):
                continue

            painter.setPen(line_pen)
            painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))

            painter.setPen(QPen(QColor("#FFFFFF"), 1.2))
            painter.setBrush(cyan)
            painter.drawEllipse(QPointF(x1, y1), 3.5, 3.5)
            painter.drawEllipse(QPointF(x2, y2), 3.5, 3.5)

            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2) - 14.0
            txt = mc.display_label
            tw = fm.horizontalAdvance(txt) + 14
            th = fm.height() + 6
            pill = QRectF(mx - tw * 0.5, my - th * 0.5, tw, th)
            painter.setPen(QPen(cyan, 1.0))
            painter.setBrush(QColor(22, 24, 29, 220))
            painter.drawRoundedRect(pill, 4.0, 4.0)
            painter.setPen(QColor("#E6E9EF"))
            painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)

    def _paint_gizmo_badge(
        self,
        painter: QPainter,
        camera: OrbitCamera,
        label: str,
        origin_world: NDArray[np.float64] | None,
    ) -> None:
        if not label or origin_world is None:
            return
        sx, sy, sz = camera.world_to_screen(origin_world)
        if sz < -1.0 or sz > 1.0:
            return
        font = QFont("Consolas", 9)
        font.setStyleHint(QFont.StyleHint.Monospace)
        painter.setFont(font)
        fm = painter.fontMetrics()
        tw = fm.horizontalAdvance(label) + 14
        th = fm.height() + 6
        rect = QRectF(sx + 14.0, sy - th - 14.0, tw, th)
        painter.setPen(QPen(QColor("#00B4D8"), 1.0))
        painter.setBrush(QColor(22, 24, 29, 230))
        painter.drawRoundedRect(rect, 4.0, 4.0)
        painter.setPen(QColor("#E6E9EF"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, label)

    def _paint_marquee(self, painter: QPainter) -> None:
        if self.marquee_rect is None:
            return
        x, y, w, h = self.marquee_rect
        if w <= 1 and h <= 1:
            return
        rect = QRect(int(x), int(y), int(w), int(h))
        painter.setBrush(QColor(34, 200, 232, 38))
        painter.setPen(QPen(QColor("#22C8E8"), 1.5, Qt.PenStyle.DashLine))
        painter.drawRect(rect)

    def _paint_view_cube(
        self,
        painter: QPainter,
        width: int,
        height: int,
        camera: OrbitCamera,
    ) -> None:
        cx, cy, scale = self._compute_cube_layout(width, height, camera)

        # Subtle circular dark halo behind cube
        painter.setPen(QPen(QColor(45, 50, 62, 140), 1.0))
        painter.setBrush(QColor(22, 24, 29, 145))
        painter.drawEllipse(QPointF(cx, cy), self.CUBE_SIZE_PX * 0.48, self.CUBE_SIZE_PX * 0.48)

        # Draw orientation triad axes behind/around cube
        right, up, forward = camera.basis()
        back = -forward
        origin_corner = np.array([-1.15, -1.15, -1.15])
        ox = cx + float(np.dot(origin_corner, right)) * scale
        oy = cy - float(np.dot(origin_corner, up)) * scale
        axes = (
            ("X", np.array([1.0, 0.0, 0.0]), QColor("#EF4444")),
            ("Y", np.array([0.0, 1.0, 0.0]), QColor("#2ECC71")),
            ("Z", np.array([0.0, 0.0, 1.0]), QColor("#3B82F6")),
        )
        triad_font = QFont("Segoe UI", 7, QFont.Weight.Bold)
        painter.setFont(triad_font)
        for ax_lbl, ax_vec, ax_col in axes:
            tip = origin_corner + ax_vec * 1.15
            tx = cx + float(np.dot(tip, right)) * scale
            ty = cy - float(np.dot(tip, up)) * scale
            painter.setPen(QPen(ax_col, 1.8))
            painter.drawLine(QPointF(ox, oy), QPointF(tx, ty))
            lbl_pt = origin_corner + ax_vec * 1.48
            lx = cx + float(np.dot(lbl_pt, right)) * scale
            ly = cy - float(np.dot(lbl_pt, up)) * scale
            painter.drawText(QRectF(lx - 8, ly - 7, 16, 14), Qt.AlignmentFlag.AlignCenter, ax_lbl)

        # Draw visible cube faces
        face_font = QFont("Segoe UI", 7, QFont.Weight.DemiBold)
        painter.setFont(face_font)
        for preset, label, poly, depth in self._visible_faces:
            is_hov = self.hovered_preset == preset
            shade = int(36 + max(0.0, min(1.0, (depth + 1.0) * 0.5)) * 22)
            fill = QColor(34, 200, 232, 165) if is_hov else QColor(shade, shade + 5, shade + 14, 225)
            border = QColor("#22C8E8") if is_hov else QColor("#3D4556")
            painter.setBrush(QBrush(fill))
            painter.setPen(QPen(border, 1.2))
            painter.drawPolygon(QPolygonF(poly))

            # Center label on face if face has sufficient projected area
            fx = sum(p.x() for p in poly) * 0.25
            fy = sum(p.y() for p in poly) * 0.25
            span = math.hypot(poly[1].x() - poly[0].x(), poly[1].y() - poly[0].y())
            if span > 16.0:
                painter.setPen(QColor("#12141A") if is_hov else QColor("#E6E9EF"))
                painter.drawText(QRectF(fx - 22, fy - 8, 44, 16), Qt.AlignmentFlag.AlignCenter, label)

        # Ortho / Persp pill badge
        pill_font = QFont("Segoe UI", 8, QFont.Weight.DemiBold)
        painter.setFont(pill_font)
        ortho_active = camera.ortho
        o_border = QColor("#00B4D8") if (ortho_active or self.hovered_ortho) else QColor("#2D323E")
        o_fill = QColor(0, 180, 216, 55) if ortho_active else (
            QColor(46, 51, 64, 220) if self.hovered_ortho else QColor(25, 28, 34, 210)
        )
        painter.setPen(QPen(o_border, 1.1))
        painter.setBrush(o_fill)
        painter.drawRoundedRect(self._ortho_rect, 4.0, 4.0)
        painter.setPen(QColor("#22C8E8") if ortho_active else QColor("#E6E9EF"))
        painter.drawText(self._ortho_rect, Qt.AlignmentFlag.AlignCenter, "ORTHO" if ortho_active else "PERSP")

        # ISO pill badge
        i_border = QColor("#22C8E8") if self.hovered_iso else QColor("#2D323E")
        i_fill = QColor(46, 51, 64, 220) if self.hovered_iso else QColor(25, 28, 34, 210)
        painter.setPen(QPen(i_border, 1.1))
        painter.setBrush(i_fill)
        painter.drawRoundedRect(self._iso_rect, 4.0, 4.0)
        painter.setPen(QColor("#E6E9EF"))
        painter.drawText(self._iso_rect, Qt.AlignmentFlag.AlignCenter, "ISO")

    def _paint_status_badges(
        self,
        painter: QPainter,
        width: int,
        height: int,
        camera: OrbitCamera,
    ) -> None:
        font = QFont("Consolas", 8)
        font.setStyleHint(QFont.StyleHint.Monospace)
        painter.setFont(font)
        fm = painter.fontMetrics()

        fps_str = f"{self.fps:4.0f} FPS" if self.fps > 0.5 else "-- FPS"
        text = f"{self.backend_label}  ·  {fps_str}"
        tw = fm.horizontalAdvance(text) + 16
        th = 20
        x = 12
        y = max(12, height - th - 12)
        rect = QRectF(x, y, tw, th)

        path = QPainterPath()
        path.addRoundedRect(rect, 4.0, 4.0)
        painter.fillPath(path, QColor(22, 24, 29, 185))
        painter.setPen(QPen(QColor("#2D323E"), 1.0))
        painter.drawPath(path)
        painter.setPen(QColor("#8C95A6"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

        if camera.is_under_bed():
            ub_txt = "UNDER BED · TIPS ONLY"
            ub_w = fm.horizontalAdvance(ub_txt) + 16
            ub_rect = QRectF(x + tw + 8, y, ub_w, th)
            painter.setPen(QPen(QColor("#00B4D8"), 1.0))
            painter.setBrush(QColor(0, 180, 216, 45))
            painter.drawRoundedRect(ub_rect, 4.0, 4.0)
            painter.setPen(QColor("#22C8E8"))
            painter.drawText(ub_rect, Qt.AlignmentFlag.AlignCenter, ub_txt)
