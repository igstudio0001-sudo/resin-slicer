"""8-tab Support Profile Editor (`SupportCenterTool`) with vector schematics."""
from __future__ import annotations

import copy
import math

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from slicer.model.contracts import SupportComplexity, SupportProfile
from slicer.model.profiles import ProfileStore
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import mono_font, qcolor
from slicer.ui.common.widgets import LabeledRow, SegmentedControl, SliderSpin
from slicer.ui.tools.tool_base import ToolBase, ToolContext

from .profile_box import SupportProfileBox


# ---------------------------------------------------------------------------
# Vector QPainter Schematic Parameter Diagram
# ---------------------------------------------------------------------------


class SupportSchematicWidget(QWidget):
    """Vector CAD schematic diagram driven by live `SupportProfile`."""

    def __init__(
        self,
        section: str = "top",
        profile: SupportProfile | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._section = section
        self._profile = copy.deepcopy(profile) if profile is not None else SupportProfile()
        self.setFixedHeight(112)
        self.setMinimumWidth(210)

    def set_section(self, section: str) -> None:
        self._section = section
        self.update()

    def set_profile(self, profile: SupportProfile) -> None:
        self._profile = copy.deepcopy(profile)
        self.update()

    def _draw_dim_arrow(
        self,
        p: QPainter,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        label: str,
        offset: tuple[float, float] = (0.0, -4.0),
    ) -> None:
        pen = QPen(qcolor("accent.primary"), 1.2)
        p.setPen(pen)
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        dx, dy = x2 - x1, y2 - y1
        ln = math.hypot(dx, dy)
        if ln > 6.0:
            ux, uy = dx / ln, dy / ln
            px, py = -uy, ux
            sz = 4.0
            for (ex, ey, sgn) in ((x1, y1, 1.0), (x2, y2, -1.0)):
                p.drawLine(
                    QPointF(ex, ey),
                    QPointF(ex + sgn * ux * sz + px * sz * 0.5, ey + sgn * uy * sz + py * sz * 0.5),
                )
                p.drawLine(
                    QPointF(ex, ey),
                    QPointF(ex + sgn * ux * sz - px * sz * 0.5, ey + sgn * uy * sz - py * sz * 0.5),
                )

        p.setFont(mono_font(7.5, bold=True))
        p.setPen(qcolor("accent.hover"))
        mx = 0.5 * (x1 + x2) + offset[0]
        my = 0.5 * (y1 + y2) + offset[1]
        p.drawText(QRectF(mx - 42, my - 9, 84, 18), Qt.AlignmentFlag.AlignCenter, label)

    def paintEvent(self, event: QPaintEvent) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = QRectF(1.0, 1.0, self.width() - 2.0, self.height() - 2.0)
        p.setPen(QPen(qcolor("border.subtle"), 1.0))
        p.setBrush(qcolor("bg.input"))
        p.drawRoundedRect(rect, 5.0, 5.0)

        # Subtle engineering grid
        p.setPen(QPen(QColor(50, 57, 73, 70), 0.7))
        for gx in range(16, self.width(), 16):
            p.drawLine(gx, 4, gx, self.height() - 4)
        for gy in range(16, self.height(), 16):
            p.drawLine(4, gy, self.width() - 4, gy)

        cx = self.width() * 0.5
        h = float(self.height())
        sp = self._profile

        fill_mesh = QBrush(QColor(91, 141, 190, 95))
        pen_mesh = QPen(qcolor("mesh.default"), 1.5)
        fill_sup = QBrush(QColor(0, 180, 216, 75))
        pen_sup = QPen(qcolor("accent.primary"), 1.6)
        pen_bed = QPen(qcolor("text.muted"), 1.5)

        sec = self._section
        if sec == "top":
            # Model overhang block at top
            p.setPen(pen_mesh)
            p.setBrush(fill_mesh)
            p.drawRect(QRectF(cx - 58, 12, 116, 20))

            # Support tip (cone / sphere / bar)
            p.setPen(pen_sup)
            p.setBrush(fill_sup)
            tip_w = max(4.0, min(14.0, sp.tip_d * 14.0))
            pil_w = max(12.0, min(28.0, sp.pillar_d * 14.0))
            pen_px = max(2.0, min(10.0, sp.contact_depth * 18.0))
            y_surf = 32.0
            y_neck = 78.0

            if sp.tip_shape == "sphere":
                poly = QPolygonF(
                    [
                        QPointF(cx - tip_w * 0.45, y_surf + 2),
                        QPointF(cx + tip_w * 0.45, y_surf + 2),
                        QPointF(cx + pil_w * 0.5, y_neck),
                        QPointF(cx - pil_w * 0.5, y_neck),
                    ]
                )
                p.drawPolygon(poly)
                p.drawEllipse(QPointF(cx, y_surf), tip_w * 0.65, tip_w * 0.65)
            elif sp.tip_shape == "bar":
                p.drawRect(QRectF(cx - tip_w * 0.5, y_surf - pen_px, tip_w, 26 + pen_px))
                collar = QPolygonF(
                    [
                        QPointF(cx - tip_w * 0.5, y_surf + 26),
                        QPointF(cx + tip_w * 0.5, y_surf + 26),
                        QPointF(cx + pil_w * 0.5, y_neck),
                        QPointF(cx - pil_w * 0.5, y_neck),
                    ]
                )
                p.drawPolygon(collar)
            else:
                poly = QPolygonF(
                    [
                        QPointF(cx - tip_w * 0.5, y_surf - pen_px),
                        QPointF(cx + tip_w * 0.5, y_surf - pen_px),
                        QPointF(cx + pil_w * 0.5, y_neck),
                        QPointF(cx - pil_w * 0.5, y_neck),
                    ]
                )
                p.drawPolygon(poly)

            # Pillar stub below neck
            p.drawRect(QRectF(cx - pil_w * 0.5, y_neck, pil_w, 22))
            self._draw_dim_arrow(p, cx - tip_w * 0.5 - 24, y_surf, cx + tip_w * 0.5 + 24, y_surf, f"Ø{sp.tip_d:.2f}", (0, -10))
            self._draw_dim_arrow(p, cx + 48, y_surf, cx + 48, y_neck, f"L={sp.tip_len:.1f}", (24, 0))
            self._draw_dim_arrow(p, cx - 50, y_surf - pen_px, cx - 50, y_surf, f"d={sp.contact_depth:.2f}", (-24, 0))

        elif sec == "middle":
            p.setPen(pen_sup)
            p.setBrush(fill_sup)
            w_top = max(10.0, min(26.0, sp.pillar_d * 13.0))
            w_bot = max(12.0, min(32.0, sp.pillar_bottom_d * 13.0))
            tilt_shift = min(38.0, math.tan(math.radians(min(45.0, sp.max_tilt_deg))) * 24.0)
            poly = QPolygonF(
                [
                    QPointF(cx - w_top * 0.5 - tilt_shift * 0.4, 20),
                    QPointF(cx + w_top * 0.5 - tilt_shift * 0.4, 20),
                    QPointF(cx + w_bot * 0.5 + tilt_shift * 0.4, 92),
                    QPointF(cx - w_bot * 0.5 + tilt_shift * 0.4, 92),
                ]
            )
            p.drawPolygon(poly)
            self._draw_dim_arrow(p, cx - 54, 24, cx + 22, 24, f"Ø{sp.pillar_d:.2f}", (-12, -8))
            self._draw_dim_arrow(p, cx - 22, 92, cx + 54, 92, f"Ø{sp.pillar_bottom_d:.2f}", (14, 10))
            self._draw_dim_arrow(p, cx + 46, 30, cx + 46, 78, f"≤{sp.max_tilt_deg:.0f}°", (22, 0))

        elif sec == "bottom":
            # Build plate line
            p.setPen(pen_bed)
            p.drawLine(QPointF(20, 92), QPointF(self.width() - 20, 92))
            # Model lifted above bed
            p.setPen(pen_mesh)
            p.setBrush(fill_mesh)
            p.drawRect(QRectF(cx - 46, 14, 92, 18))
            # Pillar + foot cone
            p.setPen(pen_sup)
            p.setBrush(fill_sup)
            pw = max(10.0, min(22.0, sp.pillar_bottom_d * 11.0))
            fw = max(24.0, min(58.0, sp.foot_d * 12.0))
            fh = max(12.0, min(28.0, sp.foot_h * 12.0))
            p.drawRect(QRectF(cx - pw * 0.5, 32, pw, 92 - 32 - fh))
            foot = QPolygonF(
                [
                    QPointF(cx - pw * 0.5, 92 - fh),
                    QPointF(cx + pw * 0.5, 92 - fh),
                    QPointF(cx + fw * 0.5, 92),
                    QPointF(cx - fw * 0.5, 92),
                ]
            )
            p.drawPolygon(foot)
            self._draw_dim_arrow(p, cx - 64, 32, cx - 64, 92, f"Z+{sp.lift:.1f}", (-18, 0))
            self._draw_dim_arrow(p, cx + 54, 92 - fh, cx + 54, 92, f"H={sp.foot_h:.1f}", (20, 0))
            self._draw_dim_arrow(p, cx - fw * 0.5, 101, cx + fw * 0.5, 101, f"Ø{sp.foot_d:.1f}", (0, 2))

        elif sec == "raft":
            p.setPen(pen_bed)
            p.drawLine(QPointF(16, 90), QPointF(self.width() - 16, 90))
            p.setPen(pen_sup)
            p.setBrush(fill_sup)
            rh = max(12.0, min(28.0, sp.raft_h * 15.0))
            slope_inset = 0.0 if sp.raft_slope >= 85.0 else min(22.0, rh / max(0.3, math.tan(math.radians(sp.raft_slope))))
            w_bot = 132.0
            if sp.raft_shape == "cross_grid":
                # Perforated grid cross-section
                for x0 in (-58, -32, -6, 20, 46):
                    p.drawRect(QRectF(cx + x0, 90 - rh, 14, rh))
                p.drawLine(QPointF(cx - 60, 90 - rh), QPointF(cx + 62, 90 - rh))
            elif sp.raft_shape == "contour":
                path = QPainterPath()
                path.addRoundedRect(QRectF(cx - 64, 90 - rh, 128, rh), 8, 8)
                p.drawPath(path)
            else:
                # skate or plate trapezoid
                poly = QPolygonF(
                    [
                        QPointF(cx - w_bot * 0.5 + slope_inset, 90 - rh),
                        QPointF(cx + w_bot * 0.5 - slope_inset, 90 - rh),
                        QPointF(cx + w_bot * 0.5, 90),
                        QPointF(cx - w_bot * 0.5, 90),
                    ]
                )
                p.drawPolygon(poly)
            # Two pillar feet standing on raft
            for ox in (-30.0, 30.0):
                p.drawRect(QRectF(cx + ox - 5, 36, 10, 90 - rh - 36))
            self._draw_dim_arrow(p, cx + 76, 90 - rh, cx + 76, 90, f"H={sp.raft_h:.1f}", (14, 0))
            self._draw_dim_arrow(p, cx - 64, 24, cx + 64, 24, f"{sp.raft_shape} · {sp.raft_slope:.0f}°", (0, -2))

        elif sec == "mini":
            # Two overhang surfaces + short mini bridge strut
            p.setPen(pen_mesh)
            p.setBrush(fill_mesh)
            p.drawRect(QRectF(cx - 56, 16, 112, 18))
            p.drawRect(QRectF(cx - 56, 78, 112, 18))
            p.setPen(pen_sup)
            p.setBrush(fill_sup)
            mw = max(4.0, min(14.0, sp.mini_d * 14.0))
            p.drawRect(QRectF(cx - mw * 0.5, 34, mw, 44))
            self._draw_dim_arrow(p, cx + 44, 34, cx + 44, 78, f"≤{sp.mini_len:.1f}", (22, 0))
            self._draw_dim_arrow(p, cx - 44, 56, cx - mw * 0.5 - 4, 56, f"Ø{sp.mini_d:.2f}", (-14, -10))

        elif sec == "brace":
            # Two tall pillars + X cross-braces
            p.setPen(pen_bed)
            p.drawLine(QPointF(24, 94), QPointF(self.width() - 24, 94))
            p.setPen(pen_sup)
            p.setBrush(fill_sup)
            p.drawRect(QRectF(cx - 46, 16, 10, 78))
            p.drawRect(QRectF(cx + 36, 16, 10, 78))
            brace_pen = QPen(qcolor("status.warn"), max(1.5, min(3.5, sp.brace_d * 2.0)))
            p.setPen(brace_pen)
            p.drawLine(QPointF(cx - 36, 26), QPointF(cx + 36, 62))
            p.drawLine(QPointF(cx + 36, 26), QPointF(cx - 36, 62))
            p.drawLine(QPointF(cx - 36, 62), QPointF(cx + 36, 86))
            p.drawLine(QPointF(cx + 36, 62), QPointF(cx - 36, 86))
            self._draw_dim_arrow(p, cx - 41, 14, cx + 41, 14, f"XY≤{sp.brace_xy:.0f}", (0, -2))
            self._draw_dim_arrow(p, cx + 66, 62, cx + 66, 94, f"Z₀={sp.brace_start:.0f}", (18, 0))

        elif sec == "tree":
            # Trunk + 3 branches fanning up to model tips
            p.setPen(pen_bed)
            p.drawLine(QPointF(24, 94), QPointF(self.width() - 24, 94))
            trunk_pen = QPen(qcolor("accent.primary"), max(3.5, min(7.0, sp.tree_d * 3.0)))
            branch_pen = QPen(qcolor("accent.hover"), 2.2)
            p.setPen(trunk_pen)
            p.drawLine(QPointF(cx, 94), QPointF(cx, 56))
            p.setPen(branch_pen)
            for ox in (-42.0, 0.0, 42.0):
                p.drawLine(QPointF(cx, 56), QPointF(cx + ox, 22))
                p.setBrush(qcolor("status.ok"))
                p.drawEllipse(QPointF(cx + ox, 20), 3.0, 3.0)
            p.setBrush(qcolor("accent.primary"))
            p.drawEllipse(QPointF(cx, 56), 4.0, 4.0)
            self._draw_dim_arrow(p, cx - 42, 14, cx + 42, 14, f"R={sp.tree_r:.0f} · ≤{sp.tree_max}", (0, -2))
            self._draw_dim_arrow(p, cx + 52, 56, cx + 52, 94, f"Ø{sp.tree_d:.1f}", (18, 0))

        else:
            # Auto placement overhang angle + spacing diagram
            p.setPen(pen_mesh)
            p.setBrush(fill_mesh)
            rad = math.radians(max(15.0, min(75.0, sp.angle)))
            dy = 32.0
            dx = dy / max(0.2, math.tan(rad))
            poly = QPolygonF(
                [
                    QPointF(cx - 56, 16),
                    QPointF(cx + 56, 16),
                    QPointF(cx + 56, 16 + dy),
                    QPointF(cx - 56 + min(52.0, dx), 16 + dy),
                ]
            )
            p.drawPolygon(poly)
            # Red overhang underline + support dots
            p.setPen(QPen(qcolor("mesh.overhang"), 2.2))
            p.drawLine(QPointF(cx - 56 + min(52.0, dx), 16 + dy), QPointF(cx + 56, 16 + dy))
            p.setPen(pen_sup)
            for ox in (-10.0, 14.0, 38.0):
                p.drawLine(QPointF(cx + ox, 16 + dy), QPointF(cx + ox, 92))
            self._draw_dim_arrow(p, cx - 10, 74, cx + 14, 74, f"{sp.spacing:.1f}мм", (0, -10))
            self._draw_dim_arrow(p, cx - 64, 24, cx - 64, 54, f"{sp.angle:.0f}°", (-14, 0))

        p.end()


# ---------------------------------------------------------------------------
# 8-Tab Support Profile Editor (`SupportCenterTool`)
# ---------------------------------------------------------------------------


_RAFT_UI_TO_MODEL = {
    "contour": "contour",
    "skate": "skate",
    "rectangle": "plate",
    "plate": "plate",
    "cross_grid": "cross_grid",
}
_RAFT_MODEL_TO_UI = {
    "contour": "contour",
    "skate": "skate",
    "plate": "rectangle",
    "rectangle": "rectangle",
    "cross_grid": "cross_grid",
}


class SupportCenterTool(ToolBase):
    """Full 8-tab Support Profile Editor (`tool_id='support_center'`)."""

    tool_id = "support_center"
    title = "Профили поддержек"
    category = "supports"

    def __init__(
        self,
        ctx: ToolContext,
        profile_store: ProfileStore | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(ctx, parent)
        self._syncing = False
        self._schematics: list[SupportSchematicWidget] = []
        self._tier_rows: list[tuple[QWidget, SupportComplexity]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        self.profile_box = SupportProfileBox(
            profile_store=profile_store,
            project=ctx.project,
            show_complexity=True,
            show_actions=True,
            parent=self,
        )
        self.profile_box.profile_changed.connect(self._on_profile_selected)
        self.profile_box.complexity_changed.connect(self._on_complexity_changed)
        root.addWidget(self.profile_box)

        self.tabs = QTabWidget(self)
        self.tabs.setUsesScrollButtons(True)
        root.addWidget(self.tabs, 1)

        self._build_tabs()

        # Footer buttons: Save Profile & Reset
        footer = QHBoxLayout()
        footer.setSpacing(6)
        self.btn_save = QPushButton("Сохранить профиль", self)
        self.btn_save.setIcon(load_icon("save", size=14))
        self.btn_save.setProperty("accent", True)
        self.btn_save.clicked.connect(self._on_save_clicked)

        self.btn_reset = QPushButton("Сброс", self)
        self.btn_reset.setIcon(load_icon("reset", size=14))
        self.btn_reset.clicked.connect(self.reset)

        footer.addWidget(self.btn_save, 1)
        footer.addWidget(self.btn_reset, 0)
        root.addLayout(footer)

        self._load_profile_into_controls(self.profile_box.current_profile())
        self.apply_complexity_tier(self.profile_box.complexity())

    # ------------------------------------------------------------------
    # Tab Construction (8 sections)
    # ------------------------------------------------------------------

    def _make_tab_page(self, section: str) -> tuple[QWidget, QVBoxLayout, SupportSchematicWidget]:
        scroll = QScrollArea(self.tabs)
        scroll.setWidgetResizable(True)
        inner = QWidget(scroll)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        schematic = SupportSchematicWidget(section, self.profile_box.current_profile(), inner)
        self._schematics.append(schematic)
        layout.addWidget(schematic)
        scroll.setWidget(inner)
        return scroll, layout, schematic

    def _add_row(
        self,
        layout: QVBoxLayout,
        label: str,
        widget: QWidget,
        tier: SupportComplexity = SupportComplexity.BASIC,
        tooltip: str = "",
    ) -> LabeledRow:
        row = LabeledRow(label, widget, tooltip=tooltip, label_width=108)
        layout.addWidget(row)
        self._tier_rows.append((row, tier))
        return row

    def _add_check(
        self,
        layout: QVBoxLayout,
        text: str,
        tier: SupportComplexity = SupportComplexity.BASIC,
    ) -> QCheckBox:
        cb = QCheckBox(text)
        cb.stateChanged.connect(self._on_param_edited)
        layout.addWidget(cb)
        self._tier_rows.append((cb, tier))
        return cb

    def _make_spin(
        self,
        lo: float,
        hi: float,
        val: float,
        step: float,
        decimals: int,
        suffix: str,
    ) -> SliderSpin:
        s = SliderSpin(lo, hi, val, step=step, decimals=decimals, suffix=suffix)
        s.value_changed.connect(self._on_param_edited)
        return s

    def _build_tabs(self) -> None:
        # 1. Наконечник (Top)
        pg1, lay1, _ = self._make_tab_page("top")
        self.tip_shape_seg = SegmentedControl(
            [("cone", "Конус"), ("sphere", "Сфера"), ("bar", "Стержень")]
        )
        self.tip_shape_seg.current_changed.connect(self._on_param_edited)
        self._add_row(lay1, "Форма:", self.tip_shape_seg, SupportComplexity.BASIC)
        self.sp_tip_d = self._make_spin(0.15, 2.0, 0.4, 0.05, 2, " мм")
        self._add_row(lay1, "Диаметр:", self.sp_tip_d, SupportComplexity.BASIC)
        self.sp_contact_depth = self._make_spin(0.0, 1.5, 0.25, 0.05, 2, " мм")
        self._add_row(lay1, "Глубина:", self.sp_contact_depth, SupportComplexity.ADVANCED)
        self.sp_tip_len = self._make_spin(0.5, 10.0, 2.5, 0.1, 2, " мм")
        self._add_row(lay1, "Длина:", self.sp_tip_len, SupportComplexity.ADVANCED)
        lay1.addStretch(1)
        self.tabs.addTab(pg1, "Наконечник")

        # 2. Стойка (Middle)
        pg2, lay2, _ = self._make_tab_page("middle")
        self.sp_pillar_d = self._make_spin(0.3, 4.0, 1.0, 0.05, 2, " мм")
        self._add_row(lay2, "Верхний Ø:", self.sp_pillar_d, SupportComplexity.BASIC)
        self.sp_pillar_bot_d = self._make_spin(0.3, 5.0, 1.2, 0.05, 2, " мм")
        self._add_row(lay2, "Нижний Ø:", self.sp_pillar_bot_d, SupportComplexity.ADVANCED)
        self.sp_max_tilt = self._make_spin(5.0, 60.0, 45.0, 1.0, 0, " °")
        self._add_row(lay2, "Макс. наклон:", self.sp_max_tilt, SupportComplexity.PRO)
        lay2.addStretch(1)
        self.tabs.addTab(pg2, "Стойка")

        # 3. Подошва (Bottom)
        pg3, lay3, _ = self._make_tab_page("bottom")
        self.sp_foot_d = self._make_spin(0.8, 10.0, 2.5, 0.1, 2, " мм")
        self._add_row(lay3, "Диаметр:", self.sp_foot_d, SupportComplexity.BASIC)
        self.sp_foot_h = self._make_spin(0.2, 5.0, 1.0, 0.1, 2, " мм")
        self._add_row(lay3, "Высота:", self.sp_foot_h, SupportComplexity.ADVANCED)
        self.sp_lift = self._make_spin(0.0, 25.0, 5.0, 0.5, 1, " мм")
        self._add_row(lay3, "Подъём Z:", self.sp_lift, SupportComplexity.BASIC)
        lay3.addStretch(1)
        self.tabs.addTab(pg3, "Подошва")

        # 4. Рафт (Raft)
        pg4, lay4, _ = self._make_tab_page("raft")
        self.cb_raft = self._add_check(lay4, "Включить рафт", SupportComplexity.BASIC)
        self.raft_shape_seg = SegmentedControl(
            [
                ("contour", "Контур"),
                ("skate", "Skate"),
                ("rectangle", "Прямоуг."),
                ("cross_grid", "Сетка"),
            ]
        )
        self.raft_shape_seg.current_changed.connect(self._on_param_edited)
        self._add_row(lay4, "Форма:", self.raft_shape_seg, SupportComplexity.BASIC)
        self.sp_raft_h = self._make_spin(0.2, 5.0, 1.0, 0.1, 2, " мм")
        self._add_row(lay4, "Толщина:", self.sp_raft_h, SupportComplexity.BASIC)
        self.sp_raft_margin = self._make_spin(0.0, 10.0, 1.5, 0.1, 2, " мм")
        self._add_row(lay4, "Отступ:", self.sp_raft_margin, SupportComplexity.ADVANCED)
        self.sp_raft_slope = self._make_spin(15.0, 90.0, 45.0, 1.0, 0, " °")
        self._add_row(lay4, "Фаска:", self.sp_raft_slope, SupportComplexity.ADVANCED)
        lay4.addStretch(1)
        self.tabs.addTab(pg4, "Рафт")

        # 5. Мини (Mini)
        pg5, lay5, _ = self._make_tab_page("mini")
        self.cb_mini = self._add_check(lay5, "Разрешить мини-поддержки (модель-модель)", SupportComplexity.BASIC)
        self.sp_mini_d = self._make_spin(0.2, 2.0, 0.5, 0.05, 2, " мм")
        self._add_row(lay5, "Диаметр:", self.sp_mini_d, SupportComplexity.BASIC)
        self.sp_mini_len = self._make_spin(0.5, 15.0, 3.0, 0.2, 1, " мм")
        self._add_row(lay5, "Макс. длина:", self.sp_mini_len, SupportComplexity.ADVANCED)
        lay5.addStretch(1)
        self.tabs.addTab(pg5, "Мини")

        # 6. Связи (Braces)
        pg6, lay6, _ = self._make_tab_page("brace")
        self.cb_brace_auto = self._add_check(lay6, "Авто-связи (включая стволы деревьев)", SupportComplexity.BASIC)
        self.sp_brace_d = self._make_spin(0.3, 3.0, 1.0, 0.05, 2, " мм")
        self._add_row(lay6, "Диаметр:", self.sp_brace_d, SupportComplexity.BASIC)
        self.sp_brace_start = self._make_spin(1.0, 50.0, 10.0, 0.5, 1, " мм")
        self._add_row(lay6, "Высота старта:", self.sp_brace_start, SupportComplexity.ADVANCED)
        self.sp_brace_dz = self._make_spin(0.5, 20.0, 2.0, 0.5, 1, " мм")
        self._add_row(lay6, "Мин. шаг dZ:", self.sp_brace_dz, SupportComplexity.PRO)
        self.sp_brace_xy = self._make_spin(5.0, 80.0, 30.0, 1.0, 0, " мм")
        self._add_row(lay6, "Макс. шаг XY:", self.sp_brace_xy, SupportComplexity.PRO)
        lay6.addStretch(1)
        self.tabs.addTab(pg6, "Связи")

        # 7. Деревья (Trees)
        pg7, lay7, _ = self._make_tab_page("tree")
        self.cb_tree_enabled = self._add_check(lay7, "Авто-объединение в деревья", SupportComplexity.BASIC)
        self.sp_tree_d = self._make_spin(0.6, 5.0, 1.6, 0.1, 2, " мм")
        self._add_row(lay7, "Диаметр ствола:", self.sp_tree_d, SupportComplexity.BASIC)
        self.sp_tree_r = self._make_spin(2.0, 30.0, 8.0, 0.5, 1, " мм")
        self._add_row(lay7, "Радиус слияния:", self.sp_tree_r, SupportComplexity.ADVANCED)
        self.sp_tree_max = self._make_spin(2.0, 12.0, 4.0, 1.0, 0, " шт")
        self._add_row(lay7, "Макс. ветвей:", self.sp_tree_max, SupportComplexity.ADVANCED)
        self.sp_tree_angle = self._make_spin(10.0, 65.0, 35.0, 1.0, 0, " °")
        self._add_row(lay7, "Угол ветви:", self.sp_tree_angle, SupportComplexity.PRO)
        lay7.addStretch(1)
        self.tabs.addTab(pg7, "Деревья")

        # 8. Авто (Auto)
        pg8, lay8, _ = self._make_tab_page("auto")
        self.sp_angle = self._make_spin(15.0, 75.0, 45.0, 1.0, 0, " °")
        self._add_row(lay8, "Угол свеса:", self.sp_angle, SupportComplexity.BASIC)
        self.sp_spacing = self._make_spin(0.8, 15.0, 3.0, 0.1, 2, " мм")
        self._add_row(lay8, "Шаг опор:", self.sp_spacing, SupportComplexity.BASIC)
        self.sp_min_gap = self._make_spin(0.3, 5.0, 1.0, 0.1, 2, " мм")
        self._add_row(lay8, "Мин. зазор:", self.sp_min_gap, SupportComplexity.ADVANCED)
        self.sp_voxel = self._make_spin(0.1, 1.5, 0.3, 0.05, 2, " мм")
        self._add_row(lay8, "Воксель:", self.sp_voxel, SupportComplexity.PRO)
        self.cb_adaptive = self._add_check(lay8, "Адаптивный наклон наконечника", SupportComplexity.ADVANCED)
        self.cb_cavity = self._add_check(lay8, "Опоры внутри полостей", SupportComplexity.PRO)
        lay8.addStretch(1)
        self.tabs.addTab(pg8, "Авто")

    # ------------------------------------------------------------------
    # State Sync
    # ------------------------------------------------------------------

    def apply_complexity_tier(self, tier: SupportComplexity | str) -> None:
        val = tier.value if isinstance(tier, SupportComplexity) else str(tier)
        rank = {"basic": 0, "advanced": 1, "pro": 2}.get(val, 0)
        tier_rank = {
            SupportComplexity.BASIC: 0,
            SupportComplexity.ADVANCED: 1,
            SupportComplexity.PRO: 2,
        }
        for w, req in self._tier_rows:
            w.setVisible(tier_rank[req] <= rank)

    def _load_profile_into_controls(self, sp: SupportProfile) -> None:
        self._syncing = True
        try:
            self.tip_shape_seg.set_current_key(sp.tip_shape, emit=False)
            self.sp_tip_d.set_value(sp.tip_d, emit=False)
            self.sp_contact_depth.set_value(sp.contact_depth, emit=False)
            self.sp_tip_len.set_value(sp.tip_len, emit=False)

            self.sp_pillar_d.set_value(sp.pillar_d, emit=False)
            self.sp_pillar_bot_d.set_value(sp.pillar_bottom_d, emit=False)
            self.sp_max_tilt.set_value(sp.max_tilt_deg, emit=False)

            self.sp_foot_d.set_value(sp.foot_d, emit=False)
            self.sp_foot_h.set_value(sp.foot_h, emit=False)
            self.sp_lift.set_value(sp.lift, emit=False)

            self.cb_raft.setChecked(bool(sp.raft))
            self.raft_shape_seg.set_current_key(_RAFT_MODEL_TO_UI.get(sp.raft_shape, "skate"), emit=False)
            self.sp_raft_h.set_value(sp.raft_h, emit=False)
            self.sp_raft_margin.set_value(sp.raft_margin, emit=False)
            self.sp_raft_slope.set_value(sp.raft_slope, emit=False)

            self.cb_mini.setChecked(bool(sp.mini))
            self.sp_mini_d.set_value(sp.mini_d, emit=False)
            self.sp_mini_len.set_value(sp.mini_len, emit=False)

            self.cb_brace_auto.setChecked(bool(sp.brace_auto))
            self.sp_brace_d.set_value(sp.brace_d, emit=False)
            self.sp_brace_start.set_value(sp.brace_start, emit=False)
            self.sp_brace_dz.set_value(sp.brace_dz, emit=False)
            self.sp_brace_xy.set_value(sp.brace_xy, emit=False)

            self.cb_tree_enabled.setChecked(bool(sp.tree_enabled))
            self.sp_tree_d.set_value(sp.tree_d, emit=False)
            self.sp_tree_r.set_value(sp.tree_r, emit=False)
            self.sp_tree_max.set_value(float(sp.tree_max), emit=False)
            self.sp_tree_angle.set_value(sp.tree_angle, emit=False)

            self.sp_angle.set_value(sp.angle, emit=False)
            self.sp_spacing.set_value(sp.spacing, emit=False)
            self.sp_min_gap.set_value(sp.min_gap, emit=False)
            self.sp_voxel.set_value(sp.voxel, emit=False)
            self.cb_adaptive.setChecked(bool(sp.adaptive))
            self.cb_cavity.setChecked(bool(sp.cavity))
        finally:
            self._syncing = False

        for sch in self._schematics:
            sch.set_profile(sp)

    def read_profile(self) -> SupportProfile:
        base = self.profile_box.current_profile()
        tip_shape = self.tip_shape_seg.current_key()
        if tip_shape not in ("cone", "sphere", "bar"):
            tip_shape = "cone"
        raft_ui = self.raft_shape_seg.current_key()
        raft_shape = _RAFT_UI_TO_MODEL.get(raft_ui, "skate")

        return SupportProfile(
            name=base.name,
            complexity=self.profile_box.complexity(),
            tip_shape=tip_shape,  # type: ignore[arg-type]
            tip_d=self.sp_tip_d.value(),
            contact_depth=self.sp_contact_depth.value(),
            tip_len=self.sp_tip_len.value(),
            pillar_d=self.sp_pillar_d.value(),
            pillar_bottom_d=self.sp_pillar_bot_d.value(),
            max_tilt_deg=self.sp_max_tilt.value(),
            foot_d=self.sp_foot_d.value(),
            foot_h=self.sp_foot_h.value(),
            lift=self.sp_lift.value(),
            raft=self.cb_raft.isChecked(),
            raft_shape=raft_shape,  # type: ignore[arg-type]
            raft_h=self.sp_raft_h.value(),
            raft_margin=self.sp_raft_margin.value(),
            raft_slope=self.sp_raft_slope.value(),
            mini=self.cb_mini.isChecked(),
            mini_len=self.sp_mini_len.value(),
            mini_d=self.sp_mini_d.value(),
            brace_auto=self.cb_brace_auto.isChecked(),
            brace_d=self.sp_brace_d.value(),
            brace_start=self.sp_brace_start.value(),
            brace_dz=self.sp_brace_dz.value(),
            brace_xy=self.sp_brace_xy.value(),
            tree_enabled=self.cb_tree_enabled.isChecked(),
            tree_r=self.sp_tree_r.value(),
            tree_max=int(round(self.sp_tree_max.value())),
            tree_angle=self.sp_tree_angle.value(),
            tree_d=self.sp_tree_d.value(),
            angle=self.sp_angle.value(),
            spacing=self.sp_spacing.value(),
            min_gap=self.sp_min_gap.value(),
            voxel=self.sp_voxel.value(),
            cavity=self.cb_cavity.isChecked(),
            adaptive=self.cb_adaptive.isChecked(),
        )

    def _on_profile_selected(self, sp: SupportProfile) -> None:
        self._load_profile_into_controls(sp)
        self.apply_complexity_tier(sp.complexity)

    def _on_complexity_changed(self, tier: str) -> None:
        self.apply_complexity_tier(tier)

    def _on_param_edited(self, *_args) -> None:
        if self._syncing:
            return
        sp = self.read_profile()
        self.profile_box.update_live_profile(sp)
        for sch in self._schematics:
            sch.set_profile(sp)

    def _on_save_clicked(self) -> None:
        sp = self.read_profile()
        self.profile_box.update_live_profile(sp)
        self.profile_box.save_current_profile()
        self.ctx.set_status(f"Профиль «{sp.name}» сохранён", 3000)

    def activate(self) -> None:
        super().activate()
        if self.ctx.project is not None:
            self.profile_box.set_profile(self.ctx.project.support_profile, emit=False)
            self._load_profile_into_controls(self.profile_box.current_profile())
            self.apply_complexity_tier(self.profile_box.complexity())

    def apply(self) -> None:
        self._on_save_clicked()

    def reset(self) -> None:
        restored = self.profile_box.reset_current_profile()
        self._load_profile_into_controls(restored)
        self.ctx.set_status(f"Профиль «{restored.name}» сброшен", 2500)
