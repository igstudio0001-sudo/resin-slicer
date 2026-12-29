"""Post-Slice Layer Scrubber + 2D Zoom/Pan Pixel Brush Editor.

Provides:
- `LayerTrackSlider`: Custom vertical layer track with island & suction tick markers.
- `LayerScrubber`: Vertical scrubber, layer jump spinbox, Z-mm readout, prev/next,
  and Play/Pause layer animation timer.
- `Layer2DCanvas`: High-speed 2D grayscale slice viewer with mouse-wheel zoom to
  cursor, MMB/Space panning, pixel grid at >=8x zoom, island + small-island ring
  and suction-cup overlays, plus interactive 2D Pixel Editor (`View`, `Brush`,
  `Eraser`, `Rect`) with patch-based local Undo/Redo.
- `LayerPreviewPanel`: Ready-to-mount composite Post-Slice panel uniting toolbar,
  `Layer2DCanvas`, `LayerScrubber`, and coordinate/exposure HUD.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from slicer.engine.contracts import SliceResult
from slicer.model.contracts import EncodedLayer, IslandHit, SuctionCupHit
from slicer.model.slice_data import decode_encoded_layer, encode_layer_image
from slicer.ui.common.i18n import tr_ru
from slicer.ui.common.icons import icon as load_icon
from slicer.ui.common.theme import TOKENS, mono_font, qcolor
from slicer.ui.common.widgets import SegmentedControl, SliderSpin

# ---------------------------------------------------------------------------
# LayerScrubber & LayerTrackSlider
# ---------------------------------------------------------------------------


class _LayerSpinBox(QSpinBox):
    """0-based internal layer index displayed as 1-based human layer number."""

    def textFromValue(self, value: int) -> str:
        return str(value + 1)

    def valueFromText(self, text: str) -> int:
        cleaned = text.strip()
        try:
            return max(0, int(cleaned) - 1)
        except ValueError:
            return self.value()


class LayerTrackSlider(QWidget):
    """Vertical Z-layer scrubber track with painted island & suction tick markers."""

    value_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._count: int = 0
        self._value: int = 0
        self._island_layers: set[int] = set()
        self._suction_layers: set[int] = set()
        self._dragging: bool = False

        self.setMinimumWidth(34)
        self.setMinimumHeight(120)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def set_count(self, count: int) -> None:
        self._count = max(0, int(count))
        if self._count == 0:
            self._value = 0
        else:
            self._value = max(0, min(self._count - 1, self._value))
        self.update()

    def count(self) -> int:
        return self._count

    def value(self) -> int:
        return self._value

    def set_value(self, value: int, emit: bool = False) -> None:
        if self._count <= 0:
            clamped = 0
        else:
            clamped = max(0, min(self._count - 1, int(value)))
        if clamped == self._value:
            return
        self._value = clamped
        self.update()
        if emit:
            self.value_changed.emit(self._value)

    def set_island_layers(self, layers: Iterable[int]) -> None:
        self._island_layers = {int(i) for i in layers}
        self.update()

    def island_layers(self) -> frozenset[int]:
        return frozenset(self._island_layers)

    def set_suction_layers(self, layers: Iterable[int]) -> None:
        self._suction_layers = {int(i) for i in layers}
        self.update()

    def _track_bounds(self) -> tuple[float, float]:
        margin = 12.0
        return margin, max(margin + 1.0, self.height() - margin)

    def _layer_to_y(self, layer_idx: int) -> float:
        y_top, y_bot = self._track_bounds()
        if self._count <= 1:
            return y_bot
        frac = layer_idx / float(self._count - 1)
        return y_bot - frac * (y_bot - y_top)

    def _y_to_layer(self, y: float) -> int:
        if self._count <= 1:
            return 0
        y_top, y_bot = self._track_bounds()
        frac = (y_bot - y) / max(1e-6, y_bot - y_top)
        frac = max(0.0, min(1.0, frac))
        return int(round(frac * (self._count - 1)))

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        cx = self.width() * 0.5
        y_top, y_bot = self._track_bounds()
        groove_w = 8.0
        groove_rect = QRectF(cx - groove_w * 0.5, y_top, groove_w, y_bot - y_top)

        # Groove background
        painter.setPen(QPen(qcolor("border.subtle"), 1.0))
        painter.setBrush(qcolor("bg.input"))
        painter.drawRoundedRect(groove_rect, 4.0, 4.0)

        if self._count > 0:
            cur_y = self._layer_to_y(self._value)

            # Filled cyan progress from bottom (layer 0) to current layer
            fill_rect = QRectF(cx - groove_w * 0.5 + 1.0, cur_y, groove_w - 2.0, max(2.0, y_bot - cur_y))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(qcolor("accent.primary", 180))
            painter.drawRoundedRect(fill_rect, 3.0, 3.0)

            # Suction cup markers on left side of groove
            if self._suction_layers:
                painter.setPen(QPen(qcolor("mesh.cavity"), 1.5))
                for idx in self._suction_layers:
                    if 0 <= idx < self._count:
                        ty = self._layer_to_y(idx)
                        painter.drawLine(QPointF(cx - groove_w * 0.5 - 5.0, ty), QPointF(cx - 1.0, ty))

            # Island indicator ticks painted directly across groove + right wing
            if self._island_layers:
                painter.setPen(QPen(qcolor("mesh.island"), 1.8))
                for idx in self._island_layers:
                    if 0 <= idx < self._count:
                        ty = self._layer_to_y(idx)
                        painter.drawLine(QPointF(cx - groove_w * 0.5, ty), QPointF(cx + groove_w * 0.5 + 6.0, ty))

            # Current handle pill
            handle_w = 18.0
            handle_h = 8.0
            handle_rect = QRectF(cx - handle_w * 0.5, cur_y - handle_h * 0.5, handle_w, handle_h)
            painter.setPen(QPen(qcolor("accent.hover"), 1.6))
            painter.setBrush(qcolor("text.primary"))
            painter.drawRoundedRect(handle_rect, 4.0, 4.0)

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._count > 0:
            self._dragging = True
            self.set_value(self._y_to_layer(event.position().y()), emit=True)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._count > 0:
            self.set_value(self._y_to_layer(event.position().y()), emit=True)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._count <= 0:
            return
        delta = event.angleDelta().y()
        if delta != 0:
            step = 1 if delta > 0 else -1
            self.set_value(self._value + step, emit=True)
            event.accept()


class LayerScrubber(QFrame):
    """Vertical layer scrubber with island ticks, jump spinbox, Z-mm & Play."""

    layer_changed = Signal(int)
    play_state_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LayerScrubber")
        self.setFixedWidth(78)
        self.setStyleSheet(
            f"#LayerScrubber {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-left: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )

        self._count: int = 0
        self._layer_height_mm: float = 0.05
        self._z_heights_mm: list[float] = []
        self._current: int = 0
        self._fps: float = 12.0
        self._syncing: bool = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)

        # Max layer count label at top
        self._max_label = QLabel("0", self)
        self._max_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._max_label.setFont(mono_font(8.0))
        self._max_label.setProperty("muted", True)
        layout.addWidget(self._max_label)

        # Vertical track slider with painted island ticks
        self.track = LayerTrackSlider(self)
        self.track.value_changed.connect(self._on_track_changed)
        layout.addWidget(self.track, 1, Qt.AlignmentFlag.AlignHCenter)

        # Numeric layer jump spinbox (displays 1..N, .value() is 0..N-1)
        self.spin = _LayerSpinBox(self)
        self.spin.setRange(0, 0)
        self.spin.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.spin.setFixedWidth(64)
        self.spin.setToolTip(tr_ru("layer.layer"))
        self.spin.valueChanged.connect(self._on_spin_changed)
        layout.addWidget(self.spin, 0, Qt.AlignmentFlag.AlignHCenter)

        # Z mm readout
        self.z_label = QLabel("0.00 mm", self)
        self.z_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.z_label.setFont(mono_font(8.0))
        self.z_label.setStyleSheet(f"color: {TOKENS['accent.hover']};")
        layout.addWidget(self.z_label)

        # Prev / Next step buttons
        step_row = QHBoxLayout()
        step_row.setContentsMargins(0, 0, 0, 0)
        step_row.setSpacing(4)

        self.prev_btn = QToolButton(self)
        self.prev_btn.setIcon(load_icon("chevron_left", size=14))
        self.prev_btn.setFixedSize(28, 24)
        self.prev_btn.setToolTip(tr_ru("layer.prev"))
        self.prev_btn.clicked.connect(self.prev_layer)

        self.next_btn = QToolButton(self)
        self.next_btn.setIcon(load_icon("chevron_right", size=14))
        self.next_btn.setFixedSize(28, 24)
        self.next_btn.setToolTip(tr_ru("layer.next"))
        self.next_btn.clicked.connect(self.next_layer)

        step_row.addWidget(self.prev_btn)
        step_row.addWidget(self.next_btn)
        layout.addLayout(step_row)

        # Play / Pause animation button
        self.play_btn = QToolButton(self)
        self.play_btn.setCheckable(True)
        self.play_btn.setFixedSize(60, 26)
        self.play_btn.setIcon(load_icon("play", size=16))
        self.play_btn.setToolTip(tr_ru("layer.play"))
        self.play_btn.toggled.connect(self._on_play_toggled)
        layout.addWidget(self.play_btn, 0, Qt.AlignmentFlag.AlignHCenter)

        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._on_anim_tick)
        self.set_fps(self._fps)
        self._update_z_label()

    def set_layer_count(
        self,
        count: int,
        layer_height_mm: float = 0.05,
        z_heights_mm: Sequence[float] | None = None,
    ) -> None:
        self._count = max(0, int(count))
        self._layer_height_mm = max(1e-4, float(layer_height_mm))
        self._z_heights_mm = [float(z) for z in z_heights_mm] if z_heights_mm is not None else []
        self._max_label.setText(str(self._count))
        self._syncing = True
        try:
            self.track.set_count(self._count)
            self.spin.setRange(0, max(0, self._count - 1))
            self.spin.setEnabled(self._count > 0)
            self.prev_btn.setEnabled(self._count > 0)
            self.next_btn.setEnabled(self._count > 0)
            self.play_btn.setEnabled(self._count > 1)
            if self._count == 0:
                self._current = 0
                self.pause()
            else:
                self._current = max(0, min(self._count - 1, self._current))
            self.track.set_value(self._current, emit=False)
            self.spin.setValue(self._current)
        finally:
            self._syncing = False
        self._update_z_label()

    def layer_count(self) -> int:
        return self._count

    def current_layer(self) -> int:
        return self._current

    def current_z_mm(self) -> float:
        if self._count <= 0:
            return 0.0
        if 0 <= self._current < len(self._z_heights_mm):
            return self._z_heights_mm[self._current]
        return (self._current + 1) * self._layer_height_mm

    def set_layer(self, index: int, emit: bool = True) -> None:
        if self._count <= 0:
            return
        clamped = max(0, min(self._count - 1, int(index)))
        changed = clamped != self._current
        self._current = clamped
        self._syncing = True
        try:
            self.track.set_value(clamped, emit=False)
            self.spin.setValue(clamped)
        finally:
            self._syncing = False
        self._update_z_label()
        if changed and emit:
            self.layer_changed.emit(self._current)

    def prev_layer(self) -> None:
        if self._count > 0:
            self.set_layer(self._current - 1, emit=True)

    def next_layer(self) -> None:
        if self._count > 0:
            self.set_layer(self._current + 1, emit=True)

    def set_island_layers(self, layers: Iterable[int]) -> None:
        self.track.set_island_layers(layers)

    def set_islands(self, islands: Sequence[IslandHit]) -> None:
        self.track.set_island_layers(hit.layer_index for hit in islands if hit.dangerous)

    def set_suction_layers(self, layers: Iterable[int]) -> None:
        self.track.set_suction_layers(layers)

    def set_suction_cups(self, cups: Sequence[SuctionCupHit]) -> None:
        layers: set[int] = set()
        for cup in cups:
            for idx in range(max(0, cup.layer_start), cup.layer_end + 1):
                layers.add(idx)
        self.track.set_suction_layers(layers)

    def set_fps(self, fps: float) -> None:
        self._fps = max(1.0, min(60.0, float(fps)))
        self._anim_timer.setInterval(max(16, int(round(1000.0 / self._fps))))

    def is_playing(self) -> bool:
        return self._anim_timer.isActive()

    def play(self) -> None:
        if self._count <= 1:
            return
        if not self.play_btn.isChecked():
            self.play_btn.setChecked(True)
        elif not self._anim_timer.isActive():
            self._anim_timer.start()

    def pause(self) -> None:
        if self.play_btn.isChecked():
            self.play_btn.setChecked(False)
        else:
            self._anim_timer.stop()

    def toggle_play(self) -> None:
        if self.is_playing():
            self.pause()
        else:
            self.play()

    def _on_track_changed(self, value: int) -> None:
        if not self._syncing:
            self.set_layer(value, emit=True)

    def _on_spin_changed(self, value: int) -> None:
        if not self._syncing:
            self.set_layer(value, emit=True)

    def _on_play_toggled(self, playing: bool) -> None:
        if playing and self._count > 1:
            self.play_btn.setIcon(load_icon("pause", size=16))
            self.play_btn.setToolTip(tr_ru("layer.pause"))
            self._anim_timer.start()
            self.play_state_changed.emit(True)
        else:
            self._anim_timer.stop()
            if self.play_btn.isChecked():
                self.play_btn.setChecked(False)
            self.play_btn.setIcon(load_icon("play", size=16))
            self.play_btn.setToolTip(tr_ru("layer.play"))
            self.play_state_changed.emit(False)

    def _on_anim_tick(self) -> None:
        if self._count <= 1:
            self.pause()
            return
        nxt = (self._current + 1) % self._count
        self.set_layer(nxt, emit=True)

    def _update_z_label(self) -> None:
        self.z_label.setText(f"{self.current_z_mm():.2f} mm")


# ---------------------------------------------------------------------------
# Layer2DCanvas (Interactive 2D Slice Viewer + Pixel Brush Editor)
# ---------------------------------------------------------------------------


class EditTool(StrEnum):
    VIEW = "view"
    BRUSH = "brush"
    ERASER = "eraser"
    RECT = "rect"


@dataclass
class _PixelPatch:
    """Compact bounding-box undo/redo diff for a single 2D pixel edit."""

    x0: int
    y0: int
    before: NDArray[np.uint8]
    after: NDArray[np.uint8]

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        h, w = self.after.shape
        return (self.x0, self.y0, self.x0 + w, self.y0 + h)


class Layer2DCanvas(QWidget):
    """Interactive 2D grayscale slice viewer with zoom/pan, overlays, and pixel editor."""

    # Emits (layer_idx: int, image_u8: NDArray[uint8], dirty_bbox_xyxy: tuple[int,int,int,int])
    pixels_edited = Signal(int, object, tuple)
    cursor_moved = Signal(int, int, int)  # (px_x, px_y, pixel_val)
    zoom_changed = Signal(float)
    history_changed = Signal(bool, bool)  # (can_undo, can_redo)

    MIN_ZOOM: float = 0.05
    MAX_ZOOM: float = 64.0
    GRID_MIN_ZOOM: float = 8.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(200, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._layer_index: int = 0
        self._z_mm: float = 0.0
        self._image: NDArray[np.uint8] | None = None
        self._qimage: QImage | None = None
        self._pixel_mm: tuple[float, float] = (0.05, 0.05)

        # Overlays
        self._islands: list[IslandHit] = []
        self._suction_cups: list[SuctionCupHit] = []
        self._show_islands: bool = True
        self._show_suction: bool = True

        # Camera transform: screen_pt = image_pt * zoom + pan
        self._zoom: float = 1.0
        self._pan: QPointF = QPointF(0.0, 0.0)
        self._fitted_once: bool = False

        # Editor state
        self._tool: EditTool = EditTool.VIEW
        self._brush_size: int = 8  # 1..64 px diameter
        self._grey_value: int = 255  # 0..255

        # Interaction state
        self._space_held: bool = False
        self._panning: bool = False
        self._pan_last_pos: QPointF = QPointF()
        self._hover_img_pos: QPointF | None = None

        self._stroke_active: bool = False
        self._stroke_last_img: QPointF | None = None
        self._stroke_snapshot: NDArray[np.uint8] | None = None
        self._stroke_dirty: list[int] | None = None  # [x0, y0, x1, y1]

        self._rect_start_img: QPointF | None = None
        self._rect_curr_img: QPointF | None = None

        # Local per-layer undo/redo stack
        self._undo_stack: list[_PixelPatch] = []
        self._redo_stack: list[_PixelPatch] = []
        self._max_history: int = 64

    # -------------------- Data Loading --------------------

    def set_layer_image(
        self,
        layer_idx: int,
        image_u8: NDArray[np.uint8] | None,
        pixel_mm: tuple[float, float] = (0.05, 0.05),
        z_mm: float = 0.0,
        islands: Sequence[IslandHit] | None = None,
        suction_cups: Sequence[SuctionCupHit] | None = None,
        reset_view: bool = False,
    ) -> None:
        """Load a `(H, W)` uint8 slice mask into the 2D canvas."""
        self._layer_index = int(layer_idx)
        self._z_mm = float(z_mm)
        self._pixel_mm = (float(pixel_mm[0]), float(pixel_mm[1]))
        self._islands = list(islands) if islands is not None else []
        self._suction_cups = list(suction_cups) if suction_cups is not None else []

        prev_shape = self._image.shape if self._image is not None else None
        if image_u8 is None:
            self._image = None
            self._qimage = None
        else:
            self._image = np.ascontiguousarray(image_u8, dtype=np.uint8).copy()
            self._rebuild_qimage()

        self.clear_history()
        if self._image is not None and (reset_view or not self._fitted_once or prev_shape != self._image.shape):
            self.fit_to_view()
        self.update()

    def set_encoded_layer(
        self,
        layer: EncodedLayer,
        res_xy: tuple[int, int],
        pixel_mm: tuple[float, float] = (0.05, 0.05),
        islands: Sequence[IslandHit] | None = None,
        suction_cups: Sequence[SuctionCupHit] | None = None,
        reset_view: bool = False,
    ) -> None:
        """Decompress an `EncodedLayer` and load it into the canvas."""
        img = decode_encoded_layer(layer, res_xy)
        self.set_layer_image(
            layer_idx=layer.layer_index,
            image_u8=img,
            pixel_mm=pixel_mm,
            z_mm=layer.z_mm,
            islands=islands,
            suction_cups=suction_cups,
            reset_view=reset_view,
        )

    def encode_current_layer(self, layer_height_mm: float = 0.05) -> EncodedLayer | None:
        """Encode the current canvas buffer back into a compressed `EncodedLayer`."""
        if self._image is None:
            return None
        return encode_layer_image(
            self._image,
            layer_index=self._layer_index,
            z_mm=self._z_mm,
            layer_height_mm=layer_height_mm,
            compress_level=1,
        )

    def image(self) -> NDArray[np.uint8] | None:
        return self._image

    def layer_index(self) -> int:
        return self._layer_index

    def lit_pixel_count(self) -> int:
        if self._image is None:
            return 0
        return int(np.count_nonzero(self._image))

    # -------------------- Tool & Overlay Settings --------------------

    def tool(self) -> EditTool:
        return self._tool

    def set_tool(self, tool: EditTool | str) -> None:
        self._tool = EditTool(tool)
        if self._tool == EditTool.VIEW:
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        else:
            self.setCursor(Qt.CursorShape.CrossCursor)
        self.update()

    def brush_size(self) -> int:
        return self._brush_size

    def set_brush_size(self, px: int) -> None:
        self._brush_size = max(1, min(64, int(px)))
        self.update()

    def grey_value(self) -> int:
        return self._grey_value

    def set_grey_value(self, val: int) -> None:
        self._grey_value = max(0, min(255, int(val)))
        self.update()

    def set_show_islands(self, visible: bool) -> None:
        self._show_islands = bool(visible)
        self.update()

    def set_show_suction(self, visible: bool) -> None:
        self._show_suction = bool(visible)
        self.update()

    def set_overlays(
        self,
        islands: Sequence[IslandHit] | None = None,
        suction_cups: Sequence[SuctionCupHit] | None = None,
    ) -> None:
        if islands is not None:
            self._islands = list(islands)
        if suction_cups is not None:
            self._suction_cups = list(suction_cups)
        self.update()

    # -------------------- Camera / Zoom / Pan --------------------

    def zoom(self) -> float:
        return self._zoom

    def pan(self) -> QPointF:
        return QPointF(self._pan)

    def widget_to_image(self, pt: QPointF) -> QPointF:
        return QPointF(
            (pt.x() - self._pan.x()) / self._zoom,
            (pt.y() - self._pan.y()) / self._zoom,
        )

    def image_to_widget(self, pt: QPointF) -> QPointF:
        return QPointF(
            pt.x() * self._zoom + self._pan.x(),
            pt.y() * self._zoom + self._pan.y(),
        )

    def mm_to_image(self, x_mm: float, y_mm: float) -> QPointF:
        """Точка стола (мм от середины, Y вверх) → пиксель картинки (от левого верхнего угла)."""
        h, w = self._image.shape if self._image is not None else (0, 0)
        return QPointF(
            w / 2.0 + x_mm / max(1e-6, self._pixel_mm[0]),
            h / 2.0 - y_mm / max(1e-6, self._pixel_mm[1]),
        )

    def set_zoom(self, zoom: float, anchor_widget: QPointF | None = None) -> None:
        new_zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(zoom)))
        if abs(new_zoom - self._zoom) < 1e-9:
            return
        if anchor_widget is None:
            anchor_widget = QPointF(self.width() * 0.5, self.height() * 0.5)
        img_pt = self.widget_to_image(anchor_widget)
        self._zoom = new_zoom
        self._pan = QPointF(
            anchor_widget.x() - img_pt.x() * self._zoom,
            anchor_widget.y() - img_pt.y() * self._zoom,
        )
        self.zoom_changed.emit(self._zoom)
        self.update()

    def zoom_at(self, widget_pos: QPointF, factor: float) -> None:
        self.set_zoom(self._zoom * float(factor), anchor_widget=widget_pos)

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom / 1.25)

    def pan_by(self, dx: float, dy: float) -> None:
        self._pan = QPointF(self._pan.x() + float(dx), self._pan.y() + float(dy))
        self.update()

    def fit_to_view(self, margin_px: float = 16.0) -> None:
        if self._image is None:
            return
        h, w = self._image.shape
        avail_w = max(16.0, self.width() - 2.0 * margin_px)
        avail_h = max(16.0, self.height() - 2.0 * margin_px)
        scale = min(avail_w / max(1, w), avail_h / max(1, h))
        self._zoom = max(self.MIN_ZOOM, min(self.MAX_ZOOM, scale))
        self._pan = QPointF(
            (self.width() - w * self._zoom) * 0.5,
            (self.height() - h * self._zoom) * 0.5,
        )
        self._fitted_once = True
        self.zoom_changed.emit(self._zoom)
        self.update()

    # -------------------- Programmatic Painting & Undo/Redo --------------------

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def clear_history(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.history_changed.emit(False, False)

    def undo(self) -> bool:
        if self._image is None or not self._undo_stack:
            return False
        patch = self._undo_stack.pop()
        h, w = patch.before.shape
        self._image[patch.y0 : patch.y0 + h, patch.x0 : patch.x0 + w] = patch.before
        self._redo_stack.append(patch)
        self._rebuild_qimage()
        self.update()
        self.history_changed.emit(self.can_undo(), self.can_redo())
        self.pixels_edited.emit(self._layer_index, self._image, patch.bbox)
        return True

    def redo(self) -> bool:
        if self._image is None or not self._redo_stack:
            return False
        patch = self._redo_stack.pop()
        h, w = patch.after.shape
        self._image[patch.y0 : patch.y0 + h, patch.x0 : patch.x0 + w] = patch.after
        self._undo_stack.append(patch)
        self._rebuild_qimage()
        self.update()
        self.history_changed.emit(self.can_undo(), self.can_redo())
        self.pixels_edited.emit(self._layer_index, self._image, patch.bbox)
        return True

    def paint_circle(
        self,
        cx: float,
        cy: float,
        diameter_px: int | None = None,
        value: int | None = None,
    ) -> tuple[int, int, int, int] | None:
        """Stamp a filled circular brush at `(cx, cy)` and push onto local Undo stack."""
        if self._image is None:
            return None
        diam = self._brush_size if diameter_px is None else max(1, min(64, int(diameter_px)))
        val = self._grey_value if value is None else max(0, min(255, int(value)))
        snapshot = self._image.copy()
        dirty = self._stamp_circle_inplace(cx, cy, diam, val)
        if dirty is None:
            return None
        return self._commit_patch(snapshot, dirty)

    def paint_rect(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        value: int | None = None,
    ) -> tuple[int, int, int, int] | None:
        """Fill an inclusive-exclusive pixel rectangle and push onto local Undo stack."""
        if self._image is None:
            return None
        h, w = self._image.shape
        rx0 = max(0, min(w, min(int(x0), int(x1))))
        rx1 = max(0, min(w, max(int(x0), int(x1))))
        ry0 = max(0, min(h, min(int(y0), int(y1))))
        ry1 = max(0, min(h, max(int(y0), int(y1))))
        if rx1 <= rx0 or ry1 <= ry0:
            return None
        val = self._grey_value if value is None else max(0, min(255, int(value)))
        snapshot = self._image.copy()
        self._image[ry0:ry1, rx0:rx1] = np.uint8(val)
        return self._commit_patch(snapshot, (rx0, ry0, rx1, ry1))

    def _stamp_circle_inplace(
        self,
        cx: float,
        cy: float,
        diameter_px: int,
        value: int,
    ) -> tuple[int, int, int, int] | None:
        if self._image is None:
            return None
        h, w = self._image.shape
        radius = max(0.5, diameter_px * 0.5)
        icx = int(math.floor(cx))
        icy = int(math.floor(cy))
        if diameter_px == 1:
            if 0 <= icx < w and 0 <= icy < h:
                self._image[icy, icx] = np.uint8(value)
                return (icx, icy, icx + 1, icy + 1)
            return None

        r_ceil = int(math.ceil(radius))
        x0 = max(0, icx - r_ceil)
        x1 = min(w, icx + r_ceil + 1)
        y0 = max(0, icy - r_ceil)
        y1 = min(h, icy + r_ceil + 1)
        if x1 <= x0 or y1 <= y0:
            return None

        yy, xx = np.ogrid[y0:y1, x0:x1]
        dx = (xx + 0.5) - cx
        dy = (yy + 0.5) - cy
        mask = (dx * dx + dy * dy) <= (radius * radius)
        if not np.any(mask):
            if 0 <= icx < w and 0 <= icy < h:
                self._image[icy, icx] = np.uint8(value)
                return (icx, icy, icx + 1, icy + 1)
            return None
        self._image[y0:y1, x0:x1][mask] = np.uint8(value)
        return (x0, y0, x1, y1)

    def _stamp_segment_inplace(
        self,
        p0: QPointF,
        p1: QPointF,
        diameter_px: int,
        value: int,
    ) -> tuple[int, int, int, int] | None:
        dist = math.hypot(p1.x() - p0.x(), p1.y() - p0.y())
        step = max(0.5, diameter_px * 0.25)
        n = max(1, int(math.ceil(dist / step)))
        dirty: list[int] | None = None
        for i in range(n + 1):
            t = i / float(n)
            cx = p0.x() + (p1.x() - p0.x()) * t
            cy = p0.y() + (p1.y() - p0.y()) * t
            box = self._stamp_circle_inplace(cx, cy, diameter_px, value)
            if box is not None:
                dirty = self._merge_dirty(dirty, box)
        return tuple(dirty) if dirty is not None else None  # type: ignore[return-value]

    @staticmethod
    def _merge_dirty(
        cur: list[int] | None,
        box: tuple[int, int, int, int],
    ) -> list[int]:
        if cur is None:
            return [box[0], box[1], box[2], box[3]]
        return [
            min(cur[0], box[0]),
            min(cur[1], box[1]),
            max(cur[2], box[2]),
            max(cur[3], box[3]),
        ]

    def _commit_patch(
        self,
        before_full: NDArray[np.uint8],
        bbox: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int] | None:
        if self._image is None:
            return None
        x0, y0, x1, y1 = bbox
        before_patch = before_full[y0:y1, x0:x1].copy()
        after_patch = self._image[y0:y1, x0:x1].copy()
        if np.array_equal(before_patch, after_patch):
            return None

        self._undo_stack.append(_PixelPatch(x0=x0, y0=y0, before=before_patch, after=after_patch))
        if len(self._undo_stack) > self._max_history:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

        self._rebuild_qimage()
        self.update()
        self.history_changed.emit(self.can_undo(), self.can_redo())
        self.pixels_edited.emit(self._layer_index, self._image, bbox)
        return bbox

    def _rebuild_qimage(self) -> None:
        if self._image is None:
            self._qimage = None
            return
        h, w = self._image.shape
        # Pass bytes/buffer view; keep self._image alive for QImage lifetime
        self._qimage = QImage(
            self._image.data,
            w,
            h,
            w,
            QImage.Format.Format_Grayscale8,
        )

    # -------------------- Rendering --------------------

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), qcolor("bg.window"))

        if self._image is None or self._qimage is None:
            painter.setPen(qcolor("text.muted"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr_ru("layer.empty"))
            painter.end()
            return

        h, w = self._image.shape
        img_rect = QRectF(
            self._pan.x(),
            self._pan.y(),
            w * self._zoom,
            h * self._zoom,
        )

        # Build plate backing & subtle border
        painter.fillRect(img_rect, QColor(0, 0, 0))
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, self._zoom < 2.0)
        painter.drawImage(img_rect, self._qimage)

        painter.setPen(QPen(qcolor("border.subtle"), 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(img_rect)

        # Pixel grid overlay at >= 8x zoom (only over visible image region)
        if self._zoom >= self.GRID_MIN_ZOOM:
            self._paint_pixel_grid(painter, w, h)

        # Suction cup overlay (violet)
        if self._show_suction and self._suction_cups:
            self._paint_suction_overlays(painter)

        # Island overlay (magenta-red + small-island rings)
        if self._show_islands and self._islands:
            self._paint_island_overlays(painter)

        # Live Rect drag preview
        if self._rect_start_img is not None and self._rect_curr_img is not None:
            p0 = self.image_to_widget(self._rect_start_img)
            p1 = self.image_to_widget(self._rect_curr_img)
            r = QRectF(p0, p1).normalized()
            pen = QPen(qcolor("accent.hover"), 1.5, Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(qcolor("accent.primary", 45))
            painter.drawRect(r)

        # Live Brush / Eraser cursor circle
        if (
            self._hover_img_pos is not None
            and not self._panning
            and self._tool in (EditTool.BRUSH, EditTool.ERASER)
        ):
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            center = self.image_to_widget(self._hover_img_pos)
            rad_px = max(2.0, self._brush_size * 0.5 * self._zoom)
            color = qcolor("accent.hover") if self._tool == EditTool.BRUSH else qcolor("status.danger")
            painter.setPen(QPen(color, 1.4))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, rad_px, rad_px)

        painter.end()

    def _paint_pixel_grid(self, painter: QPainter, w: int, h: int) -> None:
        tl = self.widget_to_image(QPointF(0.0, 0.0))
        br = self.widget_to_image(QPointF(float(self.width()), float(self.height())))
        x_start = max(0, int(math.floor(tl.x())))
        x_end = min(w, int(math.ceil(br.x())))
        y_start = max(0, int(math.floor(tl.y())))
        y_end = min(h, int(math.ceil(br.y())))

        painter.setPen(QPen(QColor(140, 149, 166, 65), 1.0))
        y_top_w = y_start * self._zoom + self._pan.y()
        y_bot_w = y_end * self._zoom + self._pan.y()
        for x in range(x_start, x_end + 1):
            wx = x * self._zoom + self._pan.x()
            painter.drawLine(QPointF(wx, y_top_w), QPointF(wx, y_bot_w))

        x_left_w = x_start * self._zoom + self._pan.x()
        x_right_w = x_end * self._zoom + self._pan.x()
        for y in range(y_start, y_end + 1):
            wy = y * self._zoom + self._pan.y()
            painter.drawLine(QPointF(x_left_w, wy), QPointF(x_right_w, wy))

    def _paint_island_overlays(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        island_color = qcolor("mesh.island")
        fill_color = qcolor("mesh.island", 70)

        for hit in self._islands:
            if hit.layer_index != self._layer_index:
                continue
            bx0, by0, bx1, by1 = hit.bbox_px
            if bx1 > bx0 and by1 > by0:
                tl = self.image_to_widget(QPointF(float(bx0), float(by0)))
                br = self.image_to_widget(QPointF(float(bx1), float(by1)))
                rect = QRectF(tl, br)
                painter.setPen(QPen(island_color, 1.5))
                painter.setBrush(fill_color)
                painter.drawRect(rect)
                center = rect.center()
                screen_diag = math.hypot(rect.width(), rect.height())
            else:
                center = self.image_to_widget(self.mm_to_image(*hit.centroid_xy_mm))
                screen_diag = 0.0

            # High-visibility pulsing-style ring for small islands so they never vanish
            if screen_diag < 22.0 or hit.pixel_count < 64 or hit.area_mm2 < 1.0:
                ring_r = max(11.0, screen_diag * 0.65 + 4.0)
                painter.setPen(QPen(island_color, 1.8))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(center, ring_r, ring_r)
                painter.setPen(QPen(qcolor("mesh.island", 120), 1.0, Qt.PenStyle.DashLine))
                painter.drawEllipse(center, ring_r + 4.0, ring_r + 4.0)

    def _paint_suction_overlays(self, painter: QPainter) -> None:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        cavity_color = qcolor("mesh.cavity")
        cavity_fill = qcolor("mesh.cavity", 55)
        px_x_mm = max(1e-6, self._pixel_mm[0])

        for cup in self._suction_cups:
            if not (cup.layer_start <= self._layer_index <= cup.layer_end):
                continue
            center = self.image_to_widget(self.mm_to_image(cup.centroid_xyz_mm[0], cup.centroid_xyz_mm[1]))
            radius_mm = math.sqrt(max(0.2, cup.max_area_mm2) / math.pi)
            radius_screen = max(10.0, (radius_mm / px_x_mm) * self._zoom)

            painter.setPen(QPen(cavity_color, 1.8, Qt.PenStyle.DashLine))
            painter.setBrush(cavity_fill)
            painter.drawEllipse(center, radius_screen, radius_screen)

    # -------------------- Input Events --------------------

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._image is None:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 ** (delta / 120.0)
        self.zoom_at(event.position(), factor)
        event.accept()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._image is None:
            super().mousePressEvent(event)
            return

        pos = event.position()
        btn = event.button()

        # MMB or Space+LMB or View-mode LMB -> Pan
        if (
            btn == Qt.MouseButton.MiddleButton
            or (btn == Qt.MouseButton.LeftButton and (self._space_held or self._tool == EditTool.VIEW))
        ):
            self._panning = True
            self._pan_last_pos = pos
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if btn == Qt.MouseButton.LeftButton:
            img_pt = self.widget_to_image(pos)
            if self._tool in (EditTool.BRUSH, EditTool.ERASER):
                self._stroke_active = True
                self._stroke_last_img = img_pt
                self._stroke_snapshot = self._image.copy()
                self._stroke_dirty = None
                val = self._grey_value if self._tool == EditTool.BRUSH else 0
                box = self._stamp_circle_inplace(img_pt.x(), img_pt.y(), self._brush_size, val)
                if box is not None:
                    self._stroke_dirty = self._merge_dirty(self._stroke_dirty, box)
                    self._rebuild_qimage()
                self.update()
                event.accept()
                return

            if self._tool == EditTool.RECT:
                self._rect_start_img = img_pt
                self._rect_curr_img = img_pt
                self.update()
                event.accept()
                return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        pos = event.position()
        if self._image is not None:
            img_pt = self.widget_to_image(pos)
            self._hover_img_pos = img_pt
            ix = int(math.floor(img_pt.x()))
            iy = int(math.floor(img_pt.y()))
            h, w = self._image.shape
            if 0 <= ix < w and 0 <= iy < h:
                self.cursor_moved.emit(ix, iy, int(self._image[iy, ix]))

        if self._panning:
            delta = pos - self._pan_last_pos
            self._pan_last_pos = pos
            self.pan_by(delta.x(), delta.y())
            event.accept()
            return

        if self._stroke_active and self._image is not None and self._stroke_last_img is not None:
            img_pt = self.widget_to_image(pos)
            val = self._grey_value if self._tool == EditTool.BRUSH else 0
            box = self._stamp_segment_inplace(self._stroke_last_img, img_pt, self._brush_size, val)
            self._stroke_last_img = img_pt
            if box is not None:
                self._stroke_dirty = self._merge_dirty(self._stroke_dirty, box)
                self._rebuild_qimage()
            self.update()
            event.accept()
            return

        if self._rect_start_img is not None:
            self._rect_curr_img = self.widget_to_image(pos)
            self.update()
            event.accept()
            return

        if self._tool in (EditTool.BRUSH, EditTool.ERASER):
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(
                Qt.CursorShape.OpenHandCursor
                if self._tool == EditTool.VIEW
                else Qt.CursorShape.CrossCursor
            )
            event.accept()
            return

        if self._stroke_active:
            self._stroke_active = False
            snapshot = self._stroke_snapshot
            dirty = self._stroke_dirty
            self._stroke_snapshot = None
            self._stroke_dirty = None
            self._stroke_last_img = None
            if snapshot is not None and dirty is not None:
                self._commit_patch(snapshot, (dirty[0], dirty[1], dirty[2], dirty[3]))
            event.accept()
            return

        if self._rect_start_img is not None and self._rect_curr_img is not None:
            p0 = self._rect_start_img
            p1 = self._rect_curr_img
            self._rect_start_img = None
            self._rect_curr_img = None
            x0 = int(math.floor(min(p0.x(), p1.x())))
            y0 = int(math.floor(min(p0.y(), p1.y())))
            x1 = int(math.ceil(max(p0.x(), p1.x())))
            y1 = int(math.ceil(max(p0.y(), p1.y())))
            self.paint_rect(x0, y0, x1, y1, value=self._grey_value)
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._hover_img_pos = None
        self.update()
        super().leaveEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        mods = event.modifiers()
        if key == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        if mods & Qt.KeyboardModifier.ControlModifier:
            if key == Qt.Key.Key_Z:
                if mods & Qt.KeyboardModifier.ShiftModifier:
                    self.redo()
                else:
                    self.undo()
                event.accept()
                return
            if key == Qt.Key.Key_Y:
                self.redo()
                event.accept()
                return
        if key == Qt.Key.Key_BracketLeft:
            self.set_brush_size(self._brush_size - 2)
            event.accept()
            return
        if key == Qt.Key.Key_BracketRight:
            self.set_brush_size(self._brush_size + 2)
            event.accept()
            return
        if key == Qt.Key.Key_F:
            self.fit_to_view()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            self._space_held = False
            if not self._panning:
                self.setCursor(
                    Qt.CursorShape.OpenHandCursor
                    if self._tool == EditTool.VIEW
                    else Qt.CursorShape.CrossCursor
                )
            event.accept()
            return
        super().keyReleaseEvent(event)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._image is not None and not self._fitted_once:
            self.fit_to_view()


# ---------------------------------------------------------------------------
# LayerPreviewPanel (Composite Post-Slice 2D Panel)
# ---------------------------------------------------------------------------


class LayerPreviewPanel(QWidget):
    """Complete Post-Slice 2D Layer Preview + Pixel Editor + Scrubber panel."""

    layer_changed = Signal(int)
    pixels_edited = Signal(int, object, tuple)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._slice_result: SliceResult | None = None
        self._edited_cache: dict[int, NDArray[np.uint8]] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top toolbar
        toolbar = QFrame(self)
        toolbar.setObjectName("Layer2DToolbar")
        toolbar.setFixedHeight(38)
        toolbar.setStyleSheet(
            f"#Layer2DToolbar {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-bottom: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(8, 4, 8, 4)
        tb_layout.setSpacing(8)

        self.tool_selector = SegmentedControl(
            [
                (EditTool.VIEW.value, tr_ru("layer.tool.view"), "select"),
                (EditTool.BRUSH.value, tr_ru("layer.tool.brush"), "brush"),
                (EditTool.ERASER.value, tr_ru("layer.tool.eraser"), "eraser"),
                (EditTool.RECT.value, tr_ru("layer.tool.rect"), "rect_tool"),
            ],
            parent=toolbar,
        )
        self.tool_selector.setMaximumWidth(330)
        tb_layout.addWidget(self.tool_selector)

        # Настройки кисти — отдельной строкой и только пока ею рисуют: в одной строке со всем
        # остальным они не помещались, и окно само становилось шире
        self._brush_row = QWidget(self)
        self._brush_row.setProperty("surface", "panel")
        self._brush_row.setFixedHeight(34)
        brush_layout = QHBoxLayout(self._brush_row)
        brush_layout.setContentsMargins(8, 2, 8, 2)
        brush_layout.setSpacing(16)

        self.brush_size_spin = SliderSpin(
            minimum=1,
            maximum=64,
            value=8,
            step=1,
            decimals=0,
            suffix=" px",
            label=tr_ru("layer.brush_size"),
            parent=self._brush_row,
        )
        self.brush_size_spin.setFixedWidth(230)
        brush_layout.addWidget(self.brush_size_spin)

        self.grey_spin = SliderSpin(
            minimum=0,
            maximum=255,
            value=255,
            step=1,
            decimals=0,
            label=tr_ru("layer.grey_value"),
            parent=self._brush_row,
        )
        self.grey_spin.setFixedWidth(230)
        brush_layout.addWidget(self.grey_spin)
        brush_layout.addStretch(1)

        # Overlay toggles
        self.islands_btn = QToolButton(toolbar)
        self.islands_btn.setCheckable(True)
        self.islands_btn.setChecked(True)
        self.islands_btn.setIcon(load_icon("islands", size=16))
        self.islands_btn.setToolTip(tr_ru("layer.show_islands"))

        self.suction_btn = QToolButton(toolbar)
        self.suction_btn.setCheckable(True)
        self.suction_btn.setChecked(True)
        self.suction_btn.setIcon(load_icon("suction", size=16))
        self.suction_btn.setToolTip(tr_ru("layer.show_suction"))

        tb_layout.addWidget(self.islands_btn)
        tb_layout.addWidget(self.suction_btn)

        # Undo / Redo
        self.undo_btn = QToolButton(toolbar)
        self.undo_btn.setIcon(load_icon("undo", size=16))
        self.undo_btn.setToolTip(tr_ru("action.undo"))
        self.undo_btn.setEnabled(False)

        self.redo_btn = QToolButton(toolbar)
        self.redo_btn.setIcon(load_icon("redo", size=16))
        self.redo_btn.setToolTip(tr_ru("action.redo"))
        self.redo_btn.setEnabled(False)

        tb_layout.addWidget(self.undo_btn)
        tb_layout.addWidget(self.redo_btn)
        tb_layout.addStretch(1)

        # Zoom controls
        self.zoom_out_btn = QToolButton(toolbar)
        self.zoom_out_btn.setIcon(load_icon("zoom_out", size=16))
        self.zoom_out_btn.setToolTip(tr_ru("layer.zoom_out"))

        self.zoom_label = QLabel("100%", toolbar)
        self.zoom_label.setFont(mono_font(8.5))
        self.zoom_label.setFixedWidth(48)
        self.zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self.zoom_in_btn = QToolButton(toolbar)
        self.zoom_in_btn.setIcon(load_icon("zoom_in", size=16))
        self.zoom_in_btn.setToolTip(tr_ru("layer.zoom_in"))

        self.zoom_fit_btn = QToolButton(toolbar)
        self.zoom_fit_btn.setIcon(load_icon("zoom_fit", size=16))
        self.zoom_fit_btn.setToolTip(tr_ru("layer.zoom_fit"))

        tb_layout.addWidget(self.zoom_out_btn)
        tb_layout.addWidget(self.zoom_label)
        tb_layout.addWidget(self.zoom_in_btn)
        tb_layout.addWidget(self.zoom_fit_btn)

        # Center row: Canvas + Scrubber
        center_row = QHBoxLayout()
        center_row.setContentsMargins(0, 0, 0, 0)
        center_row.setSpacing(0)

        self.canvas = Layer2DCanvas(self)
        self.scrubber = LayerScrubber(self)
        center_row.addWidget(self.canvas, 1)
        center_row.addWidget(self.scrubber, 0)

        # Bottom readout bar
        footer = QFrame(self)
        footer.setObjectName("Layer2DFooter")
        footer.setFixedHeight(24)
        footer.setStyleSheet(
            f"#Layer2DFooter {{"
            f" background-color: {TOKENS['bg.panel']};"
            f" border-top: 1px solid {TOKENS['border.subtle']};"
            f"}}"
        )
        ft_layout = QHBoxLayout(footer)
        ft_layout.setContentsMargins(8, 0, 8, 0)
        ft_layout.setSpacing(12)

        self._coord_label = QLabel("X: —  Y: —  Val: —", footer)
        self._coord_label.setFont(mono_font(8.0))
        self._coord_label.setProperty("muted", True)

        self._lit_label = QLabel(f"{tr_ru('layer.lit_px')}: 0 px", footer)
        self._lit_label.setFont(mono_font(8.0))
        self._lit_label.setProperty("muted", True)

        ft_layout.addWidget(self._coord_label)
        ft_layout.addStretch(1)
        ft_layout.addWidget(self._lit_label)

        root.addWidget(toolbar)
        root.addWidget(self._brush_row)
        root.addLayout(center_row, 1)
        root.addWidget(footer)

        # Wire signals
        self.tool_selector.current_changed.connect(self.canvas.set_tool)
        self.tool_selector.current_changed.connect(self._show_brush_row)
        self._show_brush_row(self.tool_selector.current_key())
        self.brush_size_spin.value_changed.connect(lambda v: self.canvas.set_brush_size(int(round(v))))
        self.grey_spin.value_changed.connect(lambda v: self.canvas.set_grey_value(int(round(v))))
        self.islands_btn.toggled.connect(self.canvas.set_show_islands)
        self.suction_btn.toggled.connect(self.canvas.set_show_suction)
        self.undo_btn.clicked.connect(self.canvas.undo)
        self.redo_btn.clicked.connect(self.canvas.redo)
        self.zoom_in_btn.clicked.connect(self.canvas.zoom_in)
        self.zoom_out_btn.clicked.connect(self.canvas.zoom_out)
        self.zoom_fit_btn.clicked.connect(self.canvas.fit_to_view)

        self.canvas.zoom_changed.connect(lambda z: self.zoom_label.setText(f"{int(round(z * 100))}%"))
        self.canvas.history_changed.connect(self._on_history_changed)
        self.canvas.cursor_moved.connect(self._on_cursor_moved)
        self.canvas.pixels_edited.connect(self._on_pixels_edited)
        self.scrubber.layer_changed.connect(self._on_layer_changed)

    def _show_brush_row(self, tool: str) -> None:
        self.brush_size_spin.setVisible(tool in (EditTool.BRUSH.value, EditTool.ERASER.value))
        self.grey_spin.setVisible(tool in (EditTool.BRUSH.value, EditTool.RECT.value))
        self._brush_row.setVisible(tool != EditTool.VIEW.value)

    def set_slice_result(self, result: SliceResult | None) -> None:
        """Bind a complete `SliceResult` to the scrubber and 2D canvas."""
        self._slice_result = result
        self._edited_cache.clear()
        if result is None or not result.layers:
            self.scrubber.set_layer_count(0)
            self.scrubber.set_island_layers(())
            self.scrubber.set_suction_layers(())
            self.canvas.set_layer_image(0, None)
            self._lit_label.setText(f"{tr_ru('layer.lit_px')}: 0 px")
            return

        z_heights = result.z_heights_mm or [ly.z_mm for ly in result.layers]
        self.scrubber.set_layer_count(
            len(result.layers),
            layer_height_mm=result.layer_height_mm,
            z_heights_mm=z_heights,
        )
        self.scrubber.set_islands(result.islands)
        self.scrubber.set_suction_cups(result.suction_cups)
        self.scrubber.set_layer(0, emit=False)
        self._display_layer(0, reset_view=True)

    def jump_to_layer(self, layer_idx: int) -> None:
        self.scrubber.set_layer(layer_idx, emit=True)

    def _display_layer(self, layer_idx: int, reset_view: bool = False) -> None:
        res = self._slice_result
        if res is None or not (0 <= layer_idx < len(res.layers)):
            return
        layer = res.layers[layer_idx]
        if layer_idx in self._edited_cache:
            self.canvas.set_layer_image(
                layer_idx=layer_idx,
                image_u8=self._edited_cache[layer_idx],
                pixel_mm=res.pixel_mm,
                z_mm=layer.z_mm,
                islands=res.islands,
                suction_cups=res.suction_cups,
                reset_view=reset_view,
            )
        else:
            self.canvas.set_encoded_layer(
                layer=layer,
                res_xy=res.res_xy,
                pixel_mm=res.pixel_mm,
                islands=res.islands,
                suction_cups=res.suction_cups,
                reset_view=reset_view,
            )
        self._lit_label.setText(f"{tr_ru('layer.lit_px')}: {self.canvas.lit_pixel_count():,} px")

    def _on_layer_changed(self, layer_idx: int) -> None:
        self._display_layer(layer_idx, reset_view=False)
        self.layer_changed.emit(layer_idx)

    def _on_history_changed(self, can_undo: bool, can_redo: bool) -> None:
        self.undo_btn.setEnabled(can_undo)
        self.redo_btn.setEnabled(can_redo)

    def _on_cursor_moved(self, px_x: int, px_y: int, val: int) -> None:
        self._coord_label.setText(f"X: {px_x}  Y: {px_y}  Val: {val}")

    def _on_pixels_edited(
        self,
        layer_idx: int,
        image_u8: NDArray[np.uint8],
        bbox: tuple[int, int, int, int],
    ) -> None:
        self._edited_cache[layer_idx] = image_u8.copy()
        if self._slice_result is not None and 0 <= layer_idx < len(self._slice_result.layers):
            old = self._slice_result.layers[layer_idx]
            self._slice_result.layers[layer_idx] = encode_layer_image(
                image_u8,
                layer_index=layer_idx,
                z_mm=old.z_mm,
                layer_height_mm=old.layer_height_mm,
                exposure_s=old.exposure_s,
                compress_level=1,
            )
        self._lit_label.setText(f"{tr_ru('layer.lit_px')}: {self.canvas.lit_pixel_count():,} px")
        self.pixels_edited.emit(layer_idx, image_u8, bbox)


__all__ = [
    "EditTool",
    "Layer2DCanvas",
    "LayerPreviewPanel",
    "LayerScrubber",
    "LayerTrackSlider",
    "decode_encoded_layer",
    "encode_layer_image",
]
