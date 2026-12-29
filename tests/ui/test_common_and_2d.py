"""Standalone headless Qt6 tests for slicer UI design system, icons, widgets, and 2D editor.

Run with:
    python tests/ui/test_common_and_2d.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QImage, QMouseEvent
from PySide6.QtWidgets import QApplication, QLabel, QWidget

from slicer.engine.contracts import SliceResult
from slicer.model.contracts import IslandHit, SuctionCupHit
from slicer.ui.common.i18n import get_language, set_language, tr_ru
from slicer.ui.common.icons import clear_icon_cache, has_icon, icon, pixmap
from slicer.ui.common.theme import TOKENS, apply_theme, build_stylesheet
from slicer.ui.common.widgets import (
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
from slicer.ui.panels.layer_preview import (
    EditTool,
    Layer2DCanvas,
    LayerPreviewPanel,
    LayerScrubber,
    decode_encoded_layer,
    encode_layer_image,
)

REQUIRED_ICONS: tuple[str, ...] = (
    "open",
    "history",
    "camera",
    "save",
    "save_project",
    "undo",
    "redo",
    "settings",
    "slice",
    "export",
    "lan_send",
    "plate_add",
    "select",
    "move",
    "rotate",
    "scale",
    "mirror",
    "lay_flat",
    "drop_bed",
    "center",
    "reset",
    "copy",
    "delete",
    "arrange",
    "auto_orient",
    "hollow",
    "infill",
    "hole",
    "cut",
    "split",
    "merge",
    "boolean",
    "text",
    "measure",
    "repair",
    "auto_repair",
    "remesh",
    "fill_holes",
    "flip_normals",
    "support_magic",
    "support_auto",
    "support_manual",
    "support_edit",
    "support_batch",
    "support_mirror",
    "support_raft",
    "support_brace",
    "support_tree",
    "support_profiles",
    "overhang",
    "suction",
    "collision",
    "islands",
    "view_solid",
    "view_xray",
    "view_cavity",
    "view_wire",
    "eye",
    "eye_off",
    "lock",
    "unlock",
    "ortho",
    "home",
    "fit",
    "play",
    "pause",
    "brush",
    "eraser",
    "rect_tool",
    "zoom_in",
    "zoom_out",
    "zoom_fit",
    "calibrator",
)


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test_common_and_2d"])
    assert isinstance(app, QApplication)
    return app


def test_theme_tokens_and_stylesheet() -> None:
    app = _get_app()
    expected_tokens = {
        "bg.window": "#16181D",
        "bg.panel": "#1E2128",
        "bg.card": "#262A33",
        "bg.input": "#191C22",
        "bg.hover": "#2E3340",
        "bg.active": "#343B4A",
        "border.subtle": "#2D323E",
        "border.focus": "#00B4D8",
        "accent.primary": "#00B4D8",
        "accent.hover": "#22C8E8",
        "accent.secondary": "#2D7FF9",
        "text.primary": "#E6E9EF",
        "text.muted": "#8C95A6",
        "status.ok": "#2ECC71",
        "status.warn": "#F59E0B",
        "status.danger": "#EF4444",
        "viewport.bg_top": "#1C2029",
        "viewport.bg_bot": "#12141A",
        "viewport.bed": "#232834",
        "viewport.grid": "#323949",
        "mesh.default": "#5B8DBE",
        "mesh.selected": "#22C8E8",
        "mesh.overhang": "#EF4444",
        "mesh.cavity": "#A855F7",
        "mesh.island": "#FF2E63",
    }
    for key, val in expected_tokens.items():
        assert TOKENS[key] == val, f"Token mismatch for {key}: {TOKENS.get(key)} != {val}"

    qss = build_stylesheet()
    for selector in (
        "QMainWindow",
        "QMenuBar",
        "QMenu",
        "QTabWidget",
        "QToolButton",
        "QPushButton",
        'QPushButton[accent="true"]',
        'QPushButton[danger="true"]',
        "QSplitter",
        "QTreeWidget",
        "QSpinBox",
        "QDoubleSpinBox",
        "QComboBox",
        "QSlider",
        "QProgressBar",
        "QScrollArea",
        "QDialog",
        "QStatusBar",
        "QToolTip",
    ):
        assert selector in qss, f"Missing QSS selector: {selector}"

    apply_theme(app)
    assert app.styleSheet() == qss


def test_all_svg_icons_render_non_null() -> None:
    _get_app()
    clear_icon_cache()

    for name in REQUIRED_ICONS:
        assert has_icon(name), f"Required icon missing from registry: {name}"
        qicon = icon(name, size=20)
        assert not qicon.isNull(), f"QIcon is null for {name}"
        pm = qicon.pixmap(20, 20)
        assert not pm.isNull(), f"QPixmap is null for {name}"
        assert pm.width() >= 20 and pm.height() >= 20

        # Ensure SVG actually drew visible non-transparent pixels
        img = pm.toImage()
        has_ink = False
        for y in range(0, img.height(), 2):
            for x in range(0, img.width(), 2):
                if img.pixelColor(x, y).alpha() > 0:
                    has_ink = True
                    break
            if has_ink:
                break
        assert has_ink, f"Rendered icon {name!r} has zero visible pixels"

    # Unknown icon still renders fallback non-null pixmap
    fb = pixmap("nonexistent_tool_xyz", size=20)
    assert not fb.isNull()


def test_i18n_ru_and_en_switching() -> None:
    set_language("ru")
    assert get_language() == "ru"
    assert tr_ru("stage.models") == "Модели"
    assert tr_ru("stage.export") == "Экспорт"
    assert tr_ru("missing.key", "Запасной") == "Запасной"
    assert tr_ru("plate.default", n=3) == "Стол 3"

    set_language("en")
    assert get_language() == "en"
    assert tr_ru("stage.models") == "Models"
    assert tr_ru("plate.default", n=3) == "Plate 3"

    set_language("ru")


def test_custom_widgets_instantiate_and_behave() -> None:
    _get_app()
    host = QWidget()
    host.resize(800, 500)

    # CollapsibleSection
    sec = CollapsibleSection("Настройки", expanded=True, badge="PRO", badge_tone="accent", parent=host)
    sec.add_widget(QLabel("Тест"))
    toggled_states: list[bool] = []
    sec.toggled.connect(toggled_states.append)
    sec.toggle()
    assert not sec.is_expanded()
    assert toggled_states == [False]
    sec.set_expanded(True)
    assert sec.is_expanded()

    # SegmentedControl
    seg = SegmentedControl(
        [("solid", "Сплошной"), ("xray", "Рентген"), ("cavity", "Полости"), ("wire", "Сетка")],
        parent=host,
    )
    seg_events: list[str] = []
    seg.current_changed.connect(seg_events.append)
    assert seg.current_key() == "solid"
    seg.set_current_key("cavity")
    assert seg.current_key() == "cavity"
    assert seg_events == ["cavity"]

    # SliderSpin (float + int)
    ss_f = SliderSpin(0.0, 10.0, value=2.5, step=0.1, decimals=2, suffix=" mm", label="Толщина", parent=host)
    ss_vals: list[float] = []
    ss_f.value_changed.connect(ss_vals.append)
    ss_f.set_value(4.2)
    assert abs(ss_f.value() - 4.2) < 1e-6
    assert ss_vals and abs(ss_vals[-1] - 4.2) < 1e-6

    ss_i = SliderSpin(1, 64, value=8, step=1, decimals=0, suffix=" px", parent=host)
    ss_i.set_value(24)
    assert ss_i.value() == 24.0

    # LabeledRow & KVRow
    lr = LabeledRow("Слой", ss_f, tooltip="Высота слоя", parent=host)
    assert lr.label.text() == "Слой"
    kv = KVRow("Объём", "12.4 мл", tone="ok", parent=host)
    kv.set_value("15.0 мл", tone="warn")
    assert kv.value_label.text() == "15.0 мл"

    # RibbonButton & RailButton
    rb = RibbonButton("hollow", "Полость", checkable=True, parent=host)
    assert RibbonButton("calibrator", "R&D", parent=host).text() == "R&&D"  # одиночный & Qt не показывает
    rb.setChecked(True)
    assert rb.isChecked()
    assert not rb.grab().isNull()

    rail = RailButton("move", "Переместить", shortcut_badge="W", checkable=True, parent=host)
    assert rail.width() == 40 and rail.height() == 40
    rail.setChecked(True)
    assert not rail.grab().isNull()

    # ProcessBar
    pbar = ProcessBar(parent=host)
    assert pbar.stage_keys() == ("models", "prepare", "supports", "analyze", "slice", "project", "export")
    clicked_stages: list[str] = []
    pbar.stage_clicked.connect(clicked_stages.append)
    pbar.set_active("supports", mark_previous_done=True)
    assert pbar.stage_state("models") == "done"
    assert pbar.stage_state("prepare") == "done"
    assert pbar.stage_state("supports") == "active"
    pbar.set_stage_state("analyze", "warning")
    assert pbar.stage_state("analyze") == "warning"
    pbar._buttons["slice"].click()
    assert clicked_stages == ["slice"]

    # ToastBanner
    host.show()
    toast = ToastBanner(parent=host)
    toast.show_toast("Нарезка завершена", tone="ok", duration_ms=5000)
    assert toast.isVisible()
    assert toast.message() == "Нарезка завершена"
    toast.dismiss()
    assert not toast.isVisible()
    host.close()


def test_layer_scrubber_and_2d_canvas_zoom_pan_brush_undo() -> None:
    _get_app()

    # 1. LayerScrubber
    scrubber = LayerScrubber()
    scrubber.resize(80, 360)
    scrubber.set_layer_count(50, layer_height_mm=0.05)
    scrubber.set_island_layers([5, 12, 33])
    scrubber.set_suction_layers([10, 11, 12])

    seen_layers: list[int] = []
    scrubber.layer_changed.connect(seen_layers.append)
    scrubber.set_layer(10)
    assert scrubber.current_layer() == 10
    assert abs(scrubber.current_z_mm() - 0.55) < 1e-6
    scrubber.next_layer()
    assert scrubber.current_layer() == 11
    scrubber.prev_layer()
    assert scrubber.current_layer() == 10
    assert seen_layers == [10, 11, 10]
    assert not scrubber.grab().isNull()

    # Play / Pause animation toggle
    scrubber.play()
    assert scrubber.is_playing()
    scrubber.pause()
    assert not scrubber.is_playing()

    # 2. Layer2DCanvas zoom-to-cursor, pan, overlays, pixel grid, brush/eraser/rect + undo/redo
    canvas = Layer2DCanvas()
    canvas.resize(400, 400)

    img = np.zeros((100, 120), dtype=np.uint8)
    img[20:80, 30:90] = 200
    islands = [
        IslandHit(
            layer_index=3,
            z_mm=0.20,
            centroid_xy_mm=(2.0, 2.0),
            area_mm2=0.12,
            pixel_count=9,
            bbox_px=(10, 10, 13, 13),
            id="isl-1",
        )
    ]
    suction = [
        SuctionCupHit(
            z_start_mm=0.10,
            z_end_mm=0.40,
            layer_start=1,
            layer_end=6,
            centroid_xyz_mm=(3.0, 2.5, 0.2),
            max_area_mm2=4.0,
            volume_ml=0.1,
            id="suc-1",
        )
    ]
    canvas.set_layer_image(3, img, pixel_mm=(0.05, 0.05), z_mm=0.20, islands=islands, suction_cups=suction)

    # Zoom-to-cursor must keep image point under anchor invariant
    anchor = QPointF(175.0, 210.0)
    before_img_pt = canvas.widget_to_image(anchor)
    canvas.zoom_at(anchor, 2.5)
    after_img_pt = canvas.widget_to_image(anchor)
    assert abs(before_img_pt.x() - after_img_pt.x()) < 1e-5
    assert abs(before_img_pt.y() - after_img_pt.y()) < 1e-5

    # Pan test
    pan_before = canvas.pan()
    canvas.pan_by(18.0, -12.0)
    pan_after = canvas.pan()
    assert abs(pan_after.x() - (pan_before.x() + 18.0)) < 1e-6
    assert abs(pan_after.y() - (pan_before.y() - 12.0)) < 1e-6

    # Render at >= 8x zoom (pixel grid + island rings + suction cup)
    canvas.set_zoom(10.0)
    assert not canvas.grab().isNull()

    # Brush paint via mouse events
    edited_events: list[tuple[int, tuple[int, int, int, int]]] = []
    canvas.pixels_edited.connect(lambda idx, _arr, bbox: edited_events.append((idx, bbox)))

    canvas.fit_to_view()
    canvas.set_tool(EditTool.BRUSH)
    canvas.set_brush_size(6)
    canvas.set_grey_value(255)
    assert canvas.image() is not None
    assert int(canvas.image()[5, 5]) == 0

    w_pt1 = canvas.image_to_widget(QPointF(5.0, 5.0))
    w_pt2 = canvas.image_to_widget(QPointF(15.0, 5.0))
    ev_press = QMouseEvent(
        QEvent.Type.MouseButtonPress, w_pt1, w_pt1,
        Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    ev_move = QMouseEvent(
        QEvent.Type.MouseMove, w_pt2, w_pt2,
        Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
    )
    ev_rel = QMouseEvent(
        QEvent.Type.MouseButtonRelease, w_pt2, w_pt2,
        Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
    )
    canvas.mousePressEvent(ev_press)
    canvas.mouseMoveEvent(ev_move)
    canvas.mouseReleaseEvent(ev_rel)

    assert int(canvas.image()[5, 5]) == 255
    assert int(canvas.image()[5, 10]) == 255
    assert int(canvas.image()[5, 15]) == 255
    assert canvas.can_undo()
    assert len(edited_events) == 1
    assert edited_events[0][0] == 3

    # Eraser via mouse events on previously lit block
    canvas.set_tool(EditTool.ERASER)
    canvas.set_brush_size(8)
    assert int(canvas.image()[50, 50]) == 200
    ew_pt = canvas.image_to_widget(QPointF(50.0, 50.0))
    canvas.mousePressEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonPress, ew_pt, ew_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    canvas.mouseReleaseEvent(
        QMouseEvent(
            QEvent.Type.MouseButtonRelease, ew_pt, ew_pt,
            Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        )
    )
    assert int(canvas.image()[50, 50]) == 0

    # Undo eraser -> restored to 200; Undo brush -> restored to 0
    assert canvas.undo()
    assert int(canvas.image()[50, 50]) == 200
    assert canvas.undo()
    assert int(canvas.image()[5, 5]) == 0
    assert np.array_equal(canvas.image(), img)

    # Redo brush -> back to 255
    assert canvas.can_redo()
    assert canvas.redo()
    assert int(canvas.image()[5, 10]) == 255

    # Rect tool
    canvas.paint_rect(2, 80, 12, 90, value=180)
    assert int(canvas.image()[85, 7]) == 180
    assert canvas.undo()
    assert int(canvas.image()[85, 7]) == 0

    # 3. EncodedLayer roundtrip & LayerPreviewPanel end-to-end
    enc0 = encode_layer_image(img, layer_index=0, z_mm=0.05)
    dec0 = decode_encoded_layer(enc0, (120, 100))
    assert np.array_equal(dec0, img)

    result = SliceResult(
        layers=[enc0, encode_layer_image(img, layer_index=1, z_mm=0.10)],
        res_xy=(120, 100),
        pixel_mm=(0.05, 0.05),
        crop=(30, 20, 60, 60),
        layer_height_mm=0.05,
        z_heights_mm=[0.05, 0.10],
        islands=islands,
        suction_cups=suction,
    )
    panel = LayerPreviewPanel()
    panel.resize(700, 460)
    panel.set_slice_result(result)
    assert panel.scrubber.layer_count() == 2
    assert panel.canvas.lit_pixel_count() == 60 * 60
    panel.canvas.paint_circle(10.0, 10.0, diameter_px=4, value=255)
    assert panel.canvas.lit_pixel_count() > 60 * 60
    assert not panel.grab().isNull()


def test_suction_mark_stands_on_its_place() -> None:
    """Присоска рисуется там, где она на столе: X и Y отсчитаны от его середины, Y смотрит вверх."""
    _get_app()
    canvas = Layer2DCanvas()
    canvas.resize(400, 400)
    cup = SuctionCupHit(
        z_start_mm=0.0, z_end_mm=1.0, layer_start=0, layer_end=9, centroid_xyz_mm=(1.5, 1.0, 0.2),
        max_area_mm2=0.5, volume_ml=0.1, id="c",
    )

    def shot(cups: list) -> np.ndarray:
        canvas.set_layer_image(3, np.zeros((100, 120), np.uint8), pixel_mm=(0.05, 0.05), suction_cups=cups)
        im = canvas.grab().toImage().convertToFormat(QImage.Format.Format_RGB32)
        return np.frombuffer(im.constBits(), np.uint8).reshape(im.height(), im.bytesPerLine() // 4, 4).copy()

    ys, xs = np.nonzero((shot([cup]) != shot([])).any(axis=2))
    dpr = canvas.devicePixelRatioF()
    want = canvas.image_to_widget(QPointF(60 + 30, 50 - 20))
    assert abs((xs.min() + xs.max()) / 2 / dpr - want.x()) < 2 and abs((ys.min() + ys.max()) / 2 / dpr - want.y()) < 2


def test_preview_decodes_real_slicer_layers() -> None:
    """Слой в формате нарезки (`rle_u8_zlib`) должен быть виден, а не чёрным."""
    from slicer.engine.raster_ops import encode_layer_rle
    from slicer.model.contracts import EncodedLayer

    patch = np.zeros((300, 700), dtype=np.uint8)
    patch[10:290, 20:680] = 255
    patch[100:200, 300:400] = 0
    patch[10, 20:680] = 90
    data, (x, y, w, h), _lit = encode_layer_rle(patch)
    assert (x, y, w, h) == (20, 10, 660, 280)  # пустые края не хранятся
    layer = EncodedLayer(
        layer_index=0, z_mm=0.025, crop=(50 + x, 40 + y, w, h), data_zlib=data,
        lit_px=int(np.count_nonzero(patch)), encoding="rle_u8_zlib", layer_height_mm=0.05,
    )
    img = decode_encoded_layer(layer, (1000, 500))
    assert np.array_equal(img[40:340, 50:750], patch)
    assert np.count_nonzero(img) == np.count_nonzero(patch)


def test_icons_not_cropped_on_hidpi() -> None:
    """Значок с dpr=2 — тот же рисунок, что с dpr=1, только вдвое подробнее (не обрезан)."""
    from PySide6.QtGui import QImage

    from slicer.ui.common.icons import available_icons

    def ink(pm) -> tuple[int, int, int, int]:
        im = pm.toImage().convertToFormat(QImage.Format.Format_Alpha8)
        a = np.frombuffer(im.constBits(), np.uint8).reshape(im.height(), im.bytesPerLine())[:, : im.width()]
        ys, xs = np.nonzero(a > 60)
        return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1

    for name in available_icons():
        one, two = ink(pixmap(name, "#ffffff", 48, dpr=1)), ink(pixmap(name, "#ffffff", 48, dpr=2))
        assert all(abs(b - 2 * a) <= 4 for a, b in zip(one, two)), (name, one, two)


def test_transform_panel_fits_narrow_dock() -> None:
    """Поля X/Y/Z помещаются в самую узкую правую панель (280 px) без прокрутки вбок.

    Отдельный процесс с настоящим экраном: в `offscreen` нет Segoe UI, и буквы вдвое шире.
    """
    import subprocess
    import sys

    if sys.platform != "win32":
        return
    code = (
        "from PySide6.QtCore import Qt\n"
        "from PySide6.QtWidgets import QApplication\n"
        "from slicer.ui.common.theme import apply_theme\n"
        "from slicer.ui.panels.transform_panel import TransformPanel\n"
        "app = QApplication([]); apply_theme(app); p = TransformPanel()\n"
        "p.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen); p.show(); app.processEvents()\n"
        "print('WIDTH', p.minimumSizeHint().width())\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120,
        env={**os.environ, "QT_QPA_PLATFORM": "windows"},
    )
    assert "WIDTH" in res.stdout, res.stderr
    width = int(res.stdout.split("WIDTH")[1])
    assert width <= 280 - 12, width



def test_window_details_on_real_screen() -> None:
    """Фон окон — из темы, а не чёрный; подписи ленты и вкладки не обрезаны; «+» стоит сразу за вкладкой стола."""
    import subprocess
    import sys

    if sys.platform != "win32":
        return
    code = (
        "from PySide6.QtCore import Qt\n"
        "from PySide6.QtGui import QColor\n"
        "from PySide6.QtWidgets import QApplication, QDialog, QMessageBox\n"
        "from slicer.ui.common.theme import TOKENS, apply_theme\n"
        "from slicer.ui.shell.main_window import MainWindow\n"
        "app = QApplication([]); apply_theme(app)\n"
        "for d in (QDialog(), QMessageBox()):\n"
        "    d.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen); d.resize(200, 120); d.show(); app.processEvents()\n"
        "    c = d.grab().toImage().pixelColor(3, 3); print('BG', c.name() == QColor(TOKENS['bg.window']).name() and c.alpha() == 255)\n"
        "w = MainWindow(); w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen); w.resize(1440, 900); w.show(); app.processEvents()\n"
        "print('RIBBON', min(b.height() - b.sizeHint().height() for b in w._ribbon_buttons.values()))\n"
        "w.set_workspace('slice'); w.set_slice_view_mode('split')\n"
        "widths = []\n"
        "for tool in ('view', 'brush', 'eraser', 'rect'):\n"
        "    w.layer_preview.tool_selector.set_current_key(tool); app.processEvents(); widths.append(w.minimumSizeHint().width())\n"
        "print('SPLIT', max(widths))\n"
        "t = w.plate_bar.tab_bar; print('PLUS', w.plate_bar.add_btn.x() - (t.x() + t.tabRect(t.count() - 1).right()))\n"
        "b = w.workspace_tabs; free = []\n"
        "for mode in ('prepare', 'repair', 'support', 'analyze', 'slice'):\n"
        "    w.set_workspace(mode); app.processEvents(); free.append(b.width() - 1 - b.tabRect(b.count() - 1).right())\n"
        "print('TABS', min(free))\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120,
        env={**os.environ, "QT_QPA_PLATFORM": "windows"},
    )
    got = [line.split() for line in res.stdout.splitlines() if line.split() and line.split()[0] in ("BG", "RIBBON", "SPLIT", "PLUS", "TABS")]
    assert len(got) == 6, res.stderr
    assert [g[1] for g in got[:2]] == ["True", "True"], got
    assert int(got[2][1]) >= 0 and int(got[4][1]) <= 12, got
    assert int(got[3][1]) <= 1366, got  # окно не раздувается шире экрана ноутбука
    assert int(got[5][1]) >= 0, got  # все пять вкладок видны целиком, какую ни открой


def test_tool_panels_fit_right_dock() -> None:
    """Каждый из 24 инструментов помещается в правую панель (314 px) без прокрутки вбок."""
    import subprocess
    import sys

    if sys.platform != "win32":
        return
    code = (
        "import os, sys\n"
        "from PySide6.QtCore import Qt\n"
        "from PySide6.QtWidgets import QApplication\n"
        "from slicer.ui.common.theme import apply_theme\n"
        "from slicer.ui.shell.main_window import MainWindow\n"
        "app = QApplication([]); apply_theme(app); w = MainWindow()\n"
        "w.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen); w.show(); app.processEvents()\n"
        "from slicer.ui.tools.registry import CANONICAL_TOOL_IDS as ids\n"
        "for t in ids:\n"
        "    assert w.activate_tool(t) is not None, t\n"
        "    app.processEvents(); print('TOOL', t, w.tool_host.minimumSizeHint().width())\n"
        "sys.stdout.flush(); os._exit(0)\n"
    )
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=120,
        env={**os.environ, "QT_QPA_PLATFORM": "windows"},
    )
    widths = {ln.split()[1]: int(ln.split()[2]) for ln in res.stdout.splitlines() if ln.startswith("TOOL")}
    assert len(widths) == 24, res.stderr
    assert max(widths.values()) <= 314, {k: v for k, v in widths.items() if v > 314}


if __name__ == "__main__":
    test_theme_tokens_and_stylesheet()
    test_all_svg_icons_render_non_null()
    test_i18n_ru_and_en_switching()
    test_custom_widgets_instantiate_and_behave()
    test_layer_scrubber_and_2d_canvas_zoom_pan_brush_undo()
    test_suction_mark_stands_on_its_place()
    test_preview_decodes_real_slicer_layers()
    test_icons_not_cropped_on_hidpi()
    test_transform_panel_fits_narrow_dock()
    test_window_details_on_real_screen()
    test_tool_panels_fit_right_dock()
    print("ALL UI COMMON + 2D LAYER PREVIEW TESTS PASSED")
