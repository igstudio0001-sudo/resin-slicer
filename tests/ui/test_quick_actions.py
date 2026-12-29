"""Быстрые действия: повороты кнопками, размер по столу, копировать-вставить, имя, правая кнопка, камера."""
from __future__ import annotations

import copy
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QInputDialog

from slicer.engine.support_builder import add_manual_support
from slicer.model.contracts import ModifierKind, ModifierSpec, PrinterProfile, Transform
from slicer.model.profiles import ProfileStore
from slicer.ui.common.theme import apply_theme
from slicer.ui.shell.main_window import MainWindow
from slicer.ui.viewport.interface import CameraPreset, PickKind, PickResult

BED = (120.0, 75.0, 100.0)


def fresh(win: MainWindow, *sizes) -> list:
    """Чистый стол и по коробке на каждый размер (нижняя грань на столе, в разных местах)."""
    while len(win.project.plates) > 1:
        win.project.remove_plate(win.project.plates[-1].plate_id)
    plate = win.project.active_plate()
    plate.remove_nodes([n.node_id for n in plate.nodes])
    win.undo_stack.clear()
    win.project.signals.scene_changed.emit(plate.plate_id)
    return [win.add_mesh_to_active_plate(trimesh.creation.box(s), f"M{i}") for i, s in enumerate(sizes)]


def pick(win: MainWindow, *nodes) -> None:
    ids = win.project.active_plate().select([n.node_id for n in nodes], replace=True)
    win.project.signals.selection_changed.emit(ids)


def mouse(win: MainWindow, *path, button=Qt.MouseButton.LeftButton, release: bool = True) -> None:
    """Нажать кнопку в первой точке, провести мышь через остальные и отпустить."""
    vp, none = win.viewport, Qt.MouseButton.NoButton

    def send(handler, kind, at, btn, held) -> None:
        p = QPointF(*at)
        handler(QMouseEvent(kind, p, vp.mapToGlobal(p), btn, held, Qt.KeyboardModifier.NoModifier))
        QApplication.processEvents()

    send(vp.mousePressEvent, QEvent.Type.MouseButtonPress, path[0], button, button)
    for at in path[1:]:
        send(vp.mouseMoveEvent, QEvent.Type.MouseMove, at, none, button)
    if release:
        send(vp.mouseReleaseEvent, QEvent.Type.MouseButtonRelease, path[-1], button, none)


def with_support(win: MainWindow, node, lift: float = 6.0) -> None:
    tf = copy.deepcopy(node.transform)
    tf.lift_mm = lift
    node.set_transform(tf)
    m = node.placed_mesh()
    c = m.bounds.mean(axis=0)
    node.supports = add_manual_support(
        m.vertices, m.faces, (c[0], c[1], lift), (0, 0, -1), win.project.support_profile, node.supports
    )
    node.mark_supports_fresh()


def tip_xy(node) -> np.ndarray:
    """Где верхний узел опоры относительно середины модели."""
    top = max(node.supports.nodes, key=lambda n: n.pos[2])
    lo, hi = node.bbox()
    return np.array(top.pos[:2]) - (lo[:2] + hi[:2]) / 2


def test_rotate_buttons(win: MainWindow) -> None:
    (node,) = fresh(win, (20.0, 10.0, 5.0))
    node.set_transform(Transform(pos_xyz=(15.0, -8.0, 0.0), rot_deg_xyz=(10.0, 20.0, 30.0), lift_mm=4.0))
    pick(win, node)
    panel = win.transform_panel
    start = node.world_matrix_f64().copy()
    steps = 0
    for axis in range(3):
        panel.turn_axis_btns[axis].click()
        for deg in (90, -45, 45, -90, 90):
            old = node.world_matrix_f64()[:3, :3].copy()
            panel.turn_btns[deg].click()
            steps += 1
            want = trimesh.transformations.rotation_matrix(np.radians(deg), np.eye(3)[axis])[:3, :3] @ old
            assert np.allclose(node.world_matrix_f64()[:3, :3], want, atol=1e-5), (axis, deg)
            lo, hi = node.bbox()
            assert np.allclose((lo[:2] + hi[:2]) / 2, (15.0, -8.0)) and abs(lo[2] - 4.0) < 1e-9
    for _ in range(steps):  # каждое нажатие отменяется отдельно
        win.undo_action()
    assert np.allclose(node.world_matrix_f64(), start)
    # Прямые углы остаются ровными, без 89.9999
    node.set_transform(Transform())
    for axis in (0, 1, 2, 0):
        panel.turn_axis_btns[axis].click()
        panel.turn_btns[90].click()
        assert "-0.0" not in str(node.transform.rot_deg_xyz), node.transform.rot_deg_xyz
    assert all(abs(a / 90 - round(a / 90)) < 1e-9 for a in node.transform.rot_deg_xyz), node.transform.rot_deg_xyz
    # Опоры при повороте вокруг вертикали поворачиваются вместе с моделью и остаются годными
    node.set_transform(Transform())
    with_support(win, node)
    panel.turn_axis_btns[2].click()
    before = tip_xy(node)
    panel.turn_btns[90].click()
    assert not node.supports_stale and np.allclose(tip_xy(node), (-before[1], before[0]), atol=1e-6)
    print("[OK] rotate buttons")


def test_fit_to_bed(win: MainWindow) -> None:
    (node,) = fresh(win, (20.0, 16.0, 8.0))
    node.set_transform(Transform(pos_xyz=(30.0, 5.0, 0.0), scale_pct_xyz=(100.0, 50.0, 100.0)))
    pick(win, node)
    panel = win.transform_panel
    panel.fit_btn.click()
    ext, sc = node.extents_xyz(), node.transform.scale_pct_xyz
    assert node.fits_on_bed(win.project.printer) and abs(sc[0] - 2 * sc[1]) < 1e-6 and abs(sc[0] - sc[2]) < 1e-6
    room = [b - e for b, e in zip(BED, ext)]
    assert min(room) < 2.5 and min(room[:2]) > 1.9, (ext, room)  # упёрлась, но не вплотную к краю
    assert np.allclose(node.transform.pos_xyz[:2], (0.0, 0.0))
    win.undo_action()
    assert node.transform.scale_pct_xyz == (100.0, 50.0, 100.0) and node.transform.pos_xyz[0] == 30.0
    # Огромная модель уменьшается; под приподнятой остаётся место для опор
    (big,) = fresh(win, (400.0, 300.0, 900.0))
    big.set_transform(Transform(lift_mm=5.0))
    pick(win, big)
    panel.fit_btn.click()
    assert big.fits_on_bed(win.project.printer) and abs(big.bbox()[0][2] - 5.0) < 1e-9 and big.extents_xyz()[2] > 90
    # Несколько моделей вырастают одинаково и не наезжают друг на друга
    a, b = fresh(win, (10.0, 10.0, 5.0), (10.0, 10.0, 5.0))
    pick(win, a, b)
    panel.fit_btn.click()
    assert a.transform.scale_pct_xyz == b.transform.scale_pct_xyz and a.transform.scale_pct_xyz[0] > 200
    assert win.project.active_plate().all_fit_on_bed(win.project.printer)
    (alo, ahi), (blo, bhi) = a.bbox(), b.bbox()
    assert any(ahi[i] <= blo[i] or bhi[i] <= alo[i] for i in (0, 1))
    print("[OK] fit to bed")


def overlap(a, b) -> bool:
    (alo, ahi), (blo, bhi) = a.bbox(), b.bbox()
    return all(ahi[i] > blo[i] + 1e-9 and bhi[i] > alo[i] + 1e-9 for i in (0, 1))


def key(win: MainWindow, k, mods=Qt.KeyboardModifier.ControlModifier) -> bool:
    return win.actions.handle_key_event(QKeyEvent(QEvent.Type.KeyPress, k, mods))


def test_copy_paste(win: MainWindow) -> None:
    (node,) = fresh(win, (30.0, 20.0, 8.0))
    plate = win.project.active_plate()
    with_support(win, node)
    node.modifier_stack = [ModifierSpec(id="m1", kind=ModifierKind.HOLLOW, params={"wall_mm": 1.5})]
    pick(win, node)
    place, n_sup = tip_xy(node), len(node.supports.nodes)
    assert key(win, Qt.Key.Key_C) and key(win, Qt.Key.Key_V) and key(win, Qt.Key.Key_V)
    assert len(plate.nodes) == 3 and len({n.node_id for n in plate.nodes}) == 3
    assert not any(overlap(p, q) for i, p in enumerate(plate.nodes) for q in plate.nodes[:i])
    for c in plate.nodes[1:]:
        assert len(c.supports.nodes) == n_sup and not c.supports_stale and np.allclose(tip_xy(c), place)
        assert c.modifier_stack[0].params == {"wall_mm": 1.5} and c.source_mesh is node.source_mesh
        assert plate.all_fit_on_bed(win.project.printer)
    assert [n.name for n in plate.nodes] == ["M0", "M0 (копия 1)", "M0 (копия 2)"], [n.name for n in plate.nodes]
    assert plate.selected_ids == {plate.nodes[2].node_id}
    # Скопированное не меняется вслед за исходной и переживает её удаление; на другом столе встаёт туда же
    node.set_transform(Transform(scale_pct_xyz=(300.0, 300.0, 300.0)))
    win.delete_nodes([node.node_id])
    win.add_new_plate()
    assert key(win, Qt.Key.Key_V)
    (moved,) = win.project.active_plate().nodes
    assert moved.name == "M0" and np.allclose(moved.extents_xyz(), (30.0, 20.0, 8.0))
    win.undo_action()
    assert win.project.active_plate().nodes == []
    # Две модели вставляются разом, сохраняя взаимное расположение, и отменяются одним шагом
    a, b = fresh(win, (10.0, 10.0, 5.0), (12.0, 8.0, 5.0))
    pick(win, a, b)
    plate = win.project.active_plate()
    assert key(win, Qt.Key.Key_C) and key(win, Qt.Key.Key_V) and len(plate.nodes) == 4
    c, d = plate.nodes[2:]
    assert plate.selected_ids == {c.node_id, d.node_id}
    gap = np.subtract(b.transform.pos_xyz, a.transform.pos_xyz)
    assert np.allclose(np.subtract(d.transform.pos_xyz, c.transform.pos_xyz), gap)
    assert not any(overlap(p, q) for p in (a, b) for q in (c, d))
    win.undo_action()
    assert len(plate.nodes) == 2
    # Клавиши работают и из списка моделей: там Ctrl+C иначе копировал бы название строкой
    pick(win, a)
    QApplication.sendEvent(win.scene_tree.tree, QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier))
    assert [n.name for n in win._clipboard] == ["M0"]
    # Ctrl+D тоже не кладёт копию поверх исходной
    pick(win, a)
    assert key(win, Qt.Key.Key_D)
    assert not any(overlap(plate.nodes[-1], p) for p in (a, b)) and plate.nodes[-1].name == "M0 (копия 1)"
    # Места нет: копия всё равно появляется, но об этом сказано
    (wide,) = fresh(win, (110.0, 70.0, 5.0))
    pick(win, wide)
    said = []
    win.show_toast = lambda text, **_k: said.append(text)
    assert key(win, Qt.Key.Key_D) and len(win.project.active_plate().nodes) == 2
    del win.show_toast
    assert said and "места нет" in said[0], said
    print("[OK] copy and paste")


def test_rename(win: MainWindow) -> None:
    a, b = fresh(win, (10.0, 10.0, 5.0), (12.0, 8.0, 5.0))
    pick(win, b)
    real = QInputDialog.getText
    asked = []
    QInputDialog.getText = staticmethod(lambda *x, **k: (asked.append(k.get("text")), ("  Арка  ", True))[1])
    assert key(win, Qt.Key.Key_F2, Qt.KeyboardModifier.NoModifier)
    assert asked == ["M1"] and (a.name, b.name) == ("M0", "Арка")
    assert win.scene_tree.tree.topLevelItem(1).text(0) == "Арка"
    win.undo_action()
    assert b.name == "M1" and win.scene_tree.tree.topLevelItem(1).text(0) == "M1"
    assert win.scene_tree.tree.textElideMode() == Qt.TextElideMode.ElideMiddle  # «(копия 2)» в конце видно
    QInputDialog.getText = staticmethod(lambda *x, **k: ("   ", True))
    win.rename_selected()
    assert b.name == "M1"
    QInputDialog.getText = real
    print("[OK] rename")


def test_edit_supports_with_the_mouse(win: MainWindow) -> None:
    """«Правка» мышью: щелчок по узлу выбирает опору, контакт едет по модели, пятка по столу."""
    fresh(win)
    ball = win.add_mesh_to_active_plate(trimesh.creation.icosphere(subdivisions=4, radius=10.0), "Шар")
    ball.set_transform(Transform(lift_mm=20.0))
    pick(win, ball)
    vp, cam = win.viewport, win.viewport._camera
    cam.yaw_deg, cam.pitch_deg, cam.distance, cam.target = 0.0, 0.0, 90.0, np.array([0.0, 0.0, 22.0])
    toward, side = cam.eye() - cam.target, cam.basis()[0]
    toward = toward / np.linalg.norm(toward)
    tool = win.activate_tool("support_edit")

    def screen(p) -> tuple[float, float]:
        return tuple(float(c) for c in cam.world_to_screen(np.asarray(p, dtype=np.float64))[:2])

    def spot(across: float, down: float) -> np.ndarray:
        """Место на шаре лицом к камере: на `across` мм вбок и на `down` мм ниже середины."""
        x, y = screen(np.array([0.0, 0.0, 30.0 - down]) + across * side + np.sqrt(100.0 - across**2 - down**2) * toward)
        hit = vp.pick_surface(x, y)
        assert hit.kind == PickKind.MODEL
        return np.array(hit.pos_xyz)

    def tips() -> list:
        return sorted((n for n in ball.supports.nodes if n.kind.value == "tip"), key=lambda n: float(np.dot(n.pos, side)))

    def says() -> str:
        return win.status_msg_label.text()

    m = ball.placed_mesh()
    for across in (-5.0, 5.0):
        p = spot(across, 6.0)
        ball.supports = add_manual_support(
            m.vertices, m.faces, tuple(p), tuple((p - (0, 0, 30.0)) / 10.0), win.project.support_profile, ball.supports
        )
    ball.mark_supports_fresh()
    win.project.signals.supports_changed.emit(ball.node_id)
    QApplication.processEvents()
    left, right = tips()
    start = copy.deepcopy(ball.supports)

    # Щелчок
    mouse(win, screen(left.pos))
    assert tool.selected_ids == {left.id}, tool.selected_ids
    assert ball.supports == start, "щелчок без движения ничего не двигает"
    unit = {(ball.node_id, n.id) for n in start.nodes if float(np.dot(n.pos, side)) < 0.0}
    assert len(unit) == 3 and vp._gizmo.selected_supports == unit, "видно, что выбрано: кончик, шейка и пятка"

    # Кончик по модели, мимо второй опоры: чужие узлы под мышью его не притягивают
    goal = spot(0.5, 7.0)
    x, y = screen(left.pos)
    gx, gy = screen(goal)
    mouse(win, (x, y), (x + 2, y), (x + 5, y + 1), screen(right.pos), ((x + gx) / 2, (y + gy) / 2), (gx, gy))
    moved, stayed = tips()
    assert np.linalg.norm(np.array(moved.pos) - goal) < 0.05, (moved.pos, goal)
    assert stayed == right and len(ball.supports.nodes) == len(start.nodes), "вторая опора на месте"
    assert "Опора переставлена" in says(), says()
    win.undo_action()
    assert ball.supports == start
    # Под мышью чужой кубик: он опору не держит, она встаёт рядом с предупреждением
    rx, ry = screen(right.pos)
    assert vp.pick_surface(rx - 3, ry).sub_id == right.id
    mouse(win, (x, y), ((x + rx) / 2, (y + ry) / 2), (rx - 3, ry))
    assert "Опора переставлена" in says() and "меньше радиуса" in says(), says()
    win.undo_action()
    assert ball.supports == start

    # На верхнюю сторону и мимо модели опора не ставится, а остаётся где была
    for bad, why in ((screen((0.0, 0.0, 36.0) + 7.0 * toward), "смотрит вверх"), ((gx, 8.0), "по своей модели")):
        mouse(win, (x, y), (gx, gy), bad)
        assert ball.supports == start and "осталась на месте" in says() and why in says(), says()

    # Пятка по столу, не круче 30°
    foot = min((n for n in start.nodes if n.kind.value == "foot"), key=lambda n: float(np.dot(n.pos, side)))
    fx, fy = screen(foot.pos)
    mouse(win, (fx, fy), (fx - 6, fy), (fx - 12, fy))
    now = ball.supports.node_map()[foot.id]
    step = np.array(now.pos) - np.array(foot.pos)
    assert float(step @ side) < -0.5 and step[2] == 0.0 and tips() == [left, right], step
    assert np.hypot(*(np.array(screen(now.pos)) - (fx - 12, fy))) < 0.5, "пятка точно под мышью"
    mouse(win, screen(now.pos), (fx - 200, fy))
    neck = next(n for n in ball.supports.nodes if n.kind.value == "joint" and np.dot(n.pos, side) < 0)
    lean = np.array(ball.supports.node_map()[foot.id].pos) - np.array(neck.pos)
    assert abs(np.degrees(np.arctan2(np.hypot(*lean[:2]), -lean[2])) - 30.0) < 0.5, lean
    win.undo_action()
    win.undo_action()
    assert ball.supports == start

    # Рамка берёт только те опоры, что в ней. Начать её можно и поверх модели
    fx, fy = screen(foot.pos)
    lx, ly = screen(left.pos)
    mouse(win, (fx - 40, fy + 10), (fx - 20, fy), (max(lx, fx) + 20, ly - 15))
    assert tool.selected_ids == {left.id}, tool.selected_ids
    mouse(win, (fx - 40, fy + 10), (fx - 38, fy + 8), (fx - 30, fy + 2))
    assert tool.selected_ids == set(), "рамка мимо опор никого не выбирает"
    x, y = screen(spot(-8.5, 0.0))
    mouse(win, (x, y), (x + 10, y + 10), (lx + 15, ly + 15))
    assert tool.selected_ids == {left.id}, tool.selected_ids
    mouse(win, (x, y))
    assert tool.selected_ids == set() == vp._gizmo.selected_supports, "щелчок по модели снимает выбор"

    # Удаляется только выбранная
    mouse(win, screen(left.pos))
    assert tool.delete_selected_supports() > 0
    assert tips() == [right] and win.project.active_plate().nodes == [ball]
    win.close_active_tool()
    print("[OK] edit supports with the mouse")


def test_right_click_menu(win: MainWindow) -> None:
    a, b = fresh(win, (10.0, 10.0, 5.0), (12.0, 8.0, 5.0))
    with_support(win, b)
    pick(win, a)
    menus = []
    win._popup = lambda menu, _where: menus.append([x.text() for x in menu.actions() if not x.isSeparator()])
    try:
        hit = PickResult(kind=PickKind.MODEL, node_id=b.node_id)
        win.viewport.signals.context_menu.emit(hit, win.mapToGlobal(win.rect().center()))
        assert win.project.active_plate().selected_ids == {b.node_id}
        text = " | ".join(menus[-1])
        for word in ("Копировать", "Дублировать", "Переименовать", "вместе с опорами", "Удалить"):
            assert word in text, (word, text)
        # Правый щелчок по одной из выбранных выделения не сбивает
        pick(win, a, b)
        win.viewport.signals.context_menu.emit(hit, win.mapToGlobal(win.rect().center()))
        assert win.project.active_plate().selected_ids == {a.node_id, b.node_id}
        win.viewport.signals.context_menu.emit(PickResult(kind=PickKind.BED), win.mapToGlobal(win.rect().center()))
        assert "Вставить" in " | ".join(menus[-1]) and "Удалить" not in " | ".join(menus[-1])

        # Меню открывает только щелчок на месте; с движением правая кнопка вращает вид
        asked = []
        win.viewport.signals.context_menu.connect(lambda *_a: asked.append(1))
        mouse(win, (120.0, 90.0), button=Qt.MouseButton.RightButton)
        assert asked == [1]
        mouse(win, (120.0, 90.0), (160.0, 90.0), button=Qt.MouseButton.RightButton)
        assert asked == [1]
    finally:
        del win._popup
    print("[OK] right click menu")


def test_camera_menu(win: MainWindow) -> None:
    seen = []
    real = win.viewport.set_camera_preset
    win.viewport.set_camera_preset = seen.append
    for name in ("front", "back", "left", "right", "top", "bottom"):
        assert win.actions.trigger(f"view.{name}"), name
    win.viewport.set_camera_preset = real
    assert seen == [CameraPreset(n) for n in ("front", "back", "left", "right", "top", "bottom")]
    print("[OK] camera menu")


def test_merge_and_split(win: MainWindow) -> None:
    a, b = fresh(win, (10.0, 10.0, 5.0), (12.0, 8.0, 5.0))
    with_support(win, a)
    with_support(win, b)
    pick(win, a, b)
    n_nodes, n_edges = (sum(len(getattr(n.supports, k)) for n in (a, b)) for k in ("nodes", "edges"))
    tips = sorted(tuple(np.round(s.pos, 4)) for n in (a, b) for s in n.supports.nodes)
    plate = win.project.active_plate()
    win.merge_models()
    (one,) = plate.nodes
    g = one.supports
    assert (len(g.nodes), len(g.edges)) == (n_nodes, n_edges) and len({s.id for s in g.nodes}) == n_nodes
    assert {e.a for e in g.edges} | {e.b for e in g.edges} <= {s.id for s in g.nodes} and not one.supports_stale
    assert sorted(tuple(np.round(s.pos, 4)) for s in g.nodes) == tips
    win.split_model()
    for _ in range(400):
        QApplication.processEvents()
        if len(plate.nodes) == 2:
            break
        import time

        time.sleep(0.01)
    assert len(plate.nodes) == 2
    win.undo_action()
    win.undo_action()
    assert [n.node_id for n in plate.nodes] == [a.node_id, b.node_id]
    win.set_workspace("prepare")
    print("[OK] merge and split")


def test_select_all_in_support_edit(win: MainWindow) -> None:
    (node,) = fresh(win, (10.0, 10.0, 5.0))
    with_support(win, node)
    pick(win, node)
    win.set_workspace("support")
    tool = win.activate_tool("support_edit")
    assert key(win, Qt.Key.Key_A) and tool._selected_ids  # опоры, а не модели
    win.close_active_tool()
    win.set_workspace("prepare")
    print("[OK] Ctrl+A in support edit")


def test_layer_keys(win: MainWindow) -> None:
    from slicer.model.slice_data import SliceStack, encode_layer_image

    fresh(win)
    none = Qt.KeyboardModifier.NoModifier
    assert not key(win, Qt.Key.Key_Up, none)  # вне просмотра слоёв стрелки свободны
    img = np.zeros((200, 320), np.uint8)
    img[50:90, 60:120] = 255
    stack = SliceStack(
        layers=[encode_layer_image(img, i, 0.05 * i + 0.025) for i in range(40)], res_xy=(320, 200),
        pixel_mm=(0.375, 0.375), loaded_from="x.pwmb",
    )
    plate = win.project.active_plate()
    win.project.set_slice_stack(plate.plate_id, stack)
    win.set_workspace("slice")
    scrub = win.layer_preview.scrubber
    scrub.set_layer(5)
    for k, want in ((Qt.Key.Key_Up, 6), (Qt.Key.Key_PageUp, 16), (Qt.Key.Key_Down, 15), (Qt.Key.Key_PageDown, 5)):
        assert key(win, k, none) and scrub.current_layer() == want == win.clip_scrubber.current_layer(), (k, want)
    key(win, Qt.Key.Key_PageDown, none)
    assert scrub.current_layer() == 0

    # Слой распаковывается один раз, хотя виден и на картинке, и в 3D
    import zlib
    from types import SimpleNamespace

    from slicer.model import slice_data

    unpacked = []
    slice_data.zlib = SimpleNamespace(
        compress=zlib.compress, decompress=lambda data: unpacked.append(1) or zlib.decompress(data)
    )
    try:
        for mode, slider in (("split", scrub), ("2d", scrub), ("3d", win.clip_scrubber)):
            win.set_slice_view_mode(mode)
            unpacked.clear()
            slider.set_layer(slider.current_layer() + 3)
            assert len(unpacked) == 1, (mode, len(unpacked))
    finally:
        slice_data.zlib = zlib
    # Правка картинки сразу видна и в 3D, а распакованный слой от неё не портится
    win.set_slice_view_mode("split")
    before = stack.get_layer_image(scrub.current_layer())
    canvas = win.layer_preview.canvas
    canvas.set_tool("brush")
    canvas.set_brush_size(20)
    canvas.paint_circle(250, 150)
    after = stack.get_layer_image(scrub.current_layer())
    assert after[150, 250] == 255 and before[150, 250] == 0 and np.array_equal(after[:100], before[:100])
    crop_img, (cx, cy, _w, _h) = stack.get_layer_crop(scrub.current_layer())
    assert crop_img[150 - cy, 250 - cx] == 255
    canvas.set_tool("view")
    win.set_workspace("prepare")
    win.project.set_slice_stack(plate.plate_id, None)
    print("[OK] layer keys")


TESTS = (test_layer_keys, test_merge_and_split, test_select_all_in_support_edit, test_rotate_buttons, test_fit_to_bed, test_copy_paste, test_rename, test_right_click_menu, test_camera_menu,
         test_edit_supports_with_the_mouse)


def main(names: list[str]) -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    with tempfile.TemporaryDirectory() as td:
        win = MainWindow(profile_store=ProfileStore(Path(td) / "profiles"))
        win.project.set_printer(
            PrinterProfile(
                id="quick", name="Quick", vendor="T", machine_name="Q", res_xy=(320, 200), size_xyz=BED, export_format="goo"
            )
        )
        win.show()
        app.processEvents()
        for test in TESTS:
            if not names or test.__name__ in names:
                test(win)
                app.processEvents()
        win.project.mark_dirty(False)
        win.close()
    print("ALL QUICK ACTION TESTS PASSED")


if __name__ == "__main__":
    main(sys.argv[1:])
