"""Опоры сами перестраиваются после поворота, масштаба, зеркала и подъёма модели.

Решение пользователя от 14.12.2026: ручные опоры сохраняются, авто-опоры добираются; кончики остаются там,
где касались модели; при увеличении кончики не толстеют — добавляется число опор.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh
from PySide6.QtWidgets import QApplication, QMessageBox

from slicer.engine.contracts import HoleSpec, hole_specs
from slicer.engine.dispatcher import EngineDispatcher
from slicer.engine.support_builder import (
    add_manual_support,
    build_graph_mesh,
    clear_holes,
    magic_support_pipeline,
    rebuild_supports,
    support_islands,
    surface_index,
)
from slicer.model.contracts import IslandHit, PrinterProfile, RaftConfig, SupportGraph, Transform
from slicer.model.profiles import ProfileStore, builtin_support_profiles
from slicer.model.project_io import load_project, save_project
from slicer.model.undo import SupportsCommand, TransformCommand
from slicer.ui.common.theme import apply_theme
from slicer.ui.shell.main_window import MainWindow
from slicer.ui.tools.prepare._helpers import ReplaceMeshCommand, world_mesh_to_node_transform
from slicer.ui.tools.supports._common import delete_support_selection
from slicer.ui.viewport.interface import PickKind, PickResult

BED = (120.0, 75.0, 100.0)
raycast_batch = EngineDispatcher().raycast_batch


def tips(graph: SupportGraph) -> np.ndarray:
    """Кончики, которыми опоры держат модель (без тех, что стоят на ней снизу)."""
    return np.array([n.pos for n in graph.nodes if str(n.kind) == "tip" and n.normal[2] < 0.5]).reshape(-1, 3)


def tip_widths(graph: SupportGraph) -> set[float]:
    return {round(e.d_start, 3) for e in graph.edges if str(e.kind) == "top"}


def off_surface(node, points: np.ndarray) -> float:
    """Насколько самый дальний кончик отстоит от поверхности модели по вертикали, мм."""
    return off_surface_mesh(node.placed_mesh(), points)


def off_surface_mesh(m: trimesh.Trimesh, points: np.ndarray) -> float:
    surf = surface_index(m.vertices, m.faces)
    return max(float(np.abs(surf.hits(float(p[0]), float(p[1]))[0] - p[2]).min()) for p in points)


def pump(app: QApplication, done, timeout_s: float = 20.0) -> bool:
    end = time.monotonic() + timeout_s
    while time.monotonic() < end:
        app.processEvents()
        if done():
            return True
        time.sleep(0.01)
    return False


def by_hand(graph: SupportGraph) -> list:
    return [n for n in graph.nodes if n.id.startswith("m") and str(n.kind) == "tip" and n.normal[2] < 0.5]


def same_points(a: np.ndarray, b: np.ndarray, tol: float = 0.02) -> bool:
    return len(a) == len(b) and all(float(np.linalg.norm(b - p, axis=1).min()) < tol for p in a)


def picked(vp, node) -> int:
    """Сколько опор удаётся взять мышью, если щёлкать по их серединам."""
    nodes, got = node.supports.node_map(), 0
    for e in [e for e in node.supports.edges if str(e.kind) == "mid"][:40]:
        mid = (np.array(nodes[e.a].pos) + nodes[e.b].pos) / 2
        x, y = vp._camera.world_to_screen(mid)[:2]
        got += vp.pick_surface(float(x), float(y)).kind in (PickKind.SUPPORT_NODE, PickKind.SUPPORT_EDGE)
    return got


def empty_plate(win: MainWindow):
    win.close_active_tool()
    while len(win.project.plates) > 1:
        win.project.remove_plate(win.project.plates[-1].plate_id)
    plate = win.project.active_plate()
    plate.remove_nodes([n.node_id for n in plate.nodes])
    win.project.signals.scene_changed.emit(plate.plate_id)
    return plate


def under(node, x: float, y: float) -> PickResult:
    """Щелчок по нижней стороне плиты в точке (x, y)."""
    m = node.placed_mesh()
    z = float(surface_index(m.vertices, m.faces).hits(x, y)[0].min())
    n = node.world_matrix_f64()[:3, :3] @ (0.0, 0.0, -1.0)
    return PickResult(
        hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(x, y, z),
        normal_xyz=tuple(n / np.linalg.norm(n)),
    )


def fresh(win: MainWindow, size=(30.0, 20.0, 4.0), auto: bool = True, cuts: int = 0):
    """Плита на опорах: авто-опоры и одна ручная. `cuts` — сколько раз раздробить сетку."""
    plate = empty_plate(win)
    mesh = trimesh.creation.box(size)
    for _ in range(cuts):
        mesh = mesh.subdivide()
    node = win.add_mesh_to_active_plate(mesh, "Плита")
    node.set_transform(Transform(lift_mm=8.0))
    m = node.placed_mesh()
    prof = copy.deepcopy(win.project.support_profile)
    graph = win.engine.generate_auto(m.vertices, m.faces, prof) if auto else SupportGraph()
    graph = add_manual_support(m.vertices, m.faces, (11.3, 6.7, 8.0), (0, 0, -1), prof, graph)
    win.undo_stack.clear()
    win.undo_stack.push(
        SupportsCommand(
            win.project, plate.plate_id, node.node_id, SupportGraph(), graph, after_stale=False,
            auto_profile=prof if auto else None,
        )
    )
    win.project.signals.selection_changed.emit(plate.select([node.node_id], replace=True))
    return node


def refuse_stale(asked: list):
    """Вместо вопроса «Опоры устарели»: запомнить, что его задали бы, и ответить «Отмена»."""

    def answer(plate) -> bool:
        stale = any(n.supports_stale for n in plate.nodes)
        if stale:
            asked.append(1)
        return not stale

    return answer


def turn(win: MainWindow, axis: int, deg: int) -> None:
    win.transform_panel.turn_axis_btns[axis].click()
    win.transform_panel.turn_btns[deg].click()


# ---------------------------------------------------------------- сцена и отмена


def test_undo_restores_valid_supports(win: MainWindow) -> None:
    """Повернули, поставили новые опоры, отменили и то и другое: прежние опоры снова годны и ездят с моделью."""
    node = fresh(win)
    plate = win.project.active_plate()
    old = tips(node.supports)
    before = copy.deepcopy(node.transform)
    tilted = copy.deepcopy(before)
    tilted.rot_deg_xyz = (30.0, 0.0, 0.0)
    cmds = [TransformCommand(win.project, plate.plate_id, {node.node_id: before}, {node.node_id: tilted})]
    cmds[0].execute()
    assert node.supports_stale
    cmds.append(SupportsCommand(win.project, plate.plate_id, node.node_id, node.supports, SupportGraph(), after_stale=False))
    cmds[1].execute()
    for cmd in reversed(cmds):
        cmd.undo()
    assert not node.supports_stale and np.allclose(tips(node.supports), old)
    moved = copy.deepcopy(before)
    moved.pos_xyz = (12.0, -5.0, 0.0)
    node.set_transform(moved)
    assert not node.supports_stale and np.allclose(tips(node.supports), old + (12.0, -5.0, 0.0), atol=1e-6)
    print("[OK] undo restores valid supports")


def test_turning_back_makes_supports_valid(win: MainWindow) -> None:
    node = fresh(win)
    old = tips(node.supports)
    home = copy.deepcopy(node.transform)
    tilted = copy.deepcopy(home)
    tilted.rot_deg_xyz = (0.0, 25.0, 0.0)
    node.set_transform(tilted)
    assert node.supports_stale
    delta = node.supports_delta()
    moved = old @ delta[:3, :3].T + delta[:3, 3]
    assert off_surface(node, moved) < 1e-3  # кончики приклеены к модели
    home.pos_xyz = (7.0, 0.0, 0.0)
    node.set_transform(home)
    assert not node.supports_stale and np.allclose(tips(node.supports), old + (7.0, 0.0, 0.0), atol=1e-6)
    print("[OK] turning back makes supports valid")


# ---------------------------------------------------------------- движок


def test_rebuild_engine(win: MainWindow) -> None:
    node = fresh(win)
    prof = win.project.support_profile
    old, old_widths = tips(node.supports), tip_widths(node.supports)

    # Наклон: прежние кончики стоят на модели там же, где касались её раньше
    tf = copy.deepcopy(node.transform)
    tf.rot_deg_xyz = (20.0, 0.0, 0.0)
    node.set_transform(tf)
    m, delta = node.placed_mesh(), node.supports_delta()
    graph, info = rebuild_supports(m.vertices, m.faces, node.supports, delta, prof, refill=True)
    new = tips(graph)
    want = old @ delta[:3, :3].T + delta[:3, 3]
    gaps = [float(np.linalg.norm(new - p, axis=1).min()) for p in want]
    assert max(gaps) < 0.05 and info["kept"] == len(old) and len(new) == info["kept"] + info["added"], (max(gaps), info)
    assert off_surface(node, new) < 0.05
    assert sum(n.id.startswith("m") and str(n.kind) == "tip" for n in graph.nodes) == 1  # ручная осталась ручной
    assert tip_widths(graph) == old_widths
    feet = [n.pos[2] for n in graph.nodes if str(n.kind) == "foot"]
    assert feet and np.allclose(feet, graph.raft.thickness_mm)
    assert not [e for e in graph.edges if e.a not in graph.node_map() or e.b not in graph.node_map()]

    # Увеличение вдвое: опор больше, а кончики той же толщины
    node = fresh(win)
    tf = copy.deepcopy(node.transform)
    tf.scale_pct_xyz = (200.0, 200.0, 200.0)
    node.set_transform(tf)
    m = node.placed_mesh()
    graph, info = rebuild_supports(m.vertices, m.faces, node.supports, node.supports_delta(), prof, refill=True)
    assert info["added"] > 0 and len(tips(graph)) > len(old) * 1.5 and tip_widths(graph) == old_widths, info

    # Уменьшение вдвое: авто-опоры сблизились, лишние уходят, ручная остаётся
    node = fresh(win)
    tf = copy.deepcopy(node.transform)
    tf.scale_pct_xyz = (50.0, 50.0, 50.0)
    node.set_transform(tf)
    m = node.placed_mesh()
    graph, info = rebuild_supports(m.vertices, m.faces, node.supports, node.supports_delta(), prof, refill=True)
    assert info["dup"] > 0 and info["removed_manual"] == 0 and 3 < len(tips(graph)) < len(old), info

    # Переворот: старые кончики смотрят вверх — убраны, снизу поставлены новые
    node = fresh(win)
    tf = copy.deepcopy(node.transform)
    tf.rot_deg_xyz = (180.0, 0.0, 0.0)
    node.set_transform(tf)
    m = node.placed_mesh()
    graph, info = rebuild_supports(m.vertices, m.faces, node.supports, node.supports_delta(), prof, refill=True)
    assert info["kept"] == 0 and info["removed"] == len(old) and info["added"] > 0, info
    assert np.allclose(tips(graph)[:, 2], node.bbox()[0][2], atol=0.05)
    assert info["removed_manual"] == 1

    # Растянули по одной оси и отразили сверху вниз наклонную плиту
    node = fresh(win)
    tf = copy.deepcopy(node.transform)
    tf.scale_pct_xyz, tf.rot_deg_xyz = (150.0, 100.0, 60.0), (0.0, 35.0, 20.0)
    for mirror in ((False, False, False), (True, False, True)):
        tf = copy.deepcopy(tf)
        tf.mirror_xyz = mirror
        node.set_transform(tf)
        m = node.placed_mesh()
        graph, info = rebuild_supports(m.vertices, m.faces, node.supports, node.supports_delta(), prof, refill=True)
        assert off_surface(node, tips(graph)) < 0.05 and tip_widths(graph) == old_widths, (mirror, info)
        assert info["kept"] + info["added"] == len(tips(graph)) > 3 and bool(info["kept"]) is not mirror[2], (mirror, info)

    # Одни ручные опоры: лишнего не добавляется
    node = fresh(win, auto=False)
    tf = copy.deepcopy(node.transform)
    tf.rot_deg_xyz = (0.0, 15.0, 0.0)
    node.set_transform(tf)
    m = node.placed_mesh()
    graph, info = rebuild_supports(m.vertices, m.faces, node.supports, node.supports_delta(), prof, refill=False)
    assert (info["kept"], info["added"], len(tips(graph))) == (1, 0, 1), info
    print("[OK] rebuild engine")


# ---------------------------------------------------------------- окно


def test_window_rebuilds_and_undoes_in_one_step(win: MainWindow) -> None:
    app = QApplication.instance()
    node = fresh(win)
    home, old = copy.deepcopy(node.transform), tips(node.supports)
    steps = win.undo_stack.undo_count
    turn(win, 0, 45)
    assert node.supports_stale
    assert pump(app, lambda: not node.supports_stale), win.status_msg_label.text()
    rebuilt = tips(node.supports)
    assert off_surface(node, rebuilt) < 0.05 and len(rebuilt) >= 4
    assert "пор" in win.status_msg_label.text(), win.status_msg_label.text()
    assert win.undo_stack.undo_count == steps + 1  # поворот и новые опоры — один шаг отмены
    win.undo_action()
    app.processEvents()
    assert not node.supports_stale and np.allclose(tips(node.supports), old) and node.transform.rot_deg_xyz == home.rot_deg_xyz
    win.redo_action()
    assert not node.supports_stale and np.allclose(tips(node.supports), rebuilt)
    # Несколько поворотов подряд: считается только последнее положение
    turn(win, 1, 45)
    turn(win, 1, 45)
    turn(win, 0, -45)
    assert pump(app, lambda: not node.supports_stale)
    assert off_surface(node, tips(node.supports)) < 0.05
    print("[OK] window rebuilds supports, one undo step")


def test_slicing_waits_for_supports(win: MainWindow) -> None:
    app = QApplication.instance()
    node = fresh(win)
    plate_id = win.project.active_plate_id
    asked = []
    win._confirm_stale_supports = refuse_stale(asked)
    try:
        turn(win, 0, 45)
        assert win.start_slice() is None and node.supports_stale
        assert pump(app, lambda: win.project.get_slice_stack(plate_id) is not None and win._slice_handle is None, 40.0)
    finally:
        del win._confirm_stale_supports
    assert not node.supports_stale and not asked and win.slice_panel._is_sliced
    print("[OK] slicing waits for supports")


def test_failure_is_not_repeated(win: MainWindow) -> None:
    app = QApplication.instance()
    node = fresh(win)
    calls = []

    def broken(*_a, **_k):
        calls.append(1)
        raise RuntimeError("не вышло")

    win.engine.rebuild_supports = broken
    asked = []
    win._confirm_stale_supports = refuse_stale(asked)
    try:
        turn(win, 0, 45)
        assert pump(app, lambda: "не вышло" in win.status_msg_label.text()), win.status_msg_label.text()
        pump(app, lambda: False, 1.0)
        assert len(calls) == 1 and node.supports_stale
        win.start_slice()  # старые опоры не перестроились: решает пользователь
        assert asked == [1]
    finally:
        del win.engine.rebuild_supports, win._confirm_stale_supports
    win.undo_action()  # модель вернулась на место — прежние опоры снова верны
    assert not node.supports_stale and off_surface(node, tips(node.supports)) < 0.05
    print("[OK] failure is not repeated")


def test_view_while_waiting(win: MainWindow) -> None:
    """Пока опоры считаются, видны только кончики, приклеенные к модели; при сдвиге опоры едут целиком."""
    app = QApplication.instance()
    node = fresh(win)
    vp = win.viewport
    st = vp._nodes[node.node_id]
    assert not st.support_tips_only and np.allclose(st.support_matrix, np.eye(4))
    turn(win, 0, 45)
    st = vp._nodes[node.node_id]
    assert st.support_tips_only and np.allclose(st.support_matrix, node.supports_delta(), atol=1e-5)
    assert not picked(vp, node)  # их сейчас нельзя ни взять, ни удалить
    assert pump(app, lambda: not node.supports_stale)
    st = vp._nodes[node.node_id]
    assert not st.support_tips_only and np.allclose(st.support_matrix, np.eye(4))
    assert picked(vp, node)
    # Стрелку ещё тянут, модель в проекте пока на месте
    shifted = copy.deepcopy(node.transform)
    shifted.pos_xyz = (9.0, -4.0, 0.0)
    vp._apply_preview_transforms({node.node_id: shifted})
    assert not st.support_tips_only and np.allclose(st.support_matrix[:3, 3], (9.0, -4.0, 0.0), atol=1e-4)
    tilted = copy.deepcopy(node.transform)
    tilted.rot_deg_xyz = (0.0, 30.0, 0.0)
    vp._apply_preview_transforms({node.node_id: tilted})
    assert st.support_tips_only
    vp._apply_preview_transforms({node.node_id: node.transform})
    assert not st.support_tips_only and np.allclose(st.support_matrix, np.eye(4), atol=1e-5)
    # В «Правке» кубиков в это время нет: брать пока нечего. Новые опоры готовы, и кубики вернулись
    cubes = vp._gizmo.support_handles
    assert not cubes, "вне «Правки» кубиков нет"
    win.activate_tool("support_edit")
    assert {h.sub_id for h in vp._gizmo.support_handles} == {n.id for n in node.supports.nodes}
    turn(win, 0, 45)
    assert vp._nodes[node.node_id].support_tips_only and not vp._gizmo.support_handles
    assert pump(app, lambda: not node.supports_stale)
    assert {h.sub_id for h in vp._gizmo.support_handles} == {n.id for n in node.supports.nodes}
    win.close_active_tool()
    print("[OK] view while waiting")


def test_saved_while_waiting(win: MainWindow) -> None:
    """Проект сохранили раньше, чем опоры перестроились: после открытия они достраиваются."""
    app = QApplication.instance()
    node = fresh(win)
    with tempfile.TemporaryDirectory() as td:
        turn(win, 0, 45)
        delta = node.supports_delta()
        path = save_project(win.project, Path(td) / "a.rproj")
        again = load_project(path).active_plate().nodes[0]
        assert again.supports_stale and np.allclose(again.supports_delta(), delta, atol=1e-5)
        assert again.auto_profile is not None and again.auto_profile.spacing == node.auto_profile.spacing
        assert pump(app, lambda: not node.supports_stale)
        win.project.mark_dirty(False)
        project = win.open_project_file(path)
        opened = project.active_plate().nodes[0]
        assert pump(app, lambda: not opened.supports_stale)
        assert off_surface(opened, tips(opened.supports)) < 0.05
        assert win.undo_stack.undo_count == 0  # отменять нечего: до открытия файла ничего не было
    print("[OK] saved while waiting")


# ---------------------------------------------------------------- правки, пока опоры пересчитываются


def test_support_added_while_waiting(win: MainWindow) -> None:
    """Опору поставили сразу после поворота: она встаёт туда, куда щёлкнули."""
    app = QApplication.instance()
    node = fresh(win)
    tool = win.activate_tool("support_manual")
    turn(win, 0, 45)
    hit = under(node, 4.0, 1.0)
    tool.on_pick(hit)
    assert node.supports_stale and len(by_hand(node.supports)) == 2
    assert pump(app, lambda: not node.supports_stale)
    hands = np.array([n.pos for n in by_hand(node.supports)])
    assert len(hands) == 2 and np.linalg.norm(hands - hit.pos_xyz, axis=1).min() < 0.05, (hands, hit.pos_xyz)
    assert off_surface(node, tips(node.supports)) < 0.05
    print("[OK] support added while waiting")


def test_lift_keeps_older_supports(win: MainWindow) -> None:
    """Новая ручная опора подняла модель со стола: прежняя опора вытягивается вместе с ней."""
    app = QApplication.instance()
    plate = empty_plate(win)
    top = trimesh.creation.box((40.0, 10.0, 3.0))
    top.apply_translation((0.0, 0.0, 11.5))
    node = win.add_mesh_to_active_plate(trimesh.util.concatenate([trimesh.creation.box((10.0, 10.0, 20.0)), top]), "Стол")
    m, prof = node.placed_mesh(), copy.deepcopy(win.project.support_profile)
    graph = add_manual_support(m.vertices, m.faces, (15.0, 0.0, 20.0), (0, 0, -1), prof, SupportGraph())
    win.undo_stack.clear()
    win.undo_stack.push(SupportsCommand(win.project, plate.plate_id, node.node_id, SupportGraph(), graph, after_stale=False))
    tool = win.activate_tool("support_manual")
    tool.cb_auto_lift.setChecked(True)
    tool.on_pick(PickResult(hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(-15.0, 0.0, 20.0), normal_xyz=(0, 0, -1)))
    lift = node.transform.lift_mm
    assert lift >= 3.0 and pump(app, lambda: not node.supports_stale)
    assert same_points(tips(node.supports), np.array([(15.0, 0.0, 20.0 + lift), (-15.0, 0.0, 20.0 + lift)]), 0.05), tips(node.supports)
    win.undo_action()
    assert node.transform.lift_mm == 0.0 and not node.supports_stale
    assert same_points(tips(node.supports), np.array([(15.0, 0.0, 20.0)]))
    print("[OK] lift keeps older supports")


def test_turn_during_auto_supports(win: MainWindow) -> None:
    """Модель повернули или сдвинули, пока авто-опоры ещё считались: поворот остаётся, опоры ему следуют."""
    app = QApplication.instance()
    real = win.engine.generate_auto
    for moved in ("turn", "shift"):
        node = fresh(win, auto=False)
        gate = threading.Event()

        def slow(*args, _gate=gate, **kwargs):
            _gate.wait(10)
            return real(*args, **kwargs)

        win.engine.generate_auto = slow
        try:
            job = win.activate_tool("support_auto").generate()
            tf = copy.deepcopy(node.transform)
            tf.pos_xyz = (14.0, -6.0, 0.0)
            tf.rot_deg_xyz = (45.0, 0.0, 0.0) if moved == "turn" else (0.0, 0.0, 0.0)
            cmd = TransformCommand(win.project, win.project.active_plate_id, {node.node_id: node.transform}, {node.node_id: tf})
            win.undo_stack.push(cmd)
            gate.set()
            assert pump(app, lambda: job.is_done and len(tips(node.supports)) > 3 and not node.supports_stale)
        finally:
            gate.set()
            del win.engine.generate_auto
        assert node.transform.rot_deg_xyz == tf.rot_deg_xyz and node.transform.pos_xyz == tf.pos_xyz, node.transform
        assert off_surface(node, tips(node.supports)) < 0.05 and len(by_hand(node.supports)) == 1
    print("[OK] turn during auto supports")


def test_new_mesh_keeps_supports(win: MainWindow) -> None:
    """Ремонт сетки и запечённая полость: снаружи модель та же, опоры остаются, внутри новых нет."""
    app = QApplication.instance()
    node = fresh(win)
    plate_id = win.project.active_plate_id
    old = tips(node.supports)

    win.undo_stack.push(ReplaceMeshCommand(win.project, plate_id, node.node_id, node.source_mesh.subdivide()))
    assert pump(app, lambda: not node.supports_stale) and same_points(tips(node.supports), old)
    win.undo_action()
    assert not node.supports_stale and len(node.source_mesh.faces) == 12 and same_points(tips(node.supports), old)

    tf = copy.deepcopy(node.transform)
    tf.rot_deg_xyz, tf.pos_xyz = (0.0, 0.0, 30.0), (5.0, 3.0, 0.0)
    node.set_transform(tf)
    old = tips(node.supports)
    room = trimesh.creation.box((26.0, 16.0, 2.0))
    room.invert()
    baked = trimesh.util.concatenate([node.source_mesh, room])
    baked.apply_transform(node.world_matrix_f64())
    win.undo_stack.push(
        ReplaceMeshCommand(win.project, plate_id, node.node_id, baked, new_transform=world_mesh_to_node_transform(baked))
    )
    assert node.supports_stale and pump(app, lambda: not node.supports_stale)
    assert same_points(tips(node.supports), old), (len(tips(node.supports)), len(old))
    win.undo_action()
    assert not node.supports_stale and same_points(tips(node.supports), old)
    print("[OK] new mesh keeps supports")


def test_auto_supports_come_back(win: MainWindow) -> None:
    """Брусок положили на стол — опоры не нужны; снова наклонили — появились. Удалённые руками не возвращаются."""
    app = QApplication.instance()
    plate = empty_plate(win)
    node = win.add_mesh_to_active_plate(trimesh.creation.box((30.0, 8.0, 8.0)), "Брусок")
    node.set_transform(Transform(rot_deg_xyz=(0.0, 30.0, 0.0)))
    m, prof = node.placed_mesh(), copy.deepcopy(win.project.support_profile)
    graph = win.engine.generate_auto(m.vertices, m.faces, prof)
    win.undo_stack.push(
        SupportsCommand(win.project, plate.plate_id, node.node_id, SupportGraph(), graph, after_stale=False, auto_profile=prof)
    )
    n = len(tips(node.supports))

    def lay(angle: float) -> None:
        tf = copy.deepcopy(node.transform)
        tf.rot_deg_xyz = (0.0, angle, 0.0)
        win.undo_stack.push(TransformCommand(win.project, plate.plate_id, {node.node_id: node.transform}, {node.node_id: tf}))
        pump(app, lambda: win._sup_handle is None and not win._sup_timer.isActive() and not node.supports_stale)

    lay(0.0)
    assert n > 3 and node.supports.is_empty() and not node.supports_stale
    lay(30.0)
    assert len(tips(node.supports)) > 3 and off_surface(node, tips(node.supports)) < 0.05
    win.project.signals.selection_changed.emit(plate.select([node.node_id], replace=True))
    win.activate_tool("support_auto").clear_supports()
    lay(0.0)
    lay(40.0)
    assert node.supports.is_empty()

    # Авто-опоры удалили по одной, осталась ручная: лишнего не добавляется
    node = fresh(win)
    keep = {x.id[1:] for x in by_hand(node.supports)}
    only = copy.deepcopy(node.supports)
    unit = {x.id for x in only.nodes if x.id.startswith("m")}
    only.nodes = [x for x in only.nodes if x.id in unit]
    only.edges = [e for e in only.edges if e.a in unit and e.b in unit]
    win.undo_stack.push(SupportsCommand(win.project, plate.plate_id, node.node_id, node.supports, only))
    turn(win, 0, 45)
    assert keep and pump(app, lambda: not node.supports_stale) and len(tips(node.supports)) == 1
    print("[OK] auto supports come back, deleted ones do not")


def test_undo_in_the_middle(win: MainWindow) -> None:
    """Поворот отменили, пока опоры считались: счёт прекращается, опоры на месте, программа не «зависает» на процентах."""
    app = QApplication.instance()
    node = fresh(win)
    old = tips(node.supports)
    home = copy.deepcopy(node.transform)
    stopped = []

    def slow(*_args, cancel_flag=None, progress_cb=None, **_kwargs):
        progress_cb(0.4, "")
        while not cancel_flag.is_set():
            time.sleep(0.01)
        stopped.append(1)
        raise RuntimeError("прервано")

    win.engine.rebuild_supports = slow
    try:
        for undo in (win.undo_action, lambda: node.set_transform(home) or win._on_transform_changed(node.node_id)):
            stopped.clear()
            turn(win, 0, 45)
            assert pump(app, lambda: "40%" in win.status_msg_label.text()), win.status_msg_label.text()
            undo()
            assert not node.supports_stale and np.allclose(tips(node.supports), old)
            assert pump(app, lambda: bool(stopped))
            pump(app, lambda: False, 0.2)
            assert "Перестраиваю" not in win.status_msg_label.text(), win.status_msg_label.text()
            assert win._sup_handle is None and not win._sup_timer.isActive()
    finally:
        del win.engine.rebuild_supports
    print("[OK] undo in the middle")


def test_merge_waits(win: MainWindow) -> None:
    """Объединить модели, пока опоры одной из них не готовы, нельзя: в общий набор попали бы старые места."""
    app = QApplication.instance()
    node = fresh(win)
    plate = win.project.active_plate()
    other = win.add_mesh_to_active_plate(trimesh.creation.box((6.0, 6.0, 6.0)), "Кубик")
    win.project.signals.selection_changed.emit(plate.select([node.node_id], replace=True))
    turn(win, 0, 45)
    plate.select([node.node_id, other.node_id], replace=True)
    tool = win.activate_tool("repair")
    assert tool.merge_selected() is None and len(plate.nodes) == 2 and "опор" in win.status_msg_label.text().lower()
    assert pump(app, lambda: not node.supports_stale)
    n = len(tips(node.supports))
    merged = tool.merge_selected()
    assert merged is not None and len(tips(merged.supports)) == n and not merged.supports_stale
    print("[OK] merge waits")


def test_other_plate_is_not_sliced(win: MainWindow) -> None:
    """Нажали «Нарезать» и ушли на другую платформу: её никто резать не просил."""
    app = QApplication.instance()
    node = fresh(win)
    turn(win, 0, 45)
    assert win.start_slice() is None
    second = win.project.add_plate("Вторая")
    win.add_mesh_to_active_plate(trimesh.creation.box((6.0, 6.0, 6.0)), "Кубик")
    assert pump(app, lambda: not node.supports_stale)
    pump(app, lambda: False, 0.3)
    assert win._slice_handle is None and win.project.get_slice_stack(second.plate_id) is None
    win.project.set_active_plate(win.project.plates[0].plate_id)
    pump(app, lambda: False, 0.2)
    assert win._slice_handle is None
    print("[OK] other plate is not sliced")


# ---------------------------------------------------------------- дренажные отверстия


def opened(win: MainWindow, tool_id: str):
    tool = win.tool_host.current_tool()
    return tool if tool is not None and tool.tool_id == tool_id else win.activate_tool(tool_id)


def drill(win: MainWindow, hit: PickResult, diameter: float = 5.0, depth: float = 3.0):
    tool = opened(win, "drain_holes")
    tool.diameter_spin.set_value(diameter)
    tool.depth_spin.set_value(depth)
    tool.on_pick(hit)
    return tool


def quiet(win: MainWindow, node) -> bool:
    return not node.supports_stale and not win._sup_timer.isActive() and win._sup_handle is None


def blocked(node, graph: SupportGraph | None = None, holes: list[HoleSpec] | None = None) -> float:
    """Какую долю отверстия закрывает самая мешающая опора: лучи из отверстия наружу против готовой сетки опор."""
    graph = graph or node.supports
    holes = hole_specs(node) if holes is None else holes
    prof = builtin_support_profiles()[0]
    at = {n.id: i for i, n in enumerate(graph.nodes)}
    links = np.array([(at[e.a], at[e.b]) for e in graph.edges]).reshape(-1, 2)
    worst = 0.0
    spots = {n.id: np.array(n.pos) for n in graph.nodes}
    for group in trimesh.graph.connected_components(links, min_len=2, nodes=np.arange(len(at))):
        nodes = [graph.nodes[i] for i in group]
        ids = {n.id for n in nodes}
        edges = [e for e in graph.edges if e.a in ids]
        mesh = None
        for h in holes:
            r, c, out = h.diameter_mm / 2, np.array(h.pos_xyz), np.array(h.normal_xyz)
            if min(to_segments(c, np.array([(spots[e.a], spots[e.b]) for e in edges]))) > max(5.0, 4 * r) + r + 3:
                continue  # далеко: закрыть не может
            for n in nodes:  # кончик в самом отверстии ничего не держит
                rel = np.array(n.pos) - c
                deep = -float(rel @ out)
                if str(n.kind) == "tip" and -0.3 <= deep <= h.depth_mm and np.linalg.norm(rel + deep * out) < r:
                    return 1.0
            mesh = mesh or build_graph_mesh(SupportGraph(nodes=nodes, edges=edges), prof, include_raft=False)
            u = np.cross(out, (0.0, 0.0, 1.0) if abs(out[2]) < 0.9 else (1.0, 0.0, 0.0))
            u /= np.linalg.norm(u)
            a, b = np.meshgrid(np.linspace(-1, 1, 25), np.linspace(-1, 1, 25))
            disc = a**2 + b**2 <= 1
            start = c + out * 0.01 + r * (a[disc][:, None] * u + b[disc][:, None] * np.cross(out, u))
            ray = np.repeat(out[None], len(start), axis=0)
            t, f = raycast_batch(np.float32(mesh.vertices), np.uint32(mesh.faces), np.float32(start), np.float32(ray))
            worst = max(worst, float(((np.asarray(f) >= 0) & (np.asarray(t) < max(5.0, 4 * r))).mean()))
    return worst


def to_segments(p: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Расстояния от точки до отрезков (N, 2, 3)."""
    a, ab = segments[:, 0], segments[:, 1] - segments[:, 0]
    t = np.clip(((p - a) * ab).sum(axis=1) / np.maximum(1e-12, (ab * ab).sum(axis=1)), 0.0, 1.0)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1)


def gaps(node, x: float, y: float, r: float) -> float:
    """Самое большое расстояние от точек низа плиты в круге (x, y, r) до ближайшего кончика."""
    a = np.linspace(-r, r, 21)
    pts = [(x + i, y + j) for i in a for j in a if i * i + j * j <= r * r]
    return max(float(np.linalg.norm(tips(node.supports)[:, :2] - p, axis=1).min()) for p in pts)


def test_new_hole_moves_supports_aside(win: MainWindow) -> None:
    """Отверстие просверлили там, где стоят опоры: мешающие встают рядом, остальные на месте."""
    app = QApplication.instance()
    node = fresh(win)
    # Одну дальнюю авто-опору убрали руками — возвращаться она не должна
    auto = [n for n in node.supports.nodes if str(n.kind) == "tip" and not n.id.startswith("m")]
    far = min(auto, key=lambda n: n.pos[0] + n.pos[1])
    left, _ = delete_support_selection(node.supports, {far.id})
    win.undo_stack.push(SupportsCommand(win.project, win.project.active_plate_id, node.node_id, node.supports, left))
    old, steps = tips(node.supports), win.undo_stack.undo_count

    # Наверху отверстие опорам не мешает: ничего не меняется. А если оно выходит снизу — опоры отходят
    top = PickResult(hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(0, 0, 12), normal_xyz=(0, 0, 1))
    for depth, same in ((3.0, True), (5.0, False)):
        drill(win, top, depth=depth)
        assert pump(app, lambda: quiet(win, node))
        assert np.array_equal(tips(node.supports), old) == same and win.undo_stack.undo_count == steps + 1
        assert same or np.linalg.norm(tips(node.supports)[:, :2], axis=1).min() > 2.5
        win.undo_action()
        assert pump(app, lambda: quiet(win, node)) and np.array_equal(tips(node.supports), old)

    spot = min(old, key=lambda p: float(np.linalg.norm(p[:2])))
    usual = gaps(node, spot[0], spot[1], 2.5)
    tool = drill(win, under(node, float(spot[0]), float(spot[1])))
    assert blocked(node) > 0.3 and not win.viewport._nodes[node.node_id].support_tips_only  # с экрана не пропадают
    assert pump(app, lambda: quiet(win, node))
    new = tips(node.supports)
    assert blocked(node) <= 0.3 and "отверсти" in win.status_msg_label.text(), win.status_msg_label.text()
    moved = [p for p in new if np.linalg.norm(old - p, axis=1).min() > 0.02]
    lost = [p for p in old if np.linalg.norm(new - p, axis=1).min() > 0.02]
    assert lost and all(np.linalg.norm(p - spot) < 6.0 for p in [*moved, *lost]), (moved, lost)
    assert (np.linalg.norm(new - spot, axis=1) < 4.0).sum() >= 3  # край отверстия опирается со всех сторон
    assert np.linalg.norm(new - far.pos, axis=1).min() > 0.5
    assert win.undo_stack.undo_count == steps + 1

    # Отверстие убрали: под ним снова есть опора, а удалённая руками не вернулась
    assert tool.delete_hole(node.node_id, node.modifier_stack[0].id)
    assert pump(app, lambda: quiet(win, node))
    assert gaps(node, spot[0], spot[1], 2.5) <= usual + 0.3
    assert np.linalg.norm(tips(node.supports) - far.pos, axis=1).min() > 0.5
    win.undo_action()
    assert same_points(tips(node.supports), new) and node.modifier_stack and pump(app, lambda: quiet(win, node))
    assert same_points(tips(node.supports), new)
    win.undo_action()
    assert not node.modifier_stack and not node.supports_stale and same_points(tips(node.supports), old)

    # Ручная опора тоже отходит в сторону и остаётся ручной
    hand = by_hand(node.supports)[0].pos
    drill(win, under(node, hand[0], hand[1]))
    assert pump(app, lambda: quiet(win, node)) and blocked(node) <= 0.3
    assert len(by_hand(node.supports)) == 1 and 2.5 < np.linalg.norm(np.subtract(by_hand(node.supports)[0].pos, hand)) < 5.0
    print("[OK] new hole moves supports aside")


def test_supports_leave_holes_open(win: MainWindow) -> None:
    """Авто-опоры, поворот, перенос, зеркало, деревья и ручная опора: закрыто не больше 30 % отверстия."""
    app = QApplication.instance()
    node = fresh(win, auto=False, cuts=5)  # кисть ставит опоры в середины граней: сетка нужна мелкая
    drill(win, under(node, -4.0, 1.0))
    assert pump(app, lambda: quiet(win, node))
    prof = win.project.support_profile
    m = node.placed_mesh()
    assert blocked(node, win.engine.generate_auto(m.vertices, m.faces, prof)) > 0.3  # сами по себе закрывали

    # Кисть по области и распорки
    brush = opened(win, "support_batch")
    job = brush.generate_region_preview(node_id=node.node_id, world_xy_bounds=(-10.0, -5.0, 2.0, 7.0))
    assert pump(app, lambda: job.is_done and brush.btn_apply.isEnabled())
    brush.apply()
    assert len(tips(node.supports)) > 6 and blocked(node) <= 0.3
    brace = opened(win, "support_brace")
    brace.sp_start.set_value(1.0)
    job = brace.generate_braces()
    assert pump(app, lambda: job.is_done and any(str(e.kind) == "brace" for e in node.supports.edges)) and blocked(node) <= 0.3
    win.undo_action()
    win.undo_action()

    job = opened(win, "support_auto").generate()
    assert pump(app, lambda: job.is_done and len(tips(node.supports)) > 5) and blocked(node) <= 0.3
    assert "отверсти" in win.status_msg_label.text(), win.status_msg_label.text()
    assert (np.linalg.norm(tips(node.supports)[:, :2] - (-4.0, 1.0), axis=1) < 4.0).sum() >= 3
    count = len(tips(node.supports))
    job = win.tool_host.current_tool().generate()  # второй раз добавлять нечего
    assert pump(app, lambda: job.is_done) and abs(len(tips(node.supports)) - count) <= 1

    # Ручную опору в отверстие не поставить, а рядом — можно
    tool, n = opened(win, "support_manual"), len(by_hand(node.supports))
    tool.on_pick(under(node, -4.0, 1.0))
    assert len(by_hand(node.supports)) == n and "отверстие" in win.status_msg_label.text(), win.status_msg_label.text()
    tool.on_pick(under(node, -4.0, 6.0))
    assert len(by_hand(node.supports)) == n + 1

    # Опору утащили мышью под отверстие
    drag, end = opened(win, "support_edit"), under(node, -4.2, 1.0)
    tip = by_hand(node.supports)[-1]
    start = PickResult(hit=True, kind=PickKind.SUPPORT_NODE, node_id=node.node_id, sub_id=tip.id, pos_xyz=tip.pos)
    drag.on_drag(start, end)
    drag.on_drag_end(start, end)
    assert blocked(node) <= 0.3 and len(by_hand(node.supports)) == n + 1
    assert "отверсти" in win.status_msg_label.text(), win.status_msg_label.text()

    mirror = opened(win, "support_mirror")
    mirror.set_replace_mode(True)
    mirror.apply()
    assert blocked(node) <= 0.3 and len(tips(node.supports)) >= count - 2
    job = opened(win, "support_tree").merge_trees()
    assert pump(app, lambda: job.is_done) and blocked(node) <= 0.3 and len(tips(node.supports)) >= count - 2

    turn(win, 1, 45)
    assert pump(app, lambda: quiet(win, node)) and len(tips(node.supports)) > 3 and blocked(node) <= 0.3
    print("[OK] supports leave holes open")


def test_hole_rule_in_engine(win: MainWindow) -> None:
    """Острова, «магия», дерево и связи рядом с отверстием — без окна."""
    prof = copy.deepcopy(builtin_support_profiles()[0])
    m = trimesh.creation.box((30.0, 20.0, 4.0))
    m.apply_translation((0.0, 0.0, 14.0))
    holes = [HoleSpec(pos_xyz=(0.0, 0.0, 12.0), normal_xyz=(0.0, 0.0, -1.0), diameter_mm=5.0, depth_mm=5.0)]

    isl = IslandHit(id="i", layer_index=0, z_mm=12.025, area_mm2=1.0, pixel_count=9, centroid_xy_mm=(0.0, 0.0))
    out, placed, _why = support_islands({"n": (m.vertices, m.faces, SupportGraph())}, [isl], 0.05, prof, holes={"n": holes})
    assert placed == 1 and 2.5 < np.linalg.norm(tips(out["n"])[0][:2]) < 4.0 and blocked(None, out["n"], holes) <= 0.3

    # Деревья и поперечные связи: ничего не проходит под отверстием, а кончики остаются
    prof.tree_enabled, prof.brace_auto, prof.brace_start = True, True, 2.0
    graph = win.engine.generate_auto(m.vertices, m.faces, prof)
    assert any(str(e.kind) == "tree" for e in graph.edges) and blocked(None, graph, holes) > 0.3
    clean, info = clear_holes(m.vertices, m.faces, graph, holes, prof)
    assert blocked(None, clean, holes) <= 0.3 and info["hole"] > 0 and len(tips(clean)) >= len(tips(graph)) - 2
    assert any(str(e.kind) == "tree" for e in clean.edges)  # дальние деревья не тронуты
    same, info = clear_holes(m.vertices, m.faces, clean, holes, prof)
    assert same is clean and info["hole"] == 0
    at = {n.id: np.array(n.pos) for n in clean.nodes}
    posts = np.array([(at[e.a], at[e.b]) for e in clean.edges if str(e.kind) != "brace"])
    braces = [e for e in clean.edges if str(e.kind) == "brace"]
    assert braces and all(min(to_segments(at[i], posts)) < 0.05 for e in braces for i in (e.a, e.b))  # не висят в воздухе

    res = magic_support_pipeline(m, prof, do_repair=False, do_orient=True, orient_candidates=8, holes=holes)
    assert len(res.holes) == 1 and res.holes[0].diameter_mm == 5.0
    assert blocked(None, res.graph, res.holes) <= 0.3 and len(tips(res.graph)) > 3
    _, off, face = trimesh.proximity.closest_point_naive(res.mesh, [res.holes[0].pos_xyz])  # повернулось с моделью
    assert off[0] < 0.01 and res.mesh.face_normals[face[0]] @ res.holes[0].normal_xyz > 0.99
    print("[OK] hole rule in engine")


def test_raft_is_shown(win: MainWindow) -> None:
    """Рафт виден в 3D-окне таким, каким пойдёт в печать, и окно его не ждёт."""
    app, node = QApplication.instance(), fresh(win)

    def shown() -> float:
        st = win.viewport._nodes.get(node.node_id)
        return float(np.ptp(st.support_gpu.raft_data[:, 0])) if st is not None and len(st.support_gpu.raft_data) else 0.0

    def printed() -> float:
        return float(np.ptp(build_graph_mesh(node.supports, win.project.support_profile).bounds[:, 0]))

    def as_printed() -> bool:
        return pump(app, lambda: abs(shown() - printed()) < 0.01)

    assert as_printed(), (shown(), printed())
    before, prof = printed(), copy.deepcopy(win.project.support_profile)
    old_prof, prof.foot_d = win.project.support_profile, prof.foot_d + 4.0
    win.project.set_support_profile(prof)  # ножки толще — подошва шире, хотя сами опоры прежние
    assert printed() > before + 3.0 and as_printed(), (shown(), printed())
    win.project.set_support_profile(old_prof)
    assert as_printed()

    # Частая «сетка» строится секунды: окно свободно, а передумать можно, не дожидаясь её
    plain = node.supports.raft
    grid = copy.deepcopy(node.supports)
    grid.raft = RaftConfig(shape="cross_grid", margin_mm=10.0)
    win.undo_stack.push(SupportsCommand(win.project, win.project.active_plate_id, node.node_id, node.supports, grid))
    assert node.supports.raft.shape == "cross_grid" and abs(shown() - printed()) > 1.0, "построена, не выходя из щелчка"
    win.undo_stack.undo()
    assert node.supports.raft == plain and as_printed()
    win.undo_stack.redo()
    assert as_printed(), (shown(), printed())

    # Другой стол и обратно; удалили модель и вернули
    first = win.project.active_plate_id
    win.project.set_active_plate(win.project.add_plate().plate_id)
    app.processEvents()
    assert shown() == 0.0
    win.project.set_active_plate(first)
    assert as_printed()
    empty_plate(win)
    assert shown() == 0.0
    print("[OK] raft is shown as printed")


TESTS = (
    test_undo_restores_valid_supports, test_turning_back_makes_supports_valid, test_rebuild_engine,
    test_window_rebuilds_and_undoes_in_one_step, test_slicing_waits_for_supports, test_failure_is_not_repeated,
    test_view_while_waiting, test_saved_while_waiting, test_support_added_while_waiting,
    test_lift_keeps_older_supports, test_turn_during_auto_supports, test_new_mesh_keeps_supports,
    test_auto_supports_come_back, test_undo_in_the_middle, test_merge_waits, test_other_plate_is_not_sliced,
    test_new_hole_moves_supports_aside, test_supports_leave_holes_open, test_hole_rule_in_engine, test_raft_is_shown,
)


def run(tests, names: list[str], title: str) -> None:
    """Прогнать тесты в одном окне программы; `names` — только эти (пусто — все)."""
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    QMessageBox.question = staticmethod(lambda *_a, **_k: QMessageBox.StandardButton.Yes)
    with tempfile.TemporaryDirectory() as td:
        win = MainWindow(profile_store=ProfileStore(Path(td) / "profiles"))
        win.project.set_printer(
            PrinterProfile(
                id="r", name="R", vendor="T", machine_name="R", res_xy=(320, 200), size_xyz=BED, export_format="goo"
            )
        )
        win.show()
        app.processEvents()
        for test in tests:
            if not names or test.__name__ in names:
                test(win)
                app.processEvents()
        win.project.mark_dirty(False)
        win.close()
    print(title)


def main(names: list[str]) -> None:
    run(TESTS, names, "ALL SUPPORT REBUILD TESTS PASSED")


if __name__ == "__main__":
    main(sys.argv[1:])
