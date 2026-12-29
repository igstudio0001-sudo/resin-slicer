"""«Магия»: ремонт, поворот, подъём и опоры одной кнопкой.

Главное правило: опоры стоят под той моделью, которая на экране, а сделанное руками не пропадает.
"""
from __future__ import annotations

import copy
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import trimesh
from PySide6.QtWidgets import QApplication
from shapely.geometry import Polygon
from test_support_rebuild import blocked, by_hand, drill, empty_plate, fresh, opened, pump, quiet, run, tips, under

from slicer.engine.contracts import hole_specs
from slicer.model.contracts import ModifierKind, Transform
from slicer.model.undo import TransformCommand
from slicer.ui.shell.main_window import MainWindow
from slicer.ui.viewport import mesh_gpu

STEPS = ("repair", "orient", "lift", "supports", "trees", "braces", "raft")


def bracket(long: float = 40.0) -> trimesh.Trimesh:
    """Несимметричный уголок: перепутанный поворот на нём сразу виден."""
    side = Polygon([(0, 0), (long, 0), (long, 6), (8, 6), (8, 25), (0, 25)])
    return trimesh.creation.extrude_polygon(side, 14.0)


def pebble() -> trimesh.Trimesh:
    """Неровный камешек: плоских граней нет, поэтому лучшее положение не бросается в глаза."""
    ball, rng = trimesh.creation.icosphere(3, 1.0), np.random.default_rng(3)
    waves, shifts = rng.normal(size=(4, 3)) * 1.6, rng.uniform(0.0, 6.28, 4)
    size = 1.0 + 0.22 * np.sin(ball.vertices @ waves.T + shifts).sum(axis=1)
    return trimesh.Trimesh(ball.vertices * size[:, None] * (16.0, 9.0, 6.0), ball.faces, process=False)


def put(win: MainWindow, mesh: trimesh.Trimesh, clear: bool = True, **tf):
    if clear:
        empty_plate(win)
    node = win.add_mesh_to_active_plate(mesh, "Деталь")
    node.set_transform(Transform(**tf))
    win.undo_stack.clear()
    return node


def start(win: MainWindow, node, **steps):
    """Нажать «В один клик»; шаги, которых нет в `steps`, включены."""
    tool = opened(win, "support_magic")
    tool.sp_candidates.set_value(16.0, emit=False)
    for name in STEPS:
        getattr(tool, f"cb_{name}").setChecked(steps.get(name, True))
    win.project.active_plate().select([node.node_id], replace=True)
    tool.run_magic()
    return tool


def finish(win: MainWindow, node, tool) -> str:
    """Дождаться конца расчёта; вернуть итоговую строку «Магии»."""
    app = QApplication.instance()
    assert pump(app, lambda: tool._active_job is None, 60.0), "«Магия» не закончила"
    said = win.status_msg_label.text()
    assert pump(app, lambda: quiet(win, node), 60.0), "опоры не успокоились"
    return said


def magic(win: MainWindow, node, **steps) -> str:
    return finish(win, node, start(win, node, **steps))


def miss(node) -> float:
    """Насколько далеко от модели самый неудачный кончик, мм."""
    points = tips(node.supports)
    assert len(points) > 3, "опор нет"
    return float(trimesh.proximity.closest_point_naive(node.placed_mesh(), points)[1].max())


def change(win: MainWindow, node, **tf) -> Transform:
    """Модель сдвинули, повернули или растянули — обычным действием с отменой."""
    after = replace(node.transform, **tf)
    win.undo_stack.push(
        TransformCommand(win.project, win.project.active_plate_id, {node.node_id: node.transform}, {node.node_id: after})
    )
    return after


def apart(a, b) -> bool:
    (alo, ahi), (blo, bhi) = a.bbox(), b.bbox()
    return bool((np.minimum(ahi, bhi)[:2] <= np.maximum(alo, blo)[:2]).any())


def test_supports_match_turned_model(win: MainWindow) -> None:
    """Модель повернули, растянули или отразили ещё до «Магии»: опоры стоят под ней, а не под другим наклоном."""
    for tf in (
        dict(rot_deg_xyz=(0.0, 45.0, 0.0)),
        dict(rot_deg_xyz=(20.0, 30.0, 40.0), scale_pct_xyz=(120.0, 100.0, 80.0)),
        dict(rot_deg_xyz=(-35.0, 60.0, 110.0), mirror_xyz=(True, False, False)),
    ):
        node = put(win, bracket(), **tf)
        before = copy.deepcopy(node.transform)
        said = magic(win, node)
        assert miss(node) < 0.02, (tf, miss(node))
        assert node.transform.lift_mm >= 2.0 and abs(node.bbox()[0][2] - node.transform.lift_mm) < 1e-6
        assert node.transform.scale_pct_xyz == before.scale_pct_xyz and node.transform.mirror_xyz == before.mirror_xyz
        assert str(len(tips(node.supports))) in said and "Magic" not in said, said
        assert win.undo_stack.undo_count == 1  # одна отмена возвращает всё
        win.undo_action()
        assert node.transform == before and node.supports.is_empty() and quiet(win, node)
    print("[OK] supports match a turned model")


def test_model_stays_in_place(win: MainWindow) -> None:
    """Модель остаётся на своём месте стола; тесно — встаёт рядом, а не внутрь соседней."""
    node = put(win, bracket(), pos_xyz=(-30.0, 12.0, 0.0), rot_deg_xyz=(0.0, 30.0, 0.0))
    other = put(win, trimesh.creation.box((20, 20, 20)), clear=False, pos_xyz=(35.0, -15.0, 0.0))
    magic(win, node)
    assert np.allclose(node.transform.pos_xyz, (-30.0, 12.0, 0.0), atol=1e-6) and miss(node) < 0.02
    assert other.transform == Transform(pos_xyz=(35.0, -15.0, 0.0))

    # Башенку «Магия» кладёт набок, а вокруг тесно
    tower = put(win, trimesh.creation.box((10, 10, 40)))
    around = [
        put(win, trimesh.creation.box((10, 10, 10)), clear=False, pos_xyz=(x, y, 0.0))
        for x, y in ((14.0, 0.0), (-14.0, 0.0), (0.0, 14.0), (0.0, -14.0))
    ]
    said = magic(win, tower)
    assert tower.extents_xyz()[2] < 30.0 and all(apart(tower, n) for n in around), tower.bbox()
    assert tower.fits_on_bed(win.project.printer) and miss(tower) < 0.02 and "мест" in said, said

    # Закреплённую модель «Магия» не трогает
    tower.locked, before = True, copy.deepcopy(tower.transform)
    said = magic(win, tower)
    assert tower.transform == before and "закреплена" in said, said
    print("[OK] model stays in place")


def test_lift_step_off(win: MainWindow) -> None:
    """Шаг «Подъём» выключен: высота и место прежние, опоры стоят под моделью."""
    for turn in (False, True):
        node = put(win, bracket(), pos_xyz=(20.0, 10.0, 0.0), rot_deg_xyz=(0.0, 45.0, 0.0), lift_mm=9.0)
        magic(win, node, lift=False, orient=turn)
        assert miss(node) < 0.02, miss(node)
        assert node.transform.pos_xyz == (20.0, 10.0, 0.0) and node.transform.lift_mm == 9.0
    print("[OK] lift step off")


def test_repaired_mesh_returns(win: MainWindow) -> None:
    """Дыру закрыли: в сцене теперь исправная модель того же размера, её отверстие на месте, отмена возвращает всё."""
    whole = bracket()
    broken = whole.copy()
    broken.update_faces(broken.face_normals[:, 1] > -0.9)  # одной боковой стенки нет
    assert not broken.is_watertight
    for tf in (dict(), dict(rot_deg_xyz=(0.0, 45.0, 0.0), scale_pct_xyz=(150.0,) * 3, mirror_xyz=(True, False, False))):
        node = put(win, broken.copy(), **tf)
        x, y, _z = node.to_world((4.0, 15.0, 0.0))
        drill(win, under(node, float(x), float(y)))
        assert pump(QApplication.instance(), lambda: quiet(win, node))
        spot = node.to_source(hole_specs(node)[0].pos_xyz)
        mesh, before = node.source_mesh, copy.deepcopy(node.transform)
        by_window, build = [], mesh_gpu._build_mesh_gpu_data
        mesh_gpu._build_mesh_gpu_data = lambda key, m: by_window.append(key) or build(key, m)
        try:
            magic(win, node)
        finally:
            mesh_gpu._build_mesh_gpu_data = build
        assert node.source_mesh.is_watertight and not by_window  # к показу её готовит фон: большая модель держала бы окно
        size = float(np.prod(node.transform.scale_pct_xyz)) / 1e6
        assert abs(node.placed_mesh().volume - whole.volume * size) < 1e-3 * whole.volume * size
        assert miss(node) < 0.02 and blocked(node) <= 0.3
        assert np.linalg.norm(node.to_source(hole_specs(node)[0].pos_xyz) - spot) < 0.01
        win.undo_action()
        assert node.source_mesh is mesh and node.transform == before and node.supports.is_empty()
        assert np.linalg.norm(node.to_source(hole_specs(node)[0].pos_xyz) - spot) < 0.01
    print("[OK] repaired mesh returns to the scene")


def test_inside_out_model(win: MainWindow) -> None:
    """Вывернутая наизнанку модель исправляется и ставится так же, как обычная."""
    good, bad = bracket(), bracket()
    bad.invert()
    node = put(win, good)
    magic(win, node)
    pose, count = node.world_matrix_f64().copy(), len(tips(node.supports))
    node = put(win, bad)
    said = magic(win, node)
    assert node.source_mesh.volume > 0 and "сетка исправлена" in said, said
    assert np.allclose(node.world_matrix_f64(), pose, atol=1e-6) and len(tips(node.supports)) == count and miss(node) < 0.02
    node = put(win, bad.copy())  # без ремонта сетка остаётся какой была, но положение всё равно верное
    magic(win, node, repair=False)
    assert node.source_mesh.volume < 0 and np.allclose(node.world_matrix_f64(), pose, atol=1e-6)
    print("[OK] inside-out model")


def test_thin_cavity_is_filled(win: MainWindow) -> None:
    """Полость со стенкой тоньше 1 мм «Магия» заливает и в исправной сетке, кроме сделанной здесь же нарочно."""
    def hollow_box(wall: float) -> trimesh.Trimesh:
        inner = trimesh.creation.box((20.0 - 2.0 * wall,) * 3)
        inner.invert()
        return trimesh.util.concatenate([trimesh.creation.box((20.0, 20.0, 20.0)), inner])

    def is_hollow(node) -> bool:
        return any(p.volume < 0 for p in node.source_mesh.split(only_watertight=False, repair=False))

    for wall, scale, own, stays in (
        (0.8, 100.0, False, False), (0.8, 200.0, False, True), (1.5, 50.0, False, False), (0.8, 100.0, True, True),
    ):
        node = put(win, hollow_box(wall), scale_pct_xyz=(scale,) * 3)
        node.own_cavity = own
        source, said = node.source_mesh, magic(win, node, orient=False)
        assert is_hollow(node) == stays and ("залит" in said) == (not stays), (wall, scale, own, said)
        assert ("исправлена" not in said) and (node.source_mesh is source) == stays, said
        tool = win.tool_host.current_tool()
        assert ("Залито полостей со стенкой тоньше 1 мм: 1" in tool.log_view.toPlainText()) == (not stays)
        if not stays:
            assert np.allclose(node.bbox()[1] - node.bbox()[0], 20.0 * scale / 100.0, atol=1e-6)
            win.undo_action()
            assert node.source_mesh is source and is_hollow(node)
    node = put(win, hollow_box(0.8))
    magic(win, node, orient=False, repair=False)
    assert is_hollow(node)  # шаг «Ремонт сетки» выключен
    print("[OK] thin cavity is filled")


def test_turn_fits_bed(win: MainWindow) -> None:
    """Из положений выбирается то, с которым модель влезает на стол; если таких нет, программа об этом пишет."""
    printer = win.project.printer
    disc, plate = trimesh.creation.cylinder(45.0, 20.0, sections=48), trimesh.creation.box((78, 90, 4))
    for mesh, tf in ((disc, dict(rot_deg_xyz=(90.0, 0.0, 0.0))), (plate, dict())):  # плашмя на стол 75 мм не войдут
        node = put(win, mesh, **tf)
        said = magic(win, node)
        assert node.fits_on_bed(printer) and miss(node) < 0.02 and "не влезает" not in said, (node.extents_xyz(), said)

    node = put(win, trimesh.creation.box((150, 150, 150)), rot_deg_xyz=(0.0, 0.0, 10.0))
    said = magic(win, node, supports=False)
    assert node.transform.rot_deg_xyz == (0.0, 0.0, 10.0) and "не влезает" in said, said
    print("[OK] turn fits the bed")


def test_second_run_changes_nothing(win: MainWindow) -> None:
    """Второе нажатие не переворачивает модель снова: лучшее положение не зависит от того, как она стоит сейчас."""
    for tf in (
        dict(),
        dict(rot_deg_xyz=(20.0, 30.0, 40.0)),
        dict(rot_deg_xyz=(-35.0, 60.0, 110.0), scale_pct_xyz=(150.0, 100.0, 80.0), mirror_xyz=(True, False, False)),
    ):
        node = put(win, pebble(), **tf)
        magic(win, node)
        first, was = node.world_matrix_f64().copy(), len(tips(node.supports))
        magic(win, node)
        assert np.allclose(node.world_matrix_f64(), first, atol=1e-3), (tf, node.world_matrix_f64() - first)
        assert len(tips(node.supports)) == was
    print("[OK] second run changes nothing")


def test_manual_supports_stay(win: MainWindow) -> None:
    """Ручные опоры не стираются: они на прежнем месте модели и той же толщины. Не вернулись — об этом сказано."""
    node = fresh(win)
    tip = by_hand(node.supports)[0]
    next(e for e in node.supports.edges if e.a == tip.id).d_start = 0.9
    spot, was = node.to_source(tip.pos), len(tips(node.supports))
    said = magic(win, node, orient=False)
    hand = by_hand(node.supports)
    assert len(hand) == 1 and np.linalg.norm(node.to_source(hand[0].pos) - spot) < 0.02, hand
    assert abs(next(e for e in node.supports.edges if e.a == hand[0].id).d_start - 0.9) < 1e-6
    rest = [p for p in tips(node.supports) if np.linalg.norm(p - hand[0].pos) > 1e-6]
    assert min(np.linalg.norm(p - hand[0].pos) for p in rest) > 1.0 and miss(node) < 0.02
    assert "не вернулось" not in said, said

    said = magic(win, node)  # плита встала на ребро: место ручной опоры теперь на отвесной стенке
    assert node.extents_xyz()[2] > 10.0 and not by_hand(node.supports) and "ручных не вернулось: 1" in said, said
    win.undo_action()
    win.undo_action()
    assert len(tips(node.supports)) == was and len(by_hand(node.supports)) == 1 and quiet(win, node)

    # Модель повернули, и опоры ещё не успели за ней переехать
    change(win, node, rot_deg_xyz=(20.0, 0.0, 0.0))
    assert node.supports_stale
    magic(win, node, orient=False)
    hand = by_hand(node.supports)
    assert len(hand) == 1 and np.linalg.norm(node.to_source(hand[0].pos) - spot) < 0.02 and miss(node) < 0.02
    print("[OK] manual supports stay")


def test_steps_are_remembered(win: MainWindow) -> None:
    """Деревья, распорки и подошву выключили: после поворота модели они сами не появляются."""
    node = put(win, bracket())
    tool = opened(win, "support_magic")
    prof = tool.profile_box.current_profile()
    prof.tree_enabled = prof.brace_auto = prof.raft = True
    prof.brace_start, prof.lift = 1.0, 12.0
    tool.profile_box.set_profile(prof, emit=False)
    magic(win, node, orient=False, trees=False, braces=False, raft=False)
    assert miss(node) < 0.02 and not node.supports.raft.enabled
    change(win, node, rot_deg_xyz=(25.0, 0.0, 0.0))
    assert pump(QApplication.instance(), lambda: quiet(win, node)) and miss(node) < 0.05
    assert {str(e.kind) for e in node.supports.edges} <= {"top", "mid"} and not node.supports.raft.enabled
    tool.profile_box.set_profile(win.project.support_profile, emit=False)
    print("[OK] steps are remembered")


def test_supports_step_off(win: MainWindow) -> None:
    """Шаг «Опоры» выключен: прежние опоры не стираются, а следуют за моделью, как при обычном повороте."""
    node = fresh(win)
    was = len(tips(node.supports))
    magic(win, node, supports=False, orient=False)
    assert len(tips(node.supports)) == was and len(by_hand(node.supports)) == 1 and miss(node) < 0.05
    magic(win, node, supports=False)
    assert node.extents_xyz()[2] > 10.0 and miss(node) < 0.05
    win.undo_action()
    win.undo_action()
    assert pump(QApplication.instance(), lambda: quiet(win, node)) and len(tips(node.supports)) == was

    # Остался один поворот: программа не говорит «повёрнута», если положение и так лучшее
    node = put(win, trimesh.creation.box((10, 10, 40)))
    for turned in (True, False):
        before = copy.deepcopy(node.transform)
        said = magic(win, node, supports=False, lift=False)
        assert (node.transform != before) == turned == ("повёрнута" in said), (turned, said)
    print("[OK] supports step off")


def test_changes_during_magic(win: MainWindow) -> None:
    """Пока «Магия» считает, модель сдвинули, повернули, просверлили, поставили опору — ничего не пропадает."""
    node = put(win, bracket(), rot_deg_xyz=(0.0, 45.0, 0.0))
    tool = start(win, node)
    change(win, node, pos_xyz=(25.0, -5.0, 0.0))
    finish(win, node, tool)
    assert np.allclose(node.transform.pos_xyz, (25.0, -5.0, 0.0), atol=1e-6) and miss(node) < 0.02

    for tf in (dict(rot_deg_xyz=(0.0, 0.0, 90.0)), dict(scale_pct_xyz=(150.0,) * 3)):
        node = put(win, bracket())
        tool = start(win, node)
        after = change(win, node, **tf)
        said = finish(win, node, tool)
        assert node.transform == after and node.supports.is_empty() and "ещё раз" in said, (node.transform, said)

    # Ручную опору и отверстие вернули кнопкой «Повторить»
    node = fresh(win)
    opened(win, "support_manual").on_pick(under(node, -4.0, 6.0))
    assert len(by_hand(node.supports)) == 2
    win.undo_action()
    tool = start(win, node)
    win.redo_action()
    said = finish(win, node, tool)
    assert len(by_hand(node.supports)) == 2 and "ещё раз" in said, said

    # Отверстие вернулось ровно туда, куда «Магия» ставит опору
    node = put(win, bracket(), lift_mm=5.0)
    magic(win, node, orient=False)
    spot = min(tips(node.supports), key=lambda p: np.linalg.norm(p[:2] - node.to_world((25.0, 3.0, 0.0))[:2]))
    win.undo_action()
    drill(win, under(node, float(spot[0]), float(spot[1])), diameter=3.0)
    win.undo_action()
    tool = start(win, node, orient=False)
    win.redo_action()
    finish(win, node, tool)
    holes = [m for m in node.modifier_stack if m.kind == ModifierKind.HOLE]
    assert len(holes) == 1 and miss(node) < 0.05 and blocked(node) <= 0.3, blocked(node)
    print("[OK] changes during magic are kept")


TESTS = (
    test_supports_match_turned_model, test_model_stays_in_place, test_lift_step_off, test_repaired_mesh_returns,
    test_inside_out_model, test_thin_cavity_is_filled, test_turn_fits_bed, test_second_run_changes_nothing,
    test_manual_supports_stay, test_steps_are_remembered, test_supports_step_off, test_changes_during_magic,
)

if __name__ == "__main__":
    run(TESTS, sys.argv[1:], "ALL MAGIC SUPPORT TESTS PASSED")
