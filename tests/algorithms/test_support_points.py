"""Проверки мест для опор: мини-опоры, полости, наклонные наконечники, радиус, перестройка, связи.

Запуск: python tests/algorithms/test_support_points.py (Python слайсера, из папки resin_slicer).
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import numpy as np
import trimesh

from slicer.algorithms.supports import (
    RADIUS_TOL,
    SupportPoint,
    _SurfaceZ,
    find_support_points,
    fit_head,
    head_blocked,
    head_end,
    is_mini,
    rebuild_points,
    thin_by_radius,
)
from slicer.engine import EngineDispatcher, SliceInput, SliceOpts, build_graph_mesh, compute_z_schedule, slice_plate
from slicer.engine.adapters import support_points_to_graph
from slicer.engine.support_builder import add_tree_and_pillar_braces
from slicer.model.contracts import PrintSettings, SupportEdgeKind, SupportGraph, SupportNodeKind
from slicer.model.profiles import ProfileStore
from slicer.model.slice_data import decode_encoded_layer

STORE = ProfileStore()
MEDIUM = STORE.get_support("Средний")
P = MEDIUM.to_params()


def box(size: tuple, at: tuple) -> trimesh.Trimesh:
    b = trimesh.creation.box(size)
    b.apply_translation(at)
    return b


def lifted(mesh: trimesh.Trimesh, lift: float = 5.0) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.apply_translation([0, 0, lift - mesh.bounds[0][2]])
    return mesh


def union(*parts: trimesh.Trimesh) -> trimesh.Trimesh:
    return trimesh.boolean.union(parts, engine="manifold")


def at_height(points: list[SupportPoint], z: float) -> list[SupportPoint]:
    return [s for s in points if abs(s.tip[2] - z) < 0.05]


def brace_count(graph: SupportGraph) -> int:
    return sum(e.kind == SupportEdgeKind.BRACE for e in graph.edges)


def test_mini_supports_in_narrow_gaps() -> None:
    """Где модель снизу близко, опора тонкая; в зазоре уже 1 мм опоры есть только с мини-опорами."""
    without = dict(P, mini=False)
    low = box((10, 10, 4), (0, 0, 2))
    wide = lifted(union(low, box((20, 10, 2), (5, 0, 7)), box((2, 2, 2), (-4, 0, 5))))  # зазор 2 мм
    pts = find_support_points(wide, P)
    under = [s for s in at_height(pts, 11.0) if s.land is not None]
    assert under and all(is_mini(s, P) for s in under)
    assert not any(is_mini(s, P) for s in pts if s.land is None)  # на стол — обычные
    plain = [s for s in at_height(find_support_points(wide, without), 11.0) if s.land is not None]
    assert plain and not any(is_mini(s, without) for s in plain)

    narrow = lifted(union(low, box((20, 10, 2), (5, 0, 5.6)), box((2, 2, 0.6), (-4, 0, 4.3))))  # зазор 0,6 мм
    minis = [s for s in at_height(find_support_points(narrow, P), 9.6) if s.land is not None]
    assert minis and all(is_mini(s, P) for s in minis)
    assert not [s for s in at_height(find_support_points(narrow, without), 9.6) if s.land is not None]

    body = build_graph_mesh(support_points_to_graph(minis[:1], MEDIUM), MEDIUM, include_raft=False)
    width = 2 * np.hypot(*(body.vertices[:, :2] - minis[0].tip[:2]).T).max()
    assert abs(width - P["mini_d"]) < 0.02, width
    print("  [PASS] Mini supports in narrow gaps")


def test_closed_cavity_stays_empty() -> None:
    """В закрытую полость опоры не ставятся: их оттуда не достать. С дренажным отверстием полость уже не закрыта."""
    case = trimesh.boolean.difference([box((20, 20, 12), (0, 0, 6)), box((16, 16, 8), (0, 0, 6))], engine="manifold")
    case.apply_translation([0, 0, 5])  # дно на высоте 5 мм, потолок полости на 15
    assert P["cavity"] is False
    pts = find_support_points(case, P)
    assert at_height(pts, 5.0) and not at_height(pts, 15.0)
    assert at_height(find_support_points(case, dict(P, cavity=True)), 15.0)
    drain = trimesh.creation.cylinder(radius=1.5, height=6)
    drain.apply_translation([0, 0, 6])
    assert at_height(find_support_points(trimesh.boolean.difference([case, drain], engine="manifold"), P), 15.0)
    print("  [PASS] Closed cavity stays empty")


def _tilted(points: list[SupportPoint]) -> list[SupportPoint]:
    return [s for s in points if head_end(s, P) is not None]


def tilt_of(s: SupportPoint) -> float:
    way = np.subtract(head_end(s, P), s.tip)
    return float(np.degrees(np.arccos(-way[2] / np.linalg.norm(way))))


def test_tilted_tips() -> None:
    """На шаре наконечники идут по нормали: не сквозь модель, наружу и не круче 60°. Мини-опоры прямые."""
    ball = lifted(trimesh.creation.icosphere(4, 10))
    pts, straight = find_support_points(ball, P), find_support_points(ball, dict(P, adaptive=False))
    tilted, surf = _tilted(pts), _SurfaceZ(ball)
    assert len(pts) == len(straight) and not _tilted(straight)
    assert len(tilted) > len(pts) // 2, (len(tilted), len(pts))
    for s in tilted:
        end = head_end(s, P)
        assert not head_blocked(surf, s.tip, end)
        assert np.hypot(*end[:2]) >= np.hypot(*s.tip[:2]) - 1e-6  # колонна стоит дальше от оси, чем касание
        assert tilt_of(s) < 60.01
    for normal in ((1.0, 0.0, -0.1), (1.0, 0.0, 0.5)):  # почти отвесная стенка и нависание «наизнанку»
        assert abs(tilt_of(SupportPoint((0.0, 0.0, 20.0), None, "auto", {"head": normal})) - 60.0) < 0.01

    shelf = box((30, 30, 2), (0, 0, 4.5))  # наклонная полка в 1,5 мм над плитой
    shelf.vertices[:, 2] += shelf.vertices[:, 0] * 0.15
    minis = [s for s in find_support_points(lifted(trimesh.util.concatenate([box((30, 30, 4), (0, 0, 0)), shelf])), P) if is_mini(s, P)]
    assert minis and not _tilted(minis)
    print("  [PASS] Tilted tips")


def test_tip_gives_way_to_the_model() -> None:
    """Рядом стенка — наклон уменьшается, пока наконечник не пройдёт мимо; над уступом мини-опора прямая."""
    near = 0.6 * P["tip_len"]  # до стенки ближе, чем уходит вбок наклонный наконечник, но треть наклона помещается
    corner = union(box((20, 10, 2), (0, 0, 13)), box((2, 10, 12.5), (near + 1, 0, 6.25)))  # потолок на высоте 12 мм
    surf, tip = _SurfaceZ(corner), (0.0, 0.0, 12.0)
    ok, land, away = fit_head(surf, tip, (-0.9, 0.0, -0.5), P)
    assert ok and land is None and away == (-0.9, 0.0, -0.5)
    ok, land, toward = fit_head(surf, tip, (0.9, 0.0, -0.5), P)
    assert ok and land is None and toward is not None and 0.0 < toward[0] < 0.5, toward
    assert not head_blocked(surf, tip, head_end(SupportPoint(tip, None, "auto", {"head": toward}), P))

    step = _SurfaceZ(union(box((20, 10, 2), (0, 0, 12)), box((10.5, 10, 9), (-4.75, 0, 4.5)), box((1, 1, 2.5), (-9, 0, 10))))
    ok, land, head = fit_head(step, (0.0, 0.0, 11.0), (0.9, 0.0, -0.5), P)  # уступ на 9 мм кончается в 0,5 мм
    assert ok and head is None and abs(land[2] - 9.0) < 1e-6, (land, head)
    print("  [PASS] Tip gives way to the model")


def test_tips_follow_the_turn() -> None:
    """Модель повернули на 10°: опоры едут за ней, наклонные остаются наклонными и не попадают в модель."""
    ball = lifted(trimesh.creation.icosphere(4, 10))
    old = find_support_points(ball, P)
    turn = trimesh.transformations.rotation_matrix(np.radians(10), [1, 0, 0], ball.centroid)
    turned = ball.copy()
    turned.apply_transform(turn)
    up = 5.0 - turned.bounds[0][2]
    moved = []
    for s in old:
        opts = {"head": tuple(turn[:3, :3] @ np.asarray(s.opts["head"]))} if s.opts else None
        x, y, z = trimesh.transform_points([s.tip], turn)[0]
        moved.append(SupportPoint((x, y, z + up), None, "manual", opts))
    turned = lifted(turned)
    kept, info = rebuild_points(turned, moved, P, regenerate=False)
    assert info["kept"] == len(kept) >= 0.8 * len(moved) and info["added"] == 0, info
    surf = _SurfaceZ(turned)
    assert _tilted(kept) and not any(head_blocked(surf, s.tip, head_end(s, P)) for s in _tilted(kept))
    print("  [PASS] Tips follow the turn")


def test_auto_keeps_the_radius() -> None:
    """«Авто» не ставит опору внутрь круга соседней: ни своей, ни той, что уже стоит. На самом круге можно.
    Исключение — первая опора куска, висящего в воздухе: без неё он упадёт."""
    slope = trimesh.creation.box((30, 30, 4))
    slope.apply_transform(trimesh.transformations.rotation_matrix(np.radians(25), [1, 0, 0]))
    step = P["spacing"] - RADIUS_TOL
    for mesh in (slope, trimesh.creation.icosphere(4, 10)):
        mesh = lifted(mesh)
        tips = np.array([s.tip for s in find_support_points(mesh, P)])
        gaps = np.linalg.norm(tips[:, None] - tips[None], axis=2) + np.eye(len(tips)) * 99
        assert len(tips) > 15 and gaps.min() >= step, (len(tips), gaps.min())
        placed = tips[::7] + (0.7, 0.0, 0.0)  # эти поставлены раньше, рукой
        added = np.array([s.tip for s in find_support_points(mesh, P, existing=placed.tolist())])
        assert len(added) > 5 and np.linalg.norm(added[:, None] - placed[None], axis=2).min() >= step

    low, island = SupportPoint((0.0, 0.0, 5.0), None), SupportPoint((1.0, 0.0, 6.0), None)
    assert thin_by_radius([low, island], 3.0) == [low] and not thin_by_radius([island], 3.0, existing=[low.tip])
    assert thin_by_radius([island], 3.0, existing=[low.tip], must=[True]) == [island]
    print("  [PASS] Auto keeps the radius")


def test_shrunk_model_loses_doubled_tips() -> None:
    """Модель уменьшили втрое: авто-опоры слиплись бы, лишние уходят. Поставленные рукой остаются все."""
    plate = lifted(box((30, 30, 4), (0, 0, 0)))
    old = find_support_points(plate, P)
    small = plate.copy()
    small.apply_translation([0, 0, -5])
    small.apply_scale(1 / 3)
    small = lifted(small)

    def shrunk(kind: str) -> list[SupportPoint]:
        return [SupportPoint((s.tip[0] / 3, s.tip[1] / 3, 5.0), None, kind) for s in old]

    kept, info = rebuild_points(small, shrunk("auto"), P, regenerate=False)
    xy = np.array([s.tip[:2] for s in kept])
    gaps = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.eye(len(xy)) * 99
    assert info["dup"] > 0 and info["dup"] + len(kept) == len(old) and gaps.min() > 1.0, (info, gaps.min())
    assert len(rebuild_points(small, shrunk("auto"), P, regenerate=False, dedupe=False)[0]) == len(old)
    assert len(rebuild_points(small, shrunk("manual"), P, regenerate=False)[0]) == len(old)
    print("  [PASS] Shrunk model loses doubled tips")


def test_no_voids_where_parts_meet() -> None:
    """Наклонный наконечник и связи входят в колонну сплошным телом: в слоях нет дырок (было 104, когда их
    строили наизнанку)."""
    prof = replace(MEDIUM, brace_auto=True, brace_start=3.0, raft=False)
    pts = [
        SupportPoint((0.0, 0.0, 12.0), None, "auto", {"head": (0.7, 0.0, -0.7)}),
        SupportPoint((8.0, 0.0, 12.0), None, "auto"),
        SupportPoint((8.0, 6.0, 12.0), None, "auto"),
    ]
    graph = add_tree_and_pillar_braces(support_points_to_graph(pts, prof), prof)
    assert brace_count(graph) >= 4
    body = build_graph_mesh(graph, prof, include_raft=False)
    settings = PrintSettings(layer_height_mm=0.05, aa_enabled=False)
    z, heights, _ = compute_z_schedule(body.bounds[1][2], settings)
    res = slice_plate(
        [SliceInput("s", body.vertices.astype(np.float32), body.faces.astype(np.uint32), is_support=True)],
        z, (800, 800), (0.0344, 0.0344), SliceOpts.from_settings(settings), layer_heights=heights,
    )
    voids = 0
    for layer in res.layers:
        img = (decode_encoded_layer(layer, res.res_xy) > 127).astype(np.uint8)
        found, tree = cv2.findContours(img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if tree is not None:  # щели до 4 пикселей между гранями многоугольников зарастают засветом
            voids += sum(cv2.contourArea(found[i]) > 4 for i in np.flatnonzero(tree[0][:, 3] >= 0))
    assert voids == 0 and len(res.layers) > 200, voids
    print("  [PASS] No voids where support parts meet")


def test_short_columns_are_braced() -> None:
    """«Тяжёлый» связывает и колонны, которые выше начала связей едва-едва: каждая с кем-нибудь связана."""
    heavy = STORE.get_support("Тяжёлый")
    assert heavy.brace_auto
    plate = lifted(box((30, 30, 20), (0, 0, 0)), 16.0)
    eng = EngineDispatcher(force_python=True)
    graph = eng.generate_auto(plate.vertices, plate.faces, heavy)
    tips = sum(n.kind == SupportNodeKind.TIP for n in graph.nodes)
    assert tips > 9 and brace_count(graph) == 2 * (tips - 1), (tips, brace_count(graph))  # «крестик» на соседство
    assert brace_count(eng.generate_auto(plate.vertices, plate.faces, replace(heavy, brace_auto=False))) == 0
    print("  [PASS] Short columns are braced")


def main() -> None:
    print("Running support points suite...")
    t0 = time.perf_counter()
    test_mini_supports_in_narrow_gaps()
    test_closed_cavity_stays_empty()
    test_tilted_tips()
    test_tip_gives_way_to_the_model()
    test_tips_follow_the_turn()
    test_auto_keeps_the_radius()
    test_shrunk_model_loses_doubled_tips()
    test_no_voids_where_parts_meet()
    test_short_columns_are_braced()
    print(f"\nALL SUPPORT POINT TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
