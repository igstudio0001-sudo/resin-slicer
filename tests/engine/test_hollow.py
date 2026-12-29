"""Проверки полости: толщина стенки, режимы, наполнение, «Запечь».

Запуск: python tests/engine/test_hollow.py (Python слайсера, из папки resin_slicer).
"""
from __future__ import annotations

import math
import sys
import tempfile
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import manifold3d as m3d
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from slicer.engine import (
    CancelToken,
    HollowBakeError,
    InfillSpec,
    SliceInput,
    SliceOpts,
    build_sdf_hollow,
    infill_slice_mask,
    slice_plate,
)
from slicer.engine.infill import lattice_of
from slicer.engine.solid_ops import carve
from slicer.model.slice_data import decode_encoded_layer

PX = 0.05  # пиксель проверочных слоёв, мм


def _hollow_shapes() -> dict:
    """Формы для проверки стенки: сетка и глубина точки под поверхностью (снаружи — со знаком минус)."""
    half = np.array((16.13, 17.29, 15.41)) / 2.0
    turn = trimesh.transformations.rotation_matrix(0.6, (1.0, 0.3, 0.2))

    def in_box(p: np.ndarray, floor: bool = True) -> np.ndarray:
        gap = half - np.abs(p)
        if not floor:
            gap[:, 2] = half[2] - p[:, 2]
        return np.where((gap >= 0).all(axis=1), gap.min(axis=1), -np.linalg.norm(np.minimum(gap, 0.0), axis=1))

    def in_cone(p: np.ndarray, floor: bool = True) -> np.ndarray:  # сужается кверху: радиус 10 → 7 на высоте 15
        side = (8.5 - 0.2 * p[:, 2] - np.hypot(p[:, 0], p[:, 1])) / math.hypot(1.0, 0.2)
        gap = np.minimum(side, 7.5 - p[:, 2])
        return np.minimum(gap, p[:, 2] + 7.5) if floor else gap

    box = trimesh.creation.box(half * 2.0)
    tilted = box.copy()
    tilted.apply_transform(turn)
    cone = trimesh.creation.cylinder(1.0, 15.0, sections=256)
    cone.vertices[:, :2] *= (8.5 - 0.2 * cone.vertices[:, 2])[:, None]
    return {
        "куб": (box, in_box),
        "наклонный": (tilted, lambda p, floor=True: in_box(p @ turn[:3, :3], floor)),
        "шар": (trimesh.creation.icosphere(5, 10.0), lambda p, floor=True: 10.0 - np.linalg.norm(p, axis=1)),
        "конус": (cone, in_cone),
    }


def _layer_masks(mesh: trimesh.Trimesh, heights, size: int = 640, **hollow) -> np.ndarray:
    """Слои модели на высотах `heights`: (число слоёв, size, size), True — смола хотя бы на половине пикселя."""
    inp = SliceInput(
        node_id="m", verts=np.asarray(mesh.vertices, np.float32), faces=np.asarray(mesh.faces, np.uint32), **hollow
    )
    opts = SliceOpts(grey_level=0)  # яркость пикселя — ровно доля смолы в нём
    res = slice_plate([inp], np.asarray(heights), (size, size), (PX, PX), opts, detect_islands_flag=False)
    return np.stack([decode_encoded_layer(layer, (size, size)) > 127 for layer in res.layers])


def _edge_points(masks: np.ndarray, heights) -> np.ndarray:
    """Точки (x, y, z) на границе областей True — ровно между соседними пикселями."""
    out = []
    for mask, z in zip(masks, heights):
        n = len(mask) / 2.0
        r, c = np.nonzero(mask[:, 1:] != mask[:, :-1])
        out.append(np.column_stack([(c + 1 - n) * PX, (n - r - 0.5) * PX, np.full(len(r), z)]))
        r, c = np.nonzero(mask[1:] != mask[:-1])
        out.append(np.column_stack([(c + 0.5 - n) * PX, (n - r - 1) * PX, np.full(len(r), z)]))
    return np.vstack(out)


def _face_rows(mesh: trimesh.Trimesh) -> np.ndarray:
    """Каждая грань одним значением: одинаковым граням — одинаковое, как бы их ни обходили."""
    xyz = np.dtype([(axis, np.float64) for axis in "xyz"])
    tri = np.sort(np.ascontiguousarray(mesh.triangles).view(xyz)[..., 0], axis=1)
    return np.ascontiguousarray(tri).view(np.dtype((np.void, 72)))[:, 0]


def _check_wall(what: str, depth: np.ndarray, wall: float, voxel: float) -> None:
    """Стенка нигде не тоньше заданной; толще — только в углах, и то меньше чем на шаг вокселя."""
    lo, mid, hi, top = np.percentile(depth, (0, 50, 90, 100)) - wall
    assert lo > -0.06 and abs(mid) < 0.03 and hi < 0.06 and top < 0.6 * voxel, (
        f"{what}: стенка {wall}, а на деле от {lo + wall:.3f} до {top + wall:.3f}, середина {mid + wall:.3f}"
    )


def test_hollow_wall_is_exact() -> None:
    """Толщина стенки — заданная, а не «примерно, с точностью до вокселя»: и в слоях, и в запечённой сетке."""
    shapes = _hollow_shapes()
    for name in ("куб", "наклонный", "шар"):
        mesh, depth = shapes[name]
        top = mesh.bounds[1][2]
        for wall, voxel in ((2.0, 0.25), (2.0, 0.4), (1.2, 0.25), (1.2, 0.4)):
            what = f"{name}, воксель {voxel}"
            zs = top - np.array((wall - 0.04, wall + 0.04, wall + 0.6, wall + 3.3, 7.9, 11.3))
            solid = _layer_masks(mesh, zs)
            cavity = solid & ~_layer_masks(mesh, zs, hollow_wall_mm=wall, hollow_mode="inner", hollow_voxel_mm=voxel)
            assert not cavity[0].any(), f"{what}: потолок тоньше {wall} мм"
            assert name == "наклонный" or cavity[1].any(), f"{what}: потолок толще {wall} мм"
            _check_wall(f"слои, {what}", depth(_edge_points(cavity, zs)), wall, voxel)

            grid = build_sdf_hollow(mesh.vertices, mesh.faces, wall_mm=wall, voxel_mm=voxel)
            baked = grid.bake_hollow_mesh()
            kept = np.isin(_face_rows(mesh), _face_rows(baked))
            assert kept.all(), f"{what}: после «Запечь» от модели осталось граней: {kept.sum()} из {len(kept)}"
            inner = baked.submesh([~np.isin(_face_rows(baked), _face_rows(mesh))], append=True)
            _check_wall(f"запечено, {what}", depth(trimesh.sample.sample_surface(inner, 20000, seed=1)[0]), wall, voxel)
            assert baked.is_watertight and baked.is_winding_consistent, what
            gone = mesh.volume - baked.volume
            assert abs(gone / 1000.0 - grid.cavity_volume_ml()) < 0.01 * gone / 1000.0, (what, gone, grid.cavity_volume_ml())
    print("  [PASS] Hollow wall is exact")


def test_hollow_modes_are_exact() -> None:
    """«Наружу»: модель целиком становится полостью, оболочка — заданной толщины. «Сквозь дно»: дна нет, бока и верх есть."""
    shapes = _hollow_shapes()
    for name in ("куб", "наклонный", "шар"):
        mesh, depth = shapes[name]
        lo, hi = mesh.bounds[:, 2]
        for wall, voxel in ((2.0, 0.25), (1.2, 0.4)):
            what = f"наружу, {name}, воксель {voxel}"
            zs = np.array((lo - wall + 0.1, lo - 0.3, lo + 4.7, hi - 3.1, hi + 0.4))
            shell = _layer_masks(mesh, zs, hollow_wall_mm=wall, hollow_mode="outer", hollow_voxel_mm=voxel)
            solid = _layer_masks(mesh, zs)
            assert (shell & solid).mean() < 0.002, f"{what}: внутри осталась смола"
            _check_wall(f"слои, {what}", -depth(_edge_points(shell | solid, zs)), wall, voxel)
            baked = build_sdf_hollow(mesh.vertices, mesh.faces, wall_mm=wall, mode="outer", voxel_mm=voxel).bake_hollow_mesh()
            assert np.isin(_face_rows(mesh), _face_rows(baked)).all(), what
            outer = baked.submesh([~np.isin(_face_rows(baked), _face_rows(mesh))], append=True)
            _check_wall(f"запечено, {what}", -depth(trimesh.sample.sample_surface(outer, 20000, seed=1)[0]), wall, voxel)
            assert baked.is_watertight and baked.is_winding_consistent and baked.volume > 0, what

    for name in ("куб", "конус"):
        mesh, depth = shapes[name]
        lo, hi = mesh.bounds[:, 2]
        for wall, voxel in ((2.0, 0.25), (1.2, 0.4)):
            what = f"сквозь дно, {name}, воксель {voxel}"
            zs = np.array((lo + 0.03, lo + 0.2, lo + 1.1, hi - wall - 2.0, hi - wall - 0.04))
            hollow = _layer_masks(mesh, zs, hollow_wall_mm=wall, hollow_mode="bottom_through", hollow_voxel_mm=voxel)
            cavity = _layer_masks(mesh, zs) & ~hollow
            assert cavity.any(axis=(1, 2)).all(), what
            _check_wall(f"слои, {what}", depth(_edge_points(cavity, zs), floor=False), wall, voxel)
            baked = build_sdf_hollow(
                mesh.vertices, mesh.faces, wall_mm=wall, mode="bottom_through", voxel_mm=voxel
            ).bake_hollow_mesh()
            assert baked.is_watertight and baked.is_winding_consistent, what
            assert np.allclose(baked.bounds, mesh.bounds, atol=1e-6), what
            p = trimesh.sample.sample_surface(baked, 40000, seed=1)[0]
            p = p[np.abs(depth(p)) > 0.01]  # не на поверхности модели — значит, на стенке полости
            _check_wall(f"запечено, {what}", depth(p, floor=False), wall, voxel)
            assert (np.abs(_layer_masks(baked, zs) ^ hollow).mean(axis=(1, 2)) < 0.002).all(), what
    print("  [PASS] Hollow modes are exact")


def test_hollow_bake_matches_layers() -> None:
    """Запечённая модель печатается так же, как с настройкой: с наполнением, из частей, с узкой прорезью."""
    shapes = _hollow_shapes()
    side = [(-10, -7), (10, -7), (10, 7), (0.08, 7), (0.08, 1), (-0.08, 1), (-0.08, 7), (-10, 7)]
    slit = trimesh.creation.extrude_polygon(Polygon(side), 20.0)  # прорезь 0,16 мм — уже вокселя
    slit.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
    slit.apply_translation(-slit.bounds.mean(axis=0))

    def boxes(*parts) -> trimesh.Trimesh:
        made = []
        for size, at in parts:
            made.append(trimesh.creation.box(size))
            made[-1].apply_translation(at)
        return trimesh.util.concatenate(made)

    crossing = boxes(((22.0, 12.0, 14.0), (0.0, 0.0, 0.0)), ((9.3, 22.0, 9.1), (2.0, 1.0, 1.0)))
    touching = boxes(((11.0, 12.0, 14.0), (-5.5, 0.0, 0.0)), ((11.0, 12.0, 14.0), (5.5, 0.0, 0.0)))
    inside_out = crossing.copy()
    inside_out.invert()
    lattice = {p: InfillSpec(pattern=p, density_pct=25.0, wall_mm=0.8, angle_deg=20.0) for p in ("grid", "hive", "scaffold")}
    for what, mesh, mode, infill in (
        *((f"наполнение {p}, {name}", shapes[name][0], "inner", s) for p, s in lattice.items() for name in ("куб", "шар")),
        *((f"наполнение {p}, {mode}", shapes["куб"][0], mode, lattice[p])
          for p in ("grid", "scaffold") for mode in ("outer", "bottom_through")),
        ("крест-накрест", crossing, "inner", None),
        ("крест-накрест, наполнение", crossing, "inner", lattice["hive"]),
        ("крест-накрест, наружу", crossing, "outer", None),
        ("крест-накрест, сквозь дно", crossing, "bottom_through", None),
        ("впритык", touching, "inner", None),
        ("вывернутая", inside_out, "inner", None),
        ("прорезь", slit, "inner", None),
    ):
        lo, hi = mesh.bounds[:, 2]
        zs = np.linspace(lo + 0.11, hi - 0.13, 9)
        hollow = _layer_masks(mesh, zs, hollow_wall_mm=1.7, hollow_mode=mode, hollow_voxel_mm=0.4, infill=infill)
        baked = build_sdf_hollow(mesh.vertices, mesh.faces, wall_mm=1.7, mode=mode, voxel_mm=0.4).bake_hollow_mesh(infill)
        assert baked.is_watertight and baked.volume > 0, what
        wrong = (_layer_masks(baked, zs) ^ hollow).sum(axis=(1, 2)) / hollow.sum(axis=(1, 2))
        assert wrong.max() < 0.02, f"{what}: слои запечённой отличаются на {wrong.round(3)}"
        if what == "прорезь":
            p = _edge_points(_layer_masks(mesh, zs) & ~hollow, zs)
            gap = np.hypot(np.maximum(np.abs(p[:, 0]) - 0.08, 0.0), np.maximum(slit_floor(slit) - p[:, 2], 0.0))
            assert gap.min() > 1.7 - 0.06, f"от прорези до полости всего {gap.min():.2f} мм вместо 1,7"
        elif infill is None and mode == "inner":
            rooms = [cv2.connectedComponents(room.astype(np.uint8))[0] - 1 for room in _layer_masks(mesh, zs[3:6]) & ~hollow[3:6]]
            assert rooms == [1, 1, 1], f"{what}: полость разделена на части: {rooms}"
    print("  [PASS] Hollow bake matches layers")


def test_hollow_wall_around_sharp_pits() -> None:
    """Кончик острой ямки уже вокселя, но стенка до полости и от него — полная."""
    rng = np.random.default_rng(0)
    solid = m3d.Manifold.cube((26.0, 26.0, 26.0), True)
    pits = []  # кончик, глубина ямки
    for x in range(-9, 10, 4):
        for y in range(-9, 10, 4):
            deep = rng.uniform(1.0, 3.2)
            tip = np.array((x + rng.uniform(-0.3, 0.3), y + rng.uniform(-0.3, 0.3), 13.0 - deep))
            cone = m3d.Manifold.cylinder(deep, 0.0, 0.5, 14).rotate((0.0, 0.0, rng.uniform(0.0, 40.0)))
            solid -= cone.translate(tuple(tip))
            pits.append((tip, deep))
    made = solid.to_mesh64()
    mesh = trimesh.Trimesh(np.array(made.vert_properties)[:, :3], np.array(made.tri_verts), process=False)
    for wall, voxel in ((2.0, 0.4), (2.0, 0.25), (1.2, 0.4)):
        grid = build_sdf_hollow(mesh.vertices, mesh.faces, wall_mm=wall, voxel_mm=voxel)
        points = trimesh.sample.sample_surface(trimesh.Trimesh(*grid.void, process=False), 60000, seed=1)[0]
        for tip, deep in pits:
            # Самый конец ямки, где она уже 0,1 мм, в печати всё равно зарастает: стенка считается от места выше
            end = tip + (0.0, 0.0, 0.05 / 0.5 * deep)
            gap = np.linalg.norm(points - end, axis=1).min()
            assert gap > wall - 0.1, f"воксель {voxel}: от ямки глубиной {deep:.1f} до полости {gap:.2f} мм вместо {wall}"

    # То же «наружу»: пластинка тоньше вокселя тоже должна оказаться под оболочкой полной толщины
    body = m3d.Manifold.cube((14.0, 14.0, 8.0), True).translate((0.0, 0.0, -4.0))
    made = (body + m3d.Manifold.cube((9.0, 0.12, 10.0), True).rotate((0.0, 0.0, 25.0))).to_mesh64()
    mesh = trimesh.Trimesh(np.array(made.vert_properties)[:, :3], np.array(made.tri_verts), process=False)
    for wall, voxel in ((2.0, 0.25), (1.2, 0.4)):
        grid = build_sdf_hollow(mesh.vertices, mesh.faces, wall_mm=wall, mode="outer", voxel_mm=voxel)
        points = trimesh.sample.sample_surface(trimesh.Trimesh(*grid.shell, process=False), 20000, seed=1)[0]
        away = cKDTree(trimesh.sample.sample_surface(mesh, 200000, seed=2)[0]).query(points)[0]
        above = points[:, 2] > 1.0  # напротив пластинки
        assert abs(points[:, 2].max() - 5.0 - wall) < 0.05, f"над пластинкой {points[:, 2].max() - 5.0:.2f} мм вместо {wall}"
        assert wall - 0.06 < away[above].min() and np.median(away[above]) < wall + 0.08, (wall, voxel, away[above].min())
    print("  [PASS] Hollow wall around sharp pits and thin fins")


def slit_floor(slit: trimesh.Trimesh) -> float:
    """Высота дна прорези в проверочной модели."""
    return float(slit.vertices[np.abs(slit.vertices[:, 0]) < 1.0][:, 2].min())


def test_infill_solids_match_layers() -> None:
    """Наполнение, вырезанное телом для «Запечь», — то же самое, что рисуется в слоях, при любой плотности."""
    box = trimesh.creation.box((22.0, 19.0, 14.0))
    zs = np.linspace(-6.9, 6.93, 6)
    n = 460
    whole = _layer_masks(box, zs, n)
    xs, ys = (np.arange(n) + 0.5 - n / 2) * PX, (n / 2 - np.arange(n) - 0.5) * PX
    for pattern in ("grid", "hive", "scaffold"):
        for density, wall, angle in ((20, 0.8, 0), (25, 0.8, 20), (45, 0.4, -35), (75, 0.8, 10)):
            spec = InfillSpec(pattern=pattern, density_pct=density, wall_mm=wall, angle_deg=angle)
            what = f"{pattern} {density} %, рёбра {wall}, поворот {angle}"
            void = trimesh.Trimesh(*carve((box.vertices, box.faces), lattice=lattice_of(spec)), process=False)
            assert void.is_watertight and void.volume > 0, what
            want = whole & ~np.stack([infill_slice_mask(spec, z, xs, ys) for z in zs])
            wrong = (_layer_masks(void, zs, n) ^ want).sum(axis=(1, 2)) / whole.sum(axis=(1, 2))
            assert wrong.max() < 0.02, f"{what}: слои отличаются на {wrong.round(3)}"
    print("  [PASS] Infill solids match layers")


def test_hollow_bake_refuses_to_spoil() -> None:
    """Где полость не вырезать без порчи, «Запечь» отказывается, а отмена срабатывает сразу и не оставляет мусора."""
    a, b = trimesh.creation.box((22.0, 12.0, 14.0)), trimesh.creation.box((9.3, 22.0, 9.1))
    a.update_faces(a.face_normals[:, 0] > -0.5)  # у одной из двух пересекающихся частей нет стенки
    grid = build_sdf_hollow(*_plain(trimesh.util.concatenate([a, b])), wall_mm=1.7, voxel_mm=0.4)
    assert grid is not None, "в слоях полость есть и у дырявой модели"
    assert _refusal(grid) == "not_solid"

    ball = trimesh.creation.icosphere(6, 14.0)  # 82 тысячи граней: такое считается отдельным процессом
    grid = build_sdf_hollow(*_plain(ball), wall_mm=2.0, voxel_mm=0.4)
    assert _refusal(grid, InfillSpec(pattern="scaffold", density_pct=80.0, wall_mm=0.4)) == "too_dense"
    folders = Path(tempfile.gettempdir())
    before = set(folders.glob("resin_bake_*"))
    token = CancelToken()
    threading.Timer(0.3, token.cancel).start()
    start = time.perf_counter()
    try:
        grid.bake_hollow_mesh(InfillSpec(pattern="scaffold", density_pct=40.0, wall_mm=0.6), token)
    except RuntimeError as exc:
        assert "cancelled" in str(exc), exc
    else:
        raise AssertionError("«Стоп» не остановил запекание")
    assert time.perf_counter() - start < 2.0
    assert set(folders.glob("resin_bake_*")) <= before, "после отмены остались временные файлы"

    baked = grid.bake_hollow_mesh()
    assert np.isin(_face_rows(ball), _face_rows(baked)).all() and baked.is_watertight
    assert abs(baked.volume / 1000.0 - ball.volume / 1000.0 + grid.cavity_volume_ml()) < 0.05
    print("  [PASS] Hollow bake refuses to spoil the model")


def _plain(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    return np.array(mesh.vertices), np.array(mesh.faces)


def _refusal(grid, infill: InfillSpec | None = None) -> str:
    try:
        grid.bake_hollow_mesh(infill)
    except HollowBakeError as exc:
        return exc.reason
    return "запеклось"


def main() -> None:
    print("Running hollow suite...")
    t0 = time.perf_counter()
    test_hollow_wall_is_exact()
    test_hollow_modes_are_exact()
    test_hollow_wall_around_sharp_pits()
    test_infill_solids_match_layers()
    test_hollow_bake_matches_layers()
    test_hollow_bake_refuses_to_spoil()
    print(f"\nALL HOLLOW TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
