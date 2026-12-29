"""Проверки нарезки по геометрии: объём слоёв, вырезы, острова на экране M3 Plus.

Запуск: python tests/algorithms/test_layers.py (Python слайсера, из папки resin_slicer).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import trimesh

from slicer.algorithms.core import rasterize_layer, section_segments
from slicer.engine import HoleSpec, SliceInput, SliceOpts, SliceResult, compute_z_schedule, slice_plate
from slicer.model.contracts import PrintSettings
from slicer.model.profiles import ProfileStore
from slicer.model.slice_data import decode_encoded_layer

PRINTER = ProfileStore().get_printer("anycubic_photon_m3_plus")


def cut(*meshes: trimesh.Trimesh, aa: int = 1, at: list[float] | None = None, **modifiers) -> SliceResult:
    """Нарезать сетки по 0,05 мм или только на высотах `at`. `modifiers` — полость, отверстия и вырезы первой из них."""
    settings = PrintSettings(layer_height_mm=0.05, aa_enabled=aa > 1, aa_level=aa)
    z, heights, exposures = compute_z_schedule(max(m.bounds[1][2] for m in meshes), settings)
    if at is not None:
        z, heights, exposures = np.array(at, dtype=np.float32), None, None
    parts = [
        SliceInput(
            f"m{i}", m.vertices.astype(np.float32), m.faces.astype(np.uint32),
            consistent_winding=bool(m.is_winding_consistent), **(modifiers if i == 0 else {}),
        )
        for i, m in enumerate(meshes)
    ]
    return slice_plate(
        parts, z, PRINTER.res_xy, PRINTER.pixel_mm, SliceOpts.from_settings(settings), layer_heights=heights, exposures=exposures
    )


def on_bed(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    mesh.apply_translation([*-mesh.bounds.mean(axis=0)[:2], -mesh.bounds[0][2]])
    return mesh


def close(got_ml: float, want_mm3: float, part: float, what: str) -> None:
    assert abs(got_ml * 1000.0 - want_mm3) <= part * want_mm3, f"{what}: {got_ml * 1000:.1f} мм³, ожидалось {want_mm3:.1f}"


def test_volume_of_layers() -> None:
    """Объём слоёв равен объёму тела: сплошного, с дыркой, с островом в дырке; пересечение тел считается один раз,
    и нормали вразнобой этому не мешают."""
    ring = trimesh.creation.annulus(r_min=10, r_max=20, height=10, sections=256)
    shapes = {
        "куб": (trimesh.creation.box((20, 20, 20)), 1),
        "шар": (trimesh.creation.icosphere(subdivisions=5, radius=15), 1),
        "шар со сглаживанием": (trimesh.creation.icosphere(subdivisions=5, radius=15), 4),
        "кольцо": (ring, 1),
        "остров в кольце": (trimesh.util.concatenate([ring, trimesh.creation.cylinder(radius=5, height=10, sections=256)]), 1),
        "тор": (trimesh.creation.torus(30, 8, major_sections=128, minor_sections=64), 1),
    }
    for name, (mesh, aa) in shapes.items():
        close(cut(on_bed(mesh), aa=aa).estimate.total_volume_ml, mesh.volume, 0.02, name)

    a = on_bed(trimesh.creation.box((20, 20, 10)))
    b = a.copy()
    b.apply_translation([10, 0, 0])
    close(cut(a, b, aa=2).estimate.total_volume_ml, 30 * 20 * 10, 0.02, "два пересекающихся бруска")
    close(cut(trimesh.util.concatenate([a, b])).estimate.total_volume_ml, 30 * 20 * 10, 0.02, "они же одной моделью")
    for m, way in ((a, -1), (b, 1)):
        half = np.flatnonzero(m.face_normals[:, 0] * way > 0.9)[:1]  # половина левой или правой стенки смотрит внутрь
        m.faces[half] = m.faces[half][:, ::-1]
        assert not m.is_winding_consistent
    close(cut(a, b, aa=2).estimate.total_volume_ml, 30 * 20 * 10, 0.02, "они же, нормали вразнобой")
    mixed = ring.copy()
    outer = np.flatnonzero((abs(ring.face_normals[:, 0]) > 0.3) & (np.linalg.norm(ring.triangles_center[:, :2], axis=1) > 15))
    mixed.faces[outer] = mixed.faces[outer][:, ::-1]  # наружная стенка смотрит внутрь, а дыра остаётся дырой
    assert len(outer) and not mixed.is_winding_consistent
    close(cut(on_bed(mixed)).estimate.total_volume_ml, ring.volume, 0.02, "кольцо, нормали вразнобой")
    print("  [PASS] Volume of layers matches geometry")


def test_inside_out_model_joins_others() -> None:
    """Вывернутая модель (все грани смотрят внутрь) режется как обычная: опора к ней прирастает, внахлёст с соседней
    моделью дыры нет, собственная полость остаётся пустой."""

    def box(size: tuple[float, float, float], at: tuple[float, float, float], out: bool = True) -> trimesh.Trimesh:
        m = trimesh.creation.box(size)
        m.apply_translation(at)
        return m if out else turned(m)

    def turned(m: trimesh.Trimesh) -> trimesh.Trimesh:
        m = m.copy()
        m.invert()
        return m

    def pin(x: float) -> trimesh.Trimesh:  # опора со стола, входит в модель на 0,3 мм
        m = trimesh.creation.cylinder(radius=0.5, height=5.3, sections=64)
        m.apply_translation([x, 0, 2.65])
        return m

    # высота -> сколько мм² залито: опоры, их вход в модель, модель, общая часть с соседней, соседняя
    want = {2.5: 1.57, 5.025: 400, 5.275: 400, 7.0: 400, 10.0: 650, 14.0: 650, 16.0: 400}

    def layers(*meshes: trimesh.Trimesh, aa: int) -> list[tuple]:
        return [(layer.crop, layer.data_zlib, layer.lit_px) for layer in cut(*meshes, aa=aa, at=list(want)).layers]

    solid = box((20, 20, 10), (0, 0, 10))
    hollow = trimesh.util.concatenate([solid, box((10, 10, 4), (0, 0, 10), out=False)])
    near = box((20, 20, 10), (10, 5, 13))  # общая с моделью часть 10 x 15 x 7 мм
    dot = PRINTER.pixel_mm[0] * PRINTER.pixel_mm[1]
    for aa in (1, 4):
        for name, model in (("сплошная", solid), ("с полостью", hollow)):
            good = layers(model, pin(-3), pin(3), near, aa=aa)
            for (z, area), (_crop, _data, lit) in zip(want.items(), good):
                area -= 50 if model is hollow and z == 10.0 else 0  # половину полости занимает соседняя модель
                assert abs(lit * dot - area) < 0.01 * area + 0.1, f"{name}, высота {z}: {lit * dot:.2f} мм² вместо {area}"
            for what, parts in {
                "модель": (turned(model), pin(-3), pin(3), near),
                "соседняя": (model, pin(-3), pin(3), turned(near)),
                "обе": (turned(model), pin(-3), pin(3), turned(near)),
            }.items():
                bad = [z for z, a, b in zip(want, good, layers(*parts, aa=aa)) if a != b]
                assert not bad, f"{name}, вывернута {what}, сглаживание {aa}: другие слои на высотах {bad}"

        # вывернута только одна деталь модели: опоры прирастают к обеим
        left, right = box((8, 8, 5), (-6, 0, 7.5)), box((8, 8, 5), (6, 0, 7.5))
        good = layers(trimesh.util.concatenate([left, right]), pin(-6), pin(6), aa=aa)
        assert layers(trimesh.util.concatenate([left, turned(right)]), pin(-6), pin(6), aa=aa) == good, f"одна деталь, {aa}"
    print("  [PASS] Inside-out model joins supports and other models")


def test_touching_bodies_have_no_seam() -> None:
    """Стык двух тел посередине пикселя залит целиком и со сглаживанием, даже если у одного нормали вразнобой."""
    mid = PRINTER.pixel_mm[0] / 2
    left, right = trimesh.creation.box((5, 5, 1)), trimesh.creation.box((5, 5, 1))
    left.apply_translation([mid - 2.5, 0, 0.5])
    right.apply_translation([mid + 2.5, 0, 0.5])
    mixed = right.copy()
    mixed.faces[0] = mixed.faces[0][::-1]
    assert not mixed.is_winding_consistent
    for name, other in (("обычные", right), ("нормали вразнобой", mixed)):
        for aa in (1, 4):
            middle = decode_encoded_layer(cut(left, other, aa=aa).layers[10], PRINTER.res_xy)[PRINTER.res_xy[1] // 2]
            lit = np.flatnonzero(middle)
            seam = int(middle[lit[0] + 2 : lit[-1] - 1].min())
            assert len(lit) > 250 and seam == 255, f"{name}, сглаживание {aa}: на стыке яркость {seam} из 255"
    print("  [PASS] Touching bodies leave no seam")


def test_bodies_on_top_of_each_other_make_one() -> None:
    """Слою всё равно, сколько тел закрывает одно место: край от второго тела не становится ярче, а две сотни тел друг
    на друге (рафт, колонны, распорки) не переполняют счётчик."""
    at = np.linspace(0.0, 2.0 * np.pi, 73)
    ring = np.column_stack([40.0 + 25.3 * np.cos(at), 40.0 + 25.3 * np.sin(at)])
    body = np.stack([ring[:-1], ring[1:]], axis=1)
    for aa in (1, 4):
        once = rasterize_layer([body], 80, 80, aa)
        assert once[40, 40] == 255
        for n in (2, 200):
            assert np.array_equal(rasterize_layer([body] * n, 80, 80, aa), once), f"тел {n}, сглаживание {aa}"
    print("  [PASS] Bodies on top of each other make one")


def test_neighbours_share_the_cut_point() -> None:
    """Точка на общем ребре у соседних треугольников одна и та же до последнего знака, контур слоя без щелей.
    Когда её считали с двух сторон, в щель проваливалась целая строка пикселей."""
    ball = trimesh.creation.icosphere(subdivisions=4, radius=15)
    for z in np.linspace(-14.9, 14.9, 40):
        points = section_segments(ball.triangles, float(z)).reshape(-1, 2)
        assert (np.unique(points, axis=0, return_counts=True)[1] == 2).all(), z
    print("  [PASS] Neighbours share the cut point")


def test_open_mesh_does_not_flood_the_layer() -> None:
    """Незамкнутый контур не заливает слой до края: у сетки с дырой в боку засвечено не больше целой."""
    box = on_bed(trimesh.creation.box((20, 20, 4)))
    far = [on_bed(trimesh.creation.box((2, 2, 4))) for _ in range(2)]  # по углам стола: слою есть куда заливаться
    far[0].apply_translation([60, 40, 0])
    far[1].apply_translation([-60, -40, 0])
    for turn in range(4):
        open_box = box.copy()
        side = np.flatnonzero(np.abs(open_box.face_normals[:, turn // 2]) > 0.9)[turn % 2 :: 2][:1]
        open_box.update_faces(np.isin(np.arange(len(box.faces)), side, invert=True))
        lit = cut(open_box, *far).estimate.total_volume_ml * 1000.0
        assert lit <= 1.02 * (1600.0 + 2 * 16.0), (turn, lit)
    print("  [PASS] Open mesh does not flood the layer")


def test_cuts_in_a_cube() -> None:
    """Полость, отверстия и вырез в кубе 20 мм убирают ровно свой объём."""
    cube = on_bed(trimesh.creation.box((20, 20, 20)))
    full = 20.0**3

    res = cut(cube, aa=2, hollow_wall_mm=2.0, hollow_mode="inner")
    close(res.estimate.total_volume_ml, full - 16.0**3, 0.04, "полость со стенкой 2 мм")

    through = HoleSpec((0, 0, 20), (0, 0, 1), diameter_mm=3.0, depth_mm=30.0)
    close(cut(cube, aa=4, holes=[through]).estimate.total_volume_ml, full - math.pi * 1.5**2 * 20, 0.01, "отверстие сверху вниз")

    across = HoleSpec((-10, 0, 10), (-1, 0, 0), diameter_mm=4.0, depth_mm=30.0)
    close(cut(cube, aa=4, holes=[across]).estimate.total_volume_ml, full - math.pi * 2.0**2 * 20, 0.02, "отверстие вбок")

    corner = trimesh.creation.box((6, 6, 6))
    corner.apply_translation([10, 10, 20])
    taken = full - 1000.0 * cut(cube, aa=2, negatives=[(corner.vertices, corner.faces)]).estimate.total_volume_ml
    assert abs(taken - (full - 1000.0 * cut(cube, aa=2).estimate.total_volume_ml) - 27.0) < 1.0, taken  # из куба вышло 3×3×3

    drain = HoleSpec((0, 0, 0), (0, 0, -1), diameter_mm=2.0, depth_mm=3.0)
    res = cut(cube, aa=2, hollow_wall_mm=2.0, hollow_mode="inner", holes=[drain])
    floor = decode_encoded_layer(res.layers[10], res.res_xy)  # слой на высоте 0,5 мм, в дне
    H, W = floor.shape
    assert floor[H // 2, W // 2] == 0 and floor[H // 2, W // 2 + 60] == 255, "отверстие проходит дно, рядом дно целое"
    print("  [PASS] Hollow, holes and a cut remove exactly their volume")


def test_islands_on_the_plate() -> None:
    """Остров — то, что начинается в воздухе. На столе, на столбике и на растущей стенке островов нет."""
    cube = on_bed(trimesh.creation.box((10, 10, 5)))
    assert cut(cube, aa=2).islands == []

    bar = trimesh.creation.box((4, 6, 2))
    bar.apply_translation([15, -8, 4])  # низ на высоте 3 мм
    (hit,) = cut(cube, bar, aa=2).islands
    x, y = hit.centroid_xy_mm
    assert abs(hit.z_mm - 3.0) <= 0.05 and abs(hit.area_mm2 - 24) < 1.0, hit
    assert abs(x - 15) < 0.1 and -9.1 < y < -6.9, hit  # место для опоры: по средней линии бруска, вдали от краёв
    assert hit.dangerous  # 24 мм² печатаются сами по себе

    post = trimesh.creation.box((1, 1, 3))
    post.apply_translation([15, -8, 1.5])
    assert cut(cube, bar, post, aa=2).islands == []

    cone = trimesh.creation.cone(8, 10)
    cone.apply_transform(trimesh.transformations.rotation_matrix(np.pi, [1, 0, 0]))
    cone.apply_translation([0, 0, 10 - cone.bounds[0][2]])  # остриём вниз на стержне
    rod = trimesh.creation.cylinder(0.6, 10.2)
    rod.apply_translation([0, 0, 5.1])
    assert cut(trimesh.util.concatenate([cone, rod]), aa=2).islands == []
    print("  [PASS] Islands on the plate")


def main() -> None:
    print("Running layers suite...")
    t0 = time.perf_counter()
    test_volume_of_layers()
    test_inside_out_model_joins_others()
    test_touching_bodies_have_no_seam()
    test_bodies_on_top_of_each_other_make_one()
    test_neighbours_share_the_cut_point()
    test_open_mesh_does_not_flood_the_layer()
    test_cuts_in_a_cube()
    test_islands_on_the_plate()
    print(f"\nALL LAYER TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
