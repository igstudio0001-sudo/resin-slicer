"""Проверки сетки: здоровье, ремонт без перестройки, перестройка четырёхугольниками с допуском 0,02 мм.

Запуск: python tests/algorithms/test_repair_and_quads.py (Python слайсера, из папки resin_slicer).
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import trimesh

from slicer.algorithms.mesh_health import mesh_health, needs_remesh
from slicer.algorithms.mesh_repair import winding_errors
from slicer.algorithms.quad_remesh import RayCaster, SurfaceDist
from slicer.engine.adapters import quad_remesh, repair_mesh
from slicer.ui.tools.repair.quad_obj import write_quad_obj

BALL = trimesh.creation.icosphere(4, 10)


def ball_with_holes() -> trimesh.Trimesh:
    m = BALL.copy()
    m.update_faces(np.arange(len(m.faces)) % 97 != 0)
    return m


def ball_with_mixed_normals() -> trimesh.Trimesh:
    f = BALL.faces.copy()
    f[::5] = f[::5, ::-1]
    return trimesh.Trimesh(BALL.vertices, f, process=False)


def hollow_box(wall: float) -> trimesh.Trimesh:
    inner = trimesh.creation.box((20 - 2 * wall,) * 3)
    inner.invert()
    return trimesh.util.concatenate([trimesh.creation.box((20, 20, 20)), inner])


def closed_quads(quads: np.ndarray) -> bool:
    """У каждого ребра ровно два четырёхугольника."""
    e = np.sort(np.vstack([quads[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1)
    return bool((np.unique(e, axis=0, return_counts=True)[1] == 2).all())


def test_health() -> None:
    """Целой сетке ремонт не советуют, дырявой и с нормалями вразнобой советуют."""
    assert not needs_remesh(mesh_health(trimesh.creation.box((20, 10, 6))))
    holed = mesh_health(ball_with_holes())
    assert holed["open_edges"] == 3 * -(-len(BALL.faces) // 97) and needs_remesh(holed), holed
    mixed = mesh_health(ball_with_mixed_normals())
    assert mixed["open_edges"] == 0 and not mixed["winding_ok"] and needs_remesh(mixed), mixed
    print("  [PASS] Mesh health")


def test_repair() -> None:
    """Ремонт разворачивает грани и закрывает дыры, вершины модели остаются на месте."""
    fixed, _ = repair_mesh(ball_with_mixed_normals())
    assert winding_errors(fixed.faces) == 0 and abs(fixed.volume - BALL.volume) < 1e-6
    assert set(map(tuple, fixed.vertices)) == set(map(tuple, BALL.vertices))
    fixed, rep = repair_mesh(ball_with_holes())
    assert mesh_health(fixed)["open_edges"] == 0 and rep["holes"] == -(-len(BALL.faces) // 97), rep
    assert set(map(tuple, BALL.vertices)) <= set(map(tuple, fixed.vertices))
    turned = trimesh.creation.box((10, 10, 10))
    turned.invert()
    assert turned.volume < 0 < repair_mesh(turned)[0].volume

    # Полость со стенкой толще 1 мм остаётся, тоньше — заливается; оболочка внутри нормалями наружу — тоже полость
    for wall, stays in ((3.0, True), (0.6, False)):
        void = (20 - 2 * wall) ** 3
        fixed, rep = repair_mesh(hollow_box(wall))
        assert abs(fixed.volume - (8000 - void if stays else 8000 + void)) < 1 and rep["cavities"] == int(stays), (wall, rep)
    both_out = trimesh.util.concatenate([trimesh.creation.box((20, 20, 20)), trimesh.creation.box((14, 14, 14))])
    assert abs(repair_mesh(both_out)[0].volume - (8000 - 14**3)) < 1
    print("  [PASS] Repair without remeshing")


def test_quads_keep_the_shape() -> None:
    """Одни четырёхугольники, замкнуто, поверхность не дальше 0,02 мм в обе стороны. Дырка трубки и полость целы."""
    shapes = {
        "куб": trimesh.creation.box((20, 10, 6)),
        "шар": trimesh.creation.icosphere(4, 5),
        "трубка": trimesh.creation.annulus(2, 5, 6),
        "тор": trimesh.creation.torus(6, 1.5),
    }
    built = {}
    for name, m in shapes.items():
        out, rep = quad_remesh(m, tol=0.02)
        quads = np.asarray(out.metadata["quads"])
        assert not len(out.metadata["quads_tris"]) and closed_quads(quads), name
        there = SurfaceDist(m.vertices, m.faces)(np.vstack([out.vertices, trimesh.sample.sample_surface(out, 20000, seed=1)[0]]))
        back = SurfaceDist(out.vertices, out.faces)(np.vstack([m.vertices, trimesh.sample.sample_surface(m, 20000, seed=2)[0]]))
        assert max(there.max(), back.max()) <= 0.0201 and rep["max_dev"] <= 0.0201, (name, there.max(), back.max(), rep)
        assert abs(out.volume - m.volume) < 0.01 * m.volume, (name, out.volume, m.volume)
        built[name] = out
    assert 2 * len(built["шар"].metadata["quads"]) < 0.5 * len(shapes["шар"].faces)  # ровные места укрупнены

    tube = built["трубка"]
    rays = RayCaster(np.asarray(tube.vertices), np.asarray(tube.faces), 2, np.asarray(tube.face_normals))
    line, _z, sign, _face = rays.cross(np.array([[1e-4, 2e-4], [3.5, 1e-4], [90.0, 0.0]]))  # в дырке, в стенке, мимо
    assert line.tolist() == [1, 1] and sorted(sign.tolist()) == [-1, 1], (line, sign)
    assert all(len(part) == 0 for part in rays.cross(np.array([[90.0, 0.0]])))

    assert abs(quad_remesh(hollow_box(3.0))[0].volume - (8000 - 14**3)) < 5
    closed, _ = quad_remesh(ball_with_holes(), tol=0.05)
    assert closed_quads(np.asarray(closed.metadata["quads"])) and not len(closed.metadata["quads_tris"])

    path = Path(tempfile.mkdtemp()) / "шар.obj"
    write_quad_obj([("шар", built["шар"], np.eye(4))], path)
    faces = [line.split()[1:] for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("f ")]
    assert len(faces) == len(built["шар"].metadata["quads"]) and all(len(f) == 4 for f in faces)
    # Читающая программа делит четырёхугольник на треугольники по своей диагонали, поэтому допуск шире
    assert abs(trimesh.load(path, force="mesh").volume / shapes["шар"].volume - 1) < 0.01
    print("  [PASS] Quads keep the shape")


def test_remesh_can_be_stopped() -> None:
    """«Стоп» прерывает перестройку на любом шаге и ничего не отдаёт."""

    class Stop:
        """Отмена, которая приходит на `after`-й проверке."""

        def __init__(self, after: int) -> None:
            self.left = after

        def is_set(self) -> bool:
            self.left -= 1
            return self.left < 0

    for after in (0, 1, 3, 10):
        assert quad_remesh(BALL, tol=0.02, cancel_flag=Stop(after)) is None, after
    assert quad_remesh(trimesh.creation.box((4, 4, 4)), cancel_flag=Stop(10**9)) is not None
    print("  [PASS] Remesh can be stopped")


def main() -> None:
    print("Running repair and quads suite...")
    t0 = time.perf_counter()
    test_health()
    test_repair()
    test_quads_keep_the_shape()
    test_remesh_can_be_stopped()
    print(f"\nALL REPAIR AND QUAD TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
