"""Открытие файлов: каждый формат, который предлагает программа, и 3MF с его масштабом, местами деталей и единицами.

Образцы 3MF собираются здесь же по описанию формата, а не библиотекой, которая их потом читает.
"""
from __future__ import annotations

import itertools
import os
import sys
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh
from PySide6.QtWidgets import QApplication, QMessageBox

from slicer.model.profiles import ProfileStore
from slicer.ui.common.theme import apply_theme
from slicer.ui.shell.main_window import _MESH_EXTS, MainWindow

# --------------------------------------------------------------------------- образцы 3MF
_XMLNS = (
    'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02" '
    'xmlns:p="http://schemas.microsoft.com/3dmanufacturing/production/2015/06"'
)
_TYPES = (
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/></Types>'
)
_TRIANGLES = (
    (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4),
    (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
)  # fmt: skip


def box(oid: int, a: float, b: float, c: float) -> str:
    """Объект 3MF: коробка от нуля до (a, b, c)."""
    corners = ((0, 0, 0), (a, 0, 0), (a, b, 0), (0, b, 0), (0, 0, c), (a, 0, c), (a, b, c), (0, b, c))
    points = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in corners)
    faces = "".join(f'<triangle v1="{i}" v2="{j}" v3="{k}"/>' for i, j, k in _TRIANGLES)
    return (
        f'<object id="{oid}" type="model"><mesh><vertices>{points}</vertices>'
        f"<triangles>{faces}</triangles></mesh></object>"
    )


def group(oid: int, *components: str) -> str:
    return f'<object id="{oid}" type="model"><components>{"".join(components)}</components></object>'


def put(tag: str, oid: int, matrix: str = "", path: str = "") -> str:
    """`item` или `component`: какой объект и куда поставить."""
    return (
        f'<{tag} objectid="{oid}"'
        + (f' p:path="{path}"' if path else "")
        + (f' transform="{matrix}"' if matrix else "")
        + "/>"
    )


def move(x: float, y: float, z: float) -> str:
    return f"1 0 0 0 1 0 0 0 1 {x} {y} {z}"


def model(objects: str, build: str, unit: str = "millimeter") -> str:
    return f'<model unit="{unit}" {_XMLNS}><resources>{objects}</resources><build>{build}</build></model>'


def write_3mf(path: Path, main: str, **parts: str) -> Path:
    link = "http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"
    rels = '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">{}</Relationships>'
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", _TYPES)
        z.writestr("_rels/.rels", rels.format(f'<Relationship Target="/3D/3dmodel.model" Id="r0" Type="{link}"/>'))
        z.writestr("3D/3dmodel.model", main)
        for name, text in parts.items():
            z.writestr(f"3D/Objects/{name}.model", text)
    return path


B = box(1, 10, 20, 30)
TURN = "0 1 0 -1 0 0 0 0 1 {} {} {}".format  # четверть оборота вокруг Z: (x, y) становится (−y, x)
PART = "/3D/Objects/part.model"

# Что в файле и какие коробки обязаны получиться, в миллиметрах: (ближний угол, дальний угол)
CASES_3MF = {
    "просто": (model(B, put("item", 1)), {}, [((0, 0, 0), (10, 20, 30))]),
    "увеличен вдвое": (model(B, put("item", 1, "2 0 0 0 2 0 0 0 2 0 0 0")), {}, [((0, 0, 0), (20, 40, 60))]),
    "две детали рядом": (
        model(B, put("item", 1) + put("item", 1, move(50, 0, 0))),
        {},
        [((0, 0, 0), (10, 20, 30)), ((50, 0, 0), (60, 20, 30))],
    ),
    "повёрнут": (model(B, put("item", 1, TURN(5, 5, 0))), {}, [((-15, 5, 0), (5, 15, 30))]),
    "зеркало": (model(B, put("item", 1, "-1 0 0 0 1 0 0 0 1 0 0 0")), {}, [((-10, 0, 0), (0, 20, 30))]),
    "дюймы": (
        model(box(1, 1, 2, 3), put("item", 1) + put("item", 1, move(2, 0, 0)), "inch"),
        {},
        [((0, 0, 0), (25.4, 50.8, 76.2)), ((50.8, 0, 0), (76.2, 50.8, 76.2))],
    ),
    "сантиметры": (model(box(1, 1, 2, 3), put("item", 1), "centimeter"), {}, [((0, 0, 0), (10, 20, 30))]),
    "микроны": (model(box(1, 10000, 20000, 30000), put("item", 1), "micron"), {}, [((0, 0, 0), (10, 20, 30))]),
    "сборка": (
        model(B + group(2, put("component", 1), put("component", 1, move(0, 40, 0))), put("item", 2, TURN(100, 100, 5))),
        {},
        [((80, 100, 5), (100, 110, 35)), ((40, 100, 5), (60, 110, 35))],
    ),
    "детали в отдельном файле": (  # так сохраняют Bambu Studio и Orca
        model(
            group(3, put("component", 1, path=PART), put("component", 2, move(0, 0, 30), PART)),
            put("item", 3, move(128, 128, 0)),
        ),
        {"part": model(B + box(2, 6, 6, 12), "")},
        [((128, 128, 0), (138, 148, 30)), ((128, 128, 30), (134, 134, 42))],
    ),
    "объект не на столе": (model(B + box(7, 500, 500, 500), put("item", 1)), {}, [((0, 0, 0), (10, 20, 30))]),
}


# --------------------------------------------------------------------------- проверка
def open_file(win: MainWindow, path: Path):
    """Открыть файл как человек. Возвращает новую модель или None и текст предупреждения."""
    plate = win.project.active_plate()
    before = {n.node_id for n in plate.nodes}
    said: list[str] = []
    real = QMessageBox.warning
    QMessageBox.warning = staticmethod(lambda _parent, _title, text, *_: said.append(text))
    try:
        win.load_paths([str(path)])
        QApplication.processEvents()
    finally:
        QMessageBox.warning = real
    new = [n for n in plate.nodes if n.node_id not in before]
    assert len(new) <= 1, f"{path.name}: на столе появилось моделей: {len(new)}"
    return (new[0] if new else None), " ".join(said)


def check(win: MainWindow, path: Path, boxes) -> None:
    node, said = open_file(win, path)
    assert node is not None and not said, f"{path.name} не открылся: {said}"
    mesh = node.source_mesh
    want = np.array([c for lo, hi in boxes for c in itertools.product(*zip(lo, hi))], dtype=float)
    got = np.asarray(mesh.vertices, dtype=float)
    same = got.shape == want.shape and np.allclose(
        got[np.lexsort(np.round(got, 2).T)], want[np.lexsort(np.round(want, 2).T)], atol=1e-3
    )
    assert same, f"{path.name}: углы {got.min(0)}…{got.max(0)}, должны быть {want.min(0)}…{want.max(0)}"
    volume = sum(float(np.prod(np.subtract(hi, lo))) for lo, hi in boxes)
    assert abs(mesh.volume - volume) < 1e-3 * volume, f"{path.name}: объём {mesh.volume:.0f}, должен быть {volume:.0f}"


def test_every_offered_format(win: MainWindow, folder: Path) -> None:
    centred = [((-5, -10, -15), (5, 10, 15))]
    for ext in sorted(_MESH_EXTS):
        path = folder / f"коробка{ext}"
        if ext == ".3mf":
            check(win, write_3mf(path, model(B, put("item", 1))), [((0, 0, 0), (10, 20, 30))])
        else:
            trimesh.creation.box((10, 20, 30)).export(path)
            check(win, path, centred)

    # OBJ из двух материалов читается как сцена из двух частей
    lines, first = ["mtllib two.mtl"], 1
    for name, lo, hi in (("a", (0, 0, 0), (10, 20, 30)), ("b", (50, 0, 0), (60, 20, 30))):
        x, y, z = zip(lo, hi)
        corners = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
        lines += [f"o {name}"] + [f"v {x[i]} {y[j]} {z[k]}" for i, j, k in corners] + [f"usemtl {name}"]
        lines += [f"f {i + first} {j + first} {k + first}" for i, j, k in _TRIANGLES]
        first += 8
    (folder / "two.mtl").write_text("newmtl a\nKd 1 0 0\nnewmtl b\nKd 0 1 0\n")
    (folder / "two.obj").write_text("\n".join(lines))
    check(win, folder / "two.obj", [((0, 0, 0), (10, 20, 30)), ((50, 0, 0), (60, 20, 30))])


def test_3mf_keeps_size_and_places(win: MainWindow, folder: Path) -> None:
    wrong = []
    for name, (main, parts, boxes) in CASES_3MF.items():
        try:
            check(win, write_3mf(folder / f"{name}.3mf", main, **parts), boxes)
        except AssertionError as exc:
            wrong.append(str(exc))
    assert not wrong, f"неверно {len(wrong)} из {len(CASES_3MF)}:\n  " + "\n  ".join(wrong)


def test_bad_3mf_says_why(win: MainWindow, folder: Path) -> None:
    for name, main, word in (
        ("чужая единица", model(B, put("item", 1), "parsec"), "parsec"),
        ("пустой стол", model(B, ""), "нет"),
    ):
        node, said = open_file(win, write_3mf(folder / f"{name}.3mf", main))
        assert node is None and word in said, f"{name}: модель {node}, сказано «{said}»"


TESTS = [test_every_offered_format, test_3mf_keeps_size_and_places, test_bad_3mf_says_why]


def main(names: list[str]) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    failed = 0
    with tempfile.TemporaryDirectory() as td:
        win = MainWindow(profile_store=ProfileStore(Path(td) / "profiles"))
        win.show()
        app.processEvents()
        for test in TESTS:
            if names and test.__name__ not in names:
                continue
            try:
                test(win, Path(td))
                print(f"[PASS] {test.__name__}", flush=True)
            except AssertionError as exc:
                failed += 1
                print(f"[FAIL] {test.__name__}: {exc}", flush=True)
        win.project.mark_dirty(False)
        win.close()
    print("ALL OPEN FILE TESTS PASSED" if not failed else f"НЕ ПРОШЛО: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
