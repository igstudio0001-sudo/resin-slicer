"""Экспорт Quad OBJ: модели стола четырёхугольниками, каждая — отдельным объектом файла."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PySide6.QtWidgets import QWidget

from slicer.engine.jobs import JobCancelled, JobManager
from slicer.model.contracts import CancelFlag
from slicer.model.scene import ModelNode
from slicer.ui.common.progress_dialog import ProgressDialog


def print_scale(node: ModelNode) -> list[float]:
    """Масштаб модели на столе: стенки и допуск меряются в размерах печати."""
    return [s / 100.0 for s in node.transform.scale_pct_xyz]


def export_quad_obj(
    parent: QWidget, engine: Any, jobs: JobManager, named: list[tuple[str, ModelNode]], path: str | Path, tol: float = 0.020
) -> str | None:
    """Записать модели `(имя, модель)` в `path` и сказать, сколько там чего; `None` — экспорт отменили.

    Сетка, у которой своих четырёхугольников нет, перестраивается в фоне с допуском `tol` — только для файла,
    модель на столе остаётся прежней.
    """
    todo = [(name, n.source_mesh, n.world_matrix_f64().copy(), print_scale(n), n.own_cavity) for name, n in named]

    def work(progress_cb, cancel_flag) -> str:
        parts = []
        for i, (name, mesh, matrix, scale, keep_thin) in enumerate(todo):
            if not _has_quads(mesh):
                prefix = f"{name}: " if len(todo) > 1 else ""
                rebuilt = engine.quad_remesh(
                    trimesh.Trimesh(np.array(mesh.vertices), np.array(mesh.faces), process=False),
                    tol=tol,
                    progress_cb=lambda f, what, i=i, prefix=prefix: progress_cb(0.95 * (i + f) / len(todo), prefix + what),
                    cancel_flag=cancel_flag,
                    scale=scale,
                    keep_thin=keep_thin,
                )
                if rebuilt is None:
                    raise JobCancelled
                mesh = rebuilt[0]
            parts.append((name, mesh, matrix))
        progress_cb(0.95, "Запись файла")
        return write_quad_obj(parts, path, cancel_flag)

    return ProgressDialog("Экспорт Quad OBJ", parent).run(jobs, work)


def write_quad_obj(
    parts: list[tuple[str, trimesh.Trimesh, np.ndarray]], path: str | Path, cancel_flag: CancelFlag | None = None
) -> str:
    """Записать `(имя, сетка, положение на столе)` в OBJ. Файл появляется целиком: при сбое и отмене цел прежний."""
    out_path = Path(path)
    draft = out_path.with_name(out_path.name + ".tmp")
    quads = triangles = 0
    first = 1  # номер первой вершины модели: в OBJ они считаются с единицы и подряд через весь файл
    try:
        with open(draft, "w", encoding="utf-8") as f:
            f.write("# resin_slicer v2 quad OBJ export\n")
            for name, mesh, matrix in parts:
                verts = np.asarray(mesh.vertices, np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
                polys = [mesh.faces]
                if _has_quads(mesh):
                    polys = [mesh.metadata["quads"], np.reshape(mesh.metadata["quads_tris"], (-1, 3))]
                    quads += len(polys[0])
                triangles += len(polys[-1])
                f.write(f"o {name}\n")
                f.writelines(f"v {x:.6f} {y:.6f} {z:.6f}\n" for x, y, z in verts)
                step = -1 if np.linalg.det(matrix[:3, :3]) < 0.0 else 1  # отражённую модель обходим наоборот
                for poly in polys:
                    corners = (np.asarray(poly, np.int64)[:, ::step] + first).tolist()
                    f.writelines(f"f {' '.join(map(str, row))}\n" for row in corners)
                first += len(verts)
        if cancel_flag is not None and cancel_flag.is_set():
            raise JobCancelled
        draft.replace(out_path)
    finally:
        draft.unlink(missing_ok=True)
    return f"{quads} четырёхугольников, {triangles} треугольников"


def _has_quads(mesh: trimesh.Trimesh) -> bool:
    """После Quad Remesh сетка помнит свои четырёхугольники, и пока её вершины те же, они годятся."""
    return mesh.metadata.get("quads") is not None and mesh.metadata.get("quads_nv") == len(mesh.vertices)
