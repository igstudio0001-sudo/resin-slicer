"""Чтение файлов моделей.

STL, OBJ, PLY и OFF хранят готовые координаты. В 3MF иначе: сетка лежит отдельно, а её место, поворот, масштаб и
единицы измерения записаны рядом. Если взять одну сетку, деталь молча встанет не туда и не того размера.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

# Сколько миллиметров в каждой единице из описания формата 3MF
UNIT_MM = {"micron": 0.001, "millimeter": 1.0, "centimeter": 10.0, "inch": 25.4, "foot": 304.8, "meter": 1000.0}


def load_mesh(path: str | Path) -> trimesh.Trimesh:
    """Прочитать файл как одну сетку в миллиметрах, все детали на своих местах."""
    try:
        loaded = trimesh.load(str(path), process=True)
    except KeyError as exc:  # так trimesh отвечает на 3MF, где на стол ничего не поставлено
        raise ValueError("в файле нет треугольной сетки") from exc
    unit = getattr(loaded, "units", None)  # есть только у 3MF, у остальных форматов None
    if isinstance(loaded, trimesh.Scene):
        parts = []
        for node in loaded.graph.nodes_geometry:  # чего нет на сцене, того и в 3MF печатать не положено
            matrix, name = loaded.graph[node]
            part = loaded.geometry[name]
            if not isinstance(part, trimesh.Trimesh):
                continue
            if not np.array_equal(matrix, np.eye(4)):
                part = part.copy()
                part.apply_transform(matrix)
            parts.append(part)
        loaded = trimesh.util.concatenate(parts) if parts else None
    if not isinstance(loaded, trimesh.Trimesh) or len(loaded.faces) == 0:
        raise ValueError("в файле нет треугольной сетки")
    if unit:
        scale = UNIT_MM.get(unit.removesuffix("s"))
        if scale is None:
            raise ValueError(f"неизвестная единица измерения «{unit}»")
        if scale != 1.0:
            loaded.apply_scale(scale)
            loaded.units = "millimeter"
    return loaded
