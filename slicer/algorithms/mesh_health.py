"""Проверка «здоровья» сетки модели: нужна ли ей починка / перестройка.

Сама починка — mesh_repair.repair (без перестройки), перестройка с сохранением деталей —
quad_remesh.quad_remesh (сетка из четырёхугольников с допуском 0,02 мм).
"""
from __future__ import annotations

import trimesh


def _winding_errors(faces):
    from .mesh_repair import winding_errors
    return winding_errors(faces)


def mesh_health(mesh: trimesh.Trimesh) -> dict:
    """Насколько модель «здорова»: открытые края, несогласованные нормали, число оболочек."""
    from .mesh_repair import edge_table
    if len(mesh.faces):
        cnt = edge_table(mesh.faces)[3]
        open_edges = int((cnt == 1).sum())
        bad_edges = int((cnt > 2).sum())
    else:
        open_edges = bad_edges = 0
    return {"open_edges": open_edges, "nonmanifold_edges": bad_edges,
            "winding_ok": _winding_errors(mesh.faces) == 0,
            "watertight": bool(mesh.is_watertight)}


def needs_remesh(h: dict) -> bool:
    """Рекомендовать перестроение: есть открытые края (дыры) или нормали вразнобой.
    Рёбра, общие для 3+ граней (касающиеся куски), сами по себе печати не мешают."""
    return h["open_edges"] > 0 or not h["winding_ok"]
