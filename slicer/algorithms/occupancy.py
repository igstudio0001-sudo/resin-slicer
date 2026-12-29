"""Заполненность модели по клеткам: где материал, а где воздух.

Нужна авто-опорам: по ней ищутся нависания и закрытые полости. Клетки закрашивает тот же растеризатор, что и слои.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .core import rasterize_layer

MAX_VOXELS = 60_000_000          # предел памяти: ~60 МБ на сетку


@dataclass
class Occupancy:
    occ: np.ndarray          # (nz, ny, nx) uint8 0/1 — заполненность вокселей
    x0: float                # мм: левая граница столбца 0
    y_top: float             # мм: верхняя граница строки 0
    z0: float                # мм: низ среза 0
    v: float                 # размер вокселя, мм

    def to_world(self, gx, gy, k):
        """Центр вокселя (gx, gy) и НИЗ среза k -> мм."""
        return (self.x0 + (np.asarray(gx) + 0.5) * self.v, self.y_top - (np.asarray(gy) + 0.5) * self.v,
                self.z0 + np.asarray(k) * self.v)

    def to_grid(self, x, y, z):
        """Точка в мм -> (столбец, строка, срез) — ближайший воксель (может быть вне сетки)."""
        return (int(math.floor((x - self.x0) / self.v)), int(math.floor((self.y_top - y) / self.v)),
                int(math.floor((z - self.z0) / self.v)))


def occupancy_grid(prepared, v: float, pad: int = 2) -> Occupancy:
    """Вокселизация объекта нашим растеризатором (срез по центру каждого слоя вокселей)."""
    tris = prepared.tris
    lo = tris.reshape(-1, 3).min(axis=0)
    hi = tris.reshape(-1, 3).max(axis=0)
    ext = hi - lo
    while (ext[0] / v + 2 * pad) * (ext[1] / v + 2 * pad) * (ext[2] / v + 1) > MAX_VOXELS:
        v *= 1.25
    nx, ny = int(math.ceil(ext[0] / v)) + 2 * pad, int(math.ceil(ext[1] / v)) + 2 * pad
    nz = max(1, int(math.ceil(ext[2] / v)))
    x0, y_top, z0 = lo[0] - pad * v, hi[1] + pad * v, lo[2]
    occ = np.zeros((nz, ny, nx), np.uint8)
    for k in range(nz):
        seg = prepared.section(z0 + (k + 0.5) * v)
        if not len(seg):
            continue
        sp = np.empty_like(seg)
        sp[..., 0] = (seg[..., 0] - x0) / v
        sp[..., 1] = (y_top - seg[..., 1]) / v
        occ[k] = rasterize_layer([(sp, prepared.nonzero)], nx, ny, 1) > 0
    return Occupancy(occ, x0, y_top, z0, v)
