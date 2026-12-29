"""Сечение сеток плоскостью и закраска сечения. На этом стоят нарезка слоёв, полость и поиск мест под опоры.

Алгоритм (всё своё):
1. Для каждого слоя берём плоскость Z = середина слоя.
2. Находим треугольники, которые её пересекают, и считаем отрезки сечения.
   Отрезки направлены так, что материал слева (по нормали треугольника).
3. Растеризация «пролётами» (scanline): для каждой строки находим точки, где её
   пересекают отрезки, сортируем по X и по правилу ненулевой обмотки получаем
   залитые пролёты [x0, x1). Пересекающиеся оболочки (узоры поверх основы)
   складываются, дырки (обратный обход) вычитаются. Если нормали модели
   несогласованы — запасное правило чёт-нечёт.
4. Сглаживание: по вертикали строка делится на N подстрок, по горизонтали
   доля закрытия пикселя считается точно по координате края. Растр при этом
   остаётся в исходном разрешении — сглаживание почти ничего не стоит.
Саму нарезку стола ведёт `engine/raster_ops.slice_plate`, там же готовый слой сжимается.
"""
from __future__ import annotations

import os
from typing import Sequence

import cv2
import numpy as np

_EDGES = ((0, 1), (1, 2), (2, 0))


# ============================================================================ геометрия
def section_segments(tris: np.ndarray, z: float) -> np.ndarray:
    """Направленные отрезки сечения треугольников (n,3,3) плоскостью Z. Возвращает (m,2,2) в мм.

    Направление: материал слева (если смотреть сверху), т.е. вдоль Z × нормаль."""
    d = tris[:, :, 2] - z
    above = d > 0
    pts, crosses = [], []
    for a, b in _EDGES:
        c = above[:, a] != above[:, b]
        # считаем всегда от нижней вершины к верхней: у соседних треугольников общее ребро
        # даёт побитово одинаковую точку, и между отрезками не «проскакивают» строки растра
        low_a = d[:, a] < d[:, b]
        P = np.where(low_a[:, None], tris[:, a], tris[:, b])
        Q = np.where(low_a[:, None], tris[:, b], tris[:, a])
        dp, dq = P[:, 2] - z, Q[:, 2] - z
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(c, -dp / (dq - dp), 0.0)
        pts.append(P[:, :2] + (Q[:, :2] - P[:, :2]) * t[:, None])
        crosses.append(c)
    crosses = np.stack(crosses, axis=1)
    pts = np.stack(pts, axis=1)
    keep = crosses.sum(axis=1) == 2
    crosses, pts, t = crosses[keep], pts[keep], tris[keep]
    order = np.argsort(crosses, axis=1, kind="stable")[:, 1:]
    seg = np.take_along_axis(pts, order[:, :, None], axis=1)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    d = seg[:, 1] - seg[:, 0]
    flip = (d[:, 0] * -n[:, 1] + d[:, 1] * n[:, 0]) < 0
    seg[flip] = seg[flip][:, ::-1]
    return seg


# ============================================================================ растеризация
def scanline_crossings(seg_px: np.ndarray, n_rows: int, row_scale: int):
    """Пересечения отрезков (в пикселях) с подстроками.

    Подстрока k имеет центр y = (k + 0.5) / row_scale. Возвращает (sub_rows, x, weight)."""
    if len(seg_px) == 0:
        return None
    x0, y0 = seg_px[:, 0, 0], seg_px[:, 0, 1] * row_scale
    x1, y1 = seg_px[:, 1, 0], seg_px[:, 1, 1] * row_scale
    swap = y0 > y1
    weight = np.where(swap, -1, 1).astype(np.int32)
    x0, x1 = np.where(swap, x1, x0), np.where(swap, x0, x1)
    y0, y1 = np.where(swap, y1, y0), np.where(swap, y0, y1)
    total = n_rows * row_scale
    r_start = np.clip(np.ceil(y0 - 0.5), 0, total).astype(np.int64)
    r_end = np.clip(np.ceil(y1 - 0.5), 0, total).astype(np.int64)
    count = r_end - r_start
    ok = count > 0
    if not ok.any():
        return None
    x0, x1, y0, y1, r_start, count, weight = (a[ok] for a in (x0, x1, y0, y1, r_start, count, weight))
    seg = np.repeat(np.arange(len(count)), count)
    offs = np.cumsum(count) - count
    rows = r_start[seg] + (np.arange(seg.size) - offs[seg])
    xs = x0[seg] + (rows + 0.5 - y0[seg]) * ((x1 - x0) / (y1 - y0))[seg]
    return rows, xs, weight[seg]


def _spans(rows, xs, w, nonzero: bool):
    """Залитые пролёты по пересечениям: (sub_rows, xa, xb)."""
    order = np.lexsort((xs, rows))
    rows, xs, w = rows[order], xs[order], w[order]
    n = rows.size
    new_row = np.empty(n, bool)
    new_row[0] = True
    new_row[1:] = rows[1:] != rows[:-1]
    start_idx = np.maximum.accumulate(np.where(new_row, np.arange(n), 0))
    if nonzero:
        cs = np.cumsum(w)
        base = (cs - w)[start_idx]                    # обмотка перед первым пересечением строки
        filled = (cs - base) != 0                     # обмотка после пересечения i
    else:
        filled = ((np.arange(n) - start_idx) % 2) == 0   # нечётное число пересечений слева
    same_row = np.zeros(n, bool)
    same_row[:-1] = rows[1:] == rows[:-1]
    take = np.flatnonzero(filled & same_row)
    return rows[take], xs[take], xs[take + 1]


_LUT_BIN = np.zeros(256, np.uint8)
_LUT_BIN[1:128] = 255                    # счётчик > 0 (как int8) -> залито


def _lut(aa: int) -> np.ndarray:
    """Таблица «число закрытых подстрок -> яркость» (индекс — байт счётчика)."""
    t = np.zeros(256, np.uint8)
    k = np.arange(1, 128)
    t[1:128] = np.minimum(255, k * 255 // aa)
    return t


def _add_counts(arr_flat, idx, sign=1):
    """arr_flat[idx] += sign с учётом повторов (быстрее, чем np.add.at)."""
    if idx.size:
        u, c = np.unique(idx, return_counts=True)
        arr_flat[u] += (c if sign > 0 else -c).astype(arr_flat.dtype)


def _union_spans(objects_seg_px: Sequence, ch: int, aa: int):
    """Залитые пролёты всех тел слоя (ИЛИ).

    Каждое тело заливается по своей обмотке, и только потом пролёты складываются. Складывать сами обмотки нельзя:
    у тела, вывернутого наизнанку, она −1, у опоры +1, и там, где опора входит в модель, вышла бы пустота."""
    parts = []
    for item in objects_seg_px:
        seg, nonzero = item if isinstance(item, tuple) else (item, True)
        c = scanline_crossings(seg, ch, aa)
        if c is not None:
            parts.append(_spans(*c, nonzero=bool(nonzero)))
    if len(parts) < 2:
        return parts[0] if parts else (np.empty(0, np.int64), np.empty(0), np.empty(0))
    rows, xa, xb = (np.concatenate(p) for p in zip(*parts))
    one = np.ones(rows.size, np.int32)
    return _spans(np.concatenate([rows, rows]), np.concatenate([xa, xb]), np.concatenate([one, -one]), nonzero=True)


def rasterize_layer(objects_seg_px: Sequence, cw: int, ch: int, aa: int) -> np.ndarray:
    """Растеризует объекты (ИЛИ) в изображение (ch, cw) uint8 0..255.

    Элемент списка — отрезки (m,2,2) в пикселях области или пара (отрезки, nonzero: bool).
    aa — число подстрок на строку (1 = без сглаживания, края жёсткие)."""
    aa = max(1, int(aa))
    out = np.zeros((ch, cw), np.uint8)
    sub_rows, xa, xb = _union_spans(objects_seg_px, ch, aa)
    if not sub_rows.size:
        return out
    xa = np.clip(xa, 0, cw)
    xb = np.clip(xb, 0, cw)
    rows = sub_rows // aa
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    x_lo = max(0, int(np.floor(xa.min())))
    x_hi = min(cw, int(np.ceil(xb.max())) + 1)
    width = x_hi - x_lo
    stride = width + 1
    base = (rows - r0) * stride - x_lo
    if aa == 1:
        # жёсткие края: пиксель залит, если его центр внутри пролёта
        ja = np.ceil(xa - 0.5).astype(np.int64)
        jb = np.ceil(xb - 0.5).astype(np.int64)
        ok = jb > ja
        full = np.zeros((r1 - r0, stride), np.int8)
        _add_counts(full.reshape(-1), (base + ja)[ok], +1)
        _add_counts(full.reshape(-1), (base + jb)[ok], -1)
        np.cumsum(full, axis=1, dtype=np.int8, out=full)
        img = cv2.LUT(full[:, :width].view(np.uint8), _LUT_BIN)
    else:
        # целые пиксели — счётчиком подстрок (1 байт), дробные края — только там, где они есть
        ja = np.floor(xa).astype(np.int64)
        jb = np.floor(xb).astype(np.int64)
        fa, fb = xa - ja, xb - jb
        same = ja == jb
        full = np.zeros((r1 - r0, stride), np.int8)
        d = ~same & (jb > ja + 1)
        _add_counts(full.reshape(-1), (base + ja + 1)[d], +1)
        _add_counts(full.reshape(-1), (base + jb)[d], -1)
        np.cumsum(full, axis=1, dtype=np.int8, out=full)
        img_full = cv2.LUT(full.view(np.uint8), _lut(aa))      # яркость по таблице (OpenCV — быстро)
        ns = ~same
        e_idx = np.concatenate([(base + ja)[same], (base + ja)[ns], (base + jb)[ns]])
        e_val = np.concatenate([(xb - xa)[same], (1.0 - fa)[ns], fb[ns]])
        u, inv = np.unique(e_idx, return_inverse=True)
        part = np.bincount(inv.ravel(), e_val) * (255.0 / aa)
        flat = img_full.reshape(-1)
        flat[u] = np.clip(flat[u].astype(np.int32) + np.rint(part).astype(np.int32), 0, 255).astype(np.uint8)
        img = img_full[:, :width]
    out[r0:r1, x_lo:x_hi] = img
    return out


# ============================================================================ подготовка
def winding_consistent(vertices, faces) -> bool:
    """Согласованы ли нормали (каждое ребро пройдено соседями в разные стороны)."""
    try:
        import trimesh
        return bool(trimesh.Trimesh(vertices, faces, process=False).is_winding_consistent)
    except Exception:  # noqa: BLE001
        return False


class _Prepared:
    """Треугольники одного объекта, отсортированные по нижней точке."""

    def __init__(self, vertices, faces, nonzero: bool | None = None):
        tris = np.asarray(vertices, np.float64)[np.asarray(faces)]
        zmin = tris[:, :, 2].min(axis=1)
        zmax = tris[:, :, 2].max(axis=1)
        order = np.argsort(zmin)
        self.tris, self.zmin, self.zmax = tris[order], zmin[order], zmax[order]
        self.max_h = float((self.zmax - self.zmin).max())
        self.nonzero = winding_consistent(vertices, faces) if nonzero is None else nonzero

    def section(self, z):
        lo = np.searchsorted(self.zmin, z - self.max_h, "left")
        hi = np.searchsorted(self.zmin, z, "right")
        sub = slice(lo, hi)
        cand = self.zmax[sub] > z
        return section_segments(self.tris[sub][cand], z)


# ============================================================================ нагрузка на ПК
def default_workers() -> int:
    """Оставляем 2 ядра свободными, чтобы компьютер не «вставал» во время нарезки."""
    return max(1, min(8, (os.cpu_count() or 4) - 2))


