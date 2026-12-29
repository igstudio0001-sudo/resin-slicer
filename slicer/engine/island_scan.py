"""Поиск островов по отрезкам слоя, без разворачивания его в картинку.

Слой хранится сериями одинаковых пикселей. Светлая серия — это отрезок в строке, и для островов
достаточно знать, над какими отрезками нижнего слоя он лежит и каких соседей касается. Отрезков
в слое десятки тысяч, а пикселей на полном столе — десяток миллионов, поэтому так в разы быстрее.
"""
from __future__ import annotations

import os
import struct
import threading
import uuid
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from slicer.model.contracts import EncodedLayer, IslandHit

MIN_PX = 4  # пятно меньше — шум сглаживания на кромке (4 пикселя M3 Plus — около 0,005 мм²)
ON_PLATE_MM = 0.1  # начинается не выше — лежит на столе, первые слои прижаты к платформе
ISLAND_TRACK_MM = 0.5  # дольше не следим: всё, что висит столько, точно требует опоры
_WINDOW_PX = 48


class LayerRuns:
    """Светлые отрезки слоя: строка `row`, пиксели от `a` до `b` (не включая) в координатах экрана."""

    __slots__ = ("row", "a", "b", "span", "box")

    def __init__(self, row: np.ndarray, a: np.ndarray, b: np.ndarray, width: int) -> None:
        self.row, self.a, self.b = row, a, b
        self.span = int(width) + 2  # запас, чтобы конец строки не соприкасался с началом следующей
        self.box = (
            (int(a.min()), int(row[0]), int(b.max()), int(row[-1]) + 1) if row.size else (0, 0, 0, 0)
        )

    @classmethod
    def of(cls, layer: EncodedLayer, width: int, thresh: int) -> LayerRuns:
        x0, y0, w, h = (int(v) for v in layer.crop)
        none = np.empty(0, np.int64)
        if not layer.data_zlib or w <= 0 or h <= 0:
            return cls(none, none, none, width)
        raw = zlib.decompress(layer.data_zlib)
        if layer.encoding == "rle_u8_zlib":
            rh, rw, n = struct.unpack_from("<3I", raw, 0)
            if (rh, rw) != (h, w):
                raise ValueError(f"Слой {layer.layer_index}: размер картинки не совпадает с рамкой")
            end = np.cumsum(np.frombuffer(raw, "<u4", n, 12), dtype=np.int64)
            lit = np.frombuffer(raw, np.uint8, n, 12 + 4 * n) > thresh
            start = np.concatenate((none, [0], end[:-1]))[lit]
            end = end[lit]
        else:
            flat = np.frombuffer(raw, np.uint8, w * h) > thresh
            edge = np.flatnonzero(np.diff(flat.view(np.int8), prepend=0, append=0))
            start, end = edge[::2].astype(np.int64), edge[1::2].astype(np.int64)
        full = end > start
        start, end = start[full], end[full]
        if not start.size:
            return cls(none, none, none, width)
        gap = start[1:] != end[:-1]  # соседние серии разной яркости — один отрезок
        start, end = start[np.append(True, gap)], end[np.append(gap, True)]
        r0, r1 = start // w, (end - 1) // w
        many = r1 - r0 + 1
        if (many > 1).any():  # отрезок перешёл на следующие строки
            k = np.arange(int(many.sum())) - np.repeat(np.cumsum(many) - many, many)
            row = np.repeat(r0, many) + k
            a = np.where(k == 0, np.repeat(start - r0 * w, many), 0)
            b = np.where(k == np.repeat(many - 1, many), np.repeat(end - r1 * w, many), w)
        else:
            row, a, b = r0, start - r0 * w, end - r0 * w
        return cls(row + y0, a + x0, b + x0, width)

    def window(self, x0: int, y0: int, x1: int, y1: int) -> np.ndarray:
        """Кусок картинки слоя (bool)."""
        i, j = np.searchsorted(self.row, (y0, y1))
        a, b = np.maximum(self.a[i:j], x0) - x0, np.minimum(self.b[i:j], x1) - x0
        inside = b > a
        return _paint(self.row[i:j][inside] - y0, a[inside], b[inside], x1 - x0, y1 - y0)


def _paint(row: np.ndarray, a: np.ndarray, b: np.ndarray, w: int, h: int) -> np.ndarray:
    out = np.zeros(h * (w + 1), np.int8)
    out[row * (w + 1) + a] = 1
    out[row * (w + 1) + b] -= 1
    return np.cumsum(out, dtype=np.int8).reshape(h, w + 1)[:, :w].astype(bool)


def islands_in(cur: LayerRuns, below: LayerRuns) -> list[tuple[int, int, np.ndarray]]:
    """Куски слоя, которые нигде не лежат на слое ниже: `(x, y, маска в своей рамке)`."""
    if not cur.row.size:
        return []
    ka, kb = cur.row * cur.span + cur.a, cur.row * cur.span + cur.b
    if below.row.size:
        pa, pb = below.row * cur.span + below.a, below.row * cur.span + below.b
        j = np.searchsorted(pa, kb, "left") - 1
        loose = (j < 0) | (pb[np.maximum(j, 0)] <= ka)
    else:
        loose = np.ones(cur.row.size, dtype=bool)
    who = np.flatnonzero(loose)
    if not who.size:
        return []
    # Соседи в строках ниже и выше, включая касание углом
    src, dst = [], []
    for shift in (cur.span, -cur.span):
        lo = np.searchsorted(kb, ka[who] - 1 + shift, "right")
        hi = np.searchsorted(ka, kb[who] + 1 + shift, "left")
        many = np.maximum(hi - lo, 0)
        k = np.arange(int(many.sum())) - np.repeat(np.cumsum(many) - many, many)
        src.append(np.repeat(np.arange(who.size), many))
        dst.append(np.repeat(lo, many) + k)
    a, b = np.concatenate(src), np.concatenate(dst)
    free = loose[b]
    place = np.zeros(cur.row.size, np.int64)
    place[who] = np.arange(who.size)
    link = coo_matrix((np.ones(int(free.sum()), np.int8), (a[free], place[b[free]])), shape=(who.size, who.size))
    count, part = connected_components(link, directed=False)
    held = np.zeros(count, dtype=bool)
    held[part[a[~free]]] = True
    out = []
    order = np.argsort(part, kind="stable")
    first = np.searchsorted(part[order], np.arange(count + 1))
    for c in np.flatnonzero(~held):
        s = who[order[first[c] : first[c + 1]]]
        x0, y0, x1, y1 = int(cur.a[s].min()), int(cur.row[s[0]]), int(cur.b[s].max()), int(cur.row[s[-1]]) + 1
        out.append((x0, y0, _paint(cur.row[s] - y0, cur.a[s] - x0, cur.b[s] - x0, x1 - x0, y1 - y0)))
    out.sort(key=lambda t: (t[1], t[0]))
    return out


class _Tracker:
    """Следит, через сколько мм каждый остров срастётся с тем, что держится на детали или опорах."""

    def __init__(self) -> None:
        self.open: list[list] = []  # [остров, низ его слоя, x, y, маска его куска в этом слое]

    @staticmethod
    def bottom(layer: EncodedLayer) -> float:
        return float(layer.z_mm) - float(layer.layer_height_mm) / 2.0

    def add(self, hit: IslandHit, layer: EncodedLayer, x: int, y: int, mask: np.ndarray) -> None:
        self.open.append([hit, self.bottom(layer), x, y, mask])

    def step(self, layer: EncodedLayer, cur: LayerRuns, below: LayerRuns, pixel_mm2: float) -> None:
        """Перейти на слой выше: `cur` — его отрезки, `below` — отрезки слоя под ним."""
        now, before = self.bottom(layer), list(self.open)
        self.open = []
        for item in before:
            hit, start, x, y, region = item
            hit.float_mm = round(min(now - start, ISLAND_TRACK_MM), 4)
            hit.grown_mm2 = max(hit.grown_mm2, round(float(region.sum()) * pixel_mm2, 4))
            if now - start < ISLAND_TRACK_MM - 1e-6:
                grown = self._grow(cur, below, x, y, region, before)
                if grown is not None:
                    self.open.append([hit, start, *grown])

    @staticmethod
    def _grow(cur: LayerRuns, below: LayerRuns, ax: int, ay: int, region: np.ndarray, floating: list):
        """Кусок этого слоя, стоящий на `region`, или None — он сросся с деталью или кончился."""
        cx0, cy0, cx1, cy1 = cur.box
        rh, rw = region.shape
        pad = _WINDOW_PX
        while True:
            x0, y0 = max(cx0, ax - pad), max(cy0, ay - pad)
            x1, y1 = min(cx1, ax + rw + pad), min(cy1, ay + rh + pad)
            if x1 <= x0 or y1 <= y0:
                return None

            def place(mask: np.ndarray, mx: int, my: int) -> np.ndarray:
                out = np.zeros((y1 - y0, x1 - x0), dtype=bool)
                qx0, qy0 = max(x0, mx), max(y0, my)
                qx1, qy1 = min(x1, mx + mask.shape[1]), min(y1, my + mask.shape[0])
                if qx1 > qx0 and qy1 > qy0:
                    out[qy0 - y0 : qy1 - y0, qx0 - x0 : qx1 - x0] = mask[qy0 - my : qy1 - my, qx0 - mx : qx1 - mx]
                return out

            _, lab = cv2.connectedComponents(cur.window(x0, y0, x1, y1).astype(np.uint8), connectivity=8)
            on = np.unique(lab[place(region, ax, ay)])
            on = on[on > 0]
            if not len(on):
                return None
            comp = np.isin(lab, on)
            held = below.window(x0, y0, x1, y1)
            for _hit, _start, ox, oy, other in floating:  # соседний остров сам висит — он не держит
                held &= ~place(other, ox, oy)
            if (comp & held).any():
                return None
            edge = (
                (x0 > cx0 and comp[:, 0].any()) or (y0 > cy0 and comp[0].any())
                or (x1 < cx1 and comp[:, -1].any()) or (y1 < cy1 and comp[-1].any())
            )
            if not edge:
                ys, xs = np.flatnonzero(comp.any(axis=1)), np.flatnonzero(comp.any(axis=0))
                return x0 + int(xs[0]), y0 + int(ys[0]), comp[ys[0] : ys[-1] + 1, xs[0] : xs[-1] + 1].copy()
            pad *= 4  # кусок вышел за окно — смотрим шире


def scan_islands(
    layers: list[EncodedLayer],
    res_xy: tuple[int, int],
    pixel_mm: tuple[float, float],
    min_px: int = MIN_PX,
    lit_thresh: int = 127,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_flag: threading.Event | None = None,
) -> list[IslandHit]:
    """Все острова по слоям снизу вверх, у каждого — сколько мм он печатается сам по себе."""
    n = len(layers)
    if n < 2:
        return []
    W, H = int(res_xy[0]), int(res_xy[1])
    px, py = float(pixel_mm[0]), float(pixel_mm[1])

    def hit_of(layer: EncodedLayer, x: int, y: int, comp: np.ndarray) -> IslandHit:
        bh, bw = comp.shape
        # Самая глубокая точка внутри: у серпа или кольца середина рамки может быть мимо
        dist = cv2.distanceTransform(np.pad(comp.view(np.uint8), 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        sy, sx = np.unravel_index(int(np.argmax(dist)), dist.shape)
        count = int(comp.sum())
        return IslandHit(
            layer_index=int(layer.layer_index),
            z_mm=float(layer.z_mm),
            centroid_xy_mm=(
                round(float((x + int(sx) + 0.5 - W / 2.0) * px), 3),
                round(float((H / 2.0 - (y + int(sy) + 0.5)) * py), 3),
            ),
            area_mm2=round(float(count) * px * py, 4),
            pixel_count=count,
            bbox_px=(x, y, x + bw, y + bh),
            id=f"isl_{uuid.uuid4().hex[:8]}",
        )

    def chunk(rng: tuple[int, int]) -> list[IslandHit]:
        hits: list[IslandHit] = []
        floating = _Tracker()
        prev = LayerRuns.of(layers[rng[0] - 1], W, lit_thresh)
        for i in range(rng[0], n):
            if i >= rng[1] and not floating.open:
                break
            if cancel_flag is not None and cancel_flag.is_set():
                return hits
            layer = layers[i]
            below, prev = prev, LayerRuns.of(layer, W, lit_thresh)
            if floating.open:
                floating.step(layer, prev, below, px * py)
            # Дальше своего куска только досматриваем свои острова; лежащее на столе — не остров
            if i >= rng[1] or layer.z_mm - layer.layer_height_mm < ON_PLATE_MM - 1e-6:
                continue
            for x, y, comp in islands_in(prev, below):
                if int(comp.sum()) >= min_px:
                    hits.append(hit_of(layer, x, y, comp))
                    floating.add(hits[-1], layer, x, y, comp)
        for hit, _start, _x, _y, region in floating.open:  # модель кончилась раньше, чем он сросся
            hit.float_mm = ISLAND_TRACK_MM
            hit.grown_mm2 = max(hit.grown_mm2, round(float(region.sum()) * px * py, 4))
        return hits

    # Слои делятся на куски подряд, чтобы каждый распаковывался один раз
    workers = max(1, min(4, os.cpu_count() or 2))
    step = max(16, (n - 1) // (workers * 8) + 1)
    chunks = [(a, min(n, a + step)) for a in range(1, n, step)]
    found: list[IslandHit] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for rng, part in zip(chunks, pool.map(chunk, chunks)):
            found.extend(part)
            if progress_cb is not None:
                progress_cb(rng[1] / n, f"Checking islands {rng[1]}/{n}")
    return found


__all__ = ["ISLAND_TRACK_MM", "LayerRuns", "islands_in", "scan_islands"]
