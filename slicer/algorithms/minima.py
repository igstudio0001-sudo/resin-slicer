"""Нижние точки выступов: места, с которых при печати начинаются «острова».

Идём по поверхности снизу вверх. Каждая местная нижняя точка открывает новый кусок; на какой-то
высоте он срастается с соседним. Пока не сросся — при печати он висит в воздухе. Разница высот
(от нижней точки до срастания) говорит, сколько миллиметров кусок печатался бы сам по себе.

Всё считается прямо по сетке, без нарезки: вершины стекают по рёбрам в свою нижнюю точку, а куски
затем объединяются по возрастанию высоты рёбер, которые их соединяют.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

FLAT_MM = 0.02          # донышко выступа: всё, что не выше этого от нижней точки
SAME_PLACE_MM = 0.3     # кончик ближе этого к другому держит то же самое место


@dataclass
class LowTip:
    pos: tuple            # точка на поверхности: середина донышка или самая нижняя точка, мм
    normal: tuple         # куда смотрит поверхность в этом месте (наружу)
    height: float         # сколько мм выступ идёт сам по себе, пока не срастётся с соседним куском


def _drain(z: np.ndarray, faces: np.ndarray):
    """Куда стекает каждая вершина: (номер нижней точки, рёбра)."""
    n = len(z)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = np.unique(e[:, 0] * np.int64(n) + e[:, 1])
    e = np.column_stack([e // n, e % n])
    e = e[e[:, 0] != e[:, 1]]
    by_rank = np.lexsort((np.arange(n), z))            # по высоте; ровные участки — по номеру
    rank = np.empty(n, np.int64)
    rank[by_rank] = np.arange(n)
    low = rank.copy()                                  # самый низкий сосед (или сама вершина)
    np.minimum.at(low, e[:, 0], rank[e[:, 1]])
    np.minimum.at(low, e[:, 1], rank[e[:, 0]])
    root = by_rank[low]
    while True:                                        # идём по цепочке до самого низа
        nxt = root[root]
        if np.array_equal(nxt, root):
            return root, e
        root = nxt


def _hanging(z, root, edges, lows, held, top, min_height):
    """[(нижняя вершина, сколько мм висит)] — куски, которые до срастания прошли не меньше min_height."""
    slot = np.full(len(z), -1, np.int64)
    slot[lows] = np.arange(len(lows))
    ra, rb = slot[root[edges[:, 0]]], slot[root[edges[:, 1]]]
    link = ra != rb
    a, b = np.minimum(ra[link], rb[link]), np.maximum(ra[link], rb[link])
    h = np.maximum(z[edges[link, 0]], z[edges[link, 1]])
    order = np.argsort(h, kind="stable")

    parent = list(range(len(lows)))
    bottom = z[lows].tolist()
    ok = held.tolist()
    found: list[tuple[int, float]] = []

    def up(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, s in zip(a[order].tolist(), b[order].tolist(), h[order].tolist()):
        i, j = up(i), up(j)
        if i == j:
            continue
        for c in (i, j):                               # до этой высоты каждый был сам по себе
            if not ok[c] and s - bottom[c] >= min_height:
                found.append((int(lows[c]), s - bottom[c]))
                ok[c] = True
        if bottom[j] < bottom[i]:                      # имя куска — его самая нижняя точка
            i, j = j, i
        parent[j] = i
        ok[i] = ok[i] or ok[j]
    for c in {up(i) for i in range(len(lows))}:
        if not ok[c] and top - bottom[c] >= min_height:
            found.append((int(lows[c]), top - bottom[c]))
    return found


def _contact(v, f, around, start, vi: int, normals, sgn: float):
    """Где держать выступ с нижней вершиной vi: (точка, нормаль) — середина донышка, если оно плоское."""
    z0 = v[vi, 2] + FLAT_MM
    seen, queue, flat = {vi}, [vi], set()
    while queue:
        c = queue.pop()
        for fi in around[start[c]:start[c + 1]].tolist():
            if fi in flat or v[f[fi], 2].max() > z0:
                continue
            flat.add(fi)
            for q in f[fi].tolist():
                if q not in seen:
                    seen.add(q)
                    queue.append(q)
    if flat:
        t = v[f[list(flat)]]
        area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        if area.sum() > 1e-9:
            c = (t.mean(axis=1) * area[:, None]).sum(axis=0) / area.sum()
            return c, np.array([0.0, 0.0, -1.0])
    # Острый кончик: смотрим по всем граням вокруг, иначе опора подошла бы к иголке сбоку
    fs = around[start[vi]:start[vi + 1]]
    t = v[f[fs]]
    here = np.argmax(f[fs] == vi, axis=1)
    k = np.arange(len(fs))
    e1, e2 = t[k, (here + 1) % 3] - v[vi], t[k, (here + 2) % 3] - v[vi]
    ln = np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1)
    ang = np.arccos(np.clip((e1 * e2).sum(axis=1) / np.maximum(ln, 1e-12), -1, 1))
    n = (normals[fs] * ang[:, None]).sum(axis=0) * sgn
    # Луч ровно через вершину задел бы сразу несколько граней — чуть отступаем внутрь
    return 0.96 * v[vi] + 0.04 * t.mean(axis=(0, 1)), n / max(float(np.linalg.norm(n)), 1e-12)


def find_low_tips(mesh, min_height: float = 0.2, supported=(), plate_z: float = 0.05, surf=None) -> list[LowTip]:
    """Выступы, которые печатались бы в воздухе не меньше min_height мм, снизу вверх.

    supported — [(номер грани, высота)] уже стоящих опор: выступ, который опора держит у самого
    низа (не выше min_height от нижней точки), не возвращается. Выступы у стола (ниже plate_z) —
    тоже. Дно ямок и части, утопленные в другую деталь, островов не дают и отбрасываются.
    """
    from .supports import _SurfaceZ

    faces = np.asarray(mesh.faces, np.int64)
    if not len(faces):
        return []
    # одинаковые по месту вершины — одна (в файлах с «рваной» сеткой у каждой грани свои)
    verts = np.asarray(mesh.vertices, float)
    _, first, inv = np.unique(np.round(verts, 5), axis=0, return_index=True, return_inverse=True)
    v, f = verts[first], inv.reshape(-1)[faces]
    z = v[:, 2]
    root, edges = _drain(z, f)
    used = np.unique(f)
    lows = np.unique(root[used])

    held = z[lows] <= plate_z                          # стоит на столе
    at = {int(r): i for i, r in enumerate(lows)}
    for fid, zt in supported:
        tri = f[fid]
        s = at[int(root[tri[np.argmin(z[tri])]])]
        held[s] |= zt <= z[lows[s]] + max(min_height, 0.05)
    found = _hanging(z, root, edges, lows, held, float(z[used].max()), min_height)
    if not found:
        return []

    surf = surf if surf is not None else _SurfaceZ(mesh)
    sgn = 1.0 if mesh.volume >= 0 else -1.0            # модель с вывернутыми гранями
    flat = f.reshape(-1)
    order = np.argsort(flat, kind="stable")
    around, start = order // 3, np.searchsorted(flat[order], np.arange(len(v) + 1))
    out = []
    for vi, height in found:
        p, n = _contact(v, f, around, start, vi, surf.normals, sgn)
        if n[2] >= 0:                                  # поверхность смотрит вверх — это дно ямки
            continue
        zs, nzs, _ = surf.hits_idx(float(p[0]), float(p[1]))
        near = np.abs(zs - p[2]) < 0.05 + FLAT_MM
        if not near.any():
            continue                                   # донышко кольцом: середина мимо модели
        p[2] = zs[near][np.argmin(zs[near])]
        # сколько тел накрывает место прямо под точкой: ноль — воздух
        if sgn * np.sign(nzs[zs > p[2] - 1e-4]).sum() > 0:
            continue
        out.append(LowTip(tuple(float(c) for c in p), tuple(float(c) for c in n), float(height)))
    out.sort(key=lambda t: t.pos[2])
    return out


def low_tip_supports(mesh, surf, params: dict, tips) -> list:
    """Опоры под выступы, которые висели бы в воздухе не меньше params["tips_h"] мм.

    tips — кончики уже выбранных и стоящих опор: то, что они держат, второй раз не подпирается."""
    from .supports import SupportPoint, fit_head

    stand = [tuple(float(c) for c in t) for t in tips]
    held = []
    for x, y, zt in stand:
        zs, _, fid = surf.hits_idx(x, y)
        if len(zs):
            j = int(np.argmin(np.abs(zs - zt)))
            if abs(zs[j] - zt) < 0.05:
                held.append((int(fid[j]), zt))
    out = []
    for t in find_low_tips(mesh, float(params["tips_h"]), held, surf=surf):
        if stand and np.linalg.norm(np.subtract(stand, t.pos), axis=1).min() < SAME_PLACE_MM:
            continue
        ok, land, head = fit_head(surf, t.pos, t.normal if params.get("adaptive") else None, params)
        if not ok:
            continue
        out.append(SupportPoint(t.pos, land, "auto", {"head": head} if head is not None else None))
        stand.append(t.pos)
    return out
