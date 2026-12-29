"""Поддержки: где поставить опоры, что с ними делать после поворота модели, какие связать и слить в деревья.

Где ставить (своя реализация):
1. Модель вокселизируется (тем же растеризатором, что и при нарезке).
2. Идём снизу вверх. Срез k «держится» на срезе k-1, расширенном на то, что
   смола выдерживает без опоры (нависание положе заданного угла — не держится).
3. Неподдержанные места, которые не прикрыты уже поставленными опорами
   (радиус = половина шага), получают новые точки: по сетке с заданным шагом
   и минимум одну на каждый «остров».
4. Высота точки уточняется по настоящей поверхности модели, а под точкой
   ищется, на что опереться: стол (через плот) или сама модель.

Здесь опора — это точка (`SupportPoint`): кончик, место опоры на модель и наклон наконечника. Тело опоры, рафт и
правило 30 % у дренажных отверстий — в `engine/support_builder.py`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import trimesh

DEFAULTS = {
    "spacing": 3.0,          # шаг точек опоры, мм
    "angle": 45.0,           # нависание положе этого угла (от горизонтали) требует опоры
    "tip_d": 0.4,            # диаметр контакта с моделью, мм
    "tip_len": 2.0,          # длина контактного конуса, мм
    "pillar_d": 1.0,         # диаметр колонны, мм
    "foot_d": 2.5,           # диаметр пятки на плоту, мм
    "lift": 5.0,             # подъём модели над столом, мм
    "raft": True,
    "raft_h": 1.0,           # толщина плота, мм
    "voxel": 0.3,            # точность поиска мест, мм
    "min_gap": 1.0,          # если под точкой модель ближе — опора не нужна
    # размеры контакта, колонны и подошвы
    "contact_depth": 0.15,   # насколько контакт заходит в модель, мм
    "pillar_bottom_d": 1.0,  # диаметр колонны внизу (может расширяться книзу), мм
    "foot_h": 1.0,           # высота пятки, мм
    "raft_margin": 1.5,      # отступ плота от пяток, мм
    "raft_slope": 90.0,      # скос края плота, ° (90 — прямой край)
    # поперечные связи между колоннами
    "brace_auto": False,     # связывать все подходящие колонны автоматически
    "brace_d": 1.0,          # диаметр связи, мм
    "brace_start": 10.0,     # связи начинаются с этой высоты над столом, мм
    "brace_dz": 2.0,         # мин. шаг связи по высоте, мм
    "brace_xy": 30.0,        # макс. расстояние между связываемыми колоннами, мм
    # мини-опоры: короткая тонкая перемычка, где модель снизу совсем близко
    "mini": False,
    "mini_len": 3.0,         # зазор до модели снизу не больше этого — ставится мини-опора, мм
    "mini_d": 0.5,           # диаметр мини-опоры, мм
    # слияние в деревья
    "tree_r": 8.0,           # опоры не дальше этого от центра собираются в одно дерево, мм
    "tree_max": 4.0,         # опор в одном дереве, не больше
    "tree_angle": 35.0,      # ветка не круче этого угла от вертикали, °
    "tree_d": 1.6,           # диаметр ствола, мм
    "cavity": True,          # ставить авто-опоры и внутри закрытых полостей (в профилях — выкл.)
    "adaptive": False,       # авто-опоры с наклонным наконечником
    "tips_h": 0.0,           # подпирать выступы, висящие в воздухе не меньше этого, мм (0 — нет)
}
MINI_MIN_GAP = 0.3           # ещё ближе — опора не нужна (зазор зарастёт и так)


def gap_ok(gap: float, p: dict) -> bool:
    """Можно ли ставить опору, если модель снизу на расстоянии gap."""
    if p.get("mini"):
        return gap >= min(MINI_MIN_GAP, p["min_gap"])
    return gap >= p["min_gap"]


def is_mini(sp, p: dict) -> bool:
    """Эта опора (с моделью снизу) строится как мини-опора."""
    return bool(p.get("mini")) and sp.land is not None and sp.tip[2] - sp.land[2] <= p.get("mini_len", 3.0)


HEAD_MAX_TILT = 60.0          # адаптивная опора: наконечник не круче 60° от вертикали


def head_dir(sp):
    """Направление наконечника адаптивной опоры (от модели наружу, вниз), единичный вектор,
    или None — опора вертикальная. В opts["head"] — нормаль поверхности в точке контакта (наружу)."""
    h = (sp.opts or {}).get("head")
    if h is None:
        return None
    d = np.asarray(h, float)
    ln = np.linalg.norm(d)
    if ln < 1e-9:
        return None
    d = d / ln
    if d[2] > -1e-6:                                   # смотрит вбок или вверх — кладём на предел
        d = np.array([d[0], d[1], 0.0])
        d = d / (np.linalg.norm(d) or 1.0)
    hor = np.hypot(d[0], d[1])
    if hor < 1e-9:
        return None
    tilt = np.degrees(np.arctan2(hor, -d[2])) if d[2] < 0 else 90.0
    if tilt < 3.0:
        return None
    if tilt > HEAD_MAX_TILT:
        t = np.radians(HEAD_MAX_TILT)
        d = np.array([d[0] / hor * np.sin(t), d[1] / hor * np.sin(t), -np.cos(t)])
    return d


def head_end(sp, p):
    """Где кончается наконечник адаптивной опоры (отсюда вниз идёт колонна), или None."""
    d = head_dir(sp)
    if d is None:
        return None
    return np.asarray(sp.tip, float) + d * max(p.get("tip_len", 2.0), 1.0)


HEAD_TILTS = (1.0, 0.66, 0.33)   # если наконечник по нормали не помещается — выпрямляем шагами


def head_blocked(surf, tip, h) -> bool:
    """Наклонный наконечник от tip до h проходит сквозь модель (или его конец внутри неё)."""
    tip = np.asarray(tip, float)
    q = tip + np.linspace(0.25, 1.0, 6)[:, None] * (h - tip)
    who, zs, _ = surf.hits_many(q[:, :2])
    above = np.bincount(who[zs > q[who, 2] + 1e-3], minlength=len(q))
    return bool((above % 2 == 1).any())


def fit_head(surf, tip, normal, p: dict):
    """Адаптивная опора с контактом в tip: (ok, land, head).

    normal — нормаль поверхности в точке (наружу) или None. Наконечник идёт по нормали, но не
    круче HEAD_MAX_TILT; если он уходит в модель, упирается слишком близко в модель снизу или в
    стол — наклон уменьшается шагами вплоть до вертикального. head — что записать в
    opts["head"] (None — опора прямая); land — куда встаёт колонна (None — на стол).
    Где снизу близко модель и ставится мини-опора — опора прямая (мини-стерженёк вертикален)."""
    x, y, z = (float(c) for c in tip)
    ok_v, land_v = _land_for(surf, x, y, z, p)
    if normal is None:
        return ok_v, land_v, None
    mini = bool(p.get("mini")) and p.get("mini_len", 3.0)
    if ok_v and land_v is not None and mini and z - land_v[2] <= p.get("mini_len", 3.0):
        return ok_v, land_v, None
    n = np.asarray(normal, float)
    for t in HEAD_TILTS:
        d = n.copy()
        d[:2] *= t
        sp = SupportPoint((x, y, z), None, "auto", {"head": tuple(float(c) for c in d)})
        h = head_end(sp, p)
        if h is None:
            break                                       # поверхность почти горизонтальна — прямая
        if head_blocked(surf, (x, y, z), h):
            continue
        ok, land = _land_for(surf, float(h[0]), float(h[1]), float(h[2]), p)
        if not ok:
            continue
        if land is not None and mini and z - land[2] <= p.get("mini_len", 3.0):
            continue                                    # снизу близко — это место мини-опоры
        return True, land, sp.opts["head"]
    return ok_v, land_v, None


@dataclass
class SupportPoint:
    tip: tuple               # точка контакта с моделью (сверху), мм, координаты стола
    land: tuple | None       # точка опоры на модели снизу, либо None — опора на стол
    kind: str = "auto"       # "auto" — поставлена генератором, "manual" — руками
    opts: dict | None = None # свои размеры этой опоры поверх профиля: {"tip_d": .., "pillar_d": ..}


# ============================================================================ поиск точек
def faces_down(zs, nzs, i) -> bool:
    """Смотрит ли поверхность в пересечении i вниз (снизу воздух, сверху модель).
    Решает число стенок под точкой: чётное — под ней снаружи модели. Нормаль у вывернутых моделей
    смотрит не туда, ей верим, только если вертикаль прошла сквозь дыру (стенок нечётное число)."""
    if abs(nzs[i]) <= 0.05:
        return False
    if nzs[i] < 0 and count_walls(zs) % 2:
        return True
    return count_walls(zs[zs < zs[i] - 1e-4]) % 2 == 0


def count_walls(zs) -> int:
    """Число стенок на вертикали: на стыке двух граней она даёт два попадания в одну стенку."""
    return int(len(zs) and 1 + (np.diff(np.sort(zs)) > 1e-4).sum())


class _SurfaceZ:
    """Быстрый поиск высоты поверхности модели по вертикали в точке (x, y)."""

    def __init__(self, mesh: trimesh.Trimesh, cell: float | None = None):
        tris = np.asarray(mesh.vertices)[np.asarray(mesh.faces)]
        self.tris = tris
        self.normals = np.asarray(mesh.face_normals)
        self.nz = self.normals[:, 2]
        lo = tris[:, :, :2].min(axis=1)
        hi = tris[:, :, :2].max(axis=1)
        self.origin = lo.min(axis=0)
        # у частой сетки клетка мельче (меньше граней проверять на каждый запрос), лишь бы
        # одна грань не попадала в очень много клеток
        for self.cell in (0.5, 1.0, 2.0) if cell is None else (cell,):
            c0 = np.floor((lo - self.origin) / self.cell).astype(np.int64)
            c1 = np.floor((hi - self.origin) / self.cell).astype(np.int64)
            span = (c1 - c0 + 1)
            cnt = span[:, 0] * span[:, 1]
            if cnt.sum() <= 4 * len(tris):
                break
        self.ncx = int(c1[:, 0].max()) + 1
        idx = np.repeat(np.arange(len(tris)), cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cx = c0[idx, 0] + k % span[idx, 0]
        cy = c0[idx, 1] + k // span[idx, 0]
        key = cy * self.ncx + cx
        order = np.argsort(key, kind="stable")
        self.key, self.idx = key[order], idx[order]

    def hits(self, x, y):
        """Все пересечения вертикали (x, y) с моделью: (z, нормаль_z), отсортированы по z."""
        z, nz, _ = self.hits_idx(x, y)
        return z, nz

    def hits_idx(self, x, y):
        """То же + номера граней."""
        c = np.floor((np.array([x, y]) - self.origin) / self.cell).astype(np.int64)
        key = c[1] * self.ncx + c[0]
        a, b = np.searchsorted(self.key, [key, key + 1])
        cand = self.idx[a:b]
        if not len(cand):
            return np.empty(0), np.empty(0), np.empty(0, np.int64)
        t = self.tris[cand]
        p = np.array([x, y])
        v0, v1, v2 = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
        d = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
        ok = np.abs(d) > 1e-12
        d = np.where(ok, d, 1.0)                     # вертикальные грани (d≈0) отбрасываются ниже
        l0 = ((v1[:, 1] - v2[:, 1]) * (p[0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (p[1] - v2[:, 1])) / d
        l1 = ((v2[:, 1] - v0[:, 1]) * (p[0] - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (p[1] - v2[:, 1])) / d
        l2 = 1 - l0 - l1
        inside = ok & (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
        if not inside.any():
            return np.empty(0), np.empty(0), np.empty(0, np.int64)
        z = (l0 * t[:, 0, 2] + l1 * t[:, 1, 2] + l2 * t[:, 2, 2])[inside]
        nz = self.nz[cand][inside]
        o = np.argsort(z)
        return z[o], nz[o], cand[inside][o]

    def hits_many(self, xy, chunk: int = 1_000_000):
        """То же сразу для многих вертикалей (N, 2): (номер вертикали, z, номер грани) каждого пересечения.

        Порядок пересечений не определён. Во много раз быстрее, чем спрашивать по одной."""
        xy = np.asarray(xy, float).reshape(-1, 2)
        c = np.floor((xy - self.origin) / self.cell).astype(np.int64)
        key = c[:, 1] * self.ncx + c[:, 0]
        a = np.searchsorted(self.key, key)
        n = np.searchsorted(self.key, key + 1) - a
        who_all, z_all, face_all = [], [], []
        done = np.concatenate([[0], np.cumsum(n)])
        i = 0
        while i < len(xy):                           # порциями: граней под всеми точками может быть очень много
            j = max(i + 1, int(np.searchsorted(done, done[i] + chunk, side="right")) - 1)
            cnt = n[i:j]
            who = np.repeat(np.arange(i, j), cnt)
            cand = self.idx[np.arange(len(who)) + np.repeat(a[i:j] - (done[i:j] - done[i]), cnt)]
            t = self.tris[cand]
            px, py = xy[who, 0], xy[who, 1]
            v0, v1, v2 = t[:, 0, :2], t[:, 1, :2], t[:, 2, :2]
            d = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
            ok = np.abs(d) > 1e-12
            d = np.where(ok, d, 1.0)
            l0 = ((v1[:, 1] - v2[:, 1]) * (px - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (py - v2[:, 1])) / d
            l1 = ((v2[:, 1] - v0[:, 1]) * (px - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (py - v2[:, 1])) / d
            l2 = 1 - l0 - l1
            k = ok & (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
            who_all.append(who[k])
            z_all.append((l0 * t[:, 0, 2] + l1 * t[:, 1, 2] + l2 * t[:, 2, 2])[k])
            face_all.append(cand[k])
            i = j
        if not who_all:
            return np.empty(0, np.int64), np.empty(0), np.empty(0, np.int64)
        return np.concatenate(who_all), np.concatenate(z_all), np.concatenate(face_all)


def find_support_points(mesh: trimesh.Trimesh, params: dict | None = None, progress=None,
                        existing=None) -> list[SupportPoint]:
    """Новые точки опоры. existing — кончики уже стоящих опор (координаты стола): места,
    которые они держат, считаются поддержанными, и рядом с ними новые не ставятся."""
    from .core import _Prepared
    from .occupancy import occupancy_grid
    p = dict(DEFAULTS)
    p.update(params or {})
    prep = _Prepared(mesh.vertices, mesh.faces)
    g = occupancy_grid(prep, p["voxel"])
    occ, v = g.occ, g.v
    nz, ny, nx = occ.shape
    seeded = []
    for t in existing or ():
        gx, gy, k = g.to_grid(*t)
        seeded.append((gx, gy, k))
    # насколько срез может «вылезти» за нижний без опоры
    grow = max(1, int(math.ceil(1.0 / max(math.tan(math.radians(p["angle"])), 1e-3))))
    k_grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
    # то же через L срезов: на пологом скате (чуть положе угла) край за один срез уходит меньше,
    # чем на воксель, и по одному срезу его не видно — а за L срезов набегает
    L = 5
    grow_L = max(1, int(round(L / max(math.tan(math.radians(p["angle"])), 1e-3))))
    k_grow_L = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_L + 1, 2 * grow_L + 1))
    R = max(1, int(round(p["spacing"] / 2 / v)))          # радиус «зоны» одной опоры, вокселей
    # уже стоящие опоры держат круг радиусом в шаг: столько же «недосмотра» у края
    # допускает и обычная сетка. После увеличения модели промежутки растут — и туда
    # добавляются новые опоры (контакты при этом не увеличиваются)
    R_seed = max(1, int(math.ceil(p["spacing"] / v)))
    step = max(1, int(round(p["spacing"] / v)))
    cover_h = max(1, int(round(p["spacing"] / v)))        # опора держит область ещё столько срезов вверх
    pts = list(seeded)                                    # (gx, gy, k); сначала уже стоящие опоры
    island_pt = []                                        # точка держит новый «остров» (его нельзя убрать)
    prev = np.zeros((ny, nx), np.uint8)
    for k in range(nz):
        cur = occ[k]
        if progress and k % 20 == 0:
            progress(k, nz)
        if not cur.any():
            prev = cur
            continue
        unsup = cur & (1 - cv2.dilate(prev, k_grow))
        # острова: куски слоя, которые ничем не касаются слоя ниже — висят в воздухе
        isl = None
        if unsup.any():
            ncomp, lab = cv2.connectedComponents(cur, connectivity=8)
            touch = np.unique(lab[(prev > 0) & (cur > 0)])
            isl = (lab > 0) & ~np.isin(lab, touch)
        if k >= L:
            unsup |= cur & (1 - prev) & (1 - cv2.dilate(occ[k - L], k_grow_L))
        prev = cur
        if not unsup.any():
            continue
        cov = np.zeros((ny, nx), np.uint8)
        for i, (gx, gy, kk) in enumerate(pts):
            if -2 <= k - kk <= cover_h:
                cv2.circle(cov, (gx, gy), R_seed if i < len(seeded) else R, 1, -1)
        rem = unsup & (1 - cov)
        if not rem.any():
            continue
        # сетка точек со сдвигом в каждом слое, чтобы не ставить колонны строго в ряд
        off = (k * 7) % step
        gy_all, gx_all = np.nonzero(rem)
        on_grid = ((gx_all + off) % step == 0) & ((gy_all + off) % step == 0)
        layer = [(int(gx), int(gy)) for gx, gy in zip(gx_all[on_grid], gy_all[on_grid])]
        # что сетка не задела (узкие полоски вдоль края пологих нависаний, мелкие острова) —
        # обходим жадно: точка, круг радиусом в шаг убираем, следующая — так вдоль полоски
        # опоры идут с шагом, а не одна на весь контур
        left = rem.copy()
        for gx, gy in layer:
            cv2.circle(left, (gx, gy), step, 0, -1)
        ys, xs = np.nonzero(left)                      # np.nonzero — уже по строкам, слева направо
        for gx, gy in zip(xs.tolist(), ys.tolist()):
            if left[gy, gx]:
                layer.append((gx, gy))
                cv2.circle(left, (gx, gy), step, 0, -1)
        for gx, gy in layer:
            pts.append((gx, gy, k))
            island_pt.append(bool(isl is not None and isl[gy, gx]))
    # уточняем высоту и ищем опору снизу
    surf = _SurfaceZ(mesh)
    out, must = [], []
    for (gx, gy, k), is_isl in zip(pts[len(seeded):], island_pt):
        x, y, zg = g.to_world(gx, gy, k)
        zs, nzs, fids = surf.hits_idx(float(x), float(y))
        if not len(zs):
            continue
        # поверхность «смотрит вниз» и ближе всего к найденному срезу. Нормаль у вывернутых
        # моделей бывает перевёрнута — поэтому проверяем по заполненности: снизу пусто, сверху модель
        down = nzs < 0
        for j, zj in enumerate(zs):
            if not down[j]:
                a = g.to_grid(float(x), float(y), zj + v)
                b = g.to_grid(float(x), float(y), zj - v)
                if 0 <= a[2] < nz and 0 <= a[1] < ny and 0 <= a[0] < nx and occ[a[2], a[1], a[0]] and \
                        (b[2] < 0 or not occ[b[2], b[1], b[0]]):
                    down[j] = True
        if not down.any():
            continue
        cand = np.nonzero(down)[0]
        j = int(cand[np.argmin(np.abs(zs[cand] - zg))])
        z_tip = float(zs[j])
        if p.get("adaptive"):
            nrm = surf.normals[fids[j]]
            if nrm[2] > 0:                             # вывернутая нормаль (снизу воздух — значит, вниз)
                nrm = -nrm
            ok, land, head = fit_head(surf, (float(x), float(y), z_tip), nrm, p)
            if not ok:
                continue
            out.append(SupportPoint((float(x), float(y), z_tip), land, "auto",
                                    {"head": head} if head is not None else None))
            must.append(is_isl)
            continue
        below = zs[zs < z_tip - 1e-6]
        land = None
        if len(below):
            z_land = float(below.max())
            if not gap_ok(z_tip - z_land, p):
                continue
            land = (float(x), float(y), z_land)
        out.append(SupportPoint((float(x), float(y), z_tip), land))
        must.append(is_isl)
    out = thin_by_radius(out, p["spacing"], existing, must)
    if p.get("tips_h", 0.0) > 0:                       # тонкие выступы, которые сетка могла не увидеть
        from .minima import low_tip_supports
        out += low_tip_supports(mesh, surf, p, [s.tip for s in out] + list(existing or ()))
    if out and not p.get("cavity", True):
        inner = cavity_closed(g, [s.tip for s in out])
        out = [s for s, c in zip(out, inner) if not c]
    return out


RADIUS_TOL = 0.05        # соседняя опора на самом контуре круга — допустимо


def thin_by_radius(points, radius, existing=None, must=None):
    """Правило радиуса: две опоры не ближе radius (по прямой между контактами; на контуре — можно).
    Идём снизу вверх и оставляем точку, если в круге уже оставленных (и уже стоящих) её нет.
    Убранная точка всегда в пределах радиуса от оставленной — её место держит соседняя.
    Исключение — must: первая точка «острова» (кусок, висящий в воздухе). Без неё он упадёт
    в ванну, поэтому она остаётся, даже если рядом есть опора (например, ниже на другой детали)."""
    from scipy.spatial import cKDTree
    if not points:
        return []
    r = radius - RADIUS_TOL
    tips = np.array([s.tip for s in points], float)
    must = np.zeros(len(points), bool) if must is None else np.asarray(must, bool)
    order = np.r_[np.nonzero(must)[0], np.nonzero(~must)[0]]     # острова — первыми
    kept_xyz = [np.asarray(e, float) for e in (existing if existing is not None else [])]
    keep = np.zeros(len(points), bool)
    tree_ex = cKDTree(np.asarray(kept_xyz).reshape(-1, 3)) if kept_xyz else None
    tree = cKDTree(tips)
    for i in order:
        if not must[i]:
            if tree_ex is not None and tree_ex.query(tips[i], distance_upper_bound=r)[0] < r:
                continue
            near = tree.query_ball_point(tips[i], r)
            if any(keep[j] for j in near if j != i):
                continue
        keep[i] = True
    return [s for s, k in zip(points, keep) if k]


def cavity_closed(g, tips, coarse: int = 2) -> np.ndarray:
    """Какие точки контакта смотрят в закрытую полость модели (опора там окажется замурована).

    g — сетка заполненности модели (occupancy.Occupancy). Воздух вокруг модели «заливается» снаружи
    (связность по граням вокселей); полость — пустота, куда заливка не дошла. Сетка для этого
    огрубляется в coarse раз (щели уже ~0,6 мм считаются закрытыми — опору через них не достать)."""
    from scipy.ndimage import label
    tips = np.asarray(tips, float).reshape(-1, 3)
    out = np.zeros(len(tips), bool)
    if not len(tips):
        return out
    occ = g.occ
    c = max(1, int(coarse))
    nz, ny, nx = occ.shape
    pz, py, px = (-nz) % c, (-ny) % c, (-nx) % c
    o = np.pad(occ, ((0, pz), (0, py), (0, px)))
    o = o.reshape(o.shape[0] // c, c, o.shape[1] // c, c, o.shape[2] // c, c).max(axis=(1, 3, 5))
    o = np.pad(o, 1)                                   # пустая оболочка вокруг — это «снаружи»
    lab, _ = label(o == 0)
    outside = lab[0, 0, 0]
    for i, t in enumerate(tips):
        gx, gy, k = g.to_grid(t[0], t[1], t[2] - 0.05)
        cx, cy, ck = gx // c + 1, gy // c + 1, k // c + 1
        if not (0 <= ck < o.shape[0] and 0 <= cy < o.shape[1] and 0 <= cx < o.shape[2]):
            continue
        # первый пустой воксель под точкой (у самой поверхности огрублённый может быть занят)
        for kk in range(ck, max(-1, ck - 4), -1):
            if o[kk, cy, cx] == 0:
                out[i] = lab[kk, cy, cx] != outside
                break
    return out


# ============================================================================ перестройка
def _land_for(surf: _SurfaceZ, x: float, y: float, z_tip: float, p: dict):
    """Куда опирается опора с кончиком (x, y, z_tip): (ok, land). land None — на стол."""
    zs, _ = surf.hits(x, y)
    below = zs[zs < z_tip - 1e-3]
    if len(below):
        z_land = float(below.max())
        if not gap_ok(z_tip - z_land, p):
            return False, None
        return True, (x, y, z_land)
    base = p["raft_h"] if p["raft"] else 0.0
    return z_tip - base >= 1.0, None


def rebuild_points(mesh: trimesh.Trimesh, old: list[SupportPoint], params: dict | None = None,
                   regenerate: bool = True, progress=None, dedupe: bool = True):
    """Перестройка опор после поворота / масштаба / зеркала.

    old — прежние опоры, кончики уже пересчитаны в новое положение модели. Каждая опора
    остаётся там, где касалась модели; колонна строится заново вниз от этой точки.
    Убираются только кончики, которые теперь смотрят вверх, «повисли в воздухе» или упёрлись
    в модель слишком близко. Затем, если regenerate, новые авто-опоры ставятся туда, где после
    поворота / увеличения образовались неподдержанные места — контакты при этом не растут,
    добавляется количество. dedupe — убирать авто-опоры, которые стоят слишком тесно (модель
    уменьшили); при повороте и увеличении тесных пар не прибавляется, и все остаются на местах.
    Возвращает (опоры, сводка).
    """
    p = dict(DEFAULTS)
    p.update(params or {})
    surf = _SurfaceZ(mesh)
    kept, removed = [], {"up": 0, "air": 0, "close": 0, "dup": 0}
    gap = p["spacing"] * 0.4
    grid = {}                                          # быстрый поиск соседей
    # ручные первыми — при совпадении с авто-опорой остаётся ручная
    for sp in sorted(old, key=lambda s: s.kind != "manual"):
        x, y, z = (float(c) for c in sp.tip)
        zs, nzs = surf.hits(x, y)
        if not len(zs):
            removed["air"] += 1
            continue
        i = int(np.argmin(np.abs(zs - z)))
        if abs(zs[i] - z) > max(0.5, p["voxel"] * 2):
            removed["air"] += 1                       # на этой вертикали модели в точке больше нет
            continue
        if not faces_down(zs, nzs, i):
            removed["up"] += 1                         # поверхность смотрит вверх / стала вертикальной
            continue
        z_tip = float(zs[i])
        opts = sp.opts
        head = (opts or {}).get("head")
        if head is not None:                           # наклонный: проверяем заново, при нужде выпрямляем
            ok, land, head = fit_head(surf, (x, y, z_tip), head, p)
            opts = {k: v for k, v in opts.items() if k != "head"}
            if head is not None:
                opts["head"] = head
            opts = opts or None
        else:
            ok, land = _land_for(surf, x, y, z_tip, p)
        if not ok:
            removed["close"] += 1
            continue
        cell = (int(x // gap), int(y // gap), int(z_tip // gap))
        if sp.kind == "auto" and dedupe:
            near = [grid[(cell[0] + i, cell[1] + j, cell[2] + k)]
                    for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)
                    if (cell[0] + i, cell[1] + j, cell[2] + k) in grid]
            if any(np.linalg.norm(np.subtract(q, (x, y, z_tip))) < gap for lst in near for q in lst):
                removed["dup"] += 1                    # после уменьшения авто-опоры слиплись
                continue
        new = SupportPoint((x, y, z_tip), land, sp.kind, opts)
        kept.append(new)
        grid.setdefault(cell, []).append(new.tip)
    added = []
    if regenerate:
        added = find_support_points(mesh, p, progress=progress, existing=[s.tip for s in kept])
    return kept + added, {"kept": len(kept), "added": len(added), **removed}


# ============================================================================ колонны, связи, деревья
def _pillar_spans(points, p, skip=()):
    """Колонны на стол: индекс -> (x, y, z_низ_колонны, z_верх_колонны). skip — не считать
    (например, опоры, слитые в деревья)."""
    depth = p.get("contact_depth", 0.15)
    base_z = p["raft_h"] if p["raft"] else 0.0
    out = {}
    for i, s in enumerate(points):
        if s.land is not None or i in skip:
            continue
        h = head_end(s, p)
        if h is not None:                            # адаптивная: колонна идёт от конца наконечника
            out[i] = (float(h[0]), float(h[1]), base_z + min(p.get("foot_h", 1.0), (h[2] - base_z) * 0.2),
                      float(h[2]))
            continue
        x, y, zt = s.tip
        zt += depth
        length = zt - base_z
        tip = min(p["tip_len"], length * 0.4)
        foot = min(p.get("foot_h", 1.0), length * 0.2)
        out[i] = (x, y, base_z + foot, zt - tip)
    return out


def brace_pairs(points, params=None, only=None, skip=()) -> list[tuple[int, int]]:
    """Какие колонны связать: соседи по триангуляции не дальше brace_xy, из них — остовное дерево
    (каждая колонна связана хотя бы с одной, без лишних перемычек). only — ограничить индексами."""
    p = dict(DEFAULTS)
    p.update(params or {})
    spans = _pillar_spans(points, p, skip)
    z0 = (p["raft_h"] if p["raft"] else 0.0) + p["brace_start"]
    idx = [i for i, (x, y, zb, zt) in spans.items()
           if zt - max(z0, zb) >= p["brace_dz"] and (only is None or i in only)]
    if len(idx) < 2:
        return []
    xy = np.array([spans[i][:2] for i in idx])
    edges = set()
    if len(idx) == 2:
        edges.add((0, 1))
    else:
        try:
            from scipy.spatial import Delaunay
            tri = Delaunay(xy)
            for t in tri.simplices:
                for a, b in ((t[0], t[1]), (t[1], t[2]), (t[0], t[2])):
                    edges.add((min(a, b), max(a, b)))
        except Exception:                            # все на одной линии
            order = np.lexsort((xy[:, 1], xy[:, 0]))
            edges = {(min(a, b), max(a, b)) for a, b in zip(order[:-1], order[1:])}
    edges = [(a, b, float(np.linalg.norm(xy[a] - xy[b]))) for a, b in edges]
    edges = [e for e in edges if 0.05 < e[2] <= p["brace_xy"]]
    edges.sort(key=lambda e: e[2])
    parent = list(range(len(idx)))

    def root(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    out = []
    for a, b, _ in edges:                            # Краскал
        ra, rb = root(a), root(b)
        if ra != rb:
            parent[ra] = rb
            out.append((idx[a], idx[b]))
    return out


def tree_joint(points, p, group, spans=None):
    """Где сходятся ветки дерева: (x, y, z) или None, если ветки не помещаются под нужным углом.

    spans — готовые колонны (_pillar_spans): считать их заново для каждой группы долго."""
    if spans is None:
        spans = _pillar_spans(points, p)
    if any(i not in spans for i in group) or len(group) < 2:
        return None
    xy = np.array([spans[i][:2] for i in group])
    c = xy.mean(axis=0)
    t = np.tan(np.radians(max(5.0, min(80.0, p.get("tree_angle", 35.0)))))
    zj = min(spans[i][3] - np.linalg.norm(xy[k] - c) / t for k, i in enumerate(group))
    base_z = p["raft_h"] if p["raft"] else 0.0
    if zj - base_z < p.get("foot_h", 1.0) + 1.5:
        return None
    return float(c[0]), float(c[1]), float(zj)


def tree_groups(points, params=None, only=None, model=None) -> list[list[int]]:
    """Собрать колонны на стол в деревья: соседи в радиусе tree_r, до tree_max штук, ветки не
    круче tree_angle. model — сетка модели: ствол и ветки не должны её задевать."""
    p = dict(DEFAULTS)
    p.update(params or {})
    spans = _pillar_spans(points, p)
    idx = [i for i in spans if only is None or i in only]
    if len(idx) < 2:
        return []
    surf = _SurfaceZ(model) if model is not None else None
    base_z = p["raft_h"] if p["raft"] else 0.0
    r_tree = p.get("tree_r", 8.0)

    def clear(group):
        if surf is None:
            return True
        j = tree_joint(points, p, group, spans)
        if j is None:
            return False
        rt = p.get("tree_d", 1.6) / 2 + 0.3
        trunk = np.array(j[:2]) + np.array([(0, 0), (rt, 0), (-rt, 0), (0, rt), (0, -rt)])
        who, zs, _ = surf.hits_many(trunk)
        low = np.bincount(who, zs < j[2] + 0.2, len(trunk)) > 0
        if (low & (np.bincount(who, zs > base_z, len(trunk)) > 0)).any():
            return False
        tops = np.array([(spans[i][0], spans[i][1], spans[i][3]) for i in group])
        q = (np.array(j) + np.linspace(0.1, 0.9, 7)[:, None, None] * (tops - np.array(j))).reshape(-1, 3)
        who, zs, _ = surf.hits_many(q[:, :2])                             # ветки (по точкам)
        return not ((np.abs(zs - q[who, 2]) < 0.4) | (zs < q[who, 2])).any()

    xy = {i: np.array(spans[i][:2]) for i in idx}
    at = np.array([spans[i][:2] for i in idx])
    row = {i: n for n, i in enumerate(idx)}
    left = np.ones(len(idx), bool)                       # ещё не в дереве
    free = set(idx)
    groups = []
    for i in sorted(idx, key=lambda k: (spans[k][0], spans[k][1])):
        if i not in free:
            continue
        away = np.sqrt(((at - xy[i]) ** 2).sum(axis=1))
        near = sorted((away[n], idx[n]) for n in np.flatnonzero(left & (away <= 2 * r_tree)) if idx[n] != i)
        cand = [i] + [k for _d, k in near[: max(1, int(p.get("tree_max", 4))) - 1]]
        while len(cand) >= 2:
            c = np.mean([xy[k] for k in cand], axis=0)
            if all(np.linalg.norm(xy[k] - c) <= r_tree for k in cand) and tree_joint(points, p, cand, spans) \
                    and clear(cand):
                break
            cand = cand[:-1]
        if len(cand) >= 2:
            groups.append(sorted(cand))
            free -= set(cand)
            left[[row[k] for k in cand]] = False
    return groups
