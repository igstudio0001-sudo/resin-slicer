"""Перестроение сетки: как можно меньше граней при сохранении всех деталей + четырёхугольники.

Как работает:
1. Модель ремонтируется без перестройки (mesh_repair.repair): нормали наружу, полость со
   стенкой тоньше 1 мм заливается, дыры закрыты. Сквозные отверстия остаются отверстиями.
2. Упрощение с гарантией точности (simplify.simplify): рёбра схлопываются только там, где
   поверхность после этого остаётся в пределах допуска (0,020 мм или половина пикселя) —
   и новые грани не дальше допуска от исходной поверхности, и вся исходная поверхность
   (контрольные точки с шагом 0,25 мм + все вершины) не дальше допуска от новой. Ровные места
   становятся крупными гранями, узор и острые рёбра остаются как были.
3. Треугольники попарно склеиваются в четырёхугольники (simplify.pair_quads) — форма при
   этом не меняется. Где пару найти нельзя (единицы на модель), остаётся треугольник.
"""
from __future__ import annotations

import numpy as np
import trimesh

DEFAULT_TOL = 0.020


# ============================================================================ лучи вдоль оси
class RayCaster:
    """Пересечения прямых, параллельных оси axis, с сеткой. Для пачки прямых сразу."""

    def __init__(self, V: np.ndarray, F: np.ndarray, axis: int, normals: np.ndarray, max_entries: int = 12_000_000):
        self.a = axis
        self.b, self.c = [(1, 2), (2, 0), (0, 1)][axis]
        tri = V[F]
        self.P = tri[:, :, [self.b, self.c]]            # треугольники в плоскости, поперёк оси
        self.T = tri[:, :, axis]
        self.sign = -np.sign(normals[:, axis])          # входим в модель (+1) / выходим (-1)
        self.N = normals
        lo = self.P.min(axis=1)
        hi = self.P.max(axis=1)
        self.origin = lo.min(axis=0) - 1e-6
        # размер корзины: чтобы записей было не слишком много
        cell = 0.25
        while True:
            c0 = np.floor((lo - self.origin) / cell).astype(np.int64)
            c1 = np.floor((hi - self.origin) / cell).astype(np.int64)
            span = c1 - c0 + 1
            cnt = span[:, 0] * span[:, 1]
            if cnt.sum() < max_entries or cell > 8:
                break
            cell *= 1.5
        self.cell = cell
        self.ncx = int(c1[:, 0].max()) + 2
        idx = np.repeat(np.arange(len(F)), cnt)
        k = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        cx = c0[idx, 0] + k % span[idx, 0]
        cy = c0[idx, 1] + k // span[idx, 0]
        key = cy * self.ncx + cx
        o = np.argsort(key, kind="stable")
        self.key, self.idx = key[o], idx[o]

    def cross(self, q: np.ndarray, chunk: int = 4_000_000):
        """q (N,2) — прямые (координаты поперёк оси). Возвращает (номер прямой, t вдоль оси,
        знак: +1 вход, -1 выход, номер грани), отсортировано по (прямая, t)."""
        out_l, out_t, out_s, out_f = [], [], [], []
        c = np.floor((q - self.origin) / self.cell).astype(np.int64)
        valid = (c[:, 0] >= 0) & (c[:, 1] >= 0) & (c[:, 0] < self.ncx)
        key = c[:, 1] * self.ncx + c[:, 0]
        a = np.searchsorted(self.key, key)
        b = np.searchsorted(self.key, key + 1)
        n = np.where(valid, b - a, 0)
        starts = np.cumsum(n) - n
        total = int(n.sum())
        pos = 0
        lines = np.arange(len(q))
        while pos < len(q):
            # кусок прямых, у которых в сумме не больше chunk кандидатов
            end = int(np.searchsorted(starts, starts[pos] + chunk, side="right"))
            end = max(end, pos + 1)
            sl = slice(pos, end)
            nn = n[sl]
            if nn.sum() == 0:
                pos = end
                continue
            li = np.repeat(lines[sl], nn)
            off = np.arange(nn.sum()) - np.repeat(np.cumsum(nn) - nn, nn)
            fi = self.idx[np.repeat(a[sl], nn) + off]
            P = self.P[fi]
            x, y = q[li, 0], q[li, 1]
            v0, v1, v2 = P[:, 0], P[:, 1], P[:, 2]
            d = (v1[:, 1] - v2[:, 1]) * (v0[:, 0] - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (v0[:, 1] - v2[:, 1])
            ok = np.abs(d) > 1e-14
            d = np.where(ok, d, 1.0)
            l0 = ((v1[:, 1] - v2[:, 1]) * (x - v2[:, 0]) + (v2[:, 0] - v1[:, 0]) * (y - v2[:, 1])) / d
            l1 = ((v2[:, 1] - v0[:, 1]) * (x - v2[:, 0]) + (v0[:, 0] - v2[:, 0]) * (y - v2[:, 1])) / d
            l2 = 1 - l0 - l1
            hit = ok & (l0 >= 0) & (l1 >= 0) & (l2 >= 0)
            T = self.T[fi[hit]]
            t = l0[hit] * T[:, 0] + l1[hit] * T[:, 1] + l2[hit] * T[:, 2]
            out_l.append(li[hit])
            out_t.append(t)
            out_s.append(self.sign[fi[hit]])
            out_f.append(fi[hit])
            pos = end
        if not out_l:
            e = np.empty(0)
            return e.astype(np.int64), e, e, e.astype(np.int64)
        L, T, S, Fi = (np.concatenate(v) for v in (out_l, out_t, out_s, out_f))
        o = np.lexsort((T, L))
        return L[o], T[o], S[o], Fi[o]


# ============================================================================ выборка поверхности
def quad_remesh(mesh: trimesh.Trimesh, tol: float = DEFAULT_TOL, progress=None, cancel=None,
                repaired: bool = False, scale=None, keep_thin: bool = False):
    """Возвращает (вершины, четырёхугольники (M,4), отчёт) или None при отмене.
    Отчёт: max_dev — измеренное наибольшее отклонение (мм), tris — оставшиеся треугольники
    (там, где пару найти нельзя; обычно единицы), faces_before / faces_after — треугольников
    до и после упрощения. `scale` — масштаб модели на столе: допуск и стенки полостей — в размерах печати.
    `keep_thin` — см. `mesh_repair.repair`."""
    from .mesh_repair import repair
    from .simplify import pair_quads, simplify
    say = progress or (lambda *a: None)
    rep = {}
    say("Ремонт", 0.02)
    if not repaired:
        mesh, rep = repair(mesh, scale=scale, keep_thin=keep_thin)
    if cancel and cancel():
        return None
    size = 1.0 if scale is None else np.abs(scale)
    V = np.asarray(mesh.vertices, np.float64) * size
    F = np.asarray(mesh.faces, np.int64)
    say("Подготовка проверки точности", 0.08)
    ref = SurfaceDist(V, F)
    if cancel and cancel():
        return None

    def sp(rnd, frac):
        say(f"Упрощение: осталось {frac * 100:.0f}% треугольников", 0.12 + 0.7 * min(rnd / 10, 1.0))

    res = simplify(V, F, tol, ref, progress=sp, cancel=cancel)
    if res is None:
        return None
    V2, F2 = res
    say("Четырёхугольники", 0.85)
    pq = pair_quads(V2, F2, cancel)
    if pq is None:
        return None
    Q, rest = pq
    # контрольный замер в обе стороны по случайным точкам
    say("Проверка точности", 0.92)
    rng = np.random.default_rng(5)
    n = 40000

    def surf_pts(VV, FF):
        T = VV[FF]
        ar = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        f = rng.choice(len(FF), n, p=ar / ar.sum())
        u, v = rng.random(n), rng.random(n)
        fl = u + v > 1
        u[fl], v[fl] = 1 - u[fl], 1 - v[fl]
        t = T[f]
        return t[:, 0] + (t[:, 1] - t[:, 0]) * u[:, None] + (t[:, 2] - t[:, 0]) * v[:, None]

    d1 = ref(surf_pts(V2, F2))
    d2 = SurfaceDist(V2, F2)(surf_pts(V, F))
    rep.update(tol=tol, tris=rest, faces_before=len(F), faces_after=len(F2),
               max_dev=float(max(d1.max(initial=0), d2.max(initial=0))))
    return V2 / size, Q, rep

def _dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def _pt_tri_dist1(p, a, b, c):
    """Точное расстояние от точек p до треугольников (a, b, c) — построчно (Эриксон).
    Расстояния до сторон считаются только для точек, чья проекция вне треугольника."""
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    d3, d4 = _dot(ab, bp), _dot(ac, bp)
    d5, d6 = _dot(ab, cp), _dot(ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-30, 1e-30, den)
    v = vb / den
    w = vc / den
    q = a + ab * v[:, None] + ac * w[:, None]
    out = ~inside | (np.abs(va + vb + vc) < 1e-30)
    o = np.nonzero(out)[0]
    if len(o):
        po = p[o]

        def seg(x, y):
            d = y - x
            t = np.clip(_dot(po - x, d) / np.maximum(_dot(d, d), 1e-30), 0, 1)
            return x + d * t[:, None]

        ao, bo, co = a[o], b[o], c[o]
        best = None
        for x, y in ((ao, bo), (bo, co), (co, ao)):
            qs = seg(x, y)
            ds = _dot(qs - po, qs - po)
            if best is None:
                best, bq = ds, qs
            else:
                m = ds < best
                best = np.where(m, ds, best)
                bq = np.where(m[:, None], qs, bq)
        q[o] = bq
    diff = q - p
    return np.sqrt(_dot(diff, diff)), q


_POOL = None
_POOL2 = None


class _Inner:
    """Обёртка: тот же SurfaceDist, но внутри потока пачка не делится ещё раз."""
    _inner = True

    def __init__(self, sd):
        self.__dict__.update(sd.__dict__)
        self._sd = sd

    def __getattr__(self, name):
        return getattr(self._sd, name)


def _pool():
    global _POOL
    if _POOL is None:
        import os
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(max_workers=max(1, min(8, (os.cpu_count() or 2))))
    return _POOL


def _pt_tri_dist(p, a, b, c):
    """То же, но большие пачки делятся между ядрами процессора (numpy отпускает GIL)."""
    n = len(p)
    if n < 200_000:
        return _pt_tri_dist1(p, a, b, c)
    k = _pool()._max_workers
    cuts = np.linspace(0, n, k + 1).astype(int)
    futs = [_pool().submit(_pt_tri_dist1, p[i:j], a[i:j], b[i:j], c[i:j]) for i, j in zip(cuts[:-1], cuts[1:])]
    res = [f.result() for f in futs]
    return np.concatenate([r[0] for r in res]), np.concatenate([r[1] for r in res])


def lattice_samples(V, F, s, max_points=30_000_000, return_step=False):
    """Точки на каждой грани с шагом не больше s: любая точка грани не дальше s от какой-нибудь
    точки своей грани. Треугольник обходится «веером» от вершины против самой короткой
    стороны: вдоль длинных сторон — шаг s, поперёк — по длине короткой стороны (у узких
    длинных треугольников точек мало). Возвращает (точки, номер грани)."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    tri = V[F]
    e = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 2], axis=1),      # против вершины 0
                  np.linalg.norm(tri[:, 2] - tri[:, 0], axis=1),
                  np.linalg.norm(tri[:, 0] - tri[:, 1], axis=1)], axis=1)
    while True:
        a = e.argmin(axis=1)                         # вершина-«вершина веера» против короткой
        A = tri[np.arange(len(F)), a]
        B = tri[np.arange(len(F)), (a + 1) % 3]
        C = tri[np.arange(len(F)), (a + 2) % 3]
        nL = np.maximum(1, np.ceil(np.maximum(np.linalg.norm(B - A, axis=1),
                                              np.linalg.norm(C - A, axis=1)) / s)).astype(np.int64)
        nh = np.maximum(1, np.ceil(np.linalg.norm(C - B, axis=1) / s)).astype(np.int64)
        small = e.max(axis=1) < s                    # маленькая грань — хватит одной точки в центре
        cnt = np.where(small, 1, (nL + 1) * (nh + 1))
        if cnt.sum() <= max_points or s > 5:
            break
        s *= 1.4
    big = ~small
    fb = np.nonzero(big)[0]
    cb = cnt[fb]
    fid = np.repeat(fb, cb)
    k = np.arange(cb.sum()) - np.repeat(np.cumsum(cb) - cb, cb)
    nh_f = nh[fid] + 1
    u = (k // nh_f) / nL[fid]
    v = (k % nh_f) / nh[fid]
    P = A[fid] + u[:, None] * (B[fid] - A[fid]) + (u * v)[:, None] * (C[fid] - B[fid])
    fs = np.nonzero(small)[0]
    if return_step:
        return np.vstack([P, tri[fs].mean(axis=1)]), np.r_[fid, fs], s
    return np.vstack([P, tri[fs].mean(axis=1)]), np.r_[fid, fs]


class SurfaceDist:
    """Точное расстояние от точек до поверхности. Кандидаты — грани точек-«решётки» рядом:
    у каждой грани точки не реже s, поэтому настоящая ближайшая грань всегда среди тех,
    чьи точки не дальше (расстояние до ближайшей точки решётки + s)."""

    def __init__(self, V, F, N=None, s=0.25):
        from scipy.spatial import cKDTree
        self.V, self.F, self.s = V, F, s
        self.check = False
        SP, self.fid, self.s = lattice_samples(V, F, s, return_step=True)
        self.tree = cKDTree(SP)

    def _faces_dist(self, P, faces):
        V, F = self.V, self.F
        f = F[faces]
        return _pt_tri_dist(P, V[f[:, 0]], V[f[:, 1]], V[f[:, 2]])

    def __call__(self, pts, closest=False):
        """Расстояние (и ближайшая точка). У любой грани есть точка решётки не дальше s от любой
        её точки, поэтому ближайшая грань всегда среди граней точек решётки в радиусе
        (до ближайшей точки решётки + s). Берём столько соседей, сколько нужно, чтобы этот
        радиус был покрыт целиком; каждая грань считается один раз."""
        pts = np.asarray(pts, np.float64)
        out = np.full(len(pts), np.inf)
        cp = pts.copy()
        nF = len(self.F)
        nS = len(self.fid)
        CH = 20000
        for st in range(0, len(pts), CH):
            P = pts[st:st + CH]
            todo = np.arange(len(P))
            K = 32
            rows_l, f_l = [], []
            while len(todo):
                k = min(K, nS)
                dk, j = self.tree.query(P[todo], k=k, workers=-1)
                dk = dk.reshape(len(todo), -1)
                j = j.reshape(len(todo), -1)
                need = dk[:, 0] + self.s + 1e-9
                done = (dk[:, -1] > need) | (k >= nS)
                if K >= 4096:
                    done[:] = True                       # очень плотное место: дальше шаром
                take = done
                # у готовых точек — только соседи внутри радиуса
                inr = dk[take] <= need[take, None]
                rows_l.append(np.repeat(todo[take], inr.sum(axis=1)))
                f_l.append(self.fid[j[take][inr]])
                rest = todo[~done]
                if K >= 4096 and len(rest):
                    break
                todo = rest
                K *= 4
            rows = np.concatenate(rows_l)
            pair = np.unique(rows * nF + np.concatenate(f_l))
            r, f = pair // nF, pair % nF
            d, q = self._faces_dist(P[r], f)
            best = np.full(len(P), np.inf)
            np.minimum.at(best, r, d)
            win = d <= best[r]
            bq = P.copy()
            bq[r[win]] = q[win]
            out[st:st + CH] = best
            cp[st:st + CH] = bq
        return (out, cp) if closest else out

    def _within_part(self, pts, tol):
        return SurfaceDist.within(_Inner(self), pts, tol)

    def within(self, pts, tol):
        """Быстро: какие точки не дальше tol от поверхности. Любая найденная грань даёт
        расстояние не меньше настоящего, поэтому «близко» по нескольким гранями — точно близко;
        только сомнительные точки считаются полностью."""
        pts = np.asarray(pts, np.float64)
        ok = np.zeros(len(pts), bool)
        if not len(pts):
            return ok
        if len(pts) > 60_000 and not getattr(self, "_inner", False):
            # пачками на все ядра (свой пул, чтобы не ждать сам себя)
            global _POOL2
            if _POOL2 is None:
                from concurrent.futures import ThreadPoolExecutor
                _POOL2 = ThreadPoolExecutor(max_workers=_pool()._max_workers)
            step = max(20_000, -(-len(pts) // (_POOL2._max_workers * 2)))
            step = min(step, 400_000)
            futs = [(st, _POOL2.submit(self._within_part, pts[st:st + step], tol))
                    for st in range(0, len(pts), step)]
            for st, f in futs:
                ok[st:st + step] = f.result()
            return ok
        d0, j = self.tree.query(pts, k=min(4, len(self.fid)), workers=-1)
        d0 = d0.reshape(len(pts), -1)
        j = j.reshape(len(pts), -1)
        ok = d0[:, 0] <= tol                          # точка решётки лежит на поверхности
        rest = np.nonzero(~ok)[0]
        if len(rest):
            r = np.repeat(rest, j.shape[1])
            d, _ = self._faces_dist(pts[r], self.fid[j[rest].ravel()])
            best = np.full(len(pts), np.inf)
            np.minimum.at(best, r, d)
            ok |= best <= tol
        # остальные: грань ближе tol обязательно имеет точку решётки ближе tol + s
        R = tol + self.s + 1e-9
        nF = len(self.F)
        rest = np.nonzero(~ok)[0]
        K = 64
        while len(rest):
            k = min(K, len(self.fid))
            dk, j = self.tree.query(pts[rest], k=k, distance_upper_bound=R, workers=-1)
            dk = dk.reshape(len(rest), -1)
            j = j.reshape(len(rest), -1)
            full = np.isfinite(dk[:, -1]) & (k < len(self.fid))     # в радиусе ещё есть точки
            inr = np.isfinite(dk)
            rows = np.repeat(rest, inr.sum(axis=1))
            if len(rows):
                pair = np.unique(rows * nF + self.fid[j[inr]])
                r_, f_ = pair // nF, pair % nF
                d, _ = self._faces_dist(pts[r_], f_)
                hit = np.zeros(len(pts), bool)
                hit[r_[d <= tol]] = True
                ok |= hit
            rest = rest[full & ~ok[rest]]
            K *= 4
        return ok


def quads_to_mesh(V, Q, rest=()):
    """Сетка из треугольников для печати; сами четырёхугольники хранятся в metadata["quads"] —
    для сохранения в OBJ. Четырёхугольник делится по диагонали 1–3: так из pair_quads
    получаются ровно исходные треугольники (форма не меняется)."""
    V = np.asarray(V, np.float64)
    Q = np.asarray(Q, np.int64).reshape(-1, 4)
    rest = np.asarray(rest, np.int64).reshape(-1, 3)
    tris = np.vstack([Q[:, [0, 1, 3]], Q[:, [1, 2, 3]], rest])
    m = trimesh.Trimesh(V, tris, process=False)
    m.metadata["quads"] = Q
    m.metadata["quads_nv"] = len(V)
    m.metadata["quads_tris"] = rest
    return m
