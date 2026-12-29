"""Ремонт сетки без перестройки (вариант А) и общие кирпичики для перестройки (вариант Б).

Исходные треугольники не двигаются — детали сохраняются полностью. Исправляется только:
- одинаковые вершины склеиваются, вырожденные и повторяющиеся треугольники убираются;
- нормали внутри каждой оболочки делаются согласованными, оболочка смотрит наружу;
- детали, которые касаются или делят стенку, остаются как были: их куски собираются в целые оболочки;
- полость (оболочка, которая нигде не выходит наружу) смотрит внутрь — тогда она остаётся пустой; если стенка
  вокруг неё тоньше 1 мм — полость заливается (убирается); детали, вставленные одна в другую, — не полости;
- дыры (края, у которых только одна грань) закрываются заплатками.
"""
from __future__ import annotations

from itertools import product

import numpy as np
import trimesh

MIN_WALL = 1.0          # мм: полость со стенкой тоньше этого заливается


# ---------------------------------------------------------------- рёбра
def edge_table(faces: np.ndarray):
    """Рёбра сетки: (направленные рёбра (3F,2), грань каждого, номер неориентированного ребра,
    сколько граней у каждого неориентированного ребра)."""
    F = np.asarray(faces, np.int64)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fi = np.tile(np.arange(len(F)), 3)
    key = np.minimum(e[:, 0], e[:, 1]) * (int(F.max()) + 1 if len(F) else 1) + np.maximum(e[:, 0], e[:, 1])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    return e, fi, inv.ravel(), cnt


def manifold_adjacency(faces: np.ndarray, table=None):
    """Пары соседних граней только через «нормальные» рёбра (ровно 2 грани). Рёбра, где
    сходятся 3+ грани (касающиеся части), не связывают: иначе разворот одной части
    перекинулся бы на соседнюю. Возвращает (пары граней, несогласованы ли они).
    `table` — готовый `edge_table`."""
    e, fi, inv, cnt = edge_table(faces) if table is None else table
    two = cnt[inv] == 2
    idx = np.nonzero(two)[0]
    o = idx[np.argsort(inv[idx], kind="stable")]
    a, b = o[0::2], o[1::2]
    pairs = np.column_stack([fi[a], fi[b]])
    same_dir = e[a, 0] == e[b, 0]                  # одно и то же направление — нормали вразнобой
    return pairs, same_dir


def winding_errors(faces: np.ndarray) -> int:
    """Сколько «нормальных» рёбер, через которые соседние грани обходятся в одну сторону."""
    if not len(faces):
        return 0
    return int(manifold_adjacency(faces)[1].sum())


# ---------------------------------------------------------------- лишние копии граней
def spare_copies(faces: np.ndarray) -> np.ndarray:
    """Какие грани — лишние копии: те же вершины и тот же обход. Копия, без которой соседняя стенка открылась бы,
    не лишняя: это общая стенка двух деталей."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    F = np.asarray(faces, np.int64)
    n = len(F)
    r, i = np.argmin(F, axis=1), np.arange(n)
    canon = np.column_stack([F[i, r], F[i, (r + 1) % 3], F[i, (r + 2) % 3]])
    same = np.unique(canon, axis=0, return_inverse=True)[1].ravel()
    o = np.argsort(same, kind="stable")
    new = np.r_[True, same[o][1:] != same[o][:-1]]
    copy = np.empty(n, np.int64)                    # какая по счёту копия; 0 — первая, она остаётся
    copy[o] = i - np.maximum.accumulate(np.where(new, i, 0))
    spare = copy > 0
    if not spare.any():
        return spare
    _e, fi, edge, cnt = edge_table(F)
    for k in range(1, int(copy.max()) + 1):
        at = np.nonzero(copy[fi] == k)[0]
        at = at[np.argsort(edge[at], kind="stable")]
        f, e = fi[at], edge[at]
        link = np.nonzero(e[1:] == e[:-1])[0]
        patch = connected_components(coo_matrix((np.ones(len(link)), (f[link], f[link + 1])), shape=(n, n)), False)[1]
        ends, first, times = np.unique(e, return_index=True, return_counts=True)
        rim = times % 2 == 1                        # край куска копий: здесь без него станет на грань меньше
        around = cnt[ends[rim]]
        good = np.where(around % 2 == 1, 1, np.where(around > 2, -1, 0))
        score = np.bincount(patch[f[first[rim]]], weights=good, minlength=n)
        spare[copy == k] = score[patch[copy == k]] >= 0
    return spare


# ---------------------------------------------------------------- согласование нормалей
def consistent_winding(faces: np.ndarray, n_faces: int):
    """Какие грани перевернуть, чтобы внутри каждой связной оболочки обход был согласован.
    Обход в ширину по соседям: «переворот» передаётся через несогласованные рёбра.
    Возвращает (перевернуть?, номер оболочки каждой грани, число оболочек)."""
    from collections import deque
    from scipy.sparse import coo_matrix
    adj, inc = manifold_adjacency(faces)
    n = n_faces
    # две грани могут соседствовать через несколько рёбер: пара нужна одна, иначе матрица их сложит
    pair, one = np.unique(adj.min(axis=1) * n + adj.max(axis=1), return_index=True)
    inc = np.bincount(np.searchsorted(pair, adj.min(axis=1) * n + adj.max(axis=1)), weights=~inc, minlength=len(pair)) == 0
    adj = adj[one]
    g = coo_matrix((np.r_[inc, inc].astype(np.int8) + 1,
                    (np.r_[adj[:, 0], adj[:, 1]], np.r_[adj[:, 1], adj[:, 0]])), shape=(n, n)).tocsr()
    ptr, ind, dat = g.indptr.tolist(), g.indices.tolist(), (g.data == 2).tolist()
    flip = [False] * n
    lab = [-1] * n
    ncomp = 0
    for r in range(n):
        if lab[r] >= 0:
            continue
        lab[r] = ncomp
        q = deque([r])
        while q:
            f = q.popleft()
            ff = flip[f]
            for j in range(ptr[f], ptr[f + 1]):
                c = ind[j]
                if lab[c] < 0:
                    lab[c] = ncomp
                    flip[c] = ff ^ dat[j]
                    q.append(c)
        ncomp += 1
    return np.asarray(flip, bool), np.asarray(lab, np.int64), ncomp


def join_pieces(faces: np.ndarray, lab: np.ndarray, ncomp: int, table=None):
    """Детали, которые касаются друг друга, на общих рёбрах (3+ грани) распадаются на куски. По объёму такого куска
    нельзя понять, где у него «наружу»: он не замкнут. Поэтому сначала разворачиваются куски, которые спорят
    с соседями (через ребро грани должны проходить поровну в обе стороны; у исправной модели это уже так, и в ней
    ничего не меняется), а потом куски собираются в целые оболочки.
    Возвращает (развернуть ли кусок, номер оболочки каждого куска, число оболочек)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    flip = np.zeros(ncomp, bool)
    e, fi, inv, cnt = edge_table(faces) if table is None else table
    k = np.nonzero(cnt[inv] > 2)[0]
    if not len(k):
        return flip, np.arange(ncomp), ncomp
    fi, edge, way = fi[k], inv[k], np.where(e[k, 0] < e[k, 1], 1.0, -1.0)
    piece = lab[fi]
    pairs, at = np.unique(piece * len(cnt) + edge, return_inverse=True)
    at = at.ravel()
    owner, over = pairs // len(cnt), pairs % len(cnt)
    net = np.bincount(at, weights=way)               # перевес одной из сторон у куска на ребре
    total = np.bincount(over, weights=net, minlength=len(cnt))
    ptr = np.searchsorted(owner, np.arange(ncomp + 1))

    def gain(r):                                     # насколько меньше споров, если кусок развернуть
        t = total[over[r]]
        return np.abs(t) - np.abs(t - 2 * net[r])

    while True:
        g = np.bincount(owner, weights=gain(slice(None)), minlength=ncomp)
        todo = np.nonzero(g > 0)[0]
        if not len(todo):
            break
        for c in todo[np.argsort(-g[todo], kind="stable")]:
            r = slice(ptr[c], ptr[c + 1])
            if gain(r).sum() > 0:
                total[over[r]] -= 2 * net[r]
                net[r] *= -1
                flip[c] = not flip[c]

    # Кусок, у которого на ребре нечётное число своих граней, там открыт: его продолжение — встречная грань.
    # Из нескольких берётся ближайшая по порядку в файле: грани одной детали обычно записаны подряд
    odd = np.nonzero(net[at] % 2 != 0)[0]
    up = (way[odd] > 0) != flip[piece[odd]]
    o = np.lexsort((fi[odd], up, edge[odd]))
    group = edge[odd][o] * 2 + up[o]
    i = np.arange(len(o))
    rank = i - np.maximum.accumulate(np.where(np.r_[True, group[1:] != group[:-1]][:len(o)], i, 0))
    key, p, u = edge[odd][o] * (len(o) + 1) + rank, piece[odd][o], up[o]
    _, a, b = np.intersect1d(key[u], key[~u], assume_unique=True, return_indices=True)
    a, b = p[u][a], p[~u][b]
    n, whole = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(ncomp, ncomp)), False)
    return flip, whole.astype(np.int64), int(n)


def signed_volumes(vertices, faces, lab, ncomp):
    """Объём каждой оболочки со знаком. Считается от её середины: у незамкнутой он иначе зависел бы от места."""
    tri = vertices[faces]
    mid = tri.mean(axis=1)
    n = np.maximum(np.bincount(lab, minlength=ncomp), 1)
    mid = np.column_stack([np.bincount(lab, weights=mid[:, i], minlength=ncomp) / n for i in range(3)])
    tri = tri - mid[lab][:, None]
    v = np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])) / 6.0
    return np.bincount(lab, weights=v, minlength=ncomp)


# ---------------------------------------------------------------- полости
def _few_points(V: np.ndarray, F: np.ndarray, lab: np.ndarray, n: int, which: np.ndarray):
    """По 40 вершин с каждой оболочки из `which` и ещё самые крайние во все стороны: у рога, вбитого в тело, снаружи
    всего одна. Возвращает (точки, чьи они)."""
    f = which[lab]
    own = np.unique(np.repeat(lab[f], 3) * len(V) + F[f].ravel())    # пары (оболочка, вершина) без повторов
    shell, P = own // len(V), V[own % len(V)]
    m = np.bincount(shell, minlength=n)
    rank = np.arange(len(own)) - np.repeat(np.cumsum(m) - m, m)
    m = m[shell]
    keep = (m <= 40) | (rank * 40 // m != (rank - 1) * 40 // m)
    for way in product((-1.0, 0.0, 1.0), repeat=3):
        far, top = P @ np.array(way), np.full(n, -np.inf)
        np.maximum.at(top, shell, far)
        i = np.flatnonzero(far == top[shell])
        keep[i[np.unique(shell[i], return_index=True)[1]]] = True
    return P[keep], shell[keep]


def _many_points(V: np.ndarray, F: np.ndarray, lab: np.ndarray, n: int, which: np.ndarray):
    """Все вершины и рёбра оболочек из `which`, но не больше одной точки на кубик 0,5 мм. Рёбра нужны потому, что
    у перекладины в скобе снаружи только середина. Возвращает (точки, чьи они)."""
    f = which[lab]
    own = np.unique(np.repeat(lab[f], 3) * len(V) + F[f].ravel())
    e, of = F[f][:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), np.repeat(lab[f], 3)
    one = e[:, 0] < e[:, 1]                          # в замкнутой оболочке ребро проходится по разу в обе стороны
    a, way, of = V[e[one, 0]], V[e[one, 1]] - V[e[one, 0]], of[one]
    long = np.linalg.norm(way, axis=1)
    step = max(0.5, long.sum() / 2e6)
    k = np.maximum(np.ceil(long / step).astype(np.int64) - 1, 0)
    i = np.repeat(np.arange(len(k)), k)
    t = (np.arange(len(i)) - np.repeat(np.cumsum(k) - k, k) + 1) / (k[i] + 1)
    P, owner = np.vstack([V[own % len(V)], a[i] + way[i] * t[:, None]]), np.concatenate([own // len(V), of[i]])
    q = np.floor((P - P.min(axis=0)) / step).astype(np.int64)
    size = q.max(axis=0) + 1
    o = np.unique(((owner * size[0] + q[:, 0]) * size[1] + q[:, 1]) * size[2] + q[:, 2], return_index=True)[1]
    return P[o], owner[o]


def _containers(V: np.ndarray, F: np.ndarray, lab: np.ndarray, n: int, P: np.ndarray):
    """Внутри каких оболочек лежат точки `P`: (номер точки, номер оболочки, наверняка ли).

    Точка внутри, если оболочка обходит её и сверху, и снизу. Если только с одной стороны — в сетке там дыра, и ответ
    ненадёжен. Складываются обходы, а не число стенок: вертикаль через стык двух граней задевает обе, а там, где
    оболочка наложена сама на себя, стенок над точкой чётное число."""
    from .supports import _SurfaceZ
    at = P[:, :2] + (1.3e-5, 0.7e-5)
    if len(P) <= 300:                                # точек мало: просмотреть все грани быстрее, чем строить указатель
        tri = V[F][:, :, :2]
        lo, hi = tri.min(axis=1), tri.max(axis=1)
        near = np.zeros(len(F), bool)
        for x, y in at:
            near |= (lo[:, 0] <= x) & (x <= hi[:, 0]) & (lo[:, 1] <= y) & (y <= hi[:, 1])
        F, lab = F[near], lab[near]
    if not len(P) or not len(F):
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, bool)
    grid = _SurfaceZ(trimesh.Trimesh(V, F, process=False))
    who, z, f = grid.hits_many(at)
    key, way = who * n + lab[f], np.sign(grid.nz[f])
    around = []
    for side in (z > P[who, 2] + 1e-6, z < P[who, 2] - 1e-6):
        k, i = np.unique(key[side], return_inverse=True)
        around.append(k[np.abs(np.bincount(i.ravel(), way[side], len(k))) > 0.5])
    k = np.union1d(*around)
    return k // n, k % n, np.isin(k, np.intersect1d(*around))


def _sunk(V: np.ndarray, F: np.ndarray, lab: np.ndarray, n: int, which: np.ndarray):
    """Какие оболочки из `which` утоплены в других: ни одной точкой не выходят наружу (пусть они и сразу в нескольких).
    Возвращает (утоплена ли, оболочка, та, внутри которой её точка) — последние два по записи на точку."""
    P, owner = _few_points(V, F, lab, n, which)
    i, s, sure = _containers(V, F, lab, n, P)
    other = s != owner[i]
    i, s, sure = i[other], s[other], sure[other]
    m, some, firm = (np.bincount(owner[k], minlength=n) for k in (np.arange(len(P)), np.unique(i), np.unique(i[sure])))
    return (m > 0) & (some == m) & (2 * firm >= m), owner[i], s


def find_cavities(V: np.ndarray, F: np.ndarray, lab: np.ndarray, vol: np.ndarray, min_wall: float = MIN_WALL):
    """Какие оболочки — полости. Полость нигде не выходит наружу. Если она задумана как полость (смотрит в другую
    сторону, чем внешняя), этого достаточно: распорки и рога, вставленные в стенку, ей не мешают. Если смотрит туда же,
    она полость, только когда целиком внутри другой и ни с чем не пересекается: иначе это вставленная деталь
    (перекладина в скобе, распорка в полой модели), и вывернуть её — оставить пустоту в стыке.
    Возвращает (полости, полости со стенкой тоньше `min_wall`)."""
    from scipy.spatial import cKDTree
    n = len(vol)
    sunk, c, s = _sunk(V, F, lab, n, np.abs(vol) >= 1e-9)
    big, thin = np.full(n, -1), np.zeros(n, bool)
    o = np.argsort(np.abs(vol[s]), kind="stable")
    big[c[o]] = s[o]                                 # последней пишется самая большая из внешних
    same = vol * vol[big] > 0
    cavity = sunk & ~same
    alike = sunk & same
    if alike.any():
        P, owner = _many_points(V, F, lab, n, alike)
        i, at, sure = _containers(V, F, lab, n, P)
        i, at, sure = i[at != owner[i]], at[at != owner[i]], sure[at != owner[i]]
        pair, k, times = np.unique(owner[i] * n + at, return_inverse=True, return_counts=True)
        whole = times == np.bincount(owner, minlength=n)[pair // n]
        crossed = pair[~whole & (np.bincount(k.ravel(), sure, len(pair)) > 0)] // n
        alike &= np.bincount(pair[whole] // n, minlength=n) % 2 == 1      # деталь внутри полости — уже не полость
        alike[crossed] = False
        cavity |= alike
    if cavity.any():
        # Стенка — расстояние до воздуха. Поверхности, которые прячутся внутри других тел, не в счёт
        outer = np.zeros(n, bool)
        outer[s[cavity[c]]] = True
        outer = (outer & ~cavity)[lab]
        shell = trimesh.Trimesh(V, F[outer], process=False)
        if len(shell.faces):
            samp, f = trimesh.sample.sample_surface(shell, min(600000, max(20000, int(shell.area * 6))), seed=1)
            P, owner = _many_points(V, F, lab, n, cavity)
            d, j = cKDTree(P).query(samp, distance_upper_bound=min_wall)
            near = np.flatnonzero(d < min_wall)
            near = near[:: max(1, len(near) // 100000)]
            out = shell.face_normals[f[near]] * np.sign(vol[lab[outer][f[near]]])[:, None]
            air = np.ones(len(near), bool)
            air[_containers(V, F, lab, n, samp[near] + 0.01 * out)[0]] = False
            thin[owner[j[near[air]]]] = True
    return cavity & ~thin, cavity & thin


def split_shells(faces: np.ndarray, table=None):
    """Номер связной оболочки у каждой грани (через рёбра, общие ровно для двух граней) и сколько их всего."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    two = manifold_adjacency(faces, table)[0]
    n, lab = connected_components(coo_matrix((np.ones(len(two)), (two[:, 0], two[:, 1])), shape=(len(faces),) * 2), False)
    return lab.astype(np.int64), int(n)


def parts_inside_out(mesh: trimesh.Trimesh) -> int:
    """Сколько деталей вывернуто наизнанку (в сетке без дыр и с согласованными нормалями). Полость и должна смотреть
    внутрь, она не в счёт."""
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    if not len(F):
        return 0
    table = edge_table(F)
    lab, n = split_shells(F, table)
    flip, whole, n = join_pieces(F, lab, n, table)
    if flip.any():
        return int(flip.sum())
    lab = whole[lab]
    turned = signed_volumes(V, F, lab, n) < -1e-9
    if n > 1 and turned.any():
        turned &= ~_sunk(V, F, lab, n, turned)[0]
    return int(turned.sum())


def fill_thin_cavities(mesh: trimesh.Trimesh, scale=None, min_wall: float = MIN_WALL):
    """Залить пустые полости со стенкой тоньше `min_wall`, больше ничего не трогая. `scale` — масштаб модели на столе:
    стенка меряется в размерах печати. Сетка — без дыр и с согласованными нормалями.
    Возвращает (сетка, сколько полостей залито)."""
    V, F = np.asarray(mesh.vertices, np.float64), np.asarray(mesh.faces, np.int64)
    if not len(F):
        return mesh, 0
    table = edge_table(F)
    lab, n = split_shells(F, table)
    whole, n = join_pieces(F, lab, n, table)[1:]
    lab = whole[lab]
    vol = signed_volumes(V, F, lab, n)
    hollow = vol < -1e-9
    if n < 2 or not hollow.any():
        return mesh, 0
    thin = hollow & find_cavities(V if scale is None else V * np.abs(scale), F, lab, vol, min_wall)[1]
    if not thin.any():
        return mesh, 0
    turn = thin[lab]
    F = F.copy()
    F[turn] = F[turn][:, ::-1]
    return trimesh.Trimesh(V, F, process=False), int(thin.sum())


# ---------------------------------------------------------------- дыры
def boundary_loops(faces: np.ndarray):
    """Замкнутые цепочки краёв, у которых только одна грань (дыры). Каждая — список вершин
    в порядке обхода той грани, которой край принадлежит."""
    e, _fi, inv, cnt = edge_table(faces)
    open_e = e[cnt[inv] == 1]
    if not len(open_e):
        return []
    # дыра обходится в обратную сторону относительно грани
    nxt = {}
    for a, b in open_e.tolist():
        nxt.setdefault(b, []).append(a)
    loops = []
    used = set()
    for start in list(nxt):
        for first in list(nxt[start]):
            if (start, first) in used:
                continue
            loop = [start]
            cur, nx = start, first
            ok = True
            while True:
                used.add((cur, nx))
                if nx == start:
                    break
                loop.append(nx)
                cands = [c for c in nxt.get(nx, []) if (nx, c) not in used]
                if not cands or len(loop) > 200000:
                    ok = False
                    break
                cur, nx = nx, cands[0]
            if ok and len(loop) >= 3:
                loops.extend(_split_at_repeats(loop))
    return loops


def _split_at_repeats(loop):
    """Дыры, касающиеся одной вершиной, обходятся «восьмёркой». Разделяем их на простые петли:
    общая заплатка на восьмёрку дала бы ребро с четырьмя гранями."""
    out, path, at = [], [], {}
    for v in loop:
        if v in at:
            k = at[v]
            part = path[k:]
            for u in part[1:]:
                del at[u]
            del path[k + 1:]
            if len(part) >= 3:
                out.append(part)
        else:
            at[v] = len(path)
            path.append(v)
    if len(path) >= 3:
        out.append(path)
    return out


def cap_loops(vertices: np.ndarray, loops):
    """Заплатки: веер треугольников из центра каждой дыры. Возвращает (новые вершины, грани)."""
    vs, fs = [], []
    base = len(vertices)
    for loop in loops:
        c = vertices[loop].mean(axis=0)
        ci = base + len(vs)
        vs.append(c)
        L = np.asarray(loop)
        fs.append(np.column_stack([L, np.roll(L, -1), np.full(len(L), ci)]))
    if not vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.asarray(vs), np.vstack(fs)


# ---------------------------------------------------------------- ремонт
def repair(mesh: trimesh.Trimesh, min_wall: float = MIN_WALL, progress=None, scale=None, keep_thin: bool = False):
    """Ремонт без перестройки. Возвращает (новая сетка, отчёт). `scale` — масштаб модели на столе: стенки полостей
    меряются в размерах печати. `keep_thin` — полости, которые сейчас пустые, не заливать при любой стенке."""
    rep = {}
    m = mesh.copy()
    n0 = len(m.faces)
    m.merge_vertices()
    F = np.asarray(m.faces, np.int64)
    V = np.asarray(m.vertices, np.float64)
    # вырожденные (повторяющаяся вершина) и одинаковые грани. Одинаковые — только с тем же
    # обходом: встречные совпадающие грани — это две части, касающиеся плоскостями, их не трогаем
    good = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])
    F = F[good]
    F = F[~spare_copies(F)]
    n1 = len(F)
    rep["removed_faces"] = int(n0 - n1)
    if progress:
        progress(1, 5)
    turned, lab, ncomp = consistent_winding(F, n1)
    F[turned] = F[turned][:, ::-1]
    flip, whole, n_whole = join_pieces(F, lab, ncomp)
    fl = flip[lab]
    F[fl] = F[fl][:, ::-1]
    turned ^= fl
    lab, ncomp = whole[lab], n_whole
    if progress:
        progress(2, 5)
    # дыры: закрываем, пока объём ещё не считаем (иначе объём незамкнутой оболочки неверный)
    loops = boundary_loops(F)
    rep["holes"] = len(loops)
    if loops:
        cv, cf = cap_loops(V, loops)
        lab_cap = np.concatenate([np.full(len(l), lab[_face_of_edge(F, l[0], l[1])]) for l in loops])
        V = np.vstack([V, cv])
        F = np.vstack([F, cf])
        lab = np.concatenate([lab, lab_cap])
    if progress:
        progress(3, 5)
    # ориентация оболочек: «задуманная» — по большинству исходных граней
    vol = signed_volumes(V, F, lab, ncomp)
    # тонкая стенка вокруг полости — полость заливается: её оболочка разворачивается наружу
    # (становится сплошной частью, при печати сливается с моделью). Грани не удаляются —
    # иначе у касающихся частей открылись бы края
    cavity = filled = np.zeros(ncomp, bool)
    if ncomp > 1:
        cavity, filled = find_cavities(V if scale is None else V * np.abs(scale), F, lab, vol, min_wall)
        if keep_thin:
            empty = filled & (vol * vol[np.abs(vol).argmax()] < 0)      # смотрит в другую сторону, чем сама модель
            cavity, filled = cavity | empty, filled & ~empty
    want_out = ~cavity
    # у оболочки без объёма (две совпавшие грани) сторон нет: знак объёма — шум округления, её не трогаем
    flip_c = ((vol < 0) == want_out) & (np.abs(vol) >= 1e-9)
    fl = flip_c[lab]
    F[fl] = F[fl][:, ::-1]
    rep["flipped_inside"] = int((turned ^ fl[:n1]).sum())   # сколько исходных граней пришлось развернуть
    rep["cavities"] = int(cavity.sum())
    rep["cavities_filled"] = int(filled.sum())
    rep["shells"] = int(ncomp)
    rep["winding_left"] = winding_errors(F)
    if progress:
        progress(5, 5)
    out = trimesh.Trimesh(V, F, process=False)
    out.remove_unreferenced_vertices()
    return out, rep


def _face_of_edge(F, a, b):
    m = ((F[:, 0] == a) & (F[:, 1] == b)) | ((F[:, 1] == a) & (F[:, 2] == b)) | ((F[:, 2] == a) & (F[:, 0] == b)) | \
        ((F[:, 0] == b) & (F[:, 1] == a)) | ((F[:, 1] == b) & (F[:, 2] == a)) | ((F[:, 2] == b) & (F[:, 0] == a))
    return int(np.nonzero(m)[0][0])


def repair_text(rep: dict) -> str:
    parts = []
    if rep.get("flipped_inside"):
        parts.append(f"развёрнуто граней: {rep['flipped_inside']}")
    if rep.get("holes"):
        parts.append(f"закрыто дыр: {rep['holes']}")
    if rep.get("removed_faces"):
        parts.append(f"убрано лишних граней: {rep['removed_faces']}")
    if rep.get("cavities"):
        parts.append(f"полостей оставлено: {rep['cavities']}")
    if rep.get("cavities_filled"):
        parts.append(f"залито полостей со стенкой тоньше {MIN_WALL:g} мм: {rep['cavities_filled']}")
    return "; ".join(parts) or "ошибок не найдено"
