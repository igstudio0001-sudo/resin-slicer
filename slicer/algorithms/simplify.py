"""Упрощение сетки с гарантией точности и сборка четырёхугольников.

simplify(): убирает вершины там, где поверхность ровная, и только если после этого
поверхность остаётся в пределах допуска (проверка в обе стороны):
  * точки новых граней не дальше допуска от исходной поверхности;
  * все исходные вершины, «съеденные» в этом месте, не дальше допуска от новых граней —
    так не срезаются острые рёбра, кончики и мелкий узор.
Вершина при этом ставится в лучшее место по «квадратичной ошибке» (сумма квадратов расстояний
до плоскостей исходных граней вокруг) — острые рёбра и углы сохраняются.
Работает раундами: в одном раунде схлопываются рёбра, чьи окрестности не пересекаются.

pair_quads(): соседние треугольники склеиваются попарно в четырёхугольники (сначала самые
ровные пары), потом недостающие пары находятся перестановкой вдоль цепочки. Форма не меняется
ни на микрон: четырёхугольник — это ровно два исходных треугольника.
"""
from __future__ import annotations

from collections import deque

import numpy as np


SAFETY = 0.9           # внутри проверяем по 90% допуска: между контрольными точками
                       # поверхность может отойти чуть дальше
SAMPLE = 0.3           # грани длиннее этого проверяются ещё и решёткой с шагом SAMPLE/2
CTRL = 0.25            # шаг контрольных точек исходной поверхности, мм


def _face_planes(V, F):
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-18
    n[ok] /= ln[ok, None]
    n[~ok] = 0
    d = -np.einsum("ij,ij->i", n, V[F[:, 0]])
    return np.column_stack([n, d]), ok


def _vertex_faces(F, nv):
    """CSR: какие грани у каждой вершины."""
    fv = F.ravel()
    order = np.argsort(fv, kind="stable")
    start = np.zeros(nv + 1, np.int64)
    np.add.at(start, fv + 1, 1)
    start = np.cumsum(start)
    return start, order // 3


def simplify(V, F, tol, ref_dist, progress=None, cancel=None, max_rounds=60, stats=None):
    """V, F — замкнутая отремонтированная сетка; ref_dist(points) -> расстояние до исходной
    поверхности. Возвращает (V, F) или None при отмене."""
    tol = tol * SAFETY
    V = np.asarray(V, np.float64).copy()
    F = np.asarray(F, np.int64).copy()
    nv = len(V)
    pl, _ = _face_planes(V, F)
    K = np.einsum("fi,fj->fij", pl, pl)
    Qv = np.zeros((nv, 4, 4))
    for k in range(3):
        np.add.at(Qv, F[:, k], K)
    # контрольные точки исходной поверхности (вершины + решётка по граням), каждая «принадлежит»
    # грани новой сетки, к которой ближе всего; при изменении граней точки переходят к новым
    from .quad_remesh import lattice_samples
    LP, Lf = lattice_samples(V, F, CTRL)
    vf0 = np.full(nv, -1)
    vf0[F[:, 0]] = np.arange(len(F))
    vf0[F[:, 1]] = np.arange(len(F))
    vf0[F[:, 2]] = np.arange(len(F))
    use = vf0 >= 0
    CP = np.vstack([V[use], LP])
    pf = np.r_[vf0[use], Lf]
    dirty = np.ones(nv, bool)
    f_start = len(F)
    tol2 = tol * tol
    for rnd in range(max_rounds):
        if cancel and cancel():
            return None
        if progress:
            progress(rnd, len(F) / max(f_start, 1))
        # ---- рёбра
        E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
        fid = np.repeat(np.arange(len(F)), 3)
        key = np.sort(E, axis=1)
        o = np.lexsort((key[:, 1], key[:, 0]))
        ks = key[o]
        brk = np.r_[True, (ks[1:] != ks[:-1]).any(axis=1)]
        grp = np.cumsum(brk) - 1
        cnt = np.bincount(grp)
        first = np.nonzero(brk)[0]
        ue = ks[first]
        locked = np.zeros(len(V), bool)
        locked[ue[cnt != 2].ravel()] = True   # край или «много граней на ребре» — не трогаем
        man = cnt == 2
        ef = np.full((len(ue), 2), -1)
        ef[man, 0] = fid[o[first[man]]]
        ef[man, 1] = fid[o[first[man] + 1]]
        sel = man & (dirty[ue[:, 0]] | dirty[ue[:, 1]]) & ~(locked[ue[:, 0]] | locked[ue[:, 1]])
        ce, cf = ue[sel].copy(), ef[sel]
        sw = locked[ce[:, 1]]                     # неподвижная вершина всегда первая
        ce[sw] = ce[sw][:, ::-1]
        if not len(ce):
            break
        # ---- лучшее место и цена
        a, b = ce[:, 0], ce[:, 1]
        Qe = Qv[a] + Qv[b]
        A = Qe[:, :3, :3] + np.eye(3) * 1e-12
        rhs = -Qe[:, :3, 3]
        try:
            opt = np.linalg.solve(A, rhs[..., None])[..., 0]
        except np.linalg.LinAlgError:
            opt = (V[a] + V[b]) / 2
        mid = (V[a] + V[b]) / 2
        far = np.linalg.norm(opt - mid, axis=1) > np.linalg.norm(V[a] - V[b], axis=1)
        opt[far | ~np.isfinite(opt).all(axis=1)] = mid[far | ~np.isfinite(opt).all(axis=1)]
        cands = np.stack([opt, V[a], V[b], mid], axis=1)
        h = np.concatenate([cands, np.ones(cands.shape[:2] + (1,))], axis=2)
        cost = np.einsum("eki,eij,ekj->ek", h, Qe, h)
        la = locked[a]
        cost[la, 0] = cost[la, 2] = cost[la, 3] = np.inf       # неподвижная остаётся на месте
        best = cost.argmin(axis=1)
        bc = cost[np.arange(len(ce)), best]
        pos = cands[np.arange(len(ce)), best]
        # не сливать туда, где ошибка заведомо велика (по плоскостям хотя бы одна точка далеко)
        keep = bc < 40 * tol2
        order = np.argsort(bc[keep], kind="stable")
        idx = np.nonzero(keep)[0][order]
        # ---- несколько проходов: независимые рёбра (окрестности не пересекаются) -> проверка
        vs, vfo = _vertex_faces(F, len(V))
        po = np.argsort(pf, kind="stable")
        ps = np.searchsorted(pf[po], np.arange(len(F) + 1))
        blocked = np.zeros(len(V), bool)          # окрестности уже изменённых мест
        new_dirty = np.zeros(len(V), bool)
        attempted = np.zeros(len(ce), bool)
        kill = np.zeros(len(F), bool)
        applied = 0
        for sub in range(8):
            if cancel and cancel():
                return None
            touched = blocked.copy()
            acc, fans = [], []
            for e in idx[~attempted[idx]].tolist():
                ea, eb = int(ce[e, 0]), int(ce[e, 1])
                if touched[ea] or touched[eb]:
                    if blocked[ea] or blocked[eb]:
                        new_dirty[ea] = new_dirty[eb] = True
                    continue
                fa = vfo[vs[ea]:vs[ea + 1]]
                fb = vfo[vs[eb]:vs[eb + 1]]
                ra = F[fa].ravel()
                rb = F[fb].ravel()
                attempted[e] = True
                # условие связи: общие соседи — ровно две вершины против ребра
                if len(set(ra.tolist()) & set(rb.tolist())) != 4:
                    continue
                touched[ra] = True
                touched[rb] = True
                fan = set(fa.tolist())
                fan.update(fb.tolist())
                fan.discard(int(cf[e, 0]))
                fan.discard(int(cf[e, 1]))
                fan = np.fromiter(fan, np.int64, len(fan))
                acc.append(e)
                fans.append(fan)
            if not acc:
                break
            good, FF, cid, Vn_, reas = _validate(V, F, ce, cf, pos, np.asarray(acc), fans, tol, ref_dist, stats,
                                                 CP, po, ps)
            acc = np.asarray(acc)
            if len(good):
                ga = ce[acc[good], 0]
                gb = ce[acc[good], 1]
                V[ga] = pos[acc[good]]
                Qv[ga] += Qv[gb]
                for j in good.tolist():
                    ids, fto = reas[j]
                    pf[ids] = fto
                gmask = np.zeros(len(acc), bool)
                gmask[good] = True
                Fg = FF[gmask[cid]]
                remap = np.arange(len(V))
                remap[gb] = ga
                F[Fg] = remap[F[Fg]]
                kill[cf[acc[good]].ravel()] = True
                ring = F[Fg].ravel()
                blocked[ring] = True
                new_dirty[ring] = True
                applied += len(good)
            if len(good) < 0.1 * len(acc) + 50:
                break
        fmap = np.cumsum(~kill) - 1
        pf = fmap[pf]
        F = F[~kill]
        dirty = new_dirty
        if applied < 0.001 * len(F):
            break
    # убрать неиспользуемые вершины
    used = np.zeros(len(V), bool)
    used[F.ravel()] = True
    remap = np.cumsum(used) - 1
    return V[used], remap[F]


def _validate(V, F, ce, cf, pos, acc, fans, tol, ref_dist, stats, CP, po, ps):
    """Проверка набора схлопываний: нормали не переворачиваются, грани не вырождаются,
    поверхность остаётся в допуске (в обе стороны). Возвращает (номера годных, грани веера,
    номер кандидата у каждой грани веера, новые вершины граней)."""
    from .quad_remesh import _pt_tri_dist

    nfan = np.array([len(f) for f in fans])
    cid = np.repeat(np.arange(len(acc)), nfan)
    FF = np.concatenate(fans)
    old = F[FF]
    aa = ce[acc, 0][cid]
    bb = ce[acc, 1][cid]
    new = np.where((old == bb[:, None]) | (old == aa[:, None]), -1, old)
    P = pos[acc][cid]
    Vn = V[np.maximum(new, 0)]
    Vn[new < 0] = P[np.nonzero(new < 0)[0]]
    Vo = V[old]
    n_old = np.cross(Vo[:, 1] - Vo[:, 0], Vo[:, 2] - Vo[:, 0])
    n_new = np.cross(Vn[:, 1] - Vn[:, 0], Vn[:, 2] - Vn[:, 0])
    lo = np.linalg.norm(n_old, axis=1)
    ln = np.linalg.norm(n_new, axis=1)
    dotn = np.einsum("ij,ij->i", n_old, n_new) / np.maximum(lo * ln, 1e-30)

    def quality(T, l2):
        e2 = (np.linalg.norm(T[:, 1] - T[:, 0], axis=1) ** 2 + np.linalg.norm(T[:, 2] - T[:, 1], axis=1) ** 2
              + np.linalg.norm(T[:, 0] - T[:, 2], axis=1) ** 2)
        return l2 / np.maximum(e2, 1e-30)            # 2*площадь / сумма квадратов сторон

    qn, qo = quality(Vn, ln), quality(Vo, lo)
    # не переворачивать и не делать «иглы» хуже, чем были
    bad_f = (dotn < 0.2) | (ln < 1e-14) | ((qn < 0.03) & (qn < 0.8 * qo))
    bad = np.zeros(len(acc), bool)
    np.logical_or.at(bad, cid, bad_f)
    st_geom = int(bad.sum())
    # точки новых граней -> исходная поверхность
    cen = Vn.mean(axis=1)
    # (исходная -> новая проверяется ниже плотно, по контрольным точкам; здесь — ключевые точки)
    m01, m12, m20 = (Vn[:, 0] + Vn[:, 1]) / 2, (Vn[:, 1] + Vn[:, 2]) / 2, (Vn[:, 2] + Vn[:, 0]) / 2
    smp = np.concatenate([P, cen, m01, m12, m20, (m01 + cen) / 2, (m12 + cen) / 2, (m20 + cen) / 2])
    scid = np.tile(cid, 8)
    # большие грани — ещё и решёткой (иначе между точками может «провиснуть»)
    from .quad_remesh import lattice_samples
    big = np.nonzero((np.linalg.norm(Vn - np.roll(Vn, 1, axis=1), axis=2).max(axis=1) > SAMPLE) & ~bad[cid])[0]
    if len(big):
        Tb = Vn[big]
        ar = np.linalg.norm(np.cross(Tb[:, 1] - Tb[:, 0], Tb[:, 2] - Tb[:, 0]), axis=1) / 2
        sp = np.round(np.maximum(SAMPLE / 2, np.sqrt(ar / 300)), 2)
        lp_l, lf_l = [], []
        for spv in np.unique(sp):
            gi = np.nonzero(sp == spv)[0]
            a_, b_ = lattice_samples(Tb[gi].reshape(-1, 3), np.arange(len(gi) * 3).reshape(-1, 3), float(spv))
            lp_l.append(a_)
            lf_l.append(gi[b_])
        smp = np.vstack([smp] + lp_l)
        scid = np.r_[scid, cid[big[np.concatenate(lf_l)]]]
    m_ = ~bad[scid]
    if m_.any():
        far_ = ~ref_dist.within(smp[m_], tol)
        bad_s = np.zeros(len(acc), bool)
        np.logical_or.at(bad_s, scid[m_], far_)
        bad |= bad_s
    st_ref = int(bad.sum()) - st_geom
    # контрольные точки изменяемых граней (веер + две исчезающие) -> к ближайшей новой грани веера
    reas = {}
    jl, pl_, tl = [], [], []
    for j, e in enumerate(acc.tolist()):
        if bad[j]:
            continue
        fs = np.r_[fans[j], cf[e]]
        ids = np.concatenate([po[ps[f]:ps[f + 1]] for f in fs.tolist()])
        if len(ids) > 4000:
            bad[j] = True
            continue
        jl.append(j)
        pl_.append(ids)
    if jl:
        rows_of = {}
        order = np.argsort(cid, kind="stable")
        rs = np.searchsorted(cid[order], np.arange(len(acc) + 1))
        pk_l, pid_l, ti_l = [], [], []
        for k, j in enumerate(jl):
            rows = order[rs[j]:rs[j + 1]]
            ids = pl_[k]
            pk_l.append(np.repeat(np.full(len(ids), k), len(rows)))
            pid_l.append(np.repeat(np.arange(len(ids)), len(rows)) + 0)
            ti_l.append(np.tile(rows, len(ids)))
            rows_of[k] = rows
        pk = np.concatenate(pk_l)
        loc = np.concatenate(pid_l)
        ti = np.concatenate(ti_l)
        base = np.r_[0, np.cumsum([len(x) for x in pl_])]
        gp = base[pk] + loc                              # номер точки в общем списке
        allids = np.concatenate(pl_)
        dmin = np.full(len(allids), np.inf)
        best = np.zeros(len(allids), np.int64)
        CH = 4_000_000
        for st in range(0, len(gp), CH):
            sl = slice(st, st + CH)
            g_ = gp[sl]
            dd, _ = _pt_tri_dist(CP[allids[g_]], Vn[ti[sl], 0], Vn[ti[sl], 1], Vn[ti[sl], 2])
            # ближайшая грань: сначала минимум, потом та грань, что его дала
            prev = dmin[g_].copy()
            np.minimum.at(dmin, g_, dd)
            win = (dd <= dmin[g_]) & (dd < prev)
            best[g_[win]] = FF[ti[sl][win]]
        for k, j in enumerate(jl):
            dk = dmin[base[k]:base[k + 1]]
            if len(dk) and dk.max() > tol:
                bad[j] = True
            else:
                reas[j] = (pl_[k], best[base[k]:base[k + 1]])
    good = np.nonzero(~bad)[0]
    if stats is not None:
        stats.append((len(acc), st_geom, st_ref, int(bad.sum()) - st_geom - st_ref, len(good)))
    return good, FF, cid, Vn, reas


def pair_quads(V, F, cancel=None):
    """Склеить соседние треугольники в четырёхугольники. Возвращает (quads, rest_tris).
    Обход четырёхугольника идёт так же, как у треугольников (нормаль наружу сохраняется)."""
    F = np.asarray(F, np.int64)
    nf = len(F)
    E = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2)
    fid = np.repeat(np.arange(nf), 3)
    key = np.sort(E, axis=1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    ks = key[o]
    brk = np.r_[True, (ks[1:] != ks[:-1]).any(axis=1)]
    grp = np.cumsum(brk) - 1
    cnt = np.bincount(grp)
    first = np.nonzero(brk)[0]
    man = np.nonzero(cnt == 2)[0]
    pa = fid[o[first[man]]]
    pb = fid[o[first[man] + 1]]
    ok = pa != pb
    pa, pb = pa[ok], pb[ok]
    # пару образуют только треугольники ровно с одной общей стороной, пройденной навстречу
    # (там, где части модели касаются, бывают совпадающие или «встречные» треугольники)
    A, B = F[pa], F[pb]
    share = (A[:, :, None] == B[:, None, :]).sum(axis=(1, 2))
    fwdA = np.stack([A, np.roll(A, -1, axis=1)], axis=2)          # направленные стороны A
    fwdB = np.stack([B, np.roll(B, -1, axis=1)], axis=2)
    opp = ((fwdA[:, :, None, 0] == fwdB[:, None, :, 1]) & (fwdA[:, :, None, 1] == fwdB[:, None, :, 0])).any(axis=(1, 2))
    ok = (share == 2) & opp
    pa, pb = pa[ok], pb[ok]
    pl, _ = _face_planes(np.asarray(V, np.float64), F)
    cs = np.einsum("ij,ij->i", pl[pa, :3], pl[pb, :3])
    nb = [[] for _ in range(nf)]
    for x, y in zip(pa.tolist(), pb.tolist()):
        nb[x].append(y)
        nb[y].append(x)
    mate = np.full(nf, -1)
    for k in np.argsort(-cs, kind="stable").tolist():
        x, y = pa[k], pb[k]
        if mate[x] < 0 and mate[y] < 0:
            mate[x] = y
            mate[y] = x
    # недостающие пары: перестановка вдоль чередующейся цепочки (несколько попыток с разным
    # порядком соседей — простой поиск иногда «упирается» в замкнутые кольца)
    mate = mate.tolist()
    rng = np.random.default_rng(7)
    for attempt in range(6):
        free = [i for i in range(nf) if mate[i] < 0]
        if not free:
            break
        if attempt:
            for lst in nb:
                rng.shuffle(lst)
            rng.shuffle(free)
        for s in free:
            if cancel and cancel():
                return None
            if mate[s] >= 0:
                continue
            par = {s: -1}
            dq = deque([s])
            end = -1
            while dq and end < 0:
                u = dq.popleft()
                for x in nb[u]:
                    if x in par:
                        continue
                    if mate[x] < 0:
                        par[x] = u
                        end = x
                        break
                    y = mate[x]
                    if y in par:
                        continue
                    par[x] = u
                    par[y] = x
                    dq.append(y)
                if len(par) > 400_000:
                    break
            if end < 0:
                continue
            x = end
            while True:
                u = par[x]
                nxt = par[u]
                mate[x] = u
                mate[u] = x
                if u == s:
                    break
                x = nxt
    # редкие оставшиеся: поиск в глубину (вершина не повторяется только на самой цепочке —
    # так проходятся и нечётные кольца, где поиск в ширину сдаётся); с ограничением шагов
    for s in [i for i in range(nf) if mate[i] < 0]:
        if mate[s] >= 0:
            continue
        path = [s]
        on = {s}
        its = [iter(nb[s])]
        steps = 0
        found = False
        while its and steps < 300_000:
            steps += 1
            x = next(its[-1], None)
            if x is None:
                its.pop()
                if len(path) > 1:
                    on.discard(path.pop())
                    on.discard(path.pop())
                continue
            if x in on:
                continue
            if mate[x] < 0:
                path.append(x)
                found = True
                break
            y = mate[x]
            if y in on or len(path) > 400:
                continue
            path += [x, y]
            on.update((x, y))
            its.append(iter(nb[y]))
        if found:
            # path: s, x1, y1, x2, y2, ..., end — новые пары (s,x1), (y1,x2), ..., (yk, end)
            for k in range(0, len(path), 2):
                u_, v_ = path[k], path[k + 1]
                mate[u_] = v_
                mate[v_] = u_
    mate = np.asarray(mate)
    i = np.nonzero(mate > np.arange(nf))[0]
    j = mate[i]
    A, B = F[i], F[j]
    # общая сторона: вершина A, которой нет в B, — «своя»; вставляем вершину B между
    quads = np.empty((len(i), 4), np.int64)
    inB = (A[:, :, None] == B[:, None, :]).any(axis=2)          # (n,3)
    k = (~inB).argmax(axis=1)                                     # своя вершина A
    a0 = A[np.arange(len(i)), k]
    a1 = A[np.arange(len(i)), (k + 1) % 3]
    a2 = A[np.arange(len(i)), (k + 2) % 3]
    inA = (B[:, :, None] == A[:, None, :]).any(axis=2)
    ob = B[np.arange(len(i)), (~inA).argmax(axis=1)]
    quads[:] = np.column_stack([a0, a1, ob, a2])
    rest = F[mate < 0]
    return quads, rest
