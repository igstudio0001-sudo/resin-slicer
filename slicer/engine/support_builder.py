"""Support Graph engine with tilted pillars, tree cross-bracing,
multi-shape rafts, cone/sphere/bar tips, and the multi-step Magic Support pipeline.

Where to put supports is decided in `algorithms/supports.py`; here they get their bodies:
- Tilted/bent pillar foot routing (up to 30 deg obstacle avoidance around overhangs).
- Tree trunk cross-bracing: merged tree trunks AND standalone pillars are
  cross-braced together into a rigid lattice.
- Multi-shape rafts: `contour`, `skate`, `rectangle`/`plate`, and `cross_grid`.
- Tip geometry: `cone`, `sphere` (easy snap-off ball contact), and `bar`.
- Magic Support: Repair -> Auto-Orient -> Lift -> Multi-tier Heavy/Medium/Light
  Auto Supports -> Tree Merge -> Cross-Brace -> Raft.
"""
from __future__ import annotations

import hashlib
import math
import threading
import uuid
import warnings
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import trimesh
from scipy.spatial import Delaunay
from scipy.spatial.transform import Rotation
from shapely.geometry import MultiPoint, Polygon, box as shapely_box
from shapely.ops import unary_union

from slicer.engine.auto_orient import auto_orient, fit_to_bed
from slicer.engine.contracts import AutoOrientResult, HoleSpec
from slicer.engine.adapters import (
    analyze_mesh,
    fill_thin_cavities,
    generate_auto_supports,
    graph_to_support_points,
    merge_trees,
    repair_mesh,
    support_points_to_graph,
)
from slicer.model.contracts import (
    CancelFlag,
    ProgressCallback,
    RaftConfig,
    SupportEdge,
    SupportEdgeKind,
    SupportGraph,
    SupportNode,
    SupportNodeKind,
    SupportProfile,
)


@dataclass
class MagicSupportResult:
    """Complete output of the multi-step `magic_support_pipeline`."""

    mesh: trimesh.Trimesh
    rot_deg_xyz: tuple[float, float, float]
    lift_mm: float
    graph: SupportGraph
    support_mesh: trimesh.Trimesh | None
    repair_report: dict[str, Any] = field(default_factory=dict)
    orient_result: AutoOrientResult | None = None
    steps_log: list[str] = field(default_factory=list)
    holes: list[HoleSpec] = field(default_factory=list)  # отверстия там, где они теперь
    turn: np.ndarray = field(default_factory=lambda: np.eye(3))  # поворот, который добавлен к прежнему положению
    repaired: trimesh.Trimesh | None = None  # исправленная сетка на прежнем месте; `None` — исправлять было нечего
    info: dict[str, int] = field(default_factory=dict)  # `clear_holes` и `hands_lost` — ручных опор не вернулось


# ---------------------------------------------------------------------------
# Geometry Primitives for Graph Meshing
# ---------------------------------------------------------------------------


def _make_tapered_strut(
    a: tuple[float, float, float] | np.ndarray,
    b: tuple[float, float, float] | np.ndarray,
    r_a: float,
    r_b: float,
    sections: int = 10,
) -> tuple[np.ndarray, np.ndarray] | None:
    pa = np.asarray(a, dtype=np.float64)
    pb = np.asarray(b, dtype=np.float64)
    d = pb - pa
    ln = float(np.linalg.norm(d))
    if ln < 1e-5:
        return None
    w = d / ln
    u = _cross(w, (1.0, 0.0, 0.0) if abs(w[2]) > 0.9 else (0.0, 0.0, 1.0))
    u /= np.linalg.norm(u)
    v = _cross(w, u)
    cos, sin, faces = _strut_pattern(sections)
    ring = cos * u + sin * v
    verts = np.vstack([pa + r_a * ring, pb + r_b * ring, pa[None], pb[None]])
    return verts, faces


def _cross(a: Any, b: Any) -> np.ndarray:
    """`np.cross` на паре векторов медленнее всей остальной стойки, а стоек у большой модели тысячи."""
    (ax, ay, az), (bx, by, bz) = map(float, a), map(float, b)
    return np.array([ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx])


@lru_cache(maxsize=16)
def _strut_pattern(sections: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Косинусы и синусы по окружности (столбцами) и грани стойки: у всех стоек с одним числом граней они общие."""
    t = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    idx = np.arange(sections, dtype=np.int64)
    nxt = (idx + 1) % sections
    cb, ct = 2 * sections, 2 * sections + 1
    faces = np.vstack(
        [
            np.column_stack([idx, nxt, sections + nxt]),
            np.column_stack([idx, sections + nxt, sections + idx]),
            np.column_stack([np.full(sections, cb), nxt, idx]),
            np.column_stack([np.full(sections, ct), sections + idx, sections + nxt]),
        ]
    )
    return np.cos(t)[:, None], np.sin(t)[:, None], faces


def _make_sphere(center: tuple[float, float, float] | np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    unit_v, unit_f = _unit_sphere()
    return unit_v * max(0.05, float(radius)) + np.asarray(center, dtype=np.float64), unit_f


@lru_cache(maxsize=1)
def _unit_sphere() -> tuple[np.ndarray, np.ndarray]:
    """Единичный шар-заготовка: строить его заново для каждого узла опор слишком долго."""
    sph = trimesh.creation.icosphere(subdivisions=1, radius=1.0)
    return np.asarray(sph.vertices, dtype=np.float64), np.asarray(sph.faces, dtype=np.int64)


# ---------------------------------------------------------------------------
# Tilted / Bent Pillar Foot Positioning (up to 30 deg obstacle avoidance)
# ---------------------------------------------------------------------------


_surface_cache: OrderedDict[bytes, Any] = OrderedDict()
_surface_lock = threading.Lock()


def surface_index(verts: np.ndarray, faces: np.ndarray) -> Any:
    """Индекс «высоты модели над точкой (x, y)». Построить его на большой модели долго,
    а нужен он каждой опоре, поэтому последние несколько хранятся (по содержимому сетки)."""
    from slicer.algorithms.supports import _SurfaceZ

    v = np.ascontiguousarray(verts, dtype=np.float64)
    f = np.ascontiguousarray(faces, dtype=np.int64)
    key = hashlib.blake2b(v, digest_size=16).digest() + hashlib.blake2b(f, digest_size=16).digest()
    with _surface_lock:
        surf = _surface_cache.get(key)
        if surf is not None:
            _surface_cache.move_to_end(key)
            return surf
    surf = _SurfaceZ(trimesh.Trimesh(v, f, process=False))
    with _surface_lock:
        _surface_cache[key] = surf
        while len(_surface_cache) > 3:
            _surface_cache.popitem(last=False)
    return surf


def _segment_hits_mesh(
    surf: Any,
    p0: np.ndarray,
    p1: np.ndarray,
    samples: int = 8,
    margin_mm: float = 0.25,
) -> bool:
    """Check whether segment `(p0, p1)` intersects or passes inside the mesh."""
    from slicer.algorithms.supports import count_walls

    # Шаг не больше 0,3 мм: при редких точках тонкая стенка терялась
    samples = max(samples, int(math.ceil(float(np.linalg.norm(p1 - p0)) * 0.8 / 0.3)) + 1)
    if abs(p1[0] - p0[0]) < 1e-9 and abs(p1[1] - p0[1]) < 1e-9:  # отвесно — хватает одного луча
        zs, _ = surf.hits(float(p0[0]), float(p0[1]))
        lo, hi = sorted(float(p0[2] + (p1[2] - p0[2]) * t) for t in (0.15, 0.95))
        if np.any((zs > lo - margin_mm) & (zs < hi + margin_mm)):
            return True
        return bool(len(zs)) and count_walls(zs[zs > hi]) % 2 == 1
    for t in np.linspace(0.15, 0.95, samples):
        q = p0 + (p1 - p0) * float(t)
        zs, _ = surf.hits(float(q[0]), float(q[1]))
        if not len(zs):
            continue
        # Inside mesh (odd number of hits above) or grazing surface
        if count_walls(zs[zs > q[2] + 1e-3]) % 2 == 1:
            return True
        if np.any(np.abs(zs - q[2]) < margin_mm):
            return True
    return False


def _segments_hit_mesh(surf: Any, p0: np.ndarray, p1: np.ndarray, margin_mm: float = 0.25) -> np.ndarray:
    """`_segment_hits_mesh` сразу для многих наклонных отрезков (N, 3): какие задевают модель."""
    p0, p1 = np.asarray(p0, dtype=np.float64), np.asarray(p1, dtype=np.float64)
    n = np.maximum(8, np.ceil(np.linalg.norm(p1 - p0, axis=1) * 0.8 / 0.3).astype(np.int64) + 1)
    seg = np.repeat(np.arange(len(n)), n)
    step = np.arange(len(seg)) - np.repeat(np.cumsum(n) - n, n)
    q = p0[seg] + (p1 - p0)[seg] * (0.15 + 0.8 * step / (n[seg] - 1))[:, None]
    who, zs, _ = surf.hits_many(q[:, :2])
    bad = np.zeros(len(n), dtype=bool)
    bad[seg[who[np.abs(zs - q[who, 2]) < margin_mm]]] = True
    up = zs > q[who, 2] + 1e-3
    who, zs = who[up], zs[up]
    order = np.lexsort((zs, who))
    who, zs = who[order], zs[order]
    # Стык двух граней даёт два попадания в одну стенку — считаем их за одно, как `count_walls`
    wall = np.ones(len(who), dtype=bool)
    wall[1:] = (who[1:] != who[:-1]) | (np.diff(zs) > 1e-4)
    bad[seg[np.bincount(who[wall], minlength=len(q)) % 2 == 1]] = True
    return bad


def _clear_foot(
    surf: Any, p0: np.ndarray, base_z: float, max_tilt_deg: float
) -> tuple[tuple[float, float, float], bool] | None:
    """Свободный путь от `p0` до стола: `(место на столе, наклонная ли)` или `None`.

    `max_tilt_deg <= 0` — только прямо вниз.
    """
    h = float(p0[2] - base_z)
    if h <= 0.2:
        return (float(p0[0]), float(p0[1]), float(base_z)), False

    # Check straight vertical drop first
    p_vert = np.array([p0[0], p0[1], base_z], dtype=np.float64)
    if not _segment_hits_mesh(surf, p0, p_vert):
        return (float(p_vert[0]), float(p_vert[1]), float(base_z)), False

    if max_tilt_deg <= 0.0:
        return None
    max_ang = min(30.0, max(5.0, float(max_tilt_deg)))
    for tilt_deg in (8.0, 15.0, 22.0, max_ang):
        if tilt_deg > max_ang + 1e-3:
            continue
        r_xy = h * math.tan(math.radians(tilt_deg))
        for az_idx in range(16):
            ang = 2.0 * math.pi * az_idx / 16.0
            cand = np.array([p0[0] + r_xy * math.cos(ang), p0[1] + r_xy * math.sin(ang), base_z], dtype=np.float64)
            if not _segment_hits_mesh(surf, p0, cand):
                return (float(cand[0]), float(cand[1]), float(base_z)), True

    return None


def _graph_params(graph: SupportGraph, profile: SupportProfile) -> dict[str, Any]:
    """Параметры профиля для `algorithms/supports.py`, с подошвой именно этого набора опор."""
    p = profile.to_params()
    p["raft"] = bool(graph.raft.enabled)
    p["raft_h"] = float(graph.raft.thickness_mm)
    return p


def joined(graph: SupportGraph, extra: SupportGraph) -> SupportGraph:
    """Опоры `extra` вдобавок к `graph`, подошва остаётся от `graph`."""
    return SupportGraph(
        nodes=[*graph.nodes, *extra.nodes],
        edges=[*graph.edges, *extra.edges],
        raft=graph.raft,
        profile_name=graph.profile_name,
    )


def _with_points(
    graph: SupportGraph, points: list[Any], profile: SupportProfile, mark: str = "m"
) -> SupportGraph:
    """Добавить к `graph` опоры, заданные точками `SupportPoint` (кончик, опора на модель, наклон).

    С `mark` начинаются имена новых узлов: «m» — опоры поставлены руками, «a» — авто-опоры.
    """
    prof = replace(profile, raft=bool(graph.raft.enabled), raft_h=float(graph.raft.thickness_mm))
    extra = support_points_to_graph(points, prof)
    uid = uuid.uuid4().hex[:8]
    uid = f"{mark}{uid}"
    nodes = [replace(n, id=f"{uid}_{n.id}") for n in extra.nodes]
    edges = [replace(e, id=f"{uid}_{e.id}", a=f"{uid}_{e.a}", b=f"{uid}_{e.b}") for e in extra.edges]
    return joined(graph, SupportGraph(nodes=nodes, edges=edges))


# ---------------------------------------------------------------------------
# Дренажные отверстия: опора может закрыть не больше 30 % (решение пользователя от 14.12.2026)
# ---------------------------------------------------------------------------

HOLE_BLOCK_LIMIT = 0.3


def _kind(x: Any) -> str:
    return str(getattr(x.kind, "value", x.kind))


def contacts(graph: SupportGraph) -> list[SupportNode]:
    """Кончики, которыми опоры держат модель (без тех, что стоят на ней снизу)."""
    return [n for n in graph.nodes if _kind(n) == "tip" and n.normal[2] <= 0.5]


def _hole_frame(h: HoleSpec) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Середина входа, направление наружу и две оси в плоскости отверстия."""
    out = np.asarray(h.normal_xyz, dtype=np.float64)
    out = out / max(1e-12, float(np.linalg.norm(out)))
    u = np.cross(out, (0.0, 0.0, 1.0) if abs(out[2]) < 0.9 else (1.0, 0.0, 0.0))
    u /= np.linalg.norm(u)
    return np.asarray(h.pos_xyz, dtype=np.float64), out, u, np.cross(out, u)


def _hole_depth_at(h: HoleSpec, point: Any) -> float | None:
    """На какой глубине отверстия находится точка; `None` — она не в отверстии."""
    c, out, _u, _w = _hole_frame(h)
    rel = np.asarray(point, dtype=np.float64) - c
    deep = -float(rel @ out)
    inside = -0.3 <= deep <= h.depth_mm and float(np.linalg.norm(rel + deep * out)) < h.outer_r_mm
    return deep if inside else None


def _support_parts(graph: SupportGraph) -> list[list[int]]:
    """Номера рёбер каждой отдельной опоры: дерево — одна опора, поперечная связь — сама по себе."""
    parent: dict[str, str] = {}

    def root(i: str) -> str:
        parent.setdefault(i, i)
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for e in graph.edges:
        if _kind(e) != "brace":
            parent[root(e.a)] = root(e.b)
    parts: dict[Any, list[int]] = {}
    for i, e in enumerate(graph.edges):
        parts.setdefault(i if _kind(e) == "brace" else root(e.a), []).append(i)
    return list(parts.values())


def hole_blockers(graph: SupportGraph, holes: list[HoleSpec]) -> list[tuple[list[int], float]]:
    """Опоры и связи, которые закрывают отверстие больше чем на 30 %: `(номера рёбер, закрытая доля)`.

    Из отверстия наружу идут лучи (два диаметра, минимум 5 мм); доля лучей, которые упёрлись в опору, и есть
    закрытая часть. Кончик внутри самого отверстия ничего не держит — такая опора мешает целиком.
    """
    nodes = graph.node_map()
    if not holes or not graph.edges or any(e.a not in nodes or e.b not in nodes for e in graph.edges):
        return []
    a = np.array([nodes[e.a].pos for e in graph.edges], dtype=np.float64)
    ab = np.array([nodes[e.b].pos for e in graph.edges], dtype=np.float64) - a
    ra = np.array([e.d_start for e in graph.edges], dtype=np.float64) / 2
    rb = np.array([e.d_end for e in graph.edges], dtype=np.float64) / 2
    size2 = np.maximum(1e-12, (ab * ab).sum(axis=1))
    worst: dict[int, float] = {}
    parts: list[list[int]] | None = None
    x, y = np.meshgrid(np.linspace(-1, 1, 15), np.linspace(-1, 1, 15))
    disc = x**2 + y**2 <= 1
    for h in holes:
        c, out, u, w = _hole_frame(h)
        r = h.diameter_mm / 2
        length = max(5.0, 4 * r)
        k = np.clip(((c - a) * ab).sum(axis=1) / size2, 0.0, 1.0)
        near = np.linalg.norm(a + k[:, None] * ab - c, axis=1) < max(length, h.depth_mm) + h.outer_r_mm + np.maximum(ra, rb)
        if not near.any():
            continue
        start = c + r * (x[disc][:, None] * u + y[disc][:, None] * w)
        t = np.arange(0.0, length + 0.1, 0.2)
        rays = (start[None] + t[:, None, None] * out).reshape(-1, 3)
        parts = _support_parts(graph) if parts is None else parts
        for n, part in enumerate(parts):
            if not near[part].any():
                continue
            ends = {i for e in part for i in (graph.edges[e].a, graph.edges[e].b)}
            if any(_kind(nodes[i]) == "tip" and _hole_depth_at(h, nodes[i].pos) is not None for i in ends):
                worst[n] = 1.0
                continue
            hit = np.zeros(len(rays), dtype=bool)
            for i in (i for i in part if near[i]):
                along = np.clip((rays - a[i]) @ ab[i] / size2[i], 0.0, 1.0)
                hit |= np.linalg.norm(rays - a[i] - along[:, None] * ab[i], axis=1) <= ra[i] + (rb[i] - ra[i]) * along
            worst[n] = max(worst.get(n, 0.0), float(hit.reshape(len(t), -1).any(axis=0).mean()))
    return [(parts[n], share) for n, share in worst.items() if share > HOLE_BLOCK_LIMIT]


def braces_on(graph: SupportGraph, posts: set[int]) -> set[int]:
    """Номера распорок, которые хотя бы одним концом держатся за стойки с номерами `posts`."""
    nodes = graph.node_map()
    held = [e for i, e in enumerate(graph.edges) if i in posts and _kind(e) != "brace"]
    braces = [i for i, e in enumerate(graph.edges) if i not in posts and _kind(e) == "brace"]
    if not held or not braces:
        return set()
    names = {i for e in held for i in (e.a, e.b)}
    on = np.array([graph.edges[i].a in names or graph.edges[i].b in names for i in braces])
    ends = np.array([(nodes[graph.edges[i].a].pos, nodes[graph.edges[i].b].pos) for i in braces], dtype=np.float64)
    for p in held:
        p0, p1 = (np.asarray(nodes[i].pos, dtype=np.float64) for i in (p.a, p.b))
        k = np.clip((ends - p0) @ (p1 - p0) / max(1e-12, float((p1 - p0) @ (p1 - p0))), 0.0, 1.0)
        on |= (np.linalg.norm(ends - p0 - k[..., None] * (p1 - p0), axis=2) < 0.05).any(axis=1)
    return {i for i, yes in zip(braces, on) if yes}


def without_edges(graph: SupportGraph, gone: set[int]) -> SupportGraph:
    """Убрать связи с этими номерами, их узлы и распорки, которые остались бы висеть без стойки."""
    gone = gone | braces_on(graph, gone)
    edges = [e for i, e in enumerate(graph.edges) if i not in gone]
    used = {i for e in edges for i in (e.a, e.b)}
    return SupportGraph(
        nodes=[n for n in graph.nodes if n.id in used], edges=edges, raft=graph.raft, profile_name=graph.profile_name
    )


def drop_blockers(graph: SupportGraph, holes: list[HoleSpec]) -> SupportGraph:
    bad = hole_blockers(graph, holes)
    return without_edges(graph, {i for part, _share in bad for i in part}) if bad else graph


def clear_holes(
    verts: np.ndarray, faces: np.ndarray, graph: SupportGraph, holes: list[HoleSpec], profile: SupportProfile
) -> tuple[SupportGraph, dict[str, int]]:
    """Освободить дренажные отверстия: каждую опору, которая закрывает больше 30 %, поставить рядом.

    Авто-опоры, попавшие в само отверстие, расходятся по его краю: край печатается первым и должен на что-то
    опираться. Дерево, которое мешает, разбирается на отдельные стойки. Где рядом места нет — опора убирается.
    Сводка: `hole` — сколько опор мешало, `hole_new` — сколько встало рядом, `hole_manual` — сколько ручных
    пришлось убрать совсем, `hole_lost` — сколько мест осталось без опоры поблизости. Если ничего не мешало,
    возвращается тот же самый граф.
    """
    from slicer.algorithms.supports import SupportPoint, faces_down, fit_head

    info = {"hole": 0, "hole_new": 0, "hole_manual": 0, "hole_lost": 0}
    bad = hole_blockers(graph, holes)
    if not bad:
        return graph, info
    gone = {i for part, _share in bad for i in part}
    rest = without_edges(graph, gone)
    posts = [graph.edges[i] for i in sorted(gone) if _kind(graph.edges[i]) != "brace"]
    if not posts:
        return rest, info
    names = {i for e in posts for i in (e.a, e.b)}
    old, _braces, _trees = graph_to_support_points(
        SupportGraph(nodes=[n for n in graph.nodes if n.id in names], edges=posts, raft=graph.raft), profile
    )
    surf = surface_index(verts, faces)
    base = _graph_params(graph, profile)
    spacing = float(base["spacing"])
    alone = SupportGraph(raft=graph.raft)
    standing = [np.array(n.pos) for n in contacts(rest)]
    placed: list[SupportPoint] = []

    def put(sp: SupportPoint, x: float, y: float, z: float, reach: float, gap: float) -> bool:
        """Поставить `sp` в (x, y) на поверхность около высоты z, если там есть место и отверстия свободны."""
        zs, nz, fid = surf.hits_idx(x, y)
        fits = [j for j in range(len(zs)) if abs(zs[j] - z) <= reach and faces_down(zs, nz, j)]
        if not fits:
            return False
        j = min(fits, key=lambda j: abs(zs[j] - z))
        at = (float(x), float(y), float(zs[j]))
        if any(np.linalg.norm(q - at) < gap for q in standing):
            return False
        opts = {k: v for k, v in (sp.opts or {}).items() if k != "head"}
        n = surf.normals[fid[j]]
        for normal in ((-n if n[2] > 0 else n, None) if profile.adaptive else (None,)):
            ok, land, head = fit_head(surf, at, normal, {**base, **opts})
            if not ok:
                continue
            new = SupportPoint(at, land, sp.kind, ({**opts, "head": head} if head is not None else opts) or None)
            if not hole_blockers(_with_points(alone, [new], profile), holes):
                standing.append(np.array(at))
                placed.append(new)
                return True
        return False

    aside: list[SupportPoint] = []
    rims: dict[int, list[tuple[SupportPoint, float]]] = {}
    for sp in old:
        deep = [(k, d) for k, h in enumerate(holes) if (d := _hole_depth_at(h, sp.tip)) is not None]
        if sp.kind == "auto" and deep:
            rims.setdefault(deep[0][0], []).append((sp, deep[0][1]))
        else:
            aside.append(sp)
    for k, inside in rims.items():
        h = holes[k]
        c, out, u, w = _hole_frame(h)
        c = c - out * float(np.mean([d for _sp, d in inside]))  # у сквозного отверстия опора могла быть на выходе
        r = h.outer_r_mm + float((inside[0][0].opts or {}).get("tip_d", base["tip_d"])) / 2 + 0.3
        turn = np.linspace(0.0, 2 * math.pi, max(8, math.ceil(2 * math.pi * r / 0.8)), endpoint=False)
        spots = [c + r * (math.cos(t) * u + math.sin(t) * w) for t in turn]
        for q in sorted(spots, key=lambda q: round(float(q[2]), 1)):  # нижняя точка края печатается первой
            put(inside[0][0], float(q[0]), float(q[1]), float(q[2]), r, 0.7 * spacing)
        if not any(np.linalg.norm(q - c) < r + spacing for q in standing):
            aside.extend(sp for sp, _d in inside)
    for sp in aside:
        x, y, z = (float(v) for v in sp.tip)
        far = 2 * max(h.outer_r_mm for h in holes) + float(base["pillar_d"]) + 2.0
        done = put(sp, x, y, z, 0.3, 0.0) or any(
            put(sp, x + q * math.cos(t), y + q * math.sin(t), z, 1.5 * q + 0.3, 0.4 * spacing)
            for q in np.arange(0.4, far, 0.4)
            for t in np.arange(16) * math.pi / 8
        )
        if not done:
            info["hole_manual"] += sp.kind == "manual"
            info["hole_lost"] += not any(np.linalg.norm(q - sp.tip) < spacing for q in standing)
    info["hole"], info["hole_new"] = len(old), len(placed)

    result = rest
    for kind, mark in (("auto", "a"), ("manual", "m")):
        points = [sp for sp in placed if sp.kind == kind]
        result = _with_points(result, points, profile, mark=mark) if points else result
    if any(_kind(e) == "brace" for e in graph.edges):
        result = drop_blockers(add_tree_and_pillar_braces(result, profile, verts=verts, faces=faces), holes)
    return result, info


def fill_near(
    verts: np.ndarray,
    faces: np.ndarray,
    graph: SupportGraph,
    spots: list[tuple[tuple[float, float, float], float]],
    profile: SupportProfile,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
) -> tuple[SupportGraph, int]:
    """Отверстия убрали: вернуть авто-опоры, которые стояли бы на их месте. `spots` — `(точка на столе, радиус)`."""
    from slicer.algorithms.supports import find_support_points

    def prog(k: int, total: int) -> None:
        if cancel_flag is not None and cancel_flag.is_set():
            raise RuntimeError("Support refill cancelled")
        if progress_cb is not None:
            progress_cb(k / max(1, total), "Опоры на месте отверстия")

    p = _graph_params(graph, profile)
    mesh = trimesh.Trimesh(np.asarray(verts, np.float64), np.asarray(faces, np.int64), process=False)
    standing = [n.pos for n in contacts(graph)]
    points = [
        sp
        for sp in find_support_points(mesh, p, progress=prog)
        if any(math.dist(sp.tip, c) <= r + 0.3 for c, r in spots)
        and all(math.dist(sp.tip, q) >= 0.4 * float(p["spacing"]) for q in standing)
    ]
    return (_with_points(graph, points, profile, mark="a") if points else graph), len(points)


_ISLAND_SEARCH_MM = (0.0, 0.05, 0.1, 0.2)
_EIGHT_DIRS = tuple((math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8))


def support_islands(
    models: dict[str, tuple[np.ndarray, np.ndarray, SupportGraph]],
    hits: list[Any],
    layer_h: float,
    profile: SupportProfile,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
    holes: dict[str, list[HoleSpec]] | None = None,
) -> tuple[dict[str, SupportGraph], int, dict[str, int]]:
    """Поставить опору под низ каждого острова (`holes` — отверстия моделей, их опоры не закрывают).

    Возвращает `(новые наборы опор по моделям, сколько поставлено, причины отказов)`.
    Остров на самой опоре или подошве не подпирается: под ним уже опора.
    """
    from slicer.algorithms.supports import SupportPoint, faces_down, fit_head

    surfs = {nid: surface_index(v, f) for nid, (v, f, _g) in models.items() if len(f)}
    tips = {
        nid: np.array([n.pos for n in g.nodes if n.kind == SupportNodeKind.TIP], dtype=np.float64).reshape(-1, 3)
        for nid, (_v, _f, g) in models.items()
    }
    plan: dict[str, list[Any]] = {}
    reasons: dict[str, int] = {}
    seen: list[tuple[float, float, float]] = []
    placed = 0
    order = sorted(hits, key=lambda i: i.z_mm)
    for k, isl in enumerate(order):
        if cancel_flag is not None and cancel_flag.is_set():
            return {}, 0, {}
        if progress_cb is not None and k % 8 == 0:
            progress_cb(k / max(1, len(order)), f"Поддержка островков: {k}/{len(order)}")
        x, y = (float(c) for c in isl.centroid_xy_mm)
        z0 = float(isl.z_mm) - layer_h / 2.0
        if any(abs(x - a) < 0.3 and abs(y - b) < 0.3 and abs(z0 - c) < 0.5 for a, b, c in seen):
            continue  # то же место на соседнем слое
        seen.append((x, y, z0))

        best = None  # (расстояние, модель, x, y, высота, нормаль)
        for r in _ISLAND_SEARCH_MM:  # середина крошечного острова бывает чуть мимо поверхности
            for px, py in ((x + r * c, y + r * s) for c, s in (_EIGHT_DIRS if r else ((0.0, 0.0),))):
                for nid, surf in surfs.items():
                    zs, nz, fid = surf.hits_idx(px, py)
                    for j in range(len(zs)):
                        d = abs(float(zs[j]) - z0)
                        if d <= layer_h * 1.5 + 0.05 and (best is None or d < best[0]) and faces_down(zs, nz, j):
                            n = surf.normals[fid[j]]
                            best = (d, nid, px, py, float(zs[j]), -n if n[2] > 0 else n)
            if best is not None:
                break
        if best is None:
            why = "низ острова на модели не найден"
            reasons[why] = reasons.get(why, 0) + 1
            continue
        _, nid, x, y, z, n = best
        if len(tips[nid]) and (np.linalg.norm(tips[nid] - (x, y, z), axis=1) < 0.3).any():
            why = "опора уже стоит"
            reasons[why] = reasons.get(why, 0) + 1
            continue
        p = _graph_params(models[nid][2], profile)
        ok, land, head = fit_head(surfs[nid], (x, y, z), n if profile.adaptive else None, p)
        if not ok:
            why = "снизу слишком близко модель или стол"
            reasons[why] = reasons.get(why, 0) + 1
            continue
        plan.setdefault(nid, []).append(
            SupportPoint((x, y, z), land, "manual", {"head": head} if head is not None else None)
        )
        placed += 1
    graphs = {nid: _with_points(models[nid][2], pts, profile) for nid, pts in plan.items()}
    for nid, own in (holes or {}).items():
        if nid in graphs:
            graphs[nid], info = clear_holes(models[nid][0], models[nid][1], graphs[nid], own, profile)
            if info["hole_manual"]:
                placed -= info["hole_manual"]
                reasons["опора закрыла бы дренажное отверстие"] = info["hole_manual"]
    return graphs, placed, reasons


def drop_detached(
    graph: SupportGraph, verts: np.ndarray, faces: np.ndarray, tol_mm: float = 0.3
) -> tuple[SupportGraph, int]:
    """Убрать опоры, которые больше не касаются модели (её повернули или растянули).

    Связанные между собой узлы — одна опора или дерево; если от модели отошёл хоть один
    кончик, убирается вся группа. Возвращает `(оставшиеся, сколько кончиков убрано)`.
    """
    surf = surface_index(verts, faces)
    parent = {n.id: n.id for n in graph.nodes}

    def root(i: str) -> str:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for e in graph.edges:
        if e.a in parent and e.b in parent:
            parent[root(e.a)] = root(e.b)

    bad: set[str] = set()
    for n in graph.nodes:
        if n.kind == SupportNodeKind.TIP:
            zs, _ = surf.hits(float(n.pos[0]), float(n.pos[1]))
            if not len(zs) or float(np.abs(zs - n.pos[2]).min()) > tol_mm:
                bad.add(root(n.id))
    if not bad:
        return graph, 0
    # Поперечные связи держатся за стойки, но рёбрами с ними не соединены: убираем и их
    held = {root(n.id) for n in graph.nodes if n.kind == SupportNodeKind.TIP} - bad
    nodes = [n for n in graph.nodes if root(n.id) in held]
    kept = {n.id for n in nodes}
    gone = sum(n.kind == SupportNodeKind.TIP and n.id not in kept for n in graph.nodes)
    edges = [e for e in graph.edges if e.a in kept and e.b in kept]
    return SupportGraph(nodes=nodes, edges=edges, raft=graph.raft, profile_name=graph.profile_name), gone


def rebuild_supports(
    verts: np.ndarray,
    faces: np.ndarray,
    graph: SupportGraph,
    delta: np.ndarray,
    profile: SupportProfile,
    *,
    refill: bool,
    holes: list[HoleSpec] | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
) -> tuple[SupportGraph, dict[str, int]]:
    """Перестроить опоры после поворота, масштаба, зеркала или подъёма модели.

    `delta` ставит прежние кончики туда, где эти места модели теперь (`ModelNode.supports_delta`);
    колонны строятся от них заново. Кончики, которые смотрят вверх или упёрлись в модель, убираются.
    `refill` — добрать авто-опоры там, где модель осталась без опоры. Толщина кончиков не меняется.
    Возвращает опоры и сводку: `kept`, `added`, `removed`, `removed_manual`, причины из `rebuild_points` и
    то, что сделано у дренажных отверстий (`clear_holes`).
    """
    from slicer.algorithms.supports import rebuild_points, tree_groups

    old, braces, trees = graph_to_support_points(graph, profile)
    for sp in old:
        sp.tip = tuple(float(c) for c in delta[:3, :3] @ np.asarray(sp.tip) + delta[:3, 3])
        sp.land = None
        head = (sp.opts or {}).get("head")
        if head is not None:
            d = delta[:3, :3] @ np.asarray(head)
            d = d / max(1e-12, float(np.linalg.norm(d)))
            if d[2] < 0.0 and math.hypot(d[0], d[1]) < 0.05:
                del sp.opts["head"]  # наконечник смотрит прямо вниз — это обычная опора
            else:
                sp.opts["head"] = tuple(float(c) for c in d)

    def prog(k: int, total: int) -> None:
        if cancel_flag is not None and cancel_flag.is_set():
            raise RuntimeError("Support rebuild cancelled")
        if progress_cb is not None:
            progress_cb(0.9 * k / max(1, total), "Перестраиваю опоры")

    mesh = trimesh.Trimesh(np.asarray(verts, np.float64), np.asarray(faces, np.int64), process=False)
    p = _graph_params(graph, profile)
    shrunk = float(np.linalg.svd(delta[:3, :3], compute_uv=False).min()) < 0.999
    points, info = rebuild_points(mesh, old, p, regenerate=refill, progress=prog, dedupe=shrunk)
    prof = replace(profile, raft=bool(graph.raft.enabled), raft_h=float(graph.raft.thickness_mm))
    groups = tree_groups(points, params=p, model=mesh) if trees or (refill and profile.tree_enabled) else []
    out = support_points_to_graph(points, prof, trees=groups)
    out.raft, out.profile_name = graph.raft, graph.profile_name
    had_braces = bool(braces) or any(e.kind == SupportEdgeKind.BRACE for e in graph.edges)
    if had_braces or (refill and profile.brace_auto):
        out = add_tree_and_pillar_braces(out, prof, verts=verts, faces=faces)
    hands = sum(s.kind == "manual" for s in old) - sum(s.kind == "manual" for s in points)
    out, at_holes = clear_holes(verts, faces, out, holes or [], prof)
    return out, {**info, "removed": len(old) - info["kept"], "removed_manual": hands, **at_holes}


class NoRoomForSupport(Exception):
    """Опору сюда не поставить. Текст объясняет почему, его читает пользователь."""


def _outward(surf: Any, tip: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Нормаль наружу в точке касания: у вывернутой модели она смотрит внутрь, здесь её разворачивают."""
    from slicer.algorithms.supports import faces_down

    zs, nzs = surf.hits(float(tip[0]), float(tip[1]))
    if abs(n[2]) <= 0.05 or not len(zs):  # отвесная стенка: к ней опора подходит сбоку
        return n
    if not faces_down(zs, nzs, int(np.argmin(np.abs(zs - tip[2])))):
        raise NoRoomForSupport("эта сторона смотрит вверх, а опора держит снизу")
    return -n if n[2] > 0 else n


def manual_support(
    verts: np.ndarray,
    faces: np.ndarray,
    hit_pos: tuple[float, float, float],
    hit_normal: tuple[float, float, float],
    profile: SupportProfile,
    raft: RaftConfig,
    *,
    allow_tilt: bool = True,
    mini: bool = False,
) -> SupportGraph:
    """Одна опора с кончиком в точке `hit_pos`, отдельно от уже стоящих.

    `allow_tilt` — стойке можно наклониться до 30°, чтобы обойти модель; `mini` — короткий стерженёк вниз.
    Если до стола не дойти, опора встаёт на саму модель. Сквозь модель опоры не проводятся: когда места нет,
    `NoRoomForSupport` говорит почему.
    """
    blank = SupportGraph(raft=raft, profile_name=profile.name)
    base_z = float(raft.thickness_mm if raft.enabled else 0.0)
    tip = np.asarray(hit_pos, dtype=np.float64)
    at = (float(tip[0]), float(tip[1]), float(tip[2]))
    n = np.asarray(hit_normal, dtype=np.float64)
    ln = float(np.linalg.norm(n))
    n = n / ln if ln > 1e-9 else np.array([0.0, 0.0, -1.0])
    surf = surface_index(verts, faces) if len(faces) else None
    if surf is not None:
        n = _outward(surf, tip, n)
    too_low = "снизу слишком близко модель или стол"
    if at[2] - base_z < 0.35:
        raise NoRoomForSupport(too_low)
    uid = uuid.uuid4().hex[:8]

    if mini:
        below = surf.hits(at[0], at[1])[0] if surf is not None else np.empty(0)
        land_z = max([base_z, *(float(z) for z in below if z < at[2] - 0.15)])
        reach = 2.0 * float(profile.mini_len)
        if at[2] - land_z < 0.35:
            raise NoRoomForSupport(too_low)
        if at[2] - land_z > reach + 0.15:
            raise NoRoomForSupport(f"мини-опора достаёт не дальше {reach:.0f} мм — возьмите обычную")
        a, b = f"mini_t_{uid}", f"mini_l_{uid}"
        d = float(profile.mini_d)
        blank.nodes = [
            SupportNode(id=a, pos=at, kind=SupportNodeKind.TIP, normal=(float(n[0]), float(n[1]), float(n[2]))),
            SupportNode(id=b, pos=(at[0], at[1], land_z), kind=SupportNodeKind.TIP, normal=(0.0, 0.0, 1.0)),
        ]
        blank.edges = [SupportEdge(a=a, b=b, d_start=d, d_end=d, kind=SupportEdgeKind.MINI, id=f"emini_{uid}")]
        return blank

    # Compute neck position along clamped normal or straight down
    if profile.adaptive and n[2] < -0.1:
        hor = math.hypot(n[0], n[1])
        tilt = math.degrees(math.atan2(hor, -n[2]))
        if tilt > 45.0 and hor > 1e-9:
            rad = math.radians(45.0)
            d = np.array([n[0] / hor * math.sin(rad), n[1] / hor * math.sin(rad), -math.cos(rad)])
        else:
            d = n
    else:
        d = np.array([0.0, 0.0, -1.0])

    tip_len = min(float(profile.tip_len), max(0.3, (tip[2] - base_z) * 0.4))
    neck = tip + d * tip_len
    if neck[2] < base_z + 0.5:
        neck[2] = max(base_z + 0.2, 0.5 * (tip[2] + base_z))

    foot_pos = (float(neck[0]), float(neck[1]), base_z)
    if surf is not None:
        from slicer.algorithms.supports import SupportPoint, fit_head

        foot = _clear_foot(surf, neck, base_z, min(30.0, profile.max_tilt_deg) if allow_tilt else 0.0)
        if foot is None:
            ok, land, head = fit_head(surf, at, n if profile.adaptive else None, _graph_params(blank, profile))
            if not ok:
                raise NoRoomForSupport(too_low)
            opts = {"head": head} if head is not None else None
            return _with_points(blank, [SupportPoint(at, land, "manual", opts)], profile)
        foot_pos = foot[0]

    tid, nid, fid = f"mtip_{uid}", f"mneck_{uid}", f"mfoot_{uid}"
    normal = (float(n[0]), float(n[1]), float(n[2]))
    blank.nodes = [
        SupportNode(id=tid, pos=at, kind=SupportNodeKind.TIP, normal=normal),
        SupportNode(id=nid, pos=(float(neck[0]), float(neck[1]), float(neck[2])), kind=SupportNodeKind.JOINT, normal=normal),
        SupportNode(id=fid, pos=foot_pos, kind=SupportNodeKind.FOOT, normal=(0.0, 0.0, -1.0)),
    ]
    blank.edges = [
        SupportEdge(a=tid, b=nid, d_start=float(profile.tip_d), d_end=float(profile.pillar_d), kind=SupportEdgeKind.TOP, id=f"et_{uid}"),
        SupportEdge(a=nid, b=fid, d_start=float(profile.pillar_d), d_end=float(profile.pillar_bottom_d), kind=SupportEdgeKind.MID, id=f"em_{uid}"),
    ]
    return blank


def move_foot(
    verts: np.ndarray, faces: np.ndarray, graph: SupportGraph, foot_id: str, pos: tuple[float, float, float]
) -> SupportGraph:
    """Опоры, у которых пятка `foot_id` стоит в `pos`. Распорки этой стойки уходят: они держались за старое место.

    `NoRoomForSupport`, если стойка прошла бы сквозь модель.
    """
    posts = {i for i, e in enumerate(graph.edges) if foot_id in (e.a, e.b)}
    at, surf = graph.node_map(), surface_index(verts, faces)
    for i in posts:
        e = graph.edges[i]
        top = np.asarray(at[e.a if e.b == foot_id else e.b].pos, dtype=np.float64)
        if _segment_hits_mesh(surf, top, np.asarray(pos, dtype=np.float64)):
            raise NoRoomForSupport("стойка прошла бы сквозь модель")
    out = without_edges(graph, braces_on(graph, posts))
    out.nodes = [replace(n, pos=pos) if n.id == foot_id else n for n in out.nodes]
    return out


def add_manual_support(
    verts: np.ndarray,
    faces: np.ndarray,
    hit_pos: tuple[float, float, float],
    hit_normal: tuple[float, float, float],
    profile: SupportProfile,
    graph: SupportGraph,
    *,
    allow_tilt: bool = True,
) -> SupportGraph:
    """Добавить к `graph` одну опору (`manual_support`). Если ей нет места, граф возвращается без изменений."""
    try:
        return joined(graph, manual_support(verts, faces, hit_pos, hit_normal, profile, graph.raft, allow_tilt=allow_tilt))
    except NoRoomForSupport:
        return graph


# ---------------------------------------------------------------------------
# Tree Trunk & Pillar Cross-Bracing
# ---------------------------------------------------------------------------


def add_tree_and_pillar_braces(
    graph: SupportGraph,
    profile: SupportProfile,
    *,
    replace_existing: bool = True,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
) -> SupportGraph:
    """Add X-pattern cross-braces between ALL bed-reaching pillars AND merged tree trunks.

    Если передана модель, связи, которые прошли бы сквозь неё, пропускаются.
    """
    if graph.is_empty():
        return graph

    nmap = graph.node_map()
    base_z = float(graph.raft.thickness_mm if graph.raft.enabled else 0.0)
    z_start_min = base_z + float(profile.brace_start)
    max_xy = float(profile.brace_xy)
    min_dz = max(0.5, float(profile.brace_dz))
    brace_d = float(profile.brace_d)

    # Collect every bed-reaching vertical/near-vertical column (both MID pillars and TREE trunks!)
    columns: list[tuple[SupportNode, SupportNode, str]] = []  # (top_node, foot_node, kind)
    for e in graph.edges:
        ek = str(e.kind.value if isinstance(e.kind, SupportEdgeKind) else e.kind)
        if ek not in ("mid", "tree"):
            continue
        na = nmap.get(e.a)
        nb = nmap.get(e.b)
        if na is None or nb is None:
            continue
        ka = str(na.kind.value if isinstance(na.kind, SupportNodeKind) else na.kind)
        kb = str(nb.kind.value if isinstance(nb.kind, SupportNodeKind) else nb.kind)
        if kb == "foot" and na.pos[2] - nb.pos[2] >= min_dz:
            columns.append((na, nb, ek))
        elif ka == "foot" and nb.pos[2] - na.pos[2] >= min_dz:
            columns.append((nb, na, ek))

    # Filter columns tall enough to accept at least one brace tier
    eligible = [
        col for col in columns if col[0].pos[2] - max(z_start_min, col[1].pos[2] + float(profile.foot_h)) >= min_dz
    ]
    if len(eligible) < 2:
        return graph

    # Build neighbor edges via Delaunay triangulation + Kruskal MST (guarantees full connectivity)
    xy = np.array([[0.5 * (t.pos[0] + f.pos[0]), 0.5 * (t.pos[1] + f.pos[1])] for t, f, _ in eligible], dtype=np.float64)
    cand_edges: set[tuple[int, int]] = set()
    if len(eligible) == 2:
        cand_edges.add((0, 1))
    else:
        try:
            tri = Delaunay(xy)
            for s in tri.simplices:
                for a, b in ((int(s[0]), int(s[1])), (int(s[1]), int(s[2])), (int(s[0]), int(s[2]))):
                    cand_edges.add((min(a, b), max(a, b)))
        except Exception:  # noqa: BLE001
            order = np.lexsort((xy[:, 1], xy[:, 0]))
            for a, b in zip(order[:-1].tolist(), order[1:].tolist()):
                cand_edges.add((min(a, b), max(a, b)))

    weighted = []
    for a, b in cand_edges:
        d = float(np.linalg.norm(xy[a] - xy[b]))
        if 0.05 < d <= max_xy:
            weighted.append((d, a, b))
    weighted.sort()

    parent = list(range(len(eligible)))

    def find_root(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    mst_pairs: list[tuple[int, int, float]] = []
    for d, a, b in weighted:
        ra, rb = find_root(a), find_root(b)
        if ra != rb:
            parent[ra] = rb
            mst_pairs.append((a, b, d))

    nodes = list(graph.nodes)
    edges = [
        e
        for e in graph.edges
        if not (replace_existing and str(e.kind.value if isinstance(e.kind, SupportEdgeKind) else e.kind) == "brace")
    ]
    # Also prune orphan brace anchor nodes if replacing
    if replace_existing:
        nodes = [n for n in nodes if not n.id.startswith("br_")]

    def _interp_col(top_n: SupportNode, foot_n: SupportNode, z_val: float) -> tuple[float, float, float]:
        z0, z1 = foot_n.pos[2], top_n.pos[2]
        t = float(np.clip((z_val - z0) / max(1e-6, z1 - z0), 0.0, 1.0))
        return (
            foot_n.pos[0] + t * (top_n.pos[0] - foot_n.pos[0]),
            foot_n.pos[1] + t * (top_n.pos[1] - foot_n.pos[1]),
            z_val,
        )

    tiers: list[tuple[tuple[float, float, float], ...]] = []  # концы двух связей «крестика»: a0, b1, b0, a1
    for ia, ib, dist_xy in mst_pairs:
        ta, fa, _ = eligible[ia]
        tb, fb, _ = eligible[ib]
        lo = max(z_start_min, fa.pos[2] + float(profile.foot_h), fb.pos[2] + float(profile.foot_h))
        hi = min(ta.pos[2], tb.pos[2]) - 0.5 * brace_d
        if hi - lo < min_dz:
            continue
        dz = max(min_dz, min(dist_xy, hi - lo))
        z = lo
        while z + dz <= hi + 1e-5:
            tiers.append(
                (
                    _interp_col(ta, fa, z), _interp_col(tb, fb, z + dz),
                    _interp_col(tb, fb, z), _interp_col(ta, fa, z + dz),
                )
            )
            z += dz

    if tiers and verts is not None and faces is not None and len(faces):
        ends = np.array(tiers)
        surf = surface_index(verts, faces)
        bad = _segments_hit_mesh(surf, ends[:, 0], ends[:, 1]) | _segments_hit_mesh(surf, ends[:, 2], ends[:, 3])
        tiers = [t for t, b in zip(tiers, bad) if not b]
    for k, (p_a0, p_b1, p_b0, p_a1) in enumerate(tiers):
        uid = f"{k}_{uuid.uuid4().hex[:5]}"
        id_a0, id_a1 = f"br_a0_{uid}", f"br_a1_{uid}"
        id_b0, id_b1 = f"br_b0_{uid}", f"br_b1_{uid}"
        nodes.extend(
            [
                SupportNode(id=id_a0, pos=p_a0, kind=SupportNodeKind.JOINT),
                SupportNode(id=id_a1, pos=p_a1, kind=SupportNodeKind.JOINT),
                SupportNode(id=id_b0, pos=p_b0, kind=SupportNodeKind.JOINT),
                SupportNode(id=id_b1, pos=p_b1, kind=SupportNodeKind.JOINT),
            ]
        )
        edges.append(SupportEdge(a=id_a0, b=id_b1, d_start=brace_d, d_end=brace_d, kind=SupportEdgeKind.BRACE, id=f"eb_{uid}_1"))
        edges.append(SupportEdge(a=id_b0, b=id_a1, d_start=brace_d, d_end=brace_d, kind=SupportEdgeKind.BRACE, id=f"eb_{uid}_2"))

    return SupportGraph(nodes=nodes, edges=edges, raft=graph.raft, profile_name=graph.profile_name)


# ---------------------------------------------------------------------------
# Multi-Shape Raft Builder (contour, skate, rectangle/plate, cross_grid)
# ---------------------------------------------------------------------------


def _extrude_beveled_polygon(
    shape: Any,
    thickness_mm: float,
    slope_deg: float,
    cancel_flag: CancelFlag | None = None,
) -> list[trimesh.Trimesh]:
    """Extrude a 2D Shapely (Multi)Polygon with beveled side slope from `Z = 0..thickness`."""
    h = max(0.15, float(thickness_mm))
    slope = max(15.0, min(90.0, float(slope_deg)))
    inset = 0.0 if slope >= 89.0 else h / max(math.tan(math.radians(slope)), 1e-3)
    steps = 1 if inset <= 1e-5 else max(2, min(6, int(round(h / 0.25))))
    meshes: list[trimesh.Trimesh] = []
    for k in range(steps):
        z0 = h * k / steps
        z1 = h * (k + 1) / steps
        layer = shape.buffer(-inset * (k + 0.5) / steps) if inset > 0 else shape
        if layer.is_empty:
            break
        polys = list(layer.geoms) if hasattr(layer, "geoms") else [layer]
        for poly in polys:
            if cancel_flag is not None and cancel_flag.is_set():
                return []
            if poly.area <= 1e-4:
                continue
            simp = poly.simplify(0.05, preserve_topology=True)
            if simp.is_empty or simp.area <= 1e-4:
                simp = poly
            m = trimesh.creation.extrude_polygon(simp, (z1 - z0) + (0.01 if k < steps - 1 else 0.0))
            m.apply_translation([0.0, 0.0, z0])
            meshes.append(m)
    return meshes


def raft_feet(graph: SupportGraph) -> list[tuple[float, float]]:
    """Где на столе стоят ножки опор, под которыми лежит рафт. Ножка, к которой не подходит опора, не в счёт."""
    nmap = graph.node_map()
    used = dict.fromkeys(i for e in graph.edges if e.a in nmap and e.b in nmap for i in (e.a, e.b))
    return [(nmap[i].pos[0], nmap[i].pos[1]) for i in used if nmap[i].kind == SupportNodeKind.FOOT]


def build_raft_mesh(
    bed_xy: list[tuple[float, float]],
    raft: RaftConfig,
    foot_d: float = 2.5,
    *,
    cancel_flag: CancelFlag | None = None,
    shape_override: Literal["contour", "skate", "rectangle", "plate", "cross_grid"] | None = None,
) -> trimesh.Trimesh | None:
    """Build a multi-shape raft mesh resting on `Z = 0..raft.thickness_mm`.

    Supports shapes:
    - `"contour"`: tight organic contour union around support feet.
    - `"skate"`: smooth bridged hull with beveled skate lip for easy scraper removal.
    - `"rectangle"` / `"plate"`: clean beveled rectangular plate around foot bounds.
    - `"cross_grid"`: perforated waffle/grid raft saving resin and reducing bottom peel force.
    """
    if not raft.enabled or not bed_xy:
        return None

    shape_name = shape_override or raft.shape
    rf = max(0.3, 0.5 * float(foot_d))
    margin = max(0.2, float(raft.margin_mm))
    pts = MultiPoint(bed_xy)

    if shape_name in ("rectangle", "plate"):
        minx, miny, maxx, maxy = pts.bounds
        pad = rf + margin
        poly = shapely_box(minx - pad, miny - pad, maxx + pad, maxy + pad).buffer(0.6).buffer(-0.2)
        slope = float(raft.slope_deg)
    elif shape_name == "skate":
        # Bridged convex/concaved silhouette with classic 45 deg skate bevel
        base = pts.buffer(rf + margin).convex_hull.buffer(0.4)
        poly = base
        slope = min(60.0, max(25.0, float(raft.slope_deg)))
    elif shape_name == "cross_grid":
        minx, miny, maxx, maxy = pts.bounds
        pad = rf + margin
        outer = pts.buffer(pad).buffer(1.5).buffer(-1.0)
        # Keep solid perimeter rim + solid pads under every foot + waffle crossbars
        rim = outer.difference(outer.buffer(-1.2))
        foot_pads = pts.buffer(rf + 0.5)
        density = max(20.0, min(95.0, float(raft.density_pct)))
        bar_w = 1.0
        pitch = max(2.0, bar_w / max(0.15, 1.0 - math.sqrt(1.0 - density / 100.0)))
        bars = []
        x = minx - pad
        while x <= maxx + pad + pitch:
            bars.append(shapely_box(x - 0.5 * bar_w, miny - pad, x + 0.5 * bar_w, maxy + pad))
            x += pitch
        y = miny - pad
        while y <= maxy + pad + pitch:
            bars.append(shapely_box(minx - pad, y - 0.5 * bar_w, maxx + pad, y + 0.5 * bar_w))
            y += pitch
        grid = unary_union(bars).intersection(outer)
        poly = unary_union([rim, foot_pads, grid])
        slope = float(raft.slope_deg)
    else:
        # "contour": organic union around feet
        poly = pts.buffer(rf + margin).buffer(1.0).buffer(-1.0)
        slope = float(raft.slope_deg)

    parts = _extrude_beveled_polygon(poly, raft.thickness_mm, slope, cancel_flag)
    if not parts:
        return None
    return trimesh.util.concatenate(parts)


# ---------------------------------------------------------------------------
# Direct SupportGraph Mesh Generator (Cone / Sphere / Bar Tips + Raft)
# ---------------------------------------------------------------------------


def build_graph_mesh(
    graph: SupportGraph,
    profile: SupportProfile,
    *,
    include_raft: bool = True,
) -> trimesh.Trimesh | None:
    """Build a watertight 3D mesh directly from a `SupportGraph`.

    Supports `cone`, `sphere`, and `bar` tip shapes, tapered pillars, tree branches,
    cross-braces, smooth joint spheres, foot pads, and multi-shape rafts.
    """
    if graph.is_empty():
        return None

    nmap = graph.node_map()
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    v_off = 0

    def add_vf(vf: tuple[np.ndarray, np.ndarray] | None) -> None:
        nonlocal v_off
        if vf is None:
            return
        v, f = vf
        verts_list.append(v)
        faces_list.append(f + v_off)
        v_off += len(v)

    depth = float(profile.contact_depth)
    tip_shape = profile.tip_shape
    base_z = float(graph.raft.thickness_mm if (include_raft and graph.raft.enabled) else 0.0)

    # Track node max incident radius for smooth joint spheres
    joint_radii: dict[str, float] = {}
    foot_radii: dict[str, float] = {}

    for e in graph.edges:
        na = nmap.get(e.a)
        nb = nmap.get(e.b)
        if na is None or nb is None:
            continue
        ra = max(0.05, 0.5 * float(e.d_start))
        rb = max(0.05, 0.5 * float(e.d_end))
        ek = str(e.kind.value if isinstance(e.kind, SupportEdgeKind) else e.kind)

        pa = np.asarray(na.pos, dtype=np.float64)
        pb = np.asarray(nb.pos, dtype=np.float64)

        if ek == "top":
            # Penetrate slightly into model along -normal (upward from tip)
            vec = pa - pb
            ln = float(np.linalg.norm(vec))
            u_up = vec / ln if ln > 1e-6 else np.array([0.0, 0.0, 1.0])
            p_tip = pa + u_up * depth

            if tip_shape == "sphere":
                # Contact ball at tip + tapered cone from neck to ball center
                add_vf(_make_sphere(pa, ra))
                add_vf(_make_tapered_strut(pb, pa, rb, ra * 0.9, sections=10))
            elif tip_shape == "bar":
                # Straight cylindrical bar of tip_d into model + short collar at neck
                p_collar = pb + (pa - pb) * 0.3
                add_vf(_make_tapered_strut(pb, p_collar, rb, ra, sections=10))
                add_vf(_make_tapered_strut(p_collar, p_tip, ra, ra, sections=10))
            else:
                # Classic tapered cone
                add_vf(_make_tapered_strut(pb, p_tip, rb, ra, sections=12))
        else:
            add_vf(_make_tapered_strut(pa, pb, ra, rb, sections=10 if ek != "brace" else 8))

        for nid, rad in ((e.a, ra), (e.b, rb)):
            nd = nmap[nid]
            nk = str(nd.kind.value if isinstance(nd.kind, SupportNodeKind) else nd.kind)
            if nk == "joint" and not nid.startswith("br_"):
                joint_radii[nid] = max(joint_radii.get(nid, 0.0), rad)
            elif nk == "foot":
                foot_radii[nid] = max(foot_radii.get(nid, 0.0), rad)

    # Add smooth joint spheres at branch/neck bends
    for jid, rad in joint_radii.items():
        add_vf(_make_sphere(nmap[jid].pos, rad * 1.02))

    # Add tapered foot pads on build plate / raft
    foot_h = max(0.2, float(profile.foot_h))
    rf_prof = max(0.3, 0.5 * float(profile.foot_d))
    for fid, r_col in foot_radii.items():
        pos = nmap[fid].pos
        rf = max(rf_prof, r_col)
        z0 = max(0.0, base_z - (0.05 if graph.raft.enabled else 0.0))
        add_vf(_make_tapered_strut((pos[0], pos[1], z0), (pos[0], pos[1], base_z + foot_h), rf, r_col, sections=12))

    meshes: list[trimesh.Trimesh] = []
    if verts_list:
        meshes.append(trimesh.Trimesh(np.vstack(verts_list), np.vstack(faces_list), process=False))

    if include_raft:
        raft_m = build_raft_mesh(raft_feet(graph), graph.raft, foot_d=float(profile.foot_d))
        if raft_m is not None:
            meshes.append(raft_m)

    if not meshes:
        return None
    if len(meshes) == 1:
        return meshes[0]
    return trimesh.util.concatenate(meshes)


# ---------------------------------------------------------------------------
# Magic Support Multi-Step Pipeline
# ---------------------------------------------------------------------------


def _euler_xyz(turn: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # поворот ровно на 90°: углы неоднозначны, подойдут любые
        return Rotation.from_matrix(turn).as_euler("xyz", degrees=True)


def magic_support_pipeline(
    mesh: trimesh.Trimesh,
    profile: SupportProfile,
    *,
    do_repair: bool = True,
    do_orient: bool = True,
    do_trees: bool = True,
    do_braces: bool = True,
    do_raft: bool = True,
    do_lift: bool = True,
    do_supports: bool = True,
    orient_candidates: int = 32,
    holes: list[HoleSpec] | None = None,
    bed_mm: tuple[float, float, float] | None = None,
    axes: np.ndarray | None = None,
    hands: SupportGraph | None = None,
    hands_delta: np.ndarray | None = None,
    build_mesh: bool = True,
    own_cavity: bool = False,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
) -> MagicSupportResult:
    """Magic Support pipeline:

    1. Repair (if mesh has open edges or inconsistent winding)
    2. Auto-Orient (minimizes overhang, peel area, and Z height)
    3. Lift (elevates model by `profile.lift` above build plate)
    4. Multi-tier Auto Supports (Heavy anchors at lowest islands + Medium primary + Light fine edges)
    5. Tree Merge (merges nearby pillars into trunks)
    6. Cross-Brace (braces BOTH standalone pillars and merged tree trunks)
    7. Multi-shape Raft + combined support mesh build

    Середина модели остаётся над тем же местом стола. С `bed_mm` (размер области печати) выбираются только те
    повороты, с которыми модель на стол влезает; если таких нет, она остаётся как стояла. `axes` — как модель уже
    повёрнута: тогда второй запуск не переворачивает её снова. Из прежних опор `hands` ручные сохраняются
    (`hands_delta` ставит их на нынешнее место модели, если её с тех пор двигали). `own_cavity` — полость в модели
    сделал сам пользователь: её не заливать, какой бы тонкой ни была стенка.
    """
    log: list[str] = []
    work = mesh.copy()
    repair_rep: dict[str, Any] = {}
    repaired: trimesh.Trimesh | None = None
    orient_res: AutoOrientResult | None = None
    turn = np.eye(3)
    lo, hi = mesh.bounds
    home = 0.5 * (lo + hi)[:2]
    lift_mm = max(float(profile.lift), (float(profile.raft_h) + 2.0) if do_raft else 2.0) if do_lift else float(lo[2])

    # Step 1: Repair
    if do_repair:
        if progress_cb:
            progress_cb(0.02, "«Магия»: проверяю сетку")
        text = "Сетка в порядке"
        if analyze_mesh(work).get("needs_repair"):
            text = "Сетка с ошибками, но исправить автоматически больше ничего нельзя"
            fixed, repair_rep = repair_mesh(work, keep_thin=own_cavity)
            if not np.array_equal(fixed.triangles, work.triangles):
                work, repaired = fixed, fixed.copy()
                text = f"Сетка исправлена: {repair_rep.get('summary', '')}"
        elif not own_cavity:
            fixed, n = fill_thin_cavities(work)
            if n:
                work, repaired, repair_rep = fixed, fixed.copy(), {"cavities_filled": n}
                text = f"Залито полостей со стенкой тоньше 1 мм: {n}"
        log.append(text)

    if cancel_flag and cancel_flag.is_set():
        return MagicSupportResult(work, (0.0, 0.0, 0.0), 0.0, SupportGraph(), None, repair_rep, None, log)

    # Step 2: Auto-Orient
    if do_orient:
        if progress_cb:
            progress_cb(0.18, "«Магия»: выбираю положение")
        ranked = auto_orient(
            work.vertices,
            work.faces,
            candidates=orient_candidates,
            overhang_angle_deg=float(profile.angle),
            axes=axes,
            cancel_flag=cancel_flag,
        )
        room = (float("inf"),) * 3 if bed_mm is None else (bed_mm[0], bed_mm[1], bed_mm[2] - lift_mm)
        pad = (0.5 * float(profile.foot_d) + (float(profile.raft_margin) if do_raft else 0.0)) if do_supports else 0.0
        found = fit_to_bed(work.vertices, ranked, room, pad)
        if found is None:
            log.append(f"Ни одно из положений ({len(ranked)}) не влезает на стол, модель оставлена как стояла")
        else:
            best, yaw = found
            orient_res = ranked[best]
            turn = (
                Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler("xyz", orient_res.rot_deg_xyz, degrees=True)
            ).as_matrix()
            text = f"Положение: высота {orient_res.height_mm:.1f} мм, нависает {orient_res.overhang_area_mm2:.0f} мм²"
            if yaw:
                text += f", довёрнута на {yaw:.0f}°, чтобы влезла на стол"
            if best:
                text += f". Положений получше, но не для этого стола: {best}"
            log.append(text)
        if not np.allclose(turn, np.eye(3), atol=1e-9):
            work.apply_transform(np.vstack([np.column_stack([turn, np.zeros(3)]), (0.0, 0.0, 0.0, 1.0)]))

    # Step 3: Lift above build plate
    b = work.bounds
    shift = np.array([*(home - 0.5 * (b[0] + b[1])[:2]), lift_mm - b[0][2]])
    work.apply_translation(shift)
    move = np.vstack([np.column_stack([turn, shift]), (0.0, 0.0, 0.0, 1.0)])
    rot_deg = tuple(float(v) for v in _euler_xyz(turn))
    if do_lift:
        log.append(f"Низ модели на высоте {lift_mm:.1f} мм")
    holes = [  # отверстия поворачиваются и поднимаются вместе с моделью
        replace(
            h,
            pos_xyz=tuple(float(v) for v in turn @ np.asarray(h.pos_xyz) + shift),
            normal_xyz=tuple(float(v) for v in turn @ np.asarray(h.normal_xyz)),
        )
        for h in holes or ()
    ]

    done = MagicSupportResult(
        work, rot_deg, lift_mm, SupportGraph(profile_name=profile.name), None, repair_rep, orient_res, log,
        holes=holes, turn=turn, repaired=repaired,
    )
    if not do_supports or (cancel_flag and cancel_flag.is_set()):
        return done

    # Step 4: Multi-tier Auto Supports (Heavy lowest anchors + Medium primary + Light fine)
    def placing(share: float, _message: str = "") -> None:
        if progress_cb:
            progress_cb(0.3 + 0.35 * share, "«Магия»: расставляю опоры")

    placing(0.0)
    base_prof = SupportProfile(**{k: getattr(profile, k) for k in profile.__dataclass_fields__})
    base_prof.raft = do_raft
    base_prof.tree_enabled = False  # we run tree merge explicitly in Step 5
    base_prof.brace_auto = False  # we run tree+pillar bracing in Step 6

    own = [] if hands is None else [s for s in graph_to_support_points(hands, base_prof)[0] if s.kind == "manual"]
    kept: SupportGraph | None = None
    if own:  # ручные опоры едут за моделью, как при обычном повороте; авто-опоры встанут вокруг них
        start = np.eye(4) if hands_delta is None else hands_delta
        kept, _info = rebuild_supports(
            work.vertices, work.faces, support_points_to_graph(own, base_prof), move @ start, base_prof,
            refill=False, holes=holes,
        )
    graph = generate_auto_supports(
        np.asarray(work.vertices, dtype=np.float32),
        np.asarray(work.faces, dtype=np.uint32),
        base_prof,
        existing=kept,
        progress_cb=placing,
        cancel_flag=cancel_flag,
    )

    # Apply multi-tier diameter sizing based on tip height (lowest 25% -> Heavy anchors,
    # middle -> Medium, upper/fine edges -> Light); ручные опоры своей толщины не меняют
    tip_nodes = [n for n in contacts(graph) if not n.id.startswith("m")]
    if tip_nodes:
        zs = np.array([n.pos[2] for n in tip_nodes], dtype=np.float64)
        z_heavy_cut = float(np.percentile(zs, 25))
        z_light_cut = float(np.percentile(zs, 75))
        tier_by_node: dict[str, str] = {}
        for tn in tip_nodes:
            if tn.pos[2] <= z_heavy_cut + 0.15:
                tier_by_node[tn.id] = "heavy"
            elif tn.pos[2] >= z_light_cut:
                tier_by_node[tn.id] = "light"
            else:
                tier_by_node[tn.id] = "medium"

        # Propagate tier from TIP -> TOP edge -> neck JOINT -> MID edge
        neck_tier: dict[str, str] = {}
        for e in graph.edges:
            if e.a in tier_by_node:
                t = tier_by_node[e.a]
                neck_tier[e.b] = t
                scale = 1.35 if t == "heavy" else 0.78 if t == "light" else 1.0
                e.d_start = round(float(profile.tip_d) * scale, 3)
                e.d_end = round(float(profile.pillar_d) * scale, 3)
        for e in graph.edges:
            if e.a in neck_tier and str(e.kind) == "mid":
                t = neck_tier[e.a]
                scale = 1.30 if t == "heavy" else 0.80 if t == "light" else 1.0
                e.d_start = round(float(profile.pillar_d) * scale, 3)
                e.d_end = round(float(profile.pillar_bottom_d) * scale, 3)
    log.append(f"Опор поставлено: {len(tip_nodes)}")

    # Step 5: Tree Merge
    if do_trees and not graph.is_empty():
        if progress_cb:
            progress_cb(0.7, "«Магия»: собираю деревья")
        graph = merge_trees(graph, base_prof, work.vertices, work.faces)
        log.append(f"Деревьев: {sum(n.id.startswith('tree_f') for n in graph.nodes)}")

    graph, at_holes = clear_holes(work.vertices, work.faces, graph, holes, base_prof)
    if at_holes["hole"]:
        log.append(f"Опор мешало дренажным отверстиям: {at_holes['hole']}, рядом поставлено: {at_holes['hole_new']}")

    # Step 6: Cross-Brace (BOTH pillars AND tree trunks!)
    if do_braces and not graph.is_empty():
        if progress_cb:
            progress_cb(0.80, "«Магия»: ставлю распорки")
        brace_prof = SupportProfile(**{k: getattr(base_prof, k) for k in base_prof.__dataclass_fields__})
        # Allow bracing even on shorter models during Magic Support
        brace_prof.brace_start = min(float(profile.brace_start), max(1.0, lift_mm * 0.4))
        graph = add_tree_and_pillar_braces(
            graph, brace_prof, verts=np.asarray(work.vertices), faces=np.asarray(work.faces)
        )
        graph = drop_blockers(graph, holes)
        log.append(f"Распорок: {sum(1 for e in graph.edges if str(e.kind) == 'brace')}")

    # Step 7: Raft & Mesh generation
    graph.raft.enabled = bool(do_raft)
    done.graph = graph
    done.info = {**at_holes, "hands_lost": len(own) - sum(n.id.startswith("m") for n in contacts(graph))}
    if own:
        log.append(f"Ручных опор осталось: {len(own) - done.info['hands_lost']} из {len(own)}")
    if build_mesh:
        if progress_cb:
            progress_cb(0.92, "«Магия»: строю сетку опор")
        done.support_mesh = build_graph_mesh(graph, base_prof, include_raft=do_raft)
    if progress_cb:
        progress_cb(1.0, "«Магия» закончила")
    return done
