"""Мост между `slicer.algorithms` и данными программы.

Опоры из точек (`SupportPoint`) переводятся в граф (`SupportGraph`) и обратно; ремонт, перестройка сетки и
авто-опоры получают общий вид отмены и хода работы. Здесь же `make_text_mesh()`: объёмный текст без Qt
(`fontTools`, `shapely`, `trimesh`).
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from slicer.model.contracts import (
    CancelFlag,
    ProgressCallback,
    SupportEdge,
    SupportEdgeKind,
    SupportGraph,
    SupportNode,
    SupportNodeKind,
    SupportProfile,
)


# ---------------------------------------------------------------------------
# Mesh Health, Repair & Quad Remesh
# ---------------------------------------------------------------------------


def analyze_mesh(mesh: trimesh.Trimesh) -> dict[str, Any]:
    """Inspect mesh watertightness, open/non-manifold edges, winding, and volume."""
    from slicer.algorithms.mesh_repair import parts_inside_out
    from slicer.algorithms.mesh_health import mesh_health, needs_remesh

    health = dict(mesh_health(mesh))
    broken = bool(needs_remesh(health))
    health["inside_out"] = 0 if broken else parts_inside_out(mesh)  # при дырах и спорных нормалях не определить
    health["needs_repair"] = broken or health["inside_out"] > 0
    health["face_count"] = int(len(mesh.faces))
    health["vertex_count"] = int(len(mesh.vertices))
    health["area_mm2"] = float(mesh.area) if len(mesh.faces) else 0.0
    health["volume_mm3"] = float(abs(mesh.volume)) if len(mesh.faces) else 0.0
    if len(mesh.vertices):
        b = mesh.bounds
        health["bounds_min"] = tuple(float(x) for x in b[0])
        health["bounds_max"] = tuple(float(x) for x in b[1])
    else:
        health["bounds_min"] = (0.0, 0.0, 0.0)
        health["bounds_max"] = (0.0, 0.0, 0.0)
    return health


def repair_mesh(
    mesh: trimesh.Trimesh,
    min_wall: float = 1.0,
    progress_cb: ProgressCallback | None = None,
    scale: Any = None,
    keep_thin: bool = False,
) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Repair winding, remove degenerate/duplicate faces, cap holes, and fill thin cavities.

    `scale` — масштаб модели на столе (x, y, z): стенки полостей меряются в размерах печати. `keep_thin` — пустые
    полости не заливать при любой стенке: их сделал сам пользователь.
    """
    from slicer.algorithms.mesh_repair import repair, repair_text

    def _prog(step: int, total: int) -> None:
        if progress_cb is not None:
            progress_cb(step / max(1, total), "Repairing mesh")

    repaired, rep = repair(
        mesh, min_wall=min_wall, progress=_prog if progress_cb else None, scale=scale, keep_thin=keep_thin
    )
    rep = dict(rep)
    rep["summary"] = repair_text(rep)
    return repaired, rep


def fill_thin_cavities(mesh: trimesh.Trimesh, scale: Any = None) -> tuple[trimesh.Trimesh, int]:
    """Залить в исправной сетке пустые полости со стенкой тоньше 1 мм: (сетка, сколько залито)."""
    from slicer.algorithms.mesh_repair import fill_thin_cavities as _fill

    return _fill(mesh, scale)


def quad_remesh(
    mesh: trimesh.Trimesh,
    tol: float = 0.020,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
    repaired: bool = False,
    scale: Any = None,
    keep_thin: bool = False,
) -> tuple[trimesh.Trimesh, dict[str, Any]] | None:
    """Tolerance-guaranteed simplification and quad pairing wrapping `slicer.algorithms.quad_remesh`."""
    from slicer.algorithms.quad_remesh import quad_remesh as _remesh
    from slicer.algorithms.quad_remesh import quads_to_mesh

    def _prog(msg: str, frac: float) -> None:
        if progress_cb is not None:
            progress_cb(float(frac), str(msg))

    def _cancel() -> bool:
        return bool(cancel_flag is not None and cancel_flag.is_set())

    res = _remesh(
        mesh,
        tol=tol,
        progress=_prog if progress_cb else None,
        cancel=_cancel if cancel_flag else None,
        repaired=repaired,
        scale=scale,
        keep_thin=keep_thin,
    )
    if res is None:
        return None
    V2, Q, rep = res
    out_mesh = quads_to_mesh(V2, Q, rep.get("tris", ()))
    return out_mesh, dict(rep)


# ---------------------------------------------------------------------------
# Supports <-> SupportGraph Conversion
# ---------------------------------------------------------------------------


def support_points_to_graph(
    points: list[Any],
    profile: SupportProfile,
    braces: list[tuple[int, int]] | None = None,
    trees: list[list[int]] | None = None,
) -> SupportGraph:
    """Convert `list[SupportPoint]` + braces + trees into a typed `SupportGraph`."""
    from slicer.algorithms.supports import _pillar_spans, head_end, is_mini, tree_joint

    p = profile.to_params()
    base_z = float(profile.raft_h if profile.raft else 0.0)
    nodes: list[SupportNode] = []
    edges: list[SupportEdge] = []

    tip_node_ids: dict[int, str] = {}
    neck_node_ids: dict[int, str] = {}
    foot_node_ids: dict[int, str] = {}

    # Identify valid tree groups first
    in_tree: set[int] = set()
    valid_trees: list[tuple[list[int], tuple[float, float, float]]] = []
    spans = _pillar_spans(points, p) if trees else None
    for grp in trees or ():
        j = tree_joint(points, p, list(grp), spans)
        if j is not None:
            valid_trees.append((list(grp), j))
            in_tree.update(grp)

    for idx, sp in enumerate(points):
        q = {**p, **(sp.opts or {})}
        tip_d = float(q["tip_d"])
        pillar_d = float(q["pillar_d"])
        pillar_bot_d = float(q.get("pillar_bottom_d", pillar_d))
        tip_pos = (float(sp.tip[0]), float(sp.tip[1]), float(sp.tip[2]))
        head = (sp.opts or {}).get("head")
        normal = (
            (float(head[0]), float(head[1]), float(head[2]))
            if head is not None
            else (0.0, 0.0, -1.0)
        )

        tid = f"mtip_{idx}" if sp.kind == "manual" else f"tip_{idx}"  # «m» — поставлена руками
        nodes.append(SupportNode(id=tid, pos=tip_pos, kind=SupportNodeKind.TIP, normal=normal))
        tip_node_ids[idx] = tid

        if is_mini(sp, p) and sp.land is not None:
            lid = f"land_{idx}"
            land_pos = (float(sp.land[0]), float(sp.land[1]), float(sp.land[2]))
            nodes.append(SupportNode(id=lid, pos=land_pos, kind=SupportNodeKind.TIP, normal=(0.0, 0.0, 1.0)))
            edges.append(
                SupportEdge(
                    a=tid,
                    b=lid,
                    d_start=float(profile.mini_d),
                    d_end=float(profile.mini_d),
                    kind=SupportEdgeKind.MINI,
                    id=f"e_mini_{idx}",
                )
            )
            continue

        h = head_end(sp, p)
        if h is not None:
            neck_pos = (float(h[0]), float(h[1]), float(h[2]))
        else:
            z_end = sp.land[2] if sp.land is not None else base_z
            tip_len = min(float(profile.tip_len), max(0.2, (tip_pos[2] - z_end) * 0.4))
            neck_pos = (tip_pos[0], tip_pos[1], tip_pos[2] - tip_len)

        nid = f"neck_{idx}"
        nodes.append(SupportNode(id=nid, pos=neck_pos, kind=SupportNodeKind.JOINT, normal=normal))
        neck_node_ids[idx] = nid
        edges.append(
            SupportEdge(
                a=tid,
                b=nid,
                d_start=tip_d,
                d_end=pillar_d,
                kind=SupportEdgeKind.TOP,
                id=f"e_top_{idx}",
            )
        )

        if idx in in_tree:
            # Tree branches will connect `nid` to the shared trunk joint below
            continue

        if sp.land is not None:
            land_pos = (float(sp.land[0]), float(sp.land[1]), float(sp.land[2]))
            lid = f"land_{idx}"
            nodes.append(SupportNode(id=lid, pos=land_pos, kind=SupportNodeKind.TIP, normal=(0.0, 0.0, 1.0)))
            edges.append(
                SupportEdge(
                    a=nid,
                    b=lid,
                    d_start=pillar_d,
                    d_end=tip_d,
                    kind=SupportEdgeKind.MID,
                    id=f"e_mid_{idx}",
                )
            )
        else:
            fid = f"foot_{idx}"
            foot_pos = (neck_pos[0], neck_pos[1], base_z)
            nodes.append(SupportNode(id=fid, pos=foot_pos, kind=SupportNodeKind.FOOT, normal=(0.0, 0.0, -1.0)))
            foot_node_ids[idx] = fid
            edges.append(
                SupportEdge(
                    a=nid,
                    b=fid,
                    d_start=pillar_d,
                    d_end=pillar_bot_d,
                    kind=SupportEdgeKind.MID,
                    id=f"e_mid_{idx}",
                )
            )

    # Emit tree trunk joints, branches, and trunk feet
    for t_idx, (grp, jpos) in enumerate(valid_trees):
        jid = f"tree_j_{t_idx}"
        fid = f"tree_f_{t_idx}"
        nodes.append(SupportNode(id=jid, pos=jpos, kind=SupportNodeKind.JOINT))
        nodes.append(SupportNode(id=fid, pos=(jpos[0], jpos[1], base_z), kind=SupportNodeKind.FOOT))
        for member in grp:
            if member in neck_node_ids:
                edges.append(
                    SupportEdge(
                        a=neck_node_ids[member],
                        b=jid,
                        d_start=float(profile.pillar_d),
                        d_end=float(profile.pillar_d),
                        kind=SupportEdgeKind.TREE,
                        id=f"e_branch_{t_idx}_{member}",
                    )
                )
        edges.append(
            SupportEdge(
                a=jid,
                b=fid,
                d_start=float(profile.tree_d),
                d_end=float(profile.tree_d),
                kind=SupportEdgeKind.TREE,
                id=f"e_trunk_{t_idx}",
            )
        )

    # Emit cross-braces between pillar neck/foot nodes
    for b_idx, (i, j) in enumerate(braces or ()):
        if i in neck_node_ids and j in neck_node_ids and i in foot_node_ids and j in foot_node_ids:
            edges.append(
                SupportEdge(
                    a=neck_node_ids[i],
                    b=foot_node_ids[j],
                    d_start=float(profile.brace_d),
                    d_end=float(profile.brace_d),
                    kind=SupportEdgeKind.BRACE,
                    id=f"e_brace_{b_idx}_a",
                )
            )
            edges.append(
                SupportEdge(
                    a=neck_node_ids[j],
                    b=foot_node_ids[i],
                    d_start=float(profile.brace_d),
                    d_end=float(profile.brace_d),
                    kind=SupportEdgeKind.BRACE,
                    id=f"e_brace_{b_idx}_b",
                )
            )

    graph = profile.empty_graph()
    graph.nodes, graph.edges = nodes, edges
    return graph


def graph_to_support_points(
    graph: SupportGraph,
    profile: SupportProfile,
) -> tuple[list[Any], list[tuple[int, int]], list[list[int]]]:
    """Reconstruct `(SupportPoint list, brace pairs, tree groups)` from a `SupportGraph`."""
    from slicer.algorithms.supports import SupportPoint

    nmap = graph.node_map()
    adj: dict[str, list[SupportEdge]] = {}
    for e in graph.edges:
        adj.setdefault(e.a, []).append(e)
        adj.setdefault(e.b, []).append(e)

    points: list[SupportPoint] = []
    node_to_pt_idx: dict[str, int] = {}
    tree_joint_members: dict[str, list[int]] = {}
    brace_pairs_set: set[tuple[int, int]] = set()

    # Walk from every top TIP node (excluding lower landing tips that have normal.z > 0.5)
    for node in graph.nodes:
        kind_val = str(node.kind.value if isinstance(node.kind, SupportNodeKind) else node.kind)
        if kind_val != "tip":
            continue
        if node.normal[2] > 0.5 and any(
            str(e.kind) in ("mid", "mini") and e.b == node.id for e in adj.get(node.id, [])
        ):
            continue

        by_hand = "manual" if node.id.startswith("m") else "auto"
        inc = adj.get(node.id, [])
        # Direct MINI edge from tip to land
        mini_e = next((e for e in inc if str(e.kind) == "mini"), None)
        if mini_e is not None:
            other_id = mini_e.b if mini_e.a == node.id else mini_e.a
            other = nmap.get(other_id)
            land = other.pos if other is not None else None
            idx = len(points)
            points.append(SupportPoint(tip=node.pos, land=land, kind=by_hand, opts=None))
            node_to_pt_idx[node.id] = idx
            continue

        top_e = next((e for e in inc if str(e.kind) == "top"), None)
        opts: dict[str, Any] = {}
        land = None
        neck_id = None
        if top_e is not None:
            opts["tip_d"] = float(top_e.d_start)
            opts["pillar_d"] = float(top_e.d_end)
            neck_id = top_e.b if top_e.a == node.id else top_e.a
            neck = nmap.get(neck_id)
            if neck is not None:
                dx = neck.pos[0] - node.pos[0]
                dy = neck.pos[1] - node.pos[1]
                if math.hypot(dx, dy) > 0.05:
                    opts["head"] = (
                        neck.pos[0] - node.pos[0],
                        neck.pos[1] - node.pos[1],
                        neck.pos[2] - node.pos[2],
                    )
                for ne in adj.get(neck_id, []):
                    if ne is top_e:
                        continue
                    ek = str(ne.kind)
                    other_id = ne.b if ne.a == neck_id else ne.a
                    other = nmap.get(other_id)
                    if other is None:
                        continue
                    if ek == "mid":
                        okind = str(other.kind.value if isinstance(other.kind, SupportNodeKind) else other.kind)
                        if okind == "tip":
                            land = other.pos
                        else:
                            opts["pillar_bottom_d"] = float(ne.d_end)
                            node_to_pt_idx[other_id] = len(points)
                    elif ek == "tree":
                        tree_joint_members.setdefault(other_id, []).append(len(points))

        idx = len(points)
        points.append(SupportPoint(tip=node.pos, land=land, kind=by_hand, opts=opts or None))
        node_to_pt_idx[node.id] = idx
        if neck_id is not None:
            node_to_pt_idx[neck_id] = idx

    for e in graph.edges:
        if str(e.kind) == "brace":
            ia = node_to_pt_idx.get(e.a)
            ib = node_to_pt_idx.get(e.b)
            if ia is not None and ib is not None and ia != ib:
                brace_pairs_set.add((min(ia, ib), max(ia, ib)))

    trees = [sorted(set(m)) for m in tree_joint_members.values() if len(set(m)) >= 2]
    return points, sorted(brace_pairs_set), trees


def generate_auto_supports(
    verts: np.ndarray,
    faces: np.ndarray,
    profile: SupportProfile,
    existing: SupportGraph | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
) -> SupportGraph:
    """Generate auto supports using `slicer.algorithms.supports` and return a `SupportGraph`."""
    from slicer.algorithms.supports import brace_pairs, find_support_points, tree_groups

    mesh = trimesh.Trimesh(np.asarray(verts, np.float64), np.asarray(faces, np.int64), process=False)
    p = profile.to_params()

    existing_pts: list[Any] = []
    existing_tips: list[tuple[float, float, float]] = []
    if existing is not None and not existing.is_empty():
        existing_pts, _, _ = graph_to_support_points(existing, profile)
        existing_tips = [sp.tip for sp in existing_pts]

    def _prog(k: int, total: int) -> None:
        if cancel_flag is not None and cancel_flag.is_set():
            raise RuntimeError("Support generation cancelled")
        if progress_cb is not None:
            progress_cb(0.8 * (k / max(1, total)), "Finding support points")

    new_pts = find_support_points(
        mesh,
        params=p,
        progress=_prog if (progress_cb or cancel_flag) else None,
        existing=existing_tips or None,
    )
    if existing_pts and not profile.tree_enabled:
        same_raft = bool(existing.raft.enabled) == bool(profile.raft) and (
            not profile.raft or abs(float(existing.raft.thickness_mm) - float(profile.raft_h)) < 1e-6
        )
        if same_raft:
            # Стоящие опоры не пересобираем: деревья и связи превратились бы в простые стойки
            from slicer.engine.support_builder import _with_points

            if progress_cb is not None:
                progress_cb(1.0, "Support graph ready")
            kept = _with_points(existing, new_pts, profile, mark="a") if new_pts else existing
            kept.raft = support_points_to_graph([], profile).raft
            return kept
    all_pts = existing_pts + new_pts

    trees = tree_groups(all_pts, params=p, model=mesh) if profile.tree_enabled else []
    in_tree = {i for g in trees for i in g}
    braces = brace_pairs(all_pts, params=p, skip=in_tree) if profile.brace_auto else []

    if progress_cb is not None:
        progress_cb(1.0, "Support graph ready")
    return support_points_to_graph(all_pts, profile, braces=braces, trees=trees)


def overhang_faces(
    verts: np.ndarray,
    faces: np.ndarray,
    angle_deg: float = 45.0,
    z_min_bed: float = 0.05,
) -> np.ndarray:
    """Return boolean mask `(M,)` of overhang faces steeper than `angle_deg`."""
    mesh = trimesh.Trimesh(np.asarray(verts, np.float64), np.asarray(faces, np.int64), process=False)
    if len(mesh.faces) == 0:
        return np.zeros(0, dtype=bool)
    n = np.asarray(mesh.face_normals)
    lim = -math.cos(math.radians(angle_deg))
    mask = n[:, 2] < lim
    zmin = float(mesh.bounds[0][2])
    if zmin < z_min_bed:
        on_bed = np.asarray(mesh.triangles)[:, :, 2].max(axis=1) < zmin + z_min_bed
        mask &= ~on_bed
    return mask.astype(bool)


def merge_trees(
    graph: SupportGraph,
    profile: SupportProfile,
    verts: np.ndarray | None = None,
    faces: np.ndarray | None = None,
) -> SupportGraph:
    """Merge nearby bed-landing supports in `graph` into tree trunks."""
    from slicer.algorithms.supports import tree_groups

    if graph.is_empty():
        return graph
    pts, braces, _ = graph_to_support_points(graph, profile)
    model = (
        trimesh.Trimesh(np.asarray(verts, np.float64), np.asarray(faces, np.int64), process=False)
        if verts is not None and faces is not None and len(faces)
        else None
    )
    trees = tree_groups(pts, params=profile.to_params(), model=model)
    return support_points_to_graph(pts, profile, braces=braces, trees=trees)


# ---------------------------------------------------------------------------
# Qt-Free 3D Text Mesh Generation (fontTools + Shapely + Trimesh + Fallback)
# ---------------------------------------------------------------------------


def _find_system_font(family: str = "Arial", bold: bool = False, italic: bool = False) -> Path | None:
    """Locate a TrueType/OpenType font file on Windows/Linux/macOS without Qt."""
    fam = family.strip().lower().replace(" ", "")
    candidates: list[str] = []
    if fam in ("arial", "sans", "sansserif", "helvetica"):
        if bold and italic:
            candidates += ["arialbi.ttf"]
        elif bold:
            candidates += ["arialbd.ttf"]
        elif italic:
            candidates += ["ariali.ttf"]
        candidates += ["arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf"]
    elif fam in ("segoeui", "segoe"):
        candidates += ["segoeuib.ttf" if bold else "segoeui.ttf", "arial.ttf"]
    elif fam in ("calibri",):
        candidates += ["calibrib.ttf" if bold else "calibri.ttf", "arial.ttf"]
    elif fam in ("consolas", "monospace", "courier"):
        candidates += ["consolab.ttf" if bold else "consola.ttf", "cour.ttf", "DejaVuSansMono.ttf"]
    else:
        candidates += [f"{fam}.ttf", f"{fam}.otf", "arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"]

    search_dirs = [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts",
        Path("/usr/share/fonts/truetype/dejavu"),
        Path("/usr/share/fonts/truetype/liberation"),
        Path("/System/Library/Fonts"),
    ]
    for d in search_dirs:
        if not d.exists():
            continue
        for name in candidates:
            p = d / name
            if p.is_file():
                return p
        # Last resort: first .ttf in the fonts directory
        for p in sorted(d.glob("*.ttf"))[:5]:
            return p
    return None


def _flatten_quad(p0, p1, p2, steps: int = 8):
    t = np.linspace(0.0, 1.0, steps + 1)[1:]
    mt = 1.0 - t
    x = mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0]
    y = mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1]
    return list(zip(x.tolist(), y.tolist()))


def _flatten_cubic(p0, p1, p2, p3, steps: int = 10):
    t = np.linspace(0.0, 1.0, steps + 1)[1:]
    mt = 1.0 - t
    x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
    y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
    return list(zip(x.tolist(), y.tolist()))


def _glyph_to_shapely(glyph_set, glyph_name: str):
    """Extract flattened Shapely geometry for a single glyph using `fontTools`."""
    from fontTools.pens.basePen import BasePen

    class _PolyPen(BasePen):
        def __init__(self, gs):
            super().__init__(gs)
            self.contours: list[list[tuple[float, float]]] = []
            self._cur: list[tuple[float, float]] = []

        def _moveTo(self, p0):
            if len(self._cur) >= 3:
                self.contours.append(self._cur)
            self._cur = [(float(p0[0]), float(p0[1]))]

        def _lineTo(self, p1):
            self._cur.append((float(p1[0]), float(p1[1])))

        def _qCurveToOne(self, p1, p2):
            p0 = self._cur[-1]
            self._cur.extend(_flatten_quad(p0, p1, p2, steps=6))

        def _curveToOne(self, p1, p2, p3):
            p0 = self._cur[-1]
            self._cur.extend(_flatten_cubic(p0, p1, p2, p3, steps=8))

        def _closePath(self):
            if len(self._cur) >= 3:
                self.contours.append(self._cur)
            self._cur = []

        def _endPath(self):
            self._closePath()

    pen = _PolyPen(glyph_set)
    glyph_set[glyph_name].draw(pen)
    if not pen.contours:
        return None
    rings = []
    for pts in pen.contours:
        if len(pts) >= 3:
            poly = Polygon(pts).buffer(0)
            if not poly.is_empty and poly.area > 1e-4:
                rings.append(poly)
    if not rings:
        return None
    shape = rings[0]
    for r in rings[1:]:
        shape = shape.symmetric_difference(r)
    return unary_union(shape)


# Minimal geometric stroke fallback when no TTF/OTF file is available on disk
_STROKE_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "A": [[(0, 0), (0.35, 1), (0.7, 0)], [(0.14, 0.35), (0.56, 0.35)]],
    "B": [[(0, 0), (0, 1), (0.5, 1), (0.65, 0.8), (0.5, 0.55), (0, 0.55)], [(0.5, 0.55), (0.7, 0.3), (0.55, 0), (0, 0)]],
    "C": [[(0.68, 0.85), (0.4, 1), (0.1, 0.8), (0, 0.5), (0.1, 0.2), (0.4, 0), (0.68, 0.15)]],
    "D": [[(0, 0), (0, 1), (0.45, 1), (0.7, 0.7), (0.7, 0.3), (0.45, 0), (0, 0)]],
    "E": [[(0.65, 1), (0, 1), (0, 0), (0.65, 0)], [(0, 0.52), (0.5, 0.52)]],
    "F": [[(0.65, 1), (0, 1), (0, 0)], [(0, 0.52), (0.5, 0.52)]],
    "G": [[(0.68, 0.85), (0.4, 1), (0.1, 0.8), (0, 0.5), (0.1, 0.2), (0.4, 0), (0.68, 0.2), (0.68, 0.5), (0.4, 0.5)]],
    "H": [[(0, 0), (0, 1)], [(0.68, 0), (0.68, 1)], [(0, 0.52), (0.68, 0.52)]],
    "I": [[(0.15, 1), (0.55, 1)], [(0.35, 1), (0.35, 0)], [(0.15, 0), (0.55, 0)]],
    "L": [[(0, 1), (0, 0), (0.65, 0)]],
    "M": [[(0, 0), (0, 1), (0.35, 0.45), (0.7, 1), (0.7, 0)]],
    "N": [[(0, 0), (0, 1), (0.68, 0), (0.68, 1)]],
    "O": [[(0.35, 1), (0.65, 0.8), (0.65, 0.2), (0.35, 0), (0.05, 0.2), (0.05, 0.8), (0.35, 1)]],
    "P": [[(0, 0), (0, 1), (0.5, 1), (0.68, 0.78), (0.5, 0.52), (0, 0.52)]],
    "R": [[(0, 0), (0, 1), (0.5, 1), (0.68, 0.78), (0.5, 0.52), (0, 0.52)], [(0.38, 0.52), (0.68, 0)]],
    "S": [[(0.65, 0.85), (0.35, 1), (0.05, 0.82), (0.1, 0.58), (0.6, 0.42), (0.65, 0.18), (0.35, 0), (0.05, 0.15)]],
    "T": [[(0, 1), (0.7, 1)], [(0.35, 1), (0.35, 0)]],
    "U": [[(0, 1), (0, 0.25), (0.35, 0), (0.68, 0.25), (0.68, 1)]],
    "V": [[(0, 1), (0.35, 0), (0.7, 1)]],
    "W": [[(0, 1), (0.18, 0), (0.35, 0.6), (0.52, 0), (0.7, 1)]],
    "X": [[(0, 1), (0.68, 0)], [(0, 0), (0.68, 1)]],
    "Y": [[(0, 1), (0.35, 0.5), (0.7, 1)], [(0.35, 0.5), (0.35, 0)]],
    "Z": [[(0, 1), (0.68, 1), (0, 0), (0.68, 0)]],
    "0": [[(0.35, 1), (0.65, 0.8), (0.65, 0.2), (0.35, 0), (0.05, 0.2), (0.05, 0.8), (0.35, 1)]],
    "1": [[(0.18, 0.8), (0.38, 1), (0.38, 0)], [(0.15, 0), (0.6, 0)]],
    "2": [[(0.05, 0.8), (0.35, 1), (0.65, 0.8), (0.05, 0), (0.68, 0)]],
    "3": [[(0.05, 0.85), (0.35, 1), (0.65, 0.78), (0.35, 0.52), (0.65, 0.25), (0.35, 0), (0.05, 0.15)]],
    "-": [[(0.1, 0.5), (0.6, 0.5)]],
    ".": [[(0.3, 0.05), (0.38, 0.05)]],
}


def _fallback_stroke_polygons(text: str):
    geoms = []
    for li, line in enumerate(text.split("\n")):
        x_cur = 0.0
        y_base = -li * 1.35
        for ch in line.upper():
            if ch == " ":
                x_cur += 0.55
                continue
            strokes = _STROKE_GLYPHS.get(ch, [[(0.1, 0.1), (0.6, 0.1), (0.6, 0.9), (0.1, 0.9), (0.1, 0.1)]])
            for st in strokes:
                pts = [(x_cur + x, y_base + y) for x, y in st]
                geoms.append(LineString(pts).buffer(0.075, cap_style=1, join_style=1))
            x_cur += 0.92
    if not geoms:
        return None
    shape = unary_union(geoms)
    minx, miny, maxx, maxy = shape.bounds
    return affinity.translate(shape, -0.5 * (minx + maxx), -0.5 * (miny + maxy))


def make_text_mesh(
    text: str,
    size_mm: float = 10.0,
    depth_mm: float = 1.5,
    font_path: str | Path | None = None,
    family: str = "Arial",
    bold: bool = False,
    italic: bool = False,
) -> trimesh.Trimesh | None:
    """Create a 3D extruded text mesh using `fontTools` + `shapely` + `trimesh` (no Qt!).

    Falls back cleanly to built-in vector stroke geometry if no `.ttf`/`.otf` font is found.
    Output rests on `Z = 0..depth_mm`, centered at `(0, 0)` in XY, with cap height ~ `size_mm`.
    """
    if not text or not text.strip():
        return None

    shape = None
    fpath: Path | None = None
    if font_path is not None:
        cand = Path(font_path)
        if cand.is_file():
            fpath = cand
    if fpath is None:
        fpath = _find_system_font(family=family, bold=bold, italic=italic)

    if fpath is not None:
        try:
            from fontTools.ttLib import TTFont

            tt = TTFont(str(fpath))
            cmap = tt.getBestCmap() or {}
            glyph_set = tt.getGlyphSet()
            hmtx = tt["hmtx"].metrics
            upm = float(tt["head"].unitsPerEm)
            cap_h = float(getattr(tt.get("OS/2"), "sCapHeight", 0) or upm * 0.72)
            scale = 1.0 / max(1.0, cap_h)

            geoms = []
            for li, line in enumerate(text.split("\n")):
                x_cursor = 0.0
                y_cursor = -li * upm * 1.25
                for ch in line:
                    code = ord(ch)
                    gname = cmap.get(code)
                    if gname is None:
                        x_cursor += upm * 0.4
                        continue
                    adv = float(hmtx.get(gname, (upm * 0.5, 0))[0])
                    if not ch.isspace():
                        gshape = _glyph_to_shapely(glyph_set, gname)
                        if gshape is not None and not gshape.is_empty:
                            geoms.append(affinity.translate(gshape, x_cursor, y_cursor))
                    x_cursor += adv
            tt.close()
            if geoms:
                raw = unary_union(geoms)
                minx, miny, maxx, maxy = raw.bounds
                raw = affinity.translate(raw, -0.5 * (minx + maxx), -0.5 * (miny + maxy))
                shape = affinity.scale(raw, scale, scale, origin=(0.0, 0.0))
        except Exception:  # noqa: BLE001
            shape = None

    if shape is None or shape.is_empty:
        shape = _fallback_stroke_polygons(text)
    if shape is None or shape.is_empty:
        return None

    scaled = affinity.scale(shape, float(size_mm), float(size_mm), origin=(0.0, 0.0))
    polys = list(scaled.geoms) if hasattr(scaled, "geoms") else [scaled]
    parts = [trimesh.creation.extrude_polygon(p, float(depth_mm)) for p in polys if p.area > 1e-6]
    if not parts:
        return None
    return trimesh.util.concatenate(parts)
