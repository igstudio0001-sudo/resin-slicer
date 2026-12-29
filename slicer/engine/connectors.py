"""Arbitrary-angle Plane Cut + Parametric Connectors (Pin, Dovetail, Snap).

Uses `manifold3d` for exact watertight CSG splitting and male/female connector
key booleans, with a graceful fallback to `mesh_repair` + `trimesh` plane slicing
for open / non-manifold meshes.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Literal

import manifold3d as m3d
import numpy as np
import trimesh

from slicer.engine.contracts import ConnectorSpec


@dataclass
class PlaneCutResult:
    """Output of `plane_cut_mesh` containing both halves and placed connector specs."""

    part_lower: trimesh.Trimesh | None  # -normal side (receives male keys)
    part_upper: trimesh.Trimesh | None  # +normal side (receives female sockets)
    connectors: list[ConnectorSpec] = field(default_factory=list)
    used_manifold: bool = True
    warnings: list[str] = field(default_factory=list)


def _plane_basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = np.asarray(normal, dtype=np.float64)
    ln = float(np.linalg.norm(n))
    if ln < 1e-9:
        n = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n = n / ln
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    u = np.cross(ref, n)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    return u, v, n


def _trimesh_to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold | None:
    if len(mesh.faces) == 0 or len(mesh.vertices) == 0:
        return None
    try:
        m_mesh = m3d.Mesh(
            vert_properties=np.ascontiguousarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.ascontiguousarray(mesh.faces, dtype=np.uint32),
        )
        m_mesh.merge()
        mf = m3d.Manifold(m_mesh)
        if mf.status() != m3d.Error.NoError or mf.is_empty():
            return None
        return mf
    except Exception:  # noqa: BLE001
        return None


def _manifold_to_trimesh(mf: m3d.Manifold) -> trimesh.Trimesh | None:
    if mf.is_empty():
        return None
    out = mf.to_mesh()
    verts = np.asarray(out.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(out.tri_verts, dtype=np.int64)
    if len(faces) == 0 or len(verts) == 0:
        return None
    return trimesh.Trimesh(verts, faces, process=False)


def _half_space_box(
    origin: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    n: np.ndarray,
    extent: float,
    positive_side: bool,
) -> m3d.Manifold:
    """Create a large watertight half-space box lying on the +n or -n side of the plane."""
    # Local box spans [-extent, +extent] in u, v and [0, +extent] (or [-extent, 0]) in n
    box = trimesh.creation.box((2.0 * extent, 2.0 * extent, extent))
    z_shift = 0.5 * extent if positive_side else -0.5 * extent
    box.apply_translation([0.0, 0.0, z_shift])
    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = u
    M[:3, 1] = v
    M[:3, 2] = n
    M[:3, 3] = origin
    box.apply_transform(M)
    mf = _trimesh_to_manifold(box)
    assert mf is not None
    return mf


def _make_pin_solid(radius: float, depth: float, chamfer: float, embed: float = 0.4) -> trimesh.Trimesh:
    """Chamfered cylindrical pin along +Z from `-embed` to `+depth`."""
    r = max(0.15, float(radius))
    h = max(0.2, float(depth))
    ch = min(max(0.0, float(chamfer)), r * 0.45, h * 0.4)
    sections = 28
    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)

    if ch > 1e-4:
        zs = [-embed, h - ch, h]
        rs = [r, r, max(0.1, r - ch)]
    else:
        zs = [-embed, h]
        rs = [r, r]

    rings = [np.column_stack([ri * ca, ri * sa, np.full(sections, zi)]) for zi, ri in zip(zs, rs)]
    verts = np.vstack(rings + [[[0.0, 0.0, zs[0]], [0.0, 0.0, zs[-1]]]])
    cb = len(rings) * sections
    ct = cb + 1
    idx = np.arange(sections, dtype=np.int64)
    nxt = (idx + 1) % sections
    face_blocks = []
    for k in range(len(rings) - 1):
        b0 = k * sections
        b1 = (k + 1) * sections
        face_blocks.append(np.column_stack([b0 + idx, b0 + nxt, b1 + nxt]))
        face_blocks.append(np.column_stack([b0 + idx, b1 + nxt, b1 + idx]))
    face_blocks.append(np.column_stack([np.full(sections, cb), nxt, idx]))
    top_base = (len(rings) - 1) * sections
    face_blocks.append(np.column_stack([np.full(sections, ct), top_base + idx, top_base + nxt]))
    return trimesh.Trimesh(verts, np.vstack(face_blocks), process=False)


def _make_dovetail_solid(
    width: float,
    depth: float,
    thickness: float,
    clearance: float = 0.0,
    embed: float = 0.4,
) -> trimesh.Trimesh:
    """Trapezoidal dovetail prism extruded along +Z from `-embed` to `+depth`.

    Cross-section in (u, v) is a symmetric trapezoid: narrower at neck (v = -t/2)
    and wider at head (v = +t/2), or trapezoidal along Z (flared toward tip) so
    sliding/registering locks cleanly. We use a classic sliding dovetail trapezoid
    in the cut-plane (u, v) extruded along Z with optional clearance expansion.
    """
    w_wide = max(0.5, float(width) + 2.0 * clearance)
    w_neck = max(0.35, float(width) * 0.68 + 2.0 * clearance)
    t_half = max(0.3, 0.5 * float(thickness) + clearance)
    z0 = -embed
    z1 = max(0.2, float(depth) + clearance)

    # 2D CCW trapezoid in (u, v)
    poly = np.array(
        [
            [-0.5 * w_neck, -t_half],
            [0.5 * w_neck, -t_half],
            [0.5 * w_wide, t_half],
            [-0.5 * w_wide, t_half],
        ],
        dtype=np.float64,
    )
    k = len(poly)
    bot = np.column_stack([poly, np.full(k, z0)])
    top = np.column_stack([poly, np.full(k, z1)])
    verts = np.vstack([bot, top, [[0.0, 0.0, z0], [0.0, 0.0, z1]]])
    cb, ct = 2 * k, 2 * k + 1
    idx = np.arange(k, dtype=np.int64)
    nxt = (idx + 1) % k
    faces = np.vstack(
        [
            np.column_stack([idx, nxt, k + nxt]),
            np.column_stack([idx, k + nxt, k + idx]),
            np.column_stack([np.full(k, cb), nxt, idx]),
            np.column_stack([np.full(k, ct), k + idx, k + nxt]),
        ]
    )
    return trimesh.Trimesh(verts, faces, process=False)


def _make_snap_solid(radius: float, depth: float, clearance: float = 0.0, embed: float = 0.4) -> trimesh.Trimesh:
    """Cylindrical snap peg with a subtle retaining bead near the tip."""
    r = max(0.15, float(radius) + clearance)
    h = max(0.4, float(depth) + clearance)
    bead_r = r + 0.2
    sections = 28
    angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    zs = [-embed, h * 0.55, h * 0.78, h * 0.92, h]
    rs = [r, r, bead_r, r, max(0.1, r * 0.75)]
    rings = [np.column_stack([ri * ca, ri * sa, np.full(sections, zi)]) for zi, ri in zip(zs, rs)]
    verts = np.vstack(rings + [[[0.0, 0.0, zs[0]], [0.0, 0.0, zs[-1]]]])
    cb = len(rings) * sections
    ct = cb + 1
    idx = np.arange(sections, dtype=np.int64)
    nxt = (idx + 1) % sections
    face_blocks = []
    for k in range(len(rings) - 1):
        b0 = k * sections
        b1 = (k + 1) * sections
        face_blocks.append(np.column_stack([b0 + idx, b0 + nxt, b1 + nxt]))
        face_blocks.append(np.column_stack([b0 + idx, b1 + nxt, b1 + idx]))
    face_blocks.append(np.column_stack([np.full(sections, cb), nxt, idx]))
    top_base = (len(rings) - 1) * sections
    face_blocks.append(np.column_stack([np.full(sections, ct), top_base + idx, top_base + nxt]))
    return trimesh.Trimesh(verts, np.vstack(face_blocks), process=False)


def build_connector_pair(spec: ConnectorSpec) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Build world-space `(male_mesh, female_socket_mesh)` for a `ConnectorSpec`.

    Male key sits on the `-normal` half and protrudes along `+normal` by `depth_mm`.
    Female socket sits inside the `+normal` half enlarged by `tolerance_mm`.
    """
    u, v, n = _plane_basis(np.asarray(spec.normal_xyz, dtype=np.float64))
    pos = np.asarray(spec.pos_xyz, dtype=np.float64)
    d = max(0.4, float(spec.diameter_mm))
    depth = max(0.3, float(spec.depth_mm))
    tol = max(0.0, float(spec.tolerance_mm))
    chamfer = max(0.0, float(spec.chamfer_mm))

    if spec.kind == "dovetail":
        thickness = max(0.6, d * 0.65)
        male = _make_dovetail_solid(d, depth, thickness, clearance=0.0, embed=0.45)
        female = _make_dovetail_solid(d, depth, thickness, clearance=tol, embed=0.45)
    elif spec.kind == "snap":
        male = _make_snap_solid(0.5 * d, depth, clearance=0.0, embed=0.45)
        female = _make_snap_solid(0.5 * d, depth, clearance=tol, embed=0.45)
    else:
        male = _make_pin_solid(0.5 * d, depth, chamfer=chamfer, embed=0.45)
        female = _make_pin_solid(0.5 * d + tol, depth + tol, chamfer=max(0.0, chamfer * 0.5), embed=0.45)

    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = u
    M[:3, 1] = v
    M[:3, 2] = n
    M[:3, 3] = pos
    male.apply_transform(M)
    female.apply_transform(M)
    return male, female


def auto_place_connectors_on_plane(
    mesh: trimesh.Trimesh,
    plane_origin: tuple[float, float, float] | np.ndarray,
    plane_normal: tuple[float, float, float] | np.ndarray,
    *,
    count: int = 2,
    kind: Literal["pin", "dovetail", "snap"] = "pin",
    diameter_mm: float = 4.0,
    depth_mm: float = 3.0,
    tolerance_mm: float = 0.15,
    chamfer_mm: float = 0.4,
) -> list[ConnectorSpec]:
    """Automatically place up to `count` connectors inside the cut cross-section."""
    if count <= 0:
        return []
    origin = np.asarray(plane_origin, dtype=np.float64)
    u, v, n = _plane_basis(np.asarray(plane_normal, dtype=np.float64))

    # Extract 2D section polygon(s) on the cut plane
    pts_2d: list[tuple[float, float]] = []
    try:
        sec = mesh.section(plane_origin=origin, plane_normal=n)
        if sec is not None:
            # Project section vertices directly into our (u, v) basis
            rel = np.asarray(sec.vertices, dtype=np.float64) - origin
            uv = np.column_stack([rel @ u, rel @ v])
            from shapely.geometry import MultiPoint, Polygon

            # Build polygons from discrete entities or convex hull fallback
            polys = []
            for ent in sec.discrete:
                if len(ent) >= 3:
                    r_ent = np.asarray(ent, dtype=np.float64) - origin
                    p2 = Polygon(np.column_stack([r_ent @ u, r_ent @ v])).buffer(0)
                    if not p2.is_empty and p2.area > 1e-3:
                        polys.append(p2)
            if not polys and len(uv) >= 3:
                hull = MultiPoint(uv).convex_hull
                if hull.area > 1e-3:
                    polys.append(hull)

            if polys:
                polys.sort(key=lambda p: -p.area)
                main_poly = polys[0]
                margin = max(0.5, diameter_mm * 0.65)
                safe = main_poly.buffer(-margin)
                if safe.is_empty:
                    safe = main_poly.buffer(-diameter_mm * 0.25)
                if safe.is_empty:
                    rp = main_poly.representative_point()
                    pts_2d.append((float(rp.x), float(rp.y)))
                elif count == 1:
                    rp = safe.representative_point()
                    pts_2d.append((float(rp.x), float(rp.y)))
                else:
                    # Sample interior points along the major axis of `safe`
                    minx, miny, maxx, maxy = safe.bounds
                    cx, cy = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
                    dx, dy = maxx - minx, maxy - miny
                    for k in range(count):
                        frac = (k + 0.5) / count
                        if dx >= dy:
                            px, py = minx + frac * dx, cy
                        else:
                            px, py = cx, miny + frac * dy
                        from shapely.geometry import Point

                        pt = Point(px, py)
                        if not safe.contains(pt):
                            # Snap to nearest point inside safe
                            from shapely.ops import nearest_points

                            _, pt = nearest_points(pt, safe)
                        pts_2d.append((float(pt.x), float(pt.y)))
    except Exception:  # noqa: BLE001
        pass

    if not pts_2d:
        # Fallback: project mesh centroid onto the cut plane
        c = np.asarray(mesh.centroid, dtype=np.float64)
        c_on_plane = c - ((c - origin) @ n) * n
        rel = c_on_plane - origin
        pts_2d = [(float(rel @ u), float(rel @ v))]

    specs: list[ConnectorSpec] = []
    for pu, pv in pts_2d[:count]:
        wpos = origin + pu * u + pv * v
        specs.append(
            ConnectorSpec(
                kind=kind,
                pos_xyz=(float(wpos[0]), float(wpos[1]), float(wpos[2])),
                normal_xyz=(float(n[0]), float(n[1]), float(n[2])),
                diameter_mm=float(diameter_mm),
                depth_mm=float(depth_mm),
                tolerance_mm=float(tolerance_mm),
                chamfer_mm=float(chamfer_mm),
                id=f"conn_{uuid.uuid4().hex[:8]}",
            )
        )
    return specs


def plane_cut_mesh(
    mesh: trimesh.Trimesh,
    plane_origin: tuple[float, float, float] | np.ndarray,
    plane_normal: tuple[float, float, float] | np.ndarray,
    connectors: list[ConnectorSpec] | None = None,
    *,
    auto_place_count: int = 0,
    connector_kind: Literal["pin", "dovetail", "snap"] = "pin",
    connector_diameter_mm: float = 4.0,
    connector_depth_mm: float = 3.0,
    connector_tolerance_mm: float = 0.15,
    connector_chamfer_mm: float = 0.4,
) -> PlaneCutResult:
    """Cut `mesh` along an arbitrary plane and optionally add Pin/Dovetail/Snap connectors.

    Uses `manifold3d` for watertight CSG splitting & connector booleans. If `mesh`
    is open/non-manifold, attempts automatic repair first and falls back gracefully
    to `trimesh.intersections.slice_mesh_plane` so cutting never crashes.
    """
    origin = np.asarray(plane_origin, dtype=np.float64)
    u, v, n = _plane_basis(np.asarray(plane_normal, dtype=np.float64))
    warnings: list[str] = []

    active_connectors: list[ConnectorSpec] = list(connectors) if connectors else []
    if not active_connectors and auto_place_count > 0:
        active_connectors = auto_place_connectors_on_plane(
            mesh,
            origin,
            n,
            count=auto_place_count,
            kind=connector_kind,
            diameter_mm=connector_diameter_mm,
            depth_mm=connector_depth_mm,
            tolerance_mm=connector_tolerance_mm,
            chamfer_mm=connector_chamfer_mm,
        )

    mf = _trimesh_to_manifold(mesh)
    if mf is None:
        # Try repairing open / inconsistent mesh before falling back
        try:
            from slicer.algorithms.mesh_repair import repair

            repaired, _ = repair(mesh)
            mf = _trimesh_to_manifold(repaired)
            if mf is not None:
                warnings.append("Input mesh was repaired prior to manifold cut.")
        except Exception:  # noqa: BLE001
            mf = None

    if mf is not None:
        ext = float(np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])) * 2.5 + 10.0
        box_upper = _half_space_box(origin, u, v, n, ext, positive_side=True)
        box_lower = _half_space_box(origin, u, v, n, ext, positive_side=False)

        mf_lower = mf ^ box_lower  # intersection
        mf_upper = mf ^ box_upper

        for spec in active_connectors:
            male_tm, female_tm = build_connector_pair(spec)
            mf_male = _trimesh_to_manifold(male_tm)
            mf_female = _trimesh_to_manifold(female_tm)
            if mf_male is not None and not mf_lower.is_empty():
                mf_lower = mf_lower + mf_male
            if mf_female is not None and not mf_upper.is_empty():
                mf_upper = mf_upper - mf_female

        return PlaneCutResult(
            part_lower=_manifold_to_trimesh(mf_lower),
            part_upper=_manifold_to_trimesh(mf_upper),
            connectors=active_connectors,
            used_manifold=True,
            warnings=warnings,
        )

    # Graceful open-mesh fallback via trimesh plane slicing
    warnings.append("Open/non-manifold mesh: used trimesh plane-cut fallback.")
    part_upper = trimesh.intersections.slice_mesh_plane(mesh, plane_normal=n, plane_origin=origin, cap=True)
    part_lower = trimesh.intersections.slice_mesh_plane(mesh, plane_normal=-n, plane_origin=origin, cap=True)
    if part_upper is not None and len(part_upper.faces) == 0:
        part_upper = None
    if part_lower is not None and len(part_lower.faces) == 0:
        part_lower = None

    if active_connectors and part_lower is not None:
        males = [build_connector_pair(c)[0] for c in active_connectors]
        part_lower = trimesh.util.concatenate([part_lower, *males])

    return PlaneCutResult(
        part_lower=part_lower,
        part_upper=part_upper,
        connectors=active_connectors,
        used_manifold=False,
        warnings=warnings,
    )
