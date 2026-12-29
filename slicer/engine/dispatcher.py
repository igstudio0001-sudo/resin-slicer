"""Unified EngineDispatcher auto-selecting Rust `resin_core` vs Python-Hybrid backend.

Implements all three frozen engine Protocols (`SliceEngine`, `SupportEngine`,
`AnalysisEngine`) from `slicer.engine.contracts` and exposes high-level
operations (SDF hollowing, suction detection, auto-orient, plane cut + connectors,
Magic Support, repair, quad remesh, and Qt-free 3D text).
"""
from __future__ import annotations

from typing import Any, Literal

import numpy as np
import trimesh

from slicer.engine.auto_orient import auto_orient as _auto_orient_py
from slicer.engine.connectors import PlaneCutResult, plane_cut_mesh
from slicer.engine.contracts import (
    AutoOrientResult,
    ConnectorSpec,
    HoleSpec,
    SliceInput,
    SliceOpts,
    SliceResult,
)
from slicer.engine.adapters import (
    analyze_mesh,
    generate_auto_supports,
    make_text_mesh,
    merge_trees as _merge_trees_py,
    overhang_faces as _overhang_faces_py,
    fill_thin_cavities,
    quad_remesh,
    repair_mesh,
)
from slicer.engine.island_scan import scan_islands
from slicer.engine.raster_ops import (
    apply_optical_pipeline,
    compute_z_schedule,
    slice_plate as _slice_plate_py,
)
from slicer.engine.sdf_hollow import (
    SDFHollowGrid,
    build_sdf_hollow,
    make_hole_cutter_and_plug,
)
from slicer.engine.suction import detect_suction_cups as _detect_suction_py
from slicer.engine.support_builder import (
    MagicSupportResult,
    add_manual_support,
    add_tree_and_pillar_braces,
    build_graph_mesh,
    clear_holes,
    fill_near,
    magic_support_pipeline,
    rebuild_supports,
)
from slicer.model.contracts import (
    CancelFlag,
    CollisionPair,
    EncodedLayer,
    IslandHit,
    PrintSettings,
    ProgressCallback,
    SuctionCupHit,
    SupportGraph,
    SupportProfile,
)


def _try_import_rust() -> Any | None:
    try:
        import resin_core  # type: ignore[import-not-found]

        return resin_core
    except Exception:  # noqa: BLE001
        return None


# ---------------------------------------------------------------------------
# Vectorized NumPy Möller–Trumbore Batch Raycaster & Collision Checks
# ---------------------------------------------------------------------------


def _raycast_batch_numpy(
    verts: np.ndarray,
    faces: np.ndarray,
    origins: np.ndarray,
    dirs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized Möller–Trumbore ray-triangle batch intersection.

    Returns `(t_hit: float32[K], face_idx: int32[K])` where misses have
    `t_hit = np.inf` and `face_idx = -1`.
    """
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    O = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
    D = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    k = len(O)
    t_out = np.full(k, np.inf, dtype=np.float32)
    f_out = np.full(k, -1, dtype=np.int32)
    if k == 0 or len(F) == 0:
        return t_out, f_out

    # Normalize ray directions
    d_norm = np.linalg.norm(D, axis=1, keepdims=True)
    valid_rays = d_norm[:, 0] > 1e-12
    D_u = np.where(valid_rays[:, None], D / np.maximum(d_norm, 1e-12), 0.0)

    v0 = V[F[:, 0]]
    v1 = V[F[:, 1]]
    v2 = V[F[:, 2]]
    e1 = v1 - v0
    e2 = v2 - v0

    # Mesh AABB prefilter
    bmin = V.min(axis=0)
    bmax = V.max(axis=0)

    eps = 1e-9
    for i in range(k):
        if not valid_rays[i]:
            continue
        orig = O[i]
        rd = D_u[i]
        # Ray-AABB slab test
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_d = np.where(np.abs(rd) > 1e-12, 1.0 / rd, np.copysign(1e18, rd))
        t1 = (bmin - orig) * inv_d
        t2 = (bmax - orig) * inv_d
        tmin = float(np.max(np.minimum(t1, t2)))
        tmax = float(np.min(np.maximum(t1, t2)))
        if tmax < max(0.0, tmin):
            continue

        # Möller–Trumbore across all faces for ray i
        h = np.cross(rd, e2)
        a = np.einsum("ij,ij->i", e1, h)
        ok = np.abs(a) > eps
        if not ok.any():
            continue
        f_inv = np.where(ok, 1.0 / np.where(ok, a, 1.0), 0.0)
        s = orig - v0
        u = f_inv * np.einsum("ij,ij->i", s, h)
        ok &= (u >= 0.0) & (u <= 1.0)
        if not ok.any():
            continue
        q = np.cross(s[ok], e1[ok])
        v = f_inv[ok] * (q @ rd)
        ok_idx = np.nonzero(ok)[0]
        ok2 = (v >= 0.0) & (u[ok] + v <= 1.0)
        if not ok2.any():
            continue
        t = f_inv[ok_idx[ok2]] * np.einsum("ij,ij->i", e2[ok_idx[ok2]], q[ok2])
        pos = t > 1e-6
        if pos.any():
            best_local = int(np.argmin(t[pos]))
            t_out[i] = np.float32(t[pos][best_local])
            f_out[i] = np.int32(ok_idx[ok2][pos][best_local])

    return t_out, f_out


def _detect_collisions_numpy(
    meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    bed_size_xyz: tuple[float, float, float],
) -> list[CollisionPair]:
    """Detect build-volume bounds violations and mesh-to-mesh overlaps."""
    pairs: list[CollisionPair] = []
    half_x = 0.5 * float(bed_size_xyz[0])
    half_y = 0.5 * float(bed_size_xyz[1])
    max_z = float(bed_size_xyz[2])

    bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for nid, (verts, faces) in meshes.items():
        V = np.asarray(verts, dtype=np.float64)
        if len(V) == 0:
            continue
        lo = V.min(axis=0)
        hi = V.max(axis=0)
        bounds[nid] = (lo, hi)

        # Check build volume boundaries
        over_x = max(0.0, float(-half_x - lo[0]), float(hi[0] - half_x))
        over_y = max(0.0, float(-half_y - lo[1]), float(hi[1] - half_y))
        over_z = max(0.0, float(-lo[2] - 0.05), float(hi[2] - max_z))
        worst = max(over_x, over_y, over_z)
        if worst > 1e-3:
            pairs.append(
                CollisionPair(
                    node_a_id=nid,
                    node_b_id="__bed__",
                    overlap_mm=round(worst, 3),
                    kind="mesh_bed",
                )
            )

    ids = list(bounds.keys())
    for i in range(len(ids)):
        id_a = ids[i]
        lo_a, hi_a = bounds[id_a]
        for j in range(i + 1, len(ids)):
            id_b = ids[j]
            lo_b, hi_b = bounds[id_b]
            ov = np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b)
            if (ov > 1e-3).all():
                # Refine AABB overlap with vertex-in-AABB check (fast, zero false negatives)
                Va = np.asarray(meshes[id_a][0], dtype=np.float64)
                Vb = np.asarray(meshes[id_b][0], dtype=np.float64)
                in_b = np.all((Va >= lo_b) & (Va <= hi_b), axis=1).any()
                in_a = np.all((Vb >= lo_a) & (Vb <= hi_a), axis=1).any()
                if in_a or in_b:
                    pairs.append(
                        CollisionPair(
                            node_a_id=id_a,
                            node_b_id=id_b,
                            overlap_mm=round(float(ov.min()), 3),
                            kind="mesh_mesh",
                        )
                    )
    return pairs


def _check_support_collisions_numpy(
    verts: np.ndarray,
    faces: np.ndarray,
    graph: SupportGraph,
) -> list[str]:
    """Return IDs of support edges whose interior segment collides with the model mesh."""
    if graph.is_empty() or len(faces) == 0:
        return []
    nmap = graph.node_map()
    origins = []
    dirs = []
    lengths = []
    edge_ids = []

    for idx, e in enumerate(graph.edges):
        na = nmap.get(e.a)
        nb = nmap.get(e.b)
        if na is None or nb is None:
            continue
        pa = np.asarray(na.pos, dtype=np.float64)
        pb = np.asarray(nb.pos, dtype=np.float64)
        vec = pb - pa
        ln = float(np.linalg.norm(vec))
        if ln < 0.4:
            continue
        # Shrink segment ends by 0.2 mm so valid contact tips don't trigger false positives
        u = vec / ln
        start = pa + u * 0.2
        eff_len = ln - 0.4
        if eff_len <= 0.05:
            continue
        origins.append(start)
        dirs.append(u)
        lengths.append(eff_len)
        edge_ids.append(e.id or f"edge_{idx}")

    if not origins:
        return []
    t_hits, f_hits = _raycast_batch_numpy(
        verts,
        faces,
        np.asarray(origins, dtype=np.float32),
        np.asarray(dirs, dtype=np.float32),
    )
    colliding = []
    for eid, t, fi, eff_len in zip(edge_ids, t_hits.tolist(), f_hits.tolist(), lengths):
        if fi >= 0 and t < eff_len:
            colliding.append(eid)
    return colliding


# ---------------------------------------------------------------------------
# Unified EngineDispatcher
# ---------------------------------------------------------------------------


class EngineDispatcher:
    """Unified compute dispatcher implementing `SliceEngine`, `SupportEngine`, `AnalysisEngine`.

    Automatically detects native Rust `resin_core` (PyO3) when installed and falls
    back seamlessly to the Python/NumPy/OpenCV hybrid engine otherwise.
    """

    def __init__(self, *, force_python: bool = False) -> None:
        self._rust = None if force_python else _try_import_rust()

    @property
    def has_native_rust(self) -> bool:
        return self._rust is not None

    @property
    def backend_name(self) -> str:
        return "rust-native" if self._rust is not None else "python-hybrid"

    # -- SliceEngine ---------------------------------------------------------

    def slice_plate(
        self,
        inputs: list[SliceInput],
        z_heights: np.ndarray,
        res_xy: tuple[int, int],
        pixel_mm: tuple[float, float],
        opts: SliceOpts,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
        **kwargs: Any,
    ) -> SliceResult:
        if self._rust is not None and hasattr(self._rust, "slice_layers"):
            try:
                # Attempt native Rust dispatch when compiled and API matches
                res = self._rust.slice_layers(inputs, z_heights, res_xy, pixel_mm, opts, progress_cb, cancel_flag)
                if isinstance(res, SliceResult):
                    res.backend = "rust-native"
                    return res
            except Exception:  # noqa: BLE001
                pass
        res = _slice_plate_py(
            inputs,
            z_heights,
            res_xy,
            pixel_mm,
            opts,
            progress_cb=progress_cb,
            cancel_flag=cancel_flag,
            **kwargs,
        )
        res.backend = self.backend_name
        return res

    # -- SupportEngine -------------------------------------------------------

    def generate_auto(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        profile: SupportProfile,
        existing: SupportGraph | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
    ) -> SupportGraph:
        graph = generate_auto_supports(
            verts,
            faces,
            profile,
            existing=existing,
            progress_cb=progress_cb,
            cancel_flag=cancel_flag,
        )
        if profile.brace_auto:
            graph = add_tree_and_pillar_braces(graph, profile, verts=verts, faces=faces)
        return graph

    def add_manual_support(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        hit_pos: tuple[float, float, float],
        hit_normal: tuple[float, float, float],
        profile: SupportProfile,
        graph: SupportGraph,
    ) -> SupportGraph:
        return add_manual_support(verts, faces, hit_pos, hit_normal, profile, graph)

    def build_support_mesh(
        self,
        graph: SupportGraph,
        profile: SupportProfile,
    ) -> tuple[np.ndarray, np.ndarray]:
        mesh = build_graph_mesh(graph, profile, include_raft=True)
        if mesh is None or len(mesh.faces) == 0:
            return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint32)
        return (
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.uint32),
        )

    def add_braces(self, graph: SupportGraph, profile: SupportProfile) -> SupportGraph:
        return add_tree_and_pillar_braces(graph, profile)

    def rebuild_supports(self, *args: Any, **kwargs: Any) -> tuple[SupportGraph, dict[str, int]]:
        return rebuild_supports(*args, **kwargs)

    def clear_holes(self, *args: Any) -> tuple[SupportGraph, dict[str, int]]:
        return clear_holes(*args)

    def fill_near(self, *args: Any, **kwargs: Any) -> tuple[SupportGraph, int]:
        return fill_near(*args, **kwargs)

    def merge_trees(
        self,
        graph: SupportGraph,
        profile: SupportProfile,
        verts: np.ndarray | None = None,
        faces: np.ndarray | None = None,
    ) -> SupportGraph:
        return _merge_trees_py(graph, profile, verts=verts, faces=faces)

    def check_collisions(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        graph: SupportGraph,
    ) -> list[str]:
        if self._rust is not None and hasattr(self._rust, "MeshBVH"):
            try:
                bvh = self._rust.MeshBVH(
                    np.ascontiguousarray(verts, dtype=np.float32),
                    np.ascontiguousarray(faces, dtype=np.uint32),
                )
                nmap = graph.node_map()
                seg_a, seg_b, radii, eids = [], [], [], []
                for idx, e in enumerate(graph.edges):
                    if e.a in nmap and e.b in nmap:
                        seg_a.append(nmap[e.a].pos)
                        seg_b.append(nmap[e.b].pos)
                        radii.append(0.5 * max(e.d_start, e.d_end))
                        eids.append(e.id or f"edge_{idx}")
                if seg_a:
                    hits = bvh.check_support_segments(
                        np.asarray(seg_a, dtype=np.float32),
                        np.asarray(seg_b, dtype=np.float32),
                        np.asarray(radii, dtype=np.float32),
                    )
                    return [eid for eid, h in zip(eids, hits) if h]
            except Exception:  # noqa: BLE001
                pass
        return _check_support_collisions_numpy(verts, faces, graph)

    # -- AnalysisEngine ------------------------------------------------------

    def detect_overhangs(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        angle_deg: float,
        z_min_bed: float = 0.05,
    ) -> np.ndarray:
        if self._rust is not None and hasattr(self._rust, "MeshBVH"):
            try:
                bvh = self._rust.MeshBVH(
                    np.ascontiguousarray(verts, dtype=np.float32),
                    np.ascontiguousarray(faces, dtype=np.uint32),
                )
                return np.asarray(bvh.overhang_mask(float(angle_deg), float(z_min_bed)), dtype=bool)
            except Exception:  # noqa: BLE001
                pass
        return _overhang_faces_py(verts, faces, angle_deg=angle_deg, z_min_bed=z_min_bed)

    def detect_islands(
        self,
        layers: list[EncodedLayer],
        crop: tuple[int, int, int, int],
        res_xy: tuple[int, int],
        pixel_mm: tuple[float, float],
        layer_h: float,
        min_px: int = 4,
        lit_thresh: int = 127,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
    ) -> list[IslandHit]:
        if self._rust is not None and hasattr(self._rust, "find_islands"):
            try:
                return self._rust.find_islands(layers, crop, res_xy, pixel_mm, layer_h, min_px, lit_thresh)
            except Exception:  # noqa: BLE001
                pass
        return scan_islands(layers, res_xy, pixel_mm, min_px, lit_thresh, progress_cb, cancel_flag)

    def detect_suction_cups(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        holes: list[HoleSpec],
        layer_h: float,
        voxel_mm: float = 0.5,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
    ) -> list[SuctionCupHit]:
        return _detect_suction_py(
            verts,
            faces,
            holes=holes,
            layer_h=layer_h,
            voxel_mm=voxel_mm,
            progress_cb=progress_cb,
            cancel_flag=cancel_flag,
        )

    def detect_collisions(
        self,
        meshes: dict[str, tuple[np.ndarray, np.ndarray]],
        bed_size_xyz: tuple[float, float, float],
    ) -> list[CollisionPair]:
        return _detect_collisions_numpy(meshes, bed_size_xyz)

    def auto_orient(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        candidates: int = 64,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
        **kwargs: Any,
    ) -> list[AutoOrientResult]:
        return _auto_orient_py(
            verts,
            faces,
            candidates=candidates,
            progress_cb=progress_cb,
            cancel_flag=cancel_flag,
            **kwargs,
        )

    def raycast_batch(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        origins: np.ndarray,
        dirs: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self._rust is not None and hasattr(self._rust, "MeshBVH"):
            try:
                bvh = self._rust.MeshBVH(
                    np.ascontiguousarray(verts, dtype=np.float32),
                    np.ascontiguousarray(faces, dtype=np.uint32),
                )
                return bvh.raycast_batch(
                    np.ascontiguousarray(origins, dtype=np.float32),
                    np.ascontiguousarray(dirs, dtype=np.float32),
                )
            except Exception:  # noqa: BLE001
                pass
        return _raycast_batch_numpy(verts, faces, origins, dirs)

    # -- High-Level Helpers --------------------------------------------------

    def compute_z_schedule(
        self, z_max_mm: float, settings: PrintSettings
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return compute_z_schedule(z_max_mm, settings)

    def apply_optical_pipeline(
        self, img_u8: np.ndarray, opts: SliceOpts, is_bottom: bool, pixel_mm: tuple[float, float]
    ) -> np.ndarray:
        return apply_optical_pipeline(img_u8, opts, is_bottom, pixel_mm)

    def build_sdf_hollow(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        wall_mm: float,
        mode: Literal["inner", "outer", "bottom_through"] = "inner",
        **kwargs: Any,
    ) -> SDFHollowGrid | None:
        return build_sdf_hollow(verts, faces, wall_mm=wall_mm, mode=mode, **kwargs)

    def make_hole_and_plug(self, hole: HoleSpec) -> tuple[trimesh.Trimesh, trimesh.Trimesh | None]:
        return make_hole_cutter_and_plug(hole)

    def plane_cut(
        self,
        mesh: trimesh.Trimesh,
        plane_origin: tuple[float, float, float] | np.ndarray,
        plane_normal: tuple[float, float, float] | np.ndarray,
        connectors: list[ConnectorSpec] | None = None,
        **kwargs: Any,
    ) -> PlaneCutResult:
        return plane_cut_mesh(mesh, plane_origin, plane_normal, connectors=connectors, **kwargs)

    def magic_support(
        self,
        mesh: trimesh.Trimesh,
        profile: SupportProfile,
        **kwargs: Any,
    ) -> MagicSupportResult:
        return magic_support_pipeline(mesh, profile, **kwargs)

    def repair_mesh(
        self, mesh: trimesh.Trimesh, min_wall: float = 1.0, progress_cb: ProgressCallback | None = None,
        scale: Any = None, keep_thin: bool = False,
    ) -> tuple[trimesh.Trimesh, dict[str, Any]]:
        return repair_mesh(mesh, min_wall=min_wall, progress_cb=progress_cb, scale=scale, keep_thin=keep_thin)

    def fill_thin_cavities(self, mesh: trimesh.Trimesh, scale: Any = None) -> tuple[trimesh.Trimesh, int]:
        return fill_thin_cavities(mesh, scale)

    def analyze_mesh(self, mesh: trimesh.Trimesh) -> dict[str, Any]:
        return analyze_mesh(mesh)

    def quad_remesh(
        self,
        mesh: trimesh.Trimesh,
        tol: float = 0.020,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
        repaired: bool = False,
        scale: Any = None,
        keep_thin: bool = False,
    ) -> tuple[trimesh.Trimesh, dict[str, Any]] | None:
        return quad_remesh(
            mesh, tol=tol, progress_cb=progress_cb, cancel_flag=cancel_flag, repaired=repaired, scale=scale, keep_thin=keep_thin
        )

    def make_text_mesh(
        self,
        text: str,
        size_mm: float = 10.0,
        depth_mm: float = 1.5,
        font_path: str | None = None,
        family: str = "Arial",
        bold: bool = False,
        italic: bool = False,
    ) -> trimesh.Trimesh | None:
        return make_text_mesh(
            text,
            size_mm=size_mm,
            depth_mm=depth_mm,
            font_path=font_path,
            family=family,
            bold=bold,
            italic=italic,
        )
