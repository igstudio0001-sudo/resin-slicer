"""Scene hierarchy: ModelNode, BuildPlate, and multi-plate Project with estimator & collision checks."""
from __future__ import annotations

import copy
import hashlib
import math
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

import numpy as np
import trimesh

from .contracts import (
    CollisionPair,
    EstimateInfo,
    ModifierKind,
    ModifierSpec,
    PrinterProfile,
    PrintSettings,
    ProjectSignals,
    ResinProfile,
    SupportGraph,
    SupportNodeKind,
    SupportProfile,
    Transform,
)
from .profiles import (
    builtin_print_settings,
    builtin_printers,
    builtin_resins,
    builtin_support_profiles,
    compute_layer_schedule,
    layer_cycle_time_s,
)
from .slice_data import SliceStack


def keeps_supports(delta: np.ndarray) -> bool:
    """Сдвиг по столу, поворот вокруг вертикали, зеркало сбоку: опоры едут с моделью и остаются годными."""
    flat = delta[:2, :2]
    return bool(
        np.allclose(delta[2], (0.0, 0.0, 1.0, 0.0), atol=1e-3)
        and np.allclose(delta[:2, 2], 0.0, atol=1e-3)
        and np.allclose(flat @ flat.T, np.eye(2), atol=1e-3)
    )


def compute_mesh_sha256(mesh: trimesh.Trimesh) -> str:
    """Fast deterministic SHA-256 fingerprint of a mesh's canonical vertex & face arrays."""
    h = hashlib.sha256()
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.uint32)
    h.update(f"V{verts.shape[0]}x{verts.shape[1]}F{faces.shape[0]}x{faces.shape[1]}".encode("ascii"))
    h.update(verts.tobytes())
    h.update(faces.tobytes())
    return h.hexdigest()


def _new_id(prefix: str = "") -> str:
    uid = uuid.uuid4().hex[:12]
    return f"{prefix}{uid}" if prefix else uid


def _transform_tuple(tf: Transform) -> tuple:
    return (
        tf.pos_xyz,
        tf.rot_deg_xyz,
        tf.scale_pct_xyz,
        tf.mirror_xyz,
        tf.lift_mm,
    )


def _segment_intersects_aabb(
    p0: np.ndarray,
    p1: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    pad: float = 0.0,
) -> tuple[bool, float]:
    """Slab test for 3D segment `[p0, p1]` against padded AABB `[bmin, bmax]`."""
    lo = bmin - pad
    hi = bmax + pad
    d = p1 - p0
    tmin = 0.0
    tmax = 1.0
    for axis in range(3):
        if abs(d[axis]) < 1e-12:
            if p0[axis] < lo[axis] or p0[axis] > hi[axis]:
                return False, 0.0
        else:
            inv = 1.0 / d[axis]
            t1 = (lo[axis] - p0[axis]) * inv
            t2 = (hi[axis] - p0[axis]) * inv
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                return False, 0.0
    seg_len = float(np.linalg.norm(d))
    return True, max(0.0, (tmax - tmin) * seg_len)


def _triangle_bboxes_overlap_in_region(
    mesh_a: trimesh.Trimesh,
    mesh_b: trimesh.Trimesh,
    inter_min: np.ndarray,
    inter_max: np.ndarray,
) -> bool:
    """Narrowphase check: verify both meshes have triangles entering the shared AABB overlap."""
    va = np.asarray(mesh_a.vertices, dtype=np.float64)
    fa = np.asarray(mesh_a.faces, dtype=np.int64)
    vb = np.asarray(mesh_b.vertices, dtype=np.float64)
    fb = np.asarray(mesh_b.faces, dtype=np.int64)
    if fa.size == 0 or fb.size == 0:
        return False

    ta = va[fa]  # (Ma, 3, 3)
    ta_min = ta.min(axis=1)
    ta_max = ta.max(axis=1)
    mask_a = np.all((ta_max >= inter_min - 1e-6) & (ta_min <= inter_max + 1e-6), axis=1)
    if not np.any(mask_a):
        return False

    tb = vb[fb]  # (Mb, 3, 3)
    tb_min = tb.min(axis=1)
    tb_max = tb.max(axis=1)
    mask_b = np.all((tb_max >= inter_min - 1e-6) & (tb_min <= inter_max + 1e-6), axis=1)
    if not np.any(mask_b):
        return False

    # Refine on overlapping candidate triangle AABBs (sub-sampled if huge)
    ca_min, ca_max = ta_min[mask_a], ta_max[mask_a]
    cb_min, cb_max = tb_min[mask_b], tb_max[mask_b]
    if ca_min.shape[0] * cb_min.shape[0] <= 200_000:
        # Pairwise triangle AABB overlap check
        overlaps = np.all(
            (ca_max[:, None, :] >= cb_min[None, :, :] - 1e-6)
            & (ca_min[:, None, :] <= cb_max[None, :, :] + 1e-6),
            axis=2,
        )
        return bool(np.any(overlaps))
    # For very dense meshes, check if any candidate triangle centroid lies inside the other mesh
    # or within the overlap bounds of the other candidate set
    b_lo = cb_min.min(axis=0)
    b_hi = cb_max.max(axis=0)
    return bool(np.any(np.all((ca_max >= b_lo) & (ca_min <= b_hi), axis=1)))


# ---------------------------------------------------------------------------
# ModelNode
# ---------------------------------------------------------------------------


@dataclass
class ModelNode:
    """Scene model instance wrapping an immutable `source_mesh` with GPU-ready transforms."""

    name: str
    source_mesh: trimesh.Trimesh
    node_id: str = field(default_factory=lambda: _new_id("node_"))
    mesh_sha256: str = ""
    transform: Transform = field(default_factory=Transform)
    visible: bool = True
    locked: bool = False
    modifier_stack: list[ModifierSpec] = field(default_factory=list)
    supports: SupportGraph = field(default_factory=SupportGraph)
    supports_stale: bool = False
    source_path: str = ""
    # Отверстия у опор изменили, опоры ещё не проверены: места убранных отверстий `(точка в координатах
    # сетки, радиус)`. `None` — проверять нечего
    hole_spots: list[tuple[tuple[float, float, float], float]] | None = None
    # С какими настройками ставили авто-опоры: по ним же они добираются после поворота модели
    auto_profile: SupportProfile | None = None
    # Полость сделали здесь же, инструментом «Полость»: стенку выбрал пользователь, поэтому заливать её нельзя,
    # даже если она тоньше 1 мм
    own_cavity: bool = False

    _cache_key: tuple | None = field(default=None, init=False, repr=False, compare=False)
    _cached_matrix_f64: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _cached_matrix_f32: np.ndarray | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _cached_bbox: tuple[np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _cached_placed_mesh: trimesh.Trimesh | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _support_gen_sig: tuple | None = field(default=None, init=False, repr=False, compare=False)
    # Опоры устарели: положение модели (матрица), для которого верны их координаты
    _support_from_m: np.ndarray | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.node_id:
            self.node_id = _new_id("node_")
        if not self.mesh_sha256:
            self.mesh_sha256 = compute_mesh_sha256(self.source_mesh)
        if self._has_supports() and not self.supports_stale:
            self._support_gen_sig = self._support_signature()

    # --- Transform & GPU Matrix Caching ---------------------------------

    def _current_key(self) -> tuple:
        return (id(self.source_mesh), _transform_tuple(self.transform))

    def _support_signature(self) -> tuple:
        """Transform invariants under which supports stay valid (XY move, Z rot, X/Y mirror)."""
        tf = self.transform
        sx = (-1.0 if tf.mirror_xyz[0] else 1.0) * (tf.scale_pct_xyz[0] / 100.0)
        sy = (-1.0 if tf.mirror_xyz[1] else 1.0) * (tf.scale_pct_xyz[1] / 100.0)
        sz = (-1.0 if tf.mirror_xyz[2] else 1.0) * (tf.scale_pct_xyz[2] / 100.0)
        rx, ry, rz = np.radians(tf.rot_deg_xyz)
        R = trimesh.transformations.euler_matrix(rx, ry, rz, "sxyz")
        up = R[2, :3] * np.array([sx, sy, sz], dtype=np.float64)
        return (
            self.mesh_sha256,
            tuple(float(v) for v in (np.round(up, 6) + 0.0)),
            round(tf.scale_pct_xyz[0], 4),
            round(tf.scale_pct_xyz[1], 4),
            round(tf.scale_pct_xyz[2], 4),
            round(tf.lift_mm + tf.pos_xyz[2], 4),
        )

    def _has_supports(self) -> bool:
        """Опоры есть. Или стояли авто-опоры, но в нынешнем положении не нужны: наклонят — появятся снова."""
        return not self.supports.is_empty() or self.auto_profile is not None

    def mark_supports_fresh(self) -> None:
        self._support_gen_sig = self._support_signature()
        self._support_from_m = None
        self.supports_stale = False
        self.hole_spots = None

    def recheck_supports(self, spots: Iterable[tuple[tuple[float, float, float], float]] = ()) -> None:
        """Отверстия просверлили или убрали (`spots`): опоры рядом с ними пора проверить."""
        if not self._has_supports() or (self.supports_stale and self._support_from_m is None):
            return
        if not self.supports_stale:
            self._support_from_m = self.world_matrix_f64().copy()
            self.supports_stale = True
        self.hole_spots = [*(self.hole_spots or ()), *spots]

    def only_holes_changed(self) -> bool:
        """Модель стоит на своих опорах, проверить нужно только места у отверстий."""
        return self.hole_spots is not None and self._support_signature() == self._support_gen_sig

    def supports_delta(self) -> np.ndarray | None:
        """Куда уехала модель от своих устаревших опор: матрица 4×4, которая ставит прежние кончики на
        нынешнее место модели. `None` — опоры годны или неизвестно, для какого положения их ставили."""
        if not self.supports_stale or self._support_from_m is None:
            return None
        return self.world_matrix_f64() @ np.linalg.inv(self._support_from_m)

    def pose(self) -> tuple[tuple | None, np.ndarray | None]:
        """Нынешнее положение модели — для опор, которые считаются в фоне (`set_support_origin`)."""
        return self._support_signature(), self.world_matrix_f64().copy()

    def support_origin(self) -> tuple[tuple | None, np.ndarray | None]:
        """Для какого положения модели стоят устаревшие опоры."""
        return self._support_gen_sig, self._support_from_m

    def set_support_origin(self, origin: tuple[tuple | None, np.ndarray | None]) -> None:
        """Опоры стоят для положения `origin`: едут за моделью, а если её с тех пор наклонили — устарели."""
        self._support_gen_sig, from_m = origin
        self._support_from_m = from_m
        self.supports_stale = True
        self._settle_supports(from_m)

    def check_supports_stale(self) -> bool:
        if self.supports.is_empty():
            self.supports_stale = False
            return False
        if self._support_gen_sig is not None and self._support_signature() != self._support_gen_sig:
            self.supports_stale = True
        return self.supports_stale

    def _settle_supports(self, from_m: np.ndarray | None) -> None:
        if not self._has_supports() or self._support_gen_sig is None:
            return
        if self._support_signature() != self._support_gen_sig:
            self._support_from_m = from_m
            self.supports_stale = True
        elif from_m is not None:  # опоры годны, в том числе когда модель повернули обратно
            delta = self.world_matrix_f64() @ np.linalg.inv(from_m)
            if not np.allclose(delta, np.eye(4), atol=1e-9):
                self._transform_supports_by(delta)
            spots = self.hole_spots
            self.mark_supports_fresh()
            if spots is not None:
                self.recheck_supports(spots)

    def _transform_supports_by(self, delta_m: np.ndarray) -> None:
        rot = delta_m[:3, :3]
        trans = delta_m[:3, 3]
        for sn in self.supports.nodes:
            p = rot @ np.asarray(sn.pos, dtype=np.float64) + trans
            sn.pos = (float(p[0]), float(p[1]), float(p[2]))
            n = rot @ np.asarray(sn.normal, dtype=np.float64)
            norm = float(np.linalg.norm(n))
            if norm > 1e-12:
                n = n / norm
                sn.normal = (float(n[0]), float(n[1]), float(n[2]))

    def carry_holes(self, delta: np.ndarray) -> None:
        """Дренажные отверстия записаны в координатах стола: едут за моделью, когда её сдвинули матрицей `delta`.

        Диаметр в мм не меняется, а глубина растёт вместе со стенкой (`stretch`, см. `HoleSpec.from_params`).
        """
        if not any(m.kind == ModifierKind.HOLE for m in self.modifier_stack) or np.allclose(delta, np.eye(4), atol=1e-9):
            return
        turn = np.linalg.inv(delta[:3, :3]).T
        for i, m in enumerate(self.modifier_stack):
            if m.kind != ModifierKind.HOLE:
                continue
            p = dict(m.params)
            pos = delta @ (*p.get("pos_xyz", (0.0, 0.0, 0.0)), 1.0)
            out = turn @ np.asarray(p.get("normal_xyz", (0.0, 0.0, -1.0)), dtype=np.float64)
            size = max(1e-9, float(np.linalg.norm(out)))
            p["pos_xyz"] = [round(float(v), 9) + 0.0 for v in pos[:3]]
            p["normal_xyz"] = [round(float(v), 9) + 0.0 for v in out / size]
            stretch = float(p.pop("stretch", 1.0)) / size
            if abs(stretch - 1.0) > 1e-6:
                p["stretch"] = round(stretch, 9)
            self.modifier_stack[i] = replace(m, params=p)  # прежняя запись остаётся в истории отмены

    def set_transform(self, transform: Transform) -> None:
        old_m = self.world_matrix_f64().copy()
        self.transform = transform
        self.invalidate_cache()
        self.carry_holes(self.world_matrix_f64() @ np.linalg.inv(old_m))
        self._settle_supports(self._support_from_m if self.supports_stale else old_m)

    def invalidate_cache(self) -> None:
        self._cache_key = None
        self._cached_matrix_f64 = None
        self._cached_matrix_f32 = None
        self._cached_bbox = None
        self._cached_placed_mesh = None

    def _ensure_matrix_and_bbox(self) -> None:
        key = self._current_key()
        if self._cache_key == key and self._cached_matrix_f64 is not None:
            return
        tf = self.transform
        verts = np.asarray(self.source_mesh.vertices, dtype=np.float64)
        if verts.size == 0:
            M = np.eye(4, dtype=np.float64)
            lo = np.zeros(3, dtype=np.float64)
            hi = np.zeros(3, dtype=np.float64)
        else:
            src_bounds = self.source_mesh.bounds
            center = src_bounds.mean(axis=0)
            sx = tf.scale_pct_xyz[0] / 100.0
            sy = tf.scale_pct_xyz[1] / 100.0
            sz = tf.scale_pct_xyz[2] / 100.0
            S = np.diag(
                [
                    -sx if tf.mirror_xyz[0] else sx,
                    -sy if tf.mirror_xyz[1] else sy,
                    -sz if tf.mirror_xyz[2] else sz,
                    1.0,
                ]
            )
            rx, ry, rz = np.radians(tf.rot_deg_xyz)
            RS = trimesh.transformations.euler_matrix(rx, ry, rz, "sxyz") @ S
            T1 = trimesh.transformations.translation_matrix(-center)
            v_rot = (verts - center) @ RS[:3, :3].T
            v_lo = v_rot.min(axis=0)
            v_hi = v_rot.max(axis=0)
            tx = tf.pos_xyz[0] - 0.5 * (v_lo[0] + v_hi[0])
            ty = tf.pos_xyz[1] - 0.5 * (v_lo[1] + v_hi[1])
            tz = (tf.lift_mm + tf.pos_xyz[2]) - v_lo[2]
            T2 = trimesh.transformations.translation_matrix([tx, ty, tz])
            M = T2 @ RS @ T1
            shift = np.array([tx, ty, tz], dtype=np.float64)
            lo = v_lo + shift
            hi = v_hi + shift

        self._cache_key = key
        self._cached_matrix_f64 = M
        self._cached_matrix_f32 = np.ascontiguousarray(M, dtype=np.float32)
        self._cached_bbox = (lo, hi)
        self._cached_placed_mesh = None

    def world_matrix(self) -> np.ndarray:
        """4x4 float32 world transform matrix (`source_mesh` -> bed mm) for GPU uniforms."""
        self._ensure_matrix_and_bbox()
        assert self._cached_matrix_f32 is not None
        return self._cached_matrix_f32

    def world_matrix_f64(self) -> np.ndarray:
        """4x4 float64 world transform matrix (`source_mesh` -> bed mm)."""
        self._ensure_matrix_and_bbox()
        assert self._cached_matrix_f64 is not None
        return self._cached_matrix_f64

    def bbox(self) -> tuple[np.ndarray, np.ndarray]:
        """World-space `(min_xyz, max_xyz)` AABB computed without duplicating `source_mesh`."""
        self._ensure_matrix_and_bbox()
        assert self._cached_bbox is not None
        return (self._cached_bbox[0].copy(), self._cached_bbox[1].copy())

    def extents_xyz(self) -> tuple[float, float, float]:
        lo, hi = self.bbox()
        ext = hi - lo
        return (float(ext[0]), float(ext[1]), float(ext[2]))

    def placed_mesh(self) -> trimesh.Trimesh:
        """Lazily cached transformed copy of `source_mesh` in world/bed coordinates."""
        self._ensure_matrix_and_bbox()
        if self._cached_placed_mesh is None:
            assert self._cached_matrix_f64 is not None
            mesh = self.source_mesh.copy()
            mesh.apply_transform(self._cached_matrix_f64)
            self._cached_placed_mesh = mesh
        return self._cached_placed_mesh

    def fits_on_bed(self, printer: PrinterProfile, tol: float = 1e-5) -> bool:
        """Return True if the node's world AABB lies inside the printer build volume."""
        lo, hi = self.bbox()
        hx = printer.size_x_mm * 0.5
        hy = printer.size_y_mm * 0.5
        hz = printer.size_z_mm
        return bool(
            lo[0] >= -hx - tol
            and hi[0] <= hx + tol
            and lo[1] >= -hy - tol
            and hi[1] <= hy + tol
            and lo[2] >= -tol
            and hi[2] <= hz + tol
        )

    def to_world(
        self,
        point: Iterable[float] | np.ndarray,
        direction: Iterable[float] | np.ndarray | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Transform a point (and optional unit direction) from source to world space."""
        M = self.world_matrix_f64()
        p = np.asarray(point, dtype=np.float64)
        pw = M[:3, :3] @ p + M[:3, 3]
        if direction is None:
            return pw
        d = np.asarray(direction, dtype=np.float64)
        dw = M[:3, :3] @ d
        norm = float(np.linalg.norm(dw))
        if norm > 1e-12:
            dw = dw / norm
        return pw, dw

    def to_source(
        self,
        point: Iterable[float] | np.ndarray,
        direction: Iterable[float] | np.ndarray | None = None,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Transform a point (and optional unit direction) from world to source space."""
        Mi = np.linalg.inv(self.world_matrix_f64())
        p = np.asarray(point, dtype=np.float64)
        ps = Mi[:3, :3] @ p + Mi[:3, 3]
        if direction is None:
            return ps
        d = np.asarray(direction, dtype=np.float64)
        ds = Mi[:3, :3] @ d
        norm = float(np.linalg.norm(ds))
        if norm > 1e-12:
            ds = ds / norm
        return ps, ds

    # --- Modifiers, Cloning & Volume Estimation -------------------------

    def has_modifier(self, kind: ModifierKind) -> bool:
        return any(m.enabled and m.kind == kind for m in self.modifier_stack)

    def active_modifiers(self, kind: ModifierKind | None = None) -> list[ModifierSpec]:
        return [
            m
            for m in self.modifier_stack
            if m.enabled and (kind is None or m.kind == kind)
        ]

    def clone(
        self,
        new_name: str | None = None,
        offset_xy: tuple[float, float] = (0.0, 0.0),
    ) -> ModelNode:
        """Clone node sharing immutable `source_mesh` reference (zero mesh RAM copy)."""
        dx, dy = float(offset_xy[0]), float(offset_xy[1])
        tf = copy.deepcopy(self.transform)
        tf.pos_xyz = (
            tf.pos_xyz[0] + dx,
            tf.pos_xyz[1] + dy,
            tf.pos_xyz[2],
        )
        cloned_supports = copy.deepcopy(self.supports)
        if not cloned_supports.is_empty() and not self.supports_stale and (dx != 0.0 or dy != 0.0):
            for sn in cloned_supports.nodes:
                sn.pos = (sn.pos[0] + dx, sn.pos[1] + dy, sn.pos[2])
        cloned = ModelNode(
            name=new_name or f"{self.name} (copy)",
            source_mesh=self.source_mesh,
            mesh_sha256=self.mesh_sha256,
            transform=tf,
            visible=self.visible,
            locked=False,
            modifier_stack=[copy.deepcopy(m) for m in self.modifier_stack],
            supports=cloned_supports,
            supports_stale=self.supports_stale,
            source_path=self.source_path,
            auto_profile=copy.deepcopy(self.auto_profile),
            own_cavity=self.own_cavity,
        )
        cloned.carry_holes(trimesh.transformations.translation_matrix((dx, dy, 0.0)))
        if self.supports_stale:
            cloned.hole_spots = copy.copy(self.hole_spots)
            cloned.set_support_origin(self.support_origin())
        return cloned

    def estimate_volume_mm3(self) -> float:
        """Estimate world-space resin volume in mm^3, accounting for scale and hollow/infill."""
        tf = self.transform
        sx = abs(tf.scale_pct_xyz[0] / 100.0)
        sy = abs(tf.scale_pct_xyz[1] / 100.0)
        sz = abs(tf.scale_pct_xyz[2] / 100.0)
        scale_vol = sx * sy * sz
        if scale_vol <= 0.0 or len(self.source_mesh.faces) == 0:
            return 0.0

        raw_vol = abs(float(self.source_mesh.volume))
        if raw_vol <= 1e-9:
            ext = self.source_mesh.extents
            raw_vol = float(ext[0] * ext[1] * ext[2]) * 0.5
        vol = raw_vol * scale_vol

        # Account for enabled HOLLOW (+ optional INFILL) modifier
        hollow_mods = self.active_modifiers(ModifierKind.HOLLOW)
        if hollow_mods:
            hm = hollow_mods[-1]
            wall = float(hm.params.get("wall_mm", hm.params.get("thickness", 2.0)))
            if wall > 0.0:
                area_scale = (sx * sy + sy * sz + sz * sx) / 3.0
                surf_area = abs(float(self.source_mesh.area)) * area_scale
                shell_vol = min(vol, surf_area * wall)
                cavity_vol = max(0.0, vol - shell_vol)
                infill_frac = 0.0
                infill_mods = self.active_modifiers(ModifierKind.INFILL)
                if infill_mods:
                    im = infill_mods[-1]
                    if str(im.params.get("pattern", "none")) != "none":
                        infill_frac = max(0.0, min(1.0, float(im.params.get("density_pct", 20.0)) / 100.0))
                vol = shell_vol + cavity_vol * infill_frac

        return max(0.0, float(vol))

    def estimate_support_volume_mm3(self) -> float:
        """Estimate total volume of `SupportGraph` struts and raft in mm^3."""
        if self.supports.is_empty():
            return 0.0
        nmap = self.supports.node_map()
        vol = 0.0
        for edge in self.supports.edges:
            na = nmap.get(edge.a)
            nb = nmap.get(edge.b)
            if na is None or nb is None:
                continue
            pa = np.asarray(na.pos, dtype=np.float64)
            pb = np.asarray(nb.pos, dtype=np.float64)
            h = float(np.linalg.norm(pb - pa))
            r1 = max(0.0, float(edge.d_start) * 0.5)
            r2 = max(0.0, float(edge.d_end) * 0.5)
            vol += (math.pi * h / 3.0) * (r1 * r1 + r1 * r2 + r2 * r2)

        raft = self.supports.raft
        if raft.enabled and self.supports.nodes:
            feet = [
                n.pos
                for n in self.supports.nodes
                if str(n.kind) == SupportNodeKind.FOOT.value or n.kind == SupportNodeKind.FOOT
            ]
            pts = np.asarray(feet if feet else [n.pos for n in self.supports.nodes], dtype=np.float64)
            dx = float(pts[:, 0].max() - pts[:, 0].min()) + 2.0 * max(0.0, raft.margin_mm)
            dy = float(pts[:, 1].max() - pts[:, 1].min()) + 2.0 * max(0.0, raft.margin_mm)
            # Single-foot circular pad vs multi-foot hull approximation (~0.75 fill of XY bbox)
            fill = 0.785 if len(pts) == 1 else 0.75
            raft_area = max(0.0, dx * dy * fill)
            density = max(0.0, min(100.0, float(raft.density_pct))) / 100.0
            vol += raft_area * max(0.0, float(raft.thickness_mm)) * density

        return max(0.0, float(vol))


# ---------------------------------------------------------------------------
# BuildPlate
# ---------------------------------------------------------------------------


@dataclass
class BuildPlate:
    """Single virtual build plate holding positioned `ModelNode` instances and selection."""

    plate_id: str = field(default_factory=lambda: _new_id("plate_"))
    name: str = "Plate 1"
    nodes: list[ModelNode] = field(default_factory=list)
    selected_ids: set[str] = field(default_factory=set)

    def get_node(self, node_id: str) -> ModelNode | None:
        for n in self.nodes:
            if n.node_id == node_id:
                return n
        return None

    def add_node(self, node: ModelNode) -> ModelNode:
        self.nodes.append(node)
        return node

    def add_mesh(
        self,
        mesh: trimesh.Trimesh,
        name: str,
        transform: Transform | None = None,
        source_path: str = "",
    ) -> ModelNode:
        node = ModelNode(
            name=name,
            source_mesh=mesh,
            transform=copy.deepcopy(transform) if transform is not None else Transform(),
            source_path=source_path,
        )
        self.nodes.append(node)
        return node

    def remove_node(self, node_id: str) -> ModelNode | None:
        for i, n in enumerate(self.nodes):
            if n.node_id == node_id:
                self.selected_ids.discard(node_id)
                return self.nodes.pop(i)
        return None

    def remove_nodes(self, node_ids: Iterable[str]) -> list[ModelNode]:
        targets = set(node_ids)
        removed: list[ModelNode] = []
        kept: list[ModelNode] = []
        for n in self.nodes:
            if n.node_id in targets:
                removed.append(n)
                self.selected_ids.discard(n.node_id)
            else:
                kept.append(n)
        self.nodes = kept
        return removed

    def unique_name(self, name: str, also: Iterable[str] = ()) -> str:
        """`name`, если на столе такого нет, иначе «имя (копия N)»."""
        taken = {n.name for n in self.nodes} | set(also)
        if name not in taken:
            return name
        base, k = name.split(" (копия")[0].split(" (copy")[0], 1
        while f"{base} (копия {k})" in taken:
            k += 1
        return f"{base} (копия {k})"

    def _copy_name(self, name: str) -> str:
        base = name.split(" (copy")[0]
        count = sum(1 for n in self.nodes if n.name.startswith(base))
        return f"{base} (copy {count})"

    def duplicate(
        self,
        node_ids: Iterable[str] | None = None,
        offset_xy: tuple[float, float] = (10.0, 10.0),
    ) -> list[ModelNode]:
        ids = list(node_ids) if node_ids is not None else list(self.selected_ids)
        created: list[ModelNode] = []
        for nid in ids:
            orig = self.get_node(nid)
            if orig is None:
                continue
            copy_node = orig.clone(new_name=self._copy_name(orig.name), offset_xy=offset_xy)
            self.nodes.append(copy_node)
            created.append(copy_node)
        if created:
            self.selected_ids = {n.node_id for n in created}
        return created

    def select(self, node_ids: Iterable[str], replace: bool = True) -> list[str]:
        valid = {n.node_id for n in self.nodes}
        picked = {nid for nid in node_ids if nid in valid}
        if replace:
            self.selected_ids = picked
        else:
            self.selected_ids |= picked
        return sorted(self.selected_ids)

    def deselect(self, node_ids: Iterable[str] | None = None) -> list[str]:
        if node_ids is None:
            self.selected_ids.clear()
        else:
            self.selected_ids -= set(node_ids)
        return sorted(self.selected_ids)

    def select_all(self) -> list[str]:
        self.selected_ids = {n.node_id for n in self.nodes if n.visible}
        return sorted(self.selected_ids)

    def selected_nodes(self) -> list[ModelNode]:
        return [n for n in self.nodes if n.node_id in self.selected_ids]

    def _resolve_targets(self, node_ids: Iterable[str] | None) -> list[ModelNode]:
        if node_ids is not None:
            wanted = set(node_ids)
            return [n for n in self.nodes if n.node_id in wanted and not n.locked]
        if self.selected_ids:
            return [n for n in self.nodes if n.node_id in self.selected_ids and not n.locked]
        return [n for n in self.nodes if n.visible and not n.locked]

    def drop_to_bed(self, node_ids: Iterable[str] | None = None) -> list[str]:
        """Drop target nodes cleanly onto `Z = 0`."""
        changed: list[str] = []
        for node in self._resolve_targets(node_ids):
            tf = copy.deepcopy(node.transform)
            tf.lift_mm = 0.0
            tf.pos_xyz = (tf.pos_xyz[0], tf.pos_xyz[1], 0.0)
            node.set_transform(tf)
            changed.append(node.node_id)
        return changed

    def center(self, node_ids: Iterable[str] | None = None) -> list[str]:
        """Center target node (or group centroid preserving relative offsets) at bed `(0, 0)`."""
        targets = self._resolve_targets(node_ids)
        if not targets:
            return []
        mins = []
        maxs = []
        for node in targets:
            lo, hi = node.bbox()
            mins.append(lo)
            maxs.append(hi)
        group_lo = np.min(np.vstack(mins), axis=0)
        group_hi = np.max(np.vstack(maxs), axis=0)
        dx = -0.5 * float(group_lo[0] + group_hi[0])
        dy = -0.5 * float(group_lo[1] + group_hi[1])
        changed: list[str] = []
        for node in targets:
            tf = copy.deepcopy(node.transform)
            tf.pos_xyz = (tf.pos_xyz[0] + dx, tf.pos_xyz[1] + dy, tf.pos_xyz[2])
            node.set_transform(tf)
            changed.append(node.node_id)
        return changed

    def arrange_plate(
        self,
        printer: PrinterProfile,
        margin_mm: float = 4.0,
        allow_rotation: bool = False,
        include_raft_margin: bool = True,
        node_ids: Iterable[str] | None = None,
    ) -> bool:
        """Auto-arrange models in rows with bbox + optional raft margin and optional 90° Z rotation.

        Returns True if all arranged models fit inside `printer.size_xyz`.
        """
        if node_ids is not None:
            wanted = set(node_ids)
            targets = [n for n in self.nodes if n.node_id in wanted and not n.locked]
        else:
            targets = [n for n in self.nodes if n.visible and not n.locked]
        if not targets:
            return True

        bed_x = printer.size_x_mm
        items: list[tuple[ModelNode, float, float]] = []
        for node in targets:
            ext_x, ext_y, _ = node.extents_xyz()
            raft_pad = 0.0
            if include_raft_margin and not node.supports.is_empty() and node.supports.raft.enabled:
                raft_pad = 2.0 * max(0.0, float(node.supports.raft.margin_mm))
            w = ext_x + raft_pad
            h = ext_y + raft_pad

            if allow_rotation:
                # Prefer landscape orientation (wider along X, shorter along Y) when it fits bed_x,
                # or rotate if current width exceeds bed_x while height fits.
                should_rot = (w > bed_x >= h) or (h > w and h <= bed_x)
                if should_rot:
                    tf = copy.deepcopy(node.transform)
                    rx, ry, rz = tf.rot_deg_xyz
                    tf.rot_deg_xyz = (rx, ry, (rz + 90.0) % 360.0)
                    node.set_transform(tf)
                    ext_x, ext_y, _ = node.extents_xyz()
                    w = ext_x + raft_pad
                    h = ext_y + raft_pad

            items.append((node, w, h))

        # Sort tallest rows first for tighter shelf packing
        items.sort(key=lambda it: (-it[2], -it[1]))

        rows: list[tuple[list[tuple[ModelNode, float, float]], float, float]] = []
        row: list[tuple[ModelNode, float, float]] = []
        row_w = 0.0
        row_h = 0.0
        for node, w, h in items:
            needed = w if not row else (row_w + margin_mm + w)
            if row and needed > bed_x:
                rows.append((row, row_w, row_h))
                row = []
                row_w = 0.0
                row_h = 0.0
                needed = w
            row.append((node, w, h))
            row_w = needed
            row_h = max(row_h, h)
        if row:
            rows.append((row, row_w, row_h))

        total_h = sum(r[2] for r in rows) + margin_mm * max(0, len(rows) - 1)
        cursor_y = 0.5 * total_h
        for r_items, r_w, r_h in rows:
            cursor_x = -0.5 * r_w
            for node, w, h in r_items:
                tf = copy.deepcopy(node.transform)
                tf.pos_xyz = (cursor_x + 0.5 * w, cursor_y - 0.5 * r_h, tf.pos_xyz[2])
                node.set_transform(tf)
                cursor_x += w + margin_mm
            cursor_y -= r_h + margin_mm

        return all(node.fits_on_bed(printer) for node in targets)

    def free_spot_offset(
        self, node: ModelNode, printer: PrinterProfile, margin_mm: float = 4.0
    ) -> tuple[float, float] | None:
        """Ближайший сдвиг (dx, dy), при котором `node` не задевает другие модели и стоит на столе.

        `(0, 0)` — место и так свободно, `None` — свободного места нет.
        """
        lo, hi = node.bbox()
        others = [n.bbox() for n in self.nodes if n.visible and n.node_id != node.node_id]
        return self.free_box_offset(lo, hi, others, printer, margin_mm)

    @classmethod
    def free_box_offset(
        cls, lo, hi, others: list, printer: PrinterProfile, margin_mm: float = 4.0
    ) -> tuple[float, float] | None:
        """То же для коробки `lo…hi` среди коробок `others`. Без соседей она лишь не должна выходить за край стола."""
        half = np.array([printer.size_x_mm, printer.size_y_mm]) * 0.5
        if not others and (np.subtract(hi, lo)[:2] > 2 * half + 1e-6).any():
            return (0.0, 0.0)  # больше стола: двигать бесполезно
        olo = np.array([b[0][:2] for b in others], dtype=np.float64).reshape(-1, 2) - margin_mm
        ohi = np.array([b[1][:2] for b in others], dtype=np.float64).reshape(-1, 2) + margin_mm

        # Лучшие места — вплотную к соседям и к краям стола
        cand = []
        for ax in (0, 1):
            vals = np.concatenate(
                ([0.0, -half[ax] - lo[ax], half[ax] - hi[ax]], olo[:, ax] - hi[ax], ohi[:, ax] - lo[ax])
            )
            ok = (lo[ax] + vals >= -half[ax] - 1e-6) & (hi[ax] + vals <= half[ax] + 1e-6)
            cand.append(vals[ok])
        gx, gy = (a.ravel() for a in np.meshgrid(cand[0], cand[1]))
        clear = np.ones(gx.size, dtype=bool)
        for a, b in zip(olo, ohi):
            clear &= (
                (hi[0] + gx <= a[0] + 1e-6)
                | (lo[0] + gx >= b[0] - 1e-6)
                | (hi[1] + gy <= a[1] + 1e-6)
                | (lo[1] + gy >= b[1] - 1e-6)
            )
        clear |= (gx == 0.0) & (gy == 0.0) & cls._no_overlap(lo, hi, others)
        if not clear.any():
            return None
        d = np.where(clear, gx * gx + gy * gy, np.inf)
        k = int(np.argmin(d))
        return float(gx[k]), float(gy[k])

    def place_after_turn(self, node: ModelNode, boxes: list, printer: PrinterProfile) -> tuple[float, float, bool]:
        """На сколько сдвинуть повёрнутую модель, чтобы она стояла на столе и не задевала соседей: (dx, dy, тесно ли).

        `boxes` — коробки `(lo, hi)`, которые она займёт: сначала вместе с подошвой опор, потом сама модель (если с
        подошвой места не нашлось). Соседи, с которыми `node` пересекается уже сейчас, не мешают: их так поставили.
        Если свободного места нет (тесно), модель хотя бы не выходит за край стола.
        """
        now = node.bbox()
        others = [n.bbox() for n in self.nodes if n.visible and n is not node]
        others = [b for b in others if self._no_overlap(*now, [b])]
        for lo, hi in boxes:
            if np.subtract(hi, lo)[0] <= printer.size_x_mm + 1e-6 and np.subtract(hi, lo)[1] <= printer.size_y_mm + 1e-6:
                spot = self.free_box_offset(lo, hi, others, printer)
                if spot is not None:
                    return *spot, False
        lo, hi = boxes[-1]
        small = bool((np.subtract(hi, lo)[:2] <= (printer.size_x_mm, printer.size_y_mm)).all())
        return *self.free_box_offset(lo, hi, [], printer), small

    @staticmethod
    def _no_overlap(lo, hi, others) -> bool:
        return all(
            hi[0] <= a[0] or lo[0] >= b[0] or hi[1] <= a[1] or lo[1] >= b[1] for a, b in others
        )

    def out_of_bounds_ids(self, printer: PrinterProfile) -> list[str]:
        return [n.node_id for n in self.nodes if n.visible and not n.fits_on_bed(printer)]

    def all_fit_on_bed(self, printer: PrinterProfile) -> bool:
        return not self.out_of_bounds_ids(printer)

    def max_z_mm(self) -> float:
        z_max = 0.0
        for n in self.nodes:
            if not n.visible:
                continue
            _, hi = n.bbox()
            z_max = max(z_max, float(hi[2]))
        return z_max


# ---------------------------------------------------------------------------
# Multi-Plate Project
# ---------------------------------------------------------------------------


class Project:
    """Root multi-plate project state (1..100 plates), profiles, slice stacks, and signal bus."""

    MAX_PLATES = 100

    def __init__(
        self,
        name: str = "Untitled",
        printer: PrinterProfile | None = None,
        resin: ResinProfile | None = None,
        settings: PrintSettings | None = None,
        support_profile: SupportProfile | None = None,
        plates: list[BuildPlate] | None = None,
        active_plate_id: str | None = None,
    ) -> None:
        self.name = name
        self.printer = copy.deepcopy(printer) if printer is not None else builtin_printers()[0]
        self.resin = copy.deepcopy(resin) if resin is not None else builtin_resins()[0]
        self.settings = (
            copy.deepcopy(settings) if settings is not None else builtin_print_settings()[0]
        )
        self.support_profile = (
            copy.deepcopy(support_profile)
            if support_profile is not None
            else builtin_support_profiles()[1]
        )
        self.signals = ProjectSignals()
        self.slice_stacks: dict[str, SliceStack] = {}
        self.project_path: Path | None = None
        self.dirty: bool = False
        self.revision: int = 0

        if plates:
            if len(plates) > self.MAX_PLATES:
                raise ValueError(f"Project supports at most {self.MAX_PLATES} plates")
            self.plates: list[BuildPlate] = list(plates)
        else:
            self.plates = [BuildPlate(plate_id="plate_1", name="Plate 1")]

        if active_plate_id and self.get_plate(active_plate_id) is not None:
            self.active_plate_id = active_plate_id
        else:
            self.active_plate_id = self.plates[0].plate_id

    # --- Plate Management -----------------------------------------------

    def get_plate(self, plate_id: str) -> BuildPlate | None:
        for p in self.plates:
            if p.plate_id == plate_id:
                return p
        return None

    def active_plate(self) -> BuildPlate:
        plate = self.get_plate(self.active_plate_id)
        if plate is None:
            self.active_plate_id = self.plates[0].plate_id
            return self.plates[0]
        return plate

    def set_active_plate(self, plate_id: str) -> BuildPlate:
        plate = self.get_plate(plate_id)
        if plate is None:
            raise KeyError(f"Unknown plate_id: {plate_id}")
        if self.active_plate_id != plate_id:
            self.active_plate_id = plate_id
            self.signals.plate_changed.emit(plate_id)
            self.signals.selection_changed.emit(sorted(plate.selected_ids))
            self.signals.estimate_changed.emit(self.estimate_plate(plate_id))
        return plate

    def _next_plate_id_and_name(self, name: str | None) -> tuple[str, str]:
        existing_ids = {p.plate_id for p in self.plates}
        idx = len(self.plates) + 1
        while f"plate_{idx}" in existing_ids:
            idx += 1
        return f"plate_{idx}", name or f"Plate {idx}"

    def add_plate(self, name: str | None = None, activate: bool = True) -> BuildPlate:
        if len(self.plates) >= self.MAX_PLATES:
            raise ValueError(f"Cannot exceed {self.MAX_PLATES} build plates")
        pid, pname = self._next_plate_id_and_name(name)
        plate = BuildPlate(plate_id=pid, name=pname)
        self.plates.append(plate)
        self.mark_dirty(True)
        self.signals.plate_added.emit(plate.plate_id)
        if activate:
            self.set_active_plate(plate.plate_id)
        return plate

    def remove_plate(self, plate_id: str) -> BuildPlate:
        if len(self.plates) <= 1:
            raise ValueError("Cannot remove the last remaining build plate")
        idx = next((i for i, p in enumerate(self.plates) if p.plate_id == plate_id), None)
        if idx is None:
            raise KeyError(f"Unknown plate_id: {plate_id}")
        removed = self.plates.pop(idx)
        self.slice_stacks.pop(plate_id, None)
        self.mark_dirty(True)
        self.signals.plate_removed.emit(plate_id)
        if self.active_plate_id == plate_id:
            new_active = self.plates[min(idx, len(self.plates) - 1)]
            self.active_plate_id = new_active.plate_id
            self.signals.plate_changed.emit(new_active.plate_id)
            self.signals.selection_changed.emit(sorted(new_active.selected_ids))
            self.signals.estimate_changed.emit(self.estimate_plate(new_active.plate_id))
        return removed

    def duplicate_plate(self, plate_id: str | None = None, activate: bool = True) -> BuildPlate:
        src = self.get_plate(plate_id) if plate_id is not None else self.active_plate()
        if src is None:
            raise KeyError(f"Unknown plate_id: {plate_id}")
        new_plate = self.add_plate(name=f"{src.name} (copy)", activate=False)
        for node in src.nodes:
            new_plate.add_node(node.clone(new_name=node.name))
        if activate:
            self.set_active_plate(new_plate.plate_id)
        else:
            self.signals.scene_changed.emit(new_plate.plate_id)
        return new_plate

    def reorder_plates(self, ordered_plate_ids: list[str]) -> None:
        if set(ordered_plate_ids) != {p.plate_id for p in self.plates} or len(
            ordered_plate_ids
        ) != len(self.plates):
            raise ValueError("ordered_plate_ids must be a permutation of existing plate IDs")
        lookup = {p.plate_id: p for p in self.plates}
        self.plates = [lookup[pid] for pid in ordered_plate_ids]
        self.mark_dirty(True)
        self.signals.plates_reordered.emit()

    def move_node_to_plate(
        self,
        node_id: str,
        target_plate_id: str,
        source_plate_id: str | None = None,
    ) -> ModelNode:
        """Move `node_id` from its current plate to `target_plate_id`."""
        dst = self.get_plate(target_plate_id)
        if dst is None:
            raise KeyError(f"Unknown target plate_id: {target_plate_id}")

        src: BuildPlate | None = None
        if source_plate_id is not None:
            src = self.get_plate(source_plate_id)
        else:
            for p in self.plates:
                if p.get_node(node_id) is not None:
                    src = p
                    break
        if src is None:
            raise KeyError(f"Node not found on any plate: {node_id}")

        node = src.get_node(node_id)
        if node is None:
            raise KeyError(f"Node {node_id} not found on plate {src.plate_id}")
        if src.plate_id == dst.plate_id:
            return node

        src.remove_node(node_id)
        dst.add_node(node)
        dst.select([node_id], replace=True)
        self.mark_dirty(True)
        self.signals.scene_changed.emit(src.plate_id)
        self.signals.scene_changed.emit(dst.plate_id)
        if self.active_plate_id == src.plate_id:
            self.signals.selection_changed.emit(sorted(src.selected_ids))
        elif self.active_plate_id == dst.plate_id:
            self.signals.selection_changed.emit(sorted(dst.selected_ids))
        self.signals.estimate_changed.emit(self.estimate_plate(self.active_plate_id))
        return node

    # --- Profiles & Slice Stacks ----------------------------------------

    def set_printer(self, printer: PrinterProfile) -> None:
        self.printer = copy.deepcopy(printer)
        self.mark_dirty(True)
        self.signals.profile_changed.emit("printer")
        self.signals.estimate_changed.emit(self.estimate_plate())

    def set_resin(self, resin: ResinProfile) -> None:
        self.resin = copy.deepcopy(resin)
        self.mark_dirty(True)
        self.signals.profile_changed.emit("resin")
        self.signals.estimate_changed.emit(self.estimate_plate())

    def set_settings(self, settings: PrintSettings) -> None:
        self.settings = copy.deepcopy(settings)
        self.mark_dirty(True)
        self.signals.profile_changed.emit("print")
        self.signals.estimate_changed.emit(self.estimate_plate())

    def set_support_profile(self, support_profile: SupportProfile) -> None:
        self.support_profile = copy.deepcopy(support_profile)
        self.mark_dirty(True)
        self.signals.profile_changed.emit("support")

    def set_slice_stack(self, plate_id: str, stack: SliceStack | None) -> None:
        if stack is None:
            self.slice_stacks.pop(plate_id, None)
        else:
            self.slice_stacks[plate_id] = stack
        self.signals.slice_changed.emit(plate_id)
        if plate_id == self.active_plate_id:
            self.signals.estimate_changed.emit(self.estimate_plate(plate_id))

    def get_slice_stack(self, plate_id: str | None = None) -> SliceStack | None:
        pid = plate_id or self.active_plate_id
        return self.slice_stacks.get(pid)

    def mark_dirty(self, dirty: bool = True) -> None:
        flag = bool(dirty)
        if flag:
            self.revision += 1  # по нему автосохранение видит, менялось ли что-то с прошлой копии
        if self.dirty != flag:
            self.dirty = flag
            self.signals.dirty_changed.emit(flag)

    # --- Estimation (Volume, Mass, Cost, Layers & TSMC+Rest Time) -------

    def estimate_plate(self, plate_id: str | None = None) -> EstimateInfo:
        """Compute live volume (mL), weight (g), cost, layer count, and TSMC print duration."""
        plate = self.get_plate(plate_id) if plate_id is not None else self.active_plate()
        if plate is None:
            raise KeyError(f"Unknown plate_id: {plate_id}")

        opened = self.slice_stacks.get(plate.plate_id)
        if opened is not None and opened.loaded_from and not plate.nodes:
            return opened.estimate  # открыт готовый файл: его сводка записана в нём самом

        visible_nodes = [n for n in plate.nodes if n.visible]
        height_mm = 0.0
        model_mm3 = 0.0
        support_mm3 = 0.0
        for node in visible_nodes:
            _, hi = node.bbox()
            height_mm = max(height_mm, float(hi[2]))
            model_mm3 += node.estimate_volume_mm3()
            support_mm3 += node.estimate_support_volume_mm3()

        schedule = compute_layer_schedule(height_mm, self.settings)
        layer_count = len(schedule)

        total_time_s = 0.0
        supports_tsmc = bool(self.printer.supports_tsmc)
        # После нижних и переходных слоёв все слои одинаковы (если нет диапазонов по высоте):
        # время считаем один раз — оценка обновляется при каждой правке модели
        same_from = (
            layer_count
            if self.settings.multi_param_enabled
            else max(0, int(self.settings.bottom_layer_count)) + max(0, int(self.settings.transition_layer_count))
        )
        layer_s = 0.0
        for idx, (z_mid, _lh) in enumerate(schedule):
            if idx <= same_from:
                layer_s = layer_cycle_time_s(
                    self.settings,
                    idx,
                    z_mm=z_mid,
                    supports_tsmc=supports_tsmc,
                )
            total_time_s += layer_s

        model_ml = model_mm3 / 1000.0
        support_ml = support_mm3 / 1000.0
        total_ml = model_ml + support_ml
        weight_g = total_ml * float(self.resin.density_g_ml)
        cost = (total_ml / 1000.0) * float(self.resin.cost_per_liter)

        stack = self.slice_stacks.get(plate.plate_id)
        islands = stack.islands if stack is not None else []
        suction_count = len(stack.suction_cups) if stack is not None else 0

        return EstimateInfo(
            layer_count=layer_count,
            height_mm=round(height_mm, 4),
            model_volume_ml=round(model_ml, 4),
            support_volume_ml=round(support_ml, 4),
            total_volume_ml=round(total_ml, 4),
            weight_g=round(weight_g, 4),
            cost=round(cost, 4),
            currency=self.resin.currency,
            print_time_s=round(total_time_s, 2),
            island_count=len(islands),
            island_danger=sum(hit.dangerous for hit in islands),
            suction_count=suction_count,
        )

    # --- Collision Detection --------------------------------------------

    def detect_collisions(
        self,
        plate_id: str | None = None,
        tol: float = 1e-4,
    ) -> list[CollisionPair]:
        """Detect out-of-bed bounds, mesh-mesh intersections, and support-mesh intersections."""
        plate = self.get_plate(plate_id) if plate_id is not None else self.active_plate()
        if plate is None:
            raise KeyError(f"Unknown plate_id: {plate_id}")

        visible = [n for n in plate.nodes if n.visible]
        collisions: list[CollisionPair] = []
        bboxes = {n.node_id: n.bbox() for n in visible}

        # 1. Bed-volume bounds checks
        hx = self.printer.size_x_mm * 0.5
        hy = self.printer.size_y_mm * 0.5
        hz = self.printer.size_z_mm
        for node in visible:
            lo, hi = bboxes[node.node_id]
            pen = max(
                -hx - float(lo[0]),
                float(hi[0]) - hx,
                -hy - float(lo[1]),
                float(hi[1]) - hy,
                -float(lo[2]),
                float(hi[2]) - hz,
                0.0,
            )
            if pen > tol:
                collisions.append(
                    CollisionPair(
                        node_a_id=node.node_id,
                        node_b_id="__bed__",
                        overlap_mm=round(pen, 4),
                        kind="mesh_bed",
                    )
                )

        # 2. Pairwise mesh-mesh checks (AABB broadphase + triangle-AABB narrowphase)
        for i in range(len(visible)):
            na = visible[i]
            lo_a, hi_a = bboxes[na.node_id]
            for j in range(i + 1, len(visible)):
                nb = visible[j]
                lo_b, hi_b = bboxes[nb.node_id]
                inter_min = np.maximum(lo_a, lo_b)
                inter_max = np.minimum(hi_a, hi_b)
                ov = inter_max - inter_min
                if float(ov.min()) <= tol:
                    continue
                if _triangle_bboxes_overlap_in_region(
                    na.placed_mesh(), nb.placed_mesh(), inter_min, inter_max
                ):
                    collisions.append(
                        CollisionPair(
                            node_a_id=na.node_id,
                            node_b_id=nb.node_id,
                            overlap_mm=round(float(ov.min()), 4),
                            kind="mesh_mesh",
                        )
                    )

        # 3. Support-mesh checks (struts of node A penetrating another node B)
        for na in visible:
            if na.supports.is_empty():
                continue
            nmap = na.supports.node_map()
            for nb in visible:
                if nb.node_id == na.node_id:
                    continue
                lo_b, hi_b = bboxes[nb.node_id]
                max_ov = 0.0
                for edge in na.supports.edges:
                    sa = nmap.get(edge.a)
                    sb = nmap.get(edge.b)
                    if sa is None or sb is None:
                        continue
                    r = 0.5 * max(float(edge.d_start), float(edge.d_end))
                    hit, depth = _segment_intersects_aabb(
                        np.asarray(sa.pos, dtype=np.float64),
                        np.asarray(sb.pos, dtype=np.float64),
                        lo_b,
                        hi_b,
                        pad=r,
                    )
                    if hit and depth > max_ov:
                        max_ov = depth
                if max_ov > tol:
                    collisions.append(
                        CollisionPair(
                            node_a_id=na.node_id,
                            node_b_id=nb.node_id,
                            overlap_mm=round(max_ov, 4),
                            kind="support_mesh",
                        )
                    )

        return collisions
