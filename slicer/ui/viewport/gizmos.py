"""Screen-constant-size 3D Transform & Support-Edit Gizmos for slicer.

Includes:
- Pure mathematical `GizmoController` for hit-testing & drag solving (100% testable headless).
- `GizmoRenderer` uploading lightweight unit geometry and drawing on top of the 3D scene
  (depth-cleared) via the OpenGL 3.3 Core unlit shader.
- `transform_to_matrix` helper matching the `Transform` contract for zero-rebuild GPU updates.
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass, replace
from typing import Any, Iterable

import numpy as np
from numpy.typing import NDArray

from slicer.model.contracts import Transform
from .camera import OrbitCamera
from .interface import GizmoMode
from .shaders import ShaderProgram

try:
    from OpenGL import GL as gl  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    gl = None  # type: ignore[assignment]

_EPS = 1e-7

# Standard RGB axis & highlight colors
COL_X = (0.937, 0.267, 0.267, 1.0)       # #EF4444
COL_Y = (0.180, 0.800, 0.443, 1.0)       # #2ECC71
COL_Z = (0.231, 0.510, 0.965, 1.0)       # #3B82F6
COL_UNIFORM = (0.902, 0.914, 0.937, 1.0) # #E6E9EF
COL_HOVER = (0.133, 0.784, 0.910, 1.0)   # #22C8E8 cyan active/hover
COL_ACTIVE = (1.000, 0.840, 0.200, 1.0)  # bright gold while dragging
COL_NECK = (0.960, 0.620, 0.040, 1.0)    # шейка опоры
COL_SELECTED = (1.000, 1.000, 1.000, 1.0)  # узлы выбранных опор

AXIS_VECS: dict[str, NDArray[np.float64]] = {
    "x": np.array([1.0, 0.0, 0.0], dtype=np.float64),
    "y": np.array([0.0, 1.0, 0.0], dtype=np.float64),
    "z": np.array([0.0, 0.0, 1.0], dtype=np.float64),
}


# ---------------------------------------------------------------------------
# Transform <-> Matrix Math (same sxyz Euler convention as in model/scene.py)
# ---------------------------------------------------------------------------


def euler_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> NDArray[np.float64]:
    """Static-XYZ extrinsic rotation matrix: Rz @ Ry @ Rx."""
    rx, ry, rz = math.radians(rx_deg), math.radians(ry_deg), math.radians(rz_deg)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    rx_m = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry_m = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz_m = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz_m @ ry_m @ rx_m


def matrix_to_euler_deg(r: NDArray[np.float64]) -> tuple[float, float, float]:
    """Extract static-XYZ Euler degrees `(rx, ry, rz)` from 3x3 rotation matrix."""
    sy = float(np.clip(-r[2, 0], -1.0, 1.0))
    ry = math.asin(sy)
    cy = math.cos(ry)
    if abs(cy) > 1e-6:
        rx = math.atan2(float(r[2, 1]), float(r[2, 2]))
        rz = math.atan2(float(r[1, 0]), float(r[0, 0]))
    else:
        rx = math.atan2(float(-r[1, 2]), float(r[1, 1]))
        rz = 0.0
    # «+ 0.0» превращает −0.0 в обычный ноль
    return (
        round(math.degrees(rx), 4) + 0.0,
        round(math.degrees(ry), 4) + 0.0,
        round(math.degrees(rz), 4) + 0.0,
    )


def _axis_angle_matrix(axis: NDArray[np.float64], angle_rad: float) -> NDArray[np.float64]:
    a = axis / max(_EPS, float(np.linalg.norm(axis)))
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    t = 1.0 - c
    x, y, z = float(a[0]), float(a[1]), float(a[2])
    return np.array(
        [
            [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
            [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
            [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
        ],
        dtype=np.float64,
    )


def transform_to_matrix(
    transform: Transform,
    src_bounds_min: NDArray[np.float64] | Iterable[float],
    src_bounds_max: NDArray[np.float64] | Iterable[float],
    verts: NDArray[np.float32] | None = None,
) -> NDArray[np.float32]:
    """Compute world 4x4 matrix from a `Transform` and source mesh AABB in O(1).

    С вершинами `verts` результат точный, как у `ModelNode.world_matrix`. По одной коробке повёрнутая
    круглая модель висела бы над столом: углы коробки ниже самой модели.
    """
    lo0 = np.asarray(src_bounds_min, dtype=np.float64).reshape(3)
    hi0 = np.asarray(src_bounds_max, dtype=np.float64).reshape(3)
    center = 0.5 * (lo0 + hi0)

    sx = float(transform.scale_pct_xyz[0]) / 100.0
    sy = float(transform.scale_pct_xyz[1]) / 100.0
    sz = float(transform.scale_pct_xyz[2]) / 100.0
    if transform.mirror_xyz[0]:
        sx = -sx
    if transform.mirror_xyz[1]:
        sy = -sy
    if transform.mirror_xyz[2]:
        sz = -sz

    s_mat = np.diag([sx, sy, sz])
    r_mat = euler_matrix(*transform.rot_deg_xyz)
    rs = r_mat @ s_mat

    # Transform 8 AABB corners around source center to compute placed XY center & Z bottom
    if verts is not None and len(verts):
        turned = verts @ rs.T.astype(np.float32)
        shift = rs @ center
        lo = turned.min(axis=0).astype(np.float64) - shift
        hi = turned.max(axis=0).astype(np.float64) - shift
    else:
        corners = np.array(
            [[x, y, z] for x in (lo0[0], hi0[0]) for y in (lo0[1], hi0[1]) for z in (lo0[2], hi0[2])],
            dtype=np.float64,
        ) - center[None, :]
        rot_corners = corners @ rs.T
        lo = rot_corners.min(axis=0)
        hi = rot_corners.max(axis=0)

    tx = float(transform.pos_xyz[0]) - 0.5 * (lo[0] + hi[0])
    ty = float(transform.pos_xyz[1]) - 0.5 * (lo[1] + hi[1])
    tz = float(transform.pos_xyz[2]) + float(transform.lift_mm) - lo[2]

    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = rs
    m[:3, 3] = np.array([tx, ty, tz], dtype=np.float64) - rs @ center
    return m.astype(np.float32)


# ---------------------------------------------------------------------------
# Geometric Ray Helpers
# ---------------------------------------------------------------------------


def _dist_point_to_segment_2d(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float]:
    """Return `(distance_px, t in [0,1])` from 2D point `(px, py)` to segment `(a, b)`."""
    abx = bx - ax
    aby = by - ay
    ab2 = abx * abx + aby * aby
    if ab2 < 1e-8:
        return math.hypot(px - ax, py - ay), 0.0
    t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab2))
    cx = ax + t * abx
    cy = ay + t * aby
    return math.hypot(px - cx, py - cy), t


def _point_in_quad_2d(
    px: float, py: float, pts: list[tuple[float, float]]
) -> bool:
    """Convex/simple 2D polygon hit test using ray casting."""
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def _closest_param_on_line(
    ray_o: NDArray[np.float64],
    ray_d: NDArray[np.float64],
    line_o: NDArray[np.float64],
    line_d: NDArray[np.float64],
) -> float | None:
    """Return parameter `s` along `(line_o, line_d)` closest to ray `(ray_o, ray_d)`."""
    w0 = line_o - ray_o
    a = float(np.dot(line_d, line_d))
    b = float(np.dot(line_d, ray_d))
    c = float(np.dot(ray_d, ray_d))
    d = float(np.dot(line_d, w0))
    e = float(np.dot(ray_d, w0))
    denom = a * c - b * b
    if abs(denom) < 1e-7:
        return None
    return (b * e - c * d) / denom


def _ray_plane_intersect(
    ray_o: NDArray[np.float64],
    ray_d: NDArray[np.float64],
    plane_p: NDArray[np.float64],
    plane_n: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    denom = float(np.dot(ray_d, plane_n))
    if abs(denom) < 1e-6:
        return None
    t = float(np.dot(plane_p - ray_o, plane_n)) / denom
    return ray_o + ray_d * t


# ---------------------------------------------------------------------------
# Gizmo Controller (Pure Math — Zero GL Dependency)
# ---------------------------------------------------------------------------


@dataclass
class SupportHandleInfo:
    node_id: str
    sub_id: str
    kind: str  # "tip" | "joint" | "foot"
    pos: NDArray[np.float64]
    normal: NDArray[np.float64]


class GizmoController:
    """Manages 3D gizmo state, hit-testing, and snapped Move/Rotate/Scale dragging."""

    SCREEN_RADIUS_PX: float = 86.0
    HIT_TOLERANCE_PX: float = 11.0
    MOVE_SNAP_MM: float = 1.0
    ROTATE_SNAP_DEG: float = 15.0
    SCALE_SNAP_PCT: float = 5.0

    def __init__(self) -> None:
        self.mode: GizmoMode = GizmoMode.NONE
        self.origin: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self.visible: bool = False
        self.hovered_handle: str | None = None
        self.active_handle: str | None = None

        # Support edit handles
        self.support_handles: list[SupportHandleInfo] = []
        self.handle_centers: NDArray[np.float64] = np.zeros((0, 3))
        self.handle_names: list[str] = []
        self.selected_supports: set[tuple[str, str]] = set()  # (модель, узел) выбранных опор

        # Drag session state
        self._dragging: bool = False
        self._drag_origin: NDArray[np.float64] = np.zeros(3, dtype=np.float64)
        self._drag_start_screen: tuple[float, float] = (0.0, 0.0)
        self._drag_start_param: float = 0.0
        self._drag_start_plane_pt: NDArray[np.float64] | None = None
        self._drag_start_vec: NDArray[np.float64] | None = None
        self._drag_scale_ref: float = 1.0
        self._initial_transforms: dict[str, Transform] = {}
        self._current_transforms: dict[str, Transform] = {}
        self._last_delta_label: str = ""

    @property
    def is_dragging(self) -> bool:
        return self._dragging

    @property
    def delta_label(self) -> str:
        """Human-readable live readout during a gizmo drag (e.g. 'dX +12.0 mm')."""
        return self._last_delta_label

    def world_scale(self, camera: OrbitCamera) -> float:
        """World-space length (mm) corresponding to `SCREEN_RADIUS_PX` at gizmo origin."""
        return max(1.0, camera.world_units_per_pixel(self.origin) * self.SCREEN_RADIUS_PX)

    def set_mode(self, mode: GizmoMode) -> None:
        if mode != self.mode:
            self.cancel_drag()
            self.mode = mode
            self.hovered_handle = None

    def set_origin(self, origin: NDArray[np.float64] | Iterable[float], visible: bool = True) -> None:
        self.origin = np.asarray(origin, dtype=np.float64).reshape(3)
        self.visible = bool(visible)

    def set_support_handles(self, handles: list[SupportHandleInfo]) -> None:
        self.support_handles = list(handles)
        self.handle_centers = np.array([h.pos for h in handles], dtype=np.float64).reshape(-1, 3)
        self.handle_names = [f"support:{h.node_id}:{h.sub_id}:{h.kind}" for h in handles]

    # ------------------------------------------------------------------
    # Hit Testing
    # ------------------------------------------------------------------

    def handle_half_sizes(self, camera: OrbitCamera) -> NDArray[np.float64]:
        """Половина стороны каждого кубика «Правки», мм: на экране не мельче 13 точек."""
        return np.maximum(0.5, camera.units_per_pixel_at(self.handle_centers) * 6.5)

    def handle_colors(self) -> list[tuple[float, float, float, float]]:
        """Цвет каждого кубика «Правки»: под мышью золотой, у выбранных опор белый, у остальных свой."""
        base = {"tip": COL_HOVER, "joint": COL_NECK, "foot": COL_Y}
        cols = [
            COL_SELECTED if (h.node_id, h.sub_id) in self.selected_supports else base.get(h.kind, COL_UNIFORM)
            for h in self.support_handles
        ]
        if self.hovered_handle in self.handle_names:
            cols[self.handle_names.index(self.hovered_handle)] = COL_ACTIVE
        return cols

    def support_handle_at(self, screen_x: float, screen_y: float, camera: OrbitCamera) -> int | None:
        """Номер кубика «Правки» под мышью: верхний из тех, на которых она стоит, а мимо кубиков ближайший."""
        if not self.support_handles:
            return None
        spots = camera.points_to_screen(self.handle_centers)
        dx, dy = np.abs(spots[:, 0] - screen_x), np.abs(spots[:, 1] - screen_y)
        seen = np.abs(spots[:, 2]) <= 1.0
        on = seen & (np.maximum(dx, dy) <= self.handle_half_sizes(camera) / camera.units_per_pixel_at(self.handle_centers))
        if on.any():
            return int(np.argmin(np.where(on, spots[:, 2], np.inf)))
        away = np.where(seen, np.hypot(dx, dy), np.inf)
        i = int(np.argmin(away))
        return i if away[i] < self.HIT_TOLERANCE_PX + 2.0 else None

    def hit_test(self, screen_x: float, screen_y: float, camera: OrbitCamera) -> str | None:
        """Return handle name under `(screen_x, screen_y)`, or `None`."""
        if self.mode == GizmoMode.NONE:
            return None

        if self.mode == GizmoMode.SUPPORT_EDIT:
            i = self.support_handle_at(screen_x, screen_y, camera)
            return None if i is None else self.handle_names[i]

        if not self.visible:
            return None

        s = self.world_scale(camera)
        o = self.origin
        ox, oy, oz = camera.world_to_screen(o)
        if oz < -1.0 or oz > 1.0:
            return None

        if self.mode == GizmoMode.MOVE:
            # 1. Check XY / XZ / YZ plane handles first
            planes = (
                ("move_xy", AXIS_VECS["x"], AXIS_VECS["y"]),
                ("move_xz", AXIS_VECS["x"], AXIS_VECS["z"]),
                ("move_yz", AXIS_VECS["y"], AXIS_VECS["z"]),
            )
            p0_f, p1_f = 0.26 * s, 0.50 * s
            for name, u, v in planes:
                quad_3d = [
                    o + u * p0_f + v * p0_f,
                    o + u * p1_f + v * p0_f,
                    o + u * p1_f + v * p1_f,
                    o + u * p0_f + v * p1_f,
                ]
                quad_2d = [(camera.world_to_screen(p)[0], camera.world_to_screen(p)[1]) for p in quad_3d]
                if _point_in_quad_2d(screen_x, screen_y, quad_2d):
                    return name

            # 2. Check X / Y / Z axis arrows
            best_name: str | None = None
            best_dist = self.HIT_TOLERANCE_PX
            for ax_key, ax_vec in AXIS_VECS.items():
                tip = o + ax_vec * (1.05 * s)
                tx, ty, _ = camera.world_to_screen(tip)
                dist, t_seg = _dist_point_to_segment_2d(screen_x, screen_y, ox, oy, tx, ty)
                if t_seg > 0.08 and dist < best_dist:
                    best_dist = dist
                    best_name = f"move_{ax_key}"
            return best_name

        if self.mode == GizmoMode.ROTATE:
            radius = 0.92 * s
            best_name = None
            best_dist = self.HIT_TOLERANCE_PX
            n_seg = 48
            angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
            ring_defs = (
                ("rot_x", AXIS_VECS["y"], AXIS_VECS["z"]),
                ("rot_y", AXIS_VECS["z"], AXIS_VECS["x"]),
                ("rot_z", AXIS_VECS["x"], AXIS_VECS["y"]),
            )
            for name, u, v in ring_defs:
                pts_2d: list[tuple[float, float]] = []
                for ang in angles:
                    p = o + (math.cos(ang) * u + math.sin(ang) * v) * radius
                    sx, sy, _ = camera.world_to_screen(p)
                    pts_2d.append((sx, sy))
                for i in range(n_seg):
                    a = pts_2d[i]
                    b = pts_2d[(i + 1) % n_seg]
                    dist, _ = _dist_point_to_segment_2d(screen_x, screen_y, a[0], a[1], b[0], b[1])
                    if dist < best_dist:
                        best_dist = dist
                        best_name = name
            return best_name

        if self.mode == GizmoMode.SCALE:
            # 1. Center uniform cube
            if math.hypot(screen_x - ox, screen_y - oy) <= self.HIT_TOLERANCE_PX + 3.0:
                return "scale_uniform"
            # 2. X / Y / Z axis stems + cube tips
            best_name = None
            best_dist = self.HIT_TOLERANCE_PX + 1.0
            for ax_key, ax_vec in AXIS_VECS.items():
                tip = o + ax_vec * (0.95 * s)
                tx, ty, _ = camera.world_to_screen(tip)
                dist, t_seg = _dist_point_to_segment_2d(screen_x, screen_y, ox, oy, tx, ty)
                if t_seg > 0.12 and dist < best_dist:
                    best_dist = dist
                    best_name = f"scale_{ax_key}"
            return best_name

        return None

    # ------------------------------------------------------------------
    # Drag Lifecycle
    # ------------------------------------------------------------------

    def begin_drag(
        self,
        handle: str,
        screen_x: float,
        screen_y: float,
        camera: OrbitCamera,
        initial_transforms: dict[str, Transform],
    ) -> None:
        """Start dragging `handle` on the provided `{node_id: Transform}` map."""
        self.active_handle = handle
        self._dragging = True
        self._drag_origin = self.origin.copy()
        self._drag_start_screen = (float(screen_x), float(screen_y))
        self._drag_scale_ref = max(1.0, self.world_scale(camera))
        self._initial_transforms = {nid: replace(tr) for nid, tr in initial_transforms.items()}
        self._current_transforms = {nid: replace(tr) for nid, tr in initial_transforms.items()}
        self._drag_start_param = 0.0
        self._drag_start_plane_pt = None
        self._drag_start_vec = None
        self._last_delta_label = ""

        ray_o, ray_d = camera.screen_to_ray(screen_x, screen_y)

        if handle in ("move_x", "move_y", "move_z", "scale_x", "scale_y", "scale_z"):
            ax = AXIS_VECS[handle[-1]]
            param = _closest_param_on_line(ray_o, ray_d, self._drag_origin, ax)
            self._drag_start_param = 0.0 if param is None else param

        elif handle in ("move_xy", "move_xz", "move_yz"):
            normal_key = {"move_xy": "z", "move_xz": "y", "move_yz": "x"}[handle]
            pt = _ray_plane_intersect(ray_o, ray_d, self._drag_origin, AXIS_VECS[normal_key])
            self._drag_start_plane_pt = pt

        elif handle in ("rot_x", "rot_y", "rot_z"):
            ax = AXIS_VECS[handle[-1]]
            pt = _ray_plane_intersect(ray_o, ray_d, self._drag_origin, ax)
            if pt is not None:
                v = pt - self._drag_origin
                vn = float(np.linalg.norm(v))
                self._drag_start_vec = (v / vn) if vn > 1e-5 else None

    def update_drag(
        self,
        screen_x: float,
        screen_y: float,
        camera: OrbitCamera,
        shift_held: bool = False,
    ) -> dict[str, Transform]:
        """Solve updated transforms for the current cursor position."""
        if not self._dragging or not self.active_handle:
            return {nid: replace(tr) for nid, tr in self._current_transforms.items()}

        handle = self.active_handle
        ray_o, ray_d = camera.screen_to_ray(screen_x, screen_y)
        updated: dict[str, Transform] = {}

        # --- MOVE AXIS ---
        if handle in ("move_x", "move_y", "move_z"):
            ax_key = handle[-1]
            ax = AXIS_VECS[ax_key]
            param = _closest_param_on_line(ray_o, ray_d, self._drag_origin, ax)
            delta = 0.0 if param is None else (param - self._drag_start_param)
            if shift_held:
                delta = round(delta / self.MOVE_SNAP_MM) * self.MOVE_SNAP_MM
            vec = ax * delta
            self._last_delta_label = f"d{ax_key.upper()} {delta:+.2f} mm"
            self.origin = self._drag_origin + vec
            for nid, init in self._initial_transforms.items():
                px, py, pz = init.pos_xyz
                lift = init.lift_mm
                if ax_key == "x":
                    px += float(delta)
                elif ax_key == "y":
                    py += float(delta)
                else:
                    lift += float(delta)
                updated[nid] = replace(init, pos_xyz=(px, py, pz), lift_mm=lift)

        # --- MOVE PLANE ---
        elif handle in ("move_xy", "move_xz", "move_yz"):
            normal_key = {"move_xy": "z", "move_xz": "y", "move_yz": "x"}[handle]
            pt = _ray_plane_intersect(ray_o, ray_d, self._drag_origin, AXIS_VECS[normal_key])
            if pt is not None and self._drag_start_plane_pt is not None:
                dvec = pt - self._drag_start_plane_pt
            else:
                dvec = np.zeros(3, dtype=np.float64)
            if shift_held:
                dvec = np.round(dvec / self.MOVE_SNAP_MM) * self.MOVE_SNAP_MM
            if normal_key == "z":
                dvec[2] = 0.0
            elif normal_key == "y":
                dvec[1] = 0.0
            else:
                dvec[0] = 0.0
            self._last_delta_label = f"d({dvec[0]:+.1f}, {dvec[1]:+.1f}, {dvec[2]:+.1f}) mm"
            self.origin = self._drag_origin + dvec
            for nid, init in self._initial_transforms.items():
                px, py, pz = init.pos_xyz
                updated[nid] = replace(
                    init,
                    pos_xyz=(px + float(dvec[0]), py + float(dvec[1]), pz),
                    lift_mm=init.lift_mm + float(dvec[2]),
                )

        # --- ROTATE AXIS ---
        elif handle in ("rot_x", "rot_y", "rot_z"):
            ax_key = handle[-1]
            ax = AXIS_VECS[ax_key]
            angle_deg = 0.0
            pt = _ray_plane_intersect(ray_o, ray_d, self._drag_origin, ax)
            if pt is not None and self._drag_start_vec is not None:
                v = pt - self._drag_origin
                vn = float(np.linalg.norm(v))
                if vn > 1e-5:
                    v = v / vn
                    sin_a = float(np.dot(np.cross(self._drag_start_vec, v), ax))
                    cos_a = float(np.clip(np.dot(self._drag_start_vec, v), -1.0, 1.0))
                    angle_deg = math.degrees(math.atan2(sin_a, cos_a))
            else:
                # Edge-on fallback: horizontal mouse drag maps to rotation degrees
                angle_deg = (screen_x - self._drag_start_screen[0]) * 0.6

            if shift_held:
                angle_deg = round(angle_deg / self.ROTATE_SNAP_DEG) * self.ROTATE_SNAP_DEG

            self._last_delta_label = f"R{ax_key.upper()} {angle_deg:+.1f}°"
            r_delta = _axis_angle_matrix(ax, math.radians(angle_deg))
            for nid, init in self._initial_transforms.items():
                r_init = euler_matrix(*init.rot_deg_xyz)
                r_new = r_delta @ r_init
                updated[nid] = replace(init, rot_deg_xyz=matrix_to_euler_deg(r_new))

        # --- SCALE AXIS / UNIFORM ---
        elif handle in ("scale_x", "scale_y", "scale_z", "scale_uniform"):
            if handle == "scale_uniform":
                dx = (screen_x - self._drag_start_screen[0]) - (screen_y - self._drag_start_screen[1])
                factor = max(0.05, 1.0 + dx / 160.0)
            else:
                ax_key = handle[-1]
                ax = AXIS_VECS[ax_key]
                param = _closest_param_on_line(ray_o, ray_d, self._drag_origin, ax)
                delta = 0.0 if param is None else (param - self._drag_start_param)
                factor = max(0.05, 1.0 + delta / max(1.0, self._drag_scale_ref))

            if shift_held:
                pct = max(5.0, round((factor * 100.0) / self.SCALE_SNAP_PCT) * self.SCALE_SNAP_PCT)
                factor = pct / 100.0

            self._last_delta_label = f"Scale {factor * 100.0:.1f}%"
            for nid, init in self._initial_transforms.items():
                sx, sy, sz = init.scale_pct_xyz
                if handle == "scale_uniform":
                    ns = (
                        float(np.clip(sx * factor, 1.0, 10000.0)),
                        float(np.clip(sy * factor, 1.0, 10000.0)),
                        float(np.clip(sz * factor, 1.0, 10000.0)),
                    )
                else:
                    idx = {"x": 0, "y": 1, "z": 2}[handle[-1]]
                    vals = [sx, sy, sz]
                    vals[idx] = float(np.clip(vals[idx] * factor, 1.0, 10000.0))
                    ns = (vals[0], vals[1], vals[2])
                updated[nid] = replace(init, scale_pct_xyz=ns)
        else:
            updated = {nid: replace(tr) for nid, tr in self._initial_transforms.items()}

        self._current_transforms = updated
        return {nid: replace(tr) for nid, tr in updated.items()}

    def end_drag(self) -> dict[str, Transform]:
        """Commit drag and return final transforms."""
        result = {nid: replace(tr) for nid, tr in self._current_transforms.items()}
        self._dragging = False
        self.active_handle = None
        self._last_delta_label = ""
        return result

    def cancel_drag(self) -> dict[str, Transform]:
        """Abort drag and return original pre-drag transforms."""
        result = {nid: replace(tr) for nid, tr in self._initial_transforms.items()}
        if self._dragging:
            self.origin = self._drag_origin.copy()
        self._dragging = False
        self.active_handle = None
        self._last_delta_label = ""
        return result


# ---------------------------------------------------------------------------
# OpenGL 3.3 Core Gizmo Renderer (Depth-Cleared Overlay)
# ---------------------------------------------------------------------------


def _build_cylinder_tris(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    radius: float,
    color: tuple[float, float, float, float],
    sides: int = 10,
) -> NDArray[np.float32]:
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return np.zeros((0, 7), dtype=np.float32)
    z = axis / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    x = np.cross(z, ref)
    x /= float(np.linalg.norm(x))
    y = np.cross(z, x)
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    dirs = np.cos(angles)[:, None] * x + np.sin(angles)[:, None] * y
    r0 = p0[None, :] + dirs * radius
    r1 = p1[None, :] + dirs * radius
    out = np.empty((sides * 6, 7), dtype=np.float32)
    col = np.array(color, dtype=np.float32)
    for i in range(sides):
        j = (i + 1) % sides
        k = i * 6
        out[k + 0, :3] = r0[i]
        out[k + 1, :3] = r0[j]
        out[k + 2, :3] = r1[j]
        out[k + 3, :3] = r0[i]
        out[k + 4, :3] = r1[j]
        out[k + 5, :3] = r1[i]
        out[k : k + 6, 3:] = col
    return out


def _build_ring_tube_tris(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    major_r: float,
    minor_r: float,
    color: tuple[float, float, float, float],
    segs: int = 56,
) -> NDArray[np.float32]:
    """Build a crisp 3D 4-sided tube ring in the `(u, v)` plane (zero glLineWidth dependency)."""
    n = np.cross(u, v)
    ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
    ca, sa = np.cos(ang), np.sin(ang)
    radial = ca[:, None] * u[None, :] + sa[:, None] * v[None, :]
    centers = radial * major_r
    # 4-corner diamond cross-section (inward, outward, +normal, -normal)
    offsets = (
        radial * minor_r,
        np.broadcast_to(n * minor_r, radial.shape),
        -radial * minor_r,
        np.broadcast_to(-n * minor_r, radial.shape),
    )
    rings = [centers + off for off in offsets]
    out = np.empty((segs * 4 * 6, 7), dtype=np.float32)
    col = np.array(color, dtype=np.float32)
    k = 0
    for i in range(segs):
        j = (i + 1) % segs
        for c in range(4):
            c2 = (c + 1) % 4
            p00 = rings[c][i]
            p01 = rings[c2][i]
            p11 = rings[c2][j]
            p10 = rings[c][j]
            out[k + 0, :3] = p00
            out[k + 1, :3] = p01
            out[k + 2, :3] = p11
            out[k + 3, :3] = p00
            out[k + 4, :3] = p11
            out[k + 5, :3] = p10
            out[k : k + 6, 3:] = col
            k += 6
    return out


def _build_cone_tris(
    base: NDArray[np.float64],
    tip: NDArray[np.float64],
    radius: float,
    color: tuple[float, float, float, float],
    sides: int = 12,
) -> NDArray[np.float32]:
    axis = tip - base
    length = float(np.linalg.norm(axis))
    if length < 1e-6:
        return np.zeros((0, 7), dtype=np.float32)
    z = axis / length
    ref = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
    x = np.cross(z, ref)
    x /= float(np.linalg.norm(x))
    y = np.cross(z, x)
    angles = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    ring = base[None, :] + (np.cos(angles)[:, None] * x + np.sin(angles)[:, None] * y) * radius
    out = np.empty((sides * 3, 7), dtype=np.float32)
    col = np.array(color, dtype=np.float32)
    for i in range(sides):
        j = (i + 1) % sides
        k = i * 3
        out[k, :3] = ring[i]
        out[k + 1, :3] = ring[j]
        out[k + 2, :3] = tip
        out[k : k + 3, 3:] = col
    return out


_CUBE_TRIS = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ],
    dtype=np.float64,
)[
    [
        0, 2, 1, 0, 3, 2, 4, 5, 6, 4, 6, 7, 0, 1, 5, 0, 5, 4,
        2, 3, 7, 2, 7, 6, 0, 4, 7, 0, 7, 3, 1, 2, 6, 1, 6, 5,
    ]
]


def _build_cube_tris(
    centers: NDArray[np.float64], half_sizes: NDArray[np.float64] | float, colors: Any
) -> NDArray[np.float32]:
    """Кубики `[x, y, z, r, g, b, a]`, по 36 вершин: один (3,) или сразу много (N, 3)."""
    c = np.asarray(centers, dtype=np.float64).reshape(-1, 1, 3)
    out = np.empty((len(c), 36, 7), dtype=np.float32)
    out[:, :, :3] = c + np.asarray(half_sizes, dtype=np.float64).reshape(-1, 1, 1) * _CUBE_TRIS
    out[:, :, 3:] = np.asarray(colors, dtype=np.float32).reshape(-1, 1, 4)
    return out.reshape(-1, 7)


def _build_quad_tris(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    p2: NDArray[np.float64],
    p3: NDArray[np.float64],
    color: tuple[float, float, float, float],
) -> NDArray[np.float32]:
    out = np.empty((6, 7), dtype=np.float32)
    col = np.array(color, dtype=np.float32)
    for k, pt in enumerate((p0, p1, p2, p0, p2, p3)):
        out[k, :3] = pt
        out[k, 3:] = col
    return out


class GizmoRenderer:
    """Dynamic OpenGL 3.3 Core renderer for `GizmoController`."""

    def __init__(self) -> None:
        self._vao: int = 0
        self._vbo: int = 0

    def _ensure_gl(self) -> bool:
        if gl is None:
            return False
        if not self._vao:
            self._vao = int(gl.glGenVertexArrays(1))
            self._vbo = int(gl.glGenBuffers(1))
            gl.glBindVertexArray(self._vao)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo)
            stride = 7 * 4
            gl.glEnableVertexAttribArray(0)
            gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(0))
            gl.glEnableVertexAttribArray(1)
            gl.glVertexAttribPointer(1, 4, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(12))
            gl.glBindVertexArray(0)
            gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        return True

    def _draw_batch(
        self,
        data: NDArray[np.float32],
        prim_mode: int,
    ) -> None:
        if len(data) == 0:
            return
        arr = np.ascontiguousarray(data, dtype=np.float32)
        gl.glBindVertexArray(self._vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self._vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, arr.nbytes, arr, gl.GL_DYNAMIC_DRAW)
        gl.glDrawArrays(prim_mode, 0, len(arr))
        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

    def _handle_color(
        self,
        handle_name: str,
        base: tuple[float, float, float, float],
        ctrl: GizmoController,
    ) -> tuple[float, float, float, float]:
        if ctrl.active_handle == handle_name:
            return COL_ACTIVE
        if ctrl.hovered_handle == handle_name:
            return COL_HOVER
        return base

    def render(
        self,
        ctrl: GizmoController,
        camera: OrbitCamera,
        unlit_shader: ShaderProgram,
        view_mat: NDArray[np.float32],
        proj_mat: NDArray[np.float32],
    ) -> None:
        """Render active gizmo on top of the scene (clears depth buffer first)."""
        if ctrl.mode == GizmoMode.NONE or gl is None:
            return
        if ctrl.mode != GizmoMode.SUPPORT_EDIT and not ctrl.visible:
            return
        if not self._ensure_gl():
            return

        # Render gizmos cleanly on top of everything
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)

        unlit_shader.use()
        unlit_shader.set_mat4("u_view", view_mat)
        unlit_shader.set_mat4("u_proj", proj_mat)
        unlit_shader.set_vec4("u_tint", 1.0, 1.0, 1.0, 1.0)
        unlit_shader.set_int("u_use_vertex_color", 1)
        unlit_shader.set_int("u_point_circle", 0)
        unlit_shader.set_int("u_clip_enabled", 0)
        unlit_shader.set_float("u_point_size", 1.0)

        if ctrl.mode == GizmoMode.SUPPORT_EDIT:
            ident = np.eye(4, dtype=np.float32)
            unlit_shader.set_mat4("u_model", ident)
            if ctrl.support_handles:
                cubes = _build_cube_tris(ctrl.handle_centers, ctrl.handle_half_sizes(camera), ctrl.handle_colors())
                self._draw_batch(cubes, gl.GL_TRIANGLES)
            return

        s = ctrl.world_scale(camera)
        model = np.eye(4, dtype=np.float32)
        model[0, 0] = s
        model[1, 1] = s
        model[2, 2] = s
        model[:3, 3] = ctrl.origin.astype(np.float32)
        unlit_shader.set_mat4("u_model", model)

        tris: list[NDArray[np.float32]] = []

        if ctrl.mode == GizmoMode.MOVE:
            origin0 = np.zeros(3, dtype=np.float64)
            axes = (("move_x", AXIS_VECS["x"], COL_X), ("move_y", AXIS_VECS["y"], COL_Y), ("move_z", AXIS_VECS["z"], COL_Z))
            for name, vec, base_col in axes:
                col = self._handle_color(name, base_col, ctrl)
                tris.append(_build_cylinder_tris(origin0, vec * 0.82, 0.024, col, sides=10))
                tris.append(_build_cone_tris(vec * 0.80, vec * 1.05, 0.072, col))

            planes = (
                ("move_xy", AXIS_VECS["x"], AXIS_VECS["y"], (COL_Z[0], COL_Z[1], COL_Z[2], 0.35)),
                ("move_xz", AXIS_VECS["x"], AXIS_VECS["z"], (COL_Y[0], COL_Y[1], COL_Y[2], 0.35)),
                ("move_yz", AXIS_VECS["y"], AXIS_VECS["z"], (COL_X[0], COL_X[1], COL_X[2], 0.35)),
            )
            for name, u, v, base_col in planes:
                col = self._handle_color(name, base_col, ctrl)
                if ctrl.hovered_handle == name or ctrl.active_handle == name:
                    col = (col[0], col[1], col[2], 0.65)
                p0 = u * 0.26 + v * 0.26
                p1 = u * 0.50 + v * 0.26
                p2 = u * 0.50 + v * 0.50
                p3 = u * 0.26 + v * 0.50
                tris.append(_build_quad_tris(p0, p1, p2, p3, col))

        elif ctrl.mode == GizmoMode.ROTATE:
            rings = (
                ("rot_x", AXIS_VECS["y"], AXIS_VECS["z"], COL_X),
                ("rot_y", AXIS_VECS["z"], AXIS_VECS["x"], COL_Y),
                ("rot_z", AXIS_VECS["x"], AXIS_VECS["y"], COL_Z),
            )
            for name, u, v, base_col in rings:
                col = self._handle_color(name, base_col, ctrl)
                thick = 0.028 if (ctrl.hovered_handle == name or ctrl.active_handle == name) else 0.020
                tris.append(_build_ring_tube_tris(u, v, 0.92, thick, col, segs=56))

        elif ctrl.mode == GizmoMode.SCALE:
            origin0 = np.zeros(3, dtype=np.float64)
            axes = (("scale_x", AXIS_VECS["x"], COL_X), ("scale_y", AXIS_VECS["y"], COL_Y), ("scale_z", AXIS_VECS["z"], COL_Z))
            for name, vec, base_col in axes:
                col = self._handle_color(name, base_col, ctrl)
                tris.append(_build_cylinder_tris(origin0, vec * 0.88, 0.024, col, sides=10))
                tris.append(_build_cube_tris(vec * 0.92, 0.072, col))
            ucol = self._handle_color("scale_uniform", COL_UNIFORM, ctrl)
            tris.append(_build_cube_tris(origin0, 0.105, ucol))

        if tris:
            self._draw_batch(np.concatenate(tris, axis=0), gl.GL_TRIANGLES)

    def dispose(self) -> None:
        if gl is None:
            return
        if self._vao:
            try:
                gl.glDeleteVertexArrays(1, np.array([self._vao], dtype=np.uint32))
            except Exception:
                pass
            self._vao = 0
        if self._vbo:
            try:
                gl.glDeleteBuffers(1, np.array([self._vbo], dtype=np.uint32))
            except Exception:
                pass
            self._vbo = 0
