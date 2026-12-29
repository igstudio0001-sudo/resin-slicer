"""Orbit camera with Perspective/Orthographic projection, cursor-pivot orbit, and ray casting.

Coordinate system: Right-handed Z-up.
Build plate lies on Z = 0, centered at (0, 0, 0) in XY, extending upward in +Z.
Matrices are returned in row-major mathematical layout (`v_out = M @ v_in`, translation in
column 3) and uploaded to OpenGL with `transpose=GL_TRUE`.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from .interface import CameraPreset

_EPS = 1e-6


def _normalize(v: NDArray[np.float64]) -> NDArray[np.float64]:
    n = float(np.linalg.norm(v))
    if n < _EPS:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return v / n


class OrbitCamera:
    """CAD-style Z-up orbit camera for the GPU resin slicer viewport."""

    MIN_DISTANCE: float = 5.0
    MAX_DISTANCE: float = 4000.0
    MIN_PITCH_DEG: float = -89.5
    MAX_PITCH_DEG: float = 89.5

    def __init__(
        self,
        target: tuple[float, float, float] = (0.0, 0.0, 20.0),
        distance: float = 260.0,
        yaw_deg: float = 35.0,
        pitch_deg: float = 30.0,
        fov_deg: float = 38.0,
        ortho: bool = False,
        viewport_size: tuple[int, int] = (1280, 720),
    ) -> None:
        self.target: NDArray[np.float64] = np.array(target, dtype=np.float64)
        self.distance: float = float(np.clip(distance, self.MIN_DISTANCE, self.MAX_DISTANCE))
        self.yaw_deg: float = float(yaw_deg)
        self.pitch_deg: float = float(np.clip(pitch_deg, self.MIN_PITCH_DEG, self.MAX_PITCH_DEG))
        self.fov_deg: float = float(fov_deg)
        self.ortho: bool = bool(ortho)
        self.viewport_size: tuple[int, int] = (max(1, int(viewport_size[0])), max(1, int(viewport_size[1])))
        self.ortho_half_height: float = self._distance_to_ortho_half_height(self.distance)

        # Active cursor-surface orbit pivot indicator (green dot/ring while RMB orbiting)
        self.pivot_world: NDArray[np.float64] | None = None
        self.pivot_visible: bool = False

    # ------------------------------------------------------------------
    # Geometry & Orientation Helpers
    # ------------------------------------------------------------------

    def _distance_to_ortho_half_height(self, dist: float) -> float:
        return max(1.0, dist * math.tan(math.radians(self.fov_deg) * 0.5))

    def set_viewport_size(self, width: int, height: int) -> None:
        self.viewport_size = (max(1, int(width)), max(1, int(height)))

    @property
    def aspect(self) -> float:
        w, h = self.viewport_size
        return float(w) / float(max(1, h))

    def set_ortho(self, ortho: bool) -> None:
        """Toggle between orthographic and perspective while preserving apparent scale."""
        ortho_b = bool(ortho)
        if ortho_b == self.ortho:
            return
        if ortho_b:
            self.ortho_half_height = self._distance_to_ortho_half_height(self.distance)
        else:
            half_tan = max(_EPS, math.tan(math.radians(self.fov_deg) * 0.5))
            self.distance = float(
                np.clip(self.ortho_half_height / half_tan, self.MIN_DISTANCE, self.MAX_DISTANCE)
            )
        self.ortho = ortho_b

    @staticmethod
    def _basis_for_angles(yaw_deg: float, pitch_deg: float) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return orthonormal `(right, up, forward)` vectors for given `(yaw, pitch)`.

        At yaw=0, pitch=0 (FRONT view):
            back    = (0, -1, 0)  (eye is on -Y looking toward +Y)
            forward = (0, +1, 0)
            right   = (+1, 0, 0)
            up      = (0, 0, +1)
        """
        yr = math.radians(yaw_deg)
        pr = math.radians(pitch_deg)
        cy, sy = math.cos(yr), math.sin(yr)
        cp, sp = math.cos(pr), math.sin(pr)

        # Unit vector from target toward eye ("back" / +Z in camera space)
        back = np.array([cp * sy, -cp * cy, sp], dtype=np.float64)
        forward = -back
        # Right vector lies in XY plane perpendicular to back (smooth even near +/-89.5 deg)
        right = np.array([cy, sy, 0.0], dtype=np.float64)
        up = _normalize(np.cross(back, right))
        return right, up, forward

    def basis(self) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
        """Return `(right, up, forward)` unit vectors in world space."""
        return self._basis_for_angles(self.yaw_deg, self.pitch_deg)

    def eye(self) -> NDArray[np.float64]:
        """World-space camera eye position."""
        _, _, forward = self.basis()
        return self.target - forward * self.distance

    def is_under_bed(self) -> bool:
        """True when camera eye is below the Z=0 build plate."""
        return bool(self.eye()[2] < -0.05)

    def bed_fade_alpha(self) -> float:
        """Opacity multiplier [0.15, 1.0] that smoothly fades the build plate when viewed from below."""
        ez = float(self.eye()[2])
        if ez >= 2.0:
            return 1.0
        if ez <= -2.0:
            return 0.15
        t = (ez + 2.0) / 4.0
        return float(0.15 + 0.85 * t)

    def clip_planes(self) -> tuple[float, float]:
        """Dynamic `(near, far)` clip planes scaled to camera distance to avoid Z-fighting."""
        if self.ortho:
            span = max(1200.0, self.distance * 8.0, self.ortho_half_height * 12.0)
            return (-span, span)
        near = max(0.5, min(25.0, self.distance * 0.0025))
        far = max(2500.0, self.distance * 20.0)
        return (near, far)

    # ------------------------------------------------------------------
    # Matrices (Row-Major 4x4 float32)
    # ------------------------------------------------------------------

    def view_matrix(self) -> NDArray[np.float32]:
        """World-to-camera 4x4 view matrix."""
        right, up, forward = self.basis()
        eye = self.target - forward * self.distance
        back = -forward

        m = np.eye(4, dtype=np.float64)
        m[0, :3] = right
        m[1, :3] = up
        m[2, :3] = back
        m[0, 3] = -float(np.dot(right, eye))
        m[1, 3] = -float(np.dot(up, eye))
        m[2, 3] = -float(np.dot(back, eye))
        return m.astype(np.float32)

    def projection_matrix(self) -> NDArray[np.float32]:
        """Camera-to-clip 4x4 OpenGL projection matrix (NDC z in [-1, 1])."""
        near, far = self.clip_planes()
        aspect = self.aspect
        p = np.zeros((4, 4), dtype=np.float64)

        if self.ortho:
            hh = max(1.0, self.ortho_half_height)
            hw = hh * aspect
            p[0, 0] = 1.0 / hw
            p[1, 1] = 1.0 / hh
            p[2, 2] = -2.0 / (far - near)
            p[2, 3] = -(far + near) / (far - near)
            p[3, 3] = 1.0
        else:
            f = 1.0 / math.tan(math.radians(self.fov_deg) * 0.5)
            p[0, 0] = f / aspect
            p[1, 1] = f
            p[2, 2] = -(far + near) / (far - near)
            p[2, 3] = -(2.0 * far * near) / (far - near)
            p[3, 2] = -1.0

        return p.astype(np.float32)

    def view_projection_matrix(self) -> NDArray[np.float32]:
        """Combined `projection @ view` 4x4 matrix."""
        return (self.projection_matrix().astype(np.float64) @ self.view_matrix().astype(np.float64)).astype(np.float32)

    # ------------------------------------------------------------------
    # Interactive Navigation
    # ------------------------------------------------------------------

    def orbit(
        self,
        dx_px: float,
        dy_px: float,
        pivot: NDArray[np.float64] | Iterable[float] | None = None,
        sensitivity: float = 0.35,
    ) -> None:
        """Orbit camera by screen-space deltas, optionally keeping `pivot` fixed on screen."""
        old_yaw = self.yaw_deg
        old_pitch = self.pitch_deg

        new_yaw = (old_yaw - float(dx_px) * sensitivity) % 360.0
        new_pitch = float(np.clip(old_pitch + float(dy_px) * sensitivity, self.MIN_PITCH_DEG, self.MAX_PITCH_DEG))

        if pivot is not None:
            piv = np.asarray(pivot, dtype=np.float64).reshape(3)
            r0, u0, f0 = self._basis_for_angles(old_yaw, old_pitch)
            r1, u1, f1 = self._basis_for_angles(new_yaw, new_pitch)
            # Column basis matrices [right, up, back]
            q0 = np.column_stack((r0, u0, -f0))
            q1 = np.column_stack((r1, u1, -f1))
            r_delta = q1 @ q0.T
            self.target = piv + r_delta @ (self.target - piv)
            self.pivot_world = piv.copy()
            self.pivot_visible = True

        self.yaw_deg = new_yaw
        self.pitch_deg = new_pitch

    def clear_pivot(self) -> None:
        self.pivot_visible = False

    def world_units_per_pixel(self, point_xyz: NDArray[np.float64] | Iterable[float] | None = None) -> float:
        """World-space mm per logical viewport pixel at `point_xyz` (or at `self.target`)."""
        _, h = self.viewport_size
        h_f = float(max(1, h))
        if self.ortho:
            return (2.0 * max(1.0, self.ortho_half_height)) / h_f

        if point_xyz is None:
            return (2.0 * self.distance * math.tan(math.radians(self.fov_deg) * 0.5)) / h_f
        return float(self.units_per_pixel_at(np.asarray(point_xyz, dtype=np.float64).reshape(1, 3))[0])

    def units_per_pixel_at(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """`world_units_per_pixel` сразу для многих точек (N, 3)."""
        if self.ortho:
            return np.full(len(points), self.world_units_per_pixel())
        depth = np.maximum(1.0, (points - self.eye()) @ self.basis()[2])
        return 2.0 * depth * math.tan(math.radians(self.fov_deg) * 0.5) / float(max(1, self.viewport_size[1]))

    def pan(
        self,
        dx_px: float,
        dy_px: float,
        anchor_depth: float | None = None,
    ) -> None:
        """Pan camera parallel to the image plane anchored at `anchor_depth`."""
        right, up, _ = self.basis()
        _, h = self.viewport_size
        h_f = float(max(1, h))

        if self.ortho:
            wpp = (2.0 * max(1.0, self.ortho_half_height)) / h_f
        else:
            depth = float(anchor_depth) if (anchor_depth is not None and anchor_depth > 1.0) else self.distance
            wpp = (2.0 * depth * math.tan(math.radians(self.fov_deg) * 0.5)) / h_f

        self.target = self.target + (-float(dx_px) * right + float(dy_px) * up) * wpp

    def zoom(
        self,
        wheel_steps: float,
        cursor_xy: tuple[float, float] | None = None,
        hit_world: NDArray[np.float64] | Iterable[float] | None = None,
    ) -> None:
        """Zoom toward cursor hit point (or cursor ray intersection on target plane)."""
        if abs(wheel_steps) < _EPS:
            return

        factor = 0.88 ** float(wheel_steps)

        # Determine 3D anchor point under cursor before zoom
        anchor: NDArray[np.float64] | None = None
        if hit_world is not None:
            anchor = np.asarray(hit_world, dtype=np.float64).reshape(3)
        elif cursor_xy is not None:
            ray_o, ray_d = self.screen_to_ray(cursor_xy[0], cursor_xy[1])
            _, _, forward = self.basis()
            denom = float(np.dot(ray_d, forward))
            if abs(denom) > _EPS:
                t = float(np.dot(self.target - ray_o, forward)) / denom
                if t > 0.0:
                    anchor = ray_o + ray_d * t

        old_dist = self.distance
        new_dist = float(np.clip(old_dist * factor, self.MIN_DISTANCE, self.MAX_DISTANCE))
        actual_scale = new_dist / max(_EPS, old_dist)

        if self.ortho:
            old_hh = self.ortho_half_height
            min_hh = self._distance_to_ortho_half_height(self.MIN_DISTANCE)
            max_hh = self._distance_to_ortho_half_height(self.MAX_DISTANCE)
            new_hh = float(np.clip(old_hh * factor, min_hh, max_hh))
            actual_scale = new_hh / max(_EPS, old_hh)
            self.ortho_half_height = new_hh
            self.distance = new_dist
        else:
            self.distance = new_dist
            self.ortho_half_height = self._distance_to_ortho_half_height(new_dist)

        # Shift target toward/away from anchor so the point under cursor stays put
        if anchor is not None and cursor_xy is not None:
            if self.ortho:
                # Project anchor shift into screen plane
                right, up, _ = self.basis()
                rel = anchor - self.target
                in_plane = float(np.dot(rel, right)) * right + float(np.dot(rel, up)) * up
                self.target = self.target + in_plane * (1.0 - actual_scale)
            else:
                self.target = anchor + (self.target - anchor) * actual_scale

    def set_preset(self, preset: CameraPreset) -> None:
        """Snap camera orientation to a standard orthographic/isometric view preset."""
        presets: dict[CameraPreset, tuple[float, float]] = {
            CameraPreset.ISO: (35.0, 30.0),
            CameraPreset.TOP: (0.0, 89.5),
            CameraPreset.BOTTOM: (0.0, -89.5),
            CameraPreset.FRONT: (0.0, 0.0),
            CameraPreset.BACK: (180.0, 0.0),
            CameraPreset.LEFT: (-90.0, 0.0),
            CameraPreset.RIGHT: (90.0, 0.0),
        }
        yaw, pitch = presets.get(preset, (35.0, 30.0))
        self.yaw_deg = yaw
        self.pitch_deg = pitch
        self.pivot_visible = False

    def fit_bounds(
        self,
        bounds_min: NDArray[np.float64] | Iterable[float],
        bounds_max: NDArray[np.float64] | Iterable[float],
        margin: float = 1.25,
    ) -> None:
        """Frame an axis-aligned bounding box cleanly inside the current viewport."""
        lo = np.asarray(bounds_min, dtype=np.float64).reshape(3)
        hi = np.asarray(bounds_max, dtype=np.float64).reshape(3)
        center = 0.5 * (lo + hi)
        extents = np.maximum(hi - lo, 1.0)
        radius = 0.5 * float(np.linalg.norm(extents))

        self.target = center
        half_fov_v = math.radians(self.fov_deg) * 0.5
        half_fov_h = math.atan(math.tan(half_fov_v) * self.aspect)
        limiting_half_fov = max(0.05, min(half_fov_v, half_fov_h))

        dist = (radius * float(margin)) / math.sin(limiting_half_fov)
        self.distance = float(np.clip(dist, self.MIN_DISTANCE, self.MAX_DISTANCE))

        # For ortho, also compute tight projected half-extents along camera right/up
        right, up, _ = self.basis()
        corners = np.array(
            [[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
            dtype=np.float64,
        ) - center
        half_w = float(np.max(np.abs(corners @ right))) * float(margin)
        half_h = float(np.max(np.abs(corners @ up))) * float(margin)
        needed_hh = max(half_h, half_w / max(0.1, self.aspect), 5.0)
        self.ortho_half_height = needed_hh if self.ortho else self._distance_to_ortho_half_height(self.distance)

    # ------------------------------------------------------------------
    # Projection & Ray Generation
    # ------------------------------------------------------------------

    def screen_to_ray(self, screen_x: float, screen_y: float) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Generate a world-space ray `(origin, unit_direction)` from viewport pixel coords.

        Screen origin `(0, 0)` is top-left, `(width, height)` is bottom-right.
        """
        w, h = self.viewport_size
        ndc_x = (2.0 * float(screen_x) / float(max(1, w))) - 1.0
        ndc_y = 1.0 - (2.0 * float(screen_y) / float(max(1, h)))

        right, up, forward = self.basis()

        if self.ortho:
            hh = max(1.0, self.ortho_half_height)
            hw = hh * self.aspect
            eye = self.eye()
            origin = eye + right * (ndc_x * hw) + up * (ndc_y * hh)
            return origin, forward.copy()

        tan_half_y = math.tan(math.radians(self.fov_deg) * 0.5)
        tan_half_x = tan_half_y * self.aspect
        direction = _normalize(forward + right * (ndc_x * tan_half_x) + up * (ndc_y * tan_half_y))
        return self.eye(), direction

    def world_to_screen(self, point_xyz: NDArray[np.float64] | Iterable[float]) -> tuple[float, float, float]:
        """Project a 3D world point to `(screen_x, screen_y, ndc_z)`.

        `ndc_z` is in `[-1, 1]` when inside the clip frustum (`> 1` or `< -1` if clipped).
        """
        sx, sy, z = self.points_to_screen(np.asarray(point_xyz, dtype=np.float64).reshape(1, 3))[0]
        return (float(sx), float(sy), float(z))

    def points_to_screen(self, points: NDArray[np.float64]) -> NDArray[np.float64]:
        """`world_to_screen` сразу для многих точек (N, 3)."""
        clip = np.c_[points, np.ones(len(points))] @ self.view_projection_matrix().astype(np.float64).T
        w, h = self.viewport_size
        flat = np.abs(clip[:, 3]) < _EPS
        ndc = clip[:, :3] / np.where(flat, 1.0, clip[:, 3])[:, None]
        out = np.c_[(ndc[:, 0] + 1.0) * 0.5 * float(w), (1.0 - ndc[:, 1]) * 0.5 * float(h), ndc[:, 2]]
        out[flat] = (0.0, 0.0, 2.0)
        return out

    def ray_plane_z(self, screen_x: float, screen_y: float, z: float = 0.0) -> NDArray[np.float64] | None:
        """Intersect screen ray with horizontal plane `Z = z` (returns None if parallel/behind)."""
        ray_o, ray_d = self.screen_to_ray(screen_x, screen_y)
        if abs(float(ray_d[2])) < _EPS:
            return None
        t = (float(z) - float(ray_o[2])) / float(ray_d[2])
        if not self.ortho and t < 0.0:
            return None
        return ray_o + ray_d * t
