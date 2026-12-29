"""Hollowing with an exact wall, and parametric drain holes with retain plugs.

How a cavity is made:
1. The model is voxelized with the slicer's own scanline rasterizer. Every voxel centre gets its distance to
   the surface: a quick one, measured between voxel centres, everywhere, and the exact one, to the nearest
   triangle, next to the boundary of the cavity.
2. The boundary, that is the surface at the distance `wall_mm`, becomes a closed triangle mesh. The wall is
   thus as thick as asked in every direction and at any voxel pitch: the pitch only decides how sharp the
   corners of the cavity are and how small a cavity can be.
3. Slicing cuts that mesh the same way as the model itself; baking adds it to the untouched model surface, so
   a baked model prints exactly like the one with the setting.

Modes: `inner`, `outer`, `bottom_through`, and `keep_main_cavity`. Memory is capped (256 MB by default, the
target machine has 7.8 GB): the voxel pitch grows until the grid fits.

Drain holes (`circle`, `hexagon`, `square`) are subtracted from the layers in 2D; there is also a watertight 3D
cutter and a printable retain plug for them.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import cv2
import numpy as np
import trimesh
from scipy.ndimage import label, map_coordinates
from scipy.spatial import cKDTree

from slicer.engine.contracts import HoleSpec, InfillSpec
from slicer.engine.infill import apply_infill_to_cavity_slice, infill_slice_mask, lattice_of
from slicer.engine.iso_surface import closed_surface
from slicer.engine.solid_ops import NotSolidError, TooDenseError, carve
from slicer.model.contracts import CancelFlag, ProgressCallback

if TYPE_CHECKING:
    from slicer.algorithms.core import _Prepared

_BYTES_PER_VOXEL = 16  # at the peak: distances and their working copies (12), occupancy and masks (4)
_DIAGONAL = math.sqrt(3.0)  # of a voxel, in pitches
_CLOSED_GAP = 0.05  # mm: a gap between two faces narrower than this grows together in print
_BAKE_TOL = 0.02  # mm: how far the cavity surface may move when its flat places are thinned out
_PROBE_GAP = 2.5 * _BAKE_TOL  # mm: points this far from a surface stay on the same side of it after thinning
_MAX_SAMPLES = 3_000_000  # points on the model surface


class HollowBakeError(ValueError):
    """The cavity cannot be cut out of this model without damaging it. `reason`: "not_solid" or "too_dense"."""

    def __init__(self, reason: Literal["not_solid", "too_dense"], details: str = "") -> None:
        super().__init__(f"{reason}: {details}" if details else reason)
        self.reason = reason


def _auto_voxel_pitch(
    extents_mm: np.ndarray,
    requested_v: float,
    pad: int,
    max_memory_mb: int,
) -> float:
    """Scale voxel pitch up if needed so that the voxel grid fits within `max_memory_mb`."""
    v = max(0.05, float(requested_v))
    max_voxels = max(100_000, int((max_memory_mb * 1024 * 1024) // _BYTES_PER_VOXEL))
    ex, ey, ez = float(extents_mm[0]), float(extents_mm[1]), float(extents_mm[2])
    while True:
        nx = max(1, int(math.ceil(ex / v))) + 2 * pad
        ny = max(1, int(math.ceil(ey / v))) + 2 * pad
        nz = max(1, int(math.ceil(ez / v))) + 2 * pad
        if nx * ny * nz <= max_voxels or v >= 5.0:
            return v
        v *= 1.18


def voxelize_mesh_scanline(
    verts: np.ndarray,
    faces: np.ndarray,
    voxel_mm: float = 0.25,
    pad: int = 2,
    max_memory_mb: int = 256,
    consistent_winding: bool | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
) -> tuple[np.ndarray, float, float, float, float]:
    """Voxelize mesh into `(occ_zyx_u8, x0, y_top, z0, v)` using exact scanline slicing."""
    from slicer.algorithms.core import _Prepared, rasterize_layer

    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if len(F) == 0:
        return np.zeros((1, 1, 1), dtype=np.uint8), 0.0, 0.0, 0.0, float(voxel_mm)

    prep = _Prepared(V, F, nonzero=consistent_winding)
    lo = V.min(axis=0)
    hi = V.max(axis=0)
    ext = np.maximum(hi - lo, 1e-3)
    v = _auto_voxel_pitch(ext, voxel_mm, pad, max_memory_mb)

    nx = max(1, int(math.ceil(ext[0] / v))) + 2 * pad
    ny = max(1, int(math.ceil(ext[1] / v))) + 2 * pad
    nz = max(1, int(math.ceil(ext[2] / v))) + 2 * pad

    x0 = float(lo[0]) - pad * v
    y_top = float(hi[1]) + pad * v
    z0 = float(lo[2]) - pad * v

    occ = np.zeros((nz, ny, nx), dtype=np.uint8)
    for k in range(nz):
        if cancel_flag is not None and cancel_flag.is_set():
            raise RuntimeError("Voxelization cancelled")
        z = z0 + (k + 0.5) * v
        if z < lo[2] or z > hi[2]:
            continue
        seg = prep.section(z)
        if len(seg):
            sp = np.empty_like(seg)
            sp[..., 0] = (seg[..., 0] - x0) / v
            sp[..., 1] = (y_top - seg[..., 1]) / v
            occ[k] = (rasterize_layer([(sp, prep.nonzero)], nx, ny, 1) > 0).astype(np.uint8)
        if progress_cb is not None and (k % 16 == 0 or k == nz - 1):
            progress_cb(0.6 * (k + 1) / nz, "Voxelizing mesh")
    return occ, x0, y_top, z0, v


@dataclass
class SDFHollowGrid:
    """Finished hollowing: the void and, in "outer" mode, the new outer shell — as closed surfaces."""

    verts: np.ndarray  # the model, world mm
    faces: np.ndarray
    nonzero: bool  # what counts as solid in the model: True - nonzero winding, False - even-odd
    void: tuple[np.ndarray, np.ndarray]  # surface of the void; in "outer" mode it is the model itself
    shell: tuple[np.ndarray, np.ndarray] | None  # "outer" mode: surface `wall_mm` away from the model
    mode: Literal["inner", "outer", "bottom_through"]
    wall_mm: float
    v: float  # voxel pitch actually used
    volume_mm3: float
    probes: np.ndarray  # (n, 3) points inside the void
    crossed: bool  # the model has parts stuck into each other, and their faces run through the void
    _void_cut: _Prepared = field(init=False, repr=False)
    _shell_cut: _Prepared | None = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from slicer.algorithms.core import _Prepared

        self._void_cut = _Prepared(*self.void, nonzero=self.nonzero if self.mode == "outer" else True)
        self._shell_cut = _Prepared(*self.shell, nonzero=True) if self.shell is not None else None

    @property
    def memory_bytes(self) -> int:
        cuts = [c for c in (self._void_cut, self._shell_cut) if c is not None]
        surfaces = [*self.void, *(self.shell or ())]
        return int(sum(a.nbytes for a in surfaces) + sum(c.tris.nbytes + c.zmin.nbytes + c.zmax.nbytes for c in cuts))

    def slice_cavity_mask(
        self,
        z_mm: float,
        cw: int,
        ch: int,
        crop_origin_mm: tuple[float, float],
        px: float,
        py: float,
        infill: InfillSpec | None = None,
        aa: int = 1,
    ) -> np.ndarray | None:
        """Void at the height `z_mm`: `(ch, cw)` uint8, 255 - empty, smoothed at the edge like any contour.

        If `infill` is given, its walls are taken out of the void, so they stay solid in the layer.
        """
        void = _section_mask(self._void_cut, z_mm, cw, ch, crop_origin_mm, px, py, aa)
        if void is not None and infill is not None:
            void = apply_infill_to_cavity_slice(void, infill, z_mm, crop_origin_mm, px, py)
        return void

    def slice_outer_mask(
        self,
        z_mm: float,
        cw: int,
        ch: int,
        crop_origin_mm: tuple[float, float],
        px: float,
        py: float,
        aa: int = 1,
    ) -> np.ndarray | None:
        """Everything within the new outer shell at the height `z_mm` ("outer" mode only)."""
        if self._shell_cut is None:
            return None
        return _section_mask(self._shell_cut, z_mm, cw, ch, crop_origin_mm, px, py, aa)

    def cavity_volume_ml(self) -> float:
        return self.volume_mm3 / 1000.0

    def bake_hollow_mesh(self, infill: InfillSpec | None = None, cancel_flag: CancelFlag | None = None) -> trimesh.Trimesh:
        """The hollow model as a mesh that prints like the sliced one.

        The surface of the model stays as it is, triangle by triangle: the void is added inside as one more
        shell. Only where the void has to cut the surface (`bottom_through`, parts stuck into each other) are
        the triangles in its way trimmed. Raises `HollowBakeError` if the model is too broken for that.
        """
        lattice = lattice_of(infill)
        model = self.faces
        turns = {1}
        if self.nonzero:
            turns = set(_winding_at(self.verts, self.faces, self.probes).tolist())
            if max(turns) < 0:  # an inside-out model prints the same, but the void must be cut out of a proper one
                model = self.faces[:, ::-1]
                turns = {-t for t in turns}
        outer = self.mode == "outer"
        cut = self.crossed or turns != {1} or self.mode == "bottom_through" or (outer and lattice is not None)
        options = {"lattice": lattice, "cancel_flag": cancel_flag}
        try:
            if outer and cut:
                made = carve((self.verts, model), self.shell, body_tol=_BAKE_TOL, unite_void=self.crossed, **options)
            elif outer:
                made = _join(carve(self.shell, void_tol=_BAKE_TOL, cancel_flag=cancel_flag), (self.verts, model[:, ::-1]))
            elif cut:
                made = carve(self.void, (self.verts, model), void_tol=_BAKE_TOL, **options)
            else:
                v, f = carve(self.void, void_tol=_BAKE_TOL, **options)
                made = _join((self.verts, model), (v, f[:, ::-1]))
        except TooDenseError as exc:
            raise HollowBakeError("too_dense", str(exc)) from None
        except NotSolidError as exc:
            raise HollowBakeError("not_solid", str(exc)) from None
        if cut and self._left_inside(made, infill):
            raise HollowBakeError("not_solid", "the void did not come out empty")
        return trimesh.Trimesh(*made, process=False)

    def _left_inside(self, made: tuple[np.ndarray, np.ndarray], infill: InfillSpec | None) -> bool:
        """Is there anything solid in the baked mesh where the void should be."""
        empty = np.ones(len(self.probes), bool)
        if infill is not None:
            for aside in _PROBE_GAP * np.vstack([np.eye(3), -np.eye(3)]):
                x, y, z = (self.probes + aside).T
                for level in np.unique(z):
                    at = z == level
                    empty[at] &= ~infill_slice_mask(infill, float(level), x[None, at], y[None, at])[0]
        return bool(_winding_at(*made, self.probes[empty]).any())


def _join(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.vstack([a[0], b[0]]), np.vstack([a[1], b[1] + len(a[0])])


def _section_mask(
    cut: _Prepared, z_mm: float, cw: int, ch: int, crop_origin_mm: tuple[float, float], px: float, py: float, aa: int
) -> np.ndarray | None:
    from slicer.algorithms.core import rasterize_layer

    seg = cut.section(z_mm)
    if not len(seg):
        return None
    at = np.empty_like(seg)
    at[..., 0] = (seg[..., 0] - crop_origin_mm[0]) / px
    at[..., 1] = (crop_origin_mm[1] - seg[..., 1]) / py
    return rasterize_layer([(at, cut.nonzero)], cw, ch, aa)


def _winding_at(verts: np.ndarray, faces: np.ndarray, points: np.ndarray) -> np.ndarray:
    """How many times the mesh goes round each point. Meant for points that share a few heights."""
    from slicer.algorithms.core import _Prepared

    cut = _Prepared(verts, faces, nonzero=True)
    turns = np.zeros(len(points), np.int64)
    for z in np.unique(points[:, 2]):
        at = np.nonzero(points[:, 2] == z)[0]
        seg = cut.section(z)
        if not len(seg):
            continue
        (xa, ya), (xb, yb) = seg[:, 0].T, seg[:, 1].T
        x, y = points[at, 0:1], points[at, 1:2]
        crossed = (ya <= y) != (yb <= y)
        with np.errstate(divide="ignore", invalid="ignore"):
            left = crossed & (xa + (y - ya) * ((xb - xa) / (yb - ya)) < x)
        turns[at] = (left * np.where(yb < ya, 1, -1)).sum(axis=1)  # solid is to the left of every segment
    return turns


# ---------------------------------------------------------------------------
# Distances to the surface
# ---------------------------------------------------------------------------


class _Grid:
    """Where the voxel centres are."""

    def __init__(self, x0: float, y_top: float, z0: float, v: float, shape: tuple[int, int, int]) -> None:
        self.x0, self.y_top, self.z0, self.v, self.shape = x0, y_top, z0, v, shape

    def centres(self, k: np.ndarray, j: np.ndarray, i: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [self.x0 + (i + 0.5) * self.v, self.y_top - (j + 0.5) * self.v, self.z0 + (k + 0.5) * self.v]
        )

    def place(self, points: np.ndarray) -> np.ndarray:
        """Fractional `(k, j, i)` of the points; whole numbers are voxel centres."""
        x, y, z = points.T
        return np.stack([(z - self.z0) / self.v, (self.y_top - y) / self.v, (x - self.x0) / self.v]) - 0.5

    def voxel(self, points: np.ndarray) -> tuple[np.ndarray, ...]:
        """Indices of the voxels the points are in."""
        near = np.rint(self.place(points)).astype(np.int64)
        return tuple(np.clip(a, 0, n - 1) for a, n in zip(near, self.shape))


def _rough_depth(solid: np.ndarray, v: float, reach_mm: float) -> np.ndarray:
    """Distance (mm) from every solid voxel centre to the nearest empty one; exact up to `reach_mm`."""
    flat = np.empty(solid.shape, np.float32)
    for k, layer in enumerate(solid):
        flat[k] = 1e6 if layer.all() else cv2.distanceTransform(layer, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    flat *= flat
    best = flat.copy()
    for up in range(1, min(len(solid), int(math.ceil(reach_mm / v)) + 1)):
        np.minimum(best[up:], flat[:-up] + np.float32(up * up), out=best[up:])
        np.minimum(best[:-up], flat[up:] + np.float32(up * up), out=best[:-up])
    np.sqrt(best, out=best)
    best *= np.float32(v)
    return best


def _surface_samples(tri: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Points all over the triangles, no more than about `step` apart: `(points, triangle numbers)`.

    They go in rows along the longest side, and the first row lies right at it: this way a long thin triangle,
    like those round the tip of a needle-shaped pit, is covered from end to end.
    """
    side = np.linalg.norm(np.roll(tri, -1, axis=1) - tri, axis=2)
    base = side.argmax(axis=1)
    row = np.arange(len(tri))
    a, b, c = tri[row, base], tri[row, (base + 1) % 3], tri[row, (base + 2) % 3]
    length = side[row, base]
    height = np.linalg.norm(np.cross(b - a, c - a), axis=1) / np.maximum(length, 1e-12)
    step = max(step, math.sqrt(0.5 * float((length * height).sum()) / _MAX_SAMPLES))

    def spread(count: np.ndarray, first: float) -> tuple[np.ndarray, np.ndarray]:
        owner = np.repeat(np.arange(len(count)), count)
        return owner, (np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count) + first) / count[owner]

    face, up = spread(np.maximum(1, np.ceil(height / step)).astype(np.int64), 0.001)
    line, along = spread(np.maximum(1, np.ceil(length[face] * (1.0 - up) / step)).astype(np.int64), 0.5)
    face, up, along = face[line], up[line][:, None], along[:, None]
    return (1.0 - up) * ((1.0 - along) * a[face] + along * b[face]) + up * c[face], face


def _next_to(state: int, points: np.ndarray, voxels: np.ndarray, grid: _Grid) -> np.ndarray:
    """Is any of the 8 voxel centres around the point in this state (0 or 1)."""
    low = np.floor(grid.place(points)).astype(np.int64)
    out = np.zeros(len(points), bool)
    for corner in range(8):
        k, j, i = (np.clip(a + (corner >> n & 1), 0, size - 1) for n, (a, size) in enumerate(zip(low, voxels.shape)))
        out |= voxels[k, j, i] == state
    return out


class _Outside:
    """Exact check whether points are outside the solid, with rays along one of the axes."""

    def __init__(self, tri: np.ndarray, nonzero: bool) -> None:
        self.tri, self.nonzero = tri, nonzero
        self.rays = None

    def __call__(self, points: np.ndarray) -> np.ndarray:
        from slicer.algorithms.quad_remesh import RayCaster

        if not len(points):
            return np.zeros(0, bool)
        if self.rays is None:  # it takes a while, and an ordinary model does not need it at all
            tri = self.tri
            cells = np.floor(tri.mean(axis=1)).astype(np.int64)
            cells -= cells.min(axis=0)

            def crowd(axis: int) -> float:  # how many triangles there are to look through along such a ray
                a, b = np.delete(cells, axis, axis=1).T
                return float(np.square(np.bincount(a * (b.max() + 1) + b), dtype=np.float64).sum())

            self.axis = min(range(3), key=crowd)
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            corners = np.arange(3 * len(tri)).reshape(-1, 3)
            self.rays = RayCaster(tri.reshape(-1, 3), corners, self.axis, normal, max_entries=4_000_000)
        # A little off the mesh lines, where a ray would meet two triangles at once
        across = points[:, [self.rays.b, self.rays.c]] + (1.3e-5, 0.7e-5)
        ray, where, way, _ = self.rays.cross(across)
        before = where < points[ray, self.axis]
        if self.nonzero:
            return np.rint(np.bincount(ray[before], weights=way[before], minlength=len(points))) == 0
        return np.bincount(ray[before], minlength=len(points)) % 2 == 0

    def neither_side_of(self, points: np.ndarray, normal: np.ndarray) -> np.ndarray:
        """Is there solid on both sides of the surface at these points."""
        out = np.ones(len(points), bool)
        for side in (_CLOSED_GAP, -_CLOSED_GAP):
            left = np.nonzero(out)[0]
            out[left] = ~self(points[left] + side * normal[left])
        return out


def _grow(mask: np.ndarray) -> np.ndarray:
    """The mask and all 26 neighbours of its voxels."""
    flat = np.stack([cv2.dilate(layer, np.ones((3, 3), np.uint8)) for layer in mask.astype(np.uint8)])
    out = flat.copy()
    out[1:] |= flat[:-1]
    out[:-1] |= flat[1:]
    return out > 0


def _model_samples(
    tri: np.ndarray, step: float, nonzero: bool, occ: np.ndarray, grid: _Grid, open_below: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Samples of the model surface: `(points, triangle numbers, open, narrow)`.

    `open` ones are on the outside of the model, and `narrow` of them are in a pit or a slit that the voxel grid
    does not see. The rest lie inside, where parts of the model are stuck into each other. `open_below`: the solid
    goes on downwards from this height for ever, so what is inside of it below does not count as the outside.
    """
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    outside = _Outside(tri, nonzero)

    def look(which: np.ndarray, step: float) -> list[np.ndarray]:
        points, owner = _surface_samples(tri[which], step)
        owner = which[owner]
        is_open = _next_to(0, points, occ, grid)
        narrow = np.zeros(len(points), bool)
        unsure = np.nonzero(~is_open)[0]
        is_open[unsure] = narrow[unsure] = ~outside.neither_side_of(points[unsure], normal[owner[unsure]])
        inside = unsure[~is_open[unsure]]
        if len(inside):
            # Where a face goes under the surface, its first samples still have air around. What gives them away is
            # solid a voxel away on both sides; an open face can look the same in a corner, so check one by one
            zone = np.zeros(occ.shape, bool)
            zone[grid.voxel(points[inside])] = True
            near = np.nonzero(is_open & ~narrow & _grow(_grow(zone))[grid.voxel(points)])[0]
            aside = grid.v * normal[owner[near]]
            near = near[(occ[grid.voxel(points[near] + aside)] & occ[grid.voxel(points[near] - aside)]) > 0]
            is_open[near] = ~outside.neither_side_of(points[near], normal[owner[near]])
        if open_below is not None:
            low = np.nonzero(is_open & (points[:, 2] < open_below))[0]
            raised = np.column_stack([points[low, :2], np.full(len(low), open_below)])
            is_open[low] = ~outside.neither_side_of(raised, normal[owner[low]] * (1.0, 1.0, 0.0))
        return [points, owner, is_open, narrow]

    found = look(np.arange(len(tri)), step)
    _, owner, is_open, _ = found
    partly = (np.bincount(owner[is_open], minlength=len(tri)) > 0) & (np.bincount(owner[~is_open], minlength=len(tri)) > 0)
    if partly.any():  # the outside of these triangles is known by the samples only, so take them closer together
        keep = ~partly[owner]
        found = [np.concatenate([a[keep], b]) for a, b in zip(found, look(np.nonzero(partly)[0], 0.25 * step))]
    return tuple(found)


class _Distance:
    """Exact distance to the surface.

    It is measured to the triangles of the nearest samples, or to the samples themselves if a part of their
    triangle is hidden inside the model (`trimmed`).
    """

    def __init__(
        self, points: np.ndarray, owner: np.ndarray, tri: np.ndarray, trimmed: np.ndarray, cancel_flag: CancelFlag | None
    ) -> None:
        self.tree = cKDTree(points)
        self.nearest = np.arange(1, min(4, len(points)) + 1)  # the very nearest is sometimes on a wrong triangle
        self.owner, self.tri, self.trimmed, self.cancel_flag = owner, tri, trimmed, cancel_flag

    def __call__(self, points: np.ndarray) -> np.ndarray:
        from slicer.algorithms.core import default_workers

        out = np.empty(len(points))
        for start in range(0, len(points), 150_000):
            if self.cancel_flag is not None and self.cancel_flag.is_set():
                raise RuntimeError("Hollowing cancelled")
            part = points[start : start + 150_000]
            far, face = self.tree.query(part, k=self.nearest, eps=0.02, workers=default_workers())
            face = self.owner[face]
            best = self._to_triangle(part, far[:, 0], face[:, 0])
            for n in range(1, len(self.nearest)):
                other = np.nonzero(face[:, n] != face[:, 0])[0]
                best[other] = np.minimum(best[other], self._to_triangle(part[other], far[other, n], face[other, n]))
            out[start : start + 150_000] = best
        return out

    def _to_triangle(self, points: np.ndarray, far: np.ndarray, face: np.ndarray) -> np.ndarray:
        from slicer.algorithms.quad_remesh import _pt_tri_dist1

        return np.where(self.trimmed[face], far, _pt_tri_dist1(points, *self.tri[face].transpose(1, 0, 2))[0])


def _refine(
    depth: np.ndarray,
    is_shallow: Callable[[np.ndarray], np.ndarray],
    narrow: np.ndarray,
    solid: np.ndarray,
    grid: _Grid,
    distance: _Distance,
) -> None:
    """Put exact distances into `depth` on both sides of the border between shallow voxels and deep ones;
    negative outside `solid`.

    Rough distances never fall short of the true ones, so what they call shallow is shallow. From there the
    border moves inwards, voxel by voxel, till the exact distances behind it are big enough. The same goes on
    around the `narrow` points: they are in pits that rough distances know nothing about.
    """
    shallow = is_shallow(depth)
    level, close, full = depth.reshape(-1), shallow.reshape(-1), solid.reshape(-1)
    known = np.zeros(depth.size, bool)

    def measure(voxels: np.ndarray) -> None:
        known[voxels] = True
        exact = distance(grid.centres(*np.unravel_index(voxels, depth.shape)))
        level[voxels] = np.where(full[voxels] > 0, exact, -exact)

    def beside(mask: np.ndarray) -> np.ndarray:
        """Numbers of the voxels outside the mask that touch it with a side."""
        out = np.zeros(mask.shape, bool)
        for axis in range(3):
            a, b = mask.swapaxes(0, axis), out.swapaxes(0, axis)
            b[1:] |= a[:-1]
            b[:-1] |= a[1:]
        return np.nonzero((out & ~mask).reshape(-1))[0]

    steps = np.array((1, depth.shape[2], depth.shape[1] * depth.shape[2]))
    pits = np.ravel_multi_index(grid.voxel(narrow), depth.shape)
    todo = np.unique(np.concatenate([beside(shallow), pits[~close[pits]]]))
    while len(todo):
        measure(todo)
        found = todo[is_shallow(level[todo])]
        close[found] = True
        todo = np.unique(found[:, None] + np.concatenate([steps, -steps]))
        todo = todo[(todo >= 0) & (todo < depth.size)]
        todo = todo[~close[todo] & ~known[todo]]
    rim = beside(~shallow)
    measure(rim[~known[rim]])


def _volume_above(mesh: tuple[np.ndarray, np.ndarray], z: float) -> float:
    """Volume of a closed mesh above the height `z`."""
    tri = mesh[0][mesh[1]]
    seen_from_above = 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 2]
    return float((seen_from_above * np.maximum(tri[:, :, 2] - z, 0.0).mean(axis=1)).sum())


def build_sdf_hollow(
    verts: np.ndarray,
    faces: np.ndarray,
    wall_mm: float,
    mode: Literal["inner", "outer", "bottom_through"] = "inner",
    voxel_mm: float = 0.25,
    max_memory_mb: int = 256,
    keep_main_cavity: bool = False,
    consistent_winding: bool | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
) -> SDFHollowGrid | None:
    """Find the void that leaves a wall of exactly `wall_mm`. `None` - the model is too thin for one.

    Parameters
    ----------
    verts, faces : ndarray
        Model vertices `(N, 3)` and triangle indices `(M, 3)` in world mm.
    wall_mm : float
        Wall thickness in mm, the same in all directions.
    mode : {"inner", "outer", "bottom_through"}
        - `"inner"`: carves a cavity inside, the outer surface does not change.
        - `"outer"`: adds a shell of `wall_mm` outside, the model itself becomes the cavity.
        - `"bottom_through"`: carves a cavity that is open at the bottom (no floor wall).
    voxel_mm : float
        Voxel pitch in mm; automatically increased if the grid exceeds `max_memory_mb`.
    max_memory_mb : int
        Memory ceiling in MB (default 256 MB for 7.8 GB RAM systems).
    keep_main_cavity : bool
        If True, only the largest cavity is kept.
    """
    from slicer.algorithms.core import _Prepared, winding_consistent

    wall = float(wall_mm)
    if wall <= 0.0:
        return None

    def say(done: float, what: str) -> None:
        if cancel_flag is not None and cancel_flag.is_set():
            raise RuntimeError("Hollowing cancelled")
        if progress_cb is not None:
            progress_cb(done, what)

    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    nonzero = winding_consistent(V, F) if consistent_winding is None else bool(consistent_winding)
    occ, x0, y_top, z0, v = voxelize_mesh_scanline(
        V,
        F,
        voxel_mm=voxel_mm,
        pad=int(math.ceil(wall / max(0.05, voxel_mm))) + 2 if mode == "outer" else 2,
        max_memory_mb=max_memory_mb,
        consistent_winding=nonzero,
        progress_cb=progress_cb and (lambda f, m: progress_cb(0.5 * f, m)),
        cancel_flag=cancel_flag,
    )
    if not occ.any():
        return None
    grid = _Grid(x0, y_top, z0, v, occ.shape)
    floor = int(np.argmax(occ.any(axis=(1, 2))))  # the lowest solid slice

    say(0.35, "Sampling the surface")
    tri = V[F]
    step = min(0.8, max(0.15, 0.3 * wall))
    cut_z = z0 + (floor + 0.5) * v
    points, owner, is_open, narrow = _model_samples(
        tri, step, nonzero, occ, grid, open_below=cut_z if mode == "bottom_through" else None
    )
    trimmed = np.bincount(owner[~is_open], minlength=len(tri)) > 0
    hidden = trimmed & (np.bincount(owner[is_open], minlength=len(tri)) == 0)
    buried = np.vstack([points[~is_open], tri[hidden].reshape(-1, 3)])

    solid = occ
    if mode == "outer":
        # Distances are measured in the air around the model, and it is its thin fins that the grid does not see
        solid = (occ == 0).astype(np.uint8)
        is_open[:], trimmed[:] = True, False
        narrow = ~_next_to(0, points, solid, grid)
    elif mode == "bottom_through":
        # The lowest slice goes on downwards for ever, so the bottom is not a surface to keep away from
        solid = occ.copy()
        solid[:floor] = occ[floor]
        edge = _Prepared(V, F, nonzero=nonzero).section(cut_z)
        a, b = (np.column_stack([edge[:, n], np.full(len(edge), cut_z)]) for n in (0, 1))
        down = np.array((0.0, 0.0, z0 - v - cut_z))
        skirt = np.concatenate([np.stack([a, b, b + down], axis=1), np.stack([a, b + down, a + down], axis=1)])
        more, whose = _surface_samples(skirt, step)
        points, owner = np.vstack([points, more]), np.r_[owner, whose + len(tri)]
        is_open, narrow = np.r_[is_open, _next_to(0, more, solid, grid)], np.r_[narrow, np.zeros(len(more), bool)]
        tri = np.concatenate([tri, skirt])
        trimmed = np.bincount(owner[~is_open], minlength=len(tri)) > 0
    points, owner, narrow = points[is_open], owner[is_open], points[is_open & narrow]
    if not len(points):
        return None
    # Sharp tips are nearest by their very corners; every corner goes with a triangle it belongs to
    entire = np.nonzero(~trimmed[: len(F)])[0]
    corners, first = np.unique(F[entire], return_index=True)
    points, owner = np.vstack([points, V[corners]]), np.r_[owner, entire[first // 3]]

    say(0.45, "Measuring the depth")
    depth = _rough_depth(solid, v, wall + v)
    say(0.55, "Measuring the depth")
    # Zero of the finished field must fall on the same side as here, so "outer" does not count the exact wall
    is_shallow = (lambda d: d < np.float32(wall)) if mode == "outer" else (lambda d: d <= np.float32(wall))
    distance = _Distance(points, owner, tri, trimmed, cancel_flag)
    _refine(depth, is_shallow, narrow, solid, grid, distance)
    say(0.9, "Building the cavity surface")

    if mode == "outer":
        core = ~_grow(occ == 0)
        probes = _probes(core if core.any() else occ > 0, grid)
        volume = float(occ.sum(dtype=np.int64)) * v**3
        np.subtract(wall, depth, out=depth)
        shell = closed_surface(depth, x0, y_top, z0, v)
        void, crossed = (V, F), len(buried) > 0
    else:
        depth -= np.float32(wall)
        if keep_main_cavity:
            rooms, count = label(depth > 0)
            if count > 1:
                size = np.bincount(rooms.ravel())
                size[0] = 0
                np.minimum(depth, np.float32(-wall), out=depth, where=rooms != size.argmax())
        inside = depth > 0
        inside[:floor] = False
        if not inside.any():
            return None
        probes = _probes(inside & (depth > min(_PROBE_GAP, 0.5 * float(depth[inside].max()))), grid)
        # Samples lie closer than `step` to each other, so half of it is enough to tell a face that enters the void
        near = map_coordinates(depth, grid.place(buried), order=1, mode="nearest") > -0.5 * step
        crossed = bool((distance(buried[near]) > wall - 0.5 * step).any())
        shell, void = None, closed_surface(depth, x0, y_top, z0, v)
        volume = _volume_above(void, float(V[:, 2].min()))
    say(1.0, "Cavity ready")
    return SDFHollowGrid(
        verts=V, faces=F, nonzero=nonzero, void=void, shell=shell, mode=mode, wall_mm=wall, v=v,
        volume_mm3=volume, probes=probes, crossed=crossed,
    )


def _probes(inside: np.ndarray, grid: _Grid) -> np.ndarray:
    """A thousand voxel centres scattered over the region, on 40 heights at most."""
    heights = np.nonzero(inside.any(axis=(1, 2)))[0]
    heights = heights[np.unique(np.linspace(0, len(heights) - 1, 40).round().astype(np.int64))]
    pick = np.random.default_rng(0)
    found = []
    for k in heights:
        j, i = np.nonzero(inside[k])
        some = pick.choice(len(j), min(len(j), 30), replace=False)
        found.append(grid.centres(np.full(len(some), k), j[some], i[some]))
    return np.concatenate(found)


# ---------------------------------------------------------------------------
# Parametric Drain Holes (Circle / Hexagon / Square) + Printable Retain Plug
# ---------------------------------------------------------------------------


def _orthonormal_basis(normal_xyz: tuple[float, float, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return unit vectors `(u, v, n)` with `n` aligned to `normal_xyz`."""
    n = np.asarray(normal_xyz, dtype=np.float64)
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


def _shape_polygon_2d(shape: Literal["circle", "hexagon", "square"], radius: float) -> np.ndarray:
    """Return 2D CCW vertices `(K, 2)` for requested hole/plug cross-section."""
    r = max(0.05, float(radius))
    if shape == "square":
        # Circumscribed/inscribed convention: diameter_mm = flat-to-flat width
        h = r
        return np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=np.float64)
    if shape == "hexagon":
        # Regular hexagon with flat-to-flat diameter = 2*r => vertex radius = r / cos(30 deg)
        rv = r / math.cos(math.pi / 6.0)
        angles = np.linspace(0.0, 2.0 * math.pi, 6, endpoint=False)
        return np.column_stack([rv * np.cos(angles), rv * np.sin(angles)])
    # circle
    angles = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    return np.column_stack([r * np.cos(angles), r * np.sin(angles)])


def _extrude_prism_local(poly_xy: np.ndarray, z_min: float, z_max: float) -> trimesh.Trimesh:
    """Create a watertight closed prism from 2D CCW polygon `poly_xy` over `[z_min, z_max]`."""
    k = len(poly_xy)
    bot = np.column_stack([poly_xy, np.full(k, z_min)])
    top = np.column_stack([poly_xy, np.full(k, z_max)])
    c_bot = np.array([[0.0, 0.0, z_min]])
    c_top = np.array([[0.0, 0.0, z_max]])
    verts = np.vstack([bot, top, c_bot, c_top])
    cb, ct = 2 * k, 2 * k + 1
    idx = np.arange(k, dtype=np.int64)
    nxt = (idx + 1) % k
    faces = np.vstack(
        [
            np.column_stack([idx, nxt, k + nxt]),
            np.column_stack([idx, k + nxt, k + idx]),
            np.column_stack([np.full(k, cb, dtype=np.int64), nxt, idx]),
            np.column_stack([np.full(k, ct, dtype=np.int64), k + idx, k + nxt]),
        ]
    )
    return trimesh.Trimesh(verts, faces, process=False)


def _hole_shape_sdf_2d(
    shape: Literal["circle", "hexagon", "square"],
    u_local: np.ndarray,
    v_local: np.ndarray,
    radius: float,
) -> np.ndarray:
    """Signed distance in mm to 2D hole boundary (< 0 inside hole, > 0 outside)."""
    if shape == "square":
        qx = np.abs(u_local) - radius
        qy = np.abs(v_local) - radius
        outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
        inside = np.minimum(np.maximum(qx, qy), 0.0)
        return outside + inside
    if shape == "hexagon":
        # Exact Inigo Quilez SDF for regular hexagon with apothem (inradius) = radius
        kx = -0.866025404  # -sqrt(3)/2
        ky = 0.5
        kz = 0.577350269  # 1/sqrt(3)
        px = np.abs(u_local)
        py = np.abs(v_local)
        dot = np.minimum(kx * px + ky * py, 0.0)
        px = px - 2.0 * dot * kx
        py = py - 2.0 * dot * ky
        px = px - np.clip(px, -kz * radius, kz * radius)
        py = py - radius
        return np.hypot(px, py) * np.sign(py)
    return np.hypot(u_local, v_local) - radius


def make_hole_cutter_and_plug(hole: HoleSpec) -> tuple[trimesh.Trimesh, trimesh.Trimesh | None]:
    """Build 3D watertight drain-hole cutter mesh (in world space) and optional printable plug.

    Convention: `hole.normal_xyz` is the outward surface normal at `hole.pos_xyz`.
    The hole penetrates inward along `-normal_xyz` for `hole.depth_mm` (with a 0.25 mm
    outward lead-in so slice/boolean cuts are crisp at the skin).
    When `hole.retain_plug` is True, returns a watertight printable plug shrunk radially
    by `hole.plug_clearance_mm` and resting flat on `Z = 0` ready to place on the build plate.
    """
    radius = max(0.2, 0.5 * float(hole.diameter_mm))
    depth = max(0.2, float(hole.depth_mm))
    u, v, n = _orthonormal_basis(hole.normal_xyz)
    pos = np.asarray(hole.pos_xyz, dtype=np.float64)

    # Local frame: +Z along outward normal `n`; cutter spans [-depth, +0.25]
    poly = _shape_polygon_2d(hole.shape, radius)
    cutter = _extrude_prism_local(poly, -depth, 0.25)
    M = np.eye(4, dtype=np.float64)
    M[:3, 0] = u
    M[:3, 1] = v
    M[:3, 2] = n
    M[:3, 3] = pos
    cutter.apply_transform(M)

    plug: trimesh.Trimesh | None = None
    if hole.retain_plug:
        clearance = max(0.0, float(hole.plug_clearance_mm))
        plug_r = max(0.15, radius - clearance)
        plug_poly = _shape_polygon_2d(hole.shape, plug_r)
        # Printable plug resting cleanly on Z = 0..depth with small bottom retention flange
        flange_h = min(0.6, depth * 0.2)
        flange_poly = _shape_polygon_2d(hole.shape, radius + 0.35)
        flange = _extrude_prism_local(flange_poly, 0.0, flange_h)
        stem = _extrude_prism_local(plug_poly, flange_h - 0.05, depth)
        plug = trimesh.util.concatenate([flange, stem])
        plug.merge_vertices()
    return cutter, plug


def subtract_hole_specs_2d(
    img_u8: np.ndarray,
    holes: list[HoleSpec],
    z_mm: float,
    crop_origin_mm: tuple[float, float],
    px: float,
    py: float,
) -> np.ndarray:
    """Subtract `HoleSpec` drain holes (circle/hexagon/square) from slice mask `img_u8`."""
    if not holes:
        return img_u8
    ch, cw = img_u8.shape
    x_left, y_top = crop_origin_mm
    for h in holes:
        radius = max(0.1, 0.5 * float(h.diameter_mm))
        depth = max(0.1, float(h.depth_mm))
        u, v, n = _orthonormal_basis(h.normal_xyz)
        # Hole penetrates from pos + 0.25*n (entry) to pos - depth*n (bottom)
        p_top = np.asarray(h.pos_xyz, dtype=np.float64) + 0.25 * n
        p_bot = np.asarray(h.pos_xyz, dtype=np.float64) - depth * n
        bound_r = radius * (1.42 if h.shape == "square" else 1.16 if h.shape == "hexagon" else 1.0) + max(px, py)
        if z_mm < min(p_top[2], p_bot[2]) - bound_r or z_mm > max(p_top[2], p_bot[2]) + bound_r:
            continue

        xmin = min(p_top[0], p_bot[0]) - bound_r
        xmax = max(p_top[0], p_bot[0]) + bound_r
        ymin = min(p_top[1], p_bot[1]) - bound_r
        ymax = max(p_top[1], p_bot[1]) + bound_r

        c0 = max(0, int(math.floor((xmin - x_left) / px)) - 1)
        c1 = min(cw, int(math.ceil((xmax - x_left) / px)) + 1)
        r0 = max(0, int(math.floor((y_top - ymax) / py)) - 1)
        r1 = min(ch, int(math.ceil((y_top - ymin) / py)) + 1)
        if c1 <= c0 or r1 <= r0:
            continue

        xs = x_left + (np.arange(c0, c1, dtype=np.float64) + 0.5) * px
        ys = y_top - (np.arange(r0, r1, dtype=np.float64) + 0.5) * py
        X, Y = np.meshgrid(xs, ys)
        pos = np.asarray(h.pos_xyz, dtype=np.float64)
        dx = X - pos[0]
        dy = Y - pos[1]
        dz = z_mm - pos[2]

        # Local coordinates: axial along outward normal n in [-depth, +0.25]
        axial = dx * n[0] + dy * n[1] + dz * n[2]
        u_loc = dx * u[0] + dy * u[1] + dz * u[2]
        v_loc = dx * v[0] + dy * v[1] + dz * v[2]

        sdf_cross = _hole_shape_sdf_2d(h.shape, u_loc, v_loc, radius)
        # Axial signed distance: inside [-depth, +0.25] -> negative
        sdf_axial = np.maximum(-depth - axial, axial - 0.25)
        sdf = np.maximum(sdf_cross, sdf_axial)

        # Sub-pixel coverage (AA over 1 pixel width)
        pix = 0.5 * (px + py)
        cov = np.clip(-sdf / max(pix, 1e-6) + 0.5, 0.0, 1.0)
        hole_u8 = (cov * 255.0).astype(np.uint8)
        view = img_u8[r0:r1, c0:c1]
        cv2.subtract(view, hole_u8, dst=view)
    return img_u8


def subtract_holes_from_voxels(
    occ: np.ndarray,
    holes: list[HoleSpec],
    x0: float,
    y_top: float,
    z0: float,
    v: float,
) -> np.ndarray:
    """Carve `HoleSpec` drain holes out of a 3D voxel occupancy grid `(nz, ny, nx)`."""
    if not holes:
        return occ
    out = occ.copy()
    nz, ny, nx = out.shape
    for h in holes:
        radius = max(0.1, 0.5 * float(h.diameter_mm))
        depth = max(0.1, float(h.depth_mm))
        u, vv, n = _orthonormal_basis(h.normal_xyz)
        pos = np.asarray(h.pos_xyz, dtype=np.float64)
        p_top = pos + 0.3 * n
        p_bot = pos - depth * n
        bound_r = radius * 1.45 + v

        k0 = max(0, int(math.floor((min(p_top[2], p_bot[2]) - bound_r - z0) / v)))
        k1 = min(nz, int(math.ceil((max(p_top[2], p_bot[2]) + bound_r - z0) / v)) + 1)
        x_lo = max(0, int(math.floor((min(p_top[0], p_bot[0]) - bound_r - x0) / v)))
        x_hi = min(nx, int(math.ceil((max(p_top[0], p_bot[0]) + bound_r - x0) / v)) + 1)
        y_lo = max(0, int(math.floor((y_top - (max(p_top[1], p_bot[1]) + bound_r)) / v)))
        y_hi = min(ny, int(math.ceil((y_top - (min(p_top[1], p_bot[1]) - bound_r)) / v)) + 1)
        if k1 <= k0 or x_hi <= x_lo or y_hi <= y_lo:
            continue

        xs = x0 + (np.arange(x_lo, x_hi, dtype=np.float64) + 0.5) * v
        ys = y_top - (np.arange(y_lo, y_hi, dtype=np.float64) + 0.5) * v
        X, Y = np.meshgrid(xs, ys)
        for k in range(k0, k1):
            z_mm = z0 + (k + 0.5) * v
            dx = X - pos[0]
            dy = Y - pos[1]
            dz = z_mm - pos[2]
            axial = dx * n[0] + dy * n[1] + dz * n[2]
            u_loc = dx * u[0] + dy * u[1] + dz * u[2]
            v_loc = dx * vv[0] + dy * vv[1] + dz * vv[2]
            sdf_cross = _hole_shape_sdf_2d(h.shape, u_loc, v_loc, radius)
            inside = (sdf_cross <= 0.0) & (axial >= -depth) & (axial <= 0.3)
            out[k, y_lo:y_hi, x_lo:x_hi][inside] = 0
    return out
