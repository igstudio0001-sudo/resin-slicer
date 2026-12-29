"""Procedural 3D internal infill generators for hollowed resin parts.

Supports three resin-friendly, drainable 3D infill lattices:
- `grid`: Orthogonal vertical cross-grid walls.
- `hive`: True hexagonal honeycomb vertical walls.
- `scaffold`: 3D diagonal octet/truss lattice inclined at +/-45 deg in (X,Z) and (Y,Z)
  with fully open 3D drainage channels for uncured resin.
"""
from __future__ import annotations

import math

import numpy as np

from slicer.engine.contracts import InfillSpec


def effective_cell_mm(spec: InfillSpec) -> float:
    """Resolve effective lattice pitch from `cell_mm`, `wall_mm`, and `density_pct`."""
    wall = max(0.15, float(spec.wall_mm))
    if spec.cell_mm > 0.0:
        base = float(spec.cell_mm)
    else:
        base = 4.0
    # If density_pct is explicitly set to a custom percentage (0 < d < 100), blend cleanly
    # when cell_mm is left at default or scale pitch inversely with density.
    d = float(spec.density_pct)
    if d <= 0.0:
        return max(base, wall * 2.0)
    if d >= 100.0:
        return wall
    # Approximate pitch for target areal density (2*w/c - (w/c)^2 = d/100 => c = w / (1 - sqrt(1-d)))
    frac = max(0.01, min(0.99, d / 100.0))
    from_density = wall / max(1e-3, 1.0 - math.sqrt(1.0 - frac))
    # If caller specified a non-default cell_mm while keeping default 20%, respect cell_mm;
    # otherwise use density-derived pitch bounded sensibly.
    if abs(d - 20.0) < 1e-6 and abs(spec.cell_mm - 4.0) > 1e-6:
        return max(wall * 1.25, base)
    return max(wall * 1.25, from_density)


def lattice_of(spec: InfillSpec | None) -> tuple[str, float, float, float] | None:
    """Infill as `(pattern, cell pitch, half of the wall thickness, angle in degrees)`; `None` - there is none."""
    if spec is None or spec.pattern == "none" or spec.density_pct <= 0.0:
        return None
    return spec.pattern, effective_cell_mm(spec), max(0.08, 0.5 * float(spec.wall_mm)), float(spec.angle_deg)


def _rotate_xy(x: np.ndarray, y: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    if abs(angle_deg) < 1e-6:
        return x, y
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    return x * ca - y * sa, x * sa + y * ca


def _grid_mask_2d(u: np.ndarray, v: np.ndarray, cell: float, half_wall: float) -> np.ndarray:
    du = np.abs(((u + 0.5 * cell) % cell) - 0.5 * cell)
    dv = np.abs(((v + 0.5 * cell) % cell) - 0.5 * cell)
    return (du <= half_wall) | (dv <= half_wall)


def _hive_mask_2d(u: np.ndarray, v: np.ndarray, cell: float, half_wall: float) -> np.ndarray:
    """Exact distance-to-hex-edge honeycomb mask.

    `cell` is flat-to-flat hex spacing (center-to-center distance between adjacent cells).
    Uses the canonical 2-lattice axial decomposition of regular hexagons.
    """
    # Hex tile parameters: flat-to-flat width = cell, side length s = cell / sqrt(3)
    sqrt3 = math.sqrt(3.0)
    rx = cell
    ry = cell * sqrt3

    # Lattice A centered at (0, 0)
    ax = ((u + 0.5 * rx) % rx) - 0.5 * rx
    ay = ((v + 0.5 * ry) % ry) - 0.5 * ry
    # Lattice B shifted by (rx/2, ry/2)
    bx = ((u) % rx) - 0.5 * rx
    by = ((v) % ry) - 0.5 * ry

    use_a = (ax * ax + ay * ay) <= (bx * bx + by * by)
    px = np.abs(np.where(use_a, ax, bx))
    py = np.abs(np.where(use_a, ay, by))

    # Distance from center to nearest hex edge along unit normals (1,0) and (0.5, sqrt(3)/2):
    # Hex interior satisfies: max(px, 0.5*px + 0.5*sqrt3*py) <= cell/2
    hex_r = 0.5 * cell
    d_center = np.maximum(px, 0.5 * px + 0.5 * sqrt3 * py)
    dist_to_edge = hex_r - d_center
    return dist_to_edge <= half_wall


def _scaffold_mask_2d(u: np.ndarray, v: np.ndarray, z_mm: float, cell: float, half_wall: float) -> np.ndarray:
    """True 3D diagonal scaffold lattice at height `z_mm`.

    Forms intersecting +/-45 deg diagonal struts in (u, z) and (v, z) whose
    crossings create a self-supporting 3D cubic-octet scaffold with open drain holes.
    """
    # Four diagonal slab families at +/-45 deg: (u +/- z) and (v +/- z)
    # Struts occur where diagonal slabs intersect pairwise or along diagonal beams.
    # For resin printing, intersecting (u+z, v+z) and (u-z, v-z) plus orthogonal bridges
    # gives discrete 3D beams instead of sealed walls so liquid resin drains freely!
    s = cell
    # Half-width of beam cross-section scaled by sqrt(2) for 45-deg slice
    hw = half_wall * math.sqrt(2.0)

    p1 = np.abs(((u + z_mm + 0.5 * s) % s) - 0.5 * s) <= hw
    p2 = np.abs(((u - z_mm + 0.5 * s) % s) - 0.5 * s) <= hw
    q1 = np.abs(((v + z_mm + 0.5 * s) % s) - 0.5 * s) <= hw
    q2 = np.abs(((v - z_mm + 0.5 * s) % s) - 0.5 * s) <= hw

    # Beams along (p1 & q1), (p1 & q2), (p2 & q1), (p2 & q2) form a true 3D truss;
    # horizontal tie-bars appear automatically at z = k * s / 2 where diagonals meet.
    # Also add periodic thin horizontal-plane tie beams at node layers for connectivity.
    dz_node = abs(((z_mm + 0.25 * s) % (0.5 * s)) - 0.25 * s)
    struts = (p1 | p2) & (q1 | q2)
    if dz_node <= half_wall:
        # At truss nodes, connect neighbors along u and v grid lines
        du = np.abs(((u + 0.5 * s) % s) - 0.5 * s) <= half_wall
        dv = np.abs(((v + 0.5 * s) % s) - 0.5 * s) <= half_wall
        struts = struts | du | dv
    return struts


def infill_slice_mask(
    spec: InfillSpec | None,
    z_mm: float,
    x_coords_mm: np.ndarray,
    y_coords_mm: np.ndarray,
) -> np.ndarray:
    """Evaluate 2D boolean solid infill mask at world slice height `z_mm`.

    Parameters
    ----------
    spec : InfillSpec or None
        Infill pattern configuration. Returns all-False if None or pattern == "none".
    z_mm : float
        Slice height in mm.
    x_coords_mm : ndarray, shape (W,) or (H, W)
        World X coordinates in mm.
    y_coords_mm : ndarray, shape (H,) or (H, W)
        World Y coordinates in mm.

    Returns
    -------
    ndarray of bool, shape (H, W)
        True where internal infill material is solid.
    """
    if x_coords_mm.ndim == 1 and y_coords_mm.ndim == 1:
        X, Y = np.meshgrid(x_coords_mm.astype(np.float32), y_coords_mm.astype(np.float32))
    else:
        X = np.asarray(x_coords_mm, dtype=np.float32)
        Y = np.asarray(y_coords_mm, dtype=np.float32)

    lattice = lattice_of(spec)
    if lattice is None:
        return np.zeros(X.shape, dtype=bool)
    if spec.density_pct >= 100.0:
        return np.ones(X.shape, dtype=bool)

    pat, cell, half_wall, angle = lattice
    u, v = _rotate_xy(X, Y, angle)

    if pat == "grid":
        return _grid_mask_2d(u, v, cell, half_wall)
    if pat == "hive":
        return _hive_mask_2d(u, v, cell, half_wall)
    if pat == "scaffold":
        return _scaffold_mask_2d(u, v, float(z_mm), cell, half_wall)
    raise ValueError(f"Unknown infill pattern: {pat!r}")


def apply_infill_to_cavity_slice(
    cavity_mask_u8: np.ndarray,
    spec: InfillSpec | None,
    z_mm: float,
    crop_origin_mm: tuple[float, float],
    px: float,
    py: float,
) -> np.ndarray:
    """Clear infill pixels out of `cavity_mask_u8` so infill stays solid when hollowing.

    `cavity_mask_u8` has values 0..255 where 255 means "subtract this void from the model".
    Where infill is solid, we zero out the void so the slicer keeps solid resin there.
    """
    if spec is None or spec.pattern == "none" or not cavity_mask_u8.any():
        return cavity_mask_u8
    ch, cw = cavity_mask_u8.shape
    x_left, y_top = crop_origin_mm
    xs = x_left + (np.arange(cw, dtype=np.float32) + 0.5) * float(px)
    ys = y_top - (np.arange(ch, dtype=np.float32) + 0.5) * float(py)
    solid_infill = infill_slice_mask(spec, z_mm, xs, ys)
    out = cavity_mask_u8.copy()
    out[solid_infill] = 0
    return out
