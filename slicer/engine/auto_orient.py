"""Multi-objective Auto-Orientation Optimizer for resin printing.

Evaluates candidate orientations generated from a uniform Fibonacci sphere,
canonical coordinate axes, and the largest planar face normal clusters of the
mesh. Scores each orientation by:
- Weighted overhang area (faces steeper than `overhang_angle_deg`, excluding bed contact)
- Peak cross-sectional peel area (proxy for FEP suction / peel force)
- Total Z build height (print time)
- Optional protected-face overhang penalty (keeps detailed faces support-free)
"""
from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from slicer.engine.contracts import AutoOrientResult
from slicer.model.contracts import CancelFlag, ProgressCallback


# Мм от модели до края стола: размер экрана M3 Plus в разных источниках расходится на 1 мм (123,84 и 122,8)
_EDGE_MM = 0.6


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Return `n` approximately uniform unit vectors on S^2."""
    n = max(6, int(n))
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    golden = math.pi * (1.0 + math.sqrt(5.0))
    theta = golden * idx
    x = np.sin(phi) * np.cos(theta)
    y = np.sin(phi) * np.sin(theta)
    z = np.cos(phi)
    return np.column_stack([x, y, z])


def _rotation_to_down(down_vec: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix mapping unit vector `down_vec` onto `(0, 0, -1)`."""
    d = np.asarray(down_vec, dtype=np.float64)
    d = d / max(1e-12, float(np.linalg.norm(d)))
    target = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    dot = float(np.clip(d @ target, -1.0, 1.0))
    if dot > 1.0 - 1e-8:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-8:
        # 180 deg around X axis
        return np.diag([1.0, -1.0, -1.0]).astype(np.float64)
    axis = np.cross(d, target)
    axis /= np.linalg.norm(axis)
    angle = math.acos(dot)
    return Rotation.from_rotvec(axis * angle).as_matrix()


def _dominant_flat_normals(
    normals: np.ndarray,
    areas: np.ndarray,
    top_k: int = 8,
    quant_deg: float = 5.0,
) -> np.ndarray:
    """Cluster face normals into angular bins and return top-K largest planar normals."""
    if len(normals) == 0:
        return np.zeros((0, 3), dtype=np.float64)
    step = math.radians(max(1.0, quant_deg))
    # Spherical quantization
    z = np.clip(normals[:, 2], -1.0, 1.0)
    theta = np.arccos(z)
    phi = np.arctan2(normals[:, 1], normals[:, 0])
    bi = np.round(theta / step).astype(np.int64)
    bj = np.round(phi / step).astype(np.int64)
    keys = bi * 10000 + bj
    uniq, inv = np.unique(keys, return_inverse=True)
    bin_areas = np.bincount(inv, weights=areas)
    top_idx = np.argsort(-bin_areas)[:top_k]
    out = []
    for ui in top_idx:
        if bin_areas[ui] <= 1e-6:
            continue
        mask = inv == ui
        avg = (normals[mask] * areas[mask, None]).sum(axis=0)
        ln = float(np.linalg.norm(avg))
        if ln > 1e-9:
            out.append(avg / ln)
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def _deduplicate_directions(dirs: np.ndarray, min_angle_deg: float = 4.0) -> np.ndarray:
    cos_lim = math.cos(math.radians(min_angle_deg))
    kept: list[np.ndarray] = []
    for d in dirs:
        ln = float(np.linalg.norm(d))
        if ln < 1e-9:
            continue
        u = d / ln
        if all(float(u @ k) < cos_lim for k in kept):
            kept.append(u)
    return np.asarray(kept, dtype=np.float64).reshape(-1, 3)


def _estimate_peak_peel_area(
    z_verts: np.ndarray,
    faces: np.ndarray,
    areas: np.ndarray,
    nz_rot: np.ndarray,
    n_bins: int = 28,
) -> float:
    """Fast vectorized estimate of peak horizontal cross-sectional area (mm^2) across Z.

    Uses signed flux integration of projected horizontal triangle areas (`area * nz`)
    accumulated across Z slices (by Gauss divergence theorem, the cross-section area
    at height z equals the negative integral of `area * nz` for triangles below z!).
    """
    z_min = float(z_verts.min())
    z_max = float(z_verts.max())
    span = z_max - z_min
    if span < 1e-5:
        return float(areas.sum() * 0.5)

    # Triangle Z centroids and projected XY areas (signed by normal Z)
    tri_z = z_verts[faces].mean(axis=1)
    bin_idx = np.clip(((tri_z - z_min) / span * n_bins).astype(np.int64), 0, n_bins - 1)
    # Cross-section flux: faces pointing down (-nz) add to area, faces pointing up (+nz) close it
    d_area = -areas * nz_rot
    flux = np.bincount(bin_idx, weights=d_area, minlength=n_bins)
    section_areas = np.cumsum(flux)
    # Use absolute magnitude and guard against open meshes where net flux drifts slightly
    peak = float(np.max(np.abs(section_areas)))
    # Fallback bound using mean XY projection if mesh is non-watertight
    max_proj = float(np.sum(areas * np.abs(nz_rot)) * 0.5)
    return min(peak, max_proj) if max_proj > 0 else peak


def auto_orient(
    verts: np.ndarray,
    faces: np.ndarray,
    candidates: int = 64,
    *,
    overhang_angle_deg: float = 45.0,
    w_overhang: float = 1.0,
    w_suction: float = 0.35,
    w_height: float = 0.25,
    w_protected: float = 4.0,
    w_contact_bonus: float = 0.10,
    protected_faces: np.ndarray | None = None,
    axes: np.ndarray | None = None,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
) -> list[AutoOrientResult]:
    """Evaluate candidate orientations and return results sorted best-first (lowest score).

    Parameters
    ----------
    verts, faces : ndarray
        Model vertices `(N, 3)` and triangle indices `(M, 3)` in mm.
    candidates : int
        Number of Fibonacci sphere sample directions (plus canonical + flat normals).
    overhang_angle_deg : float
        Threshold angle from horizontal below which downward faces require support.
    protected_faces : ndarray of bool, shape (M,), optional
        Faces that should avoid supports (e.g. hero/portrait side of a miniature).
    axes : ndarray, shape (3, 3), optional
        Как модель уже повёрнута. Положения отсчитываются от её собственных осей (нынешнее — тоже среди них), поэтому
        лучшее не зависит от того, как она стоит сейчас, и повторный подбор её не переворачивает.
    """
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        return [AutoOrientResult(rot_deg_xyz=(0.0, 0.0, 0.0), score=0.0)]

    # Precompute face normals and areas once in source frame
    tris = V[F]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    total_area = float(areas.sum())
    if total_area <= 1e-9:
        return [AutoOrientResult(rot_deg_xyz=(0.0, 0.0, 0.0), score=0.0)]

    valid = dbl_area > 1e-12
    normals = np.zeros_like(cross)
    normals[valid] = cross[valid] / dbl_area[valid, None]
    if np.einsum("ij,ij->", tris[:, 0] - V.mean(axis=0), cross) < 0.0:
        normals = -normals  # модель вывернута целиком: иначе верх и низ поменялись бы местами

    # Build candidate "down" directions: canonical + flat face clusters + Fibonacci sphere
    canonical = np.array(
        [
            [0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    own = np.eye(3) if axes is None else np.asarray(axes, dtype=np.float64)
    flats = _dominant_flat_normals(normals @ own, areas, top_k=8)
    sphere = _fibonacci_sphere(max(12, int(candidates)))
    dirs = np.vstack([canonical[:1], np.vstack([canonical, flats, sphere]) @ own.T])
    dirs = _deduplicate_directions(dirs, min_angle_deg=3.5)

    # Center vertices around origin for fast projection
    V_centered = V - V.mean(axis=0)
    # Typical length scale to normalize Z height against surface area
    char_len = max(1.0, math.sqrt(total_area / 6.0))
    cos_lim = -math.cos(math.radians(overhang_angle_deg))
    prot_mask = None if protected_faces is None else np.asarray(protected_faces, dtype=bool)

    results: list[AutoOrientResult] = []
    n_dirs = len(dirs)
    for idx, down_vec in enumerate(dirs):
        if cancel_flag is not None and cancel_flag.is_set():
            break
        if progress_cb is not None and (idx % 4 == 0 or idx == n_dirs - 1):
            progress_cb((idx + 1) / n_dirs, f"Evaluating orientation {idx + 1}/{n_dirs}")

        R = _rotation_to_down(down_vec)
        # Rotated Z coordinates are simply V_centered @ R[2, :] (no full Nx3 matmul needed!)
        rz = R[2, :]
        z_verts = V_centered @ rz
        z_min = float(z_verts.min())
        z_max = float(z_verts.max())
        height_mm = max(0.0, z_max - z_min)

        nz_rot = normals @ rz
        tri_z_max = z_verts[F].max(axis=1)
        on_bed = tri_z_max <= z_min + 0.08

        # Contact area lying flat on bed
        contact_mask = on_bed & (nz_rot < -0.95)
        contact_area = float(areas[contact_mask].sum())

        # Overhang faces (pointing down steeper than threshold, not resting on bed)
        ov_mask = (nz_rot < cos_lim) & ~on_bed
        ov_area = float(areas[ov_mask].sum())
        # Steepness-weighted overhang (horizontal overhangs hurt more than 44-deg slopes)
        weighted_ov = float(np.sum(areas[ov_mask] * (-nz_rot[ov_mask])))

        # Protected faces penalty
        prot_pen = 0.0
        if prot_mask is not None and len(prot_mask) == len(F):
            prot_ov = ov_mask & prot_mask
            prot_pen = float(areas[prot_ov].sum())

        # Peak peel / suction cross-sectional area
        peak_peel = _estimate_peak_peel_area(z_verts, F, areas, nz_rot)

        # Normalized composite score (lower is better)
        score = (
            w_overhang * weighted_ov
            + w_suction * peak_peel
            + w_height * (height_mm * char_len)
            + w_protected * prot_pen
            - w_contact_bonus * contact_area
        )

        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            euler = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
        # Clean tiny -0.0 noise
        rot_deg = tuple(round(0.0 if abs(float(a)) < 1e-4 else float(a), 3) for a in euler)
        results.append(
            AutoOrientResult(
                rot_deg_xyz=(rot_deg[0], rot_deg[1], rot_deg[2]),
                score=round(float(score), 4),
                overhang_area_mm2=round(ov_area, 3),
                suction_score=round(peak_peel, 3),
                height_mm=round(height_mm, 3),
                contact_area_mm2=round(contact_area, 3),
            )
        )

    results.sort(key=lambda r: r.score)
    return results


def _turns_on_bed(
    verts: np.ndarray,
    ranked: list[AutoOrientResult],
    room: tuple[float, float, float],
    spare_mm: float,
) -> Iterator[tuple[int, float, bool]]:
    """Положения `ranked`, с которыми модель влезает в `room` (x, y, z), мм: номер, доворот вокруг вертикали в градусах
    и остаётся ли до края стола хотя бы `_EDGE_MM`.

    Вокруг вертикали модель можно доворачивать свободно, опорам это безразлично. Если без доворота или с доворотом
    на 90° по краям остаётся `spare_mm` (место для подошвы опор), берётся он, иначе угол, при котором до краёв стола
    дальше всего.
    """
    points = np.asarray(verts, dtype=np.float64)
    try:
        points = points[ConvexHull(points, qhull_options="QJ Pp").vertices]
    except (QhullError, ValueError):  # точек слишком мало
        pass
    yaw = np.radians(np.arange(180.0))[:, None]
    spare = max(spare_mm, _EDGE_MM)
    for i, res in enumerate(ranked):
        x, y, z = Rotation.from_euler("xyz", res.rot_deg_xyz, degrees=True).as_matrix() @ points.T
        if np.ptp(z) > room[2] + 1e-6:
            continue
        free_x = room[0] - np.ptp(np.cos(yaw) * x - np.sin(yaw) * y, axis=1)
        free_y = room[1] - np.ptp(np.sin(yaw) * x + np.cos(yaw) * y, axis=1)
        free = np.minimum(free_x, free_y) / 2
        best = int(free.argmax())
        for deg, need in ((0, spare), (90, spare), (best, _EDGE_MM)):
            if free[deg] >= need - 1e-6:
                yield i, float(deg), True
                break
        else:
            if free[best] >= -1e-6:
                yield i, float(best), False


def fit_to_bed(
    verts: np.ndarray,
    ranked: list[AutoOrientResult],
    room: tuple[float, float, float],
    spare_mm: float = 0.0,
) -> tuple[int, float] | None:
    """Лучшее из положений `ranked` (они идут от лучшего к худшему), с которым модель влезает в `room`: его номер и
    доворот в градусах. Впритык к краю — только если других нет, `None` — не влезает никак."""
    tight: tuple[int, float] | None = None
    for i, deg, roomy in _turns_on_bed(verts, ranked, room, spare_mm):
        if roomy:
            return i, deg
        tight = tight or (i, deg)
    return tight


def poses_on_bed(
    verts: np.ndarray, ranked: list[AutoOrientResult], room: tuple[float, float, float], limit: int = 10
) -> list[tuple[int, AutoOrientResult]]:
    """До `limit` лучших положений, с которыми модель влезает в `room`: номер в `ranked` и само положение, уже
    довёрнутое вокруг вертикали. Впритык к краю — только если других нет."""
    roomy: list[tuple[int, AutoOrientResult]] = []
    tight: list[tuple[int, AutoOrientResult]] = []
    for i, deg, ok in _turns_on_bed(verts, ranked, room, 0.0):
        res = ranked[i]
        if deg:
            rx, ry, rz = res.rot_deg_xyz
            res = replace(res, rot_deg_xyz=(rx, ry, round((rz + deg + 180.0) % 360.0 - 180.0, 3)))
        (roomy if ok else tight).append((i, res))
        if len(roomy) == limit:
            break
    return roomy or tight[:limit]
