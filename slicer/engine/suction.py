"""Cavity and Suction-Cup Detector for bottom-up MSLA resin printing.

Analyzes 3D voxel occupancy (with drain holes subtracted) bottom-up along Z:
on each layer `k`, any 2D empty pocket enclosed by solid resin that cannot vent
to exterior air either on layer `k` or through already-printed layers `0..k-1`
creates a vacuum / suction cup against the FEP film during build-plate lift
(and if later sealed above, also traps uncured liquid resin).

Returns `list[SuctionCupHit]` with Z-range, layer range, peak area (mm^2),
volume (mL), centroid (mm) for 3D viewport markers, and severity rating.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field

import cv2
import numpy as np

from slicer.engine.contracts import HoleSpec
from slicer.engine.sdf_hollow import subtract_holes_from_voxels, voxelize_mesh_scanline
from slicer.model.contracts import CancelFlag, ProgressCallback, SuctionCupHit


@dataclass
class _ActivePocket:
    z_start_mm: float
    z_end_mm: float
    layer_start: int
    layer_end: int
    max_area_mm2: float = 0.0
    volume_mm3: float = 0.0
    weighted_sum_xyz: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    total_voxels: int = 0
    last_mask: np.ndarray | None = None


def _severity_for(max_area_mm2: float, volume_ml: float) -> str:
    if max_area_mm2 >= 150.0 or volume_ml >= 1.5:
        return "high"
    if max_area_mm2 >= 30.0 or volume_ml >= 0.25:
        return "medium"
    return "low"


def detect_suction_cups(
    verts: np.ndarray,
    faces: np.ndarray,
    holes: list[HoleSpec] | None = None,
    layer_h: float = 0.05,
    voxel_mm: float = 0.5,
    *,
    min_area_mm2: float = 4.0,
    min_layers_voxels: int = 2,
    max_memory_mb: int = 128,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
) -> list[SuctionCupHit]:
    """Detect enclosed suction cups and trapped resin cavities in a mesh.

    Parameters
    ----------
    verts, faces : ndarray
        World-space mesh vertices `(N, 3)` and faces `(M, 3)` in bed mm (`Z >= 0`).
    holes : list[HoleSpec], optional
        Drain/vent holes carved before suction analysis; properly placed drain
        holes below a pocket vent it and eliminate the suction cup hit.
    layer_h : float
        Print layer height in mm (used to compute `layer_start`/`layer_end`).
    voxel_mm : float
        Analysis voxel pitch in mm (default 0.5 mm; auto-scaled to <= `max_memory_mb`).
    min_area_mm2 : float
        Minimum peak pocket cross-section area to report (filters tiny voxel noise).
    """
    V = np.asarray(verts, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if len(F) == 0 or len(V) == 0:
        return []

    z_mesh_min = float(V[:, 2].min())
    occ, x0, y_top, z0, v = voxelize_mesh_scanline(
        V,
        F,
        voxel_mm=voxel_mm,
        pad=2,
        max_memory_mb=max_memory_mb,
        progress_cb=lambda f, m: progress_cb(0.5 * f, m) if progress_cb else None,
        cancel_flag=cancel_flag,
    )
    if not occ.any():
        return []

    if holes:
        occ = subtract_holes_from_voxels(occ, holes, x0, y_top, z0, v)

    nz, ny, nx = occ.shape
    voxel_area = v * v
    voxel_vol = v * v * v
    lh = max(1e-4, float(layer_h))

    # Build border seed mask (XY edges of the padded grid are always exterior air)
    border = np.zeros((ny, nx), dtype=bool)
    border[0, :] = True
    border[-1, :] = True
    border[:, 0] = True
    border[:, -1] = True

    # Find first and last Z slice containing solid mesh
    z_solid = np.nonzero(occ.any(axis=(1, 2)))[0]
    k_first = int(z_solid[0])
    k_last = int(z_solid[-1])

    # If the model rests on the build plate (z_mesh_min <= 0.15 mm), Z=0 seals the
    # underside of the model (no venting through the build plate!).
    # If the model is lifted on supports (z_mesh_min > 0.15 mm), air freely enters
    # underneath the lowest slice.
    on_plate = z_mesh_min <= 0.15
    if on_plate:
        vented_prev = border.copy()
    else:
        vented_prev = np.ones((ny, nx), dtype=bool)

    active: list[_ActivePocket] = []
    finished: list[_ActivePocket] = []

    for k in range(k_first, k_last + 1):
        if cancel_flag is not None and cancel_flag.is_set():
            return []
        if progress_cb is not None and (k % 10 == 0 or k == k_last):
            frac = 0.5 + 0.5 * (k - k_first + 1) / max(1, k_last - k_first + 1)
            progress_cb(frac, "Analyzing suction cups")

        empty = (occ[k] == 0).astype(np.uint8)
        n_comp, labels = cv2.connectedComponents(empty, connectivity=4)

        # Which empty components on layer k are vented (touch XY border OR vented_prev)?
        vented_seeds = (occ[k] == 0) & (border | vented_prev)
        vented_labels = set(np.unique(labels[vented_seeds]).tolist())
        vented_labels.discard(0)

        vented_cur = np.isin(labels, list(vented_labels)) if vented_labels else np.zeros((ny, nx), dtype=bool)
        z_mm = max(0.0, z0 + (k + 0.5) * v)
        layer_idx = max(0, int(round(z_mm / lh)))

        # Collect unvented pocket masks on this layer
        unvented_comps: list[tuple[np.ndarray, int]] = []
        for cid in range(1, n_comp):
            if cid in vented_labels:
                continue
            comp_mask = labels == cid
            px_cnt = int(comp_mask.sum())
            if px_cnt * voxel_area < min_area_mm2 * 0.25:
                continue
            unvented_comps.append((comp_mask, px_cnt))

        # Match current unvented components to active 3D pockets via XY overlap
        matched_active: set[int] = set()
        next_active: list[_ActivePocket] = []

        for comp_mask, px_cnt in unvented_comps:
            area_mm2 = px_cnt * voxel_area
            ys, xs = np.nonzero(comp_mask)
            cx = float(x0 + (xs.mean() + 0.5) * v)
            cy = float(y_top - (ys.mean() + 0.5) * v)

            best_idx = -1
            best_overlap = 0
            for ai, pkt in enumerate(active):
                if pkt.last_mask is None:
                    continue
                ov = int(np.count_nonzero(pkt.last_mask & comp_mask))
                if ov > best_overlap:
                    best_overlap = ov
                    best_idx = ai

            if best_idx >= 0 and best_idx not in matched_active:
                pkt = active[best_idx]
                matched_active.add(best_idx)
                pkt.z_end_mm = z_mm
                pkt.layer_end = layer_idx
                pkt.max_area_mm2 = max(pkt.max_area_mm2, area_mm2)
                pkt.volume_mm3 += px_cnt * voxel_vol
                pkt.weighted_sum_xyz += np.array([cx * px_cnt, cy * px_cnt, z_mm * px_cnt])
                pkt.total_voxels += px_cnt
                pkt.last_mask = comp_mask
                next_active.append(pkt)
            else:
                pkt = _ActivePocket(
                    z_start_mm=z_mm,
                    z_end_mm=z_mm,
                    layer_start=layer_idx,
                    layer_end=layer_idx,
                    max_area_mm2=area_mm2,
                    volume_mm3=px_cnt * voxel_vol,
                    weighted_sum_xyz=np.array([cx * px_cnt, cy * px_cnt, z_mm * px_cnt]),
                    total_voxels=px_cnt,
                    last_mask=comp_mask,
                )
                next_active.append(pkt)

        # Any unmatched active pockets ended on the previous slice
        for ai, pkt in enumerate(active):
            if ai not in matched_active:
                pkt.last_mask = None
                finished.append(pkt)

        active = next_active
        vented_prev = vented_cur

    for pkt in active:
        pkt.last_mask = None
        finished.append(pkt)

    hits: list[SuctionCupHit] = []
    min_z_span = max(0.0, (min_layers_voxels - 1) * v * 0.5)
    for pkt in finished:
        if pkt.max_area_mm2 < min_area_mm2:
            continue
        if (pkt.z_end_mm - pkt.z_start_mm) < min_z_span and pkt.total_voxels < 4:
            continue
        centroid = pkt.weighted_sum_xyz / max(1, pkt.total_voxels)
        vol_ml = pkt.volume_mm3 / 1000.0
        sev = _severity_for(pkt.max_area_mm2, vol_ml)
        hits.append(
            SuctionCupHit(
                z_start_mm=round(pkt.z_start_mm, 3),
                z_end_mm=round(pkt.z_end_mm, 3),
                layer_start=pkt.layer_start,
                layer_end=pkt.layer_end,
                centroid_xyz_mm=(round(float(centroid[0]), 3), round(float(centroid[1]), 3), round(float(centroid[2]), 3)),
                max_area_mm2=round(pkt.max_area_mm2, 2),
                volume_ml=round(vol_ml, 4),
                is_vented=False,
                severity=sev,  # type: ignore[arg-type]
                id=f"sc_{uuid.uuid4().hex[:8]}",
            )
        )

    hits.sort(key=lambda h: (-h.max_area_mm2, h.z_start_mm))
    return hits
