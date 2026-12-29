"""2D optical & dimensional slicing pipeline, Z-schedule, and layer encoding.

Implements:
- `compute_z_schedule()`: Multi-Parameter Z-Height Ranges (variable layer height &
  exposure per Z band) + Shrinkage Compensation Z % + bottom/transition ramps.
- `apply_optical_pipeline()`: Sub-pixel XY Tolerance Compensation (a/b), Bottom
  Tolerance Compensation (anti-elephant's foot), Grey Level remapping (0..255),
  and Gaussian Image Blur (2..8 px).
- `slice_plate()`: Full multi-threaded orchestrator with Shrinkage X/Y/Z %, true
  3D hollowing + Grid/Hive/Scaffold infill, Circle/Hex/Square drain holes,
  boolean negatives, tight-crop RLE+zlib encoding, and post-slice island detection.
- `encode_layer_rle()`: how a finished layer is stored (`model/slice_data.py` reads it back).
"""
from __future__ import annotations

import math
import os
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np

from slicer.engine.contracts import SliceInput, SliceOpts, SliceResult
from slicer.engine.island_scan import scan_islands
from slicer.engine.sdf_hollow import SDFHollowGrid, build_sdf_hollow, subtract_hole_specs_2d
from slicer.model.contracts import (
    CancelFlag,
    EncodedLayer,
    EstimateInfo,
    PrintSettings,
    ProgressCallback,
)


# ---------------------------------------------------------------------------
# Layer Tight-Crop RLE + zlib Encoding
# ---------------------------------------------------------------------------


def encode_layer_rle(img: np.ndarray) -> tuple[bytes, tuple[int, int, int, int], int]:
    """Tight-crop `img` (ch, cw) uint8 and compress with RLE+zlib.

    Returns `(data_zlib, (local_x0, local_y0, crop_w, crop_h), lit_px)`.
    If `img` is completely blank, returns `(b"", (0, 0, 0, 0), 0)`.
    """
    if img.size == 0:
        return b"", (0, 0, 0, 0), 0
    x, y, w, h = cv2.boundingRect(img)
    if w == 0 or h == 0:
        return b"", (0, 0, 0, 0), 0

    sub = np.ascontiguousarray(img[y : y + h, x : x + w], dtype=np.uint8)
    lit_px = int(round(float(cv2.sumElems(sub)[0]) / 255.0))
    flat = sub.reshape(-1)
    starts = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.concatenate(([0], starts)).astype(np.uint32)
    vals = flat[starts]
    lengths = np.diff(np.append(starts, flat.size)).astype(np.uint32)
    head = np.array([h, w, len(starts)], dtype=np.uint32).tobytes()
    payload = zlib.compress(head + lengths.tobytes() + vals.tobytes(), 1)
    return payload, (int(x), int(y), int(w), int(h)), lit_px


# ---------------------------------------------------------------------------
# 2D Optical & Dimensional Pipeline
# ---------------------------------------------------------------------------


def _subpixel_edt_offset(binary_mask: np.ndarray, delta_px: float) -> np.ndarray:
    """Apply smooth sub-pixel Euclidean offset (+ expands, - shrinks) to a binary mask."""
    if abs(delta_px) < 1e-4:
        return (binary_mask.astype(np.uint8)) * np.uint8(255)
    m_u8 = binary_mask.astype(np.uint8)
    if not m_u8.any():
        return np.zeros(binary_mask.shape, dtype=np.uint8)

    # Pad by 1 pixel so borders behave cleanly as exterior
    padded = cv2.copyMakeBorder(m_u8, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    dist_in = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    dist_out = cv2.distanceTransform(1 - padded, cv2.DIST_L2, 5)[1:-1, 1:-1]
    # Signed distance: positive inside (> 0.5 at interior pixel centers), negative outside
    sdf = np.where(binary_mask, dist_in - 0.5, -(dist_out - 0.5))
    shifted = sdf + float(delta_px)
    cov = np.clip(shifted + 0.5, 0.0, 1.0)
    return np.rint(cov * 255.0).astype(np.uint8)


def _apply_xy_tolerance(
    img_u8: np.ndarray,
    tol_a_mm: float,
    tol_b_mm: float,
    pixel_mm: tuple[float, float],
) -> np.ndarray:
    """Apply XY / Bottom Tolerance Compensation (a: outer, b: inner holes).

    - `tol_a_mm`: outer contour offset in mm (> 0 expands, < 0 shrinks / anti-elephant's foot).
    - `tol_b_mm`: inner hole offset in mm (> 0 shrinks holes / thicker wall, < 0 enlarges holes).
    """
    if abs(tol_a_mm) < 1e-6 and abs(tol_b_mm) < 1e-6:
        return img_u8
    if not img_u8.any():
        return img_u8

    pix = 0.5 * (float(pixel_mm[0]) + float(pixel_mm[1]))
    da_px = float(tol_a_mm) / max(pix, 1e-6)
    db_px = float(tol_b_mm) / max(pix, 1e-6)
    binary = img_u8 >= 128

    if abs(da_px - db_px) < 1e-4:
        # Uniform offset on both outer and inner boundaries
        return _subpixel_edt_offset(binary, da_px)

    # Separate outer contour (a) and inner hole (b) compensation via CCOMP hierarchy
    contours, hierarchy = cv2.findContours(binary.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None or len(contours) == 0:
        return _subpixel_edt_offset(binary, da_px)

    h, w = img_u8.shape
    outer_filled = np.zeros((h, w), dtype=np.uint8)
    holes_mask = np.zeros((h, w), dtype=np.uint8)
    hier = hierarchy[0]
    for idx, cnt in enumerate(contours):
        parent = int(hier[idx][3])
        if parent < 0:
            cv2.drawContours(outer_filled, [cnt], -1, 1, thickness=-1)
        else:
            cv2.drawContours(holes_mask, [cnt], -1, 1, thickness=-1)

    outer_adj = _subpixel_edt_offset(outer_filled > 0, da_px)
    if holes_mask.any():
        # Positive tol_b shrinks holes (more solid resin); negative tol_b enlarges holes
        holes_adj = _subpixel_edt_offset(holes_mask > 0, -db_px)
        return cv2.subtract(outer_adj, holes_adj)
    return outer_adj


def _grey_level_lut(grey_level: int) -> np.ndarray:
    """Build LUT mapping anti-aliased edge pixels `1..254` into `[grey_level..255]`."""
    g = max(0, min(255, int(grey_level)))
    lut = np.arange(256, dtype=np.uint8)
    if g <= 0:
        return lut
    if g >= 255:
        lut[1:256] = 255
        return lut
    vals = np.arange(1, 255, dtype=np.float32)
    remapped = g + (vals / 255.0) * (255.0 - g)
    lut[1:255] = np.clip(np.rint(remapped), 1, 255).astype(np.uint8)
    lut[0] = 0
    lut[255] = 255
    return lut


def apply_optical_pipeline(
    img_u8: np.ndarray,
    opts: SliceOpts,
    is_bottom: bool,
    pixel_mm: tuple[float, float],
) -> np.ndarray:
    """Apply 2D dimensional & optical post-processing to a slice mask.

    Pipeline order:
    1. Bottom Tolerance Compensation (if `is_bottom` and bottom_tol != 0) else XY Tolerance (a/b).
    2. Image Blur (`2..8 px` Gaussian softening on edges when `opts.blur_px > 0`).
    3. Grey Level remapping (`0..255` brightness floor on semi-lit pixels `1..254`).
    """
    out = np.ascontiguousarray(img_u8, dtype=np.uint8)
    if not out.any():
        return out

    # 1. Dimensional tolerance compensation (anti-elephant's foot on bottom layers)
    if is_bottom and (abs(opts.bottom_tol_a_mm) > 1e-6 or abs(opts.bottom_tol_b_mm) > 1e-6):
        tol_a, tol_b = float(opts.bottom_tol_a_mm), float(opts.bottom_tol_b_mm)
    else:
        tol_a, tol_b = float(opts.xy_tol_a_mm), float(opts.xy_tol_b_mm)

    if abs(tol_a) > 1e-6 or abs(tol_b) > 1e-6:
        out = _apply_xy_tolerance(out, tol_a, tol_b, pixel_mm)

    # 2. Image Blur (Gaussian softening)
    blur_px = int(opts.blur_px)
    if blur_px >= 1:
        blur_clamped = min(16, blur_px)
        ksize = 2 * blur_clamped + 1
        sigma = max(0.5, blur_clamped * 0.45)
        out = cv2.GaussianBlur(out, (ksize, ksize), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_CONSTANT)

    # 3. Grey Level remapping (remaps AA / blurred edge values 1..254 into [grey_level..255])
    grey = int(opts.grey_level)
    if grey > 0 and (opts.aa_level > 1 or blur_px > 0 or abs(tol_a) > 1e-6 or abs(tol_b) > 1e-6):
        out = cv2.LUT(out, _grey_level_lut(grey))

    return out


# ---------------------------------------------------------------------------
# Multi-Parameter Z-Schedule & Shrinkage Compensation
# ---------------------------------------------------------------------------


def compute_z_schedule(
    z_max_mm: float,
    settings: PrintSettings,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-layer `(z_centers_mm, layer_heights_mm, exposures_s)` arrays.

    Supports:
    - Multi-Parameter Z-Height Ranges (`settings.multi_param_enabled` + `settings.height_ranges`)
      allowing variable `layer_height_mm` and `exposure_s` per Z band.
    - Z-axis Shrinkage Compensation (`settings.shrinkage_pct[2] / 100.0`).
    - Bottom exposure and linear/cubic transition-layer exposure ramp.
    """
    sz = max(0.1, float(settings.shrinkage_pct[2]) / 100.0)
    z_top = max(0.0, float(z_max_mm) * sz)
    base_lh = max(0.005, float(settings.layer_height_mm))
    if z_top <= 1e-6:
        return (
            np.array([0.5 * base_lh], dtype=np.float32),
            np.array([base_lh], dtype=np.float32),
            np.array([float(settings.bottom_exposure_s)], dtype=np.float32),
        )

    z_centers: list[float] = []
    l_heights: list[float] = []
    exposures: list[float] = []

    z_cur = 0.0
    idx = 0
    n_bot = max(0, int(settings.bottom_layer_count))
    n_trans = max(0, int(settings.transition_layer_count))
    max_layers = 200_000

    while z_cur < z_top - 1e-7 and idx < max_layers:
        eff = settings.effective_for_z(z_cur + 1e-6)
        lh = max(0.005, float(eff.get("layer_height_mm", base_lh)))
        z_mid = z_cur + 0.5 * lh

        # Re-check effective exposure at layer midpoint
        eff_mid = settings.effective_for_z(z_mid)
        normal_exp = float(eff_mid.get("exposure_s", settings.exposure_s))
        bot_exp = float(eff_mid.get("bottom_exposure_s", settings.bottom_exposure_s))

        if idx < n_bot:
            exp = bot_exp
        elif idx < n_bot + n_trans and n_trans > 0:
            t = (idx - n_bot + 1) / (n_trans + 1)
            if settings.transition_type == "cubic":
                t = 1.0 - (1.0 - t) ** 3
            exp = bot_exp + (normal_exp - bot_exp) * t
        else:
            exp = normal_exp

        z_centers.append(z_mid)
        l_heights.append(lh)
        exposures.append(exp)
        z_cur += lh
        idx += 1

    return (
        np.asarray(z_centers, dtype=np.float32),
        np.asarray(l_heights, dtype=np.float32),
        np.asarray(exposures, dtype=np.float32),
    )


# ---------------------------------------------------------------------------
# Full Plate Slicing Orchestrator
# ---------------------------------------------------------------------------


def _scale_verts_shrinkage(verts: np.ndarray, shrinkage_pct: tuple[float, float, float]) -> np.ndarray:
    sx, sy, sz = (float(s) / 100.0 for s in shrinkage_pct)
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6 and abs(sz - 1.0) < 1e-6:
        return np.asarray(verts, dtype=np.float64)
    out = np.asarray(verts, dtype=np.float64).copy()
    out[:, 0] *= sx
    out[:, 1] *= sy
    out[:, 2] *= sz
    return out


class _PreparedSliceObject:
    def __init__(self, inp: SliceInput, shrinkage_pct: tuple[float, float, float]) -> None:
        from slicer.algorithms.core import _Prepared

        self.inp = inp
        V = _scale_verts_shrinkage(inp.verts, shrinkage_pct)
        F = np.asarray(inp.faces, dtype=np.int64)
        self.verts = V
        self.faces = F
        self.main = _Prepared(V, F, nonzero=inp.consistent_winding)
        self.hollow_grid: SDFHollowGrid | None = None
        self.negatives = [
            _Prepared(_scale_verts_shrinkage(nv, shrinkage_pct), np.asarray(nf, dtype=np.int64))
            for nv, nf in inp.negatives
            if len(nf)
        ]

    @property
    def has_modifiers(self) -> bool:
        return self.hollow_grid is not None or bool(self.inp.holes) or bool(self.negatives)


def slice_plate(
    inputs: list[SliceInput],
    z_heights: np.ndarray,
    res_xy: tuple[int, int],
    pixel_mm: tuple[float, float],
    opts: SliceOpts,
    progress_cb: ProgressCallback | None = None,
    cancel_flag: CancelFlag | None = None,
    *,
    layer_heights: np.ndarray | None = None,
    exposures: np.ndarray | None = None,
    detect_islands_flag: bool = True,
    workers: int | None = None,
) -> SliceResult:
    """Slice a build plate with all modifiers, optical pipeline, and island analysis."""
    from slicer.algorithms.core import rasterize_layer

    t0 = time.perf_counter()
    W, H = int(res_xy[0]), int(res_xy[1])
    px, py = float(pixel_mm[0]), float(pixel_mm[1])
    z_arr = np.asarray(z_heights, dtype=np.float32).reshape(-1)
    n_layers = len(z_arr)
    if n_layers == 0:
        return SliceResult(
            layers=[],
            res_xy=(W, H),
            pixel_mm=(px, py),
            crop=(0, 0, 0, 0),
            layer_height_mm=0.05,
            z_heights_mm=[],
            backend="python-hybrid",
            elapsed_s=0.0,
        )

    # Derive per-layer heights if caller passed uniform z_heights without layer_heights
    if layer_heights is not None and len(layer_heights) == n_layers:
        lh_arr = np.asarray(layer_heights, dtype=np.float32)
    elif n_layers >= 2:
        diffs = np.diff(z_arr)
        lh_arr = np.empty(n_layers, dtype=np.float32)
        lh_arr[:-1] = diffs
        lh_arr[-1] = diffs[-1]
    else:
        lh_arr = np.array([max(0.01, float(z_arr[0]) * 2.0)], dtype=np.float32)

    exp_arr = np.asarray(exposures, dtype=np.float32) if (exposures is not None and len(exposures) == n_layers) else None

    objs = [_PreparedSliceObject(inp, opts.shrinkage_pct) for inp in inputs if len(inp.faces) > 0]
    if not objs:
        return SliceResult(
            layers=[],
            res_xy=(W, H),
            pixel_mm=(px, py),
            crop=(0, 0, 0, 0),
            layer_height_mm=float(lh_arr[0]),
            z_heights_mm=z_arr.tolist(),
            backend="python-hybrid",
            elapsed_s=time.perf_counter() - t0,
        )

    # Build cavities of the hollowed objects
    for idx_o, obj in enumerate(objs):
        if cancel_flag is not None and cancel_flag.is_set():
            raise RuntimeError("Slicing cancelled")
        if obj.inp.hollow_mode != "none" and obj.inp.hollow_wall_mm > 0.0:
            if progress_cb is not None:
                progress_cb(0.05 * (idx_o + 1) / len(objs), f"Building 3D hollow SDF ({obj.inp.node_id})")
            obj.hollow_grid = build_sdf_hollow(
                obj.verts,
                obj.faces,
                wall_mm=float(obj.inp.hollow_wall_mm),
                mode=obj.inp.hollow_mode,  # type: ignore[arg-type]
                voxel_mm=float(obj.inp.hollow_voxel_mm),
                keep_main_cavity=bool(obj.inp.hollow_keep_main),
                consistent_winding=obj.inp.consistent_winding,
                cancel_flag=cancel_flag,
            )

    # Compute global plate bounding crop with safety margin for tolerance + blur + outer hollow
    xy_all = np.concatenate([o.verts[:, :2] for o in objs], axis=0)
    xy_min = xy_all.min(axis=0)
    xy_max = xy_all.max(axis=0)
    max_tol_mm = max(
        0.0,
        abs(opts.xy_tol_a_mm),
        abs(opts.xy_tol_b_mm),
        abs(opts.bottom_tol_a_mm),
        abs(opts.bottom_tol_b_mm),
        max((o.inp.hollow_wall_mm if o.inp.hollow_mode == "outer" else 0.0) for o in objs),
    )
    pad_px = int(math.ceil(max_tol_mm / max(min(px, py), 1e-6))) + int(opts.blur_px) + 4

    c0 = max(0, int(math.floor(xy_min[0] / px + W / 2.0)) - pad_px)
    c1 = min(W, int(math.ceil(xy_max[0] / px + W / 2.0)) + pad_px)
    r0 = max(0, int(math.floor(H / 2.0 - xy_max[1] / py)) - pad_px)
    r1 = min(H, int(math.ceil(H / 2.0 - xy_min[1] / py)) + pad_px)
    if c1 <= c0 or r1 <= r0:
        return SliceResult(
            layers=[],
            res_xy=(W, H),
            pixel_mm=(px, py),
            crop=(0, 0, 0, 0),
            layer_height_mm=float(lh_arr[0]),
            z_heights_mm=z_arr.tolist(),
            backend="python-hybrid",
            elapsed_s=time.perf_counter() - t0,
        )

    cw, ch = c1 - c0, r1 - r0
    origin_mm = ((c0 - W / 2.0) * px, (H / 2.0 - r0) * py)
    safe_aa = max(1, min(16, int(opts.aa_level)))

    def to_px(seg: np.ndarray) -> np.ndarray:
        sp = np.empty_like(seg)
        sp[..., 0] = seg[..., 0] / px + W / 2.0 - c0
        sp[..., 1] = H / 2.0 - seg[..., 1] / py - r0
        return sp

    def do_layer(i: int) -> EncodedLayer:
        if cancel_flag is not None and cancel_flag.is_set():
            raise RuntimeError("Slicing cancelled")
        z = float(z_arr[i])
        lh_i = float(lh_arr[i])
        exp_i = float(exp_arr[i]) if exp_arr is not None else None

        plain_segs = []
        special_objs: list[tuple[_PreparedSliceObject, tuple[np.ndarray, bool] | None]] = []
        for obj in objs:
            seg = obj.main.section(z)
            if len(seg):
                item = (to_px(seg), obj.main.nonzero)
                if obj.has_modifiers:
                    special_objs.append((obj, item))
                else:
                    plain_segs.append(item)
            elif obj.hollow_grid is not None and obj.hollow_grid.mode == "outer":
                special_objs.append((obj, None))

        img = rasterize_layer(plain_segs, cw, ch, safe_aa) if plain_segs else np.zeros((ch, cw), dtype=np.uint8)

        for obj, seg_item in special_objs:
            if obj.hollow_grid is not None and obj.hollow_grid.mode == "outer":
                oi = obj.hollow_grid.slice_outer_mask(z, cw, ch, origin_mm, px, py, aa=safe_aa)
                if oi is None:
                    continue
            elif seg_item is not None:
                oi = rasterize_layer([seg_item], cw, ch, safe_aa)
            else:
                continue

            if obj.hollow_grid is not None:
                cav = obj.hollow_grid.slice_cavity_mask(
                    z, cw, ch, origin_mm, px, py, infill=obj.inp.infill, aa=safe_aa
                )
                if cav is not None:
                    cv2.subtract(oi, cav, dst=oi)

            for neg in obj.negatives:
                nseg = neg.section(z)
                if len(nseg):
                    cv2.subtract(oi, rasterize_layer([(to_px(nseg), neg.nonzero)], cw, ch, safe_aa), dst=oi)

            if obj.inp.holes:
                subtract_hole_specs_2d(oi, obj.inp.holes, z, origin_mm, px, py)

            np.maximum(img, oi, out=img)

        # Apply the optical & dimensional pipeline
        is_bottom = i < int(opts.bottom_layer_count)
        img = apply_optical_pipeline(img, opts, is_bottom=is_bottom, pixel_mm=(px, py))

        # Tight-crop RLE + zlib encode
        payload, (lx0, ly0, lw, lh_px), lit_px = encode_layer_rle(img)
        if lw == 0 or lh_px == 0:
            layer_crop = (0, 0, 0, 0)
        else:
            layer_crop = (int(c0 + lx0), int(r0 + ly0), int(lw), int(lh_px))

        return EncodedLayer(
            layer_index=i,
            z_mm=z,
            crop=layer_crop,
            data_zlib=payload,
            lit_px=lit_px,
            encoding="rle_u8_zlib",
            layer_height_mm=lh_i,
            exposure_s=exp_i,
        )

    n_workers = workers if workers is not None else max(1, min(4, (os.cpu_count() or 2)))
    encoded: list[EncodedLayer | None] = [None] * n_layers
    done_cnt = 0
    if n_workers <= 1 or n_layers <= 4:
        for i in range(n_layers):
            encoded[i] = do_layer(i)
            done_cnt += 1
            if progress_cb is not None:
                progress_cb(0.05 + 0.80 * (done_cnt / n_layers), f"Sliced {done_cnt}/{n_layers}")
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futs = [pool.submit(do_layer, i) for i in range(n_layers)]
            for fut in as_completed(futs):
                layer = fut.result()
                encoded[layer.layer_index] = layer
                done_cnt += 1
                if progress_cb is not None and (done_cnt % 8 == 0 or done_cnt == n_layers):
                    progress_cb(0.05 + 0.80 * (done_cnt / n_layers), f"Sliced {done_cnt}/{n_layers}")

    layers_final = [l for l in encoded if l is not None]

    # Compute tight global union crop across all non-empty layers
    non_empty = [l.crop for l in layers_final if l.crop[2] > 0 and l.crop[3] > 0]
    if non_empty:
        ux0 = min(c[0] for c in non_empty)
        uy0 = min(c[1] for c in non_empty)
        ux1 = max(c[0] + c[2] for c in non_empty)
        uy1 = max(c[1] + c[3] for c in non_empty)
        global_crop = (int(ux0), int(uy0), int(ux1 - ux0), int(uy1 - uy0))
    else:
        global_crop = (0, 0, 0, 0)

    # Post-slice island detection
    islands = []
    if detect_islands_flag and len(layers_final) >= 2:
        islands = scan_islands(
            layers_final,
            (W, H),
            (px, py),
            progress_cb=(lambda f, m: progress_cb(0.85 + 0.15 * f, m)) if progress_cb else None,
            cancel_flag=cancel_flag,
        )

    vol_ml = sum(l.lit_px * px * py * l.layer_height_mm for l in layers_final) / 1000.0
    est = EstimateInfo(
        layer_count=len(layers_final),
        height_mm=round(float(z_arr[-1] + 0.5 * lh_arr[-1]), 3),
        total_volume_ml=round(vol_ml, 4),
        island_count=len(islands),
        island_danger=sum(hit.dangerous for hit in islands),
    )

    if progress_cb is not None:
        progress_cb(1.0, "Slicing complete")

    return SliceResult(
        layers=layers_final,
        res_xy=(W, H),
        pixel_mm=(px, py),
        crop=global_crop,
        layer_height_mm=float(lh_arr[0]),
        z_heights_mm=[float(z) for z in z_arr.tolist()],
        islands=islands,
        estimate=est,
        backend="python-hybrid",
        elapsed_s=round(time.perf_counter() - t0, 4),
    )
