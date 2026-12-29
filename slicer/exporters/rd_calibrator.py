"""Custom Printer R&D Calibration Suite.

Provides full-resolution MSLA LCD diagnostic test patterns and a parametric
R_E_R_F (Resin Exposure Range Finder) multi-zone calibration plate generator
producing both slice-ready `EncodedLayer` stacks (directly exportable to `.goo`,
`.sl1s`, `.pwmb`, or `png_stack`) and optional 3D calibration meshes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
import math
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from slicer.model.contracts import EncodedLayer, PrinterProfile, PrintSettings
from slicer.model.slice_data import decode_encoded_layer, encode_layer_image


class LCDPattern(StrEnum):
    """Supported full-resolution LCD optical/electrical test patterns."""

    CHECKERBOARD = "checkerboard"
    PIXEL_GRID = "pixel_grid"
    GRADIENT_16 = "gradient_16"
    EXPOSURE_BARS = "exposure_bars"
    BORDER_ALIGNMENT = "border_alignment"
    WHITE_FULL = "white_full"
    BLACK_FULL = "black_full"


SUPPORTED_PATTERNS: tuple[str, ...] = tuple(p.value for p in LCDPattern)


def generate_lcd_test_pattern(
    res_xy: tuple[int, int],
    pattern: str | LCDPattern,
    *,
    cell_px: int = 32,
    border_px: int = 8,
    bars: int = 8,
) -> NDArray[np.uint8]:
    """Generate a full-resolution `(res_y, res_x)` uint8 LCD test mask.

    Patterns:
    - `checkerboard`: alternating 0/255 squares of size `cell_px`
    - `pixel_grid`: 1-px white grid lines every `cell_px` + center crosshair + corner markers
    - `gradient_16`: 16 vertical grayscale bands stepping evenly `0, 17, 34, ..., 255`
    - `exposure_bars`: multi-frequency resolution line-pairs (1/2/4/8 px) + solid blocks
    - `border_alignment`: bright perimeter frame, corner L-brackets, center cross, asymmetric TL marker
    - `white_full`: full-frame 255 (UV uniformity / vat clean)
    - `black_full`: full-frame 0 (light-leak / contrast check)
    """
    w, h = int(res_xy[0]), int(res_xy[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid LCD resolution: {res_xy}")

    pat = str(pattern.value if isinstance(pattern, LCDPattern) else pattern).strip().lower()
    cell = max(2, int(cell_px))
    bpx = max(1, min(int(border_px), min(w, h) // 4))

    if pat == LCDPattern.WHITE_FULL:
        return np.full((h, w), 255, dtype=np.uint8)

    if pat == LCDPattern.BLACK_FULL:
        return np.zeros((h, w), dtype=np.uint8)

    if pat == LCDPattern.CHECKERBOARD:
        yy = (np.arange(h, dtype=np.int32) // cell)[:, None]
        xx = (np.arange(w, dtype=np.int32) // cell)[None, :]
        return np.where(((xx + yy) & 1) == 0, np.uint8(255), np.uint8(0))

    if pat == LCDPattern.PIXEL_GRID:
        img = np.zeros((h, w), dtype=np.uint8)
        img[::cell, :] = 255
        img[:, ::cell] = 255
        img[-1, :] = 255
        img[:, -1] = 255
        # Center crosshair (3 px wide)
        cy, cx = h // 2, w // 2
        img[max(0, cy - 1) : min(h, cy + 2), :] = 255
        img[:, max(0, cx - 1) : min(w, cx + 2)] = 255
        return img

    if pat == LCDPattern.GRADIENT_16:
        cols = np.arange(w, dtype=np.int64)
        band = np.minimum(15, (cols * 16) // w)
        row = ((band << 4) | band).astype(np.uint8)  # exact 0, 17, 34, ..., 255
        return np.broadcast_to(row[None, :], (h, w)).copy()

    if pat == LCDPattern.EXPOSURE_BARS:
        img = np.zeros((h, w), dtype=np.uint8)
        n_bars = max(2, int(bars))
        margin_x = max(2, w // 32)
        margin_y = max(2, h // 16)
        usable_w = max(1, w - 2 * margin_x)
        usable_h = max(1, h - 2 * margin_y)
        slot_w = max(1, usable_w // n_bars)
        # Upper half: alternating line-pair pitches (1, 2, 3, 4, 6, 8, ...)
        # Lower half: solid intensity steps across bars
        mid_y = margin_y + usable_h // 2
        pitches = [1, 2, 3, 4, 6, 8, 12, 16]
        for idx in range(n_bars):
            x0 = margin_x + idx * slot_w
            x1 = min(w - margin_x, x0 + max(1, slot_w - max(2, slot_w // 10)))
            pitch = pitches[idx % len(pitches)]
            # Horizontal line-pairs in top half
            ys = np.arange(margin_y, mid_y - max(2, usable_h // 20))
            if ys.size > 0 and x1 > x0:
                mask_y = ((ys - margin_y) // pitch) % 2 == 0
                img[ys[mask_y], x0:x1] = 255
            # Solid brightness bar in lower half
            y_lo = mid_y + max(2, usable_h // 20)
            y_hi = h - margin_y
            if y_hi > y_lo and x1 > x0:
                intensity = int(round((idx + 1) * 255.0 / n_bars))
                img[y_lo:y_hi, x0:x1] = np.uint8(max(1, min(255, intensity)))
        return img

    if pat == LCDPattern.BORDER_ALIGNMENT:
        img = np.zeros((h, w), dtype=np.uint8)
        # Perimeter border
        img[:bpx, :] = 255
        img[-bpx:, :] = 255
        img[:, :bpx] = 255
        img[:, -bpx:] = 255
        # Center cross
        cy, cx = h // 2, w // 2
        arm = max(8, min(w, h) // 10)
        t = max(1, bpx // 2)
        img[max(0, cy - t) : min(h, cy + t + 1), max(0, cx - arm) : min(w, cx + arm)] = 255
        img[max(0, cy - arm) : min(h, cy + arm), max(0, cx - t) : min(w, cx + t + 1)] = 255
        # Asymmetric Top-Left orientation marker (solid square inset) so X/Y mirror is obvious
        sq = max(bpx * 2, min(w, h) // 16)
        inset = bpx * 2
        if inset + sq < min(w, h):
            img[inset : inset + sq, inset : inset + sq] = 255
        return img

    raise ValueError(
        f"Unknown LCD test pattern {pattern!r}. Supported: {', '.join(SUPPORTED_PATTERNS)}"
    )


# ---------------------------------------------------------------------------
# R_E_R_F Multi-Zone Exposure Calibration Plate Generator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RERFZone:
    """Metadata for a single exposure zone on an R_E_R_F calibration plate."""

    index: int  # 1-based zone index
    row: int
    col: int
    exposure_s: float
    bbox_px: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    bbox_mm: tuple[float, float, float, float]  # (x0, y0, x1, y1)


@dataclass
class RERFPlateResult:
    """Ready-to-export R_E_R_F calibration plate (directly usable as `slice_stack`)."""

    layers: list[EncodedLayer]
    res_xy: tuple[int, int]
    pixel_mm: tuple[float, float]
    layer_height_mm: float
    zones: list[RERFZone]
    recommended_settings: PrintSettings
    mesh_verts: NDArray[np.float32] | None = None
    mesh_faces: NDArray[np.uint32] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    def get_layer_image(self, idx: int) -> NDArray[np.uint8]:
        """Decode layer `idx` into full-resolution `(res_y, res_x)` uint8 array."""
        return decode_encoded_layer(self.layers[idx], self.res_xy)


def _grid_dims(count: int, aspect_w_over_h: float) -> tuple[int, int]:
    """Choose balanced `(cols, rows)` layout matching build plate aspect ratio."""
    if count == 8 and aspect_w_over_h >= 1.0:
        return 4, 2
    if count == 8:
        return 2, 4
    best = (count, 1)
    best_err = float("inf")
    for cols in range(1, count + 1):
        rows = math.ceil(count / cols)
        if cols * rows - count > max(1, rows):
            continue
        ratio = cols / rows
        err = abs(math.log(max(1e-3, ratio / max(1e-3, aspect_w_over_h)))) + 0.15 * (cols * rows - count)
        if err < best_err:
            best_err = err
            best = (cols, rows)
    return best


def _draw_zone_pad(
    canvas: NDArray[np.uint8],
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    *,
    chamfer: int = 3,
    val: int = 255,
) -> None:
    """Draw a chamfered rectangular calibration pad."""
    c = max(0, min(chamfer, (x1 - x0) // 6, (y1 - y0) // 6))
    pts = np.array(
        [
            [x0 + c, y0],
            [x1 - 1 - c, y0],
            [x1 - 1, y0 + c],
            [x1 - 1, y1 - 1 - c],
            [x1 - 1 - c, y1 - 1],
            [x0 + c, y1 - 1],
            [x0, y1 - 1 - c],
            [x0, y0 + c],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts], color=int(val))


def _render_rerf_zone_features(
    zone_base: NDArray[np.uint8],
    zone_features: NDArray[np.uint8],
    zone_label: NDArray[np.uint8],
    zone: RERFZone,
    pixel_mm: tuple[float, float],
) -> None:
    """Render base pad, pin/hole/bar calibration features, and embossed label for one zone."""
    x0, y0, x1, y1 = zone.bbox_px
    zw = x1 - x0
    zh = y1 - y0
    if zw < 8 or zh < 8:
        zone_base[y0:y1, x0:x1] = 255
        zone_features[y0:y1, x0:x1] = 255
        return

    px_mm, py_mm = pixel_mm
    chamfer = max(2, min(zw, zh) // 14)

    # 1. Base pad (solid chamfered plate)
    _draw_zone_pad(zone_base, x0, y0, x1, y1, chamfer=chamfer, val=255)

    # 2. Calibration feature layer:
    #    Left half: recessed holes + solid block; Right half: positive pins + resolution slots
    pad = max(2, min(zw, zh) // 12)
    fx0, fy0 = x0 + pad, y0 + pad
    fx1, fy1 = x1 - pad, y1 - pad
    fw, fh = max(1, fx1 - fx0), max(1, fy1 - fy0)

    # Left-top block with negative holes (0.3, 0.5, 0.7, 1.0 mm)
    blk_x1 = fx0 + fw // 2 - max(1, pad // 2)
    blk_y1 = fy0 + fh // 2 - max(1, pad // 2)
    if blk_x1 > fx0 + 2 and blk_y1 > fy0 + 2:
        zone_features[fy0:blk_y1, fx0:blk_x1] = 255
        diam_mm_list = (0.3, 0.5, 0.7, 1.0)
        step_x = max(1, (blk_x1 - fx0) // (len(diam_mm_list) + 1))
        cy = (fy0 + blk_y1) // 2
        for k, d_mm in enumerate(diam_mm_list, start=1):
            r_px = max(1, int(round((0.5 * d_mm) / max(1e-4, px_mm))))
            r_px = min(r_px, max(1, (blk_y1 - fy0) // 3))
            cx = fx0 + k * step_x
            if cx - r_px >= fx0 and cx + r_px < blk_x1:
                cv2.circle(zone_features, (cx, cy), r_px, 0, thickness=-1)

    # Right-top positive pins (0.3, 0.5, 0.7, 1.0 mm)
    pin_x0 = fx0 + fw // 2 + max(1, pad // 2)
    if fx1 > pin_x0 + 2 and blk_y1 > fy0 + 2:
        diam_mm_list = (0.3, 0.5, 0.7, 1.0)
        step_x = max(1, (fx1 - pin_x0) // (len(diam_mm_list) + 1))
        cy = (fy0 + blk_y1) // 2
        for k, d_mm in enumerate(diam_mm_list, start=1):
            r_px = max(1, int(round((0.5 * d_mm) / max(1e-4, px_mm))))
            r_px = min(r_px, max(1, (blk_y1 - fy0) // 3))
            cx = pin_x0 + k * step_x
            if cx - r_px >= pin_x0 and cx + r_px < fx1:
                cv2.circle(zone_features, (cx, cy), r_px, 255, thickness=-1)

    # Bottom half: fine positive resolution bars (widths 1..5 px scaled to pixel pitch)
    bar_y0 = fy0 + fh // 2 + max(1, pad // 2)
    bar_y1 = fy1
    if bar_y1 > bar_y0 + 2 and fw > 6:
        n_bars = 5
        bar_h = max(1, (bar_y1 - bar_y0) // (n_bars * 2))
        for b in range(n_bars):
            by0 = bar_y0 + b * (bar_h * 2)
            by1 = min(bar_y1, by0 + max(1, bar_h))
            bw = max(2, int(fw * (0.45 + 0.1 * b)))
            zone_features[by0:by1, fx0 : min(fx1, fx0 + bw)] = 255

    # 3. Embossed label layer: zone number & exposure value
    label_text = f"{zone.index}:{zone.exposure_s:.2f}s"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.25, min(2.0, (zw * 0.72) / max(1.0, len(label_text) * 18.0)))
    thickness = max(1, int(round(scale * 2.0)))
    (tw, th), _ = cv2.getTextSize(label_text, font, scale, thickness)
    tx = x0 + max(1, (zw - tw) // 2)
    ty = y0 + max(th + 1, (zh + th) // 2)
    cv2.putText(zone_label, label_text, (tx, ty), font, scale, 255, thickness, cv2.LINE_AA)


def _build_rerf_box_mesh(
    zones: list[RERFZone],
    total_height_mm: float,
) -> tuple[NDArray[np.float32], NDArray[np.uint32]]:
    """Build a lightweight multi-zone 3D box mesh `(verts, faces)` for viewport/slicing."""
    verts_list: list[list[float]] = []
    faces_list: list[list[int]] = []
    h = float(total_height_mm)

    for z in zones:
        x0, y0, x1, y1 = z.bbox_mm
        base = len(verts_list)
        verts_list.extend(
            [
                [x0, y0, 0.0],
                [x1, y0, 0.0],
                [x1, y1, 0.0],
                [x0, y1, 0.0],
                [x0, y0, h],
                [x1, y0, h],
                [x1, y1, h],
                [x0, y1, h],
            ]
        )
        # 12 outward-facing triangles for an axis-aligned box
        box_tris = (
            (0, 2, 1), (0, 3, 2),  # bottom (-Z)
            (4, 5, 6), (4, 6, 7),  # top (+Z)
            (0, 1, 5), (0, 5, 4),  # front (-Y)
            (2, 3, 7), (2, 7, 6),  # back (+Y)
            (0, 4, 7), (0, 7, 3),  # left (-X)
            (1, 2, 6), (1, 6, 5),  # right (+X)
        )
        for a, b, c in box_tris:
            faces_list.append([base + a, base + b, base + c])

    return (
        np.asarray(verts_list, dtype=np.float32),
        np.asarray(faces_list, dtype=np.uint32),
    )


def generate_rerf_plate(
    printer: PrinterProfile,
    base_exposure_s: float = 1.5,
    step_s: float = 0.25,
    count: int = 8,
    *,
    layer_height_mm: float = 0.05,
    total_height_mm: float = 2.0,
    bottom_layers: int = 4,
    bottom_exposure_s: float = 25.0,
    margin_pct: float = 0.06,
    gap_pct: float = 0.03,
    include_mesh: bool = False,
) -> RERFPlateResult:
    """Generate a ready-to-export multi-zone R_E_R_F exposure calibration plate.

    Divides `printer.res_xy` into `count` zones with exposures
    `base_exposure_s + k * step_s` (`k = 0..count-1`), renders crisp pixel-accurate
    base pads, positive pins, negative holes, resolution bars, and embossed zone labels
    into a tight-cropped `EncodedLayer` stack compatible with all `slicer` exporters.
    """
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if base_exposure_s <= 0.0:
        raise ValueError(f"base_exposure_s must be > 0, got {base_exposure_s}")
    if layer_height_mm <= 0.0 or total_height_mm <= 0.0:
        raise ValueError("layer_height_mm and total_height_mm must be > 0")

    w, h = printer.res_xy
    px_mm, py_mm = printer.pixel_mm
    cols, rows = _grid_dims(count, printer.size_x_mm / max(1e-3, printer.size_y_mm))

    mx = max(2, int(round(w * margin_pct)))
    my = max(2, int(round(h * margin_pct)))
    gx = max(2, int(round(w * gap_pct)))
    gy = max(2, int(round(h * gap_pct)))

    usable_w = max(cols * 4, w - 2 * mx - gx * (cols - 1))
    usable_h = max(rows * 4, h - 2 * my - gy * (rows - 1))
    cell_w = max(4, usable_w // cols)
    cell_h = max(4, usable_h // rows)

    zones: list[RERFZone] = []
    for k in range(count):
        r = k // cols
        c = k % cols
        x0 = mx + c * (cell_w + gx)
        y0 = my + r * (cell_h + gy)
        x1 = min(w - mx, x0 + cell_w)
        y1 = min(h - my, y0 + cell_h)
        zones.append(
            RERFZone(
                index=k + 1,
                row=r,
                col=c,
                exposure_s=round(float(base_exposure_s) + k * float(step_s), 4),
                bbox_px=(x0, y0, x1, y1),
                bbox_mm=(
                    round(x0 * px_mm, 3),
                    round(y0 * py_mm, 3),
                    round(x1 * px_mm, 3),
                    round(y1 * py_mm, 3),
                ),
            )
        )

    # Pre-render the 3 Z-section bitmaps once (fast even at 8K-16K!)
    img_base = np.zeros((h, w), dtype=np.uint8)
    img_features = np.zeros((h, w), dtype=np.uint8)
    img_labels = np.zeros((h, w), dtype=np.uint8)
    for z in zones:
        _render_rerf_zone_features(img_base, img_features, img_labels, z, (px_mm, py_mm))

    # Composite layers:
    # - 0..35% height: solid chamfered base pad
    # - 35%..80% height: base pad border + pins/holes/bars
    # - 80%..100% height: base pad + embossed exposure label
    n_layers = max(bottom_layers + 2, int(round(total_height_mm / layer_height_mm)))
    base_end = max(bottom_layers, int(round(n_layers * 0.35)))
    feat_end = max(base_end + 1, int(round(n_layers * 0.80)))

    img_mid = img_features
    img_top = np.maximum(img_features, img_labels)

    enc_base_template = encode_layer_image(img_base, 0, layer_height_mm, layer_height_mm, compress_level=1)
    enc_mid_template = encode_layer_image(img_mid, 0, layer_height_mm, layer_height_mm, compress_level=1)
    enc_top_template = encode_layer_image(img_top, 0, layer_height_mm, layer_height_mm, compress_level=1)

    layers: list[EncodedLayer] = []
    for i in range(n_layers):
        z_mm = round((i + 1) * layer_height_mm, 5)
        if i < base_end:
            tpl = enc_base_template
        elif i < feat_end:
            tpl = enc_mid_template
        else:
            tpl = enc_top_template

        layers.append(
            EncodedLayer(
                layer_index=i,
                z_mm=z_mm,
                crop=tpl.crop,
                data_zlib=tpl.data_zlib,
                lit_px=tpl.lit_px,
                encoding=tpl.encoding,
                layer_height_mm=float(layer_height_mm),
                exposure_s=None,
            )
        )

    settings = PrintSettings(
        name=f"RERF {base_exposure_s:.2f}s +{step_s:.2f}s x{count}",
        layer_height_mm=float(layer_height_mm),
        bottom_layer_count=int(bottom_layers),
        bottom_exposure_s=float(bottom_exposure_s),
        transition_layer_count=0,
        exposure_s=float(base_exposure_s),
    )

    verts, faces = _build_rerf_box_mesh(zones, total_height_mm) if include_mesh else (None, None)

    return RERFPlateResult(
        layers=layers,
        res_xy=(w, h),
        pixel_mm=(px_mm, py_mm),
        layer_height_mm=float(layer_height_mm),
        zones=zones,
        recommended_settings=settings,
        mesh_verts=verts,
        mesh_faces=faces,
        metadata={
            "kind": "rerf_plate",
            "base_exposure_s": float(base_exposure_s),
            "step_s": float(step_s),
            "zone_count": count,
            "grid_cols_rows": [cols, rows],
            "total_height_mm": float(total_height_mm),
        },
    )
