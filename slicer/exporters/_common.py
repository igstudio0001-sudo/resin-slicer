"""Shared helpers for slicer print-file exporters.

Adapts any `SliceStack` / `SliceResult` / `Sequence[EncodedLayer]` / raw ndarray
sequence into full-resolution uint8 layer masks, computes per-layer exposure,
TSMC motion, rest times, PWM, and print estimates, and renders printer previews.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from slicer.exporters.contracts import ExportRequest
from slicer.model.contracts import (
    CancelFlag,
    EncodedLayer,
    EstimateInfo,
    PrinterProfile,
    PrintSettings,
    ProgressCallback,
    ResinProfile,
)
from slicer.model.slice_data import decode_encoded_layer


class ExportCancelledError(RuntimeError):
    """Raised when an export operation is cancelled via `CancelFlag`."""


def check_cancelled(cancel_flag: CancelFlag | None) -> None:
    """Raise `ExportCancelledError` if cancellation was requested."""
    if cancel_flag is not None and cancel_flag.is_set():
        raise ExportCancelledError("Export cancelled by user")


def report_progress(
    progress_cb: ProgressCallback | None,
    fraction: float,
    message: str,
) -> None:
    """Safely invoke progress callback with clamped `[0.0, 1.0]` fraction."""
    if progress_cb is not None:
        progress_cb(max(0.0, min(1.0, float(fraction))), message)


# ---------------------------------------------------------------------------
# Layers of a SliceStack / SliceResult / Plain Sequence
# ---------------------------------------------------------------------------


def get_layer_count(slice_stack: Any) -> int:
    """Return total number of layers in a SliceStack, SliceResult, or sequence."""
    if slice_stack is None:
        return 0
    if hasattr(slice_stack, "layers"):
        return len(slice_stack.layers)
    if isinstance(slice_stack, Sequence):
        return len(slice_stack)
    return len(slice_stack)


def get_layer_meta(
    slice_stack: Any,
    idx: int,
    settings: PrintSettings,
) -> tuple[float, float, float | None]:
    """Return `(z_mm, layer_height_mm, exposure_override_s)` for layer `idx`."""
    default_h = float(settings.layer_height_mm)
    layer_obj = None
    if hasattr(slice_stack, "layers"):
        layer_obj = slice_stack.layers[idx]
    elif isinstance(slice_stack, Sequence):
        layer_obj = slice_stack[idx]

    if isinstance(layer_obj, EncodedLayer):
        h = float(layer_obj.layer_height_mm) if layer_obj.layer_height_mm > 0 else default_h
        z = float(layer_obj.z_mm)
        return z, h, layer_obj.exposure_s

    z_heights = getattr(slice_stack, "z_heights_mm", None)
    layer_heights = getattr(slice_stack, "layer_heights_mm", None)
    h = float(layer_heights[idx]) if layer_heights is not None and idx < len(layer_heights) else default_h
    if z_heights is not None and idx < len(z_heights):
        z = float(z_heights[idx])
    else:
        z = (idx + 1) * h
    return z, h, None


def get_layer_image(
    slice_stack: Any,
    idx: int,
    res_xy: tuple[int, int],
) -> NDArray[np.uint8]:
    """Retrieve full-resolution `(res_y, res_x)` uint8 image for layer `idx`."""
    res_x, res_y = int(res_xy[0]), int(res_xy[1])

    if hasattr(slice_stack, "get_layer_image"):
        img = np.asarray(slice_stack.get_layer_image(idx), dtype=np.uint8)
    else:
        item = slice_stack.layers[idx] if hasattr(slice_stack, "layers") else slice_stack[idx]
        if isinstance(item, EncodedLayer):
            img = decode_encoded_layer(item, (res_x, res_y))
        elif isinstance(item, np.ndarray):
            img = np.asarray(item, dtype=np.uint8)
        else:
            raise TypeError(f"Unsupported layer object at index {idx}: {type(item).__name__}")

    if img.ndim == 3:
        img = img[..., 0]
    if img.shape != (res_y, res_x):
        raise ValueError(
            f"Layer {idx} shape {img.shape} does not match printer resolution {(res_y, res_x)}"
        )
    return np.ascontiguousarray(img, dtype=np.uint8)


# ---------------------------------------------------------------------------
# Per-Layer Print Parameters (TSMC, Transitions, Z-Ranges, Rest Times)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerParams:
    """Resolved print parameters for a single layer."""

    index: int
    z_mm: float
    layer_height_mm: float
    exposure_s: float
    pwm: int
    is_bottom: bool
    is_transition: bool

    # Wait / rest times (seconds)
    wait_mode: str
    rest_before_lift_s: float
    rest_after_lift_s: float
    rest_after_retract_s: float
    light_off_delay_s: float

    # TSMC stage 1 & stage 2 (mm and mm/min)
    lift_dist_1_mm: float
    lift_dist_2_mm: float
    lift_speed_1_mm_m: float
    lift_speed_2_mm_m: float
    retract_dist_1_mm: float
    retract_dist_2_mm: float
    retract_speed_1_mm_m: float
    retract_speed_2_mm_m: float

    @property
    def total_lift_mm(self) -> float:
        return self.lift_dist_1_mm + self.lift_dist_2_mm

    @property
    def total_retract_mm(self) -> float:
        return self.retract_dist_1_mm + self.retract_dist_2_mm

    def motion_time_s(self) -> float:
        """Estimated Z-axis lift + retract + rest duration for this layer."""
        t = 0.0
        for dist, spd in (
            (self.lift_dist_1_mm, self.lift_speed_1_mm_m),
            (self.lift_dist_2_mm, self.lift_speed_2_mm_m),
            (self.retract_dist_1_mm, self.retract_speed_1_mm_m),
            (self.retract_dist_2_mm, self.retract_speed_2_mm_m),
        ):
            if dist > 0.0 and spd > 0.0:
                t += dist / (spd / 60.0)
        if self.wait_mode == "rest_time":
            t += self.rest_before_lift_s + self.rest_after_lift_s + self.rest_after_retract_s
        else:
            t = max(t, self.light_off_delay_s)
        return t

    def total_layer_time_s(self) -> float:
        return self.exposure_s + self.motion_time_s()


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _transition_factor(step: int, total: int, kind: str) -> float:
    """Return blend factor in `(0, 1)` for 1-indexed transition layer `step` of `total`."""
    t = step / float(total + 1)
    if kind == "cubic":
        # Smooth ease-out cubic from bottom exposure toward normal exposure
        return 1.0 - (1.0 - t) ** 3
    return t


def resolve_layer_params(
    layer_idx: int,
    z_mm: float,
    layer_height_mm: float,
    settings: PrintSettings,
    printer: PrinterProfile,
    exposure_override_s: float | None = None,
) -> LayerParams:
    """Compute effective exposure, PWM, TSMC, and wait parameters for a layer."""
    eff = settings.effective_for_z(z_mm)
    nb = max(0, int(eff.get("bottom_layer_count", settings.bottom_layer_count)))
    nt = max(0, int(eff.get("transition_layer_count", settings.transition_layer_count)))
    trans_type = str(eff.get("transition_type", settings.transition_type))

    bottom_exp = float(eff.get("bottom_exposure_s", settings.bottom_exposure_s))
    normal_exp = float(eff.get("exposure_s", settings.exposure_s))
    bottom_pwm = int(eff.get("bottom_pwm", settings.bottom_pwm))
    normal_pwm = int(eff.get("normal_pwm", settings.normal_pwm))
    max_pwm = max(1, min(255, int(printer.uv_pwm_max)))

    b_lift_d = tuple(eff.get("bottom_lift_dist_mm", settings.bottom_lift_dist_mm))
    b_lift_s = tuple(eff.get("bottom_lift_speed_mm_m", settings.bottom_lift_speed_mm_m))
    b_ret_d = tuple(eff.get("bottom_retract_dist_mm", settings.bottom_retract_dist_mm))
    b_ret_s = tuple(eff.get("bottom_retract_speed_mm_m", settings.bottom_retract_speed_mm_m))

    n_lift_d = tuple(eff.get("lift_dist_mm", settings.lift_dist_mm))
    n_lift_s = tuple(eff.get("lift_speed_mm_m", settings.lift_speed_mm_m))
    n_ret_d = tuple(eff.get("retract_dist_mm", settings.retract_dist_mm))
    n_ret_s = tuple(eff.get("retract_speed_mm_m", settings.retract_speed_mm_m))

    is_bottom = layer_idx < nb
    is_transition = (not is_bottom) and (nt > 0) and (layer_idx < nb + nt)

    if is_bottom:
        exp = bottom_exp
        pwm = bottom_pwm
        ld1, ld2 = float(b_lift_d[0]), float(b_lift_d[1])
        ls1, ls2 = float(b_lift_s[0]), float(b_lift_s[1])
        rd1, rd2 = float(b_ret_d[0]), float(b_ret_d[1])
        rs1, rs2 = float(b_ret_s[0]), float(b_ret_s[1])
        lod = float(eff.get("bottom_light_off_delay_s", settings.bottom_light_off_delay_s))
    elif is_transition:
        f = _transition_factor(layer_idx - nb + 1, nt, trans_type)
        exp = _lerp(bottom_exp, normal_exp, f)
        pwm = int(round(_lerp(bottom_pwm, normal_pwm, f)))
        ld1 = _lerp(float(b_lift_d[0]), float(n_lift_d[0]), f)
        ld2 = _lerp(float(b_lift_d[1]), float(n_lift_d[1]), f)
        ls1 = _lerp(float(b_lift_s[0]), float(n_lift_s[0]), f)
        ls2 = _lerp(float(b_lift_s[1]), float(n_lift_s[1]), f)
        rd1 = _lerp(float(b_ret_d[0]), float(n_ret_d[0]), f)
        rd2 = _lerp(float(b_ret_d[1]), float(n_ret_d[1]), f)
        rs1 = _lerp(float(b_ret_s[0]), float(n_ret_s[0]), f)
        rs2 = _lerp(float(b_ret_s[1]), float(n_ret_s[1]), f)
        lod = _lerp(
            float(eff.get("bottom_light_off_delay_s", settings.bottom_light_off_delay_s)),
            float(eff.get("light_off_delay_s", settings.light_off_delay_s)),
            f,
        )
    else:
        exp = normal_exp
        pwm = normal_pwm
        ld1, ld2 = float(n_lift_d[0]), float(n_lift_d[1])
        ls1, ls2 = float(n_lift_s[0]), float(n_lift_s[1])
        rd1, rd2 = float(n_ret_d[0]), float(n_ret_d[1])
        rs1, rs2 = float(n_ret_s[0]), float(n_ret_s[1])
        lod = float(eff.get("light_off_delay_s", settings.light_off_delay_s))

    if exposure_override_s is not None:
        exp = float(exposure_override_s)

    if not printer.supports_tsmc:
        ld1, ld2 = ld1 + ld2, 0.0
        rd1, rd2 = rd1 + rd2, 0.0

    pwm = max(0, min(max_pwm, int(pwm)))
    return LayerParams(
        index=layer_idx,
        z_mm=float(z_mm),
        layer_height_mm=float(layer_height_mm),
        exposure_s=float(exp),
        pwm=pwm,
        is_bottom=is_bottom,
        is_transition=is_transition,
        wait_mode=str(eff.get("wait_mode", settings.wait_mode)),
        rest_before_lift_s=float(eff.get("rest_before_lift_s", settings.rest_before_lift_s)),
        rest_after_lift_s=float(eff.get("rest_after_lift_s", settings.rest_after_lift_s)),
        rest_after_retract_s=float(eff.get("rest_after_retract_s", settings.rest_after_retract_s)),
        light_off_delay_s=lod,
        lift_dist_1_mm=ld1,
        lift_dist_2_mm=ld2,
        lift_speed_1_mm_m=ls1,
        lift_speed_2_mm_m=ls2,
        retract_dist_1_mm=rd1,
        retract_dist_2_mm=rd2,
        retract_speed_1_mm_m=rs1,
        retract_speed_2_mm_m=rs2,
    )


def compute_export_metrics(
    layer_params: Sequence[LayerParams],
    lit_counts: Sequence[int],
    printer: PrinterProfile,
    resin: ResinProfile,
    provided: EstimateInfo | None = None,
) -> EstimateInfo:
    """Compute volume (mL), weight (g), cost, height (mm), and print time (s)."""
    n = len(layer_params)
    px_mm, py_mm = printer.pixel_mm
    px_area_mm2 = px_mm * py_mm

    vol_mm3 = 0.0
    total_time_s = 0.0
    for lp, lit in zip(layer_params, lit_counts):
        vol_mm3 += lit * px_area_mm2 * lp.layer_height_mm
        total_time_s += lp.total_layer_time_s()

    vol_ml = vol_mm3 / 1000.0
    if provided is not None and provided.total_volume_ml > 0.0 and vol_ml == 0.0:
        vol_ml = float(provided.total_volume_ml)
    if provided is not None and provided.print_time_s > 0.0 and total_time_s == 0.0:
        total_time_s = float(provided.print_time_s)

    weight_g = vol_ml * float(resin.density_g_ml)
    cost = (vol_ml / 1000.0) * float(resin.cost_per_liter)
    height_mm = layer_params[-1].z_mm if n > 0 else 0.0

    return EstimateInfo(
        layer_count=n,
        height_mm=height_mm,
        model_volume_ml=provided.model_volume_ml if provided is not None else vol_ml,
        support_volume_ml=provided.support_volume_ml if provided is not None else 0.0,
        total_volume_ml=vol_ml,
        weight_g=weight_g,
        cost=cost,
        currency=resin.currency,
        print_time_s=total_time_s,
        island_count=provided.island_count if provided is not None else 0,
        suction_count=provided.suction_count if provided is not None else 0,
    )


# ---------------------------------------------------------------------------
# Preview & RGB565 Helpers
# ---------------------------------------------------------------------------


def make_preview_rgb(
    slice_stack: Any,
    res_xy: tuple[int, int],
    preview_rgb: NDArray[np.uint8] | None,
    target_size: tuple[int, int],
) -> NDArray[np.uint8]:
    """Render an RGB `(target_h, target_w, 3)` uint8 preview image.

    If `preview_rgb` is None, synthesizes a cyan-tinted top-down max-projection
    silhouette across up to 64 sampled layers.
    """
    tw, th = int(target_size[0]), int(target_size[1])
    src = preview_rgb
    if src is None:
        n = get_layer_count(slice_stack)
        if n > 0:
            step = max(1, n // 64)
            acc: NDArray[np.uint8] | None = None
            for idx in range(0, n, step):
                img = get_layer_image(slice_stack, idx, res_xy)
                acc = img.copy() if acc is None else np.maximum(acc, img)
            assert acc is not None
            rgb = np.zeros((acc.shape[0], acc.shape[1], 3), dtype=np.uint8)
            rgb[..., 0] = (acc.astype(np.float32) * 0.25).astype(np.uint8)
            rgb[..., 1] = (acc.astype(np.float32) * 0.78).astype(np.uint8)
            rgb[..., 2] = (acc.astype(np.float32) * 0.92).astype(np.uint8)
            src = rgb
        else:
            return np.full((th, tw, 3), 24, dtype=np.uint8)

    src = np.asarray(src, dtype=np.uint8)
    if src.ndim == 2:
        src = np.stack([src, src, src], axis=-1)
    elif src.shape[2] == 4:
        src = src[..., :3]

    ih, iw = src.shape[:2]
    scale = min(tw / max(1, iw), th / max(1, ih))
    nw = max(1, min(tw, int(round(iw * scale))))
    nh = max(1, min(th, int(round(ih * scale))))
    resized = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA)

    canvas = np.full((th, tw, 3), (24, 27, 34), dtype=np.uint8)
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def encode_rgb565(rgb: NDArray[np.uint8], endian: str = "<") -> bytes:
    """Encode `(H, W, 3)` RGB888 uint8 array to packed RGB565 (`<` LE or `>` BE)."""
    arr = np.asarray(rgb, dtype=np.uint8)
    r = arr[..., 0].astype(np.uint16)
    g = arr[..., 1].astype(np.uint16)
    b = arr[..., 2].astype(np.uint16)
    packed = ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3)
    dtype = ">u2" if endian == ">" else "<u2"
    return packed.astype(dtype).tobytes()


def decode_rgb565(data: bytes, width: int, height: int, endian: str = "<") -> NDArray[np.uint8]:
    """Decode packed RGB565 bytes back to `(H, W, 3)` uint8 RGB."""
    dtype = ">u2" if endian == ">" else "<u2"
    vals = np.frombuffer(data, dtype=dtype, count=width * height).reshape(height, width)
    r = ((vals >> 11) & 0x1F).astype(np.uint16)
    g = ((vals >> 5) & 0x3F).astype(np.uint16)
    b = (vals & 0x1F).astype(np.uint16)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[..., 0] = ((r << 3) | (r >> 2)).astype(np.uint8)
    rgb[..., 1] = ((g << 2) | (g >> 4)).astype(np.uint8)
    rgb[..., 2] = ((b << 3) | (b >> 2)).astype(np.uint8)
    return rgb


def validate_basic_request(req: ExportRequest) -> list[str]:
    """Common validation checks shared by all exporters."""
    errors: list[str] = []
    if req.slice_stack is None:
        errors.append("slice_stack is None")
    elif get_layer_count(req.slice_stack) <= 0:
        errors.append("slice_stack contains zero layers")

    if req.printer.res_x <= 0 or req.printer.res_y <= 0:
        errors.append(f"Invalid printer resolution: {req.printer.res_xy}")
    if req.printer.size_x_mm <= 0 or req.printer.size_y_mm <= 0 or req.printer.size_z_mm <= 0:
        errors.append(f"Invalid printer build size: {req.printer.size_xyz}")
    if req.settings.layer_height_mm <= 0:
        errors.append(f"Invalid layer_height_mm: {req.settings.layer_height_mm}")
    return errors


def pad_ascii(text: str, length: int) -> bytes:
    """Encode string as ASCII, truncate to `length`, and NUL-pad to exact `length`."""
    raw = text.encode("ascii", errors="replace")[:length]
    return raw + b"\x00" * (length - len(raw))


def unpad_ascii(data: bytes) -> str:
    """Decode a NUL-padded ASCII fixed-width field."""
    return data.split(b"\x00", 1)[0].decode("ascii", errors="replace")
