"""Prusa `.sl1` / `.sl1s` archive exporter and reader/verifier.

Implements the open Prusa SL1 / SL1S ZIP container format:
- `config.ini` (`[DEFAULT]` print job metadata)
- `prusaslicer.ini` (complete slicer, printer, resin, and TSMC metadata dump)
- `thumbnail/thumbnail400x400.png` (400x400 RGB PNG preview)
- `thumbnail/thumbnail800x480.png` (800x480 RGB PNG preview)
- `job00000.png` .. `job{N-1:05d}.png` (8-bit grayscale layer masks)
"""
from __future__ import annotations

import configparser
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable
import zipfile

import cv2
import numpy as np
from numpy.typing import NDArray

from slicer.exporters._common import (
    check_cancelled,
    compute_export_metrics,
    get_layer_count,
    get_layer_image,
    get_layer_meta,
    make_preview_rgb,
    report_progress,
    resolve_layer_params,
    validate_basic_request,
)
from slicer.exporters.contracts import ExporterInfo, ExportRequest

THUMB_SMALL = (400, 400)
THUMB_LARGE = (800, 480)


def _encode_png_gray(img: NDArray[np.uint8]) -> bytes:
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(img, dtype=np.uint8))
    if not ok:
        raise RuntimeError("Failed to encode 8-bit grayscale PNG")
    return buf.tobytes()


def _encode_png_rgb(rgb: NDArray[np.uint8]) -> bytes:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode RGB PNG thumbnail")
    return buf.tobytes()


class SL1Exporter:
    """Prusa `.sl1` / `.sl1s` ZIP archive exporter."""

    def __init__(self, model: str = "SL1S") -> None:
        model_u = model.upper()
        if model_u not in ("SL1", "SL1S"):
            raise ValueError(f"model must be 'SL1' or 'SL1S', got {model!r}")
        self._model = model_u
        ext = ".sl1s" if model_u == "SL1S" else ".sl1"
        self._info = ExporterInfo(
            id=model_u.lower(),
            name=f"Prusa {model_u} ({ext})",
            extension=ext,
            description=f"Open ZIP container for Prusa {model_u} & compatible MSLA printers",
            supports_tsmc=False,
            supports_per_layer=False,
            supports_preview=True,
            supports_aa=True,
            is_directory=False,
        )

    @property
    def info(self) -> ExporterInfo:
        return self._info

    def validate(self, req: ExportRequest) -> list[str]:
        return validate_basic_request(req)

    def export(self, req: ExportRequest) -> Path:
        errors = self.validate(req)
        if errors:
            raise ValueError("Invalid SL1/SL1S export request: " + "; ".join(errors))

        out_path = Path(req.output_path)
        if out_path.suffix.lower() not in (".sl1", ".sl1s"):
            out_path = out_path.with_suffix(self._info.extension)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        printer = req.printer
        resin = req.resin
        settings = req.settings
        n = get_layer_count(req.slice_stack)
        res_xy = printer.res_xy

        job_prefix = (req.job_name or out_path.stem or "job").strip() or "job"
        # Prusa firmware convention uses `job00000.png`..`job{N-1:05d}.png`
        layer_prefix = "job"

        report_progress(req.progress_cb, 0.0, f"Preparing {self._model} archive...")
        check_cancelled(req.cancel_flag)

        thumb_400 = make_preview_rgb(req.slice_stack, res_xy, req.preview_rgb, THUMB_SMALL)
        thumb_800 = make_preview_rgb(req.slice_stack, res_xy, req.preview_rgb, THUMB_LARGE)

        layer_params = []
        lit_counts: list[int] = []
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")

        try:
            with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("thumbnail/thumbnail400x400.png", _encode_png_rgb(thumb_400))
                zf.writestr("thumbnail/thumbnail800x480.png", _encode_png_rgb(thumb_800))

                for i in range(n):
                    check_cancelled(req.cancel_flag)
                    z_mm, lh_mm, exp_override = get_layer_meta(req.slice_stack, i, settings)
                    lp = resolve_layer_params(i, z_mm, lh_mm, settings, printer, exp_override)
                    img = get_layer_image(req.slice_stack, i, res_xy)
                    lit = int(np.count_nonzero(img))
                    layer_params.append(lp)
                    lit_counts.append(lit)

                    zf.writestr(f"{layer_prefix}{i:05d}.png", _encode_png_gray(img))
                    report_progress(
                        req.progress_cb,
                        0.05 + 0.88 * ((i + 1) / max(1, n)),
                        f"Writing layer {i + 1}/{n}",
                    )

                metrics = compute_export_metrics(
                    layer_params, lit_counts, printer, resin, req.estimate
                )
                now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
                num_slow = min(n, max(0, int(settings.bottom_layer_count)))
                num_fade = min(max(0, n - num_slow), max(0, int(settings.transition_layer_count)))
                num_fast = max(0, n - num_slow - num_fade)

                config_ini = "\n".join(
                    [
                        "[DEFAULT]",
                        "action = print",
                        f"expTime = {settings.exposure_s:.4f}",
                        f"expTimeFirst = {settings.bottom_exposure_s:.4f}",
                        "expUserProfile = 0",
                        f"fileCreationTimestamp = {now_utc}",
                        "hollow = 0",
                        f"jobDir = {job_prefix}",
                        f"layerHeight = {settings.layer_height_mm:.4f}",
                        f"materialName = {resin.name}",
                        f"numFade = {num_fade}",
                        f"numFast = {num_fast}",
                        f"numSlow = {num_slow}",
                        f"printProfile = {settings.name}",
                        f"printTime = {metrics.print_time_s:.2f}",
                        f"printerModel = {self._model}",
                        f"printerProfile = {printer.name}",
                        "printerVariant = default",
                        f"usedMaterial = {metrics.total_volume_ml:.4f}",
                        "",
                    ]
                )
                zf.writestr("config.ini", config_ini.encode("utf-8"))

                px_um, py_um = printer.pixel_um
                prusaslicer_ini = "\n".join(
                    [
                        f"; generated by ResinSlicer v2 ({self._model})",
                        f"display_width = {printer.size_x_mm:.3f}",
                        f"display_height = {printer.size_y_mm:.3f}",
                        f"display_pixels_x = {printer.res_x}",
                        f"display_pixels_y = {printer.res_y}",
                        f"display_pixel_pitch_x_um = {px_um:.3f}",
                        f"display_pixel_pitch_y_um = {py_um:.3f}",
                        f"display_mirror_x = {int(printer.mirror_x)}",
                        f"display_mirror_y = {int(printer.mirror_y)}",
                        f"max_print_height = {printer.size_z_mm:.3f}",
                        f"layer_height = {settings.layer_height_mm:.4f}",
                        f"initial_exposure_time = {settings.bottom_exposure_s:.4f}",
                        f"exposure_time = {settings.exposure_s:.4f}",
                        f"faded_layers = {num_fade}",
                        f"bottom_layers = {num_slow}",
                        f"material_density = {resin.density_g_ml:.4f}",
                        f"material_cost = {resin.cost_per_liter:.2f}",
                        f"material_currency = {resin.currency}",
                        f"anti_aliasing = {settings.aa_level if settings.aa_enabled else 1}",
                        f"grey_level = {settings.grey_level}",
                        f"lift_distance_1 = {settings.lift_dist_mm[0]:.3f}",
                        f"lift_distance_2 = {settings.lift_dist_mm[1]:.3f}",
                        f"lift_speed_1 = {settings.lift_speed_mm_m[0]:.3f}",
                        f"lift_speed_2 = {settings.lift_speed_mm_m[1]:.3f}",
                        f"retract_distance_1 = {settings.retract_dist_mm[0]:.3f}",
                        f"retract_distance_2 = {settings.retract_dist_mm[1]:.3f}",
                        f"retract_speed_1 = {settings.retract_speed_mm_m[0]:.3f}",
                        f"retract_speed_2 = {settings.retract_speed_mm_m[1]:.3f}",
                        f"rest_before_lift = {settings.rest_before_lift_s:.3f}",
                        f"rest_after_lift = {settings.rest_after_lift_s:.3f}",
                        f"rest_after_retract = {settings.rest_after_retract_s:.3f}",
                        "",
                    ]
                )
                zf.writestr("prusaslicer.ini", prusaslicer_ini.encode("utf-8"))

            tmp_path.replace(out_path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        report_progress(req.progress_cb, 1.0, f"Exported {out_path.name}")
        return out_path


class SL1SExporter(SL1Exporter):
    """Convenience subclass targeting Prusa SL1S (`.sl1s`)."""

    def __init__(self) -> None:
        super().__init__(model="SL1S")


# ---------------------------------------------------------------------------
# Reader / Verifier
# ---------------------------------------------------------------------------


def _parse_ini_flexible(text: str) -> dict[str, str]:
    """Parse INI text with or without a `[DEFAULT]` section header."""
    stripped = text.lstrip()
    if not stripped.startswith("["):
        text = "[DEFAULT]\n" + text
    cp = configparser.ConfigParser(interpolation=None)
    cp.optionxform = str  # type: ignore[assignment]
    cp.read_string(text)
    return dict(cp.defaults())


def read_sl1_info(
    path: Path | str,
    decode_layers: Iterable[int] = (),
) -> dict:
    """Read and verify a `.sl1` / `.sl1s` ZIP archive.

    Returns parsed `config`, `prusaslicer`, `thumbnails` sizes, sorted `layer_files`,
    `layer_count`, and decoded uint8 `(H, W)` arrays in `images` for `decode_layers`.
    """
    path = Path(path)
    with zipfile.ZipFile(path, mode="r") as zf:
        names = set(zf.namelist())
        if "config.ini" not in names:
            raise ValueError(f"{path}: missing required config.ini")

        cfg = _parse_ini_flexible(zf.read("config.ini").decode("utf-8"))
        ps_ini: dict[str, str] = {}
        if "prusaslicer.ini" in names:
            for line in zf.read("prusaslicer.ini").decode("utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith(";") or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                ps_ini[k.strip()] = v.strip()

        thumbs: dict[str, tuple[int, int]] = {}
        for tname in ("thumbnail/thumbnail400x400.png", "thumbnail/thumbnail800x480.png"):
            if tname in names:
                arr = cv2.imdecode(np.frombuffer(zf.read(tname), np.uint8), cv2.IMREAD_COLOR)
                if arr is None:
                    raise ValueError(f"{path}: corrupt thumbnail {tname}")
                thumbs[tname] = (int(arr.shape[1]), int(arr.shape[0]))

        layer_files = sorted(
            n for n in names if "/" not in n and n.lower().endswith(".png")
        )
        images: dict[int, NDArray[np.uint8]] = {}
        for idx in decode_layers:
            if idx < 0 or idx >= len(layer_files):
                raise IndexError(f"Requested layer {idx} out of range 0..{len(layer_files) - 1}")
            raw_png = zf.read(layer_files[idx])
            img = cv2.imdecode(np.frombuffer(raw_png, np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is None:
                raise ValueError(f"{path}: corrupt layer PNG {layer_files[idx]}")
            images[idx] = np.ascontiguousarray(img, dtype=np.uint8)

    return {
        "config": cfg,
        "prusaslicer": ps_ini,
        "thumbnails": thumbs,
        "layer_files": layer_files,
        "layer_count": len(layer_files),
        "images": images,
    }
