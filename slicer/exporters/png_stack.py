"""PNG Stack + R&D JSON Manifest exporter and reader/verifier.

Designed for custom 3D printer development, firmware bring-up, and UVtools
roundtrips. Supports exporting either to a directory OR directly into a `.zip`
archive (selected automatically when `output_path` ends with `.zip`):
- `layer_00000.png` .. `layer_{N-1:05d}.png` (8-bit grayscale masks)
- Optional `raw/layer_00000.npy` (uncompressed NumPy uint8 dump for R&D analysis)
- Optional `debug16/layer_00000.png` (16-bit grayscale expanded debug PNG)
- `preview.png` (400x400 RGB preview)
- `manifest.json` (complete printer/resin/settings metadata, estimate, G-code
  hooks, and per-layer Z, exposure, TSMC, rest times, PWM, and rendered G-code)
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import io
import json
from pathlib import Path
from typing import Any, Iterable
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

MANIFEST_SCHEMA_VERSION = "2.0"


def _encode_png(arr: NDArray[Any]) -> bytes:
    ok, buf = cv2.imencode(".png", np.ascontiguousarray(arr))
    if not ok:
        raise RuntimeError("Failed to encode PNG image")
    return buf.tobytes()


def _render_gcode_template(template: str, variables: dict[str, Any]) -> str:
    """Safely expand `{key}` placeholders in custom printer G-code hooks."""
    if not template:
        return ""
    out = template
    for key, val in variables.items():
        token = "{" + key + "}"
        if token in out:
            out = out.replace(token, str(val))
    return out


class PngStackExporter:
    """PNG Stack + R&D JSON Manifest exporter (directory or `.zip`)."""

    def __init__(
        self,
        *,
        save_raw_npy: bool = False,
        save_16bit_debug: bool = False,
        as_zip: bool = False,
    ) -> None:
        self.save_raw_npy = bool(save_raw_npy)
        self.save_16bit_debug = bool(save_16bit_debug)
        self.as_zip = bool(as_zip)
        self._info = ExporterInfo(
            id="png_zip" if self.as_zip else "png_stack",
            name="PNG Stack + R&D Manifest (.zip)" if self.as_zip else "PNG Stack + R&D Manifest (Folder)",
            extension=".zip" if self.as_zip else "",
            description=(
                "8-bit PNG layer stack + complete R&D manifest.json (Z, exposure, TSMC, PWM, G-code hooks) "
                "with optional .npy / 16-bit debug dumps"
            ),
            supports_tsmc=True,
            supports_per_layer=True,
            supports_preview=True,
            supports_aa=True,
            is_directory=not self.as_zip,
        )

    @property
    def info(self) -> ExporterInfo:
        return self._info

    def validate(self, req: ExportRequest) -> list[str]:
        return validate_basic_request(req)

    def export(
        self,
        req: ExportRequest,
        *,
        save_raw_npy: bool | None = None,
        save_16bit_debug: bool | None = None,
    ) -> Path:
        errors = self.validate(req)
        if errors:
            raise ValueError("Invalid PNG stack export request: " + "; ".join(errors))

        emit_npy = self.save_raw_npy if save_raw_npy is None else bool(save_raw_npy)
        emit_16bit = self.save_16bit_debug if save_16bit_debug is None else bool(save_16bit_debug)

        out_path = Path(req.output_path)
        write_zip = self.as_zip or out_path.suffix.lower() == ".zip"
        if write_zip and out_path.suffix.lower() != ".zip":
            out_path = out_path.with_suffix(".zip")

        printer = req.printer
        resin = req.resin
        settings = req.settings
        n = get_layer_count(req.slice_stack)
        res_xy = printer.res_xy
        px_mm, py_mm = printer.pixel_mm
        px_area = px_mm * py_mm
        digits = max(5, len(str(max(0, n - 1))))

        report_progress(req.progress_cb, 0.0, "Preparing PNG stack export...")
        check_cancelled(req.cancel_flag)

        preview = make_preview_rgb(req.slice_stack, res_xy, req.preview_rgb, (400, 400))
        preview_bgr = cv2.cvtColor(preview, cv2.COLOR_RGB2BGR)

        zf: zipfile.ZipFile | None = None
        tmp_zip: Path | None = None
        if write_zip:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_zip = out_path.with_suffix(out_path.suffix + ".tmp")
            zf = zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED)
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            if emit_npy:
                (out_path / "raw").mkdir(exist_ok=True)
            if emit_16bit:
                (out_path / "debug16").mkdir(exist_ok=True)

        def write_entry(rel_path: str, payload: bytes) -> None:
            if zf is not None:
                zf.writestr(rel_path, payload)
            else:
                target = out_path / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)

        layer_params = []
        lit_counts: list[int] = []
        manifest_layers: list[dict[str, Any]] = []

        try:
            write_entry("preview.png", _encode_png(preview_bgr))

            for i in range(n):
                check_cancelled(req.cancel_flag)
                z_mm, lh_mm, exp_override = get_layer_meta(req.slice_stack, i, settings)
                lp = resolve_layer_params(i, z_mm, lh_mm, settings, printer, exp_override)
                img = get_layer_image(req.slice_stack, i, res_xy)
                lit = int(np.count_nonzero(img))
                layer_params.append(lp)
                lit_counts.append(lit)

                fname = f"layer_{i:0{digits}d}.png"
                write_entry(fname, _encode_png(img))

                npy_rel: str | None = None
                if emit_npy:
                    npy_rel = f"raw/layer_{i:0{digits}d}.npy"
                    buf = io.BytesIO()
                    np.save(buf, img, allow_pickle=False)
                    write_entry(npy_rel, buf.getvalue())

                dbg16_rel: str | None = None
                if emit_16bit:
                    dbg16_rel = f"debug16/layer_{i:0{digits}d}.png"
                    img16 = (img.astype(np.uint16) * 257)  # 0..255 -> 0..65535 exact
                    write_entry(dbg16_rel, _encode_png(img16))

                layer_gcode = _render_gcode_template(
                    printer.gcode_layer,
                    {
                        "layer": i,
                        "layer_1based": i + 1,
                        "z_mm": f"{lp.z_mm:.4f}",
                        "layer_height_mm": f"{lp.layer_height_mm:.4f}",
                        "exposure_s": f"{lp.exposure_s:.3f}",
                        "pwm": lp.pwm,
                        "lift_mm": f"{lp.total_lift_mm:.3f}",
                    },
                )

                entry: dict[str, Any] = {
                    "index": i,
                    "filename": fname,
                    "z_mm": round(lp.z_mm, 5),
                    "layer_height_mm": round(lp.layer_height_mm, 5),
                    "exposure_s": round(lp.exposure_s, 4),
                    "pwm": lp.pwm,
                    "is_bottom": lp.is_bottom,
                    "is_transition": lp.is_transition,
                    "lit_px": lit,
                    "area_mm2": round(lit * px_area, 4),
                    "tsmc": {
                        "lift_dist_mm": [round(lp.lift_dist_1_mm, 4), round(lp.lift_dist_2_mm, 4)],
                        "lift_speed_mm_m": [round(lp.lift_speed_1_mm_m, 3), round(lp.lift_speed_2_mm_m, 3)],
                        "retract_dist_mm": [round(lp.retract_dist_1_mm, 4), round(lp.retract_dist_2_mm, 4)],
                        "retract_speed_mm_m": [round(lp.retract_speed_1_mm_m, 3), round(lp.retract_speed_2_mm_m, 3)],
                    },
                    "rest": {
                        "wait_mode": lp.wait_mode,
                        "before_lift_s": round(lp.rest_before_lift_s, 4),
                        "after_lift_s": round(lp.rest_after_lift_s, 4),
                        "after_retract_s": round(lp.rest_after_retract_s, 4),
                        "light_off_delay_s": round(lp.light_off_delay_s, 4),
                    },
                }
                if npy_rel is not None:
                    entry["raw_npy"] = npy_rel
                if dbg16_rel is not None:
                    entry["debug_16bit"] = dbg16_rel
                if layer_gcode:
                    entry["gcode"] = layer_gcode
                manifest_layers.append(entry)

                report_progress(
                    req.progress_cb,
                    0.05 + 0.90 * ((i + 1) / max(1, n)),
                    f"Writing PNG layer {i + 1}/{n}",
                )

            metrics = compute_export_metrics(layer_params, lit_counts, printer, resin, req.estimate)
            start_gcode = _render_gcode_template(
                printer.gcode_start,
                {
                    "layer_count": n,
                    "layer_height_mm": f"{settings.layer_height_mm:.4f}",
                    "res_x": printer.res_x,
                    "res_y": printer.res_y,
                    "job_name": req.job_name or out_path.stem,
                },
            )
            end_gcode = _render_gcode_template(
                printer.gcode_end,
                {
                    "layer_count": n,
                    "height_mm": f"{metrics.height_mm:.4f}",
                    "job_name": req.job_name or out_path.stem,
                },
            )

            manifest = {
                "schema_version": MANIFEST_SCHEMA_VERSION,
                "generator": "ResinSlicer v2",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "job_name": req.job_name or out_path.stem,
                "layer_count": n,
                "resolution_xy": [printer.res_x, printer.res_y],
                "pixel_pitch_um": [round(printer.pixel_um[0], 4), round(printer.pixel_um[1], 4)],
                "has_raw_npy": emit_npy,
                "has_16bit_debug": emit_16bit,
                "preview": "preview.png",
                "printer": asdict(printer),
                "resin": asdict(resin),
                "settings": asdict(settings),
                "estimate": asdict(metrics),
                "gcode_hooks": {
                    "start": start_gcode,
                    "layer_template": printer.gcode_layer,
                    "end": end_gcode,
                },
                "layers": manifest_layers,
            }
            write_entry(
                "manifest.json",
                json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
            )

            if zf is not None:
                zf.close()
                zf = None
                assert tmp_zip is not None
                tmp_zip.replace(out_path)
        except BaseException:
            if zf is not None:
                zf.close()
            if tmp_zip is not None and tmp_zip.exists():
                tmp_zip.unlink(missing_ok=True)
            raise

        report_progress(req.progress_cb, 1.0, f"Exported PNG stack to {out_path.name}")
        return out_path


# ---------------------------------------------------------------------------
# Reader / Verifier
# ---------------------------------------------------------------------------


def read_png_stack_info(
    path: Path | str,
    decode_layers: Iterable[int] = (),
) -> dict[str, Any]:
    """Read and verify a PNG Stack directory or `.zip` archive."""
    p = Path(path)
    is_zip = p.is_file() and p.suffix.lower() == ".zip"

    if is_zip:
        with zipfile.ZipFile(p, mode="r") as zf:
            manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
            images: dict[int, NDArray[np.uint8]] = {}
            raw_arrays: dict[int, NDArray[np.uint8]] = {}
            debug16_images: dict[int, NDArray[np.uint16]] = {}
            for idx in decode_layers:
                lmeta = manifest["layers"][idx]
                raw_png = zf.read(lmeta["filename"])
                img = cv2.imdecode(np.frombuffer(raw_png, np.uint8), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    raise ValueError(f"Corrupt PNG {lmeta['filename']} in {p}")
                images[idx] = np.ascontiguousarray(img, dtype=np.uint8)
                if "raw_npy" in lmeta:
                    raw_arrays[idx] = np.load(io.BytesIO(zf.read(lmeta["raw_npy"])), allow_pickle=False)
                if "debug_16bit" in lmeta:
                    img16 = cv2.imdecode(
                        np.frombuffer(zf.read(lmeta["debug_16bit"]), np.uint8),
                        cv2.IMREAD_UNCHANGED,
                    )
                    if img16 is None:
                        raise ValueError(f"Corrupt 16-bit PNG {lmeta['debug_16bit']} in {p}")
                    debug16_images[idx] = np.ascontiguousarray(img16, dtype=np.uint16)
    else:
        manifest_path = p / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"Missing manifest.json in {p}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        images = {}
        raw_arrays = {}
        debug16_images = {}
        for idx in decode_layers:
            lmeta = manifest["layers"][idx]
            img = cv2.imdecode(
                np.frombuffer((p / lmeta["filename"]).read_bytes(), np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            if img is None:
                raise ValueError(f"Corrupt PNG {lmeta['filename']} in {p}")
            images[idx] = np.ascontiguousarray(img, dtype=np.uint8)
            if "raw_npy" in lmeta:
                raw_arrays[idx] = np.load(p / lmeta["raw_npy"], allow_pickle=False)
            if "debug_16bit" in lmeta:
                img16 = cv2.imdecode(
                    np.frombuffer((p / lmeta["debug_16bit"]).read_bytes(), np.uint8),
                    cv2.IMREAD_UNCHANGED,
                )
                if img16 is None:
                    raise ValueError(f"Corrupt 16-bit PNG {lmeta['debug_16bit']} in {p}")
                debug16_images[idx] = np.ascontiguousarray(img16, dtype=np.uint16)

    return {
        "manifest": manifest,
        "layer_count": len(manifest.get("layers", [])),
        "images": images,
        "raw_arrays": raw_arrays,
        "debug16_images": debug16_images,
    }
