"""Anycubic `.pwmb` v516 exporter and reader/verifier.

Структура файла и сжатие слоёв (PW0 RLE) повторяют AnycubicFile.cs из UVtools
(https://github.com/sn4k3/UVtools, © 2020–2026 PTRTECH, Tiago Conceição, лицензия AGPL-3.0).
Переписано на Python и изменено в декабре 2026 года. Поэтому вся программа тоже под AGPL-3.0.

What it writes:
1. TSMC (`AdvancedMode = 1`): real stage-1 and stage-2 lift/retract distances &
   speeds written into the `EXTRA` table (bottom & normal stages, mm and mm/s).
2. `TransitionLayerCount`, `TransitionLayerType`; `PerLayerSettings = 1` only when
   multi-parameter Z-ranges or per-layer exposure overrides are active.
3. Separate bottom vs normal retract speeds and real wait times.
4. Fixed 4-bit `color_tbl` mapping all 16 nibbles `0..15` evenly across `0..255`
   (`[0, 17, 34, ..., 255]`).
5. Uses `resin_core.encode_pw0_rle` when available, with fast NumPy fallback.
"""
from __future__ import annotations

import mmap
from pathlib import Path
import struct
import zlib
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from slicer.exporters._common import (
    check_cancelled,
    compute_export_metrics,
    decode_rgb565,
    encode_rgb565,
    get_layer_count,
    get_layer_image,
    get_layer_meta,
    make_preview_rgb,
    report_progress,
    resolve_layer_params,
    validate_basic_request,
)
from slicer.exporters.contracts import ExporterInfo, ExportRequest
from slicer.model.contracts import EncodedLayer

VERSION = 516
MAX_FILE_VERSION = 517
PREVIEW_SIZE = (224, 168)
MACHINE_BACKGROUND = 6506241
RLE_EXT_LIMIT = 0xFFF        # colors 0 and 15: up to 4095 pixels in 2 bytes
RLE_SHORT_LIMIT = 0xF        # intermediate shades 1..14: up to 15 pixels in 1 byte

# Fixed 16-entry grayscale LUT matching PW0 nibble mapping `(i << 4) | i` -> 0..255
FIXED_COLOR_TABLE = bytes((i << 4) | i for i in range(16))

try:
    import resin_core as _resin_core  # type: ignore[import-not-found]
except Exception:
    _resin_core = None


def _name(s: str, length: int = 12) -> bytes:
    raw = s.encode("ascii", errors="replace")[: length - 1]
    return raw + b"\x00" * (length - len(raw))


def _table(name: str, length: int) -> bytes:
    return _name(name, 12) + struct.pack("<I", length)


# ---------------------------------------------------------------------------
# PW0 4-bit RLE Encoder & Decoder
# ---------------------------------------------------------------------------


def _encode_pw0_numpy(img: NDArray[np.uint8]) -> tuple[bytes, int]:
    """Vectorized NumPy PW0 4-bit RLE encoder returning `(payload_bytes, lit_count)`."""
    flat = np.ascontiguousarray(img, dtype=np.uint8).reshape(-1)
    lit_count = int(np.count_nonzero(flat))
    nib = (flat >> 4).astype(np.uint8)
    n = nib.size
    if n == 0:
        return b"", 0

    starts = np.concatenate(([0], np.flatnonzero(nib[1:] != nib[:-1]) + 1))
    return _pack_pw0_runs(np.diff(np.append(starts, n)), nib[starts].astype(np.int64)), lit_count


def _pack_pw0_runs(lengths: NDArray[np.int64], colors: NDArray[np.int64]) -> bytes:
    """Pack `(run length, nibble)` pairs covering the whole screen into PW0 bytes."""
    ext = (colors == 0) | (colors == 15)
    lim = np.where(ext, RLE_EXT_LIMIT, RLE_SHORT_LIMIT)
    nch = (lengths + lim - 1) // lim
    run = np.repeat(np.arange(len(lengths)), nch)
    k = np.arange(run.size) - np.repeat(np.cumsum(nch) - nch, nch)
    clen = np.minimum(lim[run], lengths[run] - k * lim[run])
    col = colors[run]
    e = ext[run]
    nbytes = np.where(e, 2, 1)
    offs = np.cumsum(nbytes) - nbytes
    out = np.empty(int(nbytes.sum()), dtype=np.uint8)
    out[offs] = np.where(e, (col << 4) | (clen >> 8), (col << 4) | clen).astype(np.uint8)
    out[offs[e] + 1] = (clen[e] & 0xFF).astype(np.uint8)
    return out.tobytes()


def _encode_pw0_crop_runs(
    starts: NDArray[np.int64],
    vals: NDArray[np.uint8],
    crop: tuple[int, int, int, int],
    res_xy: tuple[int, int],
) -> bytes:
    """PW0 всего экрана по сериям внутри рамки слоя — без разворачивания 20 млн пикселей.

    `starts` — начала серий в развёрнутой по строкам рамке, `vals` — их яркость.
    """
    x0, y0, w, h = crop
    res_x, res_y = res_xy
    total = res_x * res_y
    col = (vals >> 4).astype(np.int64)
    if w < res_x:
        # Каждая строка рамки начинается своей серией, а за её концом — чёрное до следующей
        rows = np.arange(h, dtype=np.int64)
        at_row = col[np.searchsorted(starts, rows * w, side="right") - 1]
        flat = np.concatenate((starts, rows * w))
        pos = np.concatenate(((y0 + flat // w) * res_x + x0 + flat % w, (y0 + rows) * res_x + x0 + w))
        col = np.concatenate((col, at_row, np.zeros(h, dtype=np.int64)))
        order = np.argsort(pos, kind="stable")
        pos, col = pos[order], col[order]
    else:
        pos = np.append(y0 * res_x + starts, (y0 + h) * res_x)
        col = np.append(col, 0)
    if pos[0] > 0:
        pos, col = np.insert(pos, 0, 0), np.insert(col, 0, 0)
    inside = pos < total
    pos, col = pos[inside], col[inside]
    keep = np.ones(col.size, dtype=bool)
    keep[1:] = col[1:] != col[:-1]
    pos, col = pos[keep], col[keep]
    return _pack_pw0_runs(np.diff(np.append(pos, total)), col)


def encode_stack_layer(slice_stack: object, idx: int, res_xy: tuple[int, int]) -> tuple[bytes, int]:
    """Закодировать слой `idx`: `(PW0, число засвеченных пикселей)`; результат как у `encode_pw0_with_count`."""
    layers = getattr(slice_stack, "layers", slice_stack)
    layer = layers[idx]
    edited = getattr(slice_stack, "has_layer_edits", None)
    if isinstance(layer, EncodedLayer) and not (edited is not None and edited(idx)):
        x0, y0, w, h = (int(v) for v in layer.crop)
        inside = x0 >= 0 and y0 >= 0 and w > 0 and h > 0 and x0 + w <= res_xy[0] and y0 + h <= res_xy[1]
        if inside and layer.data_zlib:
            raw = zlib.decompress(layer.data_zlib)
            lengths = None
            if layer.encoding == "raw_u8_zlib" and len(raw) == w * h:
                flat = np.frombuffer(raw, dtype=np.uint8)
                starts = np.concatenate(([0], np.flatnonzero(flat[1:] != flat[:-1]) + 1))
                vals = flat[starts]
                lengths = np.diff(np.append(starts, flat.size))
            elif layer.encoding == "rle_u8_zlib" and len(raw) >= 12:
                rh, rw, n_runs = struct.unpack_from("<3I", raw, 0)
                if (rh, rw) == (h, w) and len(raw) == 12 + 5 * n_runs:
                    lengths = np.frombuffer(raw, dtype="<u4", count=n_runs, offset=12).astype(np.int64)
                    vals = np.frombuffer(raw, dtype=np.uint8, count=n_runs, offset=12 + 4 * n_runs)
                    lengths, vals = lengths[lengths > 0], vals[lengths > 0]
                    starts = np.cumsum(lengths) - lengths
            if lengths is not None and int(lengths.sum()) == w * h:
                return _encode_pw0_crop_runs(starts, vals, (x0, y0, w, h), res_xy), int(lengths[vals > 0].sum())
    return encode_pw0_with_count(get_layer_image(slice_stack, idx, res_xy))


def encode_pw0(img: NDArray[np.uint8]) -> bytes:
    """Encode `(H, W)` uint8 mask to Anycubic 4-bit PW0 RLE bytes."""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    if _resin_core is not None and hasattr(_resin_core, "encode_pw0_rle"):
        data, _lit = _resin_core.encode_pw0_rle(arr)
        return bytes(data)
    data, _lit = _encode_pw0_numpy(arr)
    return data


def encode_pw0_with_count(img: NDArray[np.uint8]) -> tuple[bytes, int]:
    """Encode `(H, W)` uint8 mask to `(pw0_rle_bytes, nonzero_pixel_count)`."""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    if _resin_core is not None and hasattr(_resin_core, "encode_pw0_rle"):
        data, lit = _resin_core.encode_pw0_rle(arr)
        return bytes(data), int(lit)
    return _encode_pw0_numpy(arr)


def decode_pw0(data: bytes, width: int, height: int) -> NDArray[np.uint8]:
    """Decode Anycubic 4-bit PW0 RLE bytes back into `(height, width)` uint8 array."""
    total = int(width) * int(height)
    out = np.zeros(total, dtype=np.uint8)
    pos, i, n = 0, 0, len(data)
    while i < n and pos < total:
        b = data[i]
        code, rep = b >> 4, b & 0xF
        if code in (0x0, 0xF):
            i += 1
            if i >= n:
                raise ValueError("Truncated extended PW0 RLE run")
            rep = (rep << 8) + data[i]
            color = 0 if code == 0 else 255
        else:
            color = (code << 4) | code
        if pos + rep > total:
            raise ValueError(f"PW0 layer overflow: {pos} + {rep} > {total}")
        if color:
            out[pos : pos + rep] = color
        pos += rep
        i += 1
    if pos != total:
        raise ValueError(f"PW0 layer short decode: {pos} of {total} pixels")
    return out.reshape(height, width)


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------


class PwmbExporter:
    """Upgraded Anycubic `.pwmb` v516 exporter with TSMC, transitions & fixed LUT."""

    _INFO = ExporterInfo(
        id="pwmb",
        name="Anycubic Photon Workshop v516 (.pwmb)",
        extension=".pwmb",
        description="Upgraded Anycubic .pwmb v516 with TSMC (AdvancedMode=1), transition layers & fixed 4-bit AA LUT",
        supports_tsmc=True,
        supports_per_layer=True,
        supports_preview=True,
        supports_aa=True,
        is_directory=False,
    )

    @property
    def info(self) -> ExporterInfo:
        return self._INFO

    def validate(self, req: ExportRequest) -> list[str]:
        return validate_basic_request(req)

    def export(self, req: ExportRequest) -> Path:
        errors = self.validate(req)
        if errors:
            raise ValueError("Invalid PWMB export request: " + "; ".join(errors))

        out_path = Path(req.output_path)
        if out_path.suffix.lower() != ".pwmb":
            out_path = out_path.with_suffix(".pwmb")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        printer = req.printer
        resin = req.resin
        settings = req.settings
        n = get_layer_count(req.slice_stack)
        res_xy = printer.res_xy
        w, h = res_xy
        ux, uy = printer.pixel_um
        layer_h = float(settings.layer_height_mm)
        nb = min(n, max(0, int(settings.bottom_layer_count)))
        nt = min(max(0, n - nb), max(0, int(settings.transition_layer_count)))
        aa = int(max(1, min(16, settings.aa_level))) if settings.aa_enabled else 1

        report_progress(req.progress_cb, 0.0, "Encoding PWMB layers...")
        check_cancelled(req.cancel_flag)

        encoded: list[bytes] = []
        nonzero: list[int] = []
        layer_params = []
        for i in range(n):
            check_cancelled(req.cancel_flag)
            z_mm, lh_mm, exp_override = get_layer_meta(req.slice_stack, i, settings)
            lp = resolve_layer_params(i, z_mm, lh_mm, settings, printer, exp_override)
            data, nz = encode_stack_layer(req.slice_stack, i, res_xy)
            encoded.append(data)
            nonzero.append(nz)
            layer_params.append(lp)
            report_progress(
                req.progress_cb,
                0.85 * ((i + 1) / max(1, n)),
                f"Encoding PWMB layer {i + 1}/{n}",
            )

        metrics = compute_export_metrics(layer_params, nonzero, printer, resin, req.estimate)
        print_time = int(round(metrics.print_time_s))
        volume_ml = float(metrics.total_volume_ml)
        weight_g = float(metrics.weight_g)
        cost = float(metrics.cost)

        # Wait time (real wait before cure: rest_after_retract_s in rest_time mode, else light_off_delay_s)
        wait_s = (
            float(settings.rest_after_retract_s)
            if settings.wait_mode == "rest_time"
            else float(settings.light_off_delay_s)
        )

        # Convert mm/min -> mm/s for Anycubic PWMB format
        b_ld1, b_ld2 = float(settings.bottom_lift_dist_mm[0]), float(settings.bottom_lift_dist_mm[1])
        b_ls1, b_ls2 = settings.bottom_lift_speed_mm_m[0] / 60.0, settings.bottom_lift_speed_mm_m[1] / 60.0
        b_rs1, b_rs2 = settings.bottom_retract_speed_mm_m[0] / 60.0, settings.bottom_retract_speed_mm_m[1] / 60.0

        n_ld1, n_ld2 = float(settings.lift_dist_mm[0]), float(settings.lift_dist_mm[1])
        n_ls1, n_ls2 = settings.lift_speed_mm_m[0] / 60.0, settings.lift_speed_mm_m[1] / 60.0
        n_rs1, n_rs2 = settings.retract_speed_mm_m[0] / 60.0, settings.retract_speed_mm_m[1] / 60.0

        use_tsmc = bool(printer.supports_tsmc) and (
            b_ld2 > 0.0 or n_ld2 > 0.0 or b_ls2 != b_ls1 or n_ls2 != n_ls1
        )
        advanced_mode = 1 if use_tsmc else 0
        # Переходные слои описаны в заголовке (число и вид) — ради них признак не включаем,
        # как и CHITUBOX в файлах для этого же принтера
        per_layer_settings = 1 if (
            printer.supports_per_layer_params
            and (
                settings.multi_param_enabled
                or any(lp.exposure_s != settings.exposure_s for lp in layer_params[nb + nt:])
            )
        ) else 0
        trans_type_int = 1 if settings.transition_type == "cubic" else 0

        currency_sym = (resin.currency or "$").encode("ascii", errors="replace")[:3]
        currency_4b = currency_sym + b"\x00" * (4 - len(currency_sym))

        # --- Tables ---
        filemark_size = 12 + 4 * 10  # v516: 10 uint32 fields
        header = _table("HEADER", 84) + struct.pack(
            "<10f3I2f4s5I",
            float(max(ux, uy)),
            layer_h,
            float(settings.exposure_s),
            wait_s,
            float(settings.bottom_exposure_s),
            float(nb),
            n_ld1 + n_ld2,
            n_ls1,
            n_rs1,
            volume_ml,
            aa,
            w,
            h,
            weight_g,
            cost,
            currency_4b,
            per_layer_settings,
            print_time,
            nt,
            trans_type_int,
            advanced_mode,
        )
        assert len(header) == 16 + 84

        pw, ph = PREVIEW_SIZE
        prev_img = make_preview_rgb(req.slice_stack, res_xy, req.preview_rgb, PREVIEW_SIZE)
        prev_data = encode_rgb565(prev_img, endian="<")
        preview_tbl = (
            _name("PREVIEW")
            + struct.pack("<I", 16 + 12 + len(prev_data))
            + struct.pack("<I4sI", pw, b"x\x00\x00\x00", ph)
            + prev_data
        )

        # Fixed 4-bit color table: maps nibbles 0..15 evenly across 0..255!
        color_tbl = struct.pack("<II", 0, 16) + FIXED_COLOR_TABLE + struct.pack("<I", 0)

        # EXTRA table: real TSMC 2-stage bottom & normal lift/retract speeds & distances
        if use_tsmc:
            extra_payload = struct.pack(
                "<I6fI6f",
                2,
                b_ld1, b_ls1, b_rs1,
                b_ld2, b_ls2, b_rs2,
                2,
                n_ld1, n_ls1, n_rs1,
                n_ld2, n_ls2, n_rs2,
            )
        else:
            extra_payload = struct.pack(
                "<I6fI6f",
                1,
                b_ld1 + b_ld2, b_ls1, b_rs1,
                0.0, b_ls1, b_rs1,
                1,
                n_ld1 + n_ld2, n_ls1, n_rs1,
                0.0, n_ls1, n_rs1,
            )
        extra = _table("EXTRA", len(extra_payload)) + extra_payload

        machine_name = printer.machine_name or printer.name or "Photon Mono X 6K / M3 Plus"
        machine = (
            _table("MACHINE", 156)
            + _name(machine_name, 96)
            + _name("pw0Img", 16)
            + struct.pack(
                "<II3fII",
                16,
                1,
                float(printer.size_x_mm),
                float(printer.size_y_mm),
                float(printer.size_z_mm),
                MAX_FILE_VERSION,
                MACHINE_BACKGROUND,
            )
        )
        assert len(machine) == 156

        # --- Addresses ---
        layerdef_len = 4 + 32 * n
        header_addr = filemark_size
        preview_addr = header_addr + len(header)
        color_addr = preview_addr + len(preview_tbl)
        layerdef_addr = color_addr + len(color_tbl)
        extra_addr = layerdef_addr + 16 + layerdef_len
        machine_addr = extra_addr + len(extra)
        image_addr = machine_addr + len(machine)

        layer_rows = []
        addr = image_addr
        for lp, data, nz in zip(layer_params, encoded, nonzero):
            layer_rows.append(
                struct.pack(
                    "<II4fII",
                    addr,
                    len(data),
                    lp.total_lift_mm,
                    lp.lift_speed_1_mm_m / 60.0,
                    lp.exposure_s,
                    lp.layer_height_mm,
                    nz,
                    0,
                )
            )
            addr += len(data)
        layerdef = _table("LAYERDEF", layerdef_len) + struct.pack("<I", n) + b"".join(layer_rows)

        filemark = _name("ANYCUBIC") + struct.pack(
            "<10I",
            VERSION,
            8,
            header_addr,
            0,  # Software table (v517+ only)
            preview_addr,
            color_addr,
            layerdef_addr,
            extra_addr,
            machine_addr,
            image_addr,
        )
        assert len(filemark) == filemark_size

        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        try:
            with open(tmp_path, "wb") as f:
                for part in (filemark, header, preview_tbl, color_tbl, layerdef, extra, machine):
                    f.write(part)
                for data in encoded:
                    f.write(data)
            tmp_path.replace(out_path)
        except BaseException:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        report_progress(req.progress_cb, 1.0, f"Exported {out_path.name}")
        return out_path


# ---------------------------------------------------------------------------
# Reader / Verifier
# ---------------------------------------------------------------------------


def read_pwmb_info(
    path: Path | str,
    decode_layers: Iterable[int] = (),
) -> dict:
    """Read and verify an Anycubic `.pwmb` v516 file."""
    # Файл бывает в сотни мегабайт: читаются только нужные места, целиком в память он не берётся
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:
        return _parse_pwmb(buf, decode_layers)


def _parse_pwmb(d: mmap.mmap, decode_layers: Iterable[int]) -> dict:
    mark = d[:12].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    ver, ntab, hdr, sw, prev, col, ldef, extra_off, mach, img_off = struct.unpack_from(
        "<10I", d, 12
    )
    hname = d[hdr : hdr + 12].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    hlen = struct.unpack_from("<I", d, hdr + 12)[0]
    f = struct.unpack_from("<10f3I2f4s5I", d, hdr + 16)

    # Preview
    pw, _, ph = struct.unpack_from("<I4sI", d, prev + 16)
    prev_raw = d[prev + 28 : prev + 28 + pw * ph * 2]
    prev_rgb = decode_rgb565(prev_raw, pw, ph, endian="<")

    # Color table
    _c_unk, c_cnt = struct.unpack_from("<II", d, col)
    color_table = list(d[col + 8 : col + 8 + c_cnt])

    # Layer definitions
    if d[ldef : ldef + 8] != b"LAYERDEF":
        raise ValueError("Missing LAYERDEF table in .pwmb")
    count = struct.unpack_from("<I", d, ldef + 16)[0]
    layer_defs = [
        struct.unpack_from("<II4fII", d, ldef + 20 + 32 * i) for i in range(count)
    ]

    # EXTRA (TSMC)
    if d[extra_off : extra_off + 5] != b"EXTRA":
        raise ValueError("Missing EXTRA table in .pwmb")
    ex = struct.unpack_from("<I6fI6f", d, extra_off + 16)
    extra_info = {
        "bottom_step_count": ex[0],
        "bottom_stage1": {"lift_mm": ex[1], "lift_speed_mm_s": ex[2], "retract_speed_mm_s": ex[3]},
        "bottom_stage2": {"lift_mm": ex[4], "lift_speed_mm_s": ex[5], "retract_speed_mm_s": ex[6]},
        "normal_step_count": ex[7],
        "normal_stage1": {"lift_mm": ex[8], "lift_speed_mm_s": ex[9], "retract_speed_mm_s": ex[10]},
        "normal_stage2": {"lift_mm": ex[11], "lift_speed_mm_s": ex[12], "retract_speed_mm_s": ex[13]},
    }

    # MACHINE
    machine_name = d[mach + 16 : mach + 112].split(b"\x00", 1)[0].decode("ascii", errors="replace")
    display_mm = struct.unpack_from("<3f", d, mach + 16 + 96 + 16 + 8)

    res = (int(f[11]), int(f[12]))
    images = {
        i: decode_pw0(d[layer_defs[i][0] : layer_defs[i][0] + layer_defs[i][1]], res[0], res[1])
        for i in decode_layers
    }

    return {
        "mark": mark,
        "version": ver,
        "tables": ntab,
        "header_name": hname,
        "header_len": hlen,
        "pixel_um": f[0],
        "layer_height": f[1],
        "exposure": f[2],
        "wait": f[3],
        "bottom_exposure": f[4],
        "bottom_layers": f[5],
        "lift_height": f[6],
        "lift_speed": f[7],
        "retract_speed": f[8],
        "volume_ml": f[9],
        "aa": f[10],
        "res": res,
        "weight_g": f[13],
        "cost": f[14],
        "currency": f[15].split(b"\x00", 1)[0].decode("ascii", errors="replace"),
        "per_layer_settings": f[16],
        "print_time": f[17],
        "transition_layer_count": f[18],
        "transition_layer_type": f[19],
        "advanced_mode": f[20],
        "preview": (pw, ph),
        "preview_shape": prev_rgb.shape,
        "color_table": color_table,
        "extra": extra_info,
        "layers": count,
        "layer_defs": layer_defs,
        "machine": machine_name,
        "display_mm": display_mm,
        "image_offset": img_off,
        "images": images,
    }
