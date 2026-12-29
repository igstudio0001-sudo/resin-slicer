"""Elegoo `.goo` v1.2 exporter and reader/verifier.

Follows the official Elegoo GOO Format Specification V1.2 (header version `V3.0`,
strictly big-endian `>`, 116x116 & 290x290 RGB565 BE previews, full TSMC 2-stage
lift/retract distances & speeds, transition layers, per-layer metadata, 100%-pixel-
coverage bit-packed RLE, exact `(-sum(payload)) & 0xFF` checksum, and ending marker).
"""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import struct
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
    pad_ascii,
    report_progress,
    resolve_layer_params,
    unpad_ascii,
    validate_basic_request,
)
from slicer.exporters.contracts import ExporterInfo, ExportRequest

GOO_VERSION = b"V3.0"
GOO_MAGIC_TAG = b"\x07\x00\x00\x00DLP\x00"
GOO_DELIMITER = b"\x0d\x0a"
GOO_LAYER_START_BYTE = 0x55
GOO_ENDING_STRING = b"\x00\x00\x00\x07\x00\x00\x00DLP\x00"

SMALL_PREVIEW_SIZE = (116, 116)
BIG_PREVIEW_SIZE = (290, 290)
GOO_MAX_RUN = 0x0FFF_FFFF

# Big-endian struct layouts matching Elegoo GOO Format Spec V1.2
_HEADER_PREFIX_FMT = ">4s8s32s24s24s32s32s32sHHH"
_HEADER_SUFFIX_FMT = (
    ">IHHBBfffffB"        # layer_count, res_xy, mirror_xy, size_xyz, thickness, common_exp, delay_mode
    "fffffff"             # turn_off, b_before, b_after, b_retract, before, after, retract
    "fI"                  # bottom_exp, bottom_layers
    "ffffffff"            # stage-1: b_lift_d/s, lift_d/s, b_ret_d/s, ret_d/s
    "ffffffff"            # stage-2: b_lift2_d/s, lift2_d/s, b_ret2_d/s, ret2_d/s
    "HHB"                 # bottom_pwm, light_pwm, advance_mode (per_layer_settings)
    "Ifff8s"              # printing_time, total_volume(mm3), total_weight(g), total_price, price_unit
    "IBH"                 # layer_content_offset, grey_scale_level, transition_layers
)
_LAYER_HEADER_FMT = ">HfffffffffffffffH2sI"

HEADER_PREFIX_SIZE = struct.calcsize(_HEADER_PREFIX_FMT)
HEADER_SUFFIX_SIZE = struct.calcsize(_HEADER_SUFFIX_FMT)
SMALL_PREVIEW_BYTES = SMALL_PREVIEW_SIZE[0] * SMALL_PREVIEW_SIZE[1] * 2
BIG_PREVIEW_BYTES = BIG_PREVIEW_SIZE[0] * BIG_PREVIEW_SIZE[1] * 2
HEADER_TOTAL_SIZE = (
    HEADER_PREFIX_SIZE
    + SMALL_PREVIEW_BYTES
    + 2
    + BIG_PREVIEW_BYTES
    + 2
    + HEADER_SUFFIX_SIZE
)
LAYER_HEADER_SIZE = struct.calcsize(_LAYER_HEADER_FMT)

try:
    import resin_core as _resin_core  # type: ignore[import-not-found]
except Exception:
    _resin_core = None


# ---------------------------------------------------------------------------
# Bit-Packed RLE Encoder & Decoder (100% Pixel Coverage + Checksum)
# ---------------------------------------------------------------------------


def _encode_goo_rle_numpy(img: NDArray[np.uint8]) -> tuple[bytes, int]:
    """Fast NumPy-accelerated Elegoo `.goo` v1.2 RLE encoder.

    Bit-packed chunk header byte: `[type:2][len_width:2][len_low_nibble:4]`:
    - `type = 0b00`: all-black (`0x00`)
    - `type = 0b01`: greyscale (`0x01..0xFE`), followed immediately by 1 grey byte
    - `type = 0b11`: all-white (`0xFF`)
    - `len_width`: `0b00` (4-bit), `0b01` (12-bit), `0b10` (20-bit), `0b11` (28-bit)
      with extra high-order length bytes in little-endian order after the low nibble
      (identical to `native_core::encode::encode_goo_rle_slice`).

    Returns `(rle_payload_bytes, checksum_byte)` where `checksum = (-sum(payload)) & 0xFF`.
    """
    flat = np.ascontiguousarray(img, dtype=np.uint8).reshape(-1)
    n = flat.size
    if n == 0:
        return b"", 0

    change_idx = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    starts = np.empty(change_idx.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = change_idx
    ends = np.empty_like(starts)
    ends[:-1] = change_idx
    ends[-1] = n
    lengths = ends - starts
    vals = flat[starts]

    out = bytearray()
    append = out.append
    extend = out.extend

    for val_i, run_len_i in zip(vals.tolist(), lengths.tolist()):
        if val_i == 0:
            type_bits = 0x00  # 0b00 << 6
            is_gray = False
        elif val_i == 255:
            type_bits = 0xC0  # 0b11 << 6
            is_gray = False
        else:
            type_bits = 0x40  # 0b01 << 6
            is_gray = True

        rem = run_len_i
        while rem > 0:
            c = rem if rem <= GOO_MAX_RUN else GOO_MAX_RUN
            rem -= c
            lo = c & 0x0F
            if c <= 0x0F:
                append(type_bits | lo)
                if is_gray:
                    append(val_i)
            elif c <= 0x0FFF:
                if is_gray:
                    extend((type_bits | 0x10 | lo, val_i, (c >> 4) & 0xFF))
                else:
                    extend((type_bits | 0x10 | lo, (c >> 4) & 0xFF))
            elif c <= 0x000F_FFFF:
                b1 = (c >> 4) & 0xFF
                b2 = (c >> 12) & 0xFF
                if is_gray:
                    extend((type_bits | 0x20 | lo, val_i, b1, b2))
                else:
                    extend((type_bits | 0x20 | lo, b1, b2))
            else:
                b1 = (c >> 4) & 0xFF
                b2 = (c >> 12) & 0xFF
                b3 = (c >> 20) & 0xFF
                if is_gray:
                    extend((type_bits | 0x30 | lo, val_i, b1, b2, b3))
                else:
                    extend((type_bits | 0x30 | lo, b1, b2, b3))

    payload = bytes(out)
    checksum = (-sum(payload)) & 0xFF
    return payload, checksum


def encode_goo_rle(img: NDArray[np.uint8]) -> tuple[bytes, int]:
    """Encode an 8-bit `(H, W)` image using `resin_core` if available, else NumPy."""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    if _resin_core is not None and hasattr(_resin_core, "encode_goo_rle"):
        payload, checksum = _resin_core.encode_goo_rle(arr)
        return bytes(payload), int(checksum) & 0xFF
    return _encode_goo_rle_numpy(arr)


def decode_goo_rle(data: bytes, width: int, height: int) -> NDArray[np.uint8]:
    """Decode Elegoo `.goo` v1.2 RLE payload into `(height, width)` uint8 array.

    Verifies strict 100%-pixel-coverage (`decoded_pixels == width * height`).
    Supports all 4 chunk types (`0b00` black, `0b01` greyscale, `0b10` diff, `0b11` white).
    """
    total = int(width) * int(height)
    out = np.zeros(total, dtype=np.uint8)
    pos = 0
    i = 0
    n = len(data)
    prev_val = 0

    while i < n:
        b0 = data[i]
        i += 1
        chunk_type = (b0 >> 6) & 0x03

        if chunk_type == 0b10:
            # Diff-from-previous-pixel chunk: [10][sign:1][len_flag:1][diff:4]
            sign = (b0 >> 5) & 0x01
            diff = b0 & 0x0F
            if (b0 >> 4) & 0x01:
                if i >= n:
                    raise ValueError("Truncated diff run-length byte in GOO RLE stream")
                count = data[i]
                i += 1
            else:
                count = 1
            val = (prev_val - diff) & 0xFF if sign else (prev_val + diff) & 0xFF
        else:
            len_sel = (b0 >> 4) & 0x03
            if chunk_type == 0b00:
                val = 0x00
            elif chunk_type == 0b11:
                val = 0xFF
            else:  # 0b01 greyscale
                if i >= n:
                    raise ValueError("Truncated greyscale byte in GOO RLE stream")
                val = data[i]
                i += 1

            count = b0 & 0x0F
            if len_sel >= 1:
                if i >= n:
                    raise ValueError("Truncated 12-bit length in GOO RLE stream")
                count |= data[i] << 4
                i += 1
            if len_sel >= 2:
                if i >= n:
                    raise ValueError("Truncated 20-bit length in GOO RLE stream")
                count |= data[i] << 12
                i += 1
            if len_sel >= 3:
                if i >= n:
                    raise ValueError("Truncated 28-bit length in GOO RLE stream")
                count |= data[i] << 20
                i += 1

        if count <= 0:
            raise ValueError(f"Zero-length chunk at byte offset {i}")
        if pos + count > total:
            raise ValueError(
                f"GOO RLE overflow: decoded {pos + count} pixels > expected {total}"
            )
        if val != 0:
            out[pos : pos + count] = val
        pos += count
        prev_val = val

    if pos != total:
        raise ValueError(
            f"GOO RLE short decode (must cover 100% of frame): {pos} of {total} pixels"
        )
    return out.reshape(height, width)


# ---------------------------------------------------------------------------
# Exporter
# ---------------------------------------------------------------------------


class GooExporter:
    """Elegoo `.goo` v1.2 exporter."""

    _INFO = ExporterInfo(
        id="goo",
        name="Elegoo GOO v1.2 (.goo)",
        extension=".goo",
        description="Official big-endian Elegoo .goo v1.2 format with TSMC, transitions & per-layer settings",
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
        errors = validate_basic_request(req)
        if req.printer.res_x > 0xFFFF or req.printer.res_y > 0xFFFF:
            errors.append(f"GOO resolution exceeds uint16 limit: {req.printer.res_xy}")
        return errors

    def export(self, req: ExportRequest) -> Path:
        errors = self.validate(req)
        if errors:
            raise ValueError("Invalid GOO export request: " + "; ".join(errors))

        out_path = Path(req.output_path)
        if out_path.suffix.lower() != ".goo":
            out_path = out_path.with_suffix(".goo")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        printer = req.printer
        resin = req.resin
        settings = req.settings
        n = get_layer_count(req.slice_stack)
        res_xy = printer.res_xy

        report_progress(req.progress_cb, 0.0, "Rendering GOO previews...")
        check_cancelled(req.cancel_flag)

        small_rgb = make_preview_rgb(req.slice_stack, res_xy, req.preview_rgb, SMALL_PREVIEW_SIZE)
        big_rgb = make_preview_rgb(req.slice_stack, res_xy, req.preview_rgb, BIG_PREVIEW_SIZE)
        small_bytes = encode_rgb565(small_rgb, endian=">")
        big_bytes = encode_rgb565(big_rgb, endian=">")
        assert len(small_bytes) == SMALL_PREVIEW_BYTES
        assert len(big_bytes) == BIG_PREVIEW_BYTES

        # Stream-encode layers to temporary file after reserving header space, then seek(0)
        # to patch exact print_time / total_volume / total_weight / total_price.
        # Keeps RAM flat on 7.8 GB machines even for 12K-16K multi-thousand-layer jobs!
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        layer_params = []
        lit_counts: list[int] = []

        try:
            with open(tmp_path, "wb") as f:
                f.write(b"\x00" * HEADER_TOTAL_SIZE)

                for i in range(n):
                    check_cancelled(req.cancel_flag)
                    z_mm, lh_mm, exp_override = get_layer_meta(req.slice_stack, i, settings)
                    lp = resolve_layer_params(i, z_mm, lh_mm, settings, printer, exp_override)
                    img = get_layer_image(req.slice_stack, i, res_xy)
                    lit = int(np.count_nonzero(img))
                    payload, checksum = encode_goo_rle(img)

                    layer_params.append(lp)
                    lit_counts.append(lit)

                    # data_size covers [0x55] + payload + [checksum]
                    data_size = len(payload) + 2
                    layer_hdr = struct.pack(
                        _LAYER_HEADER_FMT,
                        0,                         # pause_flag
                        0.0,                       # pause_position_z
                        lp.z_mm,                   # layer_position_z
                        lp.exposure_s,             # layer_exposure_time
                        lp.light_off_delay_s,      # layer_off_time
                        lp.rest_before_lift_s,     # before_lift_time
                        lp.rest_after_lift_s,      # after_lift_time
                        lp.rest_after_retract_s,   # after_retract_time
                        lp.lift_dist_1_mm,         # lift_distance
                        lp.lift_speed_1_mm_m,      # lift_speed
                        lp.lift_dist_2_mm,         # second_lift_distance
                        lp.lift_speed_2_mm_m,      # second_lift_speed
                        lp.retract_dist_1_mm,      # retract_distance
                        lp.retract_speed_1_mm_m,   # retract_speed
                        lp.retract_dist_2_mm,      # second_retract_distance
                        lp.retract_speed_2_mm_m,   # second_retract_speed
                        lp.pwm,                    # light_pwm
                        GOO_DELIMITER,             # 0x0D 0x0A
                        data_size,                 # data_size
                    )
                    f.write(layer_hdr)
                    f.write(bytes((GOO_LAYER_START_BYTE,)))
                    f.write(payload)
                    f.write(bytes((checksum,)))
                    f.write(GOO_DELIMITER)

                    report_progress(
                        req.progress_cb,
                        0.05 + 0.90 * ((i + 1) / max(1, n)),
                        f"Encoding GOO layer {i + 1}/{n}",
                    )

                f.write(GOO_ENDING_STRING)

                metrics = compute_export_metrics(
                    layer_params, lit_counts, printer, resin, req.estimate
                )
                now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                per_layer_flag = 1 if (
                    printer.supports_per_layer_params
                    and (
                        settings.multi_param_enabled
                        or settings.transition_layer_count > 0
                        or any(lp.exposure_s != settings.exposure_s for lp in layer_params[settings.bottom_layer_count:])
                    )
                ) else 0

                delay_mode = 1 if settings.wait_mode == "rest_time" else 0
                aa_val = int(settings.aa_level) if settings.aa_enabled else 0
                blur_val = int(settings.image_blur_px) if settings.image_blur_enabled else 0
                max_pwm = max(1, min(255, int(printer.uv_pwm_max)))
                b_pwm = max(0, min(max_pwm, int(settings.bottom_pwm)))
                n_pwm = max(0, min(max_pwm, int(settings.normal_pwm)))

                b_ld = settings.bottom_lift_dist_mm if printer.supports_tsmc else (sum(settings.bottom_lift_dist_mm), 0.0)
                n_ld = settings.lift_dist_mm if printer.supports_tsmc else (sum(settings.lift_dist_mm), 0.0)
                b_rd = settings.bottom_retract_dist_mm if printer.supports_tsmc else (sum(settings.bottom_retract_dist_mm), 0.0)
                n_rd = settings.retract_dist_mm if printer.supports_tsmc else (sum(settings.retract_dist_mm), 0.0)

                prefix = struct.pack(
                    _HEADER_PREFIX_FMT,
                    GOO_VERSION,
                    GOO_MAGIC_TAG,
                    pad_ascii("ResinSlicer v2", 32),
                    pad_ascii("2.0.0", 24),
                    pad_ascii(now_str, 24),
                    pad_ascii(printer.name or "Elegoo", 32),
                    pad_ascii(printer.machine_name or printer.name or "Elegoo", 32),
                    pad_ascii(settings.name or resin.name or "Default", 32),
                    aa_val,
                    max(0, min(255, int(settings.grey_level))),
                    max(0, min(255, blur_val)),
                )
                suffix = struct.pack(
                    _HEADER_SUFFIX_FMT,
                    n,
                    printer.res_x,
                    printer.res_y,
                    int(bool(printer.mirror_x)),
                    int(bool(printer.mirror_y)),
                    float(printer.size_x_mm),
                    float(printer.size_y_mm),
                    float(printer.size_z_mm),
                    float(settings.layer_height_mm),
                    float(settings.exposure_s),
                    delay_mode,
                    float(settings.light_off_delay_s),
                    float(settings.rest_before_lift_s),
                    float(settings.rest_after_lift_s),
                    float(settings.rest_after_retract_s),
                    float(settings.rest_before_lift_s),
                    float(settings.rest_after_lift_s),
                    float(settings.rest_after_retract_s),
                    float(settings.bottom_exposure_s),
                    max(0, int(settings.bottom_layer_count)),
                    float(b_ld[0]),
                    float(settings.bottom_lift_speed_mm_m[0]),
                    float(n_ld[0]),
                    float(settings.lift_speed_mm_m[0]),
                    float(b_rd[0]),
                    float(settings.bottom_retract_speed_mm_m[0]),
                    float(n_rd[0]),
                    float(settings.retract_speed_mm_m[0]),
                    float(b_ld[1]),
                    float(settings.bottom_lift_speed_mm_m[1]),
                    float(n_ld[1]),
                    float(settings.lift_speed_mm_m[1]),
                    float(b_rd[1]),
                    float(settings.bottom_retract_speed_mm_m[1]),
                    float(n_rd[1]),
                    float(settings.retract_speed_mm_m[1]),
                    b_pwm,
                    n_pwm,
                    per_layer_flag,
                    int(round(metrics.print_time_s)),
                    float(metrics.total_volume_ml * 1000.0),  # spec unit: mm^3
                    float(metrics.weight_g),
                    float(metrics.cost),
                    pad_ascii(resin.currency or "$", 8),
                    HEADER_TOTAL_SIZE,
                    1,  # grey_scale_level: 1 = 0..255 full 8-bit grayscale
                    max(0, int(settings.transition_layer_count)),
                )
                full_header = prefix + small_bytes + GOO_DELIMITER + big_bytes + GOO_DELIMITER + suffix
                assert len(full_header) == HEADER_TOTAL_SIZE
                f.seek(0)
                f.write(full_header)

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


def read_goo_info(
    path: Path | str,
    decode_layers: Iterable[int] = (),
    verify_all_checksums: bool = True,
) -> dict:
    """Parse and verify an Elegoo `.goo` v1.2 file.

    Verifies version, magic tag, preview delimiters, `layer_content_offset`,
    every layer's `0x55` marker, checksum `(-sum(payload)) & 0xFF`, delimiters,
    and the trailing ending string. Decodes requested layer indices into uint8 arrays.
    """
    data = Path(path).read_bytes()
    if len(data) < HEADER_TOTAL_SIZE + len(GOO_ENDING_STRING):
        raise ValueError(f"File too small to be a valid .goo v1.2 file: {len(data)} bytes")

    p = struct.unpack_from(_HEADER_PREFIX_FMT, data, 0)
    version, magic = p[0], p[1]
    if magic != GOO_MAGIC_TAG:
        raise ValueError(f"Invalid GOO magic tag: {magic!r}")

    off = HEADER_PREFIX_SIZE
    small_raw = data[off : off + SMALL_PREVIEW_BYTES]
    off += SMALL_PREVIEW_BYTES
    if data[off : off + 2] != GOO_DELIMITER:
        raise ValueError("Missing delimiter after small_preview")
    off += 2

    big_raw = data[off : off + BIG_PREVIEW_BYTES]
    off += BIG_PREVIEW_BYTES
    if data[off : off + 2] != GOO_DELIMITER:
        raise ValueError("Missing delimiter after big_preview")
    off += 2

    s = struct.unpack_from(_HEADER_SUFFIX_FMT, data, off)
    layer_count = s[0]
    res_x, res_y = s[1], s[2]
    layer_content_offset = s[44]
    if layer_content_offset != HEADER_TOTAL_SIZE:
        raise ValueError(
            f"Unexpected layer_content_offset={layer_content_offset} (expected {HEADER_TOTAL_SIZE})"
        )

    wanted = set(decode_layers)
    layers_meta: list[dict] = []
    images: dict[int, NDArray[np.uint8]] = {}
    cursor = layer_content_offset

    for idx in range(layer_count):
        if cursor + LAYER_HEADER_SIZE > len(data):
            raise ValueError(f"Truncated layer {idx} header at offset {cursor}")
        lh = struct.unpack_from(_LAYER_HEADER_FMT, data, cursor)
        cursor += LAYER_HEADER_SIZE
        if lh[17] != GOO_DELIMITER:
            raise ValueError(f"Layer {idx} missing header delimiter")
        data_size = lh[18]
        if data_size < 2 or cursor + data_size + 2 > len(data):
            raise ValueError(f"Layer {idx} invalid data_size={data_size}")

        start_byte = data[cursor]
        if start_byte != GOO_LAYER_START_BYTE:
            raise ValueError(f"Layer {idx} missing 0x55 start marker (got 0x{start_byte:02X})")
        payload = data[cursor + 1 : cursor + data_size - 1]
        checksum = data[cursor + data_size - 1]
        delim = data[cursor + data_size : cursor + data_size + 2]
        if delim != GOO_DELIMITER:
            raise ValueError(f"Layer {idx} missing trailing 0x0D 0x0A delimiter")

        if verify_all_checksums or idx in wanted:
            expected_cs = (-sum(payload)) & 0xFF
            if checksum != expected_cs:
                raise ValueError(
                    f"Layer {idx} checksum mismatch: stored 0x{checksum:02X} != computed 0x{expected_cs:02X}"
                )

        if idx in wanted:
            images[idx] = decode_goo_rle(payload, res_x, res_y)

        layers_meta.append(
            {
                "index": idx,
                "pause_flag": lh[0],
                "pause_z_mm": lh[1],
                "z_mm": lh[2],
                "exposure_s": lh[3],
                "light_off_delay_s": lh[4],
                "before_lift_s": lh[5],
                "after_lift_s": lh[6],
                "after_retract_s": lh[7],
                "lift_dist_1_mm": lh[8],
                "lift_speed_1_mm_m": lh[9],
                "lift_dist_2_mm": lh[10],
                "lift_speed_2_mm_m": lh[11],
                "retract_dist_1_mm": lh[12],
                "retract_speed_1_mm_m": lh[13],
                "retract_dist_2_mm": lh[14],
                "retract_speed_2_mm_m": lh[15],
                "pwm": lh[16],
                "data_size": data_size,
                "checksum": checksum,
            }
        )
        cursor += data_size + 2

    ending = data[cursor:]
    if ending != GOO_ENDING_STRING:
        raise ValueError(f"Invalid GOO ending string: {ending!r}")

    return {
        "version": unpad_ascii(version),
        "magic": magic,
        "software_info": unpad_ascii(p[2]),
        "software_version": unpad_ascii(p[3]),
        "file_time": unpad_ascii(p[4]),
        "printer_name": unpad_ascii(p[5]),
        "printer_type": unpad_ascii(p[6]),
        "profile_name": unpad_ascii(p[7]),
        "aa_level": p[8],
        "grey_level": p[9],
        "blur_level": p[10],
        "small_preview_shape": decode_rgb565(small_raw, *SMALL_PREVIEW_SIZE, endian=">").shape,
        "big_preview_shape": decode_rgb565(big_raw, *BIG_PREVIEW_SIZE, endian=">").shape,
        "layer_count": layer_count,
        "res": (res_x, res_y),
        "mirror": (bool(s[3]), bool(s[4])),
        "size_xyz": (s[5], s[6], s[7]),
        "layer_thickness": s[8],
        "exposure_s": s[9],
        "exposure_delay_mode": s[10],
        "turn_off_time_s": s[11],
        "bottom_rest_s": (s[12], s[13], s[14]),
        "normal_rest_s": (s[15], s[16], s[17]),
        "bottom_exposure_s": s[18],
        "bottom_layers": s[19],
        "bottom_lift_dist_mm": (s[20], s[28]),
        "bottom_lift_speed_mm_m": (s[21], s[29]),
        "lift_dist_mm": (s[22], s[30]),
        "lift_speed_mm_m": (s[23], s[31]),
        "bottom_retract_dist_mm": (s[24], s[32]),
        "bottom_retract_speed_mm_m": (s[25], s[33]),
        "retract_dist_mm": (s[26], s[34]),
        "retract_speed_mm_m": (s[27], s[35]),
        "bottom_pwm": s[36],
        "normal_pwm": s[37],
        "per_layer_settings": bool(s[38]),
        "print_time_s": s[39],
        "total_volume_mm3": s[40],
        "total_weight_g": s[41],
        "total_price": s[42],
        "price_unit": unpad_ascii(s[43]),
        "layer_content_offset": layer_content_offset,
        "grey_scale_level": s[45],
        "transition_layers": s[46],
        "layers": layers_meta,
        "images": images,
        "ending_ok": True,
    }
