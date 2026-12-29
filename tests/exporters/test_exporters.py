"""Standalone verification suite for `slicer.exporters`.

Run with:
    python tests/exporters/test_exporters.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import unittest
import zlib

import numpy as np

# Ensure repository root is importable when run as a script
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slicer.exporters import (  # noqa: E402
    FIXED_COLOR_TABLE,
    ExportCancelledError,
    Exporter,
    ExportRequest,
    GooExporter,
    LCDPattern,
    PngStackExporter,
    PwmbExporter,
    SDCPClient,
    SDCPCommand,
    SDCPUploadError,
    SL1Exporter,
    SL1SExporter,
    SUPPORTED_PATTERNS,
    build_request_envelope,
    build_ws_frame,
    compute_ws_accept,
    create_default_registry,
    decode_goo_rle,
    decode_pw0,
    default_registry,
    encode_goo_rle,
    encode_pw0,
    generate_lcd_test_pattern,
    generate_rerf_plate,
    parse_discovery_packet,
    parse_ws_frame,
    read_goo_info,
    read_png_stack_info,
    read_pwmb_info,
    read_sl1_info,
)
from slicer.model.contracts import (  # noqa: E402
    EncodedLayer,
    HeightRange,
    PrinterProfile,
    PrintSettings,
    ResinProfile,
)
from slicer.model.slice_data import encode_layer_image  # noqa: E402


def _make_rle_u8_zlib_layer(
    img: np.ndarray,
    layer_index: int,
    z_mm: float,
    layer_height_mm: float = 0.05,
) -> EncodedLayer:
    """Build an `rle_u8_zlib` EncodedLayer matching `native_core::encode::encode_layer_rle_zlib`."""
    h, w = img.shape
    flat = np.ascontiguousarray(img, dtype=np.uint8).reshape(-1)
    starts = np.concatenate(([0], np.flatnonzero(flat[1:] != flat[:-1]) + 1))
    lengths = np.diff(np.append(starts, flat.size)).astype("<u4")
    vals = flat[starts].astype(np.uint8)
    raw = struct.pack("<III", h, w, lengths.size) + lengths.tobytes() + vals.tobytes()
    return EncodedLayer(
        layer_index=layer_index,
        z_mm=z_mm,
        crop=(0, 0, w, h),
        data_zlib=zlib.compress(raw, level=1),
        lit_px=int(np.count_nonzero(flat)),
        encoding="rle_u8_zlib",
        layer_height_mm=layer_height_mm,
    )


def _make_test_fixture(res_xy: tuple[int, int] = (256, 160), n_layers: int = 10):
    """Create deterministic multi-pattern test layers (8-bit AA, solid, empty, rle_u8_zlib)."""
    w, h = res_xy
    printer = PrinterProfile(
        id="test_rd_12k",
        name="Custom R&D Test",
        vendor="CustomLab",
        machine_name="R&D-MSLA-Pro",
        res_xy=(w, h),
        size_xyz=(128.0, 80.0, 150.0),
        mirror_x=True,
        mirror_y=False,
        uv_pwm_max=255,
        supports_tsmc=True,
        supports_per_layer_params=True,
        export_format="goo",
        gcode_start="; START {job_name} {layer_count}x{layer_height_mm}",
        gcode_layer="G1 Z{z_mm} ; L{layer} EXP={exposure_s} PWM={pwm}",
        gcode_end="; END {job_name} H={height_mm}",
    )
    resin = ResinProfile(
        id="std_grey",
        name="Engineering Grey",
        brand="TestResin",
        density_g_ml=1.15,
        cost_per_liter=40.0,
        currency="USD",
    )
    settings = PrintSettings(
        name="TSMC 0.05mm",
        layer_height_mm=0.05,
        bottom_layer_count=2,
        bottom_exposure_s=24.0,
        bottom_pwm=255,
        transition_layer_count=3,
        transition_type="linear",
        exposure_s=2.5,
        normal_pwm=220,
        wait_mode="rest_time",
        rest_before_lift_s=0.5,
        rest_after_lift_s=0.2,
        rest_after_retract_s=1.2,
        bottom_lift_dist_mm=(2.5, 4.5),
        bottom_lift_speed_mm_m=(42.0, 180.0),
        bottom_retract_dist_mm=(4.5, 2.5),
        bottom_retract_speed_mm_m=(180.0, 54.0),
        lift_dist_mm=(3.0, 4.0),
        lift_speed_mm_m=(60.0, 240.0),
        retract_dist_mm=(4.0, 3.0),
        retract_speed_mm_m=(240.0, 72.0),
        aa_enabled=True,
        aa_level=4,
        grey_level=128,
        multi_param_enabled=True,
        height_ranges=[
            HeightRange(z_min_mm=0.35, z_max_mm=1.0, overrides={"exposure_s": 3.1, "normal_pwm": 200})
        ],
    )

    raw_images: list[np.ndarray] = []
    layers: list[EncodedLayer] = []
    for i in range(n_layers):
        img = np.zeros((h, w), dtype=np.uint8)
        if i == 0:
            # Solid rectangle + 16-level grayscale ramp
            img[20:140, 30:220] = 255
            for g in range(16):
                img[5:15, 10 + g * 12 : 10 + (g + 1) * 12] = np.uint8((g << 4) | g)
        elif i == 1:
            # Full white frame (tests >4095 single run!)
            img[:, :] = 255
        elif i == 2:
            # Full black / empty layer
            pass
        elif i == 3:
            # Fine grayscale gradient + checkerboard (tests every RLE run size & 8-bit grey)
            yy, xx = np.indices((h, w))
            img = ((xx * 3 + yy * 5) % 256).astype(np.uint8)
        else:
            # Shifting circle + AA edge shades
            yy, xx = np.indices((h, w))
            cx = 60 + (i * 15) % (w - 120)
            cy = 40 + (i * 11) % (h - 80)
            dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            img[dist <= 22.0] = 255
            edge = (dist > 22.0) & (dist <= 26.0)
            img[edge] = np.clip((26.0 - dist[edge]) / 4.0 * 255.0, 1, 254).astype(np.uint8)

        raw_images.append(img)
        z_mm = round((i + 1) * settings.layer_height_mm, 5)
        if i == 4:
            layers.append(_make_rle_u8_zlib_layer(img, i, z_mm, settings.layer_height_mm))
        else:
            layers.append(encode_layer_image(img, i, z_mm, settings.layer_height_mm))

    preview = np.zeros((180, 240, 3), dtype=np.uint8)
    preview[:, :, 0] = 40
    preview[30:150, 40:200, 1] = 190
    preview[50:130, 70:170, 2] = 240
    return printer, resin, settings, layers, raw_images, preview


# ---------------------------------------------------------------------------
# Mock Sockets for Offline SDCP v3.0.0 Tests
# ---------------------------------------------------------------------------


class _MockUDPSocket:
    def __init__(self, responses: list[tuple[bytes, tuple[str, int]]]) -> None:
        self.sent: list[tuple[bytes, tuple[str, int]]] = []
        self._responses = list(responses)
        self.closed = False

    def settimeout(self, _t: float) -> None:
        pass

    def sendto(self, data: bytes, addr: tuple[str, int]) -> int:
        self.sent.append((data, addr))
        return len(data)

    def recvfrom(self, _bufsize: int) -> tuple[bytes, tuple[str, int]]:
        if self._responses:
            return self._responses.pop(0)
        raise socket.timeout("no more mock packets")

    def close(self) -> None:
        self.closed = True


class _MockWSSocket:
    """In-memory mock TCP socket speaking RFC 6455 server-side for SDCP tests."""

    def __init__(self, reply_builder) -> None:
        self._reply_builder = reply_builder
        self._recv_buf = bytearray()
        self._upgraded = False
        self.received_frames: list[tuple[bool, int, bytes]] = []
        self.closed = False

    def settimeout(self, _t: float) -> None:
        pass

    def sendall(self, data: bytes) -> None:
        if not self._upgraded:
            text = data.decode("iso-8859-1")
            ws_key = ""
            for line in text.split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    ws_key = line.split(":", 1)[1].strip()
            accept = compute_ws_accept(ws_key)
            resp = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept}\r\n\r\n"
            ).encode("ascii")
            self._recv_buf.extend(resp)
            self._upgraded = True
            return

        # Parse incoming client frame(s)
        pos = 0
        raw = bytes(data)

        def _take(n: int) -> bytes:
            nonlocal pos
            out = raw[pos : pos + n]
            pos += n
            return out

        fin, opcode, payload = parse_ws_frame(_take)
        self.received_frames.append((fin, opcode, payload))
        if opcode == 0x1:  # TEXT
            req_obj = json.loads(payload.decode("utf-8"))
            # First push a server PING to verify client auto-PONG handling!
            self._recv_buf.extend(build_ws_frame(b"hb", opcode=0x9, fin=True, masked=False))
            # Then push a fragmented 2-part JSON response to verify reassembly!
            reply_bytes = json.dumps(self._reply_builder(req_obj)).encode("utf-8")
            mid = len(reply_bytes) // 2
            self._recv_buf.extend(build_ws_frame(reply_bytes[:mid], opcode=0x1, fin=False, masked=False))
            self._recv_buf.extend(build_ws_frame(reply_bytes[mid:], opcode=0x0, fin=True, masked=False))

    def recv(self, bufsize: int) -> bytes:
        if not self._recv_buf:
            return b""
        out = bytes(self._recv_buf[:bufsize])
        del self._recv_buf[:bufsize]
        return out

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


class TestExportersAndRD(unittest.TestCase):
    def test_registry_lookup_and_validation(self) -> None:
        reg = create_default_registry()
        ids = {info.id for info in reg.list_exporters()}
        self.assertTrue({"goo", "sl1s", "sl1", "pwmb", "png_stack", "png_zip"}.issubset(ids))
        self.assertIsInstance(reg.get("goo"), Exporter)
        self.assertEqual(reg.get_by_extension(".goo").info.id, "goo")
        self.assertEqual(reg.get_by_extension("SL1S").info.id, "sl1s")
        self.assertEqual(reg.get_by_extension(".pwmb").info.id, "pwmb")
        self.assertEqual(reg.get_for_path(Path("out_folder")).info.id, "png_stack")
        self.assertIs(default_registry(), default_registry())

        printer, resin, settings, _layers, _raw, _prev = _make_test_fixture()
        empty_req = ExportRequest(
            slice_stack=[],
            printer=printer,
            resin=resin,
            settings=settings,
            output_path=Path("empty.goo"),
        )
        with self.assertRaises(ValueError):
            reg.export(empty_req, exporter_id="goo")

    def test_sl1s_and_sl1_roundtrip(self) -> None:
        printer, resin, settings, layers, raw_images, preview = _make_test_fixture()
        with tempfile.TemporaryDirectory() as td:
            out_sl1s = Path(td) / "part.sl1s"
            progress_vals: list[float] = []
            req = ExportRequest(
                slice_stack=layers,
                printer=printer,
                resin=resin,
                settings=settings,
                preview_rgb=preview,
                output_path=out_sl1s,
                job_name="cal_part",
                progress_cb=lambda f, _m: progress_vals.append(f),
            )
            written = SL1SExporter().export(req)
            self.assertEqual(written, out_sl1s)
            self.assertTrue(out_sl1s.is_file())
            self.assertEqual(progress_vals[-1], 1.0)

            info = read_sl1_info(out_sl1s, decode_layers=range(len(layers)))
            self.assertEqual(info["layer_count"], len(layers))
            self.assertEqual(info["config"]["printerModel"], "SL1S")
            self.assertEqual(info["config"]["action"], "print")
            self.assertEqual(info["config"]["numSlow"], "2")
            self.assertEqual(info["config"]["numFade"], "3")
            self.assertEqual(info["config"]["numFast"], str(len(layers) - 5))
            self.assertEqual(info["thumbnails"]["thumbnail/thumbnail400x400.png"], (400, 400))
            self.assertEqual(info["thumbnails"]["thumbnail/thumbnail800x480.png"], (800, 480))
            self.assertEqual(info["prusaslicer"]["display_pixels_x"], str(printer.res_x))
            self.assertEqual(info["prusaslicer"]["display_pixels_y"], str(printer.res_y))

            for i, expected in enumerate(raw_images):
                np.testing.assert_array_equal(info["images"][i], expected)

            # Also verify SL1 exporter
            out_sl1 = Path(td) / "part.sl1"
            req.output_path = out_sl1
            SL1Exporter(model="SL1").export(req)
            info_sl1 = read_sl1_info(out_sl1, decode_layers=(0, 3))
            self.assertEqual(info_sl1["config"]["printerModel"], "SL1")
            np.testing.assert_array_equal(info_sl1["images"][3], raw_images[3])

    def test_goo_v12_roundtrip_coverage_and_checksums(self) -> None:
        printer, resin, settings, layers, raw_images, preview = _make_test_fixture()

        # Verify large 20-bit RLE run (> 65535 identical pixels) & checksum directly
        big_img = np.zeros((300, 300), dtype=np.uint8)  # 90,000 pixels -> 20-bit black run
        big_img[100:105, 50:200] = 173
        big_img[200:250, :] = 255  # 15,000 white pixels -> 20-bit white run
        payload, cs = encode_goo_rle(big_img)
        self.assertEqual((sum(payload) + cs) & 0xFF, 0)
        np.testing.assert_array_equal(decode_goo_rle(payload, 300, 300), big_img)

        # Verify decoder rejects short-coverage streams (<100% pixels)
        with self.assertRaises(ValueError):
            decode_goo_rle(payload, 301, 300)

        # Verify diff-chunk (0b10) decoding path in decode_goo_rle
        # 1 pixel of grey=100 (0x41, 100), then +5 diff (0b10_0_0_0101 = 0x85 -> 105),
        # then -3 diff x2 (0b10_1_1_0011 = 0xB3, 2 -> 102, 102)
        diff_stream = bytes([0x41, 100, 0x85, 0xB3, 2])
        np.testing.assert_array_equal(
            decode_goo_rle(diff_stream, 4, 1),
            np.array([[100, 105, 102, 102]], dtype=np.uint8),
        )

        with tempfile.TemporaryDirectory() as td:
            out_goo = Path(td) / "saturn_job.goo"
            req = ExportRequest(
                slice_stack=layers,
                printer=printer,
                resin=resin,
                settings=settings,
                preview_rgb=preview,
                output_path=out_goo,
            )
            written = GooExporter().export(req)
            self.assertEqual(written, out_goo)

            info = read_goo_info(out_goo, decode_layers=range(len(layers)), verify_all_checksums=True)
            self.assertEqual(info["version"], "V3.0")
            self.assertEqual(info["magic"], b"\x07\x00\x00\x00DLP\x00")
            self.assertEqual(info["res"], printer.res_xy)
            self.assertEqual(info["mirror"], (True, False))
            self.assertEqual(info["small_preview_shape"], (116, 116, 3))
            self.assertEqual(info["big_preview_shape"], (290, 290, 3))
            self.assertEqual(info["layer_count"], len(layers))
            self.assertEqual(info["grey_scale_level"], 1)
            self.assertTrue(info["per_layer_settings"])
            self.assertEqual(info["transition_layers"], 3)
            self.assertTrue(info["ending_ok"])

            # Verify TSMC 2-stage header values
            self.assertAlmostEqual(info["bottom_lift_dist_mm"][0], 2.5, places=4)
            self.assertAlmostEqual(info["bottom_lift_dist_mm"][1], 4.5, places=4)
            self.assertAlmostEqual(info["lift_speed_mm_m"][0], 60.0, places=3)
            self.assertAlmostEqual(info["lift_speed_mm_m"][1], 240.0, places=3)
            self.assertAlmostEqual(info["retract_speed_mm_m"][1], 72.0, places=3)

            # Verify per-layer transition ramp (layers 2, 3, 4) & Z-range override (z >= 0.35 -> layer 6+)
            lmeta = info["layers"]
            self.assertAlmostEqual(lmeta[0]["exposure_s"], 24.0, places=3)
            self.assertAlmostEqual(lmeta[1]["exposure_s"], 24.0, places=3)
            # Linear transition between 24.0 and 2.5 over 3 layers: f = 0.25, 0.50, 0.75
            self.assertAlmostEqual(lmeta[2]["exposure_s"], 18.625, places=3)
            self.assertAlmostEqual(lmeta[3]["exposure_s"], 13.25, places=3)
            self.assertAlmostEqual(lmeta[4]["exposure_s"], 7.875, places=3)
            self.assertAlmostEqual(lmeta[5]["exposure_s"], 2.5, places=3)
            # Layer 6 has z = 0.35 mm -> HeightRange override exposure_s = 3.1, pwm = 200
            self.assertAlmostEqual(lmeta[6]["exposure_s"], 3.1, places=3)
            self.assertEqual(lmeta[6]["pwm"], 200)

            # Pixel-exact decode of EVERY layer!
            for i, expected in enumerate(raw_images):
                np.testing.assert_array_equal(info["images"][i], expected)

            # Corrupt a single payload byte and confirm checksum verification catches it
            corrupt_path = Path(td) / "corrupt.goo"
            raw_bytes = bytearray(out_goo.read_bytes())
            # Flip byte inside layer 0 payload (right after header + layer_header + 0x55)
            flip_pos = info["layer_content_offset"] + 74 + 1
            raw_bytes[flip_pos] ^= 0x01
            corrupt_path.write_bytes(bytes(raw_bytes))
            with self.assertRaises(ValueError):
                read_goo_info(corrupt_path, verify_all_checksums=True)

    def test_pwmb_v516_upgrades_tsmc_transitions_and_fixed_color_table(self) -> None:
        printer, resin, settings, layers, raw_images, preview = _make_test_fixture()
        with tempfile.TemporaryDirectory() as td:
            out_pwmb = Path(td) / "photon_job.pwmb"
            req = ExportRequest(
                slice_stack=layers,
                printer=printer,
                resin=resin,
                settings=settings,
                preview_rgb=preview,
                output_path=out_pwmb,
            )
            written = PwmbExporter().export(req)
            self.assertEqual(written, out_pwmb)

            info = read_pwmb_info(out_pwmb, decode_layers=range(len(layers)))
            self.assertEqual(info["mark"], "ANYCUBIC")
            self.assertEqual(info["version"], 516)
            self.assertEqual(info["res"], printer.res_xy)
            self.assertEqual(info["layers"], len(layers))
            self.assertEqual(info["advanced_mode"], 1)
            self.assertEqual(info["per_layer_settings"], 1)
            self.assertEqual(info["transition_layer_count"], 3)
            self.assertAlmostEqual(info["wait"], 1.2, places=4)

            # Verify FIXED 4-bit color table (the last nibble is 255, the steps are even)
            self.assertEqual(info["color_table"], list(FIXED_COLOR_TABLE))
            self.assertEqual(info["color_table"][0], 0)
            self.assertEqual(info["color_table"][8], 136)
            self.assertEqual(info["color_table"][15], 255)

            # Verify EXTRA table TSMC stage-1 and stage-2 speeds (mm/s) & distances (mm)
            ex = info["extra"]
            self.assertEqual(ex["bottom_step_count"], 2)
            self.assertEqual(ex["normal_step_count"], 2)
            self.assertAlmostEqual(ex["bottom_stage1"]["lift_mm"], 2.5, places=4)
            self.assertAlmostEqual(ex["bottom_stage2"]["lift_mm"], 4.5, places=4)
            self.assertAlmostEqual(ex["bottom_stage1"]["lift_speed_mm_s"], 42.0 / 60.0, places=4)
            self.assertAlmostEqual(ex["bottom_stage2"]["retract_speed_mm_s"], 54.0 / 60.0, places=4)
            self.assertAlmostEqual(ex["normal_stage1"]["lift_mm"], 3.0, places=4)
            self.assertAlmostEqual(ex["normal_stage2"]["lift_mm"], 4.0, places=4)
            self.assertAlmostEqual(ex["normal_stage1"]["retract_speed_mm_s"], 240.0 / 60.0, places=4)
            self.assertAlmostEqual(ex["normal_stage2"]["retract_speed_mm_s"], 72.0 / 60.0, places=4)

            # Verify per-layer transition exposures in LAYERDEF
            self.assertAlmostEqual(info["layer_defs"][0][4], 24.0, places=3)
            self.assertAlmostEqual(info["layer_defs"][3][4], 13.25, places=3)
            self.assertAlmostEqual(info["layer_defs"][6][4], 3.1, places=3)

            # Verify exact 4-bit PW0 quantization roundtrip for every layer
            for i, expected in enumerate(raw_images):
                nib = (expected >> 4).astype(np.uint8)
                expected_4bit = ((nib << 4) | nib).astype(np.uint8)
                np.testing.assert_array_equal(info["images"][i], expected_4bit)

            # Double-check standalone encode_pw0 / decode_pw0
            test_img = raw_images[3]
            nib = (test_img >> 4).astype(np.uint8)
            np.testing.assert_array_equal(
                decode_pw0(encode_pw0(test_img), *printer.res_xy),
                ((nib << 4) | nib).astype(np.uint8),
            )

    def test_png_stack_folder_and_zip_with_rd_dumps(self) -> None:
        printer, resin, settings, layers, raw_images, preview = _make_test_fixture()
        with tempfile.TemporaryDirectory() as td:
            # 1. Directory export with raw .npy + 16-bit debug PNGs
            out_dir = Path(td) / "rd_dump"
            req = ExportRequest(
                slice_stack=layers,
                printer=printer,
                resin=resin,
                settings=settings,
                preview_rgb=preview,
                output_path=out_dir,
                job_name="rd_test_1",
            )
            PngStackExporter(save_raw_npy=True, save_16bit_debug=True).export(req)
            info = read_png_stack_info(out_dir, decode_layers=(0, 3, 6))
            manifest = info["manifest"]
            self.assertEqual(info["layer_count"], len(layers))
            self.assertTrue(manifest["has_raw_npy"])
            self.assertTrue(manifest["has_16bit_debug"])
            self.assertIn("; START rd_test_1 10x0.0500", manifest["gcode_hooks"]["start"])
            self.assertIn("EXP=3.100 PWM=200", manifest["layers"][6]["gcode"])
            self.assertEqual(manifest["layers"][0]["tsmc"]["lift_dist_mm"], [2.5, 4.5])
            for idx in (0, 3, 6):
                np.testing.assert_array_equal(info["images"][idx], raw_images[idx])
                np.testing.assert_array_equal(info["raw_arrays"][idx], raw_images[idx])
                np.testing.assert_array_equal(
                    info["debug16_images"][idx], raw_images[idx].astype(np.uint16) * 257
                )

            # 2. ZIP export via registry dispatch
            out_zip = Path(td) / "rd_stack.zip"
            req.output_path = out_zip
            default_registry().export(req)
            zinfo = read_png_stack_info(out_zip, decode_layers=(0, 4))
            self.assertEqual(zinfo["layer_count"], len(layers))
            np.testing.assert_array_equal(zinfo["images"][0], raw_images[0])
            np.testing.assert_array_equal(zinfo["images"][4], raw_images[4])

    def test_cancellation_aborts_export_cleanly(self) -> None:
        printer, resin, settings, layers, _raw, _prev = _make_test_fixture()
        cancel = threading.Event()
        cancel.set()
        with tempfile.TemporaryDirectory() as td:
            out_goo = Path(td) / "cancelled.goo"
            req = ExportRequest(
                slice_stack=layers,
                printer=printer,
                resin=resin,
                settings=settings,
                output_path=out_goo,
                cancel_flag=cancel,
            )
            with self.assertRaises(ExportCancelledError):
                GooExporter().export(req)
            self.assertFalse(out_goo.exists())

    def test_rd_calibrator_patterns_and_rerf_export(self) -> None:
        res = (320, 200)
        for pat in SUPPORTED_PATTERNS:
            img = generate_lcd_test_pattern(res, pat)
            self.assertEqual(img.shape, (res[1], res[0]))
            self.assertEqual(img.dtype, np.uint8)

        self.assertTrue(np.all(generate_lcd_test_pattern(res, LCDPattern.WHITE_FULL) == 255))
        self.assertTrue(np.all(generate_lcd_test_pattern(res, LCDPattern.BLACK_FULL) == 0))
        grad = generate_lcd_test_pattern(res, LCDPattern.GRADIENT_16)
        self.assertEqual(sorted(np.unique(grad).tolist()), list(FIXED_COLOR_TABLE))

        with self.assertRaises(ValueError):
            generate_lcd_test_pattern(res, "nonexistent_pattern")

        # Generate 8-zone R_E_R_F plate and verify end-to-end export to .goo & .sl1s!
        printer = PrinterProfile(
            id="custom_rd",
            name="Custom R&D",
            res_xy=(640, 400),
            size_xyz=(128.0, 80.0, 150.0),
        )
        resin = ResinProfile(name="Calib Grey")
        rerf = generate_rerf_plate(
            printer,
            base_exposure_s=1.5,
            step_s=0.25,
            count=8,
            layer_height_mm=0.05,
            total_height_mm=0.6,
            include_mesh=True,
        )
        self.assertEqual(len(rerf.zones), 8)
        self.assertAlmostEqual(rerf.zones[0].exposure_s, 1.5)
        self.assertAlmostEqual(rerf.zones[-1].exposure_s, 3.25)
        self.assertIsNotNone(rerf.mesh_verts)
        self.assertIsNotNone(rerf.mesh_faces)
        self.assertEqual(rerf.mesh_verts.shape, (8 * 8, 3))
        self.assertEqual(rerf.mesh_faces.shape, (8 * 12, 3))
        self.assertGreater(rerf.layer_count, 6)

        with tempfile.TemporaryDirectory() as td:
            goo_path = Path(td) / "rerf.goo"
            sl1s_path = Path(td) / "rerf.sl1s"
            req_goo = ExportRequest(
                slice_stack=rerf,
                printer=printer,
                resin=resin,
                settings=rerf.recommended_settings,
                output_path=goo_path,
            )
            default_registry().export(req_goo)
            ginfo = read_goo_info(goo_path, decode_layers=(0, rerf.layer_count - 1))
            np.testing.assert_array_equal(ginfo["images"][0], rerf.get_layer_image(0))
            np.testing.assert_array_equal(
                ginfo["images"][rerf.layer_count - 1],
                rerf.get_layer_image(rerf.layer_count - 1),
            )

            req_sl1s = ExportRequest(
                slice_stack=rerf,
                printer=printer,
                resin=resin,
                settings=rerf.recommended_settings,
                output_path=sl1s_path,
            )
            default_registry().export(req_sl1s)
            sinfo = read_sl1_info(sl1s_path, decode_layers=(0,))
            np.testing.assert_array_equal(sinfo["images"][0], rerf.get_layer_image(0))

    def test_sdcp_discovery_upload_and_websocket_framing(self) -> None:
        # 1. UDP Discovery parsing + deduplication (mocked socket, no network)
        pkt_printer1 = json.dumps(
            {
                "Id": "dev-001",
                "Data": {
                    "Name": "Saturn 4 Ultra Lab",
                    "MachineName": "ELEGOO Saturn 4 Ultra",
                    "BrandName": "ELEGOO",
                    "MainboardIP": "192.168.1.42",
                    "MainboardID": "mb-123456",
                    "ProtocolVersion": "V3.0.0",
                    "FirmwareVersion": "V1.2.4",
                },
            }
        ).encode("utf-8")
        self.assertIsNone(parse_discovery_packet(b"M99999"))
        self.assertIsNone(parse_discovery_packet(b"not-json"))
        parsed = parse_discovery_packet(pkt_printer1)
        self.assertIsNotNone(parsed)
        assert parsed is not None
        self.assertEqual(parsed.mainboard_ip, "192.168.1.42")
        self.assertEqual(parsed.mainboard_id, "mb-123456")

        mock_udp = _MockUDPSocket(
            [
                (b"M99999", ("192.168.1.10", 3000)),  # echoed query ignored
                (pkt_printer1, ("192.168.1.42", 3000)),
                (pkt_printer1, ("192.168.1.42", 3000)),  # duplicate ignored
            ]
        )
        client = SDCPClient(chunk_size=1024)  # 1 KiB chunks for fast multi-chunk test
        found = client.discover_printers(timeout_s=0.1, sock_factory=lambda: mock_udp)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].name, "Saturn 4 Ultra Lab")
        self.assertEqual(mock_udp.sent, [(b"M99999", ("255.255.255.255", 3000))])

        # 2. Chunked HTTP Upload verification (multi-chunk, MD5, progress, error handling)
        with tempfile.TemporaryDirectory() as td:
            payload_data = bytes((i * 37) & 0xFF for i in range(2500))  # 3 chunks (1024+1024+452)
            fpath = Path(td) / "model.goo"
            fpath.write_bytes(payload_data)
            expected_md5 = hashlib.md5(payload_data).hexdigest()

            recorded_chunks: list[tuple[str, dict[str, str], bytes]] = []
            progress_log: list[float] = []

            def fake_post(url: str, headers: dict[str, str], body: bytes, _timeout: float) -> dict:
                recorded_chunks.append((url, headers, body))
                return {"code": "000000", "messages": None, "data": {}}

            res = client.upload_file(
                "192.168.1.42",
                fpath,
                progress_cb=lambda f, _m: progress_log.append(f),
                http_post=fake_post,
            )
            self.assertEqual(res["chunks"], 3)
            self.assertEqual(res["md5"], expected_md5)
            self.assertEqual(res["total_size"], 2500)
            self.assertEqual(progress_log[-1], 1.0)
            self.assertTrue(all(u == "http://192.168.1.42:3030/uploadFile/upload" for u, _, _ in recorded_chunks))
            for _, _, body in recorded_chunks:
                self.assertIn(expected_md5.encode("ascii"), body)
                self.assertIn(b'name="Check"\r\n\r\n1', body)

            # Error path: printer rejects chunk with non-000000 code
            with self.assertRaises(SDCPUploadError):
                client.upload_file(
                    "192.168.1.42",
                    fpath,
                    http_post=lambda _u, _h, _b, _t: {"code": "111111", "messages": "MD5 mismatch"},
                )

        # 3. RFC 6455 WebSocket framing (short <126, extended 16-bit, masked/unmasked)
        for sample in (b"hello", b"A" * 300, b"B" * 70000):
            frame = build_ws_frame(sample, opcode=0x1, fin=True, masked=True, mask_key=b"\x12\x34\x56\x78")
            idx = 0

            def take(n: int, buf: bytes = frame) -> bytes:
                nonlocal idx
                chunk = buf[idx : idx + n]
                idx += n
                return chunk

            fin, op, decoded = parse_ws_frame(take)
            self.assertTrue(fin)
            self.assertEqual(op, 0x1)
            self.assertEqual(decoded, sample)

        # 4. SDCP JSON command envelope + mock WebSocket roundtrip (incl. PING->PONG & fragmentation)
        env = build_request_envelope("mb-123456", SDCPCommand.START_PRINT, {"Filename": "model.goo", "StartLayer": 0})
        self.assertEqual(env["Topic"], "sdcp/request/mb-123456")
        self.assertEqual(env["Data"]["Cmd"], 128)
        self.assertEqual(env["Data"]["Data"]["Filename"], "model.goo")

        def reply_fn(req_obj: dict) -> dict:
            return {
                "Id": req_obj["Id"],
                "Topic": f"sdcp/response/{req_obj['Data']['MainboardID']}",
                "Data": {
                    "Cmd": req_obj["Data"]["Cmd"],
                    "RequestID": req_obj["Data"]["RequestID"],
                    "MainboardID": req_obj["Data"]["MainboardID"],
                    "Data": {"Ack": 0},
                },
            }

        for cmd_call in (
            lambda s: client.get_status("192.168.1.42", "mb-123456", sock=s),
            lambda s: client.get_attributes("192.168.1.42", "mb-123456", sock=s),
            lambda s: client.start_print("192.168.1.42", "mb-123456", "model.goo", 0, sock=s),
            lambda s: client.pause_print("192.168.1.42", "mb-123456", sock=s),
            lambda s: client.resume_print("192.168.1.42", "mb-123456", sock=s),
            lambda s: client.stop_print("192.168.1.42", "mb-123456", sock=s),
            lambda s: client.list_files("192.168.1.42", "mb-123456", sock=s),
            lambda s: client.delete_files("192.168.1.42", "mb-123456", ["model.goo"], sock=s),
        ):
            mock_ws = _MockWSSocket(reply_fn)
            resp = cmd_call(mock_ws)
            self.assertEqual(resp["Data"]["Data"]["Ack"], 0)
            # Confirm client sent TEXT request, PONG to server PING, and CLOSE on exit
            opcodes = [op for _fin, op, _p in mock_ws.received_frames]
            self.assertIn(0x1, opcodes)
            self.assertIn(0xA, opcodes)  # PONG
            self.assertIn(0x8, opcodes)  # CLOSE

    def test_pwmb_opens_back_as_layers(self) -> None:
        """Готовый .pwmb открывается обратно: те же картинки, высоты, выдержки и сводка."""
        from slicer.exporters.pwmb_reader import load_pwmb

        printer, resin, settings, layers, raw_images, preview = _make_test_fixture()
        with tempfile.TemporaryDirectory() as td:
            out = PwmbExporter().export(
                ExportRequest(
                    slice_stack=layers, printer=printer, resin=resin, settings=settings,
                    preview_rgb=preview, output_path=Path(td) / "job.pwmb",
                )
            )
            info = read_pwmb_info(out)
            seen: list[float] = []
            stack = load_pwmb(out, progress_cb=lambda f, _m: seen.append(f))
            self.assertEqual((stack.layer_count, stack.res_xy), (len(layers), printer.res_xy))
            self.assertEqual(Path(stack.loaded_from), out)
            for i, expected in enumerate(raw_images):
                nib = (expected >> 4).astype(np.uint8)
                np.testing.assert_array_equal(stack.get_layer_image(i), (nib << 4) | nib)
                middle = layers[i].z_mm - layers[i].layer_height_mm / 2  # в заготовке записан верх слоя
                self.assertAlmostEqual(stack.layers[i].z_mm, middle, places=4)
                self.assertAlmostEqual(stack.layers[i].exposure_s, info["layer_defs"][i][4], places=4)
            self.assertAlmostEqual(stack.estimate.total_volume_ml, info["volume_ml"], places=3)
            self.assertAlmostEqual(stack.estimate.print_time_s, info["print_time"], places=1)
            self.assertIn("24", stack.file_summary)  # выдержка нижних слоёв
            self.assertTrue(seen and seen[-1] == 1.0)

            for name, data in {"half": out.read_bytes()[: out.stat().st_size // 2], "text": b"solid cube"}.items():
                bad = Path(td) / f"{name}.pwmb"
                bad.write_bytes(data)
                with self.assertRaises(ValueError):
                    load_pwmb(bad)

    def test_pw0_layer_is_cropped_without_full_decode(self) -> None:
        """Слой из файла превращается в обрезанный слой программы и совпадает с полной распаковкой."""
        from slicer.exporters.pwmb_reader import layer_from_pw0
        from slicer.model.slice_data import decode_encoded_layer

        rng = np.random.default_rng(3)
        for k in range(150):
            W, H = int(rng.integers(3, 260)), int(rng.integers(3, 80))
            full = np.zeros((H, W), np.uint8)
            if k:  # нулевой случай — пустой слой
                w, h = int(rng.integers(1, W + 1)), int(rng.integers(1, H + 1))
                x, y = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
                full[y : y + h, x : x + w] = rng.choice([0, 0, 255, 255, 17, 136], (h, w))
            if k % 7 == 0:
                full = np.repeat(np.repeat(full, 40, 1), 3, 0)  # серии длиннее 4095 пикселей
            data = encode_pw0(full)
            layer = layer_from_pw0(data, (full.shape[1], full.shape[0]), index=2, z_mm=0.125, height_mm=0.05, exposure_s=2.0)
            np.testing.assert_array_equal(decode_encoded_layer(layer, (full.shape[1], full.shape[0])), full)
            self.assertEqual(layer.lit_px, int((full > 0).sum()))
            ys, xs = np.nonzero(full)
            want = (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1) if len(xs) else (0, 0, 0, 0)
            self.assertEqual(tuple(layer.crop), tuple(int(c) for c in want))
        with self.assertRaises(ValueError):
            layer_from_pw0(encode_pw0(np.zeros((4, 4), np.uint8)), (9, 9), index=0, z_mm=0, height_mm=0.05, exposure_s=1)

    def test_pwmb_fast_encoder_matches_full_frame(self) -> None:
        """Быстрое кодирование слоя по рамке даёт те же байты, что и по полному экрану."""
        from slicer.exporters.pwmb import encode_pw0_with_count, encode_stack_layer

        rng = np.random.default_rng(7)
        for k in range(120):
            W, H = int(rng.integers(5, 300)), int(rng.integers(5, 90))
            w, h = int(rng.integers(1, W + 1)), int(rng.integers(1, H + 1))
            x, y = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
            if k % 5 == 0:
                w, x = W, 0
            part = np.repeat(rng.choice([0, 0, 255, 255, 7, 90, 250], (h, (w + 3) // 4)), 4, 1)[:, :w].astype(np.uint8)
            full = np.zeros((H, W), np.uint8)
            full[y : y + h, x : x + w] = part
            want = encode_pw0_with_count(full)
            rle = EncodedLayer(
                layer_index=0, z_mm=0.1, crop=(x, y, w, h), data_zlib=_make_rle_u8_zlib_layer(part, 0, 0.1).data_zlib,
                lit_px=1, encoding="rle_u8_zlib", layer_height_mm=0.05,
            )
            for layer in (rle, encode_layer_image(full, 0, 0.1)):
                self.assertEqual(encode_stack_layer([layer], 0, (W, H)), want)


    def test_pwmb_of_a_real_plate(self) -> None:
        """Стол M3 Plus от нарезки до файла: заголовок, слои пиксель в пиксель, подъём нижних слоёв, конец файла."""
        import trimesh

        from slicer.engine import SliceInput, SliceOpts, compute_z_schedule, slice_plate
        from slicer.model.profiles import ProfileStore
        from slicer.model.slice_data import decode_encoded_layer

        printer = ProfileStore().get_printer("anycubic_photon_m3_plus")
        settings = PrintSettings(
            layer_height_mm=0.05, bottom_layer_count=6, bottom_exposure_s=30.0, transition_layer_count=0, exposure_s=2.5,
            bottom_lift_dist_mm=(3.0, 4.0), lift_dist_mm=(2.0, 3.0),
        )
        corner = trimesh.boolean.union(
            [trimesh.creation.box((40, 10, 6)), trimesh.creation.box((10, 30, 6)).apply_translation([-15, 20, 0])],
            engine="manifold",
        ).apply_translation([-30, 0, 3])
        ball = trimesh.creation.icosphere(4, 8).apply_translation([30, -10, 8])
        z, heights, exposures = compute_z_schedule(16.0, settings)
        res = slice_plate(
            [SliceInput(str(i), m.vertices.astype(np.float32), m.faces.astype(np.uint32)) for i, m in enumerate((corner, ball))],
            z, printer.res_xy, printer.pixel_mm, SliceOpts.from_settings(settings, printer), layer_heights=heights, exposures=exposures,
        )
        last = len(res.layers) - 1
        look = (0, 5, 6, last // 2, last)
        with tempfile.TemporaryDirectory() as td:
            out = PwmbExporter().export(
                ExportRequest(
                    slice_stack=res.layers, printer=printer, resin=ResinProfile(id="r", name="R"), settings=settings,
                    preview_rgb=np.zeros((168, 224, 3), np.uint8), output_path=Path(td) / "plate.pwmb",
                )
            )
            size, info = out.stat().st_size, read_pwmb_info(out, decode_layers=look)
        self.assertEqual((info["mark"], info["version"], info["tables"]), ("ANYCUBIC", 516, 8))
        self.assertEqual((info["res"], info["layers"], info["preview"]), ((5760, 3600), last + 1, (224, 168)))
        self.assertEqual(info["machine"], "Photon Mono X 6K / M3 Plus")
        np.testing.assert_allclose((info["pixel_um"], *info["display_mm"]), (34.4, 198.15, 123.84, 245.0), atol=0.05)
        self.assertEqual((info["exposure"], info["bottom_exposure"], info["bottom_layers"]), (2.5, 30.0, 6))
        body_ml = (corner.volume + ball.volume) / 1000.0
        self.assertAlmostEqual(info["volume_ml"], body_ml, delta=0.01 * body_ml)
        defs = info["layer_defs"]  # начало, длина, подъём, скорость, выдержка, высота слоя, засвечено пикселей
        self.assertEqual([(d[2], d[4]) for d in (defs[5], defs[6])], [(7.0, 30.0), (5.0, 2.5)])
        self.assertEqual(defs[-1][0] + defs[-1][1], size)
        for i in look:
            img = decode_encoded_layer(res.layers[i], res.res_xy)
            np.testing.assert_array_equal(info["images"][i], (img >> 4) * 17)
            self.assertEqual(defs[i][6], np.count_nonzero(img))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestExportersAndRD)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
