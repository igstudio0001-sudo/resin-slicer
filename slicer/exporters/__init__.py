"""Print-file exporters, SDCP v3.0.0 LAN client, and R&D calibration toolkit for slicer."""
from __future__ import annotations

from .contracts import (
    CancelFlag,
    Exporter,
    ExporterInfo,
    ExportRequest,
    ProgressCallback,
)
from ._common import ExportCancelledError, LayerParams, resolve_layer_params
from .goo import (
    GooExporter,
    decode_goo_rle,
    encode_goo_rle,
    read_goo_info,
)
from .png_stack import PngStackExporter, read_png_stack_info
from .pwmb import (
    FIXED_COLOR_TABLE,
    PwmbExporter,
    decode_pw0,
    encode_pw0,
    read_pwmb_info,
)
from .rd_calibrator import (
    LCDPattern,
    RERFPlateResult,
    RERFZone,
    SUPPORTED_PATTERNS,
    generate_lcd_test_pattern,
    generate_rerf_plate,
)
from .registry import ExporterRegistry, create_default_registry, default_registry
from .sdcp import (
    SDCPClient,
    SDCPCommand,
    SDCPError,
    SDCPPrinter,
    SDCPUploadError,
    WebSocketError,
    build_multipart_chunk,
    build_request_envelope,
    build_ws_frame,
    compute_ws_accept,
    parse_discovery_packet,
    parse_ws_frame,
)
from .sl1 import SL1Exporter, SL1SExporter, read_sl1_info

__all__ = [
    # Contracts
    "CancelFlag",
    "Exporter",
    "ExporterInfo",
    "ExportRequest",
    "ProgressCallback",
    # Shared
    "ExportCancelledError",
    "LayerParams",
    "resolve_layer_params",
    # Registry
    "ExporterRegistry",
    "create_default_registry",
    "default_registry",
    # Exporters & Readers
    "SL1Exporter",
    "SL1SExporter",
    "read_sl1_info",
    "GooExporter",
    "encode_goo_rle",
    "decode_goo_rle",
    "read_goo_info",
    "PwmbExporter",
    "FIXED_COLOR_TABLE",
    "encode_pw0",
    "decode_pw0",
    "read_pwmb_info",
    "PngStackExporter",
    "read_png_stack_info",
    # SDCP v3.0.0 LAN Protocol
    "SDCPClient",
    "SDCPCommand",
    "SDCPError",
    "SDCPPrinter",
    "SDCPUploadError",
    "WebSocketError",
    "build_multipart_chunk",
    "build_request_envelope",
    "build_ws_frame",
    "compute_ws_accept",
    "parse_discovery_packet",
    "parse_ws_frame",
    # R&D Calibration
    "LCDPattern",
    "SUPPORTED_PATTERNS",
    "RERFZone",
    "RERFPlateResult",
    "generate_lcd_test_pattern",
    "generate_rerf_plate",
]
