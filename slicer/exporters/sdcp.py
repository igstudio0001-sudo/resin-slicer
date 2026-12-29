"""SDCP v3.0.0 LAN Client (Smart Device Control Protocol).

Implements the official `cbd-tech/SDCP-Smart-Device-Control-Protocol-V3.0.0` spec
using Python stdlib only (zero extra pip dependencies required):
- UDP broadcast discovery (`"M99999"` -> port `3000`)
- Chunked 1 MB HTTP multipart file upload (`POST http://<host>:3030/uploadFile/upload`)
  with full-file MD5 (`S-File-MD5`) and `code == "000000"` chunk verification
- Lightweight pure-stdlib RFC 6455 WebSocket client (`ws://<host>:3030/websocket`)
  and SDCP JSON request envelope (`Cmd` 0, 1, 128, 129, 130, 131, 258, 259)
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
import os
from pathlib import Path
import socket
import struct
import time
from typing import Any, Callable
import urllib.error
import urllib.request
import uuid

from slicer.exporters._common import check_cancelled, report_progress
from slicer.model.contracts import CancelFlag, ProgressCallback

SDCP_DISCOVERY_PORT = 3000
SDCP_HTTP_WS_PORT = 3030
SDCP_DISCOVERY_QUERY = b"M99999"
SDCP_DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB
WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

# RFC 6455 opcodes
WS_OP_CONT = 0x0
WS_OP_TEXT = 0x1
WS_OP_BINARY = 0x2
WS_OP_CLOSE = 0x8
WS_OP_PING = 0x9
WS_OP_PONG = 0xA


class SDCPCommand(IntEnum):
    """Core SDCP v3.0.0 command identifiers."""

    STATUS = 0
    ATTRIBUTES = 1
    START_PRINT = 128
    PAUSE_PRINT = 129
    RESUME_PRINT = 130
    STOP_PRINT = 131
    LIST_FILES = 258
    DELETE_FILES = 259


class SDCPError(RuntimeError):
    """Base error for SDCP protocol failures."""


class SDCPUploadError(SDCPError):
    """Raised when a chunked file upload fails or returns a non-000000 code."""


class WebSocketError(SDCPError):
    """Raised on RFC 6455 handshake or framing failures."""


@dataclass(frozen=True)
class SDCPPrinter:
    """Discovered SDCP v3.0.0 printer metadata."""

    name: str
    machine_name: str
    mainboard_ip: str
    mainboard_id: str
    protocol_version: str = "V3.0.0"
    firmware_version: str = ""
    brand_name: str = ""
    device_id: str = ""


# ---------------------------------------------------------------------------
# Discovery Packet Parser
# ---------------------------------------------------------------------------


def parse_discovery_packet(raw: bytes | str, source_ip: str = "") -> SDCPPrinter | None:
    """Parse a UDP reply packet from an SDCP v3.0.0 printer.

    Returns `SDCPPrinter` or `None` if the payload is not a valid SDCP reply
    (e.g., an echoed `"M99999"` broadcast packet).
    """
    text = raw.decode("utf-8", errors="replace").strip() if isinstance(raw, (bytes, bytearray)) else str(raw).strip()
    if not text or not text.startswith("{"):
        return None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict):
        return None

    data = obj.get("Data")
    if not isinstance(data, dict):
        # Some firmwares flatten attributes at top-level
        data = obj

    mainboard_id = str(data.get("MainboardID") or "").strip()
    mainboard_ip = str(data.get("MainboardIP") or source_ip or "").strip()
    if not mainboard_id and not mainboard_ip:
        return None

    return SDCPPrinter(
        name=str(data.get("Name") or data.get("MachineName") or mainboard_id or mainboard_ip),
        machine_name=str(data.get("MachineName") or data.get("Name") or ""),
        mainboard_ip=mainboard_ip,
        mainboard_id=mainboard_id,
        protocol_version=str(data.get("ProtocolVersion") or "V3.0.0"),
        firmware_version=str(data.get("FirmwareVersion") or ""),
        brand_name=str(data.get("BrandName") or ""),
        device_id=str(obj.get("Id") or ""),
    )


# ---------------------------------------------------------------------------
# SDCP Request Envelope Builder
# ---------------------------------------------------------------------------


def build_request_envelope(
    mainboard_id: str,
    cmd: int | SDCPCommand,
    data: dict[str, Any] | None = None,
    *,
    request_id: str | None = None,
    client_id: str | None = None,
    timestamp: int | None = None,
    from_code: int = 0,
) -> dict[str, Any]:
    """Build a spec-compliant SDCP v3.0.0 WebSocket JSON command envelope."""
    return {
        "Id": client_id or uuid.uuid4().hex,
        "Data": {
            "Cmd": int(cmd),
            "Data": dict(data) if data is not None else {},
            "RequestID": request_id or uuid.uuid4().hex,
            "MainboardID": str(mainboard_id),
            "TimeStamp": int(time.time() if timestamp is None else timestamp),
            "From": int(from_code),
        },
        "Topic": f"sdcp/request/{mainboard_id}",
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib RFC 6455 WebSocket Framing & Client
# ---------------------------------------------------------------------------


def compute_ws_accept(sec_websocket_key: str) -> str:
    """Compute RFC 6455 `Sec-WebSocket-Accept` header value."""
    digest = hashlib.sha1((sec_websocket_key.strip() + WS_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def build_ws_frame(
    payload: bytes,
    *,
    opcode: int = WS_OP_TEXT,
    fin: bool = True,
    masked: bool = True,
    mask_key: bytes | None = None,
) -> bytes:
    """Encode a single RFC 6455 WebSocket frame."""
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    length = len(payload)
    mask_bit = 0x80 if masked else 0x00

    header = bytearray([b0])
    if length <= 125:
        header.append(mask_bit | length)
    elif length <= 0xFFFF:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))

    if masked:
        key = mask_key if mask_key is not None else os.urandom(4)
        if len(key) != 4:
            raise ValueError("WebSocket mask_key must be exactly 4 bytes")
        header.extend(key)
        masked_payload = bytes(b ^ key[i & 3] for i, b in enumerate(payload))
        return bytes(header) + masked_payload
    return bytes(header) + payload


def parse_ws_frame(recv_exact: Callable[[int], bytes]) -> tuple[bool, int, bytes]:
    """Read and decode a single RFC 6455 frame using `recv_exact(n) -> bytes`.

    Returns `(fin, opcode, payload_bytes)`.
    """
    head = recv_exact(2)
    b0, b1 = head[0], head[1]
    fin = bool(b0 & 0x80)
    opcode = b0 & 0x0F
    is_masked = bool(b1 & 0x80)
    length = b1 & 0x7F

    if length == 126:
        length = struct.unpack("!H", recv_exact(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", recv_exact(8))[0]

    mask_key = recv_exact(4) if is_masked else None
    payload = recv_exact(length) if length > 0 else b""
    if mask_key is not None and payload:
        payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))
    return fin, opcode, payload


class _SimpleWebSocket:
    """Minimal RFC 6455 WebSocket client built purely on Python stdlib sockets."""

    def __init__(
        self,
        host: str,
        port: int = SDCP_HTTP_WS_PORT,
        path: str = "/websocket",
        timeout_s: float = 5.0,
        sock: Any | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.path = path
        self.timeout_s = float(timeout_s)
        self._sock = sock
        self._buffer = bytearray()

    def _recv_exact(self, n: int) -> bytes:
        assert self._sock is not None
        while len(self._buffer) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buffer)))
            if not chunk:
                raise WebSocketError("WebSocket connection closed unexpectedly")
            self._buffer.extend(chunk)
        out = bytes(self._buffer[:n])
        del self._buffer[:n]
        return out

    def connect(self) -> None:
        if self._sock is None:
            self._sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        else:
            if hasattr(self._sock, "settimeout"):
                self._sock.settimeout(self.timeout_s)

        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        req_lines = [
            f"GET {self.path} HTTP/1.1",
            f"Host: {self.host}:{self.port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
            "",
            "",
        ]
        self._sock.sendall("\r\n".join(req_lines).encode("ascii"))

        # Read HTTP response headers up to \r\n\r\n
        while b"\r\n\r\n" not in self._buffer:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise WebSocketError("Connection closed during WebSocket handshake")
            self._buffer.extend(chunk)

        sep_idx = self._buffer.index(b"\r\n\r\n")
        header_raw = bytes(self._buffer[:sep_idx]).decode("iso-8859-1", errors="replace")
        del self._buffer[: sep_idx + 4]

        lines = header_raw.split("\r\n")
        if not lines or "101" not in lines[0]:
            raise WebSocketError(f"WebSocket handshake failed: {lines[0] if lines else 'empty'}")

        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        expected_accept = compute_ws_accept(ws_key)
        got_accept = headers.get("sec-websocket-accept", "")
        if got_accept and got_accept != expected_accept:
            raise WebSocketError(
                f"Invalid Sec-WebSocket-Accept: got {got_accept!r}, expected {expected_accept!r}"
            )

    def send_text(self, text: str) -> None:
        assert self._sock is not None
        frame = build_ws_frame(text.encode("utf-8"), opcode=WS_OP_TEXT, fin=True, masked=True)
        self._sock.sendall(frame)

    def recv_message(self) -> str | bytes:
        """Receive one complete (possibly fragmented) text or binary WebSocket message."""
        assert self._sock is not None
        chunks: list[bytes] = []
        msg_opcode: int | None = None

        while True:
            fin, opcode, payload = parse_ws_frame(self._recv_exact)
            if opcode == WS_OP_PING:
                self._sock.sendall(
                    build_ws_frame(payload, opcode=WS_OP_PONG, fin=True, masked=True)
                )
                continue
            if opcode == WS_OP_PONG:
                continue
            if opcode == WS_OP_CLOSE:
                raise WebSocketError("WebSocket closed by remote peer")

            if msg_opcode is None:
                msg_opcode = opcode
            chunks.append(payload)
            if fin:
                break

        full = b"".join(chunks)
        if msg_opcode == WS_OP_TEXT:
            return full.decode("utf-8", errors="replace")
        return full

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.sendall(build_ws_frame(b"", opcode=WS_OP_CLOSE, fin=True, masked=True))
            except Exception:
                pass
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def __enter__(self) -> _SimpleWebSocket:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Multipart Body Builder for Chunked Upload
# ---------------------------------------------------------------------------


def build_multipart_chunk(
    fields: dict[str, str],
    file_field: str,
    filename: str,
    chunk: bytes,
    boundary: str | None = None,
) -> tuple[str, bytes]:
    """Encode an RFC 7578 `multipart/form-data` payload for SDCP chunk upload."""
    bnd = boundary or f"----ResinSlicerSDCP{uuid.uuid4().hex}"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{bnd}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    parts.append(
        f"--{bnd}\r\n"
        f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n".encode("utf-8")
        + chunk
        + b"\r\n"
    )
    parts.append(f"--{bnd}--\r\n".encode("utf-8"))
    content_type = f"multipart/form-data; boundary={bnd}"
    return content_type, b"".join(parts)


def compute_file_md5(filepath: Path | str) -> str:
    """Compute lowercase hexadecimal MD5 digest of a file in 1 MiB blocks."""
    h = hashlib.md5()
    with open(filepath, "rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# SDCP v3.0.0 Client
# ---------------------------------------------------------------------------


class SDCPClient:
    """SDCP v3.0.0 LAN client for resin printers (Elegoo, etc.)."""

    def __init__(
        self,
        *,
        discovery_port: int = SDCP_DISCOVERY_PORT,
        service_port: int = SDCP_HTTP_WS_PORT,
        chunk_size: int = SDCP_DEFAULT_CHUNK_SIZE,
        client_id: str | None = None,
    ) -> None:
        self.discovery_port = int(discovery_port)
        self.service_port = int(service_port)
        self.chunk_size = int(chunk_size)
        self.client_id = client_id or uuid.uuid4().hex

    def discover_printers(
        self,
        timeout_s: float = 2.0,
        *,
        broadcast_addr: str = "255.255.255.255",
        sock_factory: Callable[[], Any] | None = None,
    ) -> list[SDCPPrinter]:
        """Broadcast `"M99999"` over UDP:3000 and collect responding SDCP printers."""
        if sock_factory is not None:
            sock = sock_factory()
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        printers: dict[str, SDCPPrinter] = {}
        try:
            sock.settimeout(min(0.25, max(0.05, float(timeout_s))))
            sock.sendto(SDCP_DISCOVERY_QUERY, (broadcast_addr, self.discovery_port))
            deadline = time.monotonic() + max(0.05, float(timeout_s))
            while time.monotonic() < deadline:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                sock.settimeout(min(0.25, remaining))
                try:
                    raw, addr = sock.recvfrom(65535)
                except socket.timeout:
                    continue
                except TimeoutError:
                    continue
                except OSError:
                    break
                source_ip = addr[0] if isinstance(addr, tuple) and addr else ""
                printer = parse_discovery_packet(raw, source_ip=source_ip)
                if printer is not None:
                    key = printer.mainboard_id or printer.mainboard_ip
                    printers[key] = printer
        finally:
            try:
                sock.close()
            except Exception:
                pass

        return list(printers.values())

    def upload_file(
        self,
        host: str,
        filepath: Path | str,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
        *,
        remote_filename: str | None = None,
        verify_check: bool = True,
        timeout_s: float = 30.0,
        http_post: Callable[[str, dict[str, str], bytes, float], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Upload a print file to `http://<host>:3030/uploadFile/upload` in 1 MB chunks.

        Verifies `code == "000000"` on every chunk response.
        """
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Upload file not found: {path}")

        total_size = path.stat().st_size
        file_md5 = compute_file_md5(path)
        upload_uuid = uuid.uuid4().hex
        fname = remote_filename or path.name
        url = f"http://{host}:{self.service_port}/uploadFile/upload"

        def _default_post(
            target_url: str, headers: dict[str, str], body: bytes, req_timeout: float
        ) -> dict[str, Any]:
            req = urllib.request.Request(target_url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=req_timeout) as resp:
                    raw_resp = resp.read().decode("utf-8", errors="replace")
            except urllib.error.URLError as exc:
                raise SDCPUploadError(f"HTTP upload error to {target_url}: {exc}") from exc
            try:
                return json.loads(raw_resp)
            except json.JSONDecodeError as exc:
                raise SDCPUploadError(f"Invalid JSON from upload endpoint: {raw_resp!r}") from exc

        poster = http_post or _default_post

        report_progress(progress_cb, 0.0, f"Uploading {fname} ({total_size} bytes)...")
        last_resp: dict[str, Any] = {}
        offset = 0
        chunks_sent = 0

        with open(path, "rb") as f:
            while True:
                check_cancelled(cancel_flag)
                chunk = f.read(self.chunk_size)
                if not chunk and total_size > 0:
                    break

                fields = {
                    "S-File-MD5": file_md5,
                    "Check": "1" if verify_check else "0",
                    "Offset": str(offset),
                    "Uuid": upload_uuid,
                    "TotalSize": str(total_size),
                }
                content_type, body = build_multipart_chunk(fields, "File", fname, chunk)
                headers = {
                    "Content-Type": content_type,
                    "Content-Length": str(len(body)),
                }
                resp = poster(url, headers, body, timeout_s)
                code = str(resp.get("code", ""))
                if code != "000000":
                    raise SDCPUploadError(
                        f"SDCP upload rejected at offset {offset}: code={code!r}, resp={resp}"
                    )

                last_resp = resp
                offset += len(chunk)
                chunks_sent += 1
                frac = (offset / total_size) if total_size > 0 else 1.0
                report_progress(
                    progress_cb,
                    frac,
                    f"Uploaded {offset}/{total_size} bytes (chunk {chunks_sent})",
                )
                if total_size == 0 or offset >= total_size:
                    break

        return {
            "filename": fname,
            "md5": file_md5,
            "total_size": total_size,
            "chunks": chunks_sent,
            "uuid": upload_uuid,
            "response": last_resp,
        }

    def send_cmd(
        self,
        host: str,
        mainboard_id: str,
        cmd: int | SDCPCommand,
        data: dict[str, Any] | None = None,
        *,
        timeout_s: float = 5.0,
        sock: Any | None = None,
    ) -> dict[str, Any]:
        """Send an SDCP v3.0.0 WebSocket JSON command and return the matching reply."""
        request_id = uuid.uuid4().hex
        envelope = build_request_envelope(
            mainboard_id=mainboard_id,
            cmd=cmd,
            data=data,
            request_id=request_id,
            client_id=self.client_id,
        )

        with _SimpleWebSocket(
            host=host,
            port=self.service_port,
            path="/websocket",
            timeout_s=timeout_s,
            sock=sock,
        ) as ws:
            ws.send_text(json.dumps(envelope, separators=(",", ":")))
            deadline = time.monotonic() + max(0.1, float(timeout_s))
            while time.monotonic() < deadline:
                msg = ws.recv_message()
                if isinstance(msg, bytes):
                    msg = msg.decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(msg)
                except json.JSONDecodeError:
                    continue
                if not isinstance(parsed, dict):
                    continue
                # Match response by RequestID if present, else accept command response
                inner = parsed.get("Data")
                if isinstance(inner, dict):
                    resp_rid = inner.get("RequestID")
                    if resp_rid is None or resp_rid == request_id:
                        return parsed
                else:
                    return parsed

        raise SDCPError(f"Timed out waiting for SDCP response to Cmd {int(cmd)}")

    # --- High-level command wrappers ---

    def get_status(self, host: str, mainboard_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.send_cmd(host, mainboard_id, SDCPCommand.STATUS, {}, **kwargs)

    def get_attributes(self, host: str, mainboard_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.send_cmd(host, mainboard_id, SDCPCommand.ATTRIBUTES, {}, **kwargs)

    def start_print(
        self,
        host: str,
        mainboard_id: str,
        filename: str,
        start_layer: int = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.send_cmd(
            host,
            mainboard_id,
            SDCPCommand.START_PRINT,
            {"Filename": filename, "StartLayer": int(start_layer)},
            **kwargs,
        )

    def pause_print(self, host: str, mainboard_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.send_cmd(host, mainboard_id, SDCPCommand.PAUSE_PRINT, {}, **kwargs)

    def resume_print(self, host: str, mainboard_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.send_cmd(host, mainboard_id, SDCPCommand.RESUME_PRINT, {}, **kwargs)

    def stop_print(self, host: str, mainboard_id: str, **kwargs: Any) -> dict[str, Any]:
        return self.send_cmd(host, mainboard_id, SDCPCommand.STOP_PRINT, {}, **kwargs)

    def list_files(
        self,
        host: str,
        mainboard_id: str,
        url: str = "/local",
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.send_cmd(
            host, mainboard_id, SDCPCommand.LIST_FILES, {"Url": url}, **kwargs
        )

    def delete_files(
        self,
        host: str,
        mainboard_id: str,
        files: list[str],
        **kwargs: Any,
    ) -> dict[str, Any]:
        return self.send_cmd(
            host, mainboard_id, SDCPCommand.DELETE_FILES, {"FileList": list(files)}, **kwargs
        )
