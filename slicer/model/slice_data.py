"""SliceStack container with tight-crop zlib layers and memory-safe 2D pixel edit overlays."""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Iterator, Literal

import numpy as np

from .contracts import EncodedLayer, EstimateInfo, IslandHit, SuctionCupHit

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class _OverlaySnapshot:
    """Compressed sparse bounding-box overlay for a single layer's 2D pixel edits."""

    bbox: tuple[int, int, int, int]  # (x0, y0, width, height)
    values_zlib: bytes  # uint8[h, w] painted greyscale values
    mask_zlib: bytes  # uint8[h, w] 0/1 override mask


def encode_layer_image(
    img_u8: NDArray[np.uint8],
    layer_index: int,
    z_mm: float,
    layer_height_mm: float = 0.05,
    exposure_s: float | None = None,
    compress_level: int = 3,
) -> EncodedLayer:
    """Tight-crop and zlib-compress a 2D uint8 layer image into an `EncodedLayer`."""
    arr = np.ascontiguousarray(img_u8, dtype=np.uint8)
    nz_y, nz_x = np.nonzero(arr)
    if nz_x.size == 0:
        return EncodedLayer(
            layer_index=layer_index,
            z_mm=float(z_mm),
            crop=(0, 0, 0, 0),
            data_zlib=b"",
            lit_px=0,
            encoding="raw_u8_zlib",
            layer_height_mm=float(layer_height_mm),
            exposure_s=exposure_s,
        )
    x0 = int(nz_x.min())
    x1 = int(nz_x.max()) + 1
    y0 = int(nz_y.min())
    y1 = int(nz_y.max()) + 1
    sub = np.ascontiguousarray(arr[y0:y1, x0:x1])
    lit = int(np.count_nonzero(sub))
    return EncodedLayer(
        layer_index=layer_index,
        z_mm=float(z_mm),
        crop=(x0, y0, x1 - x0, y1 - y0),
        data_zlib=zlib.compress(sub.tobytes(), level=compress_level),
        lit_px=lit,
        encoding="raw_u8_zlib",
        layer_height_mm=float(layer_height_mm),
        exposure_s=exposure_s,
    )


_last_decoded: tuple[EncodedLayer, NDArray[np.uint8]] | None = None


def _decode_payload(layer: EncodedLayer) -> NDArray[np.uint8]:
    """Картинка слоя внутри `layer.crop`, только для чтения. Последняя помнится: один и тот же слой
    подряд спрашивают и 2D-просмотр, и 3D-срез, а распаковка — самое долгое при листании."""
    global _last_decoded
    last = _last_decoded
    if last is None or last[0] is not layer:
        img = _unpack_payload(layer)
        img.setflags(write=False)
        last = _last_decoded = (layer, img)
    return last[1]


def _expand_runs(vals: NDArray[np.uint8], lengths: NDArray[np.uint32], size: int) -> NDArray[np.uint8]:
    """То же, что `np.repeat(vals, lengths)`, но вдвое быстрее: отмечаются только границы отрезков."""
    if len(vals) == 0 or int(lengths.sum(dtype=np.int64)) != size or not lengths.all():
        return np.repeat(vals, lengths)
    starts = np.zeros(len(vals), dtype=np.int64)
    np.cumsum(lengths[:-1], out=starts[1:])
    out = np.zeros(size, dtype=np.uint8)
    out[starts] = vals
    out[starts[1:]] ^= vals[:-1]
    return np.bitwise_xor.accumulate(out, out=out)


def _unpack_payload(layer: EncodedLayer) -> NDArray[np.uint8]:
    x0, y0, w, h = layer.crop
    if w <= 0 or h <= 0 or not layer.data_zlib:
        return np.zeros((0, 0), dtype=np.uint8)
    raw = zlib.decompress(layer.data_zlib)
    expected = w * h
    if layer.encoding == "raw_u8_zlib" or (layer.encoding != "rle_u8_zlib" and len(raw) == expected):
        return np.frombuffer(raw, dtype=np.uint8).reshape((h, w))

    # Standard `rle_u8_zlib` layout (written by `engine/raster_ops.encode_layer_rle` & `native_core::encode`):
    # [h: u32 LE, w: u32 LE, n_runs: u32 LE] + lengths[u32 LE * n_runs] + vals[u8 * n_runs]
    if len(raw) >= 12:
        rh, rw, n_runs = struct.unpack_from("<3I", raw, 0)
        needed = 12 + n_runs * 5
        if rh == h and rw == w and len(raw) == needed:
            lengths = np.frombuffer(raw, dtype="<u4", count=n_runs, offset=12)
            vals = np.frombuffer(raw, dtype=np.uint8, count=n_runs, offset=12 + n_runs * 4)
            flat = _expand_runs(vals, lengths, expected)
            if flat.size == expected:
                return flat.reshape((h, w))

    # Fallback pair-RLE: (count_u8, value_u8) pairs
    buf = np.frombuffer(raw, dtype=np.uint8)
    if buf.size % 2 == 0:
        counts = buf[0::2].astype(np.int64)
        vals = buf[1::2]
        flat = np.repeat(vals, counts)
        if flat.size >= expected:
            return flat[:expected].reshape((h, w))
    raise ValueError(
        f"Cannot decode layer {layer.layer_index} payload (encoding={layer.encoding}, "
        f"bytes={len(raw)}, expected={expected})"
    )


def decode_encoded_layer(
    layer: EncodedLayer,
    res_xy: tuple[int, int],
) -> NDArray[np.uint8]:
    """Decode a single `EncodedLayer` into a full `(res_y, res_x)` uint8 array."""
    res_x, res_y = int(res_xy[0]), int(res_xy[1])
    canvas = np.zeros((res_y, res_x), dtype=np.uint8)
    x0, y0, w, h = layer.crop
    if w <= 0 or h <= 0 or not layer.data_zlib:
        return canvas
    sub = _decode_payload(layer)
    # Clamp safely to canvas bounds
    dx0 = max(0, x0)
    dy0 = max(0, y0)
    dx1 = min(res_x, x0 + w)
    dy1 = min(res_y, y0 + h)
    if dx1 > dx0 and dy1 > dy0:
        sx0 = dx0 - x0
        sy0 = dy0 - y0
        canvas[dy0:dy1, dx0:dx1] = sub[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)]
    return canvas


def _unpack_overlay(snap: _OverlaySnapshot) -> tuple[tuple[int, int, int, int], NDArray[np.uint8], NDArray[np.uint8]]:
    x0, y0, w, h = snap.bbox
    vals = np.frombuffer(zlib.decompress(snap.values_zlib), dtype=np.uint8).reshape((h, w)).copy()
    mask = np.frombuffer(zlib.decompress(snap.mask_zlib), dtype=np.uint8).reshape((h, w)).copy()
    return snap.bbox, vals, mask


def _pack_overlay(
    bbox: tuple[int, int, int, int],
    vals: NDArray[np.uint8],
    mask: NDArray[np.uint8],
) -> _OverlaySnapshot | None:
    nz_y, nz_x = np.nonzero(mask)
    if nz_x.size == 0:
        return None
    bx0, by0, _, _ = bbox
    lx0, lx1 = int(nz_x.min()), int(nz_x.max()) + 1
    ly0, ly1 = int(nz_y.min()), int(nz_y.max()) + 1
    tight_vals = np.ascontiguousarray(vals[ly0:ly1, lx0:lx1], dtype=np.uint8)
    tight_mask = np.ascontiguousarray(mask[ly0:ly1, lx0:lx1], dtype=np.uint8)
    return _OverlaySnapshot(
        bbox=(bx0 + lx0, by0 + ly0, lx1 - lx0, ly1 - ly0),
        values_zlib=zlib.compress(tight_vals.tobytes(), level=3),
        mask_zlib=zlib.compress(tight_mask.tobytes(), level=3),
    )


@dataclass
class SliceStack:
    """In-memory sliced plate stack with compressed layers, analysis hits, and 2D pixel editing."""

    layers: list[EncodedLayer]
    res_xy: tuple[int, int]
    pixel_mm: tuple[float, float]
    layer_heights_mm: list[float] = field(default_factory=list)
    islands: list[IslandHit] = field(default_factory=list)
    suction_cups: list[SuctionCupHit] = field(default_factory=list)
    estimate: EstimateInfo = field(default_factory=EstimateInfo)
    crop: tuple[int, int, int, int] = (0, 0, 0, 0)
    backend: str = "python-hybrid"
    max_edit_undo_per_layer: int = 50
    # Отпечаток сцены, по которой нарезано (engine/slice_state.py); None — к сцене не относится
    source_sig: tuple | None = field(default=None, repr=False, compare=False)
    loaded_from: str = ""  # открыт готовый файл принтера: слои не из моделей на столе
    file_summary: str = ""  # что записано в этом файле, строкой для окна

    _overlays: dict[int, _OverlaySnapshot] = field(default_factory=dict, repr=False, compare=False)
    _undo_hist: dict[int, list[_OverlaySnapshot | None]] = field(
        default_factory=dict, repr=False, compare=False
    )
    _redo_hist: dict[int, list[_OverlaySnapshot | None]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.layer_heights_mm and self.layers:
            self.layer_heights_mm = [float(l.layer_height_mm) for l in self.layers]
        if self.crop == (0, 0, 0, 0) and self.layers:
            self.crop = self._compute_union_crop()

    def _compute_union_crop(self) -> tuple[int, int, int, int]:
        non_empty = [l.crop for l in self.layers if l.crop[2] > 0 and l.crop[3] > 0]
        if not non_empty:
            return (0, 0, 0, 0)
        x0 = min(c[0] for c in non_empty)
        y0 = min(c[1] for c in non_empty)
        x1 = max(c[0] + c[2] for c in non_empty)
        y1 = max(c[1] + c[3] for c in non_empty)
        return (x0, y0, x1 - x0, y1 - y0)

    # --- Sequence & Convenience Protocol --------------------------------

    def __len__(self) -> int:
        return len(self.layers)

    def __getitem__(self, idx: int) -> EncodedLayer:
        return self.layers[idx]

    def __iter__(self) -> Iterator[EncodedLayer]:
        return iter(self.layers)

    @property
    def layer_count(self) -> int:
        return len(self.layers)

    @property
    def z_heights_mm(self) -> list[float]:
        return [float(l.z_mm) for l in self.layers]

    def _check_idx(self, idx: int) -> int:
        if idx < 0:
            idx += len(self.layers)
        if not (0 <= idx < len(self.layers)):
            raise IndexError(f"Layer index {idx} out of range (0..{len(self.layers) - 1})")
        return idx

    def get_layer(self, idx: int) -> EncodedLayer:
        return self.layers[self._check_idx(idx)]

    # --- Layer Decoding with Composited Pixel Edits ---------------------

    def get_layer_image(self, idx: int, apply_edits: bool = True) -> NDArray[np.uint8]:
        """Return `(res_y, res_x)` uint8 2D numpy array with 2D pixel edits composited."""
        i = self._check_idx(idx)
        img = decode_encoded_layer(self.layers[i], self.res_xy)
        if apply_edits and i in self._overlays:
            (ox, oy, ow, oh), vals, mask = _unpack_overlay(self._overlays[i])
            region = img[oy : oy + oh, ox : ox + ow]
            region[mask != 0] = vals[mask != 0]
        return img

    def get_layer_crop(
        self,
        idx: int,
        rect_xywh: tuple[int, int, int, int] | None = None,
        apply_edits: bool = True,
    ) -> tuple[NDArray[np.uint8], tuple[int, int, int, int]]:
        """Return `(cropped_u8, (x0, y0, w, h))` without necessarily allocating full canvas."""
        i = self._check_idx(idx)
        res_x, res_y = self.res_xy
        if rect_xywh is None:
            layer = self.layers[i]
            boxes = []
            if layer.crop[2] > 0 and layer.crop[3] > 0:
                boxes.append(layer.crop)
            if apply_edits and i in self._overlays:
                boxes.append(self._overlays[i].bbox)
            if not boxes:
                return np.zeros((0, 0), dtype=np.uint8), (0, 0, 0, 0)
            x0 = min(b[0] for b in boxes)
            y0 = min(b[1] for b in boxes)
            x1 = max(b[0] + b[2] for b in boxes)
            y1 = max(b[1] + b[3] for b in boxes)
            rect_xywh = (x0, y0, x1 - x0, y1 - y0)

        rx0 = max(0, int(rect_xywh[0]))
        ry0 = max(0, int(rect_xywh[1]))
        rx1 = min(res_x, int(rect_xywh[0] + rect_xywh[2]))
        ry1 = min(res_y, int(rect_xywh[1] + rect_xywh[3]))
        rw, rh = max(0, rx1 - rx0), max(0, ry1 - ry0)
        if rw == 0 or rh == 0:
            return np.zeros((0, 0), dtype=np.uint8), (rx0, ry0, 0, 0)

        out = np.zeros((rh, rw), dtype=np.uint8)
        layer = self.layers[i]
        lx0, ly0, lw, lh = layer.crop
        if lw > 0 and lh > 0 and layer.data_zlib:
            ix0 = max(rx0, lx0)
            iy0 = max(ry0, ly0)
            ix1 = min(rx1, lx0 + lw)
            iy1 = min(ry1, ly0 + lh)
            if ix1 > ix0 and iy1 > iy0:
                sub = _decode_payload(layer)
                out[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0] = sub[
                    iy0 - ly0 : iy1 - ly0, ix0 - lx0 : ix1 - lx0
                ]

        if apply_edits and i in self._overlays:
            (ox, oy, ow, oh), vals, mask = _unpack_overlay(self._overlays[i])
            ix0 = max(rx0, ox)
            iy0 = max(ry0, oy)
            ix1 = min(rx1, ox + ow)
            iy1 = min(ry1, oy + oh)
            if ix1 > ix0 and iy1 > iy0:
                dst = out[iy0 - ry0 : iy1 - ry0, ix0 - rx0 : ix1 - rx0]
                sv = vals[iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox]
                sm = mask[iy0 - oy : iy1 - oy, ix0 - ox : ix1 - ox]
                dst[sm != 0] = sv[sm != 0]

        return out, (rx0, ry0, rw, rh)

    def iter_layer_images(self, apply_edits: bool = True) -> Iterator[tuple[int, NDArray[np.uint8]]]:
        """Stream decoded layer images one by one (low RAM for exporters)."""
        for idx in range(len(self.layers)):
            yield idx, self.get_layer_image(idx, apply_edits=apply_edits)

    # --- 2D Pixel Edit Overlay Operations -------------------------------

    def _push_undo(self, idx: int) -> None:
        hist = self._undo_hist.setdefault(idx, [])
        hist.append(self._overlays.get(idx))
        if len(hist) > self.max_edit_undo_per_layer:
            hist.pop(0)
        self._redo_hist.pop(idx, None)

    def _apply_patch(
        self,
        idx: int,
        px0: int,
        py0: int,
        patch_mask: NDArray[np.bool_],
        value: int,
    ) -> None:
        """Merge a boolean patch mask at `(px0, py0)` with greyscale `value` into layer overlay."""
        i = self._check_idx(idx)
        res_x, res_y = self.res_xy
        ph, pw = patch_mask.shape
        # Clip patch to image bounds
        cx0 = max(0, px0)
        cy0 = max(0, py0)
        cx1 = min(res_x, px0 + pw)
        cy1 = min(res_y, py0 + ph)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        local_mask = patch_mask[cy0 - py0 : cy1 - py0, cx0 - px0 : cx1 - px0]
        if not np.any(local_mask):
            return

        val_u8 = np.uint8(max(0, min(255, int(value))))
        self._push_undo(i)

        prev = self._overlays.get(i)
        if prev is None:
            nx0, ny0, nx1, ny1 = cx0, cy0, cx1, cy1
            vals = np.zeros((ny1 - ny0, nx1 - nx0), dtype=np.uint8)
            mask = np.zeros((ny1 - ny0, nx1 - nx0), dtype=np.uint8)
        else:
            (ox, oy, ow, oh), ovals, omask = _unpack_overlay(prev)
            nx0 = min(ox, cx0)
            ny0 = min(oy, cy0)
            nx1 = max(ox + ow, cx1)
            ny1 = max(oy + oh, cy1)
            vals = np.zeros((ny1 - ny0, nx1 - nx0), dtype=np.uint8)
            mask = np.zeros((ny1 - ny0, nx1 - nx0), dtype=np.uint8)
            vals[oy - ny0 : oy - ny0 + oh, ox - nx0 : ox - nx0 + ow] = ovals
            mask[oy - ny0 : oy - ny0 + oh, ox - nx0 : ox - nx0 + ow] = omask

        dv = vals[cy0 - ny0 : cy1 - ny0, cx0 - nx0 : cx1 - nx0]
        dm = mask[cy0 - ny0 : cy1 - ny0, cx0 - nx0 : cx1 - nx0]
        dv[local_mask] = val_u8
        dm[local_mask] = 1

        packed = _pack_overlay((nx0, ny0, nx1 - nx0, ny1 - ny0), vals, mask)
        if packed is None:
            self._overlays.pop(i, None)
        else:
            self._overlays[i] = packed

    def set_pixel_override(self, idx: int, x: int, y: int, value: int) -> None:
        """Override a single pixel `(x, y)` on layer `idx` with greyscale `value` (0..255)."""
        self._apply_patch(idx, int(x), int(y), np.ones((1, 1), dtype=bool), value)

    def paint_brush(
        self,
        idx: int,
        cx: float,
        cy: float,
        radius_px: float,
        value: int = 255,
        shape: Literal["circle", "square"] = "circle",
    ) -> None:
        """Paint a circular or square brush centered at `(cx, cy)` with `radius_px`."""
        r = max(0.5, float(radius_px))
        x0 = int(np.floor(cx - r))
        y0 = int(np.floor(cy - r))
        x1 = int(np.ceil(cx + r)) + 1
        y1 = int(np.ceil(cy + r)) + 1
        xs = np.arange(x0, x1, dtype=np.float32) - float(cx)
        ys = np.arange(y0, y1, dtype=np.float32) - float(cy)
        if shape == "square":
            mask = (np.abs(ys)[:, None] <= r) & (np.abs(xs)[None, :] <= r)
        else:
            mask = (ys[:, None] ** 2 + xs[None, :] ** 2) <= (r * r + 1e-6)
        self._apply_patch(idx, x0, y0, mask, value)

    def erase_brush(
        self,
        idx: int,
        cx: float,
        cy: float,
        radius_px: float,
        shape: Literal["circle", "square"] = "circle",
    ) -> None:
        """Erase pixels (set to 0) within brush radius around `(cx, cy)`."""
        self.paint_brush(idx, cx, cy, radius_px, value=0, shape=shape)

    def paint_rect(
        self,
        idx: int,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        value: int = 255,
    ) -> None:
        """Fill inclusive pixel rectangle `[x0..x1] x [y0..y1]` with `value` (0..255)."""
        rx0, rx1 = sorted((int(x0), int(x1)))
        ry0, ry1 = sorted((int(y0), int(y1)))
        w = rx1 - rx0 + 1
        h = ry1 - ry0 + 1
        if w <= 0 or h <= 0:
            return
        self._apply_patch(idx, rx0, ry0, np.ones((h, w), dtype=bool), value)

    def copy_layer_edits(self, src_idx: int, dst_idx: int) -> None:
        """Copy the 2D pixel edit overlay from `src_idx` onto `dst_idx`."""
        si = self._check_idx(src_idx)
        di = self._check_idx(dst_idx)
        if si == di:
            return
        self._push_undo(di)
        snap = self._overlays.get(si)
        if snap is None:
            self._overlays.pop(di, None)
        else:
            self._overlays[di] = snap

    def clear_layer_edits(self, idx: int) -> None:
        """Clear all 2D pixel edits on layer `idx` (undoable)."""
        i = self._check_idx(idx)
        if i not in self._overlays:
            return
        self._push_undo(i)
        self._overlays.pop(i, None)

    def has_layer_edits(self, idx: int) -> bool:
        return self._check_idx(idx) in self._overlays

    def edited_layer_indices(self) -> list[int]:
        return sorted(self._overlays.keys())

    def can_undo_layer_edit(self, idx: int) -> bool:
        i = self._check_idx(idx)
        return bool(self._undo_hist.get(i))

    def can_redo_layer_edit(self, idx: int) -> bool:
        i = self._check_idx(idx)
        return bool(self._redo_hist.get(i))

    def undo_layer_edit(self, idx: int) -> bool:
        """Undo the most recent 2D pixel edit on layer `idx`."""
        i = self._check_idx(idx)
        hist = self._undo_hist.get(i)
        if not hist:
            return False
        self._redo_hist.setdefault(i, []).append(self._overlays.get(i))
        prev = hist.pop()
        if prev is None:
            self._overlays.pop(i, None)
        else:
            self._overlays[i] = prev
        return True

    def redo_layer_edit(self, idx: int) -> bool:
        """Redo a previously undone 2D pixel edit on layer `idx`."""
        i = self._check_idx(idx)
        rhist = self._redo_hist.get(i)
        if not rhist:
            return False
        self._undo_hist.setdefault(i, []).append(self._overlays.get(i))
        nxt = rhist.pop()
        if nxt is None:
            self._overlays.pop(i, None)
        else:
            self._overlays[i] = nxt
        return True

    def bake_layer_edits(self, idx: int) -> EncodedLayer:
        """Permanently bake overlay edits into `layers[idx]` and clear its overlay."""
        i = self._check_idx(idx)
        if i not in self._overlays:
            return self.layers[i]
        base = self.layers[i]
        full = self.get_layer_image(i, apply_edits=True)
        baked = encode_layer_image(
            full,
            layer_index=base.layer_index,
            z_mm=base.z_mm,
            layer_height_mm=base.layer_height_mm,
            exposure_s=base.exposure_s,
        )
        self.layers[i] = baked
        self._overlays.pop(i, None)
        self._undo_hist.pop(i, None)
        self._redo_hist.pop(i, None)
        self.crop = self._compute_union_crop()
        return baked

    @classmethod
    def from_slice_result(cls, result: object) -> SliceStack:
        """Construct a `SliceStack` from `slicer.engine.contracts.SliceResult`."""
        layers = list(getattr(result, "layers"))
        lh = float(getattr(result, "layer_height_mm", 0.05))
        heights = [float(getattr(l, "layer_height_mm", lh)) for l in layers]
        return cls(
            layers=layers,
            res_xy=tuple(getattr(result, "res_xy")),
            pixel_mm=tuple(getattr(result, "pixel_mm")),
            layer_heights_mm=heights,
            islands=list(getattr(result, "islands", [])),
            suction_cups=list(getattr(result, "suction_cups", [])),
            estimate=getattr(result, "estimate", EstimateInfo()),
            crop=tuple(getattr(result, "crop", (0, 0, 0, 0))),
            backend=str(getattr(result, "backend", "python-hybrid")),
        )
