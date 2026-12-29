"""Открыть готовый файл Anycubic `.pwmb` обратно в слои: посмотреть, что в нём, и проверить на острова."""
from __future__ import annotations

import mmap
import os
import struct
import threading
import zlib
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from slicer.exporters.pwmb import read_pwmb_info
from slicer.model.contracts import EncodedLayer, EstimateInfo
from slicer.model.slice_data import SliceStack


def _pw0_runs(data: bytes, total: int) -> tuple[np.ndarray, np.ndarray]:
    """Серии одинаковых пикселей слоя: `(начала, яркости)`; пустые и соседние одинаковые слиты.

    Серия занимает один байт, а чёрная и белая — два: второй байт хвостом дополняет длину.
    Где начинается серия, видно по чётности: после байта-одиночки всегда идёт новая серия.
    """
    d = np.frombuffer(data, dtype=np.uint8)
    if not d.size:
        raise ValueError("пустой слой")
    code = d >> 4
    double = (code == 0) | (code == 15)
    idx = np.arange(d.size)
    fresh = np.ones(d.size, dtype=bool)
    fresh[1:] = ~double[:-1]
    since = idx - np.maximum.accumulate(np.where(fresh, idx, 0))
    at = np.flatnonzero(since % 2 == 0)
    length = (d[at] & 15).astype(np.int64)
    two = double[at]
    if two[-1] and at[-1] + 1 >= d.size:
        at, length, two = at[:-1], length[:-1], two[:-1]
    length[two] = (length[two] << 8) + d[at[two] + 1]
    end = np.cumsum(length)
    last = int(np.searchsorted(end, total))
    if last >= end.size or end[last] != total:
        raise ValueError(f"в слое {int(end[-1]) if end.size else 0} пикселей вместо {total}")
    start, value = (end - length)[: last + 1], code[at][: last + 1] * np.uint8(17)
    keep = length[: last + 1] > 0
    start, value = start[keep], value[keep]
    keep = np.ones(value.size, dtype=bool)
    keep[1:] = value[1:] != value[:-1]
    return start[keep], value[keep]


def layer_from_pw0(
    data: bytes, res_xy: tuple[int, int], *, index: int, z_mm: float, height_mm: float, exposure_s: float
) -> EncodedLayer:
    """Слой файла → слой программы, обрезанный по картинке. Полная картинка при этом не строится."""
    W, H = int(res_xy[0]), int(res_xy[1])
    start, value = _pw0_runs(data, W * H)
    lit = np.flatnonzero(value)
    crop, payload, lit_px = (0, 0, 0, 0), b"", 0
    if lit.size:
        end = np.append(start[1:], W * H)
        a, b = start[lit], end[lit] - 1  # первый и последний пиксель каждой светлой серии
        lit_px = int((b - a + 1).sum())
        y0, y1 = int(a[0] // W), int(b[-1] // W)
        if (a // W != b // W).any():  # серия перешла на новую строку — картинка во всю ширину
            x0, x1 = 0, W - 1
        else:
            x0, x1 = int((a % W).min()), int((b % W).max())
        w, h = x1 - x0 + 1, y1 - y0 + 1
        s, v = start[lit[0] :], value[lit[0] :]
        s = (s // W - y0) * w + np.clip(s % W - x0, 0, w)  # те же начала, но в обрезанной картинке
        if s[0] > 0:
            s, v = np.insert(s, 0, 0), np.insert(v, 0, 0)
        length = np.diff(np.append(s, w * h))
        full = length > 0
        length, v = length[full].astype("<u4"), v[full]
        crop = (x0, y0, w, h)
        payload = zlib.compress(struct.pack("<3I", h, w, length.size) + length.tobytes() + v.tobytes(), 1)
    return EncodedLayer(
        layer_index=int(index), z_mm=float(z_mm), crop=crop, data_zlib=payload, lit_px=lit_px,
        encoding="rle_u8_zlib", layer_height_mm=float(height_mm), exposure_s=float(exposure_s),
    )


def load_pwmb(
    path: Path | str,
    progress_cb: Callable[[float, str], None] | None = None,
    cancel_flag: threading.Event | None = None,
) -> SliceStack:
    """Прочитать `.pwmb` в `SliceStack` вместе с поиском островов. Испорченный файл — `ValueError`."""
    from slicer.engine.island_scan import scan_islands

    path = Path(path)

    def tell(frac: float, text: str) -> None:
        if cancel_flag is not None and cancel_flag.is_set():
            raise RuntimeError("Открытие файла отменено")
        if progress_cb is not None:
            progress_cb(frac, text)

    tell(0.0, "Читаю файл…")
    try:
        info = read_pwmb_info(path)
        n, res, defs = info["layers"], info["res"], info["layer_defs"]
        if info["mark"] != "ANYCUBIC" or n < 1 or min(res) < 1:
            raise ValueError("это не файл Anycubic")
        size = path.stat().st_size
        if any(d[0] + d[1] > size for d in defs):
            raise ValueError("файл обрывается посередине")
        heights = np.array([d[5] if d[5] > 0 else info["layer_height"] for d in defs], dtype=np.float64)
        z_mid = np.cumsum(heights) - heights / 2.0

        layers: list[EncodedLayer] = []
        step = 16
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as buf:

            def part(first: int) -> list[EncodedLayer]:
                return [
                    layer_from_pw0(
                        buf[defs[i][0] : defs[i][0] + defs[i][1]], res, index=i, z_mm=round(float(z_mid[i]), 6),
                        height_mm=float(heights[i]), exposure_s=defs[i][4],
                    )
                    for i in range(first, min(n, first + step))
                ]

            with ThreadPoolExecutor(max_workers=max(1, min(4, os.cpu_count() or 2))) as pool:
                jobs = [pool.submit(part, i) for i in range(0, n, step)]
                try:
                    for job in jobs:
                        layers.extend(job.result())
                        tell(0.7 * len(layers) / n, f"Читаю слои: {len(layers)} из {n}")
                except BaseException:
                    for job in jobs:
                        job.cancel()
                    raise
    except (struct.error, IndexError, ValueError, OSError, zlib.error) as exc:
        raise ValueError(f"Файл не читается: {exc}") from exc

    # Размер пикселя — по экрану принтера из файла; где он не записан, берём общее поле заголовка
    um = float(info["pixel_um"]) / 1000.0
    screen = [float(s) for s in info["display_mm"][:2]]
    pixel = tuple(s / r if 0.01 < s / r < 0.2 else um for s, r in zip(screen, res))
    money = info["currency"].split("/")[0]  # CHITUBOX пишет «$/L», мы — «USD»
    stack = SliceStack(
        layers=layers,
        res_xy=res,
        pixel_mm=pixel,
        estimate=EstimateInfo(
            layer_count=n,
            height_mm=round(float(heights.sum()), 3),
            total_volume_ml=float(info["volume_ml"]),
            weight_g=float(info["weight_g"]),
            cost=float(info["cost"]),
            currency="USD" if money in ("", "$") else money,
            print_time_s=float(info["print_time"]),
        ),
        backend="file",
        loaded_from=str(path),
        file_summary=(
            f"Файл для {info['machine'] or 'Anycubic'}"[:34] + "\n"
            f"Слой: {info['layer_height']:.3f} мм · Экспоз.: {info['exposure']:.2f} с\n"
            f"Дно: {int(info['bottom_layers'])}×{info['bottom_exposure']:.1f} с"
        ),
    )
    stack.islands = scan_islands(
        layers, res, pixel,
        progress_cb=lambda f, _m: tell(0.7 + 0.3 * f, "Проверяю острова…"), cancel_flag=cancel_flag,
    )
    stack.estimate.island_count = len(stack.islands)
    stack.estimate.island_danger = sum(hit.dangerous for hit in stack.islands)
    tell(1.0, "Готово")
    return stack


__all__ = ["layer_from_pw0", "load_pwmb"]
