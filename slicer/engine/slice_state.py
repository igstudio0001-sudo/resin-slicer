"""Соответствует ли готовая нарезка тому, что сейчас на столе.

При нарезке запоминается «отпечаток» сцены. Если сцену изменили, отпечатки расходятся и файл
экспортировать нельзя; если изменение отменили — снова совпадают, и нарезка опять годится.
"""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from slicer.engine.contracts import SliceOpts


def _r(values: Any) -> tuple[float, ...]:
    return tuple(round(float(v), 4) + 0.0 for v in values)


def _tidy(value: Any) -> Any:
    """Числа без хвоста округления: модель сдвинули и вернули — отпечаток тот же."""
    if isinstance(value, float):
        return round(value, 4) + 0.0
    if isinstance(value, dict):
        return {k: _tidy(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tidy(v) for v in value]
    return value


def _supports_digest(graph: Any) -> str:
    if graph.is_empty():
        return ""
    h = hashlib.blake2b(digest_size=16)
    h.update(np.round(np.array([n.pos for n in graph.nodes], dtype=np.float64), 3).astype(np.float32).tobytes())
    h.update(repr([(n.id, str(n.kind)) for n in graph.nodes]).encode())
    h.update(repr([(e.a, e.b, str(e.kind), round(e.d_start, 4), round(e.d_end, 4)) for e in graph.edges]).encode())
    h.update(repr(graph.raft).encode())
    return h.hexdigest()


def plate_signature(project: Any, plate_id: str | None = None) -> tuple[Any, Any, Any]:
    """`(модели, опоры, настройки изображения)` — от чего зависят картинки слоёв.

    Выдержки и скорости сюда не входят: они в картинки не попадают (см. `refresh_exposures`).
    """
    plate = project.get_plate(plate_id) if plate_id is not None else project.active_plate()
    if plate is None:
        return (None, None, None)
    nodes = [n for n in plate.nodes if n.visible]
    models = []
    for n in nodes:
        t = n.transform
        mods = [repr((str(m.kind), _tidy(m.params))) for m in n.modifier_stack if m.enabled]
        models.append(
            (
                n.node_id,
                n.mesh_sha256,
                _r(t.pos_xyz) + _r(t.rot_deg_xyz) + _r(t.scale_pct_xyz) + (round(float(t.lift_mm), 4) + 0.0,),
                tuple(bool(m) for m in t.mirror_xyz),
                tuple(mods),
            )
        )
    supports = tuple(_supports_digest(n.supports) for n in nodes)
    s, p = project.settings, project.printer
    image = repr((SliceOpts.from_settings(s, p), float(s.layer_height_mm), tuple(p.res_xy), tuple(p.pixel_mm)))
    # Форма опор берётся и из профиля поддержек — но только если опоры есть
    return tuple(models), (supports, repr(project.support_profile) if any(supports) else ""), image


def slice_is_fresh(project: Any, plate_id: str | None = None) -> bool:
    """Есть ли нарезка, и по нынешней ли сцене она сделана."""
    stack = project.get_slice_stack(plate_id)
    if stack is None:
        return False
    if stack.loaded_from:  # открыт готовый файл; модели, поставленные на этот стол, в нём не участвуют
        return not project.get_plate(plate_id or project.active_plate_id).nodes
    sig = stack.source_sig
    # Без отпечатка — загруженный тест выдержки: он к сцене не относится
    return sig is None or sig == plate_signature(project, plate_id)


def models_unchanged(project: Any, plate_id: str | None = None) -> bool:
    """Стоят ли модели так же, как при нарезке (опоры могли измениться)."""
    stack = project.get_slice_stack(plate_id)
    if stack is None:
        return False
    return stack.source_sig is None or stack.source_sig[0] == plate_signature(project, plate_id)[0]


def refresh_exposures(stack: Any, settings: Any) -> bool:
    """Записать в слои выдержки из нынешних настроек: ради них резать заново не нужно."""
    from slicer.engine.raster_ops import compute_z_schedule

    if stack.source_sig is None or not stack.layers:
        return False
    last = stack.layers[-1]
    # Верх чуть ниже края последнего слоя, чтобы округление не добавило лишний слой
    z_top = float(last.z_mm) + 0.25 * float(last.layer_height_mm)
    sz = max(0.1, float(settings.shrinkage_pct[2]) / 100.0)
    _z, _h, exposures = compute_z_schedule(z_top / sz, settings)
    if len(exposures) != len(stack.layers):
        raise ValueError(f"Число слоёв не сходится: {len(exposures)} и {len(stack.layers)}. Нарежьте заново")
    for layer, exp in zip(stack.layers, exposures):
        layer.exposure_s = float(exp)
    return True


__all__ = ["models_unchanged", "plate_signature", "refresh_exposures", "slice_is_fresh"]
