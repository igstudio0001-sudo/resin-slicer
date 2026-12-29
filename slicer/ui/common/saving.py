"""Общее для всего, что сохраняет модели в файл: имя по умолчанию и приписка о том, чего в файле нет."""
from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

from slicer.model.contracts import ModifierKind
from slicer.model.scene import ModelNode

MESH_EXTS = {".stl", ".obj", ".3mf", ".ply", ".off"}
DROP_EXTS = MESH_EXTS | {".rproj", ".pwmb"}


def file_stem(name: str) -> str:
    """Имя модели → имя файла: без расширения и без знаков, которые Windows не разрешает."""
    ext = Path(name).suffix
    base = name[: -len(ext)] if ext.lower() in DROP_EXTS else name
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", base).strip(" .") or "модель"


def carved_note(nodes: Iterable[ModelNode], kind: str) -> str:
    """Полость и отверстия, заданные модификатором, бывают только в слоях: в файле модели `kind` их нет."""
    carved = any(m.enabled and m.kind in (ModifierKind.HOLLOW, ModifierKind.HOLE) for n in nodes for m in n.modifier_stack)
    return f" Полость и отверстия в {kind} не попали: они вырезаются при нарезке." if carved else ""
