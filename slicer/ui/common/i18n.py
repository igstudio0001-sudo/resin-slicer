"""Lightweight Russian / English localization table for slicer.

Russian (`"ru"`) is the default UI language; calling `set_language("en")`
switches lookups immediately.
"""
from __future__ import annotations

from typing import Any

_CURRENT_LANG: str = "ru"

STRINGS: dict[str, dict[str, str]] = {
    # Workspace tabs & process bar
    "tab.start": {"ru": "Старт", "en": "Start"},
    "tab.prepare": {"ru": "Подготовка", "en": "Prepare"},
    "tab.repair": {"ru": "Ремонт", "en": "Repair"},
    "tab.support": {"ru": "Поддержки", "en": "Support"},
    "tab.analyze": {"ru": "Анализ", "en": "Analyze"},
    "tab.slice": {"ru": "Нарезка", "en": "Slice"},
    "stage.models": {"ru": "Модели", "en": "Models"},
    "stage.prepare": {"ru": "Подготовка", "en": "Prepare"},
    "stage.supports": {"ru": "Поддержки", "en": "Supports"},
    "stage.analyze": {"ru": "Анализ", "en": "Analyze"},
    "stage.slice": {"ru": "Нарезка", "en": "Slice"},
    "stage.project": {"ru": "Проект", "en": "Project"},
    "stage.export": {"ru": "Экспорт", "en": "Export"},
    # Top menu & file actions
    "menu.file": {"ru": "Файл", "en": "File"},
    "menu.edit": {"ru": "Правка", "en": "Edit"},
    "menu.view": {"ru": "Вид", "en": "View"},
    "menu.tools": {"ru": "Инструменты", "en": "Tools"},
    "menu.printer": {"ru": "Принтер", "en": "Printer"},
    "menu.help": {"ru": "Справка", "en": "Help"},
    "action.open": {"ru": "Открыть", "en": "Open"},
    "action.save": {"ru": "Сохранить", "en": "Save"},
    "action.save_project": {"ru": "Сохранить проект", "en": "Save Project"},
    "action.undo": {"ru": "Отменить", "en": "Undo"},
    "action.redo": {"ru": "Повторить", "en": "Redo"},
    "action.settings": {"ru": "Настройки", "en": "Settings"},
    "action.slice": {"ru": "Нарезать", "en": "Slice"},
    "action.export": {"ru": "Экспорт", "en": "Export"},
    "action.lan_send": {"ru": "Отправить по LAN", "en": "Send via LAN"},
    "action.apply": {"ru": "Применить", "en": "Apply"},
    "action.cancel": {"ru": "Отмена", "en": "Cancel"},
    "action.reset": {"ru": "Сброс", "en": "Reset"},
    "action.delete": {"ru": "Удалить", "en": "Delete"},
    "action.copy": {"ru": "Копировать", "en": "Clone"},
    # Transform & rail tools
    "tool.select": {"ru": "Выбор", "en": "Select"},
    "tool.move": {"ru": "Переместить", "en": "Move"},
    "tool.rotate": {"ru": "Повернуть", "en": "Rotate"},
    "tool.scale": {"ru": "Масштаб", "en": "Scale"},
    "tool.mirror": {"ru": "Зеркало", "en": "Mirror"},
    "tool.lay_flat": {"ru": "На грань", "en": "Lay Flat"},
    "tool.drop_bed": {"ru": "На стол", "en": "Drop to Bed"},
    "tool.center": {"ru": "Центр", "en": "Center"},
    "tool.arrange": {"ru": "Расставить", "en": "Auto-Layout"},
    "tool.auto_orient": {"ru": "Авто-ориентация", "en": "Auto-Orient"},
    "tool.hollow": {"ru": "Полость", "en": "Hollow"},
    "tool.infill": {"ru": "Заполнение", "en": "Infill"},
    "tool.hole": {"ru": "Отверстие", "en": "Dig Hole"},
    "tool.cut": {"ru": "Разрез", "en": "Cut"},
    "tool.split": {"ru": "Разделить", "en": "Split Shells"},
    "tool.merge": {"ru": "Объединить", "en": "Merge"},
    "tool.boolean": {"ru": "Булевы", "en": "Boolean"},
    "tool.text": {"ru": "Текст", "en": "Text Tag"},
    "tool.measure": {"ru": "Линейка", "en": "Measure"},
    # Repair tools
    "tool.repair": {"ru": "Проверка", "en": "Detect"},
    "tool.auto_repair": {"ru": "Авто-ремонт", "en": "Auto-Repair"},
    "tool.remesh": {"ru": "Ремеш", "en": "Remesh"},
    "tool.fill_holes": {"ru": "Закрыть дыры", "en": "Close Holes"},
    "tool.flip_normals": {"ru": "Нормали", "en": "Flip Normals"},
    # Support tools
    "tool.support_magic": {"ru": "Магия", "en": "Magic Support"},
    "tool.support_auto": {"ru": "Авто", "en": "Auto"},
    "tool.support_manual": {"ru": "Вручную", "en": "Manual"},
    "tool.support_edit": {"ru": "Правка", "en": "Edit"},
    "tool.support_batch": {"ru": "Кисть", "en": "Area Brush"},
    "tool.support_mirror": {"ru": "Зеркало", "en": "Mirror"},
    "tool.support_raft": {"ru": "Рафт", "en": "Raft"},
    "tool.support_brace": {"ru": "Распорки", "en": "Cross-Brace"},
    "tool.support_tree": {"ru": "Дерево", "en": "Tree Merge"},
    "tool.support_profiles": {"ru": "Профили", "en": "Profiles"},
    # Analysis
    "tool.overhang": {"ru": "Нависания", "en": "Overhangs"},
    "tool.suction": {"ru": "Присоски", "en": "Suction Cups"},
    "tool.collision": {"ru": "Коллизии", "en": "Collisions"},
    "tool.islands": {"ru": "Островки", "en": "Islands"},
    "tool.calibrator": {"ru": "Калибровка", "en": "Calibrator"},
    # View modes
    "view.solid": {"ru": "Сплошной", "en": "Solid"},
    "view.xray": {"ru": "Рентген", "en": "X-Ray"},
    "view.cavity": {"ru": "Полости", "en": "Cavity"},
    "view.wire": {"ru": "Сетка", "en": "Wireframe"},
    "view.overhang": {"ru": "Нависания", "en": "Overhangs"},
    "view.ortho": {"ru": "Орто", "en": "Ortho"},
    "view.fit": {"ru": "Вместить", "en": "Fit View"},
    "view.home": {"ru": "Изометрия", "en": "Home"},
    # 2D Layer preview & pixel editor
    "layer.title": {"ru": "Предпросмотр слоёв", "en": "Layer Preview"},
    "layer.layer": {"ru": "Слой", "en": "Layer"},
    "layer.play": {"ru": "Воспроизвести слои", "en": "Play Layers"},
    "layer.pause": {"ru": "Пауза", "en": "Pause"},
    "layer.prev": {"ru": "Предыдущий слой", "en": "Previous Layer"},
    "layer.next": {"ru": "Следующий слой", "en": "Next Layer"},
    "layer.tool.view": {"ru": "Обзор", "en": "View"},
    "layer.tool.brush": {"ru": "Кисть", "en": "Brush"},
    "layer.tool.eraser": {"ru": "Ластик", "en": "Eraser"},
    "layer.tool.rect": {"ru": "Прямоуг.", "en": "Rect"},
    "layer.brush_size": {"ru": "Размер", "en": "Size"},
    "layer.grey_value": {"ru": "Яркость", "en": "Grey"},
    "layer.show_islands": {"ru": "Островки", "en": "Islands"},
    "layer.show_suction": {"ru": "Присоски", "en": "Suction"},
    "layer.zoom_in": {"ru": "Приблизить", "en": "Zoom In"},
    "layer.zoom_out": {"ru": "Отдалить", "en": "Zoom Out"},
    "layer.zoom_fit": {"ru": "По экрану", "en": "Fit"},
    "layer.empty": {"ru": "Нет нарезанных слоёв", "en": "No sliced layers"},
    "layer.lit_px": {"ru": "Засвечено", "en": "Lit"},
    # Complexity tiers
    "tier.basic": {"ru": "Базовый", "en": "Basic"},
    "tier.advanced": {"ru": "Продвинутый", "en": "Advanced"},
    "tier.pro": {"ru": "Про", "en": "Pro"},
    # Plate & scene
    "plate.add": {"ru": "Новый стол", "en": "Add Plate"},
    "plate.default": {"ru": "Стол {n}", "en": "Plate {n}"},
    "scene.tree": {"ru": "Объекты сцены", "en": "Scene Objects"},
    "status.ready": {"ru": "Готово", "en": "Ready"},
}


def get_language() -> str:
    """Return active UI language code (`"ru"` or `"en"`)."""
    return _CURRENT_LANG


def set_language(lang: str) -> None:
    """Switch active UI language (`"ru"` or `"en"`)."""
    global _CURRENT_LANG
    norm = lang.strip().lower()
    if norm not in ("ru", "en"):
        raise ValueError(f"Unsupported language {lang!r}; expected 'ru' or 'en'")
    if norm == _CURRENT_LANG:
        return
    _CURRENT_LANG = norm


def tr_ru(key: str, fallback: str | None = None, **fmt: Any) -> str:
    """Translate `key` in the active language (Russian default).

    Falls back to Russian, then English, then `fallback`, then `key`.
    Supports optional `str.format(**fmt)` placeholders.
    """
    entry = STRINGS.get(key)
    if entry is not None:
        text = entry.get(_CURRENT_LANG) or entry.get("ru") or entry.get("en") or key
    else:
        text = fallback if fallback is not None else key
    if fmt:
        try:
            return text.format(**fmt)
        except (KeyError, ValueError):
            return text
    return text


tr = tr_ru


__all__ = [
    "STRINGS",
    "get_language",
    "set_language",
    "tr",
    "tr_ru",
]
