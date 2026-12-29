"""То, что окно помнит между запусками: недавние файлы и мелкие настройки."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

MAX_RECENT = 10


class AppState:
    """Хранится в JSON-файле; без пути — только в памяти, пока окно открыто."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self._data: dict[str, Any] = {}
        if self.path is not None:
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                self._data = loaded if isinstance(loaded, dict) else {}
            except (OSError, ValueError):  # первого запуска или испорченного файла бояться незачем
                self._data = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self._data[key] = value
        if self.path is None:
            return
        tmp = self.path.with_suffix(".tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:  # папка только для чтения: окно работает и без памяти
            pass

    def recent(self) -> list[str]:
        items = self._data.get("recent")
        return [str(p) for p in items][:MAX_RECENT] if isinstance(items, list) else []

    def add_recent(self, path: Path | str) -> None:
        new = os.path.abspath(path)
        rest = [p for p in self.recent() if os.path.normcase(p) != os.path.normcase(new)]
        self.set("recent", [new, *rest][:MAX_RECENT])

    def drop_recent(self, path: Path | str) -> None:
        self.set("recent", [p for p in self.recent() if os.path.normcase(p) != os.path.normcase(str(path))])

    def clear_recent(self) -> None:
        self.set("recent", [])


__all__ = ["AppState", "MAX_RECENT"]
