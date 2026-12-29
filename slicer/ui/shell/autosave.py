"""Автосохранение: копия несохранённого проекта на случай сбоя, зависания или отключения питания.

Раз в несколько минут несохранённый проект пишется в папку `autosave`. Файл проекта пользователя
при этом не трогается. Копия удаляется, когда проект сохранили или программу закрыли как обычно,
поэтому всё, что нашлось в папке при запуске, осталось от сбоя.
"""
from __future__ import annotations

import contextlib
import os
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, QTimer

from slicer.model.project_io import snapshot_project, write_snapshot


class AutoSaver(QObject):
    def __init__(self, window: Any, folder: Path | None, minutes: int) -> None:
        super().__init__(window)
        self.window = window
        self.folder = folder
        self.name = f"{os.getpid()}_{time.time_ns() // 1_000_000}"
        self.minutes = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self._thread: threading.Thread | None = None
        self._error: Exception | None = None
        self._saved: tuple[int, int] | None = None
        self._lock: Any = None  # пока файл открыт, другая программа видит, что эта ещё работает
        self.set_minutes(minutes)

    def set_minutes(self, minutes: int) -> None:
        """Как часто сохранять; 0 — не сохранять."""
        self.minutes = max(0, int(minutes))
        if self.minutes and self.folder is not None:
            self.timer.start(self.minutes * 60_000)
        else:
            self.timer.stop()

    @property
    def path(self) -> Path | None:
        return None if self.folder is None else self.folder / f"{self.name}.rproj"

    def tick(self) -> None:
        if self._error is not None:
            self.window.set_status(f"Автосохранение не удалось: {self._error}")
            self._error = None
        self.save_now()

    def save_now(self) -> bool:
        """Начать запись копии, если есть что спасать. Окно занято только снимком, пишет поток."""
        project = self.window.project
        if self.folder is None or not project.dirty or not any(p.nodes for p in project.plates):
            return False
        mark = (id(project), project.revision)
        if self._saved == mark or (self._thread is not None and self._thread.is_alive()):
            return False
        snapshot = snapshot_project(project)
        self._thread = threading.Thread(target=self._write, args=(snapshot, self.folder, mark), daemon=True)
        self._thread.start()
        return True

    def _write(self, snapshot: list, folder: Path, mark: tuple[int, int]) -> None:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            if self._lock is None:
                self._lock = open(folder / f"{self.name}.lock", "w")  # noqa: SIM115 - закрывается в close()
            write_snapshot(snapshot, folder / f"{self.name}.rproj", compress_meshes=False)
            self._saved = mark
        except Exception as exc:  # noqa: BLE001 - о неудаче скажет строка состояния
            self._error = exc

    def wait(self, timeout_s: float = 20.0) -> bool:
        if self._thread is not None:
            self._thread.join(timeout_s)
        return self._error is None

    def forget(self) -> None:
        """Проект сохранён или закрыт пользователем: копия больше не нужна."""
        self.wait()
        self._saved = None
        if self.path is not None:
            with contextlib.suppress(OSError):
                self.path.unlink(missing_ok=True)

    def close(self) -> None:
        self.timer.stop()
        self.forget()
        if self._lock is not None:
            self._lock.close()
            with contextlib.suppress(OSError):
                Path(self._lock.name).unlink(missing_ok=True)
            self._lock = None

    def leftovers(self) -> list[Path]:
        """Копии, оставшиеся после сбоя, новые первыми. Копии работающих сейчас программ не в счёт."""
        if self.folder is None or not self.folder.is_dir():
            return []
        for tmp in self.folder.glob(".rproj_tmp_*"):  # запись, оборванная сбоем
            with contextlib.suppress(OSError):
                if time.time() - tmp.stat().st_mtime > 3600:
                    tmp.unlink()
        found = []
        for lock in self.folder.glob("*.lock"):
            if lock.stem != self.name:
                with contextlib.suppress(OSError):
                    lock.unlink()  # открытый работающей программой файл Windows удалить не даст
        for copy in self.folder.glob("*.rproj"):
            if copy.stem != self.name and not copy.with_suffix(".lock").exists():
                found.append(copy)
        return sorted(found, key=lambda p: p.stat().st_mtime, reverse=True)


__all__ = ["AutoSaver"]
