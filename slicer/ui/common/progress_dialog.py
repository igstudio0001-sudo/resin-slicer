"""Окошко «сколько сделано» с кнопкой «Отмена» для долгого дела, результата которого ждут."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from slicer.engine.contracts import JobHandle, JobLane
from slicer.engine.jobs import JobManager

_QUICK_S = 0.2  # дело короче этого заканчивается без окошка: оно бы только мелькнуло


class ProgressDialog(QDialog):
    """Дело идёт в фоновом потоке, окно программы живо, но до конца дела не нажимается."""

    def __init__(self, title: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(400)
        self._handle: JobHandle | None = None

        self.status_label = QLabel("Готовлю…", self)
        self.status_label.setProperty("muted", True)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.cancel_btn = QPushButton("Отмена", self)
        self.cancel_btn.clicked.connect(self.reject)
        row = QHBoxLayout()
        row.addWidget(self.progress_bar, 1)
        row.addWidget(self.cancel_btn, 0)
        root = QVBoxLayout(self)
        root.addWidget(self.status_label)
        root.addLayout(row)

    def run(self, jobs: JobManager, worker: Callable[..., Any]) -> Any:
        """Дождаться `worker(progress_cb, cancel_flag)` и вернуть его результат; `None` — дело отменили.

        Ошибка внутри `worker` выходит отсюда как обычное исключение.
        """
        handle = self._handle = jobs.submit(
            JobLane.COMPUTE,
            worker,
            label=self.windowTitle(),
            on_progress=self._show_progress,
            on_finished=lambda _result: self.accept(),
            on_error=lambda _exc: self.accept(),
            on_cancelled=self.accept,
        )
        if not handle.wait(_QUICK_S):
            self.exec()
        self.deleteLater()
        if handle.error is not None:
            raise handle.error
        return handle.result

    def _show_progress(self, done: float, what: str) -> None:
        self.progress_bar.setValue(round(done * 100))
        if what and self.cancel_btn.isEnabled():
            self.status_label.setText(what)

    def reject(self) -> None:
        """«Отмена», Esc и крестик: окошко закроется само, когда дело остановится."""
        if self._handle is not None and not self._handle.is_done:
            self._handle.cancel()
            self.cancel_btn.setEnabled(False)
            self.status_label.setText("Останавливаю…")
