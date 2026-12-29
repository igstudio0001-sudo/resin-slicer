"""Entry point for Resin Slicer v2."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

VENV_PYTHON = Path.home() / ".venvs" / "slicer" / "Scripts" / "python.exe"

try:
    import PySide6  # noqa: F401
except ModuleNotFoundError:
    # Запустили «не тем» Python (кнопка в VS Code, двойной щелчок по .py) — в нём нет библиотек.
    # Перезапускаемся тем, где они установлены.
    if __name__ == "__main__" and VENV_PYTHON.is_file() and "RESIN_SLICER_RELAUNCHED" not in os.environ:
        print("В этом Python нет библиотек слайсера, запускаю через", VENV_PYTHON, flush=True)
        raise SystemExit(
            subprocess.call(
                [str(VENV_PYTHON), str(Path(__file__).resolve()), *sys.argv[1:]],
                env={**os.environ, "RESIN_SLICER_RELAUNCHED": "1"},
            )
        )
    raise

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPixmap, QSurfaceFormat
from PySide6.QtWidgets import QApplication, QSplashScreen


def _make_splash() -> QSplashScreen:
    """Заставка: библиотеки грузятся десятки секунд, без неё кажется, что ничего не запустилось."""
    pm = QPixmap(460, 170)
    pm.fill(QColor("#1b1e26"))
    painter = QPainter(pm)
    painter.setPen(QColor("#00b4d8"))
    painter.setFont(QFont("Segoe UI", 20, QFont.Weight.DemiBold))
    painter.drawText(pm.rect().adjusted(24, 24, -24, -80), Qt.AlignmentFlag.AlignLeft, "Resin Slicer v2")
    painter.setPen(QColor("#9aa3b2"))
    painter.setFont(QFont("Segoe UI", 10))
    painter.drawText(24, 100, "Запуск занимает около полуминуты, подождите")
    painter.end()
    return QSplashScreen(pm)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv if argv is None else argv)

    # Configure default OpenGL 3.3 Core surface format before QApplication creation
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setStencilBufferSize(8)
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(args)
    app.setApplicationName("Resin Slicer v2")
    app.setOrganizationName("ResinSlicer")

    splash = _make_splash()
    splash.show()

    def stage(text: str) -> None:
        splash.showMessage(
            f"   {text}\n", Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, QColor("#e6e9ef")
        )
        app.processEvents()

    # Тяжёлые импорты — только после появления заставки
    stage("1/4  Математические библиотеки…")
    import scipy.spatial  # noqa: F401

    stage("2/4  Работа с 3D-моделями…")
    import trimesh  # noqa: F401

    stage("3/4  Модули слайсера…")
    from slicer.ui.common.theme import apply_theme
    from slicer.ui.shell.app_state import AppState
    from slicer.ui.shell.main_window import MainWindow

    stage("4/4  Создание окна…")
    apply_theme(app)
    win = MainWindow(state=AppState(Path(__file__).resolve().parent / "profiles" / "window.json"))
    win.show()
    splash.finish(win)
    app._freeze_log = _watch_freezes(app)
    win.offer_restore()

    # Optional CLI file paths (.stl / .obj / .3mf / .rproj)
    cli_files = [a for a in args[1:] if not a.startswith("-") and Path(a).is_file()]
    if cli_files:
        win.load_paths(cli_files)

    return app.exec()


def _watch_freezes(app, limit_s: float = 15.0, path: Path | None = None):
    """Если окно не отвечает дольше `limit_s`, записать в `logs/зависания.txt`, на чём оно стоит."""
    import faulthandler

    from PySide6.QtCore import QTimer

    path = path or Path(__file__).resolve().parent / "logs" / "зависания.txt"
    try:
        path.parent.mkdir(exist_ok=True)
        log = open(path, "a", encoding="utf-8")  # noqa: SIM115 - нужен до конца работы
    except OSError:
        return None
    # Каждую секунду отсчёт начинается заново; сработает он, только если окно встало
    timer = QTimer(app)
    timer.timeout.connect(lambda: faulthandler.dump_traceback_later(limit_s, file=log))
    app.aboutToQuit.connect(faulthandler.cancel_dump_traceback_later)
    timer.start(1000)
    return timer, log


if __name__ == "__main__":
    raise SystemExit(main())
