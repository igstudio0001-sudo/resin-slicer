"""Автосохранение, восстановление после сбоя и окно горячих клавиш."""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from unittest import mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import trimesh
from PySide6.QtCore import QEvent
from PySide6.QtGui import QKeyEvent, QKeySequence
from PySide6.QtWidgets import QApplication, QMessageBox

from slicer.engine.support_builder import add_manual_support
from slicer.model.contracts import Transform
from slicer.model.profiles import ProfileStore
from slicer.model.project_io import load_project, save_project, snapshot_project, write_snapshot
from slicer.ui.common.theme import apply_theme
from slicer.ui.shell.app_state import AppState
from slicer.ui.shell.main_window import MainWindow


def window(tmp: Path) -> MainWindow:
    win = MainWindow(profile_store=ProfileStore(tmp / "profiles"), state=AppState(tmp / "window.json"))
    win.show()
    QApplication.processEvents()
    return win


def close(win: MainWindow) -> None:
    win.project.mark_dirty(False)
    win.close()


def add_box(win: MainWindow, name: str, size=(20.0, 12.0, 8.0)):
    return win.add_mesh_to_active_plate(trimesh.creation.box(size), name)


def copies(tmp: Path) -> list[Path]:
    return sorted((tmp / "autosave").glob("*.rproj"))


def test_snapshot_ignores_later_edits(tmp: Path) -> None:
    """Снимок пишется в потоке, а модель тем временем правят: в файле — то, что было в момент снимка."""
    win = window(tmp)
    node = add_box(win, "Коробка")
    node.set_transform(Transform(pos_xyz=(7.0, 0.0, 0.0), lift_mm=6.0))
    m = node.placed_mesh()
    node.supports = add_manual_support(m.vertices, m.faces, (7, 0, 6), (0, 0, -1), win.project.support_profile, node.supports)
    n_sup, pos = len(node.supports.nodes), node.supports.nodes[0].pos
    snap = snapshot_project(win.project)
    node.supports.nodes[0].pos = (99.0, 99.0, 99.0)
    node.supports.nodes.pop()
    node.set_transform(Transform(pos_xyz=(-30.0, 0.0, 0.0)))
    node.name = "Другое"
    write_snapshot(snap, tmp / "s.rproj")
    (back,) = load_project(tmp / "s.rproj").active_plate().nodes
    assert (back.name, back.transform.pos_xyz[0], back.transform.lift_mm) == ("Коробка", 7.0, 6.0)
    assert len(back.supports.nodes) == n_sup and back.supports.nodes[0].pos == pos
    close(win)
    print("[OK] snapshot ignores later edits")


def test_autosave_cycle(tmp: Path) -> None:
    win = window(tmp)
    saver = win.autosaver
    assert not saver.save_now() and copies(tmp) == []  # пустой стол хранить незачем
    node = add_box(win, "A")
    assert saver.save_now() and saver.wait() and len(copies(tmp)) == 1
    (path,) = copies(tmp)
    assert [n.name for n in load_project(path).active_plate().nodes] == ["A"]
    assert win.project.dirty and win.project.project_path is None  # сам проект остаётся несохранённым
    assert not saver.save_now()  # с прошлого раза ничего не менялось
    win.transform_panel.pos_spins[0].setValue(11.0)
    assert saver.save_now() and saver.wait()
    assert load_project(path).active_plate().nodes[0].transform.pos_xyz[0] == 11.0
    # Обычное сохранение: копия больше не нужна
    win.save_project_file(tmp / "мой.rproj")
    assert copies(tmp) == [] and not saver.save_now()
    node.name = "B"
    win.project.mark_dirty(True)
    assert saver.save_now() and saver.wait() and len(copies(tmp)) == 1
    # Ошибка записи не роняет программу и видна в строке состояния
    win.project.mark_dirty(True)
    saver.folder = tmp / "window.json" / "нельзя"
    saver.save_now()
    saver.wait()
    saver.tick()
    assert "Автосохранение" in win.status_msg_label.text(), win.status_msg_label.text()
    saver.folder = tmp / "autosave"
    # Закрыли сами, без сохранения: восстанавливать нечего
    close(win)
    assert list((tmp / "autosave").iterdir()) == []
    # Другой проект тоже начинается с чистого листа
    win = window(tmp)
    add_box(win, "C")
    win.autosaver.save_now()
    win.autosaver.wait()
    win.open_project_file(tmp / "мой.rproj")
    assert copies(tmp) == []
    close(win)
    print("[OK] autosave cycle")


def test_autosave_interval_is_remembered(tmp: Path) -> None:
    win = window(tmp)
    assert win.autosaver.minutes == 3 and win.autosaver.timer.isActive() and win.autosaver.timer.interval() == 180_000
    win.set_autosave_minutes(0)
    assert not win.autosaver.timer.isActive()
    win.set_autosave_minutes(10)
    close(win)
    win = window(tmp)
    assert win.autosaver.minutes == 10 and win.autosaver.timer.interval() == 600_000
    assert [a.text() for a in win._autosave_menu.actions() if a.isChecked()] == ["Каждые 10 минут"]
    close(win)
    # Без файла настроек (проверки, встраивание) на диск ничего не пишется
    bare = MainWindow(profile_store=ProfileStore(tmp / "profiles"))
    add_box(bare, "A")
    assert not bare.autosaver.save_now()
    close(bare)
    print("[OK] autosave interval")


def test_restore_after_crash(tmp: Path) -> None:
    folder = tmp / "autosave"
    folder.mkdir()
    win = window(tmp)
    add_box(win, "Пропажа")
    save_project(win.project, tmp / "исходный.rproj")
    win.project.mark_dirty(True)
    snap = snapshot_project(win.project)
    close(win)
    asked: list[str] = []

    def crash(name: str = "p1_1") -> Path:
        write_snapshot(snap, folder / f"{name}.rproj")
        return folder / f"{name}.rproj"

    # Согласились: проект на месте, привязан к своему файлу и считается несохранённым
    crash()
    win = window(tmp)
    win._ask_restore = lambda text: asked.append(text) or "yes"
    assert win.offer_restore()
    assert [n.name for n in win.project.active_plate().nodes] == ["Пропажа"] and "Пропажа" in asked[-1]
    assert win.project.dirty and win.project.project_path == tmp / "исходный.rproj"
    win.autosaver.wait()
    assert len(copies(tmp)) == 1 and copies(tmp)[0].stem == win.autosaver.name  # новый сбой его не съест
    assert not win.offer_restore()  # своё собственное не предлагаем
    close(win)

    # Отказались — копия удалена; отложили — ждёт следующего запуска
    left = crash()
    win = window(tmp)
    win._ask_restore = lambda _t: "later"
    assert not win.offer_restore() and left.exists()
    win._ask_restore = lambda _t: "no"
    assert not win.offer_restore() and not left.exists()

    # Копия открытой сейчас второй программы не трогается
    alive = crash("p2_2")
    with open(folder / "p2_2.lock", "w"):
        asked.clear()
        win._ask_restore = lambda t: asked.append(t) or "no"
        assert not win.offer_restore() and alive.exists() and not asked
    alive.unlink()

    # Испорченная копия: сообщение один раз, файл отложен в сторону
    crash("p3_3").write_bytes(b"PK\x03\x04 broken")
    real, shown = QMessageBox.warning, []
    QMessageBox.warning = staticmethod(lambda *a, **_k: shown.append(a[1]))
    win._ask_restore = lambda _t: "yes"
    assert not win.offer_restore() and len(shown) == 1
    assert not win.offer_restore() and len(shown) == 1 and (folder / "p3_3.bad").exists()
    QMessageBox.warning = real
    close(win)
    print("[OK] restore after crash")


def test_autosave_does_not_freeze_window(tmp: Path) -> None:
    win = window(tmp)
    ball = trimesh.creation.icosphere(subdivisions=7, radius=20.0)  # 327 тысяч граней
    win.add_mesh_to_active_plate(ball, "Шар")
    t = time.perf_counter()
    assert win.autosaver.save_now()
    spent = time.perf_counter() - t
    assert win.autosaver.wait() and copies(tmp)
    assert spent < 0.15, spent
    close(win)
    print(f"[OK] autosave takes {spent * 1000:.0f} ms of window time")


def test_every_hotkey_works_and_is_listed(tmp: Path) -> None:
    win = window(tmp)
    add_box(win, "A")
    listed = " ".join(f"{keys} {text}" for _title, rows in win.hotkey_groups() for keys, text in rows)
    checked = 0
    for name, act in win.actions.all_actions().items():
        seq = act.shortcut()
        if seq.isEmpty():
            continue
        hits = []
        act.setEnabled(True)  # «Повторить» выключено, пока нечего повторять
        win.actions._callbacks[name] = lambda n=name: hits.append(n)
        combo = seq[0]
        ev = QKeyEvent(QEvent.Type.KeyPress, combo.key(), combo.keyboardModifiers())
        assert win.actions.handle_key_event(ev) and hits == [name], (name, seq.toString(), hits)
        shown = seq.toString(QKeySequence.SequenceFormat.NativeText)
        assert shown in listed and act.text().rstrip(".") in listed, (name, shown)
        checked += 1
    assert checked >= 22, checked
    for word in ("Правая кнопка", "Колесо", "Пробел", "Shift"):  # мышь и правка слоя — тоже здесь
        assert word in listed, word
    close(win)
    print(f"[OK] {checked} hotkeys work and are listed")


def test_about_names_license_and_source(tmp: Path) -> None:
    """«О программе» говорит, под какой лицензией программа, что гарантий нет и где взять исходный код."""
    win = window(tmp)
    with mock.patch.object(QMessageBox, "about") as shown:
        win._show_about()
    text = shown.call_args.args[2]
    for part in ("AGPL", "без гарантий", "LICENSE", "https://github.com/igstudio0001-sudo/resin-slicer"):
        assert part in text, part
    close(win)


TESTS = (
    test_snapshot_ignores_later_edits,
    test_autosave_cycle,
    test_autosave_interval_is_remembered,
    test_restore_after_crash,
    test_autosave_does_not_freeze_window,
    test_every_hotkey_works_and_is_listed,
    test_about_names_license_and_source,
)


def main(names: list[str]) -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    for test in TESTS:
        if not names or test.__name__ in names:
            with tempfile.TemporaryDirectory() as td:
                test(Path(td))
                app.processEvents()
    print("ALL AUTOSAVE AND HELP TESTS PASSED")


if __name__ == "__main__":
    main(sys.argv[1:])
