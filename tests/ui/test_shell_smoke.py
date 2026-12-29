"""Headless Qt6 smoke & integration test suite for Shell.

Covers:
1. MainWindow launch + synthetic box mesh load + SceneTreePanel / TransformPanel / SlicePanel sync
2. Context-aware Delete shortcut routing (ToolHost intercepts Delete before model deletion!)
3. All 5 workspace tabs + 3D/2D/Split slice view toggling
4. Multi-plate creation, switching, and tab badges
5. SettingsDialog (6 tabs + Z-range), PrinterManagerDialog (Custom R&D + pitch),
   RDCalibratorDialog (all 7 LCD patterns + R_E_R_F), ExportDialog, SDCPDialog
6. Async full-plate slicing via JobManager (SLICE lane) -> ProcessBar & LayerPreviewPanel
   update + 2D pixel edit sync back to SliceStack
7. `.rproj` save & load roundtrip directly through MainWindow
"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import trimesh
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication, QMessageBox

from slicer.exporters.rd_calibrator import SUPPORTED_PATTERNS
from slicer.model.contracts import HeightRange, ModifierKind, ModifierSpec, PrinterProfile, PrintSettings
from slicer.model.profiles import ProfileStore
from slicer.ui.common.theme import apply_theme
from slicer.ui.shell.dialogs import (
    ExportDialog,
    PrinterManagerDialog,
    RDCalibratorDialog,
    SDCPDialog,
    SettingsDialog,
)
from slicer.ui.shell.main_window import WORKSPACE_MODES, MainWindow
from slicer.ui.tools.tool_base import ToolBase


class _DummyDeleteEatingTool(ToolBase):
    """Test tool verifying Delete routes to ToolHost FIRST before deleting models."""

    tool_id = "dummy_delete_tool"
    title = "Dummy Delete Interceptor"

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(ctx, parent)
        self.delete_intercepted = 0

    def on_key_press(self, event: QKeyEvent) -> bool:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_intercepted += 1
            return True
        return False


def _pump_until(app: QApplication, predicate, timeout_s: float = 20.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(predicate())


def run_tests() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)

    with tempfile.TemporaryDirectory(prefix="slicer_shell_") as tmp_dir:
        tmp = Path(tmp_dir)
        store = ProfileStore(root_dir=tmp / "profiles", seed_builtins=True)

        # Use a fast, compact resolution printer profile so headless slicing completes in <2s
        fast_printer = PrinterProfile(
            id="test_fast_lcd",
            name="Test Fast LCD",
            vendor="Test",
            machine_name="FastLCD",
            res_xy=(320, 200),
            size_xyz=(120.0, 75.0, 100.0),
            export_format="goo",
            supports_tsmc=True,
            supports_per_layer_params=True,
        )
        store.save_printer(fast_printer)

        win = MainWindow(profile_store=store)
        win.project.set_printer(fast_printer)
        win.project.set_settings(
            PrintSettings(
                id="fast_test",
                name="Fast Test 0.5mm",
                layer_height_mm=0.5,
                bottom_layer_count=2,
                bottom_exposure_s=10.0,
                transition_layer_count=1,
                exposure_s=2.0,
                aa_enabled=False,
            )
        )
        win.show()
        app.processEvents()

        # 1. Load a synthetic 20x16x8 mm box mesh
        box = trimesh.creation.box(extents=(20.0, 16.0, 8.0))
        node = win.add_mesh_to_active_plate(box, "TestBox")
        app.processEvents()

        assert len(win.project.active_plate().nodes) == 1
        assert win.scene_tree.tree.topLevelItemCount() == 1
        assert win.scene_tree.selected_node_ids() == [node.node_id]
        assert win.process_bar.stage_state("models") == "done"

        # Test TransformPanel move + Undo/Redo
        win.transform_panel.pos_spins[0].setValue(12.5)
        app.processEvents()
        assert abs(node.transform.pos_xyz[0] - 12.5) < 1e-3
        assert win.undo_stack.can_undo
        win.undo_action()
        app.processEvents()
        assert abs(node.transform.pos_xyz[0] - 0.0) < 1e-3
        win.redo_action()
        app.processEvents()
        assert abs(node.transform.pos_xyz[0] - 12.5) < 1e-3

        # 2. Context-aware Delete shortcut routing (ToolHost first!)
        dummy_tool = _DummyDeleteEatingTool(win.tool_ctx)
        win.tool_host.register_tool(dummy_tool)
        win.activate_tool("dummy_delete_tool")
        app.processEvents()

        del_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
        consumed = win.actions.handle_key_event(del_ev)
        assert consumed is True
        assert dummy_tool.delete_intercepted == 1
        # Model MUST still exist!
        assert len(win.project.active_plate().nodes) == 1

        # Close tool and verify Delete now removes the selected model (and Undo restores it!)
        win.close_active_tool()
        app.processEvents()
        consumed2 = win.actions.handle_key_event(del_ev)
        assert consumed2 is True
        assert len(win.project.active_plate().nodes) == 0
        win.undo_action()
        app.processEvents()
        assert len(win.project.active_plate().nodes) == 1
        print("[OK] 1-2. Mesh load, TransformPanel + Undo/Redo, and context-aware Delete routing")

        # 3. Switch all 5 workspace tabs + verify real ToolRegistry integration
        for mode_key, _title in WORKSPACE_MODES:
            win.set_workspace(mode_key)
            app.processEvents()
            assert win._workspace_mode == mode_key
        win.set_workspace("prepare")
        app.processEvents()

        for sample_tid in ("hollow_infill", "repair", "support_edit", "overhangs"):
            t_inst = win.activate_tool(sample_tid)
            app.processEvents()
            assert t_inst is not None, f"Failed to activate canonical tool {sample_tid}"
            assert win.right_bottom_stack.currentIndex() == 1
        win.close_active_tool()
        app.processEvents()
        assert win.right_bottom_stack.currentIndex() == 0
        print("[OK] 3. Switched all 5 workspace tabs & activated real ToolRegistry tools")

        # 4. Add a 2nd build plate & verify tab count + switching back
        p1_id = win.project.active_plate_id
        p2 = win.add_new_plate()
        app.processEvents()
        assert len(win.project.plates) == 2
        assert win.plate_bar.tab_bar.count() == 2
        assert win.project.active_plate_id == p2.plate_id
        assert win.scene_tree.tree.topLevelItemCount() == 0
        win.project.set_active_plate(p1_id)
        app.processEvents()
        assert win.scene_tree.tree.topLevelItemCount() == 1
        print("[OK] 4. Multi-plate add & tab switching verified")

        # 5. Open & exercise SettingsDialog, PrinterManagerDialog, RDCalibratorDialog, SDCPDialog
        s_dlg = SettingsDialog(win.project, store, parent=win)
        assert s_dlg.tabs.count() == 6
        s_dlg._settings.height_ranges.append(
            HeightRange(z_min_mm=0.0, z_max_mm=4.0, overrides={"exposure_s": 2.1, "layer_height_mm": 0.5})
        )
        s_dlg.z_multi_en.setChecked(True)
        s_dlg._refresh_z_table()
        assert s_dlg.z_table.rowCount() == 1
        s_dlg.apply_to_project()
        assert win.project.settings.multi_param_enabled is True
        assert len(win.project.settings.height_ranges) == 1
        s_dlg.close()

        pm_dlg = PrinterManagerDialog(win.project, store, parent=win)
        before_cnt = len(store.list_printers())
        pm_dlg._add_custom_rd()
        assert len(store.list_printers()) == before_cnt + 1
        pm_dlg.ed_res_x.setValue(4000)
        pm_dlg.ed_sx.setValue(100.0)
        assert abs(pm_dlg.ed_px.value() - 25.0) < 0.05
        pm_dlg.close()

        rd_dlg = RDCalibratorDialog(win.project, parent=win)
        for pat in SUPPORTED_PATTERNS:
            idx = rd_dlg.pat_combo.findData(pat)
            assert idx >= 0
            rd_dlg.pat_combo.setCurrentIndex(idx)
            img = rd_dlg.generate_pattern_preview()
            assert img.ndim == 2 and img.dtype == np.uint8
        rerf = rd_dlg.generate_rerf()
        assert len(rerf.zones) == 8
        assert rerf.layer_count >= 4
        assert rd_dlg.rerf_table.rowCount() == 8
        rd_dlg.close()

        sdcp_dlg = SDCPDialog(win.project, win.job_manager, parent=win)
        assert sdcp_dlg.printer_table.columnCount() == 4
        sdcp_dlg.close()
        print("[OK] 5. SettingsDialog (6 tabs + Z-range), PrinterManagerDialog, RDCalibratorDialog (7 patterns + R_E_R_F), SDCPDialog")

        # 6. Run async slice via MainWindow.start_slice() -> verify ProcessBar & LayerPreviewPanel
        handle = win.start_slice()
        assert handle is not None
        ok = _pump_until(
            app,
            lambda: win.project.get_slice_stack(p1_id) is not None and win._slice_handle is None,
            timeout_s=20.0,
        )
        assert ok, "Async slice did not complete within timeout"

        stack = win.project.get_slice_stack(p1_id)
        assert stack is not None and stack.layer_count >= 10
        assert win._workspace_mode == "slice"
        assert win.process_bar.stage_state("slice") == "done"
        assert win.layer_preview.scrubber.layer_count() == stack.layer_count
        assert win.slice_panel._is_sliced is True

        # Toggle Slice view modes (3d / 2d / split)
        for vm in ("3d", "2d", "split"):
            win.set_slice_view_mode(vm)
            app.processEvents()
            assert win._slice_view_mode == vm

        # Verify 2D pixel edit syncs back into SliceStack
        win.layer_preview.scrubber.set_layer(2, emit=True)
        app.processEvents()
        before_lit = stack.layers[2].lit_px
        win.layer_preview.canvas.paint_rect(2, 2, 18, 18, value=255)
        app.processEvents()
        assert stack.layers[2].lit_px != before_lit

        # Verify ExportDialog exports a real .goo file via JobManager
        exp_dlg = ExportDialog(
            win.project,
            stack,
            win.job_manager,
            default_dir=str(tmp),
            parent=win,
        )
        out_goo = tmp / "smoke_out.goo"
        exp_dlg.path_edit.setText(str(out_goo))
        exp_dlg.start_export()
        exp_ok = _pump_until(app, lambda: exp_dlg.exported_path is not None, timeout_s=15.0)
        assert exp_ok and out_goo.is_file() and out_goo.stat().st_size > 100
        exp_dlg.close()
        print(f"[OK] 6. Async slice ({stack.layer_count} layers), ProcessBar, LayerPreviewPanel, 2D edit write-back & .goo export ({out_goo.stat().st_size} B)")

        # 7. Save & Reload `.rproj` from MainWindow
        rproj_path = tmp / "smoke_project.rproj"
        win.save_project_file(rproj_path)
        assert rproj_path.is_file()
        assert win.project.dirty is False
        assert win.process_bar.stage_state("project") == "done"

        # Mutate & reload
        win.add_new_plate()
        assert len(win.project.plates) == 3
        reloaded = win.open_project_file(rproj_path)
        app.processEvents()
        assert len(reloaded.plates) == 2
        assert len(win.project.active_plate().nodes) == 1
        assert win.project.active_plate().nodes[0].name == "TestBox"
        assert win.scene_tree.tree.topLevelItemCount() == 1
        print("[OK] 7. MainWindow .rproj save/load roundtrip verified")

        # 8. Несохранённая работа: закрытие спрашивает, «Отмена» оставляет окно открытым
        answers = {"Отмена": False, "Не сохранять": True, "Сохранить": True}
        real_exec, real_clicked = QMessageBox.exec, QMessageBox.clickedButton
        for text, may_close in answers.items():
            win.project.mark_dirty(True)
            QMessageBox.exec = lambda _box: 0
            QMessageBox.clickedButton = lambda box, text=text: next(b for b in box.buttons() if b.text() == text)
            assert win._confirm_discard() is may_close, text
            assert win.project.dirty is (text != "Сохранить"), text
        QMessageBox.exec, QMessageBox.clickedButton = real_exec, real_clicked
        assert win._confirm_discard() is True
        print("[OK] 8. Unsaved work prompt verified")

        # 9. Вторая модель встаёт рядом с первой, а не внутрь неё
        win.add_mesh_to_active_plate(trimesh.creation.box((20.0, 20.0, 10.0)), "A")
        win.add_mesh_to_active_plate(trimesh.creation.box((20.0, 20.0, 10.0)), "B")
        assert not win.project.detect_collisions()
        print("[OK] 9. New model gets a free spot")

        # 10. Правка сцены после нарезки закрывает экспорт, отмена правки открывает снова
        import copy

        from slicer.engine.slice_state import refresh_exposures, slice_is_fresh

        for extra in list(win.project.active_plate().nodes)[1:]:
            win.delete_nodes([extra.node_id])
        node = win.project.active_plate().nodes[0]
        win.start_slice()
        t_end = time.time() + 60
        while win._slice_handle is not None and time.time() < t_end:
            app.processEvents()
            time.sleep(0.005)
        assert slice_is_fresh(win.project) and win.slice_panel._is_sliced
        moved = copy.deepcopy(node.transform)
        moved.pos_xyz = (moved.pos_xyz[0] + 5.0, moved.pos_xyz[1], moved.pos_xyz[2])
        win._on_viewport_gizmo_commit([node.node_id], {node.node_id: moved})
        assert not slice_is_fresh(win.project) and not win.slice_panel._is_sliced
        assert win.open_export_dialog() is None
        win.undo_action()
        assert slice_is_fresh(win.project) and win.slice_panel._is_sliced
        win.scene_tree._on_row_visibility_toggled(node.node_id, False)
        assert not win.slice_panel._is_sliced
        win.scene_tree._on_row_visibility_toggled(node.node_id, True)
        assert win.slice_panel._is_sliced

        # Выдержка: заново резать не нужно, но в слои обязана попасть новая
        st = copy.deepcopy(win.project.settings)
        st.exposure_s, st.bottom_exposure_s = 3.3, 31.0
        win.project.set_settings(st)
        assert slice_is_fresh(win.project)
        stack = win.project.get_slice_stack()
        assert refresh_exposures(stack, st)
        assert abs(stack.layers[-1].exposure_s - 3.3) < 1e-5 and abs(stack.layers[0].exposure_s - 31.0) < 1e-5
        st2 = copy.deepcopy(st)
        st2.layer_height_mm *= 2
        win.project.set_settings(st2)
        assert not slice_is_fresh(win.project)
        print("[OK] 10. Stale slice is never exported")

        # 11. Модель за краем стола: нарезка только после согласия; битый проект — сообщение, а не сбой
        far = copy.deepcopy(node.transform)
        far.pos_xyz = (win.project.printer.size_x_mm * 0.5, 0.0, far.pos_xyz[2])
        win._on_viewport_gizmo_commit([node.node_id], {node.node_id: far})
        real_q, real_w = QMessageBox.question, QMessageBox.warning
        shown: list[str] = []
        QMessageBox.question = staticmethod(lambda *a, **_k: shown.append(a[1]) or QMessageBox.StandardButton.No)
        QMessageBox.warning = staticmethod(lambda *a, **_k: shown.append(a[1]))
        try:
            assert win.start_slice() is None
            broken = Path(tmp_dir) / "broken.rproj"
            broken.write_bytes(b"not a zip")
            win.project.mark_dirty(False)
            win.load_paths([str(broken)])
        finally:
            QMessageBox.question, QMessageBox.warning = real_q, real_w
        assert shown == ["Модель не помещается", "Ошибка открытия проекта"], shown
        print("[OK] 11. Out-of-bounds and broken project are reported")

        # 12. Острова: точки в 3D стоят на своих местах, мелкие посчитаны отдельно от опасных
        from slicer.model.contracts import IslandHit

        win.undo_action()
        win.project.set_settings(copy.deepcopy(st))
        stack.islands = [
            IslandHit(layer_index=5, z_mm=0.5, centroid_xy_mm=(3.0, -4.0), area_mm2=1.0, pixel_count=90, id="big"),
            IslandHit(layer_index=5, z_mm=0.5, centroid_xy_mm=(9.0, 9.0), area_mm2=0.01, pixel_count=5, id="s", float_mm=0.1),
            IslandHit(layer_index=7, z_mm=0.7, centroid_xy_mm=(9.0, 9.0), area_mm2=0.01, pixel_count=5, id="t", float_mm=0.1),
        ]
        win._sync_clip_scrubber_from_stack(stack)
        win._apply_layer_to_3d_viewport(5)
        marks = win.viewport._markers["slice_islands"].points
        assert [tuple(round(float(c), 2) for c in m[:2]) for m in marks] == [(3.0, -4.0)], marks
        assert win.clip_scrubber.track._island_layers == {5}, win.clip_scrubber.track._island_layers
        est = win.project.estimate_plate()
        assert (est.island_count, est.island_danger) == (3, 1)
        win.slice_panel.set_sliced(True)
        win.slice_panel.update_estimate(est)
        assert win.slice_panel.kv_issues.value_label.text() == "1 / 0"
        assert "Ещё мелких: 2" in win.slice_panel.kv_issues.toolTip()
        print("[OK] 12. Island marks and dangerous count")

        # 13. Список недавних файлов переживает перезапуск, испорченный файл списка не мешает
        from slicer.ui.shell.app_state import AppState

        state_file = tmp / "window.json"
        st_a = AppState(state_file)
        for i in range(12):
            st_a.add_recent(tmp / f"m{i}.stl")
        st_a.add_recent(tmp / "M5.STL")  # тот же файл: Windows не различает регистр
        kept = AppState(state_file).recent()
        assert len(kept) == 10 and Path(kept[0]).name == "M5.STL" and Path(kept[1]).name == "m11.stl", kept
        assert sum(Path(p).name.lower() == "m5.stl" for p in kept) == 1
        state_file.write_text("{oops", encoding="utf-8")
        assert AppState(state_file).recent() == []
        print("[OK] 13. Recent files list")

        # 14. Готовый .pwmb открывается на отдельном столе; экспортировать его обратно нельзя
        from slicer.exporters.contracts import ExportRequest
        from slicer.exporters.pwmb import PwmbExporter

        job = PwmbExporter().export(
            ExportRequest(
                slice_stack=stack, printer=win.project.printer, resin=win.project.resin,
                settings=win.project.settings, output_path=tmp / "готовый.pwmb",
            )
        )
        n_plates = len(win.project.plates)
        win.load_paths([str(job)])
        assert _pump_until(app, lambda: win._slice_handle is None, timeout_s=20.0)
        opened = win.project.get_slice_stack()
        assert len(win.project.plates) == n_plates + 1 and win.project.active_plate().name == "готовый"
        assert opened is not None and opened.layer_count == stack.layer_count and opened.loaded_from == str(job)
        assert win._workspace_mode == "slice" and win.slice_panel._is_sliced
        assert win.layer_preview.scrubber.layer_count() == stack.layer_count
        assert "готовый.pwmb" in win.slice_panel.summary_label.toolTip()
        assert max(map(len, win.slice_panel.summary_label.text().split("\n"))) <= 34  # в узкой панели не обрезается
        assert win.slice_panel.kv_issues.value_label.text().endswith("/ —")  # присоски в готовом файле не проверяли
        assert win.slice_panel.kv_layers.value_label.text() == str(stack.layer_count)
        assert win.open_export_dialog() is None
        win._fill_recent_menu()
        assert [a.text() for a in win._recent_menu.actions()][0].endswith("готовый.pwmb")
        # Модель на этом столе в файл не входит: ей нужна своя нарезка
        win.add_mesh_to_active_plate(trimesh.creation.box((10.0, 10.0, 6.0)), "C")
        assert not win.slice_panel._is_sliced and "готовый" not in win.slice_panel.summary_label.text()
        real_w = QMessageBox.warning
        QMessageBox.warning = staticmethod(lambda *a, **_k: shown.append(a[1]))
        (tmp / "мусор.pwmb").write_bytes(b"not a slice")
        win.load_paths([str(tmp / "мусор.pwmb")])
        assert _pump_until(app, lambda: win._slice_handle is None, timeout_s=20.0)
        QMessageBox.warning = real_w
        assert shown[-1] == "Файл не открылся", shown
        print("[OK] 14. Ready slice file opens for viewing")

        # 15. STL всего стола вместе с опорами и снимок вида
        from PySide6.QtGui import QImage
        from PySide6.QtWidgets import QFileDialog

        from slicer.engine.support_builder import add_manual_support

        nd = win.project.active_plate().nodes[0]
        up = copy.deepcopy(nd.transform)
        up.lift_mm = 8.0
        nd.set_transform(up)
        placed = nd.placed_mesh()
        nd.supports = add_manual_support(
            placed.vertices, placed.faces, (*placed.bounds.mean(axis=0)[:2], 8.0), (0, 0, -1), win.project.support_profile, nd.supports
        )
        real_save = QFileDialog.getSaveFileName
        QFileDialog.getSaveFileName = staticmethod(lambda *_a, **_k: (str(tmp / "стол.stl"), ""))
        low = {}
        for with_supports in (False, True):
            win.export_plate_stl(with_supports)
            low[with_supports] = float(trimesh.load(tmp / "стол.stl").bounds[0][2])
        assert abs(low[False] - 8.0) < 0.01 and abs(low[True]) < 0.01, low
        QFileDialog.getSaveFileName = staticmethod(lambda *_a, **_k: (str(tmp / "вид.png"), ""))
        win.save_screenshot()  # без видеокарты снимать нечего: сообщение, а не пустая картинка
        assert not (tmp / "вид.png").exists()
        view = QImage(64, 48, QImage.Format.Format_RGB32)
        view.fill(0xFF336699)
        win.viewport.grabFramebuffer = lambda: view
        win.save_screenshot()
        shot = QImage(str(tmp / "вид.png"))
        assert (shot.width(), shot.height(), shot.pixel(5, 5)) == (64, 48, 0xFF336699)
        # Перестройка при записи Quad OBJ заливает тонкую полость, но не ту, что пользователь сделал нарочно
        inner = trimesh.creation.box((18.4, 18.4, 18.4))
        inner.invert()
        box = win.add_mesh_to_active_plate(trimesh.util.concatenate([trimesh.creation.box((20.0, 20.0, 20.0)), inner]), "Коробка")
        QFileDialog.getSaveFileName = staticmethod(lambda *_a, **_k: (str(tmp / "коробка.obj"), ""))
        for own in (False, True):
            box.own_cavity = own
            win.export_selected_meshes([box.node_id], "quad_obj")
            shells = trimesh.load(tmp / "коробка.obj", process=False).split(only_watertight=False, repair=False)
            assert any(s.volume < 0 for s in shells) == own, (own, [s.volume for s in shells])
        print("[OK] 15. Plate STL with supports, Quad OBJ and view snapshot")

        # 16. «Экспорт Quad OBJ»: четырёхугольники, каждая модель — свой объект, окно живо, отмена ничего не портит
        from PySide6.QtCore import QTimer

        out = tmp / "четырёхугольники.obj"
        QFileDialog.getSaveFileName = staticmethod(lambda *_a, **_k: (str(out), ""))

        def objects() -> dict[str, list[int]]:  # имя объекта → сколько углов у каждой его грани
            found: dict[str, list[int]] = {}
            corners: list[int] = []
            for line in out.read_text(encoding="utf-8").splitlines():
                if line.startswith("o "):
                    corners = found.setdefault(line[2:], [])
                elif line.startswith("f "):
                    corners.append(len(line.split()) - 1)
            return found

        ball = win.add_mesh_to_active_plate(trimesh.creation.icosphere(4, 9.0), "Шар (масштаб 0.5).stl")
        cube = win.add_mesh_to_active_plate(trimesh.creation.box((7.0, 8.0, 9.0)), "Кубик")
        before = ball.source_mesh
        ticks = []
        clock = QTimer()
        clock.timeout.connect(lambda: ticks.append(1))
        clock.start(20)
        win.export_selected_meshes([ball.node_id, cube.node_id], "quad_obj")
        clock.stop()
        made = objects()
        assert list(made) == ["Шар (масштаб 0.5)", "Кубик"], list(made)
        assert made["Шар (масштаб 0.5)"].count(4) > 0.9 * len(made["Шар (масштаб 0.5)"]) and made["Кубик"] == [4] * 6, made
        assert len(ticks) > 3, "пока файл готовился, окно стояло"
        assert ball.source_mesh is before, "экспорт не должен менять модель на столе"
        want = trimesh.util.concatenate([ball.placed_mesh(), cube.placed_mesh()])
        got = trimesh.load(out, process=False, force="mesh")
        assert np.abs(got.bounds - want.bounds).max() < 0.03 and abs(got.volume / want.volume - 1.0) < 0.01

        # Уже перестроенная модель пишется как есть, без второй перестройки
        ball.source_mesh = win.engine.quad_remesh(before)[0]
        real_remesh, win.engine.quad_remesh = win.engine.quad_remesh, None
        win.export_selected_meshes([ball.node_id], "quad_obj")
        win.engine.quad_remesh = real_remesh
        assert sorted(objects()["Шар (масштаб 0.5)"]) == sorted(made["Шар (масштаб 0.5)"])
        ball.source_mesh = before

        # Полость и отверстия, заданные модификатором, бывают только в слоях: об этом надо сказать
        said = []
        real_toast, win.show_toast = win.show_toast, lambda text, tone="info", **_k: said.append((text, tone))
        win.export_selected_meshes([cube.node_id], "quad_obj")
        cube.modifier_stack = [ModifierSpec(id="h", kind=ModifierKind.HOLLOW, params={"wall_mm": 1.0})]
        win.export_selected_meshes([cube.node_id], "quad_obj")
        cube.modifier_stack = []
        win.show_toast = real_toast
        assert ["не попали" in text for text, _tone in said] == [False, True] and said[1][1] == "warn", said

        out.write_text("прежний файл", encoding="utf-8")
        files = sorted(tmp.iterdir())
        QTimer.singleShot(150, lambda: QApplication.activeModalWidget().cancel_btn.click())
        win.export_selected_meshes([ball.node_id], "quad_obj")
        assert out.read_text(encoding="utf-8") == "прежний файл" and sorted(tmp.iterdir()) == files, "отмена испортила файл"
        QFileDialog.getSaveFileName = real_save
        print("[OK] 16. Quad OBJ writes quads, keeps the window alive and can be cancelled")

        win.project.mark_dirty(False)
        win.close()
        app.processEvents()

    print("\nALL SHELL SMOKE TESTS PASSED")


if __name__ == "__main__":
    run_tests()
