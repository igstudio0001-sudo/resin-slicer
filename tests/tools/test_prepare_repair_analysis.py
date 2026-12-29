"""Headless Qt test suite for Prepare, Repair, and Analysis interactive tools."""
from __future__ import annotations

import gc
import os
import sys
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import copy
from dataclasses import replace
from unittest import mock

import numpy as np
import trimesh
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton
from scipy.spatial import cKDTree

from slicer.engine.contracts import JobLane, SliceOpts
from slicer.engine.dispatcher import EngineDispatcher
from slicer.engine.jobs import JobManager
from slicer.model.contracts import (
    EncodedLayer,
    IslandHit,
    ModifierKind,
    ModifierSpec,
    Transform,
)
from slicer.model.project_io import load_project, save_project
from slicer.model.scene import Project
from slicer.model.slice_data import SliceStack, decode_encoded_layer
from slicer.model.undo import (
    AddNodeCommand,
    CommandStack,
    CompositeCommand,
    RemoveNodeCommand,
    RenameNodeCommand,
    TransformCommand,
)
from slicer.ui.tools.analysis import (
    ANALYSIS_TOOLS,
    CollisionTool,
    IslandsTool,
    OverhangsTool,
    SuctionTool,
)
from slicer.ui.tools.prepare import (
    PREPARE_TOOLS,
    AutoOrientTool,
    BooleanTool,
    CopyArrangeTool,
    CutConnectorsTool,
    DrainHolesTool,
    HollowInfillTool,
    LayFlatTool,
    MeasureTool,
    TextTagTool,
)
from slicer.ui.tools.prepare._helpers import ReplaceMeshCommand
from slicer.ui.tools.repair import REPAIR_TOOLS, RepairTool
from slicer.ui.tools.supports import SupportsMirrorTool
from slicer.ui.tools.tool_base import ToolContext, ToolHost
from slicer.ui.viewport.interface import (
    CameraPreset,
    GizmoMode,
    PickKind,
    PickResult,
    ViewMode,
    ViewportSignals,
)


class MockViewport:
    """Headless mock implementing `ViewportController` + GPUViewport helper hooks."""

    def __init__(self) -> None:
        self._signals = ViewportSignals()
        self.view_mode: ViewMode = ViewMode.SOLID
        self.clip_z: float | None = None
        self.overhang_angle: float = 45.0
        self.overhang_overlays: dict[str, Any] = {}
        self.markers: dict[str, list[tuple[float, float, float]]] = {}
        self.marker_colors: dict[str, tuple[float, float, float, float]] = {}
        self.ghosts: dict[str, Any] = {}
        self.rings: dict[str, tuple[list, list]] = {}
        self.colliding_nodes: set[str] = set()
        self.measure_callout: tuple[Any, Any, str] | None = None
        self.fit_calls: list[list[str] | None] = []
        self.sync_count: int = 0

    @property
    def signals(self) -> ViewportSignals:
        return self._signals

    def widget(self) -> Any:
        return None

    def set_bed(self, size_xyz: tuple[float, float, float], grid_step_mm: float = 10.0) -> None:
        self._bed = size_xyz

    def sync_plate(self, plate: Any) -> None:
        self.sync_count += 1

    def set_view_mode(self, mode: ViewMode) -> None:
        self.view_mode = mode

    def set_model_opacity(self, opacity: float) -> None:
        pass

    def set_supports_visible(self, visible: bool) -> None:
        pass

    def set_ortho(self, ortho: bool) -> None:
        pass

    def set_camera_preset(self, preset: CameraPreset) -> None:
        pass

    def fit_view(self, node_ids: list[str] | None = None) -> None:
        self.fit_calls.append(node_ids)

    def set_gizmo_mode(self, mode: GizmoMode) -> None:
        pass

    def set_clip_z(self, z_mm: float | None) -> None:
        self.clip_z = z_mm

    def set_slice_overlay(self, z_mm, mask_u8=None, crop=None, pixel_mm=None) -> None:
        pass

    def set_overhang_overlay(self, node_id: str, face_mask: Any) -> None:
        self.overhang_overlays[node_id] = face_mask

    def set_overhang_angle(self, angle_deg: float) -> None:
        self.overhang_angle = float(angle_deg)

    def set_markers(
        self,
        group: str,
        points_xyz: list[tuple[float, float, float]],
        color_rgba: tuple[float, float, float, float] = (1.0, 0.18, 0.39, 1.0),
        size_px: float = 8.0,
    ) -> None:
        self.markers[group] = list(points_xyz)
        self.marker_colors[group] = color_rgba

    def set_ghost_mesh(self, key: str, verts, faces, color_rgba=(0.13, 0.78, 0.91, 0.35)) -> None:
        self.ghosts[key] = (verts, faces)

    def set_rings(self, key: str, centers_xyz, radii_mm, color_rgba=(0.96, 0.62, 0.04, 0.9)) -> None:
        self.rings[key] = (list(centers_xyz), list(radii_mm))

    def set_marquee(self, rect_xywh) -> None:
        pass

    def pick_surface(self, screen_x: float, screen_y: float) -> PickResult:
        return PickResult()

    def request_render(self) -> None:
        pass

    def set_colliding_nodes(self, node_ids: set[str] | list[str]) -> None:
        self.colliding_nodes = set(node_ids)

    def set_measure_callout(self, p1, p2=None, label: str = "") -> None:
        self.measure_callout = None if p1 is None else (p1, p2, label)


class TestPrepareRepairAnalysisTools(unittest.TestCase):
    """End-to-end headless Qt tests for all 14 Prepare/Repair/Analysis tools."""

    qapp: QApplication

    @classmethod
    def setUpClass(cls) -> None:
        app = QApplication.instance()
        if app is None:
            app = QApplication([])
        cls.qapp = app

    def _wait_job(self, handle, timeout_s: float = 60.0) -> None:
        self.assertIsNotNone(handle)
        deadline = time.monotonic() + timeout_s
        # Не is_done: на занятом компьютере она бывает готова заметно раньше, чем результат отправлен окну
        while not handle.wait(0.01) and time.monotonic() < deadline:
            self.qapp.processEvents()
        for _ in range(12):
            self.qapp.processEvents()
            time.sleep(0.005)
        self.assertTrue(handle.wait(0.0), f"Job {handle.label!r} timed out")

    def _make_ctx(self, add_box: bool = True) -> tuple[ToolContext, MockViewport, list[str]]:
        project = Project(name="TestProject")
        if add_box:
            box = trimesh.creation.box((16.0, 16.0, 16.0))
            node = project.active_plate().add_mesh(box, name="Cube")
            project.active_plate().select([node.node_id], replace=True)
        vp = MockViewport()
        engine = EngineDispatcher(force_python=True)
        jm = JobManager()
        undo = CommandStack()
        statuses: list[str] = []
        ctx = ToolContext(
            project=project,
            viewport=vp,
            engine=engine,
            job_manager=jm,
            undo_stack=undo,
            status_cb=lambda msg, _ms=0: statuses.append(msg),
        )
        return ctx, vp, statuses

    def test_01_exports_and_tool_host_registration(self) -> None:
        self.assertEqual(
            set(PREPARE_TOOLS.keys()),
            {
                "copy_arrange",
                "auto_orient",
                "hollow_infill",
                "drain_holes",
                "cut_connectors",
                "boolean",
                "text_tag",
                "lay_flat",
                "measure",
            },
        )
        self.assertEqual(set(REPAIR_TOOLS.keys()), {"repair"})
        self.assertEqual(set(ANALYSIS_TOOLS.keys()), {"overhangs", "suction", "collision", "islands"})

        ctx, vp, _ = self._make_ctx()
        host = ToolHost()
        host.connect_viewport(vp)

        all_tools = {**PREPARE_TOOLS, **REPAIR_TOOLS, **ANALYSIS_TOOLS}
        for tid, cls in all_tools.items():
            inst = cls(ctx)
            self.assertEqual(inst.tool_id, tid)
            host.register_tool(inst)
            host.activate_tool(tid)
            self.assertIs(host.current_tool(), inst)
            self.assertTrue(inst.is_active)
            host.deactivate_current()
            self.assertFalse(inst.is_active)

        ctx.job_manager.wait_for_done(5000)

    def test_02_copy_arrange_and_overflow(self) -> None:
        ctx, vp, _ = self._make_ctx(add_box=False)
        plate = ctx.project.active_plate()
        big_box = trimesh.creation.box((80.0, 60.0, 10.0))
        n0 = plate.add_mesh(big_box, name="BigPart")
        plate.select([n0.node_id], replace=True)

        tool = CopyArrangeTool(ctx)
        tool.activate()
        tool.copies_spin.setValue(3)
        tool.spacing_spin.set_value(5.0)
        tool.allow_rot_cb.setChecked(True)
        tool.overflow_cb.setChecked(True)
        tool.auto_arrange_after_copy_cb.setChecked(True)

        created = tool.copy_selected()
        self.assertEqual(len(created), 3)
        self.assertGreaterEqual(len(ctx.project.plates), 2, "Overflow copies should spawn at least one new plate")
        self.assertGreaterEqual(vp.sync_count, 1)
        tool.deactivate()

    def test_03_auto_orient_async_and_undo(self) -> None:
        ctx, _vp, _ = self._make_ctx()
        plate = ctx.project.active_plate()
        node = plate.nodes[0]
        before_rot = node.transform.rot_deg_xyz

        tool = AutoOrientTool(ctx)
        tool.activate()
        tool.candidates_spin.setValue(18)
        handle = tool.start_compute()
        self._wait_job(handle)

        self.assertGreaterEqual(tool.results_list.count(), 1)
        self.assertTrue(tool.btn_apply.isEnabled())
        tool.apply()
        self.assertTrue(ctx.undo_stack.can_undo)

        ctx.undo_stack.undo()
        self.assertEqual(node.transform.rot_deg_xyz, before_rot)
        tool.deactivate()

    def _orient(self, mesh: trimesh.Trimesh, pos=(0.0, 0.0, 0.0), lift: float = 0.0, others=()):
        """Подобрать ориентацию модели, которая стоит в `pos`; `others` — соседи: (размер, место)."""
        ctx, _vp, _ = self._make_ctx(add_box=False)
        plate = ctx.project.active_plate()
        for size, place in others:
            plate.add_mesh(trimesh.creation.box(size), name="сосед").set_transform(Transform(pos_xyz=(*place, 0.0)))
        node = plate.add_mesh(mesh, name="деталь")
        node.set_transform(Transform(pos_xyz=pos, lift_mm=lift))
        plate.select([node.node_id], replace=True)
        tool = AutoOrientTool(ctx)
        tool.activate()
        tool.candidates_spin.setValue(12)
        self._wait_job(tool.start_compute())
        return ctx, node, tool

    def _each_variant(self, tool: AutoOrientTool):
        for row in range(tool.results_list.count()):
            tool.results_list.setCurrentRow(row)
            yield row

    def test_03_auto_orient_only_what_fits(self) -> None:
        """Предлагаются только положения, которые влезают на стол вместе с подъёмом."""
        # Плашмя плита не влезает никак (170 x 130 на столе 198 x 124), стоя — влезает
        ctx, node, tool = self._orient(trimesh.creation.box((170.0, 130.0, 5.0)))
        printer = ctx.project.printer
        self.assertGreater(tool.results_list.count(), 0)
        for row in self._each_variant(tool):
            self.assertTrue(node.fits_on_bed(printer, tol=0.02), tool.results_list.item(row).text())

        # Лучше всего бруску лежать, но лёжа он длиннее стола даже наискосок
        ctx, node, tool = self._orient(trimesh.creation.box((20.0, 20.0, 240.0)))
        self.assertGreater(node.extents_xyz()[2], 21.0)
        self.assertTrue(node.fits_on_bed(printer, tol=0.02))
        self.assertIn("не для этого стола", tool.info_label.text())

        # Длинный брусок лёжа влезает, только если повернуть его наискосок
        ctx, node, tool = self._orient(trimesh.creation.box((205.0, 8.0, 8.0)))
        self.assertLess(node.extents_xyz()[2], 9.0)
        self.assertTrue(node.fits_on_bed(printer, tol=0.02))

        # Высокий стержень с подъёмом выше стола: стоя он не предлагается
        ctx, node, tool = self._orient(trimesh.creation.box((8.0, 8.0, 242.0)), lift=5.0)
        for _row in self._each_variant(tool):
            self.assertTrue(node.fits_on_bed(printer, tol=0.02))

        # Не влезает никак: модель остаётся как стояла, и об этом написано
        ctx, node, tool = self._orient(trimesh.creation.box((260.0, 260.0, 260.0)))
        self.assertEqual((tool.results_list.count(), node.transform), (0, Transform()))
        self.assertIn("не влезает на стол", tool.info_label.text())
        self.assertFalse(tool.btn_apply.isEnabled())

    def test_03_auto_orient_keeps_place(self) -> None:
        """Повёрнутая модель не выезжает за край и не залезает на соседа; отмена возвращает и место."""
        tower = trimesh.creation.box((20.0, 20.0, 100.0))  # лучше всего ей лежать
        ctx, node, tool = self._orient(tower, pos=(85.0, 45.0, 0.0))
        before = Transform(pos_xyz=(85.0, 45.0, 0.0))
        status: list[str] = []  # подпись под списком не видна без прокрутки, строка состояния видна всегда
        ctx.status_cb = lambda msg, _ms=0: status.append(msg)
        for _row in self._each_variant(tool):
            self.assertTrue(node.fits_on_bed(ctx.project.printer, tol=0.02))
        tool.results_list.setCurrentRow(0)
        self.assertEqual(status[-1:], [tool.info_label.text()])
        self.assertLess(node.extents_xyz()[2], 21.0)
        moved = np.subtract(node.transform.pos_xyz, before.pos_xyz)
        self.assertLess(np.hypot(*moved[:2]), 40.0)  # ровно настолько, чтобы не торчать
        self.assertIn("сдвинута", tool.info_label.text())
        shown = copy.deepcopy(node.transform)
        tool.revert_preview()
        self.assertEqual(node.transform, before)
        tool.apply()
        self.assertEqual(node.transform, shown)
        ctx.undo_stack.undo()
        self.assertEqual(node.transform, before)

        ctx, node, tool = self._orient(tower, others=[((30.0, 30.0, 30.0), (30.0, 0.0)), ((30.0, 30.0, 30.0), (0.0, 30.0))])
        lo, hi = node.bbox()
        for other in ctx.project.active_plate().nodes[:2]:
            a, b = other.bbox()
            self.assertTrue(((hi <= a) | (lo >= b))[:2].any(), "модель легла на соседа")

        # Места достаточно: без нужды модель не двигается
        ctx, node, tool = self._orient(tower)
        self.assertEqual(node.transform.pos_xyz, (0.0, 0.0, 0.0))
        self.assertNotIn("сдвинута", tool.info_label.text())

        # Пока шёл подбор, модель подвинули — она остаётся на новом месте; растянули — подбор уже не для неё
        tool.revert_preview()
        handle = tool.start_compute()
        node.set_transform(Transform(pos_xyz=(-20.0, 10.0, 0.0)))
        self._wait_job(handle)
        self.assertEqual(node.transform.pos_xyz, (-20.0, 10.0, 0.0))
        self.assertLess(node.extents_xyz()[2], 21.0)
        tool.revert_preview()
        handle = tool.start_compute()
        stretched = Transform(scale_pct_xyz=(150.0, 100.0, 100.0))
        node.set_transform(stretched)
        ctx.status_cb = lambda msg, _ms=0: status.append(msg)
        self._wait_job(handle)
        self.assertEqual((node.transform, tool.results_list.count()), (stretched, 0))
        self.assertIn("ещё раз", tool.info_label.text())
        self.assertEqual(status[-1], tool.info_label.text())

    # --- Полость и отверстия вместе с моделью ---------------------------------

    def _resin_at(self, ctx: ToolContext, z_mm: float):
        """Нарезать стол на высоте z; вернуть проверку «есть ли смола в точке (x, y)»."""
        from slicer.ui.shell.main_window import _build_slice_inputs_for_plate

        inputs = _build_slice_inputs_for_plate(ctx.project.active_plate(), ctx.engine, ctx.project.support_profile)
        res = ctx.engine.slice_plate(inputs, np.array([z_mm]), (480, 480), (0.25, 0.25), SliceOpts())
        img = decode_encoded_layer(res.layers[0], (480, 480))
        return lambda x, y: bool(img[int(240 - y / 0.25), int(240 + x / 0.25)] > 127)

    @staticmethod
    def _hollow(wall_mm: float = 2.0, mode: str = "inner", keep_main: bool = False) -> ModifierSpec:
        return ModifierSpec(
            id="hollow", kind=ModifierKind.HOLLOW,
            params={"wall_mm": wall_mm, "mode": mode, "voxel_mm": 0.5, "keep_main_cavity": keep_main},
        )

    def _drill(self, ctx: ToolContext, node, pos, normal, diameter: float = 4.0, depth: float = 5.0) -> DrainHolesTool:
        tool = DrainHolesTool(ctx)
        tool.activate()
        tool.diameter_spin.set_value(diameter)
        tool.depth_spin.set_value(depth)
        tool.on_pick(PickResult(hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=pos, normal_xyz=normal))
        return tool

    def test_13_drain_hole_moves_with_the_model(self) -> None:
        """Отверстие просверлили, потом модель сдвинули и повернули: сливается по-прежнему через него."""
        ctx, vp, _ = self._make_ctx()
        node = ctx.project.active_plate().nodes[0]
        node.modifier_stack = [self._hollow()]
        tool = self._drill(ctx, node, (8.0, 0.0, 8.0), (1.0, 0.0, 0.0))
        resin = self._resin_at(ctx, 8.0)
        self.assertEqual([resin(7, 0), resin(-7, 0), resin(0, 7), resin(0, 0)], [False, True, True, False])

        moved = Transform(pos_xyz=(20.0, 10.0, 0.0), rot_deg_xyz=(0.0, 0.0, 90.0))
        before = copy.deepcopy(node.modifier_stack[1].params)
        plate_id = ctx.project.active_plate_id
        ctx.undo_stack.push(TransformCommand(ctx.project, plate_id, {node.node_id: node.transform}, {node.node_id: moved}))
        resin = self._resin_at(ctx, 8.0)
        self.assertEqual(
            [resin(20, 17), resin(20, 3), resin(27, 10), resin(13, 10), resin(20, 10)], [False, True, True, True, False]
        )
        self.assertTrue(np.allclose(vp.rings["drain_holes"][0][0], (20.0, 18.0, 8.0)), "Кольцо осталось на старом месте")
        ctx.undo_stack.undo()
        self.assertEqual(node.modifier_stack[1].params, before)
        tool.deactivate()

        # Копия рядом тоже с отверстием
        twin = node.clone(offset_xy=(0.0, 30.0))
        ctx.project.active_plate().add_node(twin)
        resin = self._resin_at(ctx, 8.0)
        self.assertEqual([resin(7, 0), resin(7, 30), resin(-7, 30)], [False, False, True])

    def test_14_hole_still_goes_through_after_scaling(self) -> None:
        """Стенка сетки растёт вместе с моделью — отверстие должно пройти её насквозь, диаметр остаётся прежним."""
        ctx, _vp, _ = self._make_ctx(add_box=False)
        room = trimesh.creation.box((8.0, 8.0, 8.0))
        room.invert()
        box = trimesh.util.concatenate([trimesh.creation.box((16.0, 16.0, 16.0)), room])
        node = ctx.project.active_plate().add_mesh(box, name="Стенка 4 мм")
        self._drill(ctx, node, (8.0, 0.0, 8.0), (1.0, 0.0, 0.0), depth=5.0).deactivate()
        tf = copy.deepcopy(node.transform)
        tf.scale_pct_xyz = (200.0, 200.0, 200.0)
        node.set_transform(tf)
        resin = self._resin_at(ctx, 16.0)
        self.assertEqual([resin(15, 0), resin(9, 0), resin(15, 3), resin(-12, 0)], [False, False, True, True])
        tf = copy.deepcopy(tf)
        tf.scale_pct_xyz = (100.0, 100.0, 100.0)
        node.set_transform(tf)
        resin = self._resin_at(ctx, 8.0)
        self.assertEqual([resin(5, 0), resin(-5, 0)], [False, True])

    def test_15_open_bottom_and_main_cavity_are_sliced(self) -> None:
        """«Сквозь дно» и «только главная полость» действуют и без запекания — при обычной нарезке."""
        ctx, _vp, _ = self._make_ctx()
        node = ctx.project.active_plate().nodes[0]
        for mode, floor in (("inner", True), ("bottom_through", False)):
            node.modifier_stack = [self._hollow(mode=mode)]
            self.assertEqual(self._resin_at(ctx, 0.5)(0, 0), floor, mode)
            self.assertFalse(self._resin_at(ctx, 8.0)(0, 0), mode)

        ctx, _vp, _ = self._make_ctx(add_box=False)
        small = trimesh.creation.box((9.0, 9.0, 9.0))
        small.apply_translation((14.0, 0.0, -3.5))
        neck = trimesh.creation.box((4.0, 3.0, 3.0))
        neck.apply_translation((9.0, 0.0, -3.5))
        body = trimesh.boolean.union([trimesh.creation.box((16.0, 16.0, 16.0)), small, neck])
        node = ctx.project.active_plate().add_mesh(body, name="Две полости")
        x0 = float(node.bbox()[0][0]) + 8.0  # середина большого куба
        for keep, resin_in_small in ((False, False), (True, True)):
            node.modifier_stack = [self._hollow(keep_main=keep)]
            resin = self._resin_at(ctx, 4.5)
            self.assertEqual((resin(x0, 0), resin(x0 + 14.0, 0)), (False, resin_in_small), keep)

    def test_16_result_follows_model_moved_meanwhile(self) -> None:
        """Полость запекалась в фоне, а модель тем временем сдвинули: готовая не прыгает обратно."""
        ctx, _vp, statuses = self._make_ctx()
        node = ctx.project.active_plate().nodes[0]
        self._drill(ctx, node, (8.0, 0.0, 8.0), (1.0, 0.0, 0.0)).deactivate()
        tool = HollowInfillTool(ctx)
        tool.activate()
        tool.voxel_spin.setValue(0.8)
        faces = len(node.source_mesh.faces)
        handle = tool.start_bake_mesh()
        node.set_transform(Transform(pos_xyz=(20.0, 10.0, 0.0), rot_deg_xyz=(0.0, 0.0, 90.0)))
        self._wait_job(handle)
        self.assertGreater(len(node.source_mesh.faces), faces)
        lo, hi = node.bbox()
        self.assertTrue(np.allclose((lo + hi) / 2, (20.0, 10.0, 8.0), atol=0.6), (lo, hi))
        resin = self._resin_at(ctx, 8.0)
        self.assertEqual([resin(20, 17), resin(20, 3), resin(20, 10)], [False, True, False])

        # Растянули — готовая полость уже не подходит по толщине стенки
        ctx.undo_stack.undo()
        tool.sync_from_selection()
        handle = tool.start_bake_mesh()
        node.set_transform(Transform(scale_pct_xyz=(150.0, 150.0, 150.0)))
        self._wait_job(handle)
        self.assertEqual(len(node.source_mesh.faces), faces)
        self.assertIn("ещё раз", statuses[-1])
        tool.deactivate()

    def test_17_cut_keeps_cavity_and_holes(self) -> None:
        """Разрез пустотелой модели: обе части остаются пустотелыми, каждой достаётся своё отверстие."""
        ctx, _vp, _ = self._make_ctx()
        plate = ctx.project.active_plate()
        node = plate.nodes[0]
        node.modifier_stack = [self._hollow(1.5)]
        self._drill(ctx, node, (8.0, 0.0, 3.0), (1.0, 0.0, 0.0), 2.0).deactivate()
        self._drill(ctx, node, (0.0, 8.0, 13.0), (0.0, 1.0, 0.0), 2.0).deactivate()
        tool = CutConnectorsTool(ctx)
        tool.activate()
        tool.axis_seg.set_current_key("z")
        tool.conn_seg.set_current_key("none")
        self._wait_job(tool.start_cut())
        self.assertEqual(len(plate.nodes), 2)
        low, high = sorted(plate.nodes, key=lambda n: n.bbox()[0][2])
        for part, place in ((low, (8.0, 0.0, 3.0)), (high, (0.0, 8.0, 14.0))):  # части раздвинуты на 1 мм
            self.assertTrue(part.has_modifier(ModifierKind.HOLLOW))
            holes = part.active_modifiers(ModifierKind.HOLE)
            self.assertEqual(len(holes), 1)
            self.assertTrue(np.allclose(holes[0].params["pos_xyz"], place), holes[0].params)
        tool.deactivate()

    def test_18_boolean_asks_before_losing_cavity(self) -> None:
        ctx, _vp, _ = self._make_ctx()
        plate = ctx.project.active_plate()
        node = plate.nodes[0]
        node.modifier_stack = [self._hollow()]
        other = plate.add_mesh(trimesh.creation.box((6.0, 6.0, 30.0)), name="Штырь")
        plate.select([node.node_id, other.node_id], replace=True)
        tool = BooleanTool(ctx)
        tool.activate()
        yes, no = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No
        with mock.patch.object(QMessageBox, "question", return_value=no) as asked:
            self.assertIsNone(tool.start_boolean())
            self.assertIn("Cube", asked.call_args[0][2])
            self.assertEqual(len(plate.nodes), 2)
            asked.return_value = yes
            self._wait_job(tool.start_boolean())
        self.assertEqual(len(plate.nodes), 1)
        tool.deactivate()

    @staticmethod
    def _hollow_box(wall: float) -> trimesh.Trimesh:
        inner = trimesh.creation.box((20.0 - 2.0 * wall,) * 3)
        inner.invert()
        return trimesh.util.concatenate([trimesh.creation.box((20.0, 20.0, 20.0)), inner])

    @staticmethod
    def _is_hollow(node) -> bool:
        return any(p.volume < 0 for p in node.source_mesh.split(only_watertight=False, repair=False))

    def _settle(self, ctx: ToolContext) -> None:
        """Дождаться всех фоновых задач и того, что они показали."""
        self.assertTrue(ctx.job_manager.wait_for_done(20000))
        for _ in range(5):
            self.qapp.processEvents()

    def test_19_wall_is_measured_on_the_bed(self) -> None:
        """«Ремонт» меряет стенку и допуск с учётом масштаба и заранее говорит о тонкой полости."""
        ctx, _vp, _ = self._make_ctx(add_box=False)
        plate = ctx.project.active_plate()
        tool = RepairTool(ctx)
        for scale, stays in ((100.0, False), (200.0, True)):
            for start in (tool.start_auto_repair, tool.start_quad_remesh):
                plate.remove_nodes([n.node_id for n in list(plate.nodes)])
                node = plate.add_mesh(self._hollow_box(0.8), name="Коробка")
                node.set_transform(Transform(scale_pct_xyz=(scale,) * 3))
                plate.select([node.node_id], replace=True)
                tool.activate()
                self.assertFalse(tool.last_health["needs_repair"])
                self._settle(ctx)
                said = tool.info_label.text()
                self.assertEqual("тоньше 1 мм" in said, not stays, said)
                self.assertEqual(tool.row_shells.value_label.text(), "2" if stays else "2, тонких полостей: 1")
                self._wait_job(start())
                self.assertEqual(self._is_hollow(node), stays, (scale, start))
                self._settle(ctx)
                self.assertNotIn("«Авторемонт»", tool.info_label.text())
                self.assertEqual(tool.row_shells.value_label.text(), "2")
        tool.deactivate()

    def test_20_own_thin_cavity_is_kept(self) -> None:
        """Тонкую стенку выбрали сами в «Полости»: ремонт её не заливает — ни сразу, ни у копий, ни после сохранения."""
        ctx, _vp, _ = self._make_ctx()
        plate = ctx.project.active_plate()
        node = plate.nodes[0]
        tool = HollowInfillTool(ctx)
        tool.activate()
        tool.wall_spin.set_value(0.6)
        tool.voxel_spin.setValue(0.4)
        self._wait_job(tool.start_bake_mesh())
        self.assertTrue(node.own_cavity and self._is_hollow(node))
        ctx.undo_stack.undo()
        self.assertFalse(node.own_cavity)
        ctx.undo_stack.redo()
        repair = RepairTool(ctx)
        repair.activate()
        self._settle(ctx)
        self.assertNotIn("«Авторемонт»", repair.info_label.text())
        self._wait_job(repair.start_auto_repair())
        self.assertTrue(node.own_cavity and self._is_hollow(node))

        plate.remove_nodes([node.node_id])
        node = plate.add_mesh(self._hollow_box(0.8), name="Коробка")
        node.own_cavity = True
        plate.select([node.node_id], replace=True)
        self._wait_job(repair.start_quad_remesh())
        self.assertTrue(node.own_cavity and self._is_hollow(node))

        with tempfile.TemporaryDirectory() as tmpdir:
            save_project(ctx.project, Path(tmpdir) / "p.rproj")
            again = load_project(Path(tmpdir) / "p.rproj").active_plate().nodes[0]
        self.assertTrue(again.own_cavity)
        self.assertTrue(node.clone().own_cavity)

        # Разрез в стороне от полости и обе склейки: полость та же, значит и метка остаётся
        other = plate.add_mesh(trimesh.creation.box((6.0, 6.0, 6.0)), name="Кубик", transform=Transform(pos_xyz=(30.0, 0.0, 0.0)))
        plate.select([node.node_id, other.node_id], replace=True)
        self.assertTrue(repair.merge_selected().own_cavity)
        ctx.undo_stack.undo()
        plate.select([node.node_id, other.node_id], replace=True)
        union = BooleanTool(ctx)
        union.activate()
        self._wait_job(union.start_boolean())
        self.assertTrue(plate.nodes[-1].own_cavity)
        ctx.undo_stack.undo()
        plate.select([node.node_id], replace=True)
        cut = CutConnectorsTool(ctx)
        cut.activate()
        cut.axis_seg.set_current_key("z")
        cut.conn_seg.set_current_key("none")
        self._wait_job(cut.start_cut())
        self.assertEqual([n.own_cavity for n in plate.nodes if n is not other], [True, True])
        for t in (tool, repair, union, cut):
            t.deactivate()

    def test_04_hollow_infill_modifier_and_bake(self) -> None:
        ctx, _vp, _ = self._make_ctx()
        node = ctx.project.active_plate().nodes[0]

        tool = HollowInfillTool(ctx)
        tool.activate()
        tool.wall_spin.set_value(2.0)
        tool.mode_seg.set_current_key("inner")
        tool.voxel_spin.setValue(0.8)
        tool.keep_main_cb.setChecked(True)
        tool.pattern_seg.set_current_key("hive")
        tool.density_spin.set_value(25.0)

        self.assertTrue(tool.apply_modifier())
        self.assertTrue(node.has_modifier(ModifierKind.HOLLOW))
        self.assertTrue(node.has_modifier(ModifierKind.INFILL))

        ctx.undo_stack.undo()
        self.assertFalse(node.has_modifier(ModifierKind.HOLLOW))
        ctx.undo_stack.redo()
        self.assertTrue(node.has_modifier(ModifierKind.HOLLOW))

        orig_faces = len(node.source_mesh.faces)
        handle = tool.start_bake_mesh()
        self._wait_job(handle)
        self.assertGreater(len(node.source_mesh.faces), orig_faces)
        self.assertFalse(node.has_modifier(ModifierKind.HOLLOW))

        ctx.undo_stack.undo()
        self.assertEqual(len(node.source_mesh.faces), orig_faces)
        tool.deactivate()

    def test_21_bake_keeps_the_surface(self) -> None:
        """«Запечь» не трогает поверхность модели, а сломанную модель не портит и говорит, что делать."""
        ctx, _vp, _ = self._make_ctx(add_box=False)
        plate = ctx.project.active_plate()
        node = plate.add_mesh(trimesh.creation.icosphere(3, 9.0), name="Шар", transform=Transform(pos_xyz=(12.0, -7.0, 0.0)))
        plate.select([node.node_id], replace=True)
        before = node.placed_mesh().triangles.copy()
        tool = HollowInfillTool(ctx)
        tool.activate()
        tool.wall_spin.set_value(1.5)
        tool.voxel_spin.setValue(0.4)
        tool.pattern_seg.set_current_key("grid")
        self._wait_job(tool.start_bake_mesh())
        self.assertTrue(self._is_hollow(node))
        baked = node.placed_mesh()
        far, _ = cKDTree(baked.triangles.reshape(-1, 9)).query(before.reshape(-1, 9))
        self.assertLess(far.max(), 1e-4, "грани модели сдвинулись")
        self.assertTrue(baked.is_watertight)

        ball = trimesh.creation.icosphere(3, 9.0)
        hole = ball.triangles_center[:, 0] < -8.7
        broken = plate.add_mesh(trimesh.Trimesh(ball.vertices, ball.faces[~hole], process=False), name="С дыркой в боку")
        plate.select([broken.node_id], replace=True)
        steps, mesh = ctx.undo_stack.undo_count, broken.source_mesh
        tool.pattern_seg.set_current_key("none")
        tool.mode_seg.set_current_key("bottom_through")  # здесь поверхность приходится резать, а она дырявая
        self._wait_job(tool.start_bake_mesh())
        self.assertIn("в «Ремонте»", tool.info_label.text())
        self.assertIs(broken.source_mesh, mesh)
        self.assertEqual(ctx.undo_stack.undo_count, steps)

        plate.select([node.node_id], replace=True)
        ctx.undo_stack.undo()
        tool.mode_seg.set_current_key("inner")
        tool.pattern_seg.set_current_key("scaffold")
        tool.density_spin.set_value(80.0)
        tool.infill_wall_spin.set_value(0.3)
        self._wait_job(tool.start_bake_mesh())
        self.assertIn("слишком част", tool.info_label.text())
        self.assertFalse(self._is_hollow(node))
        tool.deactivate()

    def test_22_bake_again_right_after_stop(self) -> None:
        """«Стоп» и сразу снова «Запечь»: запоздалая отмена первого расчёта не сбивает второй."""
        ctx, _vp, _ = self._make_ctx()
        node = ctx.project.active_plate().nodes[0]
        tool = HollowInfillTool(ctx)
        tool.activate()
        tool.voxel_spin.setValue(0.1)
        first = tool.start_bake_mesh()
        tool.btn_cancel_bake.click()
        second = tool.start_bake_mesh()
        self.assertTrue(first.wait(30.0))
        for _ in range(5):
            self.qapp.processEvents()
        self.assertFalse(second.is_done, "второй расчёт кончился раньше, чем отменился первый: проверка ничего не доказала")
        self.assertFalse(tool.btn_cancel_bake.isHidden(), "второй расчёт идёт, а «Стоп» пропал")
        self.assertNotIn("отменено", tool.info_label.text())
        self._wait_job(second)
        self.assertTrue(self._is_hollow(node), tool.info_label.text())
        self.assertTrue(tool.btn_cancel_bake.isHidden())
        tool.deactivate()

    def test_05_drain_holes_with_retain_plug_and_delete(self) -> None:
        ctx, vp, _ = self._make_ctx()
        plate = ctx.project.active_plate()
        node = plate.nodes[0]

        tool = DrainHolesTool(ctx)
        tool.activate()
        tool.shape_seg.set_current_key("hexagon")
        tool.diameter_spin.set_value(4.0)
        tool.depth_spin.set_value(5.0)
        tool.retain_plug_cb.setChecked(True)
        tool.clearance_spin.set_value(0.15)

        pick = PickResult(
            hit=True,
            kind=PickKind.MODEL,
            node_id=node.node_id,
            pos_xyz=(0.0, 0.0, 16.0),
            normal_xyz=(0.0, 0.0, 1.0),
        )
        tool.on_hover(pick)
        self.assertEqual(len(vp.rings.get("drain_hole_hover", ([], []))[0]), 1)

        tool.on_pick(pick)
        self.assertEqual(len(node.active_modifiers(ModifierKind.HOLE)), 1)
        self.assertEqual(len(plate.nodes), 2, "Retain Plug must spawn a printable plug node on the bed")
        self.assertEqual(tool.holes_list.count(), 1)

        hole_id = node.active_modifiers(ModifierKind.HOLE)[0].id
        tool.holes_list.itemWidget(tool.holes_list.item(0)).findChild(QPushButton).click()
        self.assertEqual(len(node.active_modifiers(ModifierKind.HOLE)), 0)
        self.assertFalse(tool.delete_hole(node.node_id, hole_id), "второй раз удалять нечего")
        self.assertEqual(tool.holes_list.count(), 0)
        tool.deactivate()
        # Строка списка удаляется с задержкой. Если панель держится только за неё, обе умирают разом и программа падает
        panel = weakref.ref(tool)
        del tool
        gc.collect()
        self.assertIsNone(panel(), "панель держит удалённая строка списка")

    @staticmethod
    def _holes_listed(tool: DrainHolesTool) -> list[tuple[str, str]]:
        """Что в списке панели: модель и отверстие каждой строки."""
        rows = [tool.holes_list.item(i) for i in range(tool.holes_list.count())]
        return [tuple(row.data(Qt.ItemDataRole.UserRole)[:2]) for row in rows]

    @staticmethod
    def _click_trash(tool: DrainHolesTool, row: int) -> None:
        tool.holes_list.itemWidget(tool.holes_list.item(row)).findChild(QPushButton).click()

    def test_23_hole_list_keeps_up_with_the_model(self) -> None:
        """Отверстия меняет не только сама панель: отмена, копия и удаление модели, другой стол. Список не отстаёт."""
        ctx, vp, _ = self._make_ctx()
        project, undo = ctx.project, ctx.undo_stack
        plate = project.active_plate()
        node = plate.nodes[0]
        tool = self._drill(ctx, node, (8.0, 0.0, 8.0), (1.0, 0.0, 0.0))
        for pos, out in (((0.0, 8.0, 8.0), (0.0, 1.0, 0.0)), ((0.0, 0.0, 16.0), (0.0, 0.0, 1.0))):
            tool.on_pick(PickResult(hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=pos, normal_xyz=out))

        def check(what: str, count: int) -> None:
            self.qapp.processEvents()
            nodes = project.active_plate().nodes
            holes = [(n.node_id, m.id) for n in nodes for m in n.active_modifiers(ModifierKind.HOLE)]
            self.assertEqual(len(holes), count, what)
            self.assertEqual(self._holes_listed(tool), holes, f"{what}: список отстал от модели")
            self.assertEqual(len(vp.rings["drain_holes"][0]), count, f"{what}: кольца отстали от модели")

        check("поставили три", 3)
        self._click_trash(tool, 1)
        check("убрали среднее", 2)
        undo.undo()
        check("отменили удаление", 3)
        undo.redo()
        check("повторили удаление", 2)
        undo.undo()
        undo.undo()
        check("отменили третье отверстие", 2)
        undo.redo()
        check("вернули третье", 3)
        self._click_trash(tool, 2)
        check("кнопка в возвращённой строке работает", 2)
        undo.undo()
        tool.btn_clear_all.click()
        check("удалили все", 0)
        undo.undo()
        check("отменили «Удалить все»", 3)

        project.add_plate("Вторая")
        check("перешли на пустой стол", 0)
        project.set_active_plate(plate.plate_id)
        check("вернулись", 3)
        undo.push(AddNodeCommand(project, plate.plate_id, node.clone(offset_xy=(30.0, 0.0))))
        check("скопировали модель", 6)
        undo.push(RemoveNodeCommand(project, plate.plate_id, [node.node_id]))
        check("удалили первую модель", 3)
        undo.undo()
        check("вернули первую модель", 6)

        undo.undo()  # список ещё не перерисован, а панель уже закрывают
        tool.deactivate()
        self.qapp.processEvents()
        self.assertEqual(vp.rings["drain_holes"], ([], []), "закрытая панель рисует на модели")
        undo.redo()
        self.qapp.processEvents()
        self.assertEqual(vp.rings["drain_holes"], ([], []), "закрытая панель следит за моделью")

    def test_24_hole_list_is_rebuilt_once_and_stays_in_place(self) -> None:
        """Одно действие — одна перерисовка (на 40 моделях она длится полсекунды), и список не прыгает к началу."""
        ctx, vp, _ = self._make_ctx()
        project, undo = ctx.project, ctx.undo_stack
        plate = project.active_plate()
        node = plate.nodes[0]
        tool = self._drill(ctx, node, (8.0, 0.0, 1.0), (1.0, 0.0, 0.0), diameter=1.0)
        for k in range(1, 12):
            spot = (8.0, 0.0, 1.0 + 1.2 * k)
            tool.on_pick(PickResult(hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=spot, normal_xyz=(1.0, 0.0, 0.0)))
        tool.show()
        self.qapp.processEvents()
        rows = tool.holes_list

        rows.setCurrentRow(9)
        marked = node.active_modifiers(ModifierKind.HOLE)[9]

        def check_mark(what: str, row: int) -> None:
            """Отмечено всё то же отверстие, и в списке, и на модели."""
            self.qapp.processEvents()
            self.assertEqual((rows.currentRow(), self._holes_listed(tool)[row][1]), (row, marked.id), what)
            self.assertEqual(vp.markers["drain_hole_focus"], [tuple(marked.params["pos_xyz"])], what)

        self._click_trash(tool, 3)
        check_mark("удалили выше отмеченного", 8)
        undo.undo()
        check_mark("вернули", 9)
        rows.scrollToBottom()
        self._click_trash(tool, 10)
        check_mark("удалили ниже отмеченного", 9)
        undo.undo()
        check_mark("вернули и его", 9)
        self.assertTrue(rows.viewport().rect().contains(rows.visualItemRect(rows.item(10)).center()), "вернувшееся не видно")

        for k in (1, 2, 3):
            undo.push(AddNodeCommand(project, plate.plate_id, node.clone(offset_xy=(30.0 * k, 0.0))))
        check_mark("у копий отверстия с теми же id", 9)

        for what, act in (("удалили все", tool.btn_clear_all.click), ("отмена", undo.undo), ("повтор", undo.redo)):
            with mock.patch.object(vp, "set_rings", wraps=vp.set_rings) as drawn:
                act()
                self.qapp.processEvents()
            self.assertEqual([c.args[0] for c in drawn.call_args_list], ["drain_holes"], what)
        self.assertEqual(rows.count(), 0)
        self.assertEqual(vp.markers["drain_hole_focus"], [])
        tool.deactivate()

    # --- Панели следят за моделью ----------------------------------------------

    def _select(self, ctx: ToolContext, *nodes) -> None:
        """То же, что щелчки в списке «Объекты сцены»."""
        ids = ctx.project.active_plate().select([n.node_id for n in nodes], replace=True)
        ctx.project.signals.selection_changed.emit(ids)
        self.qapp.processEvents()

    def _place(self, ctx: ToolContext, node, **changes) -> None:
        """То же, что стрелки на модели и панель «Положение»."""
        before, after = {node.node_id: node.transform}, {node.node_id: replace(node.transform, **changes)}
        ctx.undo_stack.push(TransformCommand(ctx.project, ctx.project.active_plate_id, before, after))
        self.qapp.processEvents()

    def _ball(self, ctx: ToolContext, name: str = "Шар", radius: float = 9.0, x: float = 40.0):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=radius)
        return ctx.project.active_plate().add_mesh(mesh, name=name, transform=Transform(pos_xyz=(x, 0.0, 0.0)))

    def test_25_open_panel_follows_the_model(self) -> None:
        """Одно действие — одно обновление панели, сколько бы моделей оно ни задело. Закрытая за моделью не следит."""
        for cls in (
            DrainHolesTool, HollowInfillTool, BooleanTool, CopyArrangeTool, CutConnectorsTool, RepairTool,
            OverhangsTool, SupportsMirrorTool,
        ):
            with self.subTest(cls.tool_id):
                ctx, _vp, _ = self._make_ctx()
                project, undo, seen = ctx.project, ctx.undo_stack, []

                class Watched(cls):
                    def refresh(self) -> None:
                        seen.append(self.tool_id)
                        super().refresh()

                def happens(what: str, times: int, act) -> None:
                    seen.clear()
                    act()
                    self.qapp.processEvents()
                    self.assertEqual(len(seen), times, what)

                tool = Watched(ctx)
                tool.activate()
                self.qapp.processEvents()
                cube, plate_id = project.active_plate().nodes[0], project.active_plate_id
                copies = [
                    AddNodeCommand(project, plate_id, cube.clone(offset_xy=(30.0 * k, 0.0)), select=False) for k in (1, 2, 3)
                ]
                happens("три копии сразу", 1, lambda: undo.push(CompositeCommand(copies)))
                happens("отмена", 1, undo.undo)
                happens("другой стол", 1, lambda: project.add_plate("Вторая"))
                happens("прежний стол", 1, lambda: project.set_active_plate(plate_id))
                happens("закрыли раньше, чем обновилась", 0, lambda: (undo.redo(), tool.deactivate()))
                happens("закрытая", 0, undo.undo)

                tool.activate()
                self.qapp.processEvents()
                happens("открыли снова", 1, undo.redo)
                tool.deactivate()
                happens("закрытая, модель сдвинули", 0, lambda: self._place(ctx, cube, pos_xyz=(5.0, 0.0, 0.0)))
                self._settle(ctx)

    def test_26_hollow_panel_is_about_the_selected_model(self) -> None:
        """Отмена, другая модель, масштаб, другой стол: строки, поля и сообщение — о полости выбранной модели."""
        ctx, _vp, _ = self._make_ctx()
        project, undo = ctx.project, ctx.undo_stack
        plate = project.active_plate()
        cube, ball = plate.nodes[0], self._ball(ctx)
        tool = HollowInfillTool(ctx)
        tool.activate()

        def check(what: str, node, wall: float | None) -> None:
            self.qapp.processEvents()
            state = "Не задан" if wall is None else f"Стенка {wall:.1f} мм"
            volume = f"{node.estimate_volume_mm3() / 1000.0:.2f} мл"
            self.assertEqual((tool.row_status.value_label.text(), tool.row_volume.value_label.text()), (state, volume), what)

        def form() -> tuple:
            return (
                tool.wall_spin.value(), tool.voxel_spin.value(), tool.quality_combo.currentText(),
                tool.pattern_seg.current_key(), tool.density_spin.value(),
            )

        ultra = (3.0, 0.1, "Ультра (0.10 мм)", "hive", 30.0)
        tool.wall_spin.set_value(ultra[0])
        tool.quality_combo.setCurrentText(ultra[2])
        tool.pattern_seg.set_current_key(ultra[3])
        tool.density_spin.set_value(ultra[4])
        self.assertTrue(tool.apply_modifier())
        check("применили", cube, 3.0)
        self.assertIn("применён", tool.info_label.text())
        undo.undo()
        check("отменили", cube, None)
        self.assertEqual((tool.info_label.text(), form()), ("", ultra), "полости нет, но набранное ещё пригодится")
        undo.redo()
        check("повторили", cube, 3.0)

        self._select(ctx, ball)
        check("выбрали другую", ball, None)
        self.assertEqual(form(), ultra, "ту же полость можно задать и следующей модели")
        tool.wall_spin.set_value(1.0)
        tool.quality_combo.setCurrentText("Среднее (0.25 мм)")
        tool.voxel_spin.setValue(0.33)
        tool.pattern_seg.set_current_key("none")
        tool.apply_modifier()
        check("применили к другой", ball, 1.0)
        self.assertEqual(tool.quality_combo.currentIndex(), -1, "шаг 0.33, а написано «Среднее (0.25 мм)»")
        self._select(ctx, cube)
        check("вернулись к первой", cube, 3.0)
        self.assertEqual(form(), ultra)

        tool.wall_spin.set_value(4.5)  # набрали и ещё не применили
        self._place(ctx, cube, pos_xyz=(-30.0, 0.0, 0.0))
        check("сдвинули", cube, 3.0)
        self._place(ctx, cube, scale_pct_xyz=(200.0, 200.0, 200.0))
        check("растянули", cube, 3.0)
        self.assertEqual(tool.wall_spin.value(), 4.5, "набранное пропало из-за сдвига")

        undo.push(RemoveNodeCommand(project, plate.plate_id, [cube.node_id]))
        check("удалили: теперь кнопки действуют на первую из оставшихся", ball, 1.0)
        undo.push(RemoveNodeCommand(project, plate.plate_id, [ball.node_id]))
        self.qapp.processEvents()
        self.assertEqual((tool.row_status.value_label.text(), tool.row_volume.value_label.text()), ("Нет модели", "—"))
        undo.undo()
        undo.undo()
        check("вернули обе", cube, 3.0)
        project.add_plate("Вторая")
        self.qapp.processEvents()
        self.assertEqual(tool.row_status.value_label.text(), "Нет модели")
        project.set_active_plate(plate.plate_id)
        check("вернулись на стол", cube, 3.0)
        tool.deactivate()

    def test_27_boolean_panel_names_what_will_be_joined(self) -> None:
        """В строках A и B — те модели, на которые подействует кнопка."""
        ctx, _vp, _ = self._make_ctx()
        project, undo = ctx.project, ctx.undo_stack
        plate = project.active_plate()
        cube, ball, peg = plate.nodes[0], self._ball(ctx, x=8.0), self._ball(ctx, "Штырь", 5.0)
        tool = BooleanTool(ctx)
        tool.activate()

        def check(what: str, *names: str) -> None:
            self.qapp.processEvents()
            shown = tool.row_a.value_label.text(), tool.row_b.value_label.text()
            self.assertEqual(shown, names or ("Не выбрано", "Нужно 2 модели"), what)

        check("выбрана одна")
        self._select(ctx, cube, ball)
        check("выбрали две", "Cube", "Шар")
        undo.push(RenameNodeCommand(project, plate.plate_id, ball.node_id, "Мяч"))
        check("переименовали", "Cube", "Мяч")
        undo.undo()
        check("вернули имя", "Cube", "Шар")
        self._select(ctx, ball, peg)
        check("другая пара", "Шар", "Штырь")
        undo.push(RemoveNodeCommand(project, plate.plate_id, [peg.node_id]))
        check("удалили одну из пары")
        undo.undo()
        check("вернули её", "Шар", "Штырь")
        project.add_plate("Вторая")
        check("другой стол")
        project.set_active_plate(plate.plate_id)
        check("прежний стол", "Шар", "Штырь")

        self._select(ctx, cube)
        self.assertIsNone(tool.start_boolean())
        self.assertIn("2 модели", tool.info_label.text())
        self._select(ctx, cube, ball)
        self.assertEqual(tool.info_label.text(), "", "две модели уже выбраны, а панель всё просит их выбрать")
        self._wait_job(tool.start_boolean())
        check("склеили")
        self.assertIn("выполнена", tool.info_label.text())
        undo.undo()
        check("отменили склейку", "Cube", "Шар")
        self.assertEqual(tool.info_label.text(), "", "склейки уже нет, а панель о ней говорит")
        tool.deactivate()

    def test_28_copy_panel_counts_what_is_on_the_plate(self) -> None:
        """Сводка — о том, что на столе сейчас, а не о том, что было при открытии панели."""
        ctx, _vp, _ = self._make_ctx()
        project, undo = ctx.project, ctx.undo_stack
        plate = project.active_plate()
        cube = plate.nodes[0]
        tool = CopyArrangeTool(ctx)
        tool.activate()

        def check(what: str, count: int, fit: str) -> None:
            self.qapp.processEvents()
            self.assertEqual((tool.row_count.value_label.text(), tool.row_fit.value_label.text()), (str(count), fit), what)

        tool.copies_spin.setValue(2)
        tool.copy_selected()
        check("скопировали", 3, "Да")
        self.assertIn("расставлены", tool.hint_label.text())
        undo.undo()
        check("отменили расстановку", 3, "Да")
        self.assertEqual(tool.hint_label.text(), "", "расстановка отменена, а панель пишет, что всё расставлено")
        undo.undo()
        check("отменили копии", 1, "Да")
        undo.redo()
        check("вернули копии", 3, "Да")
        undo.push(RemoveNodeCommand(project, plate.plate_id, [plate.nodes[-1].node_id]))
        check("удалили одну", 2, "Да")
        self._place(ctx, cube, pos_xyz=(500.0, 0.0, 0.0))
        check("вынесли за край", 2, "Вне границ: 1")
        tool.arrange_plate()
        check("расставили", 2, "Да")
        self.assertIn("расставлены", tool.hint_label.text())
        tool.center_plate()
        check("собрали в середину", 2, "Да")
        self.assertEqual(tool.hint_label.text(), "", "модели уже стоят по-другому, а сообщение прежнее")
        project.add_plate("Вторая")
        check("пустой стол", 0, "—")
        project.set_active_plate(plate.plate_id)
        check("прежний стол", 2, "Да")
        project.set_printer(replace(project.printer, size_xyz=(10.0, 10.0, 10.0)))
        check("маленький принтер", 2, "Вне границ: 2")
        tool.deactivate()

    def test_29_cut_plane_stands_where_the_cut_goes(self) -> None:
        """Плоскость видна там, где пройдёт разрез: после сдвига, отмены, масштаба, выбора другой модели."""
        ctx, vp, _ = self._make_ctx()
        project, undo = ctx.project, ctx.undo_stack
        plate = project.active_plate()
        cube, ball = plate.nodes[0], self._ball(ctx, radius=4.0)
        tool = CutConnectorsTool(ctx)
        tool.activate()
        tool.axis_seg.set_current_key("x")
        tool.conn_seg.set_current_key("none")
        tool.offset_spin.set_value(7.0)

        def check(what: str, node) -> None:
            self.qapp.processEvents()
            corners = vp.ghosts["cut_plane"][0]
            self.assertIsNotNone(corners, what)
            lo, hi = node.bbox()
            self.assertTrue(np.allclose(corners.mean(axis=0), (lo + hi) / 2 + (7.0, 0.0, 0.0), atol=1e-3), what)
            half = 0.65 * max(*node.extents_xyz(), 12.0)
            self.assertAlmostEqual(float(np.ptp(corners[:, 1])) / 2, half, places=3, msg=what)

        check("открыли", cube)
        self._place(ctx, cube, pos_xyz=(15.0, 5.0, 0.0))
        check("сдвинули", cube)
        undo.undo()
        check("вернули", cube)
        self._place(ctx, cube, scale_pct_xyz=(200.0, 200.0, 200.0))
        check("растянули", cube)
        self.assertAlmostEqual(tool.offset_spin.spin.maximum(), 19.2, msg="до края растянутой модели смещением не достать")
        undo.undo()
        self._select(ctx, ball)
        check("выбрали маленькую", ball)
        self._select(ctx, cube)
        check("вернулись: набранное смещение на месте", cube)
        undo.push(RemoveNodeCommand(project, plate.plate_id, [cube.node_id]))
        check("удалили: разрез пойдёт по первой из оставшихся", ball)
        undo.undo()
        check("вернули удалённую", cube)
        project.add_plate("Вторая")
        self.qapp.processEvents()
        self.assertIsNone(vp.ghosts["cut_plane"][0], "на пустом столе висит плоскость")
        project.set_active_plate(plate.plate_id)

        self._place(ctx, cube, pos_xyz=(-20.0, 5.0, 0.0))
        check("сдвинули перед разрезом", cube)
        shown = float(vp.ghosts["cut_plane"][0].mean(axis=0)[0])
        self._wait_job(tool.start_cut())
        self.qapp.processEvents()
        parts = sorted((n for n in plate.nodes if n is not ball), key=lambda n: n.bbox()[0][0])
        self.assertEqual(len(parts), 2)
        self.assertAlmostEqual(float(parts[0].bbox()[1][0]), shown, places=2, msg="разрезано не там, где показано")
        self.assertIsNone(vp.ghosts["cut_plane"][0], "плоскость закрывает готовый разрез")
        self.assertIn("разрезана", tool.info_label.text())
        undo.undo()
        check("отменили разрез", cube)
        self.assertEqual(tool.info_label.text(), "", "разреза уже нет, а панель о нём говорит")
        tool.deactivate()

    def test_30_repair_panel_is_about_the_selected_model(self) -> None:
        """Имя и дефекты — той модели, с которой сработают кнопки: после выбора другой, отмены ремонта, масштаба."""
        ctx, _vp, _ = self._make_ctx(add_box=False)
        project, undo = ctx.project, ctx.undo_stack
        plate = project.active_plate()
        box = trimesh.creation.box((16.0, 16.0, 16.0))
        torn = plate.add_mesh(trimesh.Trimesh(box.vertices, box.faces[:-2], process=False), name="С дырой")
        ball = self._ball(ctx)
        room = plate.add_mesh(self._hollow_box(0.8), name="Коробка", transform=Transform(pos_xyz=(-40.0, 0.0, 0.0)))
        plate.select([torn.node_id], replace=True)
        tool = RepairTool(ctx)
        tool.activate()

        def check(what: str, node, holes: int, says: str) -> None:
            for _ in range(2):  # толщина стенок меряется после проверки сетки
                self._settle(ctx)
            faces = f"{len(node.source_mesh.faces)} / {len(node.source_mesh.vertices)}"
            shown = [row.value_label.text() for row in (tool.row_model, tool.row_open, tool.row_faces)]
            self.assertEqual(shown, [node.name, str(holes), faces], what)
            self.assertIn(says, tool.info_label.text(), what)

        check("открыли", torn, 4, "Обнаружены дефекты")
        self._select(ctx, ball)
        check("выбрали целую", ball, 0, "исправна и готова")
        self._select(ctx, torn)
        check("вернулись к дырявой", torn, 4, "Обнаружены дефекты")
        self._wait_job(tool.start_auto_repair())
        self.assertEqual(tool.row_open.value_label.text(), "0")
        undo.undo()
        check("отменили ремонт", torn, 4, "Обнаружены дефекты")
        undo.redo()
        check("повторили ремонт", torn, 0, "исправна и готова")
        undo.push(RenameNodeCommand(project, plate.plate_id, torn.node_id, "Целая"))
        check("переименовали", torn, 0, "исправна и готова")
        self.assertIsNone(tool.merge_selected())
        check("объединять нечего", torn, 0, "минимум 2 модели")
        self._select(ctx, torn, ball)
        check("выбрали и вторую", torn, 0, "исправна и готова")

        self._select(ctx, room)
        check("тонкие стенки", room, 0, "тоньше 1 мм")
        self._place(ctx, room, scale_pct_xyz=(200.0, 200.0, 200.0))
        check("растянули: стенки уже толстые", room, 0, "исправна и готова")
        undo.undo()
        check("снова тонкие", room, 0, "тоньше 1 мм")

        undo.push(RemoveNodeCommand(project, plate.plate_id, [n.node_id for n in plate.nodes]))
        self._settle(ctx)
        self.assertEqual((tool.row_model.value_label.text(), tool.row_open.value_label.text()), ("Не выбрано", "—"))
        self.assertEqual((tool.info_label.text(), tool.last_health), ("", {}), "моделей нет, а сетка «исправна»")
        tool.deactivate()

    def test_31_repair_panel_does_not_hold_the_window(self) -> None:
        """Большую сетку проверять больше секунды: новая проверяется в фоне, уже проверенная — сразу и без повторов."""
        ctx, _vp, _ = self._make_ctx()
        project, undo = ctx.project, ctx.undo_stack
        cube, ball, cone = project.active_plate().nodes[0], self._ball(ctx), self._ball(ctx, "Конус", 5.0, -40.0)
        tool = RepairTool(ctx)
        tool.activate()
        real, checked, go = ctx.engine.analyze_mesh, [], threading.Event()

        def slow(mesh):
            checked.append((len(mesh.faces), threading.current_thread() is threading.main_thread()))
            go.wait(20.0)
            return real(mesh)

        def name() -> str:
            return tool.row_model.value_label.text()

        with mock.patch.object(ctx.engine, "analyze_mesh", side_effect=slow):
            self._select(ctx, ball)
            self.assertEqual((name(), tool.row_open.value_label.text()), ("Шар", "…"), "имя новое, а дефекты прежней")
            self.assertIn("Проверяю", tool.info_label.text())
            self._place(ctx, ball, scale_pct_xyz=(150.0, 150.0, 150.0))  # сетка та же: второй раз проверять незачем
            self._select(ctx, cube)  # не дождались
            self.assertEqual((name(), tool.row_open.value_label.text()), ("Cube", "0"))
            self._select(ctx, ball)
            self._select(ctx, cube)
            go.set()
            self._settle(ctx)
            self.assertEqual((name(), checked), ("Cube", [(320, False)]), "запоздалая проверка сменила модель в панели")
            self._select(ctx, ball)
            self.assertEqual((name(), tool.row_open.value_label.text()), ("Шар", "0"))
            self._place(ctx, ball, pos_xyz=(0.0, 40.0, 0.0))
            undo.push(AddNodeCommand(project, project.active_plate_id, ball.clone(new_name="Второй шар")))
            self._settle(ctx)
            self.assertEqual((name(), len(checked)), ("Второй шар", 1), "та же сетка проверена заново")

            # Проверка кончилась, но окно о ней ещё не узнало, а выбрали уже третью модель, тоже непроверенную
            self._select(ctx, self._ball(ctx, "Мяч", 6.0))
            self.assertTrue(ctx.job_manager.wait_for_done(20000))
            with mock.patch.object(sys, "excepthook") as crashed:
                self._select(ctx, self._ball(ctx, "Бусина", 7.0))
                self._settle(ctx)
            crashed.assert_not_called()
            self.assertEqual((name(), tool.row_open.value_label.text(), len(checked)), ("Бусина", "0", 3))

            # Панель закрыли и тут же открыли: запоздалый ответ не мешает предупредить о тонких стенках
            room = project.active_plate().add_mesh(self._hollow_box(0.8), name="Коробка", transform=Transform(pos_xyz=(0.0, -40.0, 0.0)))
            self._select(ctx, room)
            tool.deactivate()
            self.assertTrue(ctx.job_manager.wait_for_done(20000))
            tool.activate()
            for _ in range(2):
                self._settle(ctx)
            self.assertIn("тоньше 1 мм", tool.info_label.text())
        tool.deactivate()

        # Пока чинится одна модель, выбрали другую: понятно, о какой из них сообщение
        self._select(ctx, cube)
        tool.activate()
        go.clear()
        mend = ctx.engine.repair_mesh
        with mock.patch.object(ctx.engine, "repair_mesh", side_effect=lambda *a, **k: (go.wait(20.0), mend(*a, **k))[1]):
            handle = tool.start_auto_repair()
            self._select(ctx, cone)
            for _ in range(200):
                if tool.row_open.value_label.text() == "0":
                    break
                self.qapp.processEvents()
                time.sleep(0.01)
            self.assertEqual((name(), tool.row_open.value_label.text()), ("Конус", "0"))
            self.assertIn("авторемонт: Cube", tool.info_label.text())
            self._select(ctx, ball)  # эта сетка уже проверена
            self.assertEqual((name(), tool.row_open.value_label.text()), ("Шар", "0"))
            self.assertIn("авторемонт: Cube", tool.info_label.text(), "ремонт ещё идёт, а сообщение о нём пропало")
            go.set()
            self._wait_job(handle)
        self.assertEqual(name(), "Шар")
        self.assertTrue(tool.info_label.text().startswith("Cube: "), tool.info_label.text())
        tool.deactivate()

    def _busy(self, ctx: ToolContext, tool, start: str, meanwhile) -> None:
        """Запустить расчёт, сделать что-то, пока он идёт, и дождаться, чем он кончится."""
        go, submit = threading.Event(), ctx.job_manager.submit

        def held(lane, fn, **kw):
            return submit(lane, lambda p, c: (lane != JobLane.COMPUTE or go.wait(20.0), fn(p, c))[1], **kw)

        with mock.patch.object(ctx.job_manager, "submit", side_effect=held), mock.patch.object(sys, "excepthook") as crashed:
            handle = getattr(tool, start)()
            meanwhile()
            self.qapp.processEvents()
            go.set()
            self._wait_job(handle)
            self._settle(ctx)
        crashed.assert_not_called()

    def test_32_job_for_a_model_that_is_gone(self) -> None:
        """Пока шёл расчёт, модель удалили или Ctrl+Z вернул ей другую сетку: отменённое не возвращается само."""
        two = trimesh.creation.box((6.0, 6.0, 6.0))
        two.apply_translation((14.0, 0.0, 0.0))
        two = trimesh.util.concatenate([trimesh.creation.box((16.0, 16.0, 16.0)), two])
        jobs = {
            HollowInfillTool: ("start_bake_mesh",),
            CutConnectorsTool: ("start_cut",),
            BooleanTool: ("start_boolean",),
            RepairTool: ("start_auto_repair", "start_quad_remesh", "start_fill_holes", "start_split_shells"),
        }
        for cls, start, what in [(c, s, w) for c, names in jobs.items() for s in names for w in ("удалили", "отменили")]:
            with self.subTest(f"{start}: {what}"):
                ctx, _vp, _ = self._make_ctx()
                plate, undo = ctx.project.active_plate(), ctx.undo_stack
                cube, ball = plate.nodes[0], self._ball(ctx, x=8.0)
                undo.push(ReplaceMeshCommand(ctx.project, plate.plate_id, cube.node_id, two.copy()))
                self._select(ctx, cube, ball)
                tool = cls(ctx)
                tool.activate()
                left: list = []

                def meanwhile() -> None:
                    if what == "удалили":
                        undo.push(RemoveNodeCommand(ctx.project, plate.plate_id, [cube.node_id]))
                    else:
                        undo.undo()
                    left.append((undo.undo_count, [(n.name, n.mesh_sha256) for n in plate.nodes]))

                self._busy(ctx, tool, start, meanwhile)
                self.assertEqual((undo.undo_count, [(n.name, n.mesh_sha256) for n in plate.nodes]), left[0])
                said = "уже нет" if what == "удалили" else "запустите его ещё раз"
                self.assertIn(said, tool.info_label.text())
                tool.deactivate()

        # Разрез уносит в части и отверстия: отменённое отверстие не должно вернуться вместе с ними
        ctx, _vp, _ = self._make_ctx()
        node = ctx.project.active_plate().nodes[0]
        self._drill(ctx, node, (8.0, 0.0, 3.0), (1.0, 0.0, 0.0), 2.0).deactivate()
        tool = CutConnectorsTool(ctx)
        tool.activate()
        self._busy(ctx, tool, "start_cut", ctx.undo_stack.undo)
        self.assertEqual([(n.name, n.modifier_stack) for n in ctx.project.active_plate().nodes], [("Cube", [])])
        self.assertIn("запустите его ещё раз", tool.info_label.text())
        tool.deactivate()

    def test_33_message_names_the_model_it_is_about(self) -> None:
        """Пока идёт расчёт, выбрали другую модель: из сообщения понятно, о какой из них речь."""
        ctx, _vp, statuses = self._make_ctx()
        plate = ctx.project.active_plate()
        cube, ball, peg = plate.nodes[0], self._ball(ctx), self._ball(ctx, "Штырь", 5.0, -40.0)

        def meanwhile(*nodes, about: str) -> None:
            self.assertIn(about, tool.info_label.text())
            self._select(ctx, *nodes)
            self.assertIn(about, tool.info_label.text())

        tool = CutConnectorsTool(ctx)
        self._select(ctx, cube)
        tool.activate()
        tool.conn_seg.set_current_key("none")
        tool.offset_spin.set_value(9.0)  # мимо модели
        self._busy(ctx, tool, "start_cut", lambda: meanwhile(ball, about="Cube"))
        self.assertTrue(tool.info_label.text().startswith("Cube: Плоскость"), tool.info_label.text())
        self.assertEqual(statuses[-1], tool.info_label.text())
        self._select(ctx, cube)
        self._busy(ctx, tool, "start_cut", lambda: None)
        self.assertTrue(tool.info_label.text().startswith("Плоскость"), tool.info_label.text())
        tool.deactivate()

        tool = BooleanTool(ctx)
        self._select(ctx, cube, ball)
        tool.activate()
        tool.op_seg.set_current_key("intersection")  # не касаются друг друга
        self._busy(ctx, tool, "start_boolean", lambda: meanwhile(ball, peg, about="Cube и Шар"))
        self.assertTrue(tool.info_label.text().startswith("Cube и Шар: Результат"), tool.info_label.text())
        self.assertEqual(statuses[-1], tool.info_label.text())
        self._busy(ctx, tool, "start_boolean", lambda: None)
        self.assertTrue(tool.info_label.text().startswith("Результат"), tool.info_label.text())

        # Сдвинули одну из двух: посчитанное для прежнего места уже не то
        tool.op_seg.set_current_key("union")
        self._busy(ctx, tool, "start_boolean", lambda: self._place(ctx, peg, pos_xyz=(-60.0, 0.0, 0.0)))
        self.assertIn("запустите его ещё раз", tool.info_label.text())
        self.assertEqual([n.name for n in plate.nodes], ["Cube", "Шар", "Штырь"])
        tool.deactivate()

    def test_34_shells_follow_the_model_moved_meanwhile(self) -> None:
        """Модель делилась на оболочки, а её тем временем сдвинули: части стоят там, где стоит модель."""
        ctx, _vp, _ = self._make_ctx(add_box=False)
        plate = ctx.project.active_plate()
        pair = [trimesh.creation.box((6.0, 6.0, 6.0)) for _ in range(2)]
        pair[1].apply_translation((20.0, 0.0, 0.0))
        node = plate.add_mesh(trimesh.util.concatenate(pair), name="Пара")
        self._select(ctx, node)
        tool = RepairTool(ctx)
        tool.activate()
        self._busy(ctx, tool, "start_split_shells", lambda: self._place(ctx, node, pos_xyz=(0.0, 30.0, 0.0)))
        self.assertEqual([n.name for n in plate.nodes], ["Пара (оболочка 1)", "Пара (оболочка 2)"])
        for part in plate.nodes:
            lo, hi = part.bbox()
            self.assertAlmostEqual(float(lo[1] + hi[1]) / 2, 30.0, places=3, msg=part.name)
        tool.deactivate()

    def test_35_fill_holes_button_closes_big_holes(self) -> None:
        """«Заделать дыры» закрывает и дыру больше чем из четырёх краёв, а если закрыла не всё, так и говорит."""
        ball = trimesh.creation.icosphere(subdivisions=3, radius=10.0)

        def after_button(gone: list[int], turned: list[int]) -> tuple[trimesh.Trimesh, str]:
            faces = ball.faces.copy()
            faces[turned] = faces[turned][:, ::-1]
            mesh = trimesh.Trimesh(ball.vertices, np.delete(faces, gone, axis=0), process=False)
            ctx, _vp, _ = self._make_ctx(add_box=False)
            plate = ctx.project.active_plate()
            node = plate.add_mesh(mesh, name="Шар")
            plate.select([node.node_id], replace=True)
            tool = RepairTool(ctx)
            tool.activate()
            self._wait_job(tool.start_fill_holes())
            return node.source_mesh, tool.info_label.text()

        ends = (100, int(np.argmin(ball.vertices @ ball.vertices[100])))  # две вершины на разных сторонах шара
        first, second = (np.flatnonzero((ball.faces == v).any(axis=1)).tolist() for v in ends)  # все грани вокруг них
        self.assertGreater(min(len(first), len(second)), 4)
        for gone in (first[:1], first, first + second):
            fixed, said = after_button(gone, [])
            self.assertTrue(fixed.is_watertight and fixed.is_winding_consistent, (gone, said))
            self.assertIn("Открытые контуры заделаны", said)
            self.assertAlmostEqual(fixed.volume, ball.volume, delta=0.01 * ball.volume)
            kept = ball.vertices[np.unique(np.delete(ball.faces, gone, axis=0))]
            self.assertLessEqual(set(map(tuple, kept)), set(map(tuple, fixed.vertices)))  # вершины модели на месте

        # Рядом с дырой грань смотрит внутрь: контур не замыкается, и кнопка не делает вид, что всё закрыто
        near = np.isin(ball.faces, np.unique(ball.faces[first])).sum(axis=1) == 2
        fixed, said = after_button(first, np.flatnonzero(near)[:1].tolist())
        self.assertFalse(fixed.is_watertight)
        self.assertIn("Закрыто не всё", said)
        self.assertIn("Авторемонт", said)

    def test_36_overhangs_follow_the_model(self) -> None:
        """«Анализ нависаний»: площадь и подсветка — о том, что на столе сейчас. Чужое сообщение внизу он не перебивает."""
        ctx, vp, says = self._make_ctx()
        project, undo = ctx.project, ctx.undo_stack
        plate = project.active_plate()
        cube, ball = plate.nodes[0], self._ball(ctx)
        self._place(ctx, cube, lift_mm=5.0)  # дно, которое лежит на столе, нависанием не считается
        tool = OverhangsTool(ctx)
        tool.activate()
        both, said = tool.total_overhang_area_mm2, len(says)

        def check(what: str, want: float, *shown) -> None:
            self.qapp.processEvents()
            self.assertAlmostEqual(tool.total_overhang_area_mm2, want, places=2, msg=what)
            self.assertEqual(tool.row_area.value_label.text(), f"{want:.2f} мм²", what)
            for n in shown:
                mesh = n.placed_mesh()
                self.assertTrue(np.array_equal(
                    vp.overhang_overlays[n.node_id], ctx.engine.detect_overhangs(mesh.vertices, mesh.faces, angle_deg=45.0)
                ), what)

        check("открыли", both, cube, ball)
        undo.push(RemoveNodeCommand(project, plate.plate_id, [ball.node_id]))
        check("шар удалили", 256.0, cube)
        undo.undo()
        check("вернули", both, cube, ball)
        cube.visible = False
        project.signals.scene_changed.emit(plate.plate_id)  # так делает глазок в списке слева
        check("кубик спрятали", both - 256.0, ball)
        cube.visible = True
        project.signals.scene_changed.emit(plate.plate_id)
        check("показали", both, cube, ball)
        self._place(ctx, cube, rot_deg_xyz=(50.0, 0.0, 0.0))
        check("кубик наклонили: вниз смотрит другая грань", both, cube, ball)
        self._place(ctx, cube, scale_pct_xyz=(200.0, 100.0, 100.0))
        check("и растянули", both + 256.0, cube, ball)
        undo.undo()
        undo.undo()
        project.add_plate("Вторая")
        self.qapp.processEvents()
        self.assertEqual((tool.total_overhang_area_mm2, tool.total_overhang_faces), (0.0, 0), "на втором столе пусто")
        project.set_active_plate(plate.plate_id)
        check("вернулись", both, cube, ball)
        self.assertEqual(len(says), said, says[said:])
        tool.deactivate()
        self.assertFalse([v for v in vp.overhang_overlays.values() if v is not None])
        self._settle(ctx)

    def test_06_cut_connectors_async_and_undo(self) -> None:
        ctx, vp, _ = self._make_ctx()
        plate = ctx.project.active_plate()
        orig_id = plate.nodes[0].node_id

        tool = CutConnectorsTool(ctx)
        tool.activate()
        self.assertIn("cut_plane", vp.ghosts)

        tool.axis_seg.set_current_key("z")
        tool.conn_seg.set_current_key("pin")
        tool.conn_count_spin.setValue(2)
        tool.conn_diam_spin.set_value(3.0)
        tool.conn_height_spin.set_value(2.5)
        tool.conn_tol_spin.set_value(0.15)

        handle = tool.start_cut()
        self._wait_job(handle)

        self.assertEqual(len(plate.nodes), 2)
        self.assertIsNone(plate.get_node(orig_id))

        ctx.undo_stack.undo()
        self.assertEqual(len(plate.nodes), 1)
        self.assertIsNotNone(plate.get_node(orig_id))
        tool.deactivate()

    def test_07_boolean_union_and_difference(self) -> None:
        ctx, _vp, _ = self._make_ctx(add_box=False)
        plate = ctx.project.active_plate()
        a = plate.add_mesh(
            trimesh.creation.box((14.0, 14.0, 14.0)),
            name="BoxA",
            transform=Transform(pos_xyz=(-4.0, 0.0, 0.0)),
        )
        b = plate.add_mesh(
            trimesh.creation.box((14.0, 14.0, 14.0)),
            name="BoxB",
            transform=Transform(pos_xyz=(4.0, 0.0, 0.0)),
        )
        plate.select([a.node_id, b.node_id], replace=True)

        tool = BooleanTool(ctx)
        tool.activate()
        tool.op_seg.set_current_key("difference")

        handle = tool.start_boolean()
        self._wait_job(handle)

        self.assertEqual(len(plate.nodes), 1)
        self.assertGreater(len(plate.nodes[0].source_mesh.faces), 0)

        ctx.undo_stack.undo()
        self.assertEqual(len(plate.nodes), 2)
        tool.deactivate()

    def test_08_text_tag_standalone_and_pick(self) -> None:
        ctx, _vp, _ = self._make_ctx()
        plate = ctx.project.active_plate()
        node = plate.nodes[0]

        tool = TextTagTool(ctx)
        tool.activate()
        tool.text_edit.setText("V2")
        tool.height_spin.set_value(5.0)
        tool.depth_spin.set_value(1.0)
        tool.mode_seg.set_current_key("emboss")

        orig_faces = len(node.source_mesh.faces)
        pick = PickResult(
            hit=True,
            kind=PickKind.MODEL,
            node_id=node.node_id,
            pos_xyz=(0.0, 0.0, 16.0),
            normal_xyz=(0.0, 0.0, 1.0),
        )
        tool.on_pick(pick)
        self._wait_job(tool._active_job)
        self.assertGreater(len(node.source_mesh.faces), orig_faces)

        added = tool.place_standalone_on_bed()
        self.assertIsNotNone(added)
        self.assertEqual(len(plate.nodes), 2)
        tool.deactivate()

    def test_09_lay_flat_on_face(self) -> None:
        ctx, _vp, _ = self._make_ctx()
        plate = ctx.project.active_plate()
        node = plate.nodes[0]
        node.set_transform(Transform(pos_xyz=(5.0, 3.0, 0.0), lift_mm=8.0))

        tool = LayFlatTool(ctx)
        tool.activate()
        pick = PickResult(
            hit=True,
            kind=PickKind.MODEL,
            node_id=node.node_id,
            pos_xyz=(13.0, 3.0, 16.0),
            normal_xyz=(1.0, 0.0, 0.0),
        )
        tool.on_pick(pick)

        lo, _hi = node.bbox()
        self.assertAlmostEqual(float(lo[2]), 0.0, places=4)
        self.assertAlmostEqual(node.transform.lift_mm, 0.0, places=5)

        ctx.undo_stack.undo()
        self.assertAlmostEqual(node.transform.lift_mm, 8.0, places=5)
        tool.deactivate()

    def test_10_measure_two_clicks(self) -> None:
        ctx, vp, _ = self._make_ctx()
        tool = MeasureTool(ctx)
        tool.activate()

        p1 = PickResult(hit=True, kind=PickKind.MODEL, pos_xyz=(0.0, 0.0, 0.0))
        p2 = PickResult(hit=True, kind=PickKind.MODEL, pos_xyz=(3.0, 4.0, 12.0))
        tool.on_pick(p1)
        tool.on_hover(p2)
        tool.on_pick(p2)

        self.assertAlmostEqual(tool.last_distance_mm, 13.0, places=5)
        self.assertEqual(tool.last_delta_xyz, (3.0, 4.0, 12.0))
        self.assertIsNotNone(vp.measure_callout)
        self.assertEqual(len(vp.markers.get("measure_pts", [])), 2)
        self.assertEqual(tool.history_list.count(), 1)

        tool.deactivate()
        self.assertIsNone(vp.measure_callout)

    def test_11_repair_tool_all_ops(self) -> None:
        ctx, _vp, _ = self._make_ctx(add_box=False)
        plate = ctx.project.active_plate()

        box = trimesh.creation.box((16.0, 16.0, 16.0))
        open_box = trimesh.Trimesh(box.vertices.copy(), box.faces[:-2].copy(), process=False)
        node = plate.add_mesh(open_box, name="BrokenBox")
        plate.select([node.node_id], replace=True)

        tool = RepairTool(ctx)
        tool.activate()
        self.assertGreater(tool.last_health["open_edges"], 0)

        # 1. Async Auto-Repair
        self._wait_job(tool.start_auto_repair())
        self.assertEqual(tool.last_health["open_edges"], 0)
        self.assertTrue(tool.last_health["watertight"])

        # 2. Flip normals
        self.assertEqual((tool.last_health["inside_out"], tool.row_winding.value_label.text()), (0, "ОК"))
        self.assertTrue(tool.flip_normals())
        self.assertEqual((tool.last_health["inside_out"], tool.row_winding.value_label.text()), (1, "Наизнанку"))
        ctx.undo_stack.undo()

        # 3. Async Fill Holes
        self._wait_job(tool.start_fill_holes())

        # 4. Async Quad Remesh + Quad OBJ export
        tool.tol_spin.setValue(0.05)
        with tempfile.TemporaryDirectory() as tmpdir:
            # Кнопка пишет четырёхугольники и без Quad Remesh: сетка перестраивается только для файла
            out_obj, plain = Path(tmpdir) / "plain.obj", node.source_mesh
            self.assertIn(" 0 треугольников", tool.export_quad_obj(out_obj))
            faces = [line.split()[1:] for line in out_obj.read_text(encoding="utf-8").splitlines() if line.startswith("f ")]
            self.assertTrue(len(faces) < 10 and all(len(face) == 4 for face in faces), faces)
            self.assertIs(node.source_mesh, plain)
            self.assertIsNone(tool.export_quad_obj(Path(tmpdir) / "нет такой папки" / "a.obj"))
            self.assertIn("Ошибка экспорта", tool.info_label.text())
            # Точка внутри имени — не расширение; про незапечённую полость в файле сказано
            node.name = "Деталь (scaled_0.674)"
            node.modifier_stack = [ModifierSpec(id="h", kind=ModifierKind.HOLLOW, params={"wall_mm": 1.0})]
            with mock.patch("slicer.ui.tools.repair.repair_tool.QFileDialog.getSaveFileName") as ask:
                ask.return_value = (str(out_obj), "")
                tool.btn_export_quad.click()
            self.assertEqual(Path(ask.call_args[0][2]).name, "Деталь (scaled_0.674)_quad.obj")
            self.assertIn("o Деталь (scaled_0.674)\n", out_obj.read_text(encoding="utf-8"))
            self.assertIn("не попали", tool.info_label.text())
            node.modifier_stack = []
        self._wait_job(tool.start_quad_remesh())
        with tempfile.TemporaryDirectory() as tmpdir:
            out_obj = Path(tmpdir) / "remeshed.obj"
            summary = tool.export_quad_obj(out_obj)
            self.assertTrue(out_obj.is_file())
            self.assertIn("f ", out_obj.read_text(encoding="utf-8"))
            self.assertTrue(summary)

        # 5. Split shells + Merge back
        b1 = trimesh.creation.box((8.0, 8.0, 8.0))
        b2 = trimesh.creation.box((8.0, 8.0, 8.0))
        b2.apply_translation([25.0, 0.0, 0.0])
        combined = trimesh.util.concatenate([b1, b2])
        plate.remove_nodes([n.node_id for n in list(plate.nodes)])
        multi = plate.add_mesh(combined, name="TwoShells")
        plate.select([multi.node_id], replace=True)
        tool.analyze_selected()
        self.assertEqual(tool.last_health["shells"], 2)

        self._wait_job(tool.start_split_shells())
        self.assertEqual(len(plate.nodes), 2)

        plate.select_all()
        merged = tool.merge_selected()
        self.assertIsNotNone(merged)
        self.assertEqual(len(plate.nodes), 1)
        tool.deactivate()

    def test_12_analysis_overhangs_suction_collision_islands(self) -> None:
        ctx, vp, _ = self._make_ctx(add_box=False)
        plate = ctx.project.active_plate()

        outer = trimesh.creation.box((20.0, 20.0, 14.0))
        outer.apply_translation([0.0, 0.0, 7.0])
        inner = trimesh.creation.box((14.0, 14.0, 11.0))
        inner.apply_translation([0.0, 0.0, 5.0])
        cup = outer.difference(inner)
        if cup is None or len(cup.faces) == 0:
            cup = trimesh.creation.box((20.0, 20.0, 14.0))

        n1 = plate.add_mesh(cup, name="Cup", transform=Transform(pos_xyz=(0.0, 0.0, 0.0), lift_mm=0.0))
        n2 = plate.add_mesh(
            trimesh.creation.box((12.0, 12.0, 12.0)),
            name="Overlap",
            transform=Transform(pos_xyz=(5.0, 0.0, 0.0), lift_mm=5.0),
        )
        plate.select([n1.node_id], replace=True)

        # 1. OverhangsTool
        ov_tool = OverhangsTool(ctx)
        ov_tool.activate()
        self.assertEqual(vp.view_mode, ViewMode.OVERHANG)
        self.assertGreater(ov_tool.total_overhang_area_mm2, 0.0)
        ov_tool.angle_slider.set_value(60.0)
        self.assertEqual(vp.overhang_angle, 60.0)
        ov_tool.deactivate()
        self.assertEqual(vp.view_mode, ViewMode.SOLID)

        # 2. CollisionTool
        col_tool = CollisionTool(ctx)
        col_tool.activate()
        self.assertGreaterEqual(len(col_tool.pairs), 1)
        self.assertIn(n1.node_id, vp.colliding_nodes)
        self.assertIn(n2.node_id, vp.colliding_nodes)
        col_tool.focus_pair(0)
        self.assertGreaterEqual(len(vp.fit_calls), 1)
        col_tool.deactivate()
        self.assertEqual(len(vp.colliding_nodes), 0)

        # 3. SuctionTool (async)
        suc_tool = SuctionTool(ctx)
        suc_tool.activate()
        suc_tool.voxel_spin.set_value(0.8)
        self._wait_job(suc_tool.start_scan())
        if suc_tool.hits:
            suc_tool.focus_hit(0)
            self.assertIsNotNone(vp.clip_z)
            self.assertGreaterEqual(len(vp.markers.get("suction_cups", [])), 1)
        suc_tool.deactivate()

        # 4. IslandsTool (layer nav + async support all)
        dummy_layers = [
            EncodedLayer(layer_index=i, z_mm=(i + 1) * 0.05, crop=(0, 0, 0, 0), data_zlib=b"")
            for i in range(10)
        ]
        islands = [
            IslandHit(layer_index=2, z_mm=5.0, centroid_xy_mm=(5.0, 0.0), area_mm2=1.2, pixel_count=20, id="i1"),
            IslandHit(layer_index=6, z_mm=10.5, centroid_xy_mm=(-4.0, 1.0), area_mm2=0.8, pixel_count=12, id="i2"),
            IslandHit(
                layer_index=8, z_mm=12.0, centroid_xy_mm=(7.0, 3.0), area_mm2=0.01, pixel_count=9, id="i3", float_mm=0.1
            ),
        ]
        stack = SliceStack(layers=dummy_layers, res_xy=(512, 512), pixel_mm=(0.05, 0.05), islands=islands)
        ctx.project.set_slice_stack(plate.plate_id, stack)

        isl_tool = IslandsTool(ctx)
        isl_tool.activate()
        # Крошка, которая сама срастётся с деталью, посчитана, но не показана и не подпирается
        self.assertEqual(isl_tool.tree.topLevelItemCount(), 2)
        self.assertEqual(isl_tool.row_total.value_label.text(), "3")
        self.assertEqual(isl_tool.row_danger.value_label.text(), "2")
        self.assertEqual(isl_tool.btn_support_all.text(), "Подпереть опасные (2)")
        isl_tool.cb_small.setChecked(True)
        self.assertEqual(isl_tool.tree.topLevelItemCount(), 3)
        self.assertEqual(isl_tool.btn_support_all.text(), "Подпереть все (3)")
        isl_tool.cb_small.setChecked(False)
        self.assertEqual(isl_tool.tree.topLevelItemCount(), 2)
        self.assertEqual(vp.clip_z, 5.0)
        self.assertEqual(len(vp.markers.get("islands", [])), 1)

        isl_tool.next_layer()
        self.assertEqual(vp.clip_z, 10.5)
        isl_tool.prev_layer()
        self.assertEqual(vp.clip_z, 5.0)

        handle = isl_tool.start_support_all()
        self._wait_job(handle)
        total_support_nodes = sum(len(nd.supports.nodes) for nd in plate.nodes)
        self.assertGreaterEqual(total_support_nodes, 4, "Support all islands should populate SupportGraph nodes")
        self.assertTrue(ctx.undo_stack.can_undo)
        isl_tool.deactivate()


if __name__ == "__main__":
    unittest.main(verbosity=2)
