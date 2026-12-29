"""Headless Qt tests for the Support Tool Suite and ToolRegistry."""
from __future__ import annotations

import math
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import trimesh
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from slicer.engine.dispatcher import EngineDispatcher
from slicer.engine.jobs import JobManager
from slicer.engine.support_builder import add_tree_and_pillar_braces, build_graph_mesh
from slicer.model.contracts import (
    ModifierKind,
    ModifierSpec,
    RaftConfig,
    SupportComplexity,
    SupportEdge,
    SupportEdgeKind,
    SupportGraph,
    SupportNode,
    SupportNodeKind,
    SupportProfile,
    Transform,
)
from slicer.model.profiles import ProfileStore
from slicer.model.scene import Project
from slicer.model.undo import CommandStack, RemoveNodeCommand, TransformCommand
from slicer.ui.tools.registry import CANONICAL_TOOL_IDS, ToolRegistry
from slicer.ui.tools.supports import (
    SUPPORT_TOOLS,
    RaftTool,
    SupportCenterTool,
    SupportProfileBox,
    SupportsAutoTool,
    SupportsBatchTool,
    SupportsBraceTool,
    SupportsEditTool,
    SupportsMagicTool,
    SupportsManualTool,
    SupportsMirrorTool,
    SupportsTreeTool,
)
from slicer.ui.tools.supports._common import clear_braces_in_graph, contact_spots, node_mesh_arrays, split_supports
from slicer.ui.tools.tool_base import ToolContext, ToolHost
from slicer.ui.viewport.interface import GizmoMode, PickKind, PickResult, ViewportSignals


# ---------------------------------------------------------------------------
# Lightweight Mock ViewportController (records ghost meshes, rings, markers)
# ---------------------------------------------------------------------------


class _MockViewport:
    def __init__(self) -> None:
        self._signals = ViewportSignals()
        self.gizmo_mode: GizmoMode = GizmoMode.NONE
        self.ghosts: dict[str, tuple[np.ndarray | None, np.ndarray | None]] = {}
        self.rings: dict[str, tuple[list, list]] = {}
        self.colors: dict[str, tuple[float, ...]] = {}  # каким цветом нарисовано каждое из них
        self.markers: dict[str, list] = {}
        self.selected: tuple[str, set[str]] = ("", set())  # узлы выбранных опор: модель и имена
        self.sync_count: int = 0

    @property
    def signals(self) -> ViewportSignals:
        return self._signals

    def sync_plate(self, plate) -> None:
        self.sync_count += 1

    def request_render(self) -> None:
        pass

    def set_gizmo_mode(self, mode: GizmoMode) -> None:
        self.gizmo_mode = mode

    def set_selected_supports(self, node_id: str, sub_ids) -> None:
        self.selected = (node_id, set(sub_ids))

    def set_ghost_mesh(self, key: str, verts, faces, color_rgba=(0.13, 0.78, 0.91, 0.35)) -> None:
        if verts is None or faces is None:
            self.ghosts.pop(key, None)
        else:
            self.ghosts[key] = (verts, faces)
            self.colors[key] = tuple(color_rgba)

    def set_rings(self, key: str, centers_xyz, radii_mm, color_rgba=(0.96, 0.62, 0.04, 0.9)) -> None:
        if not centers_xyz:
            self.rings.pop(key, None)
        else:
            self.rings[key] = (list(centers_xyz), list(radii_mm))
            self.colors[key] = tuple(color_rgba)

    def set_markers(self, group: str, points_xyz, color_rgba=(1.0, 0.18, 0.39, 1.0), size_px=8.0) -> None:
        if not points_xyz:
            self.markers.pop(group, None)
        else:
            self.markers[group] = list(points_xyz)
            self.colors[group] = tuple(color_rgba)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


def _make_sample_graph() -> SupportGraph:
    """Two vertical pillars standing on a 1.0 mm raft, tall enough for bracing."""
    nodes = [
        SupportNode(id="tip_0", pos=(-3.0, 0.0, 14.0), kind=SupportNodeKind.TIP, normal=(0.0, 0.0, -1.0)),
        SupportNode(id="neck_0", pos=(-3.0, 0.0, 12.0), kind=SupportNodeKind.JOINT, normal=(0.0, 0.0, -1.0)),
        SupportNode(id="foot_0", pos=(-3.0, 0.0, 1.0), kind=SupportNodeKind.FOOT, normal=(0.0, 0.0, -1.0)),
        SupportNode(id="tip_1", pos=(3.0, 0.0, 14.0), kind=SupportNodeKind.TIP, normal=(0.0, 0.0, -1.0)),
        SupportNode(id="neck_1", pos=(3.0, 0.0, 12.0), kind=SupportNodeKind.JOINT, normal=(0.0, 0.0, -1.0)),
        SupportNode(id="foot_1", pos=(3.0, 0.0, 1.0), kind=SupportNodeKind.FOOT, normal=(0.0, 0.0, -1.0)),
    ]
    edges = [
        SupportEdge(a="tip_0", b="neck_0", d_start=0.4, d_end=1.0, kind=SupportEdgeKind.TOP, id="e_top_0"),
        SupportEdge(a="neck_0", b="foot_0", d_start=1.0, d_end=1.2, kind=SupportEdgeKind.MID, id="e_mid_0"),
        SupportEdge(a="tip_1", b="neck_1", d_start=0.4, d_end=1.0, kind=SupportEdgeKind.TOP, id="e_top_1"),
        SupportEdge(a="neck_1", b="foot_1", d_start=1.0, d_end=1.2, kind=SupportEdgeKind.MID, id="e_mid_1"),
    ]
    return SupportGraph(nodes=nodes, edges=edges, raft=RaftConfig(enabled=True, shape="skate", thickness_mm=1.0))


def _make_context(lift_mm: float = 0.0) -> tuple[ToolContext, Project, _MockViewport, JobManager, list[str]]:
    project = Project(name="TestProject")
    box = trimesh.creation.box(extents=(12.0, 12.0, 12.0))
    node = project.active_plate().add_mesh(box, name="Cube", transform=Transform(lift_mm=lift_mm))
    project.active_plate().select([node.node_id])

    vp = _MockViewport()
    engine = EngineDispatcher(force_python=True)
    jm = JobManager(compute_threads=1)
    undo = CommandStack()
    statuses: list[str] = []

    ctx = ToolContext(
        project=project,
        viewport=vp,  # type: ignore[arg-type]
        engine=engine,
        job_manager=jm,
        undo_stack=undo,
        status_cb=lambda msg, _ms: statuses.append(msg),
    )
    return ctx, project, vp, jm, statuses


def _wait_for_job(app: QApplication, jm: JobManager, handle, timeout_ms: int = 20000) -> None:
    if handle is not None:
        assert handle.wait(timeout_ms / 1000.0), "Background job timed out"
    jm.wait_for_done(timeout_ms)
    # Pump Qt event loop so queued worker->UI signals deliver
    for _ in range(15):
        app.processEvents()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_tool_registry_and_instantiation() -> None:
    app = _ensure_qapp()
    ctx, _proj, _vp, jm, _statuses = _make_context()

    reg = ToolRegistry()
    assert len(CANONICAL_TOOL_IDS) == 24
    # All 10 support tools must be registered directly
    for tid in SUPPORT_TOOLS:
        assert tid in CANONICAL_TOOL_IDS
        assert reg.has(tid), f"Missing support tool {tid} in ToolRegistry"
        assert tid in reg

    host = ToolHost()
    registered = reg.register_all_into(host, ctx)
    for tid in SUPPORT_TOOLS:
        assert tid in registered
        tool = host.activate_tool(tid)
        assert tool is not None and tool.is_active
        app.processEvents()
    host.deactivate_current()
    jm.wait_for_done()


def test_support_profile_box_crud_and_json() -> None:
    _ensure_qapp()
    ctx, proj, _vp, _jm, _statuses = _make_context()

    with tempfile.TemporaryDirectory() as td:
        store = ProfileStore(root_dir=Path(td), seed_builtins=True)
        box = SupportProfileBox(profile_store=store, project=proj)

        # Tier switch Light / Medium / Heavy
        box.select_profile("Лёгкий")
        assert box.current_profile().name == "Лёгкий"
        assert not box.is_modified()
        assert not box.btn_delete.isEnabled()

        # Modify parameter -> modified ✎ badge appears
        edited = box.current_profile()
        edited.tip_d = 0.55
        box.update_live_profile(edited)
        assert box.is_modified()
        assert not box._modified_badge.isHidden()

        # Complexity segmented toggle
        box.set_complexity(SupportComplexity.PRO)
        assert box.complexity() == SupportComplexity.PRO

        # Copy / Rename / Export / Import / Delete
        copied = box.copy_profile("Кастомный тест")
        assert copied.name == "Кастомный тест"
        assert box.btn_delete.isEnabled()

        renamed = box.rename_profile("Кастомный переим")
        assert renamed.name == "Кастомный переим"

        json_path = Path(td) / "exported_support.json"
        box.export_profile_json(json_path)
        assert json_path.is_file()

        assert box.delete_current_profile() is True
        assert box.current_profile().name != "Кастомный переим"

        imported = box.import_profile_json(json_path)
        assert imported.name == "Кастомный переим"
        assert abs(imported.tip_d - 0.55) < 1e-6

        # Reset built-in
        box.select_profile("Тяжёлый")
        p_heavy = box.current_profile()
        p_heavy.tip_d = 0.99
        box.update_live_profile(p_heavy)
        assert box.is_modified()
        restored = box.reset_current_profile()
        assert abs(restored.tip_d - 0.6) < 1e-6
        assert not box.is_modified()


def test_support_center_8_tabs_and_schematics() -> None:
    app = _ensure_qapp()
    ctx, proj, _vp, _jm, _statuses = _make_context()

    with tempfile.TemporaryDirectory() as td:
        store = ProfileStore(root_dir=Path(td), seed_builtins=True)
        center = SupportCenterTool(ctx, profile_store=store)
        center.activate()
        assert center.tabs.count() == 8

        # Switch tip shape to sphere & raft shape to cross_grid
        center.tip_shape_seg.set_current_key("sphere", emit=True)
        center.raft_shape_seg.set_current_key("cross_grid", emit=True)
        center.sp_tip_d.set_value(0.45, emit=True)

        prof = center.read_profile()
        assert prof.tip_shape == "sphere"
        assert prof.raft_shape == "cross_grid"
        assert abs(prof.tip_d - 0.45) < 1e-6
        assert proj.support_profile.tip_shape == "sphere"

        # Render all 8 schematic widgets cleanly in offscreen mode
        for i in range(center.tabs.count()):
            center.tabs.setCurrentIndex(i)
            center._schematics[i].grab()
            app.processEvents()

        center.apply()
        assert not center.profile_box.is_modified()


def test_manual_tool_ghost_rings_and_auto_lift() -> None:
    _ensure_qapp()
    ctx, proj, vp, _jm, _statuses = _make_context(lift_mm=0.0)
    node = proj.active_plate().nodes[0]
    assert node.bbox()[0][2] < 0.1  # starts on bed

    tool = SupportsManualTool(ctx)
    tool.activate()

    # Hover produces ghost mesh and spacing rings
    hover_pick = _under(node, 0.0, 0.0)
    tool.on_hover(hover_pick)
    assert "manual_support_ghost" in vp.ghosts
    assert "manual_support_rings" in vp.rings

    # First click auto-lifts the bed-level model and adds a support via SupportsCommand
    tool.on_pick(hover_pick)
    assert node.transform.lift_mm >= 3.0
    assert not node.supports.is_empty()
    assert ctx.undo_stack.can_undo

    # Test Mini support placement too
    tool.set_support_type("mini")
    tool.on_pick(_under(node, 2.0, 2.0))
    assert any(str(e.kind) == "mini" for e in node.supports.edges)

    # Мини-опора, под которой далеко ничего нет, не ставится (раньше повисала в воздухе)
    n_before = len(node.supports.nodes)
    far_pick = PickResult(
        hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(60.0, 60.0, 40.0), normal_xyz=(0.0, 0.0, -1.0)
    )
    tool.on_pick(far_pick)
    assert len(node.supports.nodes) == n_before

    # Отказ на модели, стоящей на столе: она не поднимается, история не меняется
    tool.set_support_type("adaptive")
    ctx2, proj2, _vp2, _jm2, _st2 = _make_context(lift_mm=0.0)
    node2 = proj2.active_plate().nodes[0]
    tool2 = SupportsManualTool(ctx2)
    tool2.activate()
    tool2.on_pick(
        PickResult(hit=True, kind=PickKind.MODEL, node_id=node2.node_id, pos_xyz=(0, 0, 12.0), normal_xyz=(0, 0, 1.0))
    )
    assert "смотрит вверх" in _st2[-1], _st2[-1]
    assert node2.transform.lift_mm == 0.0 and node2.supports.is_empty()
    assert not ctx2.undo_stack.can_undo
    tool2.deactivate()

    tool.deactivate()
    assert "manual_support_ghost" not in vp.ghosts
    assert "manual_support_rings" not in vp.rings


def _tint(vp: _MockViewport, key: str) -> str:
    r, g, b = vp.colors[key][:3]
    return "красный" if g < 0.4 else "оранжевый" if r > b else "синий"


def _under(node, x: float, y: float) -> PickResult:
    """Щелчок снизу по плоскому дну модели."""
    z = float(node.bbox()[0][2])
    return PickResult(hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(x, y, z), normal_xyz=(0.0, 0.0, -1.0))


def test_manual_tool_warns_inside_circle() -> None:
    """Внутрь чужого круга опору ставят, но программа предупреждает: опора под курсором оранжевая, внизу расстояние.
    На самом контуре и снаружи она синяя, а где поставить нельзя, красная и с причиной."""
    _ensure_qapp()
    ghost, ring = "manual_support_ghost", "manual_support_rings"
    for stype in ("adaptive", "vertical", "tilted", "tree"):
        ctx, proj, vp, _jm, says = _make_context(lift_mm=20.0)
        node = proj.active_plate().nodes[0]
        tool = SupportsManualTool(ctx)
        tool.activate()
        tool.set_support_type(stype)
        tool.sp_ring_r.set_value(3.0, emit=True)

        def tips() -> list[tuple]:
            return [n.pos for n in node.supports.nodes if str(n.kind) == "tip"]

        tool.on_hover(_under(node, -4.0, 0.0))
        assert _tint(vp, ghost) == "синий" and _tint(vp, ring) == "синий", stype
        tool.on_pick(_under(node, -4.0, 0.0))
        assert len(tips()) == 1 and "меньше радиуса" not in says[-1], (stype, says[-1])

        for x, want in ((-1.0, "синий"), (-1.03, "синий"), (-1.2, "оранжевый"), (-3.5, "оранжевый"), (2.0, "синий")):
            tool._quiet_until = 0.0  # сообщение о прошлом щелчке висит несколько секунд, тут ждать некогда
            tool.on_hover(_under(node, x, 0.0))
            assert _tint(vp, ghost) == want, (stype, x, _tint(vp, ghost))
            assert ("меньше радиуса 3.0" in says[-1]) == (want == "оранжевый"), (stype, x, says[-1])
            assert len(tips()) == 1  # от наведения ничего не ставится

        tool._quiet_until = 0.0
        tool.on_hover(_under(node, -2.5, 0.0))
        assert "1.5 мм" in says[-1], says[-1]
        tool.on_pick(_under(node, -2.5, 0.0))
        assert len(tips()) == 2 and "1.5 мм" in says[-1] and "меньше радиуса 3.0" in says[-1], (stype, says[-1])
        # и мышь, сдвинувшись на точку, предупреждение сразу не стирает
        said = says[-1]
        tool.on_hover(_under(node, 5.0, 5.0))
        assert says[-1] == said, says[-1]
        tool.deactivate()

    # Круг у соседней опоры того же размера, что и у новой: число в настройке и круги на экране совпадают
    shown = [r for key, (_c, radii) in vp.rings.items() if key.startswith("manual_support") for r in radii]
    assert not shown, "после закрытия инструмента круги остались"
    tool.activate()
    tool.on_hover(_under(node, -1.0, 0.0))
    shown = [r for key, (_c, radii) in vp.rings.items() if key.startswith("manual_support") for r in radii]
    assert len(shown) == 3 and set(shown) == {tool.sp_ring_r.value()}, shown
    # Выделен круг той опоры, к которой подошли слишком близко, а та, что стоит ровно на контуре, показана спокойно
    where = {end: round(vp.rings["manual_support_rings" + end][0][0][0], 3) for end in ("", "_near", "_over")}
    assert where == {"": -1.0, "_near": -4.0, "_over": -2.5}, where
    assert _tint(vp, "manual_support_rings_over") == "оранжевый" and _tint(vp, "manual_support_rings_near") == "синий"


def test_supports_waiting_for_rebuild_are_counted_where_they_went() -> None:
    """Модель наклонили, новые опоры ещё считаются: соседями служат прежние, но уже на новом месте модели."""
    _ensure_qapp()
    ctx, proj, _vp, _jm, _says = _make_context(lift_mm=20.0)
    node = proj.active_plate().nodes[0]
    tool = SupportsManualTool(ctx)
    tool.activate()
    tool.on_pick(_under(node, -4.0, 1.0))
    old, was = contact_spots(node), node.world_matrix_f64()
    assert np.allclose(old, [(-4.0, 1.0, 20.0)])
    node.set_transform(replace(node.transform, rot_deg_xyz=(35.0, 0.0, 0.0)))
    turn = node.world_matrix_f64() @ np.linalg.inv(was)
    want = old @ turn[:3, :3].T + turn[:3, 3]
    assert node.supports_delta() is not None and np.linalg.norm(want - old) > 1.0
    assert np.allclose(contact_spots(node), want, atol=1e-6), (contact_spots(node), want)
    assert [n.pos for n in node.supports.nodes if str(n.kind) == "tip"] == [tuple(old[0])], "сами опоры ждут перестройки"


def test_manual_tool_shows_where_support_cannot_stand() -> None:
    """Красным и с причиной показано место, куда щелчок опору не поставит, и наоборот: предпросмотр не обещает лишнего."""
    _ensure_qapp()
    ghost = "manual_support_ghost"
    ctx, proj, vp, _jm, says = _make_context(lift_mm=20.0)
    shelf = trimesh.util.concatenate(
        [trimesh.creation.box((12.0, 12.0, 4.0)), trimesh.creation.box((12.0, 12.0, 4.0)), trimesh.creation.box((2.0, 12.0, 9.0))]
    )  # две полки со щелью 0,4 мм и стенка сбоку
    shelf.vertices[8:16] += (0.0, 0.0, 4.4)
    shelf.vertices[16:24] += (6.5, 0.0, 2.2)
    node = proj.active_plate().add_mesh(shelf, name="Полки", transform=Transform(lift_mm=20.0))
    low = float(node.bbox()[0][2])
    tool = SupportsManualTool(ctx)
    tool.activate()
    in_gap = PickResult(
        hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(0.0, 0.0, low + 2.65), normal_xyz=(0.0, 0.0, -1.0)
    )
    for stype in ("adaptive", "vertical", "tilted", "tree"):
        tool.set_support_type(stype)
        tool._quiet_until = 0.0
        tool.on_hover(in_gap)
        assert _tint(vp, ghost) == "красный" and "не поставить" in says[-1], (stype, says[-1])
        why = says[-1]
        tool.on_pick(in_gap)
        assert node.supports.is_empty() and says[-1] == why, (stype, why, says[-1])
    tool.set_support_type("mini")  # до стола мини-опоре не достать
    tool._quiet_until = 0.0
    tool.on_hover(_under(node, 0.0, 0.0))
    assert _tint(vp, ghost) == "красный" and "мини-опора достаёт" in says[-1], says[-1]
    tool.on_pick(_under(node, 0.0, 0.0))
    assert node.supports.is_empty()

    # закреплённую модель щелчок не трогает
    tool.set_support_type("adaptive")
    node.locked = True
    tool._quiet_until = 0.0
    tool.on_hover(_under(node, 0.0, 0.0))
    assert _tint(vp, ghost) == "красный" and "закреплена" in says[-1], says[-1]
    tool.on_pick(_under(node, 0.0, 0.0))
    assert node.supports.is_empty()
    node.locked = False

    # дренажное отверстие в дне первой полки: под ним опереться не на что, рядом с ним можно
    node.modifier_stack = [
        ModifierSpec(id="d1", kind=ModifierKind.HOLE, params={"pos_xyz": [-3.0, 0.0, low], "normal_xyz": [0.0, 0.0, -1.0], "diameter_mm": 4.0})
    ]
    for x, free in ((-3.0, False), (3.0, True)):
        tool._quiet_until = 0.0
        tool.on_hover(_under(node, x, 0.0))
        assert _tint(vp, ghost) == ("синий" if free else "красный") and ("дренажное отверстие" in says[-1]) != free, (x, says[-1])
        tool.on_pick(_under(node, x, 0.0))
        assert node.supports.is_empty() != free, (x, says[-1])

    # модель лежит на столе: щелчок её поднимет, поэтому место годное, хотя сейчас под ним нет и миллиметра
    ctx, proj, vp, _jm, says = _make_context(lift_mm=0.0)
    node = proj.active_plate().nodes[0]
    tool = SupportsManualTool(ctx)
    tool.activate()
    tool.on_hover(_under(node, 0.0, 0.0))
    assert _tint(vp, ghost) == "синий" and "поднимет модель" in says[-1], says[-1]
    tool.on_pick(_under(node, 0.0, 0.0))
    assert node.transform.lift_mm >= 3.0 and not node.supports.is_empty()
    ctx.undo_stack.undo()
    assert node.supports.is_empty() and node.transform.lift_mm == 0.0
    # отказ модель не поднимает, и отменять после него нечего
    top = replace(_under(node, 0.0, 0.0), pos_xyz=(0.0, 0.0, float(node.bbox()[1][2])), normal_xyz=(0.0, 0.0, 1.0))
    tool._quiet_until = 0.0
    tool.on_hover(top)
    assert _tint(vp, ghost) == "красный" and "смотрит вверх" in says[-1], says[-1]
    tool.on_pick(top)
    assert "смотрит вверх" in says[-1] and node.transform.lift_mm == 0.0 and not ctx.undo_stack.can_undo, says[-1]
    tool.cb_auto_lift.setChecked(False)
    tool._quiet_until = 0.0
    tool.on_hover(_under(node, 0.0, 0.0))
    assert _tint(vp, ghost) == "красный", says[-1]


def test_preview_is_the_support_itself() -> None:
    """Под курсором нарисована ровно та опора, которую поставит щелчок."""
    _ensure_qapp()
    ghost = "manual_support_ghost"
    for stype in ("adaptive", "vertical", "tilted", "mini"):
        ctx, proj, vp, _jm, _says = _make_context(lift_mm=20.0 if stype != "mini" else 4.0)
        node = proj.active_plate().nodes[0]
        tool = SupportsManualTool(ctx)
        tool.activate()
        tool.set_support_type(stype)
        at = PickResult(
            hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(1.0, 2.0, float(node.bbox()[0][2])), normal_xyz=(0.3, 0.0, -0.954)
        )
        tool.on_hover(at)
        shown = vp.ghosts[ghost][0]
        tool.on_pick(at)
        mesh = build_graph_mesh(node.supports, tool.effective_profile(), include_raft=False)
        assert shown.shape == mesh.vertices.shape and np.abs(shown - mesh.vertices).max() < 1e-4, stype


def test_edit_tool_warns_inside_circle() -> None:
    """В «Правке» то же правило: кончик, который ведут внутрь чужого круга, оранжевый, и об этом написано."""
    _ensure_qapp()
    ctx, proj, vp, _jm, says = _make_context(lift_mm=20.0)
    node = proj.active_plate().nodes[0]
    hand = SupportsManualTool(ctx)
    hand.activate()
    for x in (-5.0, 5.0):
        hand.on_pick(_under(node, x, 0.0))
    hand.deactivate()
    moved = next(n.id for n in node.supports.nodes if str(n.kind) == "tip" and n.pos[0] > 0)

    tool = SupportsEditTool(ctx)
    tool.activate()
    start = PickResult(hit=True, kind=PickKind.SUPPORT_NODE, node_id=node.node_id, sub_id=moved)
    warning = "1.5 мм, меньше радиуса 3.0 мм"
    for x, close in ((4.0, False), (1.0, False), (-3.5, True), (-2.0, False), (-3.5, True)):  # самой себе она не соседка
        tool.on_drag(start, _under(node, x, 0.0))
        assert _tint(vp, "support_edit_drag") == ("оранжевый" if close else "синий"), x
        assert (warning in says[-1]) == close, (x, says[-1])
    tool.on_drag_end(start, _under(node, -3.5, 0.0))
    assert "переставлена" in says[-1] and warning in says[-1], says[-1]
    (now,) = tool.selected_ids
    assert abs(node.supports.node_map()[now].pos[0] + 3.5) < 1e-6  # поставить всё равно можно
    ctx.undo_stack.undo()
    assert abs(node.supports.node_map()[moved].pos[0] - 5.0) < 1e-6
    tool.deactivate()


def test_batch_tool_keeps_radius_from_existing() -> None:
    """«Область» не ставит новые опоры внутрь кругов уже стоящих и заполняет место сразу за кругом."""
    app = _ensure_qapp()
    ctx, proj, _vp, jm, _says = _make_context(lift_mm=20.0)
    flat = trimesh.creation.box((30.0, 30.0, 4.0))
    for _ in range(4):
        flat = flat.subdivide()  # мелкие грани: мест для опор с запасом
    node = proj.active_plate().add_mesh(flat, name="Плита", transform=Transform(lift_mm=20.0))
    hand = SupportsManualTool(ctx)
    hand.activate()
    for x, y in ((1.3, 0.7), (-9.0, 4.0)):
        hand.on_pick(_under(node, x, y))
    hand.deactivate()

    tool = SupportsBatchTool(ctx)
    tool.activate()
    tool.sp_spacing.set_value(3.0, emit=False)
    _wait_for_job(app, jm, tool.generate_region_preview(node_id=node.node_id, world_xy_bounds=(-15.0, -15.0, 15.0, 15.0)))
    tool.apply()
    tips = np.array([n.pos for n in node.supports.nodes if str(n.kind) == "tip"])
    old, new = tips[:2], tips[2:]
    gap = np.linalg.norm(new[:, None] - old[None], axis=2).min(axis=0)
    assert len(new) > 40, len(new)
    assert gap.min() >= 2.95 and gap.max() < 3.6, gap


def _hold(node, sub_id: str) -> PickResult:
    """Нажали мышью на узел или связь опоры."""
    kind = PickKind.SUPPORT_NODE if sub_id in node.supports.node_map() else PickKind.SUPPORT_EDGE
    return PickResult(hit=True, kind=kind, node_id=node.node_id, sub_id=sub_id)


def _touching(graph: SupportGraph) -> list[SupportNode]:
    return [n for n in graph.nodes if str(n.kind) == "tip" and n.normal[2] <= 0.5]


def test_edit_tool_moves_support_by_manual_rules() -> None:
    """Опора, которую ведут мышью, до отпускания стоит на месте. Новое место показывает полупрозрачная: ровно та,
    что потом встанет. Вид и диаметры у неё прежние, соседние опоры не трогаются."""
    _ensure_qapp()
    for stype, size in (("adaptive", {}), ("vertical", {}), ("mini", {"mini_d": 0.8}), ("adaptive", {"tip_d": 0.9, "pillar_d": 2.1, "pillar_bottom_d": 2.6})):
        ctx, proj, vp, _jm, says = _make_context(lift_mm=5.0)
        node = proj.active_plate().nodes[0]
        plain = proj.support_profile
        proj.support_profile = replace(plain, **size)
        hand = SupportsManualTool(ctx)
        hand.activate()
        hand.set_support_type(stype)
        for x in (-4.0, 4.0):
            hand.on_pick(_under(node, x, 0.0))
        hand.deactivate()
        proj.support_profile = plain
        start = node.supports
        other, taken = sorted(_touching(start), key=lambda n: n.pos[0])
        sizes = lambda g, tip: sorted(  # noqa: E731
            (str(e.kind), e.d_start, e.d_end) for e in split_supports(g, {tip})[1].edges
        )

        tool = SupportsEditTool(ctx)
        tool.activate()
        for held in (taken.id, *(e.id for e in start.edges if taken.id in (e.a, e.b))):  # за кончик или за стойку
            for x, y in ((3.0, 2.0), (1.0, 3.0), (2.0, -3.0)):
                tool.on_drag(_hold(node, held), _under(node, x, y))
                assert node.supports is start, "пока ведут, модель не меняется"
            shown = vp.ghosts["support_edit_drag"][0]
            assert vp.markers["support_edit_drag"] == [(2.0, -3.0, 5.0)]
            tool.on_drag_end(_hold(node, held), _under(node, 2.0, -3.0))
            assert "support_edit_drag" not in vp.ghosts and "support_edit_drag" not in vp.markers
            (now,) = tool.selected_ids
            rest, own = split_supports(node.supports, {now})
            mesh = build_graph_mesh(own, plain, include_raft=False)
            assert shown.shape == mesh.vertices.shape and np.abs(shown - mesh.vertices).max() < 1e-4, stype
            assert own.node_map()[now].pos == (2.0, -3.0, 5.0) and now.startswith("m"), (stype, now)
            assert sizes(node.supports, now) == sizes(start, taken.id), (stype, sizes(node.supports, now))
            assert rest == split_supports(start, {taken.id})[0], "соседняя опора не тронута"
            assert "переставлена" in says[-1], says[-1]
            ctx.undo_stack.undo()
            assert node.supports == start
            start = node.supports
        tool.deactivate()


def test_edit_tool_keeps_the_head_straight_or_tilted() -> None:
    """На наклонной поверхности отвесная опора и после переноса отвесная, а «Адаптивная» снова наклоняет наконечник."""
    _ensure_qapp()
    for stype in ("adaptive", "vertical"):
        ctx, proj, _vp, _jm, _says = _make_context()
        plate = proj.active_plate()
        plate.remove_nodes([n.node_id for n in plate.nodes])
        node = plate.add_mesh(trimesh.creation.icosphere(subdivisions=4, radius=10.0), name="Шар", transform=Transform(lift_mm=20.0))
        plate.select([node.node_id])
        spot = lambda x, y: PickResult(  # noqa: E731
            hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(x, y, 30.0 - math.sqrt(100.0 - x * x - y * y)),
            normal_xyz=(x / 10.0, y / 10.0, -math.sqrt(100.0 - x * x - y * y) / 10.0),
        )
        hand = SupportsManualTool(ctx)
        hand.activate()
        hand.set_support_type(stype)
        hand.on_pick(spot(4.0, 0.0))
        hand.deactivate()
        away = lambda: max(math.dist(n.pos[:2], _touching(node.supports)[0].pos[:2]) for n in node.supports.nodes)  # noqa: E731
        assert (away() > 0.5) == (stype == "adaptive"), (stype, away())
        tool = SupportsEditTool(ctx)
        tool.activate()
        tip = _touching(node.supports)[0]
        tool.on_drag(_hold(node, tip.id), spot(-2.0, 5.0))
        tool.on_drag_end(_hold(node, tip.id), spot(-2.0, 5.0))
        assert math.dist(_touching(node.supports)[0].pos, spot(-2.0, 5.0).pos_xyz) < 1e-6
        assert (away() > 0.5) == (stype == "adaptive"), (stype, away())
        tool.deactivate()


def test_edit_tool_keeps_support_where_it_was() -> None:
    """Где опоре не встать, она остаётся на месте, и внизу написано почему."""
    _ensure_qapp()
    ctx, proj, vp, _jm, says = _make_context()
    plate = proj.active_plate()
    node = plate.nodes[0]
    wall = trimesh.creation.box((2.0, 20.0, 15.0), trimesh.transformations.translation_matrix((8.0, 0.0, 7.5)))
    lid = trimesh.creation.box((12.0, 12.0, 4.0), trimesh.transformations.translation_matrix((0.0, 0.0, 22.0)))
    plate.remove_nodes([node.node_id])
    node = plate.add_mesh(trimesh.util.concatenate([wall, lid]), name="Плита и стенка")
    plate.select([node.node_id])
    node.set_transform(Transform())
    mid = node.placed_mesh().bounds.mean(axis=0)
    under = lambda x, y: PickResult(  # noqa: E731
        hit=True, kind=PickKind.MODEL, node_id=node.node_id, pos_xyz=(x, y, 20.0), normal_xyz=(0.0, 0.0, -1.0)
    )
    lid_x = float(node.placed_mesh().bounds[0][0]) + 6.0
    hand = SupportsManualTool(ctx)
    hand.activate()
    hand.cb_auto_lift.setChecked(False)  # стенка стоит на столе
    hand.on_pick(under(lid_x, float(mid[1])))
    hand.deactivate()
    start = node.supports
    at = {str(n.kind): n for n in start.nodes}
    assert set(at) == {"tip", "joint", "foot"}, at

    tool = SupportsEditTool(ctx)
    tool.activate()
    top = replace(under(lid_x, 0.0), pos_xyz=(lid_x, 0.0, 24.0), normal_xyz=(0.0, 0.0, 1.0))
    bed = PickResult(hit=True, kind=PickKind.BED, pos_xyz=(lid_x + 40.0, float(mid[1]), 0.0))
    for held, to, why in (
        ("tip", top, "смотрит вверх"),
        ("tip", bed, "по своей модели"),
        ("tip", replace(under(lid_x, 0.0), node_id="чужая"), "по своей модели"),
        ("tip", PickResult(), "по своей модели"),
        ("foot", bed, "сквозь модель"),
        ("foot", under(lid_x, 0.0), "только по столу"),
    ):
        tool.on_drag(_hold(node, at[held].id), to)
        assert why in says[-1] and "не встанет" in says[-1], (held, says[-1])
        assert "support_edit_drag" not in vp.ghosts
        assert not to.hit or _tint(vp, "support_edit_drag") == "красный"
        tool.on_drag_end(_hold(node, at[held].id), to)
        assert node.supports is start and "осталась на месте" in says[-1] and why in says[-1], (held, says[-1])
        assert "support_edit_drag" not in vp.markers

    node.locked = True
    for held, to in (("tip", under(lid_x + 1.0, 0.0)), ("foot", replace(bed, pos_xyz=(lid_x - 3.0, 0.0, 0.0)))):
        tool.on_drag(_hold(node, at[held].id), to)
        tool.on_drag_end(_hold(node, at[held].id), to)
        assert node.supports is start and "замок" in says[-1], says[-1]
    node.locked = False

    # Пока опору вели, все опоры заменили другими: чужая правка не затирается
    tool.on_drag(_hold(node, at["tip"].id), under(lid_x + 1.0, 0.0))
    node.supports = SupportGraph()
    tool.on_drag_end(_hold(node, at["tip"].id), under(lid_x + 1.0, 0.0))
    assert node.supports.is_empty() and "изменились" in says[-1], says[-1]
    tool.deactivate()


def test_edit_tool_moves_one_branch_and_drops_its_braces() -> None:
    """Ветка дерева переезжает одна и встаёт отдельной стойкой, распорки уходят с опорой, за ствол не потянуть."""
    _ensure_qapp()
    ctx, node, forest = _forest()
    says: list[str] = []
    ctx.status_cb = lambda msg, _ms: says.append(msg)
    prof = ctx.project.support_profile
    to = _under(node, 0.4, 0.3)
    tool = SupportsEditTool(ctx)
    tool.activate()

    tip = min(_touching(forest), key=lambda n: math.dist(n.pos[:2], to.pos_xyz[:2]))
    tool.on_drag(_hold(node, tip.id), to)
    tool.on_drag_end(_hold(node, tip.id), to)
    assert "распорок снято" in says[-1] and _hanging_braces(node.supports) == 0, says[-1]
    assert len(_touching(node.supports)) == len(_touching(forest))
    ctx.undo_stack.undo()
    foot = next(n.id for n in split_supports(forest, {tip.id})[1].nodes if str(n.kind) == "foot")
    bed = PickResult(hit=True, kind=PickKind.BED, pos_xyz=(tip.pos[0] + 2.0, tip.pos[1], 0.0))
    tool.on_drag(_hold(node, foot), bed)
    tool.on_drag_end(_hold(node, foot), bed)
    assert "Пятка переставлена" in says[-1] and "распорок снято" in says[-1] and _hanging_braces(node.supports) == 0
    assert [n.pos for n in _touching(node.supports)] == [n.pos for n in _touching(forest)]
    ctx.undo_stack.undo()
    brace = next(e.id for e in forest.edges if str(e.kind) == "brace")
    tool.on_drag(_hold(node, brace), to)
    assert "аспорку" in says[-1], says[-1]
    tool.on_drag_end(_hold(node, brace), to)
    assert node.supports == forest

    verts, faces = node_mesh_arrays(node)
    node.supports = tree = ctx.engine.merge_trees(clear_braces_in_graph(forest), prof, verts=verts, faces=faces)
    joints = {i for e in tree.edges if str(e.kind) == "tree" for i in (e.a, e.b)}
    trunk = max((n for n in tree.nodes if n.id in joints), key=lambda n: len(_touching(split_supports(tree, {n.id})[1])))
    assert len(_touching(split_supports(tree, {trunk.id})[1])) > 2
    tool.on_drag(_hold(node, trunk.id), to)
    assert "ствол" in says[-1], says[-1]
    tool.on_drag_end(_hold(node, trunk.id), to)
    assert node.supports is tree
    twig = next(n for n in _touching(tree) if len(_touching(split_supports(tree, {n.id})[1])) == 1 and "tree" in {str(e.kind) for e in split_supports(tree, {n.id})[1].edges})
    tool.on_drag(_hold(node, twig.id), to)
    tool.on_drag_end(_hold(node, twig.id), to)
    assert "отдельно от дерева" in says[-1], says[-1]
    (now,) = tool.selected_ids
    left, own = split_supports(node.supports, {now})
    assert left == split_supports(tree, {twig.id})[0] and {str(e.kind) for e in own.edges} == {"top", "mid"}
    tool.deactivate()


def test_edit_tool_follows_the_model() -> None:
    """Отметки стоят только на тех опорах, что есть, и только у выделенной модели. Рамка берёт опоры, а не модель."""
    app = _ensure_qapp()
    ctx, proj, vp, _jm, _says = _make_context(lift_mm=20.0)
    plate = proj.active_plate()
    a = plate.nodes[0]
    b = plate.add_mesh(trimesh.creation.box((12.0, 12.0, 12.0)), name="B", transform=Transform(pos_xyz=(30.0, 0.0, 0.0), lift_mm=20.0))
    hand = SupportsManualTool(ctx)
    hand.activate()
    for node, shift in ((a, 0.0), (b, 30.0)):
        for x in (-4.0, 4.0):
            hand.on_pick(_under(node, x + shift, 0.0))
    hand.deactivate()

    def marks() -> int:
        """Сколько опор отмечено. У каждой видны все три узла: кончик, шейка и пятка."""
        nid, ids = vp.selected
        node = plate.get_node(nid)
        assert not ids or ids == {n.id for n in split_supports(node.supports, ids)[1].nodes}
        assert len(ids) % 3 == 0
        return len(ids) // 3

    tool = SupportsEditTool(ctx)
    tool.activate()
    left, right = sorted(_touching(a.supports), key=lambda n: n.pos[0])
    tool.on_marquee((0, 0, 9, 9), [f"{a.node_id}:{n.id}" for n in split_supports(a.supports, {left.id})[1].nodes])
    assert tool.selected_ids == {left.id} and marks() == 1
    tool.on_marquee((0, 0, 9, 9), [])
    assert tool.selected_ids == set() and marks() == 0

    tool.on_drag(_hold(a, left.id), _under(a, -2.0, 1.0))
    tool.on_drag_end(_hold(a, left.id), _under(a, -2.0, 1.0))
    app.processEvents()
    assert marks() == 1
    ctx.undo_stack.undo()
    app.processEvents()
    assert tool.selected_ids == set() and marks() == 0, "переставленной опоры больше нет"

    assert tool.select_all_supports() == 2 and marks() == 2
    plate.select([b.node_id], replace=True)
    proj.signals.selection_changed.emit([b.node_id])
    app.processEvents()
    assert tool.selected_ids == set() and marks() == 0 and tool.owner_node_id == b.node_id
    assert tool.select_all_supports() == 2 and tool.delete_selected_supports() > 0
    assert b.supports.is_empty() and len(_touching(a.supports)) == 2, "опоры соседней модели на месте"
    tool.deactivate()


def _forest() -> tuple[ToolContext, object, SupportGraph]:
    """Плита на высоте 30 мм, опоры под ней связаны распорками."""
    ctx, proj, _vp, _jm, _says = _make_context(lift_mm=20.0)
    plate = proj.active_plate()
    plate.remove_nodes([n.node_id for n in plate.nodes])
    slab = trimesh.creation.box((30.0, 20.0, 3.0)).subdivide().subdivide().subdivide()
    node = plate.add_mesh(slab, name="Плита", transform=Transform(lift_mm=30.0))
    plate.select([node.node_id])
    verts, faces = node_mesh_arrays(node)
    node.supports = add_tree_and_pillar_braces(
        ctx.engine.generate_auto(verts, faces, proj.support_profile), proj.support_profile, verts=verts, faces=faces
    )
    node.mark_supports_fresh()
    return ctx, node, node.supports


def _hanging_braces(graph: SupportGraph) -> int:
    """Сколько распорок не доходит до стойки хотя бы одним концом."""
    at = graph.node_map()
    posts = np.array([(at[e.a].pos, at[e.b].pos) for e in graph.edges if str(e.kind) != "brace"])
    run = posts[:, 1] - posts[:, 0]
    loose = 0
    for e in graph.edges:
        if str(e.kind) == "brace":
            for end in (at[e.a].pos, at[e.b].pos):
                k = np.clip(((end - posts[:, 0]) * run).sum(1) / (run * run).sum(1), 0.0, 1.0)
                if np.linalg.norm(end - posts[:, 0] - k[:, None] * run, axis=1).min() > 0.05:
                    loose += 1
                    break
    return loose


def test_braces_leave_with_their_support() -> None:
    """Вместе с опорой уходят её распорки: иначе они печатались бы в воздухе. Остальные распорки на месте."""
    _ensure_qapp()
    ctx, node, start = _forest()
    count = lambda g, kind: sum(str(x.kind) == kind for x in (*g.nodes, *g.edges))  # noqa: E731
    assert count(start, "brace") > 100 and _hanging_braces(start) == 0
    middle = min((n for n in start.nodes if str(n.kind) == "tip"), key=lambda n: math.hypot(*n.pos[:2]))

    tool = SupportsEditTool(ctx)
    tool.activate()
    tool.on_pick(_hold(node, middle.id))
    says: list[str] = []
    ctx.status_cb = lambda msg, _ms: says.append(msg)
    tool.delete_selected_supports()
    assert count(node.supports, "tip") == count(start, "tip") - 1
    assert _hanging_braces(node.supports) == 0
    lost = count(start, "brace") - count(node.supports, "brace")
    assert says[-1] == f"Удалено опор: 1 · распорок: {lost}", says[-1]
    assert count(start, "brace") > count(node.supports, "brace") > 0.7 * count(start, "brace")
    ctx.undo_stack.undo()
    assert node.supports == start

    # Опора без распорок и одна распорка
    node.supports = clear_braces_in_graph(start)
    tool.on_pick(_hold(node, middle.id))
    tool.delete_selected_supports()
    assert says[-1] == "Удалено опор: 1", says[-1]
    node.supports = start
    brace = next(e for e in start.edges if str(e.kind) == "brace")
    tool.on_pick(_hold(node, brace.id))
    at = start.node_map()
    a, b = np.array(at[brace.a].pos), np.array(at[brace.b].pos)
    body, _faces = ctx.viewport.ghosts["support_edit_selection"]
    assert np.allclose((body.min(0) + body.max(0)) / 2, (a + b) / 2, atol=0.02), "белеет сама распорка"
    thick = np.linalg.norm(np.cross(body - a, (b - a) / np.linalg.norm(b - a)), axis=1).max()
    assert thick > max(brace.d_start, brace.d_end) / 2 + 0.05, "белое снаружи распорки, а не внутри неё"
    assert not ctx.viewport.selected[1] & {n.id for n in clear_braces_in_graph(start).nodes}, "стойки не выбраны"
    tool.delete_selected_supports()
    assert says[-1] == "Удалено распорок: 1" and "support_edit_selection" not in ctx.viewport.ghosts, says[-1]
    assert count(node.supports, "brace") == count(start, "brace") - 1 and count(node.supports, "tip") == count(start, "tip")
    ctx.undo_stack.undo()
    tool.deactivate()


def test_edit_tool_delete_key_and_foot_tilt_clamp() -> None:
    _ensure_qapp()
    ctx, proj, vp, _jm, _statuses = _make_context(lift_mm=5.0)
    node = proj.active_plate().nodes[0]
    node.supports = _make_sample_graph()
    assert len(proj.active_plate().nodes) == 1

    tool = SupportsEditTool(ctx)
    host = ToolHost()
    host.register_tool(tool)
    host.activate_tool("support_edit")
    assert vp.gizmo_mode == GizmoMode.SUPPORT_EDIT

    # Drag foot_0 far away (25 mm horizontally for 11 mm height -> > 66° if unclamped)
    # Must be strictly clamped to <= 30°!
    start_pick = PickResult(
        hit=True,
        kind=PickKind.SUPPORT_NODE,
        node_id=node.node_id,
        sub_id="foot_0",
        pos_xyz=(-3.0, 0.0, 1.0),
    )
    far_pick = PickResult(
        hit=True,
        kind=PickKind.BED,
        pos_xyz=(22.0, 0.0, 1.0),
    )
    tool.on_drag(start_pick, far_pick)
    tool.on_drag_end(start_pick, far_pick)
    nmap = node.supports.node_map()
    neck0 = nmap["neck_0"].pos
    foot0 = nmap["foot_0"].pos
    tilt_deg = math.degrees(math.atan2(math.hypot(foot0[0] - neck0[0], foot0[1] - neck0[1]), neck0[2] - foot0[2]))
    assert tilt_deg <= 30.05, f"Expected foot tilt <= 30°, got {tilt_deg:.2f}°"

    # Select tip_0, test Invert Selection -> selects tip_1
    tool.on_pick(PickResult(hit=True, kind=PickKind.SUPPORT_NODE, node_id=node.node_id, sub_id="tip_0"))
    assert "tip_0" in tool.selected_ids
    tool.invert_selection()
    assert "tip_1" in tool.selected_ids and "tip_0" not in tool.selected_ids

    # CRITICAL FIX VERIFICATION: pressing Delete via ToolHost.route_key_press deletes ONLY tip_1 support
    # and returns True WITHOUT deleting the model from BuildPlate!
    del_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
    consumed = host.route_key_press(del_ev)
    assert consumed is True, "SupportsEditTool.on_key_press(Delete) must return True!"
    assert len(proj.active_plate().nodes) == 1, "Model must NOT be deleted when deleting supports!"
    remaining_ids = {n.id for n in node.supports.nodes}
    assert "tip_1" not in remaining_ids
    assert "tip_0" in remaining_ids

    # Undo restores deleted support cleanly
    ctx.undo_stack.undo()
    assert "tip_1" in {n.id for n in node.supports.nodes}

    # Test marquee multi-select + diameter override
    tool.on_marquee((0, 0, 200, 200), ["tip_0", "tip_1"])
    assert {"tip_0", "tip_1"} <= tool.selected_ids
    tool.sp_tip_d.set_value(0.65, emit=False)
    assert tool.apply_diameter_overrides() is True
    top_edges = [e for e in node.supports.edges if str(e.kind) == "top"]
    assert all(abs(e.d_start - 0.65) < 1e-6 for e in top_edges)

    host.deactivate_current()
    assert vp.gizmo_mode == GizmoMode.NONE


def test_raft_and_mirror_tools() -> None:
    _ensure_qapp()
    ctx, proj, _vp, _jm, _statuses = _make_context(lift_mm=5.0)
    node = proj.active_plate().nodes[0]
    node.supports = _make_sample_graph()

    # RaftTool: switch to cross_grid with 1.4 mm height and 45° bevel
    raft_tool = RaftTool(ctx)
    raft_tool.activate()
    raft_tool.set_shape("cross_grid")
    raft_tool.sp_height.set_value(1.4, emit=True)
    raft_tool.sp_margin.set_value(2.0, emit=True)
    raft_tool.sp_slope.set_value(45.0, emit=True)
    raft_tool.apply()

    assert node.supports.raft.enabled is True
    assert node.supports.raft.shape == "cross_grid"
    assert abs(node.supports.raft.thickness_mm - 1.4) < 1e-6
    # Feet seated at z = 1.4
    for sn in node.supports.nodes:
        if str(sn.kind) == "foot":
            assert abs(sn.pos[2] - 1.4) < 1e-6

    # SupportsMirrorTool: append mirrored copy across Y plane
    orig_nodes = len(node.supports.nodes)
    mirror_tool = SupportsMirrorTool(ctx)
    mirror_tool.activate()
    mirror_tool.set_axis("y")
    mirror_tool.set_replace_mode(False)
    mirror_tool.apply()
    assert len(node.supports.nodes) == orig_nodes * 2

    # Mirror replace mode keeps count equal while flipping X coords
    mirror_tool.set_axis("x")
    mirror_tool.set_replace_mode(True)
    mirror_tool.apply()
    assert len(node.supports.nodes) == orig_nodes * 2


def test_mirror_preview_follows_the_model() -> None:
    """Призрачные отражённые опоры не отстают от модели, а после кнопки «Отразить» пропадают."""
    app = _ensure_qapp()
    ctx, proj, vp, _jm, _says = _make_context(lift_mm=8.0)
    plate, undo = proj.active_plate(), ctx.undo_stack
    cube = plate.nodes[0]
    cube.supports = _make_sample_graph()
    for n in cube.supports.nodes:
        n.pos = (n.pos[0] + 1.0, n.pos[1], n.pos[2])  # опоры стоят не по центру: середина на x = 1
    cube.mark_supports_fresh()
    bare = plate.add_mesh(trimesh.creation.box((8.0, 8.0, 8.0)), name="Без опор", transform=Transform(pos_xyz=(40.0, 0.0, 0.0)))
    tool = SupportsMirrorTool(ctx)
    tool.activate()

    def middle() -> float | None:
        app.processEvents()
        ghost = vp.ghosts.get("mirror_support_preview")
        return None if ghost is None else round(float(ghost[0][:, 0].min() + ghost[0][:, 0].max()) / 2, 3)

    def place(**changes) -> None:
        after = replace(cube.transform, **changes)
        undo.push(TransformCommand(proj, plate.plate_id, {cube.node_id: cube.transform}, {cube.node_id: after}))

    assert middle() == -1.0
    place(pos_xyz=(9.0, 0.0, 0.0))
    assert middle() == 8.0, middle()  # сдвинули
    undo.undo()
    assert middle() == -1.0  # отменили
    proj.signals.selection_changed.emit(plate.select([bare.node_id], replace=True))
    assert middle() is None  # выбрали модель без опор
    proj.signals.selection_changed.emit(plate.select([cube.node_id], replace=True))
    assert middle() == -1.0
    undo.push(RemoveNodeCommand(proj, plate.plate_id, [cube.node_id]))
    assert middle() is None  # удалили
    undo.undo()
    proj.signals.selection_changed.emit(plate.select([cube.node_id], replace=True))
    assert middle() == -1.0
    proj.add_plate("Вторая")
    assert middle() is None  # другой стол
    proj.set_active_plate(plate.plate_id)
    assert middle() == -1.0

    tool.set_replace_mode(True)
    tool.apply()
    assert middle() is None, "опоры уже отражены, а призрачные остались"
    undo.undo()
    assert middle() == -1.0  # опоры вернулись, снова видно, куда они встанут
    tool.cb_preview.setChecked(False)
    place(pos_xyz=(9.0, 0.0, 0.0))
    assert middle() is None
    tool.cb_preview.setChecked(True)
    assert middle() == 8.0
    tool.deactivate()
    undo.undo()
    assert middle() is None


def test_async_brace_tree_batch_auto_and_magic_tools() -> None:
    app = _ensure_qapp()
    ctx, proj, vp, jm, _statuses = _make_context(lift_mm=14.0)  # кончики опор — ровно под кубом
    node = proj.active_plate().nodes[0]
    node.supports = _make_sample_graph()

    # 1. BraceTool async generate + clear
    brace_tool = SupportsBraceTool(ctx)
    brace_tool.activate()
    brace_tool.sp_start.set_value(2.0, emit=False)
    h = brace_tool.generate_braces()
    _wait_for_job(app, jm, h)
    assert any(str(e.kind) == "brace" for e in node.supports.edges)

    brace_tool.clear_braces()
    assert not any(str(e.kind) == "brace" for e in node.supports.edges)

    # 2. TreeTool async merge + split
    tree_tool = SupportsTreeTool(ctx)
    tree_tool.activate()
    tree_tool.sp_merge_radius.set_value(12.0, emit=False)
    h = tree_tool.merge_trees()
    _wait_for_job(app, jm, h)
    tree_tool.split_trees()
    assert not any(str(e.kind) == "tree" for e in node.supports.edges)

    # 3. BatchTool async preview + apply
    batch_tool = SupportsBatchTool(ctx)
    batch_tool.activate()
    batch_tool.sp_spacing.set_value(4.0, emit=False)
    h = batch_tool.generate_region_preview(node_id=node.node_id, world_xy_bounds=(-6.0, -6.0, 6.0, 6.0))
    _wait_for_job(app, jm, h)
    assert batch_tool.has_preview()
    batch_tool.apply()
    assert not batch_tool.has_preview()

    # 4. MagicSupportTool async 1-click pipeline
    magic_tool = SupportsMagicTool(ctx)
    magic_tool.activate()
    magic_tool.sp_candidates.set_value(8.0, emit=False)
    h = magic_tool.run_magic()
    _wait_for_job(app, jm, h)
    assert magic_tool.last_result is not None
    assert not node.supports.is_empty()
    assert node.transform.lift_mm >= 2.0
    assert len(magic_tool.log_view.toPlainText().strip()) > 0

    # 5. AutoTool async generate + clear
    auto_tool = SupportsAutoTool(ctx)
    auto_tool.activate()
    auto_tool.clear_supports()
    assert node.supports.is_empty()
    h = auto_tool.generate()
    _wait_for_job(app, jm, h)
    assert not node.supports.is_empty()

    # Висящие выступы: выключатель и высота попадают в профиль, а выбранный профиль — на экран
    auto_tool.cb_tips.setChecked(True)
    auto_tool.sp_tips.set_value(0.35)
    assert abs(auto_tool.build_effective_profile().tips_h - 0.35) < 1e-6
    auto_tool.cb_tips.setChecked(False)
    assert auto_tool.build_effective_profile().tips_h == 0.0
    auto_tool._on_profile_changed(SupportProfile(tips_h=0.5))
    assert auto_tool.cb_tips.isChecked() and abs(auto_tool.sp_tips.value() - 0.5) < 1e-6

    jm.wait_for_done()


if __name__ == "__main__":
    tests = [
        test_tool_registry_and_instantiation,
        test_support_profile_box_crud_and_json,
        test_support_center_8_tabs_and_schematics,
        test_manual_tool_ghost_rings_and_auto_lift,
        test_manual_tool_warns_inside_circle,
        test_manual_tool_shows_where_support_cannot_stand,
        test_preview_is_the_support_itself,
        test_edit_tool_warns_inside_circle,
        test_batch_tool_keeps_radius_from_existing,
        test_edit_tool_moves_support_by_manual_rules,
        test_edit_tool_keeps_the_head_straight_or_tilted,
        test_edit_tool_keeps_support_where_it_was,
        test_edit_tool_moves_one_branch_and_drops_its_braces,
        test_edit_tool_follows_the_model,
        test_braces_leave_with_their_support,
        test_edit_tool_delete_key_and_foot_tilt_clamp,
        test_raft_and_mirror_tools,
        test_mirror_preview_follows_the_model,
        test_async_brace_tree_batch_auto_and_magic_tools,
    ]
    for fn in tests:
        print(f"RUN {fn.__name__} ...")
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)} SUPPORT TOOL TESTS PASSED")
