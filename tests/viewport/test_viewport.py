"""Standalone test suite for `slicer.ui.viewport` (OpenGL 3.3 Core GPU Viewport).

Run with:
    python tests/viewport/test_viewport.py
"""
from __future__ import annotations

import hashlib
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Ensure repo root is importable when run directly
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import trimesh
from PySide6.QtGui import QImage, QOffscreenSurface, QOpenGLContext, QPainter, QSurfaceFormat
from PySide6.QtWidgets import QApplication

from slicer.engine.support_builder import build_raft_mesh
from slicer.model.contracts import (
    RaftConfig,
    SupportEdge,
    SupportEdgeKind,
    SupportGraph,
    SupportNode,
    SupportNodeKind,
    Transform,
)
from slicer.ui.viewport import (
    CameraPreset,
    GPUViewport,
    GizmoController,
    GizmoMode,
    MeasureCallout,
    MeshGPUCache,
    OrbitCamera,
    PickKind,
    ShaderLibrary,
    SupportHandleInfo,
    ViewMode,
    ViewportController,
    ViewportHUD,
    ray_aabb_intersect,
    raycast_mesh,
    transform_to_matrix,
)
from slicer.ui.viewport.gizmos import COL_ACTIVE, COL_SELECTED
from slicer.ui.viewport.mesh_gpu import build_support_buffers, pick_support_graph, support_pick_data


# ---------------------------------------------------------------------------
# Lightweight Mock Plate / Node (matches BuildPlate / ModelNode duck typing)
# ---------------------------------------------------------------------------


@dataclass
class _MockNode:
    id: str
    source_mesh: trimesh.Trimesh
    mesh_sha256: str
    transform: Transform = field(default_factory=Transform)
    visible: bool = True
    locked: bool = False
    opacity: float = 1.0
    supports: SupportGraph | None = None


@dataclass
class _MockPlate:
    nodes: list[_MockNode] = field(default_factory=list)
    selected_ids: set[str] = field(default_factory=set)


def _sha_mesh(m: trimesh.Trimesh) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(m.vertices, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(m.faces, dtype=np.int32).tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 1. OrbitCamera Tests
# ---------------------------------------------------------------------------


def test_camera_math() -> None:
    cam = OrbitCamera(target=(0.0, 0.0, 20.0), distance=200.0, yaw_deg=35.0, pitch_deg=30.0, viewport_size=(1000, 800))

    # World -> Screen -> Ray roundtrip (Perspective & Ortho)
    test_pt = np.array([15.0, -10.0, 25.0], dtype=np.float64)
    for ortho in (False, True):
        cam.set_ortho(ortho)
        sx, sy, sz = cam.world_to_screen(test_pt)
        assert -1.0 <= sz <= 1.0, f"Point should be in frustum (ortho={ortho}), got z={sz}"
        ro, rd = cam.screen_to_ray(sx, sy)
        # Distance from test_pt to ray must be ~0
        v = test_pt - ro
        proj = np.dot(v, rd)
        perp = float(np.linalg.norm(v - proj * rd))
        assert perp < 1e-3, f"Ray roundtrip failed (ortho={ortho}): perp={perp}"

    cam.set_ortho(False)

    # Cursor-surface pivot orbit: pivot stays fixed at the exact same screen pixel!
    pivot = np.array([22.0, -14.0, 12.0], dtype=np.float64)
    px0, py0, _ = cam.world_to_screen(pivot)
    cam.orbit(48.0, -25.0, pivot=pivot)
    px1, py1, _ = cam.world_to_screen(pivot)
    assert math.hypot(px1 - px0, py1 - py0) < 0.05, f"Pivot drifted: ({px0},{py0}) -> ({px1},{py1})"
    assert cam.pivot_visible is True
    cam.clear_pivot()
    assert cam.pivot_visible is False

    # Pan & Zoom toward cursor
    old_dist = cam.distance
    cam.zoom(2.0, cursor_xy=(500.0, 400.0), hit_world=pivot)
    assert cam.distance < old_dist
    t_before = cam.target.copy()
    cam.pan(40.0, -20.0, anchor_depth=150.0)
    assert float(np.linalg.norm(cam.target - t_before)) > 1.0

    # Presets & under-bed detection
    cam.set_preset(CameraPreset.TOP)
    assert not cam.is_under_bed()
    assert cam.bed_fade_alpha() == 1.0

    cam.set_preset(CameraPreset.BOTTOM)
    assert cam.is_under_bed()
    assert cam.bed_fade_alpha() < 0.25

    for preset in CameraPreset:
        cam.set_preset(preset)
        vm = cam.view_matrix()
        pm = cam.projection_matrix()
        assert vm.shape == (4, 4) and np.all(np.isfinite(vm))
        assert pm.shape == (4, 4) and np.all(np.isfinite(pm))

    # Fit bounds
    cam.set_preset(CameraPreset.ISO)
    cam.fit_bounds([-30.0, -20.0, 0.0], [30.0, 20.0, 40.0])
    assert np.allclose(cam.target, [0.0, 0.0, 20.0], atol=1e-4)
    assert 40.0 < cam.distance < 350.0
    print("[PASS] test_camera_math")


# ---------------------------------------------------------------------------
# 2. MeshGPUCache & Ray Picking Tests
# ---------------------------------------------------------------------------


def test_mesh_cache_and_picking() -> None:
    cache = MeshGPUCache()

    box = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    box_key = _sha_mesh(box)
    e1 = cache.get_or_register(box_key, box)
    e2 = cache.get_or_register(box_key, box)
    assert e1 is e2, "Identical mesh_sha256 must reuse the same cached GPU entry"
    assert not e1.indexed  # <= 4096 faces -> flat-expanded
    assert len(cache) == 1

    # High-poly mesh (> 4096 faces) -> compact indexed VBO + chunked AABB
    sphere = trimesh.creation.icosphere(subdivisions=4, radius=15.0)  # 5120 faces
    assert len(sphere.faces) > 4096
    sph_key = _sha_mesh(sphere)
    es = cache.get_or_register(sph_key, sphere)
    assert es.indexed is True
    assert len(es.chunk_min) > 1

    # Ray-AABB test
    hit_box, t0, t1 = ray_aabb_intersect(
        np.array([0.0, 0.0, 50.0]),
        np.array([0.0, 0.0, -1.0]),
        np.array([-10.0, -10.0, 0.0]),
        np.array([10.0, 10.0, 20.0]),
    )
    assert hit_box and abs(t0 - 30.0) < 1e-4 and abs(t1 - 50.0) < 1e-4

    # Raycast transformed box placed at (10, -5, lift=5) -> Z in [5, 25]
    tr = Transform(pos_xyz=(10.0, -5.0, 0.0), lift_mm=5.0)
    m = transform_to_matrix(tr, e1.bounds_min, e1.bounds_max)
    hit = raycast_mesh(e1, m, np.array([10.0, -5.0, 60.0]), np.array([0.0, 0.0, -1.0]))
    assert hit is not None
    assert abs(hit.pos_world[2] - 25.0) < 1e-3
    assert abs(hit.normal_world[2] - 1.0) < 1e-3

    # Clip Z plane ignores triangles above clip_z and hits interior/lower face
    hit_clipped = raycast_mesh(e1, m, np.array([10.0, -5.0, 60.0]), np.array([0.0, 0.0, -1.0]), clip_z=15.0)
    assert hit_clipped is not None
    assert abs(hit_clipped.pos_world[2] - 5.0) < 1e-3

    # Mirrored transform (negative determinant) raycast still gives outward normal
    tr_mir = Transform(pos_xyz=(0.0, 0.0, 0.0), mirror_xyz=(True, False, False))
    m_mir = transform_to_matrix(tr_mir, e1.bounds_min, e1.bounds_max)
    assert float(np.linalg.det(m_mir[:3, :3])) < 0.0
    hit_mir = raycast_mesh(e1, m_mir, np.array([30.0, 0.0, 10.0]), np.array([-1.0, 0.0, 0.0]))
    assert hit_mir is not None
    assert abs(hit_mir.pos_world[0] - 10.0) < 1e-3
    assert abs(hit_mir.normal_world[0] - 1.0) < 1e-3

    # Raycast high-poly sphere via chunked AABB
    m_sph = transform_to_matrix(Transform(pos_xyz=(0.0, 0.0, 0.0)), es.bounds_min, es.bounds_max)
    hit_sph = raycast_mesh(es, m_sph, np.array([0.0, 0.0, 80.0]), np.array([0.0, 0.0, -1.0]))
    assert hit_sph is not None and abs(hit_sph.pos_world[2] - 30.0) < 0.25

    # Automatic eviction
    evicted = cache.evict_unused({box_key})
    assert evicted == 1
    assert sph_key not in cache and box_key in cache

    # Support buffers & picking (full vs tips-only under-bed)
    sg = SupportGraph(
        nodes=[
            SupportNode(id="tip1", pos=(0.0, 0.0, 10.0), kind=SupportNodeKind.TIP, normal=(0.0, 0.0, -1.0)),
            SupportNode(id="foot1", pos=(0.0, 0.0, 0.0), kind=SupportNodeKind.FOOT),
        ],
        edges=[SupportEdge(id="e1", a="tip1", b="foot1", d_start=0.5, d_end=1.2, kind=SupportEdgeKind.MID)],
    )
    full_b, tips_b = build_support_buffers(sg)
    assert len(full_b) > len(tips_b) > 0

    data = support_pick_data(sg)
    pick_full = pick_support_graph(data, np.array([5.0, 0.0, 5.0]), np.array([-1.0, 0.0, 0.0]), tips_only=False)
    assert pick_full is not None and pick_full[0] == PickKind.SUPPORT_EDGE

    pick_under = pick_support_graph(data, np.array([5.0, 0.0, 5.0]), np.array([-1.0, 0.0, 0.0]), tips_only=True)
    assert pick_under is None, "Edge must not be picked when tips_only=True (under-bed mode)"

    pick_tip = pick_support_graph(data, np.array([5.0, 0.0, 10.0]), np.array([-1.0, 0.0, 0.0]), tips_only=True)
    assert pick_tip is not None and pick_tip[0] == PickKind.SUPPORT_NODE and pick_tip[1] == "tip1"

    # Из двух стоек на луче берётся ближняя к глазу; узел перед стойкой заслоняет её, стойка перед узлом заслоняет его
    pair = SupportGraph(
        nodes=[SupportNode(id=f"{k}{i}", pos=(x, 0.0, z), kind=kind) for i, x in ((1, 0.0), (2, 4.0)) for k, z, kind in (("t", 10.0, SupportNodeKind.TIP), ("f", 0.0, SupportNodeKind.FOOT))]
        + [SupportNode(id="t3", pos=(8.0, 0.0, 5.0), kind=SupportNodeKind.TIP), SupportNode(id="f3", pos=(8.0, 9.0, 5.0), kind=SupportNodeKind.FOOT)],
        edges=[SupportEdge(id=f"e{i}", a=f"t{i}", b=f"f{i}", d_start=0.5, d_end=1.0) for i in (1, 2, 3)],
    )
    data = support_pick_data(pair)
    for z, x, d, want in ((4.0, -9.0, 1.0, "e1"), (4.0, 7.0, -1.0, "e2"), (5.0, 20.0, -1.0, "t3"), (5.0, -9.0, 1.0, "e1"), (9.8, -9.0, 1.0, "t1"), (0.1, 6.0, -1.0, "f2")):
        got = pick_support_graph(data, np.array([x, 0.0, z]), np.array([d, 0.0, 0.0]))
        assert got is not None and got[1] == want and got[2] > 0, (z, x, want, got)
        assert abs(got[3][0] - {"1": 0.0, "2": 4.0, "3": 8.0}[want[1]]) < 1.3, (want, got[3])
    assert pick_support_graph(data, np.array([0.0, 3.0, 20.0]), np.array([1.0, 0.0, 0.0])) is None
    assert pick_support_graph(support_pick_data(None), np.zeros(3), np.array([1.0, 0.0, 0.0])) is None
    print("[PASS] test_mesh_cache_and_picking")


# ---------------------------------------------------------------------------
# 3. GizmoController Tests
# ---------------------------------------------------------------------------


def test_gizmos() -> None:
    cam = OrbitCamera(target=(0.0, 0.0, 10.0), distance=180.0, yaw_deg=35.0, pitch_deg=30.0, viewport_size=(1000, 800))
    gz = GizmoController()
    gz.set_origin((0.0, 0.0, 10.0), visible=True)

    # MOVE gizmo hit test & Shift 1mm snap drag
    gz.set_mode(GizmoMode.MOVE)
    scale = gz.world_scale(cam)
    x_tip_screen = cam.world_to_screen(np.array([0.75 * scale, 0.0, 10.0]))
    hit = gz.hit_test(x_tip_screen[0], x_tip_screen[1], cam)
    assert hit == "move_x", f"Expected move_x, got {hit}"

    init_t = {"n1": Transform(pos_xyz=(0.0, 0.0, 0.0), lift_mm=0.0)}
    gz.begin_drag("move_x", x_tip_screen[0], x_tip_screen[1], cam, init_t)
    x_moved_screen = cam.world_to_screen(np.array([0.75 * scale + 12.4, 0.0, 10.0]))
    snapped = gz.update_drag(x_moved_screen[0], x_moved_screen[1], cam, shift_held=True)
    assert abs(snapped["n1"].pos_xyz[0] - round(snapped["n1"].pos_xyz[0])) < 1e-6
    assert abs(snapped["n1"].pos_xyz[0] - 12.0) <= 1.0
    committed = gz.end_drag()
    assert abs(committed["n1"].pos_xyz[0] - 12.0) <= 1.0

    # ROTATE gizmo hit test & Shift 15 deg snap drag (use 45 deg on XY ring so it doesn't overlap rot_y)
    gz.set_origin((0.0, 0.0, 10.0), visible=True)
    gz.set_mode(GizmoMode.ROTATE)
    scale = gz.world_scale(cam)
    r = 0.92 * scale
    ang0 = math.radians(45.0)
    p_start = cam.world_to_screen(np.array([r * math.cos(ang0), r * math.sin(ang0), 10.0]))
    hit_rot = gz.hit_test(p_start[0], p_start[1], cam)
    assert hit_rot == "rot_z", f"Expected rot_z, got {hit_rot}"
    gz.begin_drag("rot_z", p_start[0], p_start[1], cam, init_t)
    ang1 = math.radians(45.0 + 33.0)
    p_end = cam.world_to_screen(np.array([r * math.cos(ang1), r * math.sin(ang1), 10.0]))
    rot_res = gz.update_drag(p_end[0], p_end[1], cam, shift_held=True)
    assert abs(rot_res["n1"].rot_deg_xyz[2] - 30.0) < 0.5, f"Expected ~30 deg snapped, got {rot_res['n1'].rot_deg_xyz}"
    reverted = gz.cancel_drag()
    assert reverted["n1"].rot_deg_xyz == (0.0, 0.0, 0.0)

    # SCALE gizmo uniform center cube hit test & drag
    gz.set_mode(GizmoMode.SCALE)
    ctr = cam.world_to_screen(np.array([0.0, 0.0, 10.0]))
    assert gz.hit_test(ctr[0], ctr[1], cam) == "scale_uniform"
    gz.begin_drag("scale_uniform", ctr[0], ctr[1], cam, init_t)
    sc_res = gz.update_drag(ctr[0] + 80.0, ctr[1], cam, shift_held=True)
    assert sc_res["n1"].scale_pct_xyz[0] > 120.0
    gz.end_drag()

    # SUPPORT_EDIT handle hit test
    gz.set_mode(GizmoMode.SUPPORT_EDIT)
    gz.set_support_handles([
        SupportHandleInfo(node_id="n1", sub_id="tip1", kind="tip", pos=np.array([0.0, 0.0, 15.0]), normal=np.array([0.0, 0.0, -1.0]))
    ])
    sp = cam.world_to_screen(np.array([0.0, 0.0, 15.0]))
    assert gz.hit_test(sp[0], sp[1], cam) == "support:n1:tip1:tip"

    # Два кубика друг за другом: берётся тот, который видно, даже если середина дальнего ближе к мыши
    back = (cam.eye() - np.array([0.0, 0.0, 15.0])) / np.linalg.norm(cam.eye() - np.array([0.0, 0.0, 15.0]))
    near, far = np.array([0.0, 0.0, 15.0]) + 20.0 * back, np.array([0.0, 0.0, 15.0]) - 20.0 * back
    gz.set_support_handles(
        [SupportHandleInfo(node_id="n1", sub_id=name, kind="tip", pos=p, normal=np.array([0.0, 0.0, -1.0])) for name, p in (("far", far), ("near", near))]
    )
    nx, ny, _ = cam.world_to_screen(near)
    assert gz.hit_test(nx + 4.0, ny, cam) == "support:n1:near:tip"
    right = cam.world_units_per_pixel(far) * 4.0 * cam.basis()[0]
    gz.set_support_handles(
        [SupportHandleInfo(node_id="n1", sub_id=name, kind="tip", pos=p, normal=np.array([0.0, 0.0, -1.0])) for name, p in (("far", far + right), ("near", near))]
    )
    assert gz.hit_test(nx + 4.0, ny, cam) == "support:n1:near:tip"
    assert gz.hit_test(nx + 11.5, ny, cam) == "support:n1:far:tip"  # мимо обоих, дальний ближе к мыши
    assert gz.hit_test(nx + 40.0, ny, cam) is None

    # Кубики выбранной опоры белые, под мышью золотой; у другой модели узел с тем же именем не белеет
    gz.set_support_handles([
        SupportHandleInfo(node_id=n, sub_id=f"{k}1", kind=k, pos=np.zeros(3), normal=np.array([0.0, 0.0, -1.0]))
        for n, k in (("n1", "tip"), ("n1", "foot"), ("n2", "tip"))
    ])
    tip, foot, other = gz.handle_colors()
    assert tip == other != foot and COL_SELECTED not in (tip, foot, COL_ACTIVE)
    gz.selected_supports = {("n1", "tip1"), ("n1", "foot1")}
    assert gz.handle_colors() == [COL_SELECTED, COL_SELECTED, other]
    gz.hovered_handle = "support:n1:tip1:tip"
    assert gz.handle_colors() == [COL_ACTIVE, COL_SELECTED, other]

    # Вблизи кубик крупнее обычного: он берётся и за край
    cam.target, cam.distance = np.array([0.0, 0.0, 15.0]), 12.0
    gz.set_support_handles([SupportHandleInfo(node_id="n1", sub_id="big", kind="tip", pos=cam.target.copy(), normal=np.array([0.0, 0.0, -1.0]))])
    sx, sy, _ = cam.world_to_screen(cam.target)
    edge = 0.45 / cam.world_units_per_pixel(cam.target)
    assert edge > 20.0 and gz.hit_test(sx + edge, sy, cam) == "support:n1:big:tip"
    print("[PASS] test_gizmos")


# ---------------------------------------------------------------------------
# 4. 2D HUD & View Cube Tests
# ---------------------------------------------------------------------------


def test_hud_overlays() -> None:
    cam = OrbitCamera(viewport_size=(1000, 700))
    hud = ViewportHUD()
    hud.marquee_rect = (100, 120, 220, 140)
    hud.measure_callouts = [MeasureCallout(np.array([0.0, 0.0, 0.0]), np.array([25.0, 0.0, 0.0]))]

    # Paint onto an offscreen QImage to verify zero QPainter errors
    img = QImage(1000, 700, QImage.Format.Format_RGBA8888)
    painter = QPainter(img)
    hud.paint(painter, 1000, 700, cam, gizmo_delta_label="dX +5.00 mm", gizmo_origin_world=np.array([0.0, 0.0, 10.0]))
    painter.end()

    # Verify Ortho pill hit test
    oc = hud._ortho_rect.center()
    hit = hud.hit_test(oc.x(), oc.y(), 1000, 700, cam)
    assert hit == ("toggle_ortho", None), f"Expected toggle_ortho, got {hit}"

    # Verify ISO pill hit test
    ic = hud._iso_rect.center()
    hit_iso = hud.hit_test(ic.x(), ic.y(), 1000, 700, cam)
    assert hit_iso == ("preset", CameraPreset.ISO)

    # Verify visible cube face hit test
    assert len(hud._visible_faces) >= 1
    preset0, _lbl, poly0, _depth = hud._visible_faces[-1]
    fx = sum(p.x() for p in poly0) * 0.25
    fy = sum(p.y() for p in poly0) * 0.25
    assert hud.hit_test(fx, fy, 1000, 700, cam) == ("preset", preset0)
    print("[PASS] test_hud_overlays")


# ---------------------------------------------------------------------------
# 5. OpenGL 3.3 Core Shader Compilation Check (Real GL Context if Available)
# ---------------------------------------------------------------------------


def test_shader_compilation() -> None:
    fmt = QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    ctx = QOpenGLContext()
    ctx.setFormat(fmt)
    if not ctx.create():
        print("[SKIP] test_shader_compilation (no OpenGL 3.3 context on current QPA platform)")
        return

    surface = QOffscreenSurface()
    surface.setFormat(ctx.format())
    surface.create()
    if not surface.isValid() or not ctx.makeCurrent(surface):
        print("[SKIP] test_shader_compilation (offscreen surface unavailable)")
        return

    try:
        lib = ShaderLibrary()
        lib.compile_all()
        assert lib.compiled is True
        assert lib.bg and lib.bg.program_id > 0
        assert lib.mesh and lib.mesh.program_id > 0
        assert lib.bed and lib.bed.program_id > 0
        assert lib.unlit and lib.unlit.program_id > 0
        assert lib.slice and lib.slice.program_id > 0
        lib.dispose()
        print("[PASS] test_shader_compilation (all 5 GLSL 3.30 Core shaders compiled & linked!)")
    finally:
        ctx.doneCurrent()
        surface.destroy()


# ---------------------------------------------------------------------------
# 6. GPUViewport End-to-End Integration Test
# ---------------------------------------------------------------------------


def test_gpu_viewport_widget() -> None:
    vp = GPUViewport()
    vp.resize(960, 640)
    assert isinstance(vp, ViewportController), "GPUViewport must satisfy ViewportController Protocol"
    assert vp.widget() is vp

    box = trimesh.creation.box(extents=(20.0, 20.0, 20.0))
    key = _sha_mesh(box)
    sg = SupportGraph(
        nodes=[
            SupportNode(id="t1", pos=(0.0, 0.0, 5.0), kind=SupportNodeKind.TIP),
            SupportNode(id="f1", pos=(0.0, 0.0, 0.0), kind=SupportNodeKind.FOOT),
        ],
        edges=[SupportEdge(id="e1", a="t1", b="f1", d_start=0.5, d_end=1.0)],
    )
    n1 = _MockNode(id="n1", source_mesh=box, mesh_sha256=key, transform=Transform(pos_xyz=(0.0, 0.0, 0.0), lift_mm=5.0), supports=sg)
    n2 = _MockNode(id="n2", source_mesh=box, mesh_sha256=key, transform=Transform(pos_xyz=(35.0, 0.0, 0.0), lift_mm=0.0))
    plate = _MockPlate(nodes=[n1, n2], selected_ids={"n1"})

    vp.set_bed((143.0, 89.0, 165.0), grid_step_mm=10.0)
    vp.sync_plate(plate)

    # Both nodes share ONE GPU mesh entry; modifying Transform must NOT rebuild it
    assert len(vp._mesh_cache) == 1
    cached_entry = vp._mesh_cache.get(key)
    n1.transform = Transform(pos_xyz=(12.0, -8.0, 0.0), rot_deg_xyz=(0.0, 0.0, 45.0), lift_mm=5.0)
    vp.sync_plate(plate)
    assert vp._mesh_cache.get(key) is cached_entry, "Transform change must NOT rebuild cached mesh VBO!"

    # Exercise all ViewportController methods cleanly
    for vm in ViewMode:
        vp.set_view_mode(vm)
    vp.set_model_opacity(0.75)
    vp.set_supports_visible(True)
    vp.set_ortho(True)
    vp.set_ortho(False)
    vp.set_camera_preset(CameraPreset.TOP)
    vp.fit_view(["n1"])
    vp.set_gizmo_mode(GizmoMode.MOVE)
    vp.set_clip_z(18.0)
    vp.set_slice_overlay(10.0, np.full((32, 32), 200, dtype=np.uint8), crop=(10, 10, 32, 32), pixel_mm=(0.05, 0.05))
    vp.set_overhang_overlay("n1", np.ones(len(box.faces), dtype=np.bool_))
    vp.set_markers("islands", [(12.0, -8.0, 10.0)])
    vp.set_ghost_mesh("hole", np.asarray(box.vertices, dtype=np.float32), np.asarray(box.faces, dtype=np.uint32))
    vp.set_rings("spacing", [(12.0, -8.0, 0.1)], [15.0])
    vp.set_marquee((10, 10, 100, 100))
    vp.set_marquee(None)
    vp.set_colliding_nodes({"n2"})
    vp.set_measure_callout((0.0, 0.0, 0.0), (12.0, -8.0, 5.0))

    # Pick surface directly on n1 center from TOP view (with clip_z cleared)
    vp.set_clip_z(None)
    vp.set_gizmo_mode(GizmoMode.NONE)
    vp.set_camera_preset(CameraPreset.TOP)
    vp.fit_view(["n1"])
    sx, sy, _ = vp.camera.world_to_screen(np.array([12.0, -8.0, 25.0]))
    pick = vp.pick_surface(sx, sy)
    assert pick.hit and pick.kind == PickKind.MODEL and pick.node_id == "n1", f"Unexpected pick: {pick}"

    # В «Правке» кубики есть у кончиков, шеек и пяток, а у концов распорок нет: их не двигают
    n1.supports = SupportGraph(
        nodes=[*sg.nodes, *(SupportNode(id=i, pos=(x, 0.0, 2.0), kind=SupportNodeKind.JOINT) for i, x in (("br_a", 0.0), ("br_b", 6.0)))],
        edges=[*sg.edges, SupportEdge(id="eb", a="br_a", b="br_b", d_start=0.8, d_end=0.8, kind=SupportEdgeKind.BRACE)],
    )
    vp.set_gizmo_mode(GizmoMode.SUPPORT_EDIT)
    vp.sync_plate(plate)
    assert sorted(h.sub_id for h in vp._gizmo.support_handles) == ["f1", "t1"]
    vp.set_gizmo_mode(GizmoMode.NONE)
    n1.supports = sg
    vp.sync_plate(plate)

    # Preview thumbnail returns valid non-null QImage
    thumb = vp.grab_preview_image((116, 116))
    assert not thumb.isNull() and thumb.width() <= 116 and thumb.height() <= 116

    # Real GL frame render smoke test (catches core-profile GL errors like glLineWidth > 1.0)
    if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
        vp.show()
        QApplication.processEvents()
        for gmode in (GizmoMode.MOVE, GizmoMode.ROTATE, GizmoMode.SCALE, GizmoMode.SUPPORT_EDIT):
            vp.set_gizmo_mode(gmode)
            img = vp.grabFramebuffer()
            assert not img.isNull()
            assert "GL Error" not in vp._hud.backend_label, f"GL error during render ({gmode}): {vp._hud.backend_label}"
        vp.hide()

    # Removing all nodes evicts cached mesh
    vp.sync_plate(_MockPlate(nodes=[], selected_ids=set()))
    assert len(vp._mesh_cache) == 0

    vp.close()
    print("[PASS] test_gpu_viewport_widget")


def test_raft_is_visible() -> None:
    """Рафт в окне — тот же, что пойдёт в печать, и меняется вместе с ножками и настройками."""
    feet, foot_d = [(0.0, 0.0), (12.0, 0.0), (0.0, 9.0)], [2.5]
    graph = SupportGraph(raft=RaftConfig(shape="plate", thickness_mm=1.0))
    for i, (x, y) in enumerate(feet):
        graph.nodes += [
            SupportNode(id=f"t{i}", pos=(x, y, 8.0), kind=SupportNodeKind.TIP),
            SupportNode(id=f"f{i}", pos=(x, y, 1.0), kind=SupportNodeKind.FOOT),
        ]
        graph.edges.append(SupportEdge(id=f"e{i}", a=f"t{i}", b=f"f{i}", d_start=0.5, d_end=1.2))
    graph.nodes.append(SupportNode(id="alone", pos=(40.0, 0.0, 1.0), kind=SupportNodeKind.FOOT))  # опоры на ней нет
    box = trimesh.creation.box((10.0, 10.0, 10.0))
    node = _MockNode("n1", box, _sha_mesh(box), Transform(pos_xyz=(-45.0, 0.0, 0.0)), supports=graph)
    plate = _MockPlate(nodes=[node])
    vp = GPUViewport(foot_d=lambda: foot_d[0])
    vp.resize(800, 600)

    def shown() -> np.ndarray:
        vp.sync_plate(plate)
        return vp._nodes["n1"].support_gpu.raft_data

    def as_printed() -> bool:
        want = build_raft_mesh(feet, graph.raft, foot_d[0]).triangles.reshape(-1, 3)
        data = shown()
        return len(data) == len(want) and np.allclose(data[:, :3], want, atol=1e-4)

    assert as_printed() and shown() is shown(), "Без изменений рафт заново не строится"
    for change in ({"shape": "contour"}, {"thickness_mm": 2.0}, {"margin_mm": 3.0}, {"slope_deg": 70.0}):
        for name, value in change.items():
            setattr(graph.raft, name, value)
        assert as_printed(), change
    foot_d[0] = 5.0
    assert as_printed(), "ножки стали толще"
    feet[1] = (20.0, 0.0)
    for n in graph.nodes[2:4]:
        n.pos = (20.0, 0.0, n.pos[2])
    assert as_printed(), "ножку передвинули"

    if os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
        vp.show()
        QApplication.processEvents()

        def colour() -> tuple[int, int, int]:
            shown()
            vp.set_camera_preset(CameraPreset.TOP)
            img = vp.grabFramebuffer()
            x, y = vp.camera.world_to_screen(np.array([5.0, 2.0, 2.0]))[:2]  # между ножками
            return img.pixelColor(round(x * vp.devicePixelRatioF()), round(y * vp.devicePixelRatioF())).getRgb()[:3]

        graph.raft.shape = "plate"
        with_raft = colour()
        graph.raft.enabled = False
        assert min(np.subtract(with_raft, colour())) > 30, (with_raft, colour())
        vp.hide()
    graph.raft.enabled = False
    assert len(shown()) == 0
    graph.raft.enabled = True
    assert as_printed()
    node.supports = SupportGraph()
    assert len(shown()) == 0
    vp.close()
    print("[PASS] test_raft_is_visible")


def test_dragged_model_stays_on_the_bed() -> None:
    """Пока круглую модель вращают мышью, она стоит на столе, а не висит над ним."""
    from slicer.model.scene import Project

    plate = Project().active_plate()
    node = plate.add_mesh(trimesh.creation.cylinder(radius=30.0, height=12.0, sections=64), name="Диск")
    vp = GPUViewport()
    vp.resize(400, 300)
    vp.sync_plate(plate)
    turned = Transform(pos_xyz=(5.0, 0.0, 0.0), rot_deg_xyz=(45.0, 30.0, 10.0), lift_mm=2.0)
    vp._apply_preview_transforms({node.node_id: turned})
    shown = vp._nodes[node.node_id].model_matrix.copy()
    node.set_transform(turned)
    assert np.allclose(shown, node.world_matrix(), atol=1e-3), shown - node.world_matrix()
    vp.close()
    print("[PASS] test_dragged_model_stays_on_the_bed")


def test_layer_picture_lies_on_the_model() -> None:
    """Точка картинки (строка, столбец) в 3D — там же, откуда её взяла нарезка: x от середины, y вверх."""
    from slicer.ui.viewport.widget import slice_quad

    res, px = (5760, 3600), (0.0344, 0.0344)
    crop = (1000, 500, 800, 300)  # x0, y0, ширина, высота
    quad = slice_quad(crop, px, res, z_mm=5.0)
    assert quad.shape == (6, 5) and np.allclose(quad[:, 2], 5.0)
    for x, y, _z, u, v in quad:
        col, row = crop[0] + u * crop[2], crop[1] + v * crop[3]
        assert abs(x - (col - res[0] / 2) * px[0]) < 1e-3 and abs(y - (res[1] / 2 - row) * px[1]) < 1e-3, (x, y, u, v)
    print("[PASS] test_layer_picture_lies_on_the_model")


def test_real_build_plate_integration() -> None:
    try:
        from slicer.model.scene import Project
    except Exception:
        print("[SKIP] test_real_build_plate_integration (slicer.model.scene unavailable)")
        return

    proj = Project()
    plate = proj.active_plate()
    cube = trimesh.creation.box((20.0, 20.0, 20.0))
    node = plate.add_mesh(cube, name="Cube")
    node.set_transform(Transform(pos_xyz=(15.0, -10.0, 0.0), rot_deg_xyz=(10.0, -20.0, 35.0), lift_mm=4.0))

    vp = GPUViewport()
    vp.resize(800, 600)
    vp.sync_plate(plate)
    assert len(vp._mesh_cache) == 1
    assert node.node_id in vp._nodes
    # Matrix computed by GPUViewport matches ModelNode.world_matrix()
    assert np.allclose(vp._nodes[node.node_id].model_matrix, node.world_matrix(), atol=1e-4)
    vp.close()
    print("[PASS] test_real_build_plate_integration")


def test_frame_counter_skips_pauses() -> None:
    """Окно рисует, только когда есть что менять. Пауза между движениями это не медленный кадр."""
    vp = GPUViewport()
    now = vp._last_frame_time
    for step in [5.0] + [0.02] * 40 + [5.0] + [0.02] * 3 + [60.0]:
        now += step
        vp._count_frame(now)
    assert 45 < vp._hud.fps < 55, vp._hud.fps
    vp.close()
    print("[PASS] test_frame_counter_skips_pauses")


def main() -> None:
    app = QApplication.instance() or QApplication(sys.argv)
    _ = app
    test_camera_math()
    test_mesh_cache_and_picking()
    test_gizmos()
    test_hud_overlays()
    test_shader_compilation()
    test_gpu_viewport_widget()
    test_layer_picture_lies_on_the_model()
    test_raft_is_visible()
    test_dragged_model_stays_on_the_bed()
    test_real_build_plate_integration()
    test_frame_counter_skips_pauses()
    print("\nALL VIEWPORT TESTS PASSED!")


if __name__ == "__main__":
    main()
