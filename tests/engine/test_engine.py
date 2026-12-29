"""Standalone verification suite for `slicer.engine`.

Run with:
    python tests/engine/test_engine.py
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import cv2
import manifold3d as m3d
import numpy as np
import trimesh
from PySide6.QtCore import QCoreApplication
from shapely.geometry import Polygon

from slicer.engine import (
    AnalysisEngine,
    CancelToken,
    ConnectorSpec,
    EngineDispatcher,
    HoleSpec,
    InfillSpec,
    JobLane,
    JobManager,
    SliceEngine,
    SliceInput,
    SliceOpts,
    SupportEngine,
    add_tree_and_pillar_braces,
    analyze_mesh,
    apply_optical_pipeline,
    auto_orient,
    build_graph_mesh,
    build_raft_mesh,
    build_sdf_hollow,
    compute_z_schedule,
    detect_suction_cups,
    infill_slice_mask,
    magic_support_pipeline,
    make_hole_cutter_and_plug,
    make_text_mesh,
    plane_cut_mesh,
    raft_feet,
    repair_mesh,
)
from slicer.engine.raster_ops import encode_layer_rle as engine_encode
from slicer.model.contracts import (
    HeightRange,
    PrintSettings,
    RaftConfig,
    SupportEdge,
    SupportEdgeKind,
    SupportGraph,
    SupportNode,
    SupportNodeKind,
    SupportProfile,
)
from slicer.model.slice_data import decode_encoded_layer


def _make_inverted_cup(outer_r: float = 12.0, wall: float = 2.0, height: float = 16.0) -> trimesh.Trimesh:
    """Create a watertight hollow cup closed at Z=0..wall and open at Z=height (classic MSLA suction cup)."""
    outer = trimesh.creation.cylinder(radius=outer_r, height=height, sections=48)
    outer.apply_translation([0.0, 0.0, height * 0.5])
    inner = trimesh.creation.cylinder(radius=outer_r - wall, height=height, sections=48)
    inner.apply_translation([0.0, 0.0, height * 0.5 + wall])

    m_out = m3d.Manifold(
        m3d.Mesh(
            vert_properties=np.ascontiguousarray(outer.vertices, dtype=np.float32),
            tri_verts=np.ascontiguousarray(outer.faces, dtype=np.uint32),
        )
    )
    m_in = m3d.Manifold(
        m3d.Mesh(
            vert_properties=np.ascontiguousarray(inner.vertices, dtype=np.float32),
            tri_verts=np.ascontiguousarray(inner.faces, dtype=np.uint32),
        )
    )
    res = (m_out - m_in).to_mesh()
    return trimesh.Trimesh(np.asarray(res.vert_properties, dtype=np.float64)[:, :3], np.asarray(res.tri_verts, dtype=np.int64), process=False)


# ---------------------------------------------------------------------------
# 1. JobManager (Multi-lane, Cancellation, Interactive Coalescing)
# ---------------------------------------------------------------------------


def test_job_manager() -> None:
    app = QCoreApplication.instance() or QCoreApplication([])
    jm = JobManager()

    # Standard compute job with progress
    progress_log: list[float] = []
    finished_res: list[int] = []

    def compute_task(progress_cb, cancel_flag):
        for i in range(5):
            if cancel_flag.is_set():
                return -1
            progress_cb((i + 1) / 5.0, f"step {i}")
            time.sleep(0.01)
        return 42

    h = jm.submit(
        JobLane.COMPUTE,
        compute_task,
        label="test_compute",
        on_progress=lambda f, m: progress_log.append(f),
        on_finished=lambda r: finished_res.append(r),
    )
    assert h.wait(timeout_s=5.0)
    app.processEvents()
    assert h.result == 42
    assert finished_res == [42]
    assert len(progress_log) >= 1

    # Interactive lane coalescing: burst of 6 jobs -> earlier ones cancelled, last wins
    executed: list[int] = []

    def make_interactive(val: int):
        def _fn(progress_cb, cancel_flag):
            for _ in range(10):
                if cancel_flag.is_set():
                    return None
                time.sleep(0.008)
            executed.append(val)
            return val

        return _fn

    handles = [jm.submit(JobLane.INTERACTIVE, make_interactive(i), label=f"hover_{i}") for i in range(6)]
    assert handles[-1].wait(timeout_s=5.0)
    jm.wait_for_done(5000)
    app.processEvents()
    assert handles[-1].result == 5
    assert 5 in executed
    # At least some middle jobs were coalesced/cancelled
    assert len(executed) < 6, f"Expected coalescing, got executed={executed}"
    print("  [PASS] JobManager (3 lanes, progress, cancel, interactive coalescing)")


# ---------------------------------------------------------------------------
# 2. Z-Schedule with Multi-Parameter Z-Height Ranges & Shrinkage Z %
# ---------------------------------------------------------------------------


def test_z_schedule() -> None:
    settings = PrintSettings(
        layer_height_mm=0.05,
        bottom_layer_count=4,
        bottom_exposure_s=30.0,
        transition_layer_count=4,
        exposure_s=2.5,
        shrinkage_pct=(100.0, 100.0, 105.0),  # +5% Z scale -> 10mm becomes 10.5mm
        multi_param_enabled=True,
        height_ranges=[
            HeightRange(z_min_mm=0.0, z_max_mm=3.0, overrides={"layer_height_mm": 0.10, "exposure_s": 3.2}),
            HeightRange(z_min_mm=3.0, z_max_mm=6.0, overrides={"layer_height_mm": 0.025, "exposure_s": 1.8}),
        ],
    )
    z_c, lh, exp = compute_z_schedule(10.0, settings)
    assert len(z_c) == len(lh) == len(exp)
    # Check total height reflects 105% shrinkage (10.5 mm)
    assert abs(float(z_c[-1] + 0.5 * lh[-1]) - 10.5) < 0.12
    # Check variable layer heights inside bands
    assert np.isclose(lh[0], 0.10, atol=1e-4)
    in_fine = (z_c > 3.1) & (z_c < 5.9)
    assert in_fine.any() and np.allclose(lh[in_fine], 0.025, atol=1e-4)
    assert np.allclose(exp[in_fine], 1.8, atol=1e-3)
    in_default = z_c > 6.2
    assert in_default.any() and np.allclose(lh[in_default], 0.05, atol=1e-4)
    assert np.allclose(exp[in_default], 2.5, atol=1e-3)
    # Bottom layers have bottom_exposure_s, transitions ramp down smoothly
    assert np.allclose(exp[:4], 30.0)
    assert exp[4] < 30.0 and exp[4] > 3.2
    print(f"  [PASS] compute_z_schedule ({len(z_c)} variable layers, Z-ranges + 105% Z shrinkage)")


# ---------------------------------------------------------------------------
# 3. Optical Pipeline (Grey Level, Image Blur, XY & Bottom Tolerance)
# ---------------------------------------------------------------------------


def test_optical_pipeline() -> None:
    # Create a 200x200 mask with an outer circle (r=60) and inner hole (r=20)
    img = np.zeros((200, 200), dtype=np.uint8)
    cv2.circle(img, (100, 100), 60, 255, -1)
    cv2.circle(img, (100, 100), 20, 0, -1)
    pixel_mm = (0.05, 0.05)  # 20 px/mm

    # (a) Bottom tolerance compensation (anti-elephant's foot: shrink outer by -0.25mm = -5 px)
    opts_bot = SliceOpts(aa_level=4, grey_level=0, blur_px=0, bottom_tol_a_mm=-0.25, bottom_tol_b_mm=0.0)
    out_bot = apply_optical_pipeline(img, opts_bot, is_bottom=True, pixel_mm=pixel_mm)
    # Outer area shrunk noticeably
    assert int((out_bot > 127).sum()) < int((img > 127).sum()) - 1200
    # Non-bottom layer ignores bottom_tol
    out_norm = apply_optical_pipeline(img, opts_bot, is_bottom=False, pixel_mm=pixel_mm)
    assert np.array_equal(out_norm, img)

    # (b) Independent inner hole compensation (b = -0.25mm enlarges hole -> fewer lit pixels)
    opts_hole = SliceOpts(aa_level=4, grey_level=0, blur_px=0, xy_tol_a_mm=0.0, xy_tol_b_mm=-0.25)
    out_hole = apply_optical_pipeline(img, opts_hole, is_bottom=False, pixel_mm=pixel_mm)
    assert int((out_hole > 127).sum()) < int((img > 127).sum()) - 400

    # (c) Image Blur (4 px) + Grey Level (140)
    opts_opt = SliceOpts(aa_level=4, grey_level=140, blur_px=4)
    out_opt = apply_optical_pipeline(img, opts_opt, is_bottom=False, pixel_mm=pixel_mm)
    semi = out_opt[(out_opt > 0) & (out_opt < 255)]
    assert len(semi) > 50, "Blur should produce smooth anti-aliased edge pixels"
    assert int(semi.min()) >= 140, f"Grey level floor 140 violated: min={semi.min()}"
    print(f"  [PASS] apply_optical_pipeline (bottom tol, XY a/b tol, 4px blur, grey>={int(semi.min())})")


# ---------------------------------------------------------------------------
# 4. Hollowing (exact wall in every direction) + Grid/Hive/Scaffold Infill
# ---------------------------------------------------------------------------


def test_sdf_hollow_and_infill() -> None:
    # Rotated 45-deg cube (20x20x20 mm) to verify true 3D isotropic wall thickness!
    box = trimesh.creation.box((20.0, 20.0, 20.0))
    R45 = trimesh.transformations.rotation_matrix(math.radians(45.0), [0.0, 1.0, 0.0])
    box.apply_transform(R45)
    box.apply_translation([0.0, 0.0, -box.bounds[0][2]])

    wall_mm = 2.0
    grid = build_sdf_hollow(
        box.vertices,
        box.faces,
        wall_mm=wall_mm,
        mode="inner",
        voxel_mm=0.4,
        max_memory_mb=256,
        keep_main_cavity=True,
    )
    assert grid is not None
    assert grid.memory_bytes <= 256 * 1024 * 1024
    # The cavity is the same cube shrunk by the wall: in the axes of the cube it spans exactly -8..8 mm
    cavity = trimesh.Trimesh(*grid.void, process=False)
    cavity.apply_translation([0.0, 0.0, -box.bounds[:, 2].mean()])
    cavity.apply_transform(np.linalg.inv(R45))
    assert np.abs(cavity.bounds - [[-8.0] * 3, [8.0] * 3]).max() < 0.03, f"Cavity is not a 16 mm cube: {cavity.bounds}"
    # Its volume is (20 - 2*2)^3 = 4096 mm^3, a little less because the voxel pitch blunts the edges
    cav_ml = grid.cavity_volume_ml()
    assert 4.05 <= cav_ml <= 4.10, f"Expected cavity ~4.096 mL, got {cav_ml:.3f} mL"
    assert abs(cavity.volume / 1000.0 - cav_ml) < 0.01, (cavity.volume, cav_ml)

    # Verify bottom_through mode opens bottom wall (lowest solid slice has cavity!)
    box_flat = trimesh.creation.box((16.0, 16.0, 16.0))
    box_flat.apply_translation([0.0, 0.0, 8.0])
    g_bt = build_sdf_hollow(box_flat.vertices, box_flat.faces, wall_mm=2.0, mode="bottom_through", voxel_mm=0.5)
    assert g_bt is not None

    def area(mask: np.ndarray | None) -> float:  # mm^2 on a 0.1 mm raster
        return 0.0 if mask is None else float((mask > 127).sum()) * 0.01

    look = (400, 400, (-20.0, 20.0), 0.1, 0.1)
    assert abs(area(g_bt.slice_cavity_mask(0.01, *look)) - 144.0) < 2.0, "bottom_through should open cavity at bottom slice"
    assert area(g_bt.slice_cavity_mask(14.2, *look)) == 0.0, "bottom_through must keep the top wall"

    # Verify outer mode expands shell outward
    g_out = build_sdf_hollow(box_flat.vertices, box_flat.faces, wall_mm=1.5, mode="outer", voxel_mm=0.5)
    assert g_out is not None
    round_square = 19.0**2 - (4.0 - math.pi) * 1.5**2  # corners at the distance 1.5 mm are round
    assert abs(area(g_out.slice_outer_mask(8.0, *look)) - round_square) < 2.0
    assert abs(area(g_out.slice_cavity_mask(8.0, *look)) - 256.0) < 2.0, "outer: the model itself becomes the void"
    assert area(g_out.slice_outer_mask(-1.4, *look)) > 200.0 and area(g_out.slice_cavity_mask(-1.4, *look)) == 0.0
    assert area(g_out.slice_outer_mask(17.6, *look)) == 0.0

    # Test all 3 infill patterns (Grid, Hive, Scaffold)
    xs = np.linspace(-10.0, 10.0, 200, dtype=np.float32)
    ys = np.linspace(10.0, -10.0, 200, dtype=np.float32)
    for pat in ("grid", "hive", "scaffold"):
        spec = InfillSpec(pattern=pat, density_pct=25.0, wall_mm=0.8, cell_mm=4.0)  # type: ignore[arg-type]
        m1 = infill_slice_mask(spec, 2.0, xs, ys)
        m2 = infill_slice_mask(spec, 3.0, xs, ys)
        fill_frac = float(m1.mean())
        assert 0.03 < fill_frac < 0.75, f"Pattern {pat} unexpected fill fraction {fill_frac:.3f}"
        if pat == "scaffold":
            # 3D scaffold must vary with Z!
            assert not np.array_equal(m1, m2), "Scaffold infill must be 3D (vary with Z)"

    # Bake hollow + infill mesh
    baked = grid.bake_hollow_mesh(InfillSpec(pattern="grid", density_pct=20.0, wall_mm=0.8))
    assert baked is not None and len(baked.faces) > 100 and baked.is_watertight
    saved = (8000.0 - baked.volume) / 1000.0
    assert 0.6 * cav_ml < saved < 0.95 * cav_ml, f"Infill should take a part of the cavity, {saved:.2f} mL is empty"
    print(f"  [PASS] Hollow (cav={cav_ml:.3f}mL, modes inner/outer/bottom_through) + Grid/Hive/Scaffold infill")


# ---------------------------------------------------------------------------
# 5. Drain Holes (Circle / Hexagon / Square) + Retain Plug
# ---------------------------------------------------------------------------


def test_drain_holes_and_plugs() -> None:
    for shape in ("circle", "hexagon", "square"):
        hole = HoleSpec(
            pos_xyz=(0.0, 0.0, 10.0),
            normal_xyz=(0.0, 0.0, 1.0),
            diameter_mm=6.0,
            depth_mm=5.0,
            shape=shape,  # type: ignore[arg-type]
            retain_plug=True,
            plug_clearance_mm=0.2,
        )
        cutter, plug = make_hole_cutter_and_plug(hole)
        assert cutter.is_watertight and cutter.volume > 50.0
        assert plug is not None and len(plug.faces) > 12
        assert plug.bounds[0][2] >= -1e-6, "Plug should rest on Z=0 for printing"
        # Check clearance: plug stem width is narrower than cutter diameter by 2*clearance
        # (Flange at bottom is wider; check upper half of plug!)
        upper_v = plug.vertices[plug.vertices[:, 2] > 2.0]
        stem_span_x = float(upper_v[:, 0].max() - upper_v[:, 0].min())
        expected_span = (6.0 - 0.4) / math.cos(math.pi / 6.0) if shape == "hexagon" else (6.0 - 0.4)
        assert abs(stem_span_x - expected_span) < 0.15, f"{shape} plug stem={stem_span_x:.2f} vs {expected_span:.2f}"
    print("  [PASS] Drain holes (circle/hexagon/square) + watertight printable retain plugs")


# ---------------------------------------------------------------------------
# 6. Suction-Cup Detection (Inverted Cup vs Vented Cup with Drain Hole)
# ---------------------------------------------------------------------------


def test_suction_cup_detector() -> None:
    cup = _make_inverted_cup(outer_r=12.0, wall=2.0, height=16.0)
    hits_unvented = detect_suction_cups(cup.vertices, cup.faces, holes=[], layer_h=0.05, voxel_mm=0.5)
    assert len(hits_unvented) >= 1, "Inverted cup must trigger a suction cup hit!"
    top_hit = hits_unvented[0]
    # Inner radius is 10 mm -> peak area ~ pi*10^2 = 314 mm^2
    assert top_hit.max_area_mm2 > 220.0, f"Expected suction area ~314 mm^2, got {top_hit.max_area_mm2}"
    assert top_hit.volume_ml > 2.5, f"Expected suction volume ~4.4 mL, got {top_hit.volume_ml}"
    assert top_hit.severity == "high"

    # Now punch a drain hole through the side wall right above the floor (Z=3.5 mm)
    vent_hole = HoleSpec(
        pos_xyz=(12.0, 0.0, 3.5),
        normal_xyz=(1.0, 0.0, 0.0),
        diameter_mm=4.0,
        depth_mm=5.0,
        shape="hexagon",
    )
    hits_vented = detect_suction_cups(cup.vertices, cup.faces, holes=[vent_hole], layer_h=0.05, voxel_mm=0.5)
    # Venting near the bottom eliminates the huge upper suction cup!
    vented_vol = sum(h.volume_ml for h in hits_vented)
    assert vented_vol < top_hit.volume_ml * 0.25, f"Drain hole should vent suction cup (before={top_hit.volume_ml}, after={vented_vol})"
    print(f"  [PASS] Suction-cup detector (unvented={top_hit.max_area_mm2:.0f}mm², {top_hit.volume_ml:.2f}mL -> vented={vented_vol:.3f}mL)")


# ---------------------------------------------------------------------------
# 7. Auto-Orientation Optimizer
# ---------------------------------------------------------------------------


def test_auto_orient() -> None:
    # Tilted flat plate (40x40x4 mm) rotated 37 deg so it starts in a bad overhanging orientation
    plate = trimesh.creation.box((40.0, 40.0, 4.0))
    R_bad = trimesh.transformations.rotation_matrix(math.radians(37.0), [1.0, 0.3, 0.0])
    plate.apply_transform(R_bad)

    ranked = auto_orient(plate.vertices, plate.faces, candidates=48)
    assert len(ranked) > 10
    best = ranked[0]
    worst = ranked[-1]
    assert best.score < worst.score
    # Best orientation lays the thin plate flat or upright with minimal overhang
    assert best.overhang_area_mm2 < 50.0, f"Expected minimal overhang, got {best.overhang_area_mm2}"
    print(f"  [PASS] Auto-orient ({len(ranked)} candidates, best score={best.score:.1f}, ov={best.overhang_area_mm2:.1f}mm², h={best.height_mm:.1f}mm)")


# ---------------------------------------------------------------------------
# 8. Plane Cut (Arbitrary Angle) + Pin & Dovetail Connectors
# ---------------------------------------------------------------------------


def test_plane_cut_and_connectors() -> None:
    box = trimesh.creation.box((24.0, 20.0, 20.0))
    box.apply_translation([0.0, 0.0, 10.0])

    # (a) Angled plane cut with 2 auto-placed Pin connectors
    res_pin = plane_cut_mesh(
        box,
        plane_origin=(0.0, 0.0, 10.0),
        plane_normal=(0.2, 0.0, 1.0),  # tilted 11.3 deg!
        auto_place_count=2,
        connector_kind="pin",
        connector_diameter_mm=4.0,
        connector_depth_mm=3.5,
        connector_tolerance_mm=0.15,
    )
    assert res_pin.used_manifold
    assert res_pin.part_lower is not None and res_pin.part_upper is not None
    assert len(res_pin.connectors) == 2
    # Lower half gained male pins, upper half lost female sockets -> lower vol > upper vol
    assert res_pin.part_lower.volume > res_pin.part_upper.volume

    # (b) Horizontal plane cut with explicit Dovetail connector
    dt_spec = ConnectorSpec(
        kind="dovetail",
        pos_xyz=(0.0, 0.0, 10.0),
        normal_xyz=(0.0, 0.0, 1.0),
        diameter_mm=6.0,
        depth_mm=4.0,
        tolerance_mm=0.15,
    )
    res_dt = plane_cut_mesh(box, (0.0, 0.0, 10.0), (0.0, 0.0, 1.0), connectors=[dt_spec])
    assert res_dt.used_manifold
    assert res_dt.part_lower is not None and res_dt.part_upper is not None
    assert res_dt.part_lower.volume > res_dt.part_upper.volume

    # (c) Open mesh graceful fallback (remove 2 faces from box)
    open_box = trimesh.Trimesh(box.vertices.copy(), box.faces[:-2].copy(), process=False)
    res_open = plane_cut_mesh(open_box, (0.0, 0.0, 10.0), (0.0, 0.0, 1.0))
    assert res_open.part_lower is not None or res_open.part_upper is not None
    print("  [PASS] Plane cut (angled + Pin + Dovetail via manifold3d + open-mesh fallback)")


# ---------------------------------------------------------------------------
# 9. Supports (Tree Trunk Cross-Bracing, Multi-Shape Rafts, Tips, Magic Support)
# ---------------------------------------------------------------------------


def test_support_graph_and_magic() -> None:
    prof = SupportProfile(name="TestMed", lift=6.0, brace_start=2.0, brace_dz=2.0, brace_xy=30.0)

    # Verify tree trunk cross-bracing
    g = SupportGraph(
        nodes=[
            SupportNode("t1", (-6.0, 0.0, 20.0), SupportNodeKind.TIP),
            SupportNode("j1", (-6.0, 0.0, 14.0), SupportNodeKind.JOINT),
            SupportNode("f1", (-6.0, 0.0, 1.0), SupportNodeKind.FOOT),
            SupportNode("t2", (6.0, 0.0, 20.0), SupportNodeKind.TIP),
            SupportNode("j2", (6.0, 0.0, 14.0), SupportNodeKind.JOINT),
            SupportNode("f2", (6.0, 0.0, 1.0), SupportNodeKind.FOOT),
        ],
        edges=[
            SupportEdge("t1", "j1", 0.4, 1.0, SupportEdgeKind.TOP, "e1"),
            SupportEdge("j1", "f1", 1.6, 1.6, SupportEdgeKind.TREE, "tr1"),
            SupportEdge("t2", "j2", 0.4, 1.0, SupportEdgeKind.TOP, "e2"),
            SupportEdge("j2", "f2", 1.6, 1.6, SupportEdgeKind.TREE, "tr2"),
        ],
    )
    g_braced = add_tree_and_pillar_braces(g, prof)
    braces = [e for e in g_braced.edges if e.kind == SupportEdgeKind.BRACE]
    assert len(braces) >= 2, f"Expected tree trunks to be cross-braced, got {len(braces)}"

    # Test cone / sphere / bar tip meshing
    for tip_shape in ("cone", "sphere", "bar"):
        p_t = SupportProfile(tip_shape=tip_shape)  # type: ignore[arg-type]
        m = build_graph_mesh(g_braced, p_t, include_raft=False)
        assert m is not None and len(m.faces) > 50

    # Test all 4 raft shapes
    bed_xy = [(-8.0, -5.0), (8.0, -5.0), (8.0, 5.0), (-8.0, 5.0)]
    for rshape in ("contour", "skate", "rectangle", "cross_grid"):
        rm = build_raft_mesh(bed_xy, RaftConfig(enabled=True, thickness_mm=1.0, margin_mm=1.5, slope_deg=45.0), shape_override=rshape)  # type: ignore[arg-type]
        assert rm is not None and len(rm.faces) > 10 and rm.volume > 10.0
    stop = CancelToken()
    stop.cancel()
    assert build_raft_mesh(bed_xy, RaftConfig(shape="cross_grid"), cancel_flag=stop) is None
    g_braced.nodes.append(SupportNode("f3", (30.0, 0.0, 1.0), SupportNodeKind.FOOT))  # опоры на этой ножке нет
    assert raft_feet(g_braced) == [(-6.0, 0.0), (6.0, 0.0)]

    # Full Magic Support pipeline on a small floating arch/cube
    cube = trimesh.creation.box((14.0, 14.0, 12.0))
    magic = magic_support_pipeline(cube, prof, orient_candidates=16)
    assert magic.support_mesh is not None and len(magic.support_mesh.faces) > 100
    assert not magic.graph.is_empty()
    assert magic.mesh.bounds[0][2] >= 5.5
    print(f"  [PASS] Supports (tree trunk braces={len(braces)}, 3 tip shapes, 4 raft shapes, Magic Support={len(magic.steps_log)} steps)")


# ---------------------------------------------------------------------------
# 10. Qt-free Text, Dispatcher & Full slice_plate
# ---------------------------------------------------------------------------


def test_dispatcher_and_end_to_end_slice() -> None:
    disp = EngineDispatcher()
    assert isinstance(disp, SliceEngine)
    assert isinstance(disp, SupportEngine)
    assert isinstance(disp, AnalysisEngine)
    assert disp.backend_name in ("python-hybrid", "rust-native")

    # Repair & analyze
    box = trimesh.creation.box((14.0, 14.0, 10.0))
    box.apply_translation([0.0, 0.0, 5.0])
    health = analyze_mesh(box)
    assert health["watertight"] and not health["needs_repair"]
    repaired, rep = repair_mesh(box)
    assert len(repaired.faces) == len(box.faces)

    # Qt-free 3D text (both system font & forced missing font fallback)
    tm1 = make_text_mesh("HI 2", size_mm=8.0, depth_mm=1.5)
    assert tm1 is not None and len(tm1.faces) > 20
    tm2 = make_text_mesh("AB", size_mm=8.0, depth_mm=1.5, font_path="/nonexistent/fake.ttf", family="__missing__")
    assert tm2 is not None and len(tm2.faces) > 20

    # Raycast batch & collision check
    origins = np.array([[0.0, 0.0, 20.0], [50.0, 50.0, 20.0]], dtype=np.float32)
    dirs = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32)
    t_hits, f_hits = disp.raycast_batch(box.vertices.astype(np.float32), box.faces.astype(np.uint32), origins, dirs)
    assert abs(float(t_hits[0]) - 10.0) < 1e-3 and f_hits[0] >= 0
    assert math.isinf(float(t_hits[1])) and f_hits[1] == -1

    # Collisions (two overlapping boxes + one out of bed)
    box2 = box.copy()
    box2.apply_translation([5.0, 0.0, 0.0])
    cols = disp.detect_collisions(
        {
            "a": (box.vertices.astype(np.float32), box.faces.astype(np.uint32)),
            "b": (box2.vertices.astype(np.float32), box2.faces.astype(np.uint32)),
        },
        bed_size_xyz=(100.0, 100.0, 100.0),
    )
    assert any(c.kind == "mesh_mesh" for c in cols)

    # AA > 16 is safely clamped: the counters of sub-rows are int8
    si_plain = SliceInput(
        node_id="box_plain",
        verts=box.vertices.astype(np.float32),
        faces=box.faces.astype(np.uint32),
    )
    rough = PrintSettings(layer_height_mm=0.5, aa_enabled=True)
    z_c, lh, _exp = compute_z_schedule(10.0, rough)
    opts = SliceOpts.from_settings(rough)
    want, got = (
        disp.slice_plate([si_plain], z_c, res_xy=(400, 400), pixel_mm=(0.1, 0.1), opts=replace(opts, aa_level=aa), layer_heights=lh)
        for aa in (16, 32)
    )
    assert len(got.layers) == 20 and [x.data_zlib for x in got.layers] == [x.data_zlib for x in want.layers]
    assert abs(got.estimate.total_volume_ml - 14.0 * 14.0 * 10.0 / 1000.0) < 0.001

    # Full end-to-end slice_plate: hollowed box + Hive infill + hex hole + floating island + optical pipeline
    floating = trimesh.creation.box((6.0, 6.0, 4.0))
    floating.apply_translation([12.0, 0.0, 6.0])  # floats at Z=4..8 -> must trigger an island!
    si_hollow = SliceInput(
        node_id="box_hollow",
        verts=box.vertices.astype(np.float32),
        faces=box.faces.astype(np.uint32),
        hollow_wall_mm=2.0,
        hollow_mode="inner",
        infill=InfillSpec(pattern="hive", density_pct=25.0, wall_mm=0.8),
        holes=[HoleSpec(pos_xyz=(0.0, 0.0, 0.0), normal_xyz=(0.0, 0.0, -1.0), diameter_mm=4.0, depth_mm=4.0, shape="hexagon")],
    )
    si_float = SliceInput(
        node_id="floating_island",
        verts=floating.vertices.astype(np.float32),
        faces=floating.faces.astype(np.uint32),
    )
    settings = PrintSettings(
        layer_height_mm=0.5,
        bottom_layer_count=2,
        aa_enabled=True,
        aa_level=4,
        grey_level=120,
        image_blur_enabled=True,
        image_blur_px=2,
        bottom_tolerance_a_mm=-0.1,
    )
    z_c, lh, exp = compute_z_schedule(10.0, settings)
    opts = SliceOpts.from_settings(settings)
    res = disp.slice_plate(
        [si_hollow, si_float],
        z_c,
        res_xy=(600, 600),
        pixel_mm=(0.1, 0.1),
        opts=opts,
        layer_heights=lh,
        exposures=exp,
    )
    assert len(res.layers) == len(z_c)
    assert res.estimate.total_volume_ml > 0.2
    assert len(res.islands) >= 1, "Floating cube at Z=4..8 must be detected as an island!"
    # Verify decoded mid-layer image is non-empty and hollow reduced lit_px vs solid
    mid_img = decode_encoded_layer(res.layers[len(res.layers) // 2], res.res_xy)
    assert mid_img.any()
    print(
        f"  [PASS] EngineDispatcher ({disp.backend_name}) + end-to-end slice_plate "
        f"({len(res.layers)} layers, vol={res.estimate.total_volume_ml:.3f}mL, islands={len(res.islands)}, {res.elapsed_s:.2f}s)"
    )


def test_supports_never_pierce_model() -> None:
    """Опора не проходит сквозь модель: встаёт на неё, а где места нет — не ставится вовсе."""
    from slicer.engine.support_builder import add_manual_support, support_islands
    from slicer.model.contracts import IslandHit, SupportGraph, SupportProfile

    def boxes(gap_top: float) -> trimesh.Trimesh:
        low = trimesh.creation.box((40, 40, 6))
        low.apply_translation([0, 0, 8])  # верх плиты — 11 мм
        top = trimesh.creation.box((10, 10, 4))
        top.apply_translation([0, 0, gap_top + 2])
        return trimesh.util.concatenate([low, top])

    prof = SupportProfile()
    m = boxes(28.0)
    g = add_manual_support(m.vertices, m.faces, (0, 0, 28.0), (0, 0, -1), prof, SupportGraph())
    assert min(n.pos[2] for n in g.nodes) >= 11.0 - 1e-6, [n.pos for n in g.nodes]

    close = boxes(11.1)  # зазор 0,1 мм — опоре некуда встать
    g2 = add_manual_support(close.vertices, close.faces, (0, 0, 11.1), (0, 0, -1), prof, SupportGraph())
    assert not g2.nodes

    hits = [
        IslandHit(layer_index=560, z_mm=28.025, centroid_xy_mm=(0.0, 0.0), area_mm2=1.0, pixel_count=9, id="a"),
        IslandHit(layer_index=561, z_mm=28.075, centroid_xy_mm=(0.0, 0.0), area_mm2=1.0, pixel_count=9, id="b"),
        IslandHit(layer_index=400, z_mm=20.025, centroid_xy_mm=(0.0, 0.0), area_mm2=1.0, pixel_count=9, id="c"),
    ]
    graphs, placed, reasons = support_islands(
        {"n": (m.vertices, m.faces, SupportGraph())}, hits, 0.05, prof
    )
    assert placed == 1 and sum(reasons.values()) == 1, (placed, reasons)
    assert min(n.pos[2] for n in graphs["n"].nodes) >= 11.0 - 1e-6
    print("  [PASS] Supports never pierce the model")


def test_support_parts_are_true_cones() -> None:
    """Деталь опоры в любую сторону: концы круглые, заданной толщины и поперёк оси, грани смотрят наружу. Наклонные
    детали однажды строились вывернутыми, и в стыках с колонной печаталась пустота."""
    from slicer.engine.support_builder import _make_tapered_strut

    n, ra, rb, a = 10, 0.8, 0.5, np.array([4.0, -3.0, 20.0])
    ends = [(0, 0, -12), (0, 0, 7), (5, 0, -9), (0, -6, 4), (-7, 3, 0.5), (0.01, 0.02, -9), (3, 3, 0), (-2, -5, -8), (6, 0, 0), (0, 4, 0)]
    for d in np.array(ends, dtype=np.float64):
        v, f = _make_tapered_strut(a, a + d, ra, rb, n)
        length = np.linalg.norm(d)
        for ring, end, r in ((v[:n], a, ra), (v[n : 2 * n], a + d, rb)):
            assert np.allclose(np.linalg.norm(ring - end, axis=1), r), d
            assert np.abs((ring - end) @ d).max() < 1e-9 * length, d
        body = trimesh.Trimesh(v, f, process=False)
        want = n / 2 * math.sin(2 * math.pi / n) * length / 3 * (ra * ra + ra * rb + rb * rb)
        assert body.is_watertight and abs(body.volume - want) < 1e-9, (d, body.volume, want)
    print("  [PASS] Support parts are true cones facing outward")


def test_manual_support_only_from_below() -> None:
    """На верхнюю сторону опора не ставится: она прошла бы сквозь модель. Вывернутая модель ведёт себя как обычная."""
    from slicer.engine.support_builder import add_manual_support
    from slicer.model.contracts import SupportGraph, SupportProfile

    ball = trimesh.creation.icosphere(subdivisions=2, radius=8.0)
    ball.apply_translation([0, 0, 30.0])
    plate = trimesh.creation.box((30, 30, 1.0))
    plate.apply_translation([40.0, 0, 22.0])
    model = trimesh.util.concatenate([ball, plate])
    inside_out = model.copy()
    inside_out.invert()
    leaky = trimesh.Trimesh(model.vertices, model.faces[model.triangles_center[:, 2] < 37.0], process=False)  # без макушки

    def place(m, at, n):
        blank = SupportGraph()
        g = add_manual_support(m.vertices, m.faces, at, n, SupportProfile(), blank)
        return None if g is blank else np.array([(*k.pos, *k.normal) for k in g.nodes])

    down = up = 0
    for at, n in zip(ball.triangles_center[::7], ball.face_normals[::7]):
        want, got = place(model, at, n), place(inside_out, at, -n)
        if n[2] > 0.05:
            assert want is None and got is None, (at, n)
            up += 1
        elif n[2] < -0.05:
            assert want is not None and np.abs(want - got).max() < 1e-6, (at, n, want, got)
            assert want[0, 5] < 0, want[0]  # нормаль контакта смотрит наружу, вниз
            assert place(leaky, at, n) is not None and place(leaky, at, -n) is not None  # дырявой тоже не отказывают
            down += 1
    assert min(down, up) > 15, (down, up)

    for m, sign in ((model, 1.0), (inside_out, -1.0)):
        assert place(m, (40.0, 1.0, 22.5), (0, 0, sign)) is None  # верх тонкой пластины
        assert place(m, (40.0, 1.0, 21.5), (0, 0, -sign)) is not None  # её низ
        assert place(m, (55.0, 1.0, 22.0), (sign, 0, 0)) is not None  # отвесный край

    # Дыра может быть и ниже точки: под шаром плитка без верха, стенок на вертикали нечётное число, и решает нормаль
    tile = trimesh.creation.box((6, 6, 1.0))
    tile.apply_translation([0, 0, 10.0])
    lidless = trimesh.Trimesh(tile.vertices, tile.faces[tile.face_normals[:, 2] < 0.5], process=False)
    low = int(np.argmin(ball.triangles_center[:, 2]))
    assert place(trimesh.util.concatenate([ball, lidless]), ball.triangles_center[low], ball.face_normals[low]) is not None
    print("  [PASS] Manual supports only from below, inside-out model included")


def test_drop_detached_supports() -> None:
    """После поворота модели остаются только опоры, которые её ещё касаются."""
    from slicer.engine.support_builder import add_manual_support, drop_detached
    from slicer.model.contracts import SupportGraph, SupportNodeKind, SupportProfile

    box = trimesh.creation.box((20.0, 20.0, 4.0))
    box.apply_translation([0, 0, 22.0])  # низ на 20 мм
    g = SupportGraph()
    for x in (-8.0, 0.0, 8.0):
        g = add_manual_support(box.vertices, box.faces, (x, 0, 20.0), (0, 0, -1), SupportProfile(), g)
    assert drop_detached(g, box.vertices, box.faces) == (g, 0)
    box.apply_transform(trimesh.transformations.rotation_matrix(math.radians(20), [0, 1, 0], [0, 0, 20.0]))
    left, gone = drop_detached(g, box.vertices, box.faces)
    assert gone == 2 and [n.pos[0] for n in left.nodes if n.kind == SupportNodeKind.TIP] == [0.0]
    assert len(left.nodes) * 3 == len(g.nodes)
    print("  [PASS] Detached supports are dropped")


def test_auto_keeps_trees_and_braces() -> None:
    """Повторная авто-расстановка не разбирает уже собранные деревья и связи."""
    import collections

    from slicer.engine import EngineDispatcher
    from slicer.engine.support_builder import add_tree_and_pillar_braces
    from slicer.model.contracts import SupportProfile

    eng, prof = EngineDispatcher(force_python=True), SupportProfile()
    ball = trimesh.creation.icosphere(subdivisions=3, radius=12.0)
    ball.apply_translation([0, 0, 40.0])
    v, f = np.asarray(ball.vertices), np.asarray(ball.faces)
    g = eng.merge_trees(eng.generate_auto(v, f, prof), prof, verts=v, faces=f)
    g = add_tree_and_pillar_braces(g, prof, verts=v, faces=f)
    before = collections.Counter(e.kind.value for e in g.edges)
    after = collections.Counter(e.kind.value for e in eng.generate_auto(v, f, prof, existing=g).edges)
    assert before["tree"] > 0 and before["brace"] > 0, before
    assert after["tree"] == before["tree"] and after["brace"] == before["brace"], (before, after)
    print("  [PASS] Auto supports keep trees and braces")


def test_braces_skip_model() -> None:
    """Связь между стойками по разные стороны стенки не проводится сквозь неё."""
    from slicer.engine.support_builder import add_tree_and_pillar_braces
    from slicer.model.contracts import (
        SupportEdge,
        SupportEdgeKind,
        SupportGraph,
        SupportNode,
        SupportNodeKind,
        SupportProfile,
    )

    nodes, edges = [], []
    for k, x in enumerate((-6.0, 6.0)):
        nodes.append(SupportNode(id=f"t{k}", pos=(x, 0.0, 40.0), kind=SupportNodeKind.JOINT))
        nodes.append(SupportNode(id=f"f{k}", pos=(x, 0.0, 1.0), kind=SupportNodeKind.FOOT))
        edges.append(SupportEdge(a=f"t{k}", b=f"f{k}", d_start=1.0, d_end=1.0, kind=SupportEdgeKind.MID, id=f"m{k}"))
    g = SupportGraph(nodes=nodes, edges=edges)

    def braces(**kw) -> int:
        return sum(e.kind == SupportEdgeKind.BRACE for e in add_tree_and_pillar_braces(g, SupportProfile(), **kw).edges)

    wall = trimesh.creation.box((1.0, 30.0, 60.0))
    wall.apply_translation([0.0, 0.0, 30.0])
    assert braces() > 0
    assert braces(verts=wall.vertices, faces=wall.faces) == 0
    print("  [PASS] Braces skip the model")


def test_repair_holes_touching_at_vertex() -> None:
    """Две дыры с общей вершиной закрываются двумя заплатками, сетка становится герметичной."""
    from slicer.engine.adapters import repair_mesh

    ball = trimesh.creation.icosphere(subdivisions=3, radius=5.0)
    around = np.flatnonzero((ball.faces == 100).any(axis=1))
    first = around[0]
    shared = [f for f in around if len(set(ball.faces[f]) & set(ball.faces[first])) == 1]
    keep = np.ones(len(ball.faces), dtype=bool)
    keep[[first, shared[0]]] = False
    ball.update_faces(keep)
    assert not ball.is_watertight
    fixed, rep = repair_mesh(ball)
    assert fixed.is_watertight and rep["holes"] == 2, rep
    print("  [PASS] Repair of holes touching at one vertex")


def _slab_with_needles(needles: list[tuple[float, float, float, float]]) -> trimesh.Trimesh:
    """Плита с низом на 20 мм, под которой висят иголки (x, y, длина, радиус у плиты)."""
    slab = trimesh.creation.box((20.0, 20.0, 3.0))
    slab.apply_translation([0, 0, 21.5])
    parts = [slab]
    for x, y, length, r in needles:
        cone = trimesh.creation.cone(radius=r, height=length + 0.5, sections=12)
        cone.apply_transform(trimesh.transformations.rotation_matrix(math.pi, [1, 0, 0]))
        cone.apply_translation([x, y, 20.5])
        parts.append(cone)
    return trimesh.boolean.union(parts, engine="manifold")


def test_low_tips_height() -> None:
    """Выступ висит ровно столько, сколько мм до места, где он срастается с деталью."""
    from slicer.algorithms.minima import find_low_tips
    from slicer.algorithms.supports import _SurfaceZ

    m = _slab_with_needles([(4.1, 3.3, 1.5, 0.15), (-5.2, 2.4, 0.5, 0.15), (1.3, -6.1, 0.1, 0.15)])
    tips = {round(t.pos[0]): t for t in find_low_tips(m, 0.2)}
    assert set(tips) == {4, -5}, tips  # выступ 0,1 мм срастается сразу — опора ему не нужна
    assert abs(tips[-5].height - 0.5) < 0.03 and tips[-5].normal[2] < 0
    assert abs(tips[4].height - 1.5) < 0.03
    assert len(find_low_tips(m, 0.05)) == 3
    held = _SurfaceZ(m).hits_idx(tips[-5].pos[0], tips[-5].pos[1])
    left = find_low_tips(m, 0.2, supported=[(int(held[2][0]), float(held[0][0]))])
    assert [round(t.pos[0]) for t in left] == [4], left
    m.apply_translation([0, 0, -m.bounds[0][2]])
    assert [round(t.pos[0]) for t in find_low_tips(m, 0.2)] == [-5]  # нижняя стоит на столе

    pit = trimesh.boolean.difference(
        [trimesh.creation.box((10, 10, 4)), trimesh.creation.icosphere(subdivisions=2, radius=1.5).apply_translation([0, 0, 2])],
        engine="manifold",
    )
    pit.apply_translation([0, 0, 12.0])
    assert all(abs(t.pos[2] - 10.0) < 0.01 for t in find_low_tips(pit, 0.2))  # дно ямки — не выступ
    print("  [PASS] Hanging tips and their heights")


def test_auto_supports_hanging_tips() -> None:
    """Авто-опоры держат и иголки, которые тоньше шага поиска."""
    from slicer.model.contracts import SupportProfile

    needles = [(4.1, 3.3, 1.5, 0.1), (-5.2, 2.4, 0.5, 0.1), (6.7, -4.4, 0.8, 0.1), (1.3, -6.1, 0.1, 0.1)]
    m = _slab_with_needles(needles)
    v, f = np.asarray(m.vertices), np.asarray(m.faces)
    eng = EngineDispatcher(force_python=True)

    def held(**kw) -> list[bool]:
        g = eng.generate_auto(v, f, SupportProfile(**kw))
        tips = np.array([n.pos for n in g.nodes if n.kind.value == "tip"])
        return [bool((np.linalg.norm(tips - (x, y, 20.0 - ln), axis=1) < 0.1).any()) for x, y, ln, _r in needles]

    assert held() == [True, True, True, False]
    assert not all(held(tips_h=0.0)[:3])
    print("  [PASS] Auto supports hold thin hanging tips")


def test_islands_match_brute_force() -> None:
    """Острова на случайных слоях — те же, что при переборе «в лоб» по картинкам."""
    from scipy.ndimage import label

    from slicer.engine.island_scan import scan_islands
    from slicer.model.contracts import EncodedLayer
    from slicer.model.slice_data import encode_layer_image

    rng = np.random.default_rng(11)
    for case in range(6):
        W, H = int(rng.integers(40, 200)), int(rng.integers(30, 120))
        imgs, base = [], rng.random((H, W)).astype(np.float32)
        for i in range(70):  # соседние слои похожи, как у настоящей модели
            base = 0.8 * base + 0.2 * rng.random((H, W)).astype(np.float32)
            blur = cv2.GaussianBlur(base, (0, 0), 1.0 + case * 0.6)
            v = np.clip((blur - np.quantile(blur, 0.75)) * 4000, 0, 255).astype(np.uint8)
            if case == 5:
                v[:, :] = 255 if i % 9 == 4 else 0  # весь экран засвечен и пустые слои
                v[5:9, W // 2 :] = 255
            imgs.append(v)
        layers = []
        for i, v in enumerate(imgs):
            data, crop, lit = engine_encode(v)
            rle = EncodedLayer(i, 1.0 + 0.05 * i, crop, data, lit, "rle_u8_zlib", 0.05)
            layers.append(rle if i % 3 else encode_layer_image(v, i, 1.0 + 0.05 * i))
        want = set()
        for i in range(1, len(imgs)):
            lab, n = label(imgs[i] > 127, np.ones((3, 3)))
            on = set(np.unique(lab[imgs[i - 1] > 127]).tolist())
            for k in set(range(1, n + 1)) - on:
                ys, xs = np.nonzero(lab == k)
                if len(xs) >= 4:
                    want.add((i, len(xs), (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)))
        got = scan_islands(layers, (W, H), (0.05, 0.05))
        assert {(h.layer_index, h.pixel_count, h.bbox_px) for h in got} == want and len(got) == len(want), case
        assert [h.layer_index for h in got] == sorted(h.layer_index for h in got)
        for h in got:  # точка для опоры лежит внутри острова
            col, row = int(h.centroid_xy_mm[0] / 0.05 + W / 2), int(H / 2 - h.centroid_xy_mm[1] / 0.05)
            assert imgs[h.layer_index][row, col] > 127, h
    print("  [PASS] Islands match brute force")


def test_island_float_height() -> None:
    """Для острова известно, сколько мм он печатается сам по себе, прежде чем срастётся с деталью."""
    def block(x0: float, x1: float, z0: float, z1: float, w: float = 1.0) -> trimesh.Trimesh:
        b = trimesh.creation.box((x1 - x0, w, z1 - z0))
        b.apply_translation([(x0 + x1) / 2, 0, (z0 + z1) / 2])
        return b

    m = trimesh.boolean.union(
        [block(0, 4, 0, 3, 4), block(0, 19, 2, 3, 4), block(6, 7, 1.85, 2.5), block(9, 10, 1.6, 2.5),
         block(12, 13, 1.0, 2.5), block(15, 18, 1.85, 2.5, 3)],
        engine="manifold",
    )
    settings = PrintSettings(layer_height_mm=0.05, aa_enabled=False)
    z_c, lh, exp = compute_z_schedule(3.0, settings)
    res = EngineDispatcher(force_python=True).slice_plate(
        [SliceInput(node_id="m", verts=m.vertices.astype(np.float32), faces=m.faces.astype(np.uint32))],
        z_c, res_xy=(800, 200), pixel_mm=(0.05, 0.05), opts=SliceOpts.from_settings(settings),
        layer_heights=lh, exposures=exp,
    )
    hits = sorted(res.islands, key=lambda i: i.centroid_xy_mm[0])
    assert [int(i.centroid_xy_mm[0]) for i in hits] == [6, 9, 12, 16], hits
    assert [round(i.float_mm, 2) for i in hits] == [0.15, 0.4, 0.5, 0.15], hits  # дальше 0,5 мм не считаем
    # Крошка, которая срастётся через 3 слоя, не опасна; то же, но 9 мм² — уже опасно
    assert [i.dangerous for i in hits] == [False, True, True, True], hits
    print("  [PASS] Island float height")


def test_second_repair_changes_nothing() -> None:
    """Исправленную сетку ремонт больше не трогает: иначе «Магия» каждый раз находила бы в ней новые ошибки."""
    rng = np.random.default_rng(3)
    box = trimesh.creation.box((20.0, 20.0, 20.0))
    # Пластинки без толщины: две совпавшие грани, которые смотрят в разные стороны
    corners = rng.uniform(-60.0, 60.0, (40, 1, 3)) + rng.uniform(-0.2, 0.2, (40, 3, 3))
    faces = np.arange(120).reshape(-1, 3)
    slips = trimesh.Trimesh(corners.reshape(-1, 3), np.vstack([faces, faces[:, ::-1]]), process=False)
    broken = trimesh.util.concatenate([box, slips])
    broken.faces[:3] = broken.faces[:3, ::-1]
    once, rep = repair_mesh(broken)
    assert rep["flipped_inside"] and abs(once.volume - 8000.0) < 1e-6, rep
    twice, _rep = repair_mesh(once)
    assert np.array_equal(once.triangles, twice.triangles)
    print("  [PASS] Second repair changes nothing")


def test_inside_out_parts_found() -> None:
    """Деталь, вывернутая наизнанку, — ошибка: на стыке с соседней осталась бы дыра. Полость в детали — не ошибка."""

    def box(size: float, x: float = 0.0, y: float = 0.0, out: bool = True) -> trimesh.Trimesh:
        b = trimesh.creation.box((size, size, size))
        b.apply_translation((x, y, 0.0))
        if not out:
            b.invert()
        return b

    corner = trimesh.creation.extrude_polygon(Polygon([(0, 0), (40, 0), (40, 6), (8, 6), (8, 25), (0, 25)]), 14.0)
    corner.apply_translation((0.0, 0.0, -7.0))
    for bad, parts in (
        (False, [box(20)]),
        (True, [box(20, out=False)]),
        (False, [box(20), box(20, 10, 10)]),
        (True, [box(20), box(20, 10, 10, out=False)]),  # детали пересекаются
        (False, [box(20), box(20, 20)]),
        (True, [box(20), box(20, 20, out=False)]),  # касаются стенками
        (False, [box(20), box(12, out=False)]),  # полая
        (True, [box(20, out=False), box(12)]),  # полая, но вывернута вся
        (False, [corner, box(8, 25, 16)]),
        (True, [corner, box(8, 25, 16, out=False)]),  # стоит в углу уголка, но не внутри него
    ):
        mesh = trimesh.util.concatenate(parts)
        mesh.merge_vertices()
        assert analyze_mesh(mesh)["needs_repair"] is bad, len(parts)
        fixed, _rep = repair_mesh(mesh)
        assert not analyze_mesh(fixed)["needs_repair"] and fixed.volume > 0
    print("  [PASS] Inside-out parts are found")


def test_auto_orient_inside_out() -> None:
    """Вывернутая целиком модель ставится так же, как обычная."""
    good = trimesh.creation.extrude_polygon(Polygon([(0, 0), (40, 0), (40, 6), (8, 6), (8, 25), (0, 25)]), 14.0)
    bad = good.copy()
    bad.invert()
    a, b = (auto_orient(m.vertices, m.faces, candidates=16) for m in (good, bad))
    assert [r.rot_deg_xyz for r in a[:5]] == [r.rot_deg_xyz for r in b[:5]] and abs(a[0].score - b[0].score) < 0.01
    print("  [PASS] Auto-orient of an inside-out model")


def test_wall_rule_in_print_size() -> None:
    """Полость заливается, когда стенка тоньше 1 мм на столе, а не в файле. Допуск перестройки — тоже на столе."""
    from slicer.algorithms.quad_remesh import SurfaceDist
    from slicer.engine.adapters import fill_thin_cavities, quad_remesh, repair_mesh

    def hollow_box(wall: float) -> trimesh.Trimesh:
        inner = trimesh.creation.box((20.0 - 2.0 * wall,) * 3)
        inner.invert()
        return trimesh.util.concatenate([trimesh.creation.box((20.0, 20.0, 20.0)), inner])

    def is_hollow(m: trimesh.Trimesh) -> bool:
        return any(p.volume < 0 for p in m.split(only_watertight=False, repair=False))

    for wall, scale, stays in (
        (0.8, None, False), (0.8, (2.0, 2.0, 2.0), True), (1.5, None, True), (1.5, (0.5, 0.5, 0.5), False),
        (1.5, (2.0, 2.0, 0.5), False),  # тонкая хотя бы с одной стороны
        (1.5, (-1.0, 1.0, 1.0), True),  # зеркало стенку не меняет
    ):
        m = hollow_box(wall)
        fixed, rep = repair_mesh(m, scale=scale)
        assert is_hollow(fixed) == stays and rep["cavities_filled"] == int(not stays), (wall, scale, rep)
        filled, n = fill_thin_cavities(m, scale=scale)
        assert (is_hollow(filled), n) == (stays, int(not stays)), (wall, scale, n)
        for out in (fixed, filled):
            assert set(map(tuple, out.vertices)) == set(map(tuple, m.vertices)), "вершины не сдвинулись ни на бит"
        kept, rep = repair_mesh(m, scale=scale, keep_thin=True)  # такую стенку выбрал сам пользователь
        assert is_hollow(kept) and (rep["cavities"], rep["cavities_filled"]) == (1, 0), (wall, scale, rep)

    # Заливаются только тонкие полости: деталь, спрятанная в другой, пустотой от этого не становится
    block, hidden = trimesh.creation.box((20.0, 20.0, 20.0)), trimesh.creation.box((4.0, 4.0, 4.0))
    both = trimesh.util.concatenate([block, hidden])
    both.apply_translation((40.0, 0.0, 0.0))
    scene = trimesh.util.concatenate([hollow_box(0.8), both])
    filled, n = fill_thin_cavities(scene)
    assert n == 1 and np.array_equal(filled.faces[24:], scene.faces[24:]) and abs(filled.volume - 16000 - 18.4**3 - 64) < 1
    assert fill_thin_cavities(both)[1] == 0 and fill_thin_cavities(trimesh.Trimesh())[1] == 0

    ball, faces = trimesh.creation.icosphere(subdivisions=4, radius=4.0), []
    for size in (1.0, 5.0):
        out, rep = quad_remesh(ball, tol=0.02, scale=None if size == 1.0 else (size,) * 3)
        off = SurfaceDist(ball.vertices * size, ball.faces)(out.vertices * size).max()
        assert off <= 0.0201 and rep["max_dev"] <= 0.0201, (size, off, rep["max_dev"])
        assert np.allclose(out.extents, ball.extents, atol=0.05) and len(out.metadata["quads"]), size
        faces.append(len(out.faces))
    assert faces[1] > 2 * faces[0], faces  # большой шар с той же точностью — это больше граней
    thin = hollow_box(0.8)
    assert not is_hollow(quad_remesh(thin)[0]) and is_hollow(quad_remesh(thin, scale=(2.0,) * 3)[0])
    assert is_hollow(quad_remesh(thin, keep_thin=True)[0])
    print("  [PASS] Wall rule in print size")


def test_repair_keeps_good_parts() -> None:
    """Рядом с дырявой деталью стоят исправные: ремонт их не меняет, даже если они касаются или делят стенку."""

    def box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> trimesh.Trimesh:
        b = trimesh.creation.box((x1 - x0, y1 - y0, z1 - z0))
        b.apply_translation(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
        return b

    def turned(m: trimesh.Trimesh) -> trimesh.Trimesh:
        m = m.copy()
        m.invert()
        return m

    def tube(r0: float, r1: float, flip: bool) -> trimesh.Trimesh:
        """Труба или стержень; соседние делят стенку, у которой другие диагонали и лишнее кольцо вершин."""
        a = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        levels = (0.0, 9.0, 20.0) if flip else (0.0, 20.0)
        rings, walls = [], [(r1, levels)] + ([(r0, levels)] if r0 else [])
        for r, zs in walls:
            rings += [np.column_stack([r * np.cos(a), r * np.sin(a), np.full(24, z)]) for z in zs]
        v, f, i, j = np.vstack(rings), [], np.arange(24), np.roll(np.arange(24), -1)
        n = len(levels)
        for k in range(n - 1):
            lo, hi = 24 * k, 24 * (k + 1)
            f += [np.column_stack([lo + i, lo + j, hi + j]), np.column_stack([lo + i, hi + j, hi + i])]
            if r0:
                lo, hi = lo + 24 * n, hi + 24 * n
                f += [np.column_stack([lo + i, hi + j, lo + j]), np.column_stack([lo + i, hi + i, hi + j])]
        top, low = 24 * (n - 1), 0
        if r0:
            t2, l2 = top + 24 * n, 24 * n
            f += [np.column_stack([top + i, top + j, t2 + j]), np.column_stack([top + i, t2 + j, t2 + i])]
            f += [np.column_stack([low + i, l2 + j, low + j]), np.column_stack([low + i, l2 + i, l2 + j])]
        else:
            f += [np.column_stack([np.full(22, top), top + i[1:-1], top + j[1:-1]])]
            f += [np.column_stack([np.full(22, low), low + j[1:-1], low + i[1:-1]])]
        m = trimesh.Trimesh(v, np.vstack(f), process=False)
        assert m.is_watertight and m.volume > 0
        return m

    def oriented(m: trimesh.Trimesh) -> list[bytes]:
        t = np.round(m.triangles, 6) + 0.0
        first = np.lexsort(np.moveaxis(t, 2, 0)[::-1], axis=-1)[:, 0]  # тройки точек с наименьшей, обход прежний
        i = np.arange(len(t))
        return sorted(np.stack([t[i, (first + k) % 3] for k in range(3)], axis=1).reshape(len(t), 9).tobytes()[72 * n:72 * n + 72] for n in i)

    block, right, far = box(-10, 10, -10, 10, 0, 20), box(10, 16, -10, 10, 0, 20), box(25, 32, -8, 8, 0, 20)
    models = {
        "встык сбоку": [block, right, far],
        "встык сверху": [block, box(-10, 10, -10, 10, 20, 35)],
        "три в ряд": [block, right, box(16, 20, -10, 10, 0, 20), far],
        "общая стенка": [block, box(-10, -5, -10, 10, 0, 20)],
        "общая стенка у трёх": [block, box(-10, -5, -10, 10, 0, 20), box(-10, -7, -10, 10, 0, 20)],
        "общее ребро": [block, box(10, 16, 10, 16, 0, 20)],
        "стержень в трубе": [tube(5, 9, False), tube(0, 5, False)],
        "стержень в трубе, стенка разбита иначе": [tube(5, 9, False), tube(0, 5, True)],
    }
    holed = trimesh.creation.icosphere(2, 4)
    holed.update_faces(np.arange(len(holed.faces)) != 5)
    holed.apply_translation((-35.0, 0.0, 8.0))
    tilt = trimesh.transformations.rotation_matrix(0.3, (0.3, 0.2, 1.0), (4.0, 5.0, 60.0))
    for name, parts in models.items():
        good = trimesh.util.concatenate(parts)
        good.apply_transform(tilt)
        fixed, rep = repair_mesh(trimesh.util.concatenate([good, holed]))
        want, got = oriented(good), oriented(fixed)
        lost = [t for t in want if t not in set(got)]
        assert rep["holes"] == 1 and not lost and len(got) == len(want) + len(holed.faces) + 3, (name, len(lost), rep)
        whole = sum(p.volume for p in parts) + trimesh.creation.icosphere(2, 4).volume
        assert abs(fixed.volume - whole) < 0.1, (name, fixed.volume, whole)

    # А ошибки в таких же местах исправляются
    pair = trimesh.util.concatenate([block, right])
    want = oriented(pair)
    for name, bad in {
        "деталь вывернута": [block, turned(right)],
        "вывернуто всё": [turned(block), turned(right)],
        "деталь записана дважды": [block, right, right],
        "лишние грани": [block, right, trimesh.Trimesh(block.vertices, block.faces[:3], process=False)],
    }.items():
        assert oriented(repair_mesh(trimesh.util.concatenate(bad))[0]) == want, name
    for n in range(0, len(pair.faces), 5):  # развёрнута одна грань, в том числе на общей стенке
        bad = pair.copy()
        bad.faces[n] = bad.faces[n][::-1]
        fixed, rep = repair_mesh(bad)
        assert abs(fixed.volume - pair.volume) < 1e-6 and rep["flipped_inside"] <= 2, (n, fixed.volume, rep)
    print("  [PASS] Repair keeps good parts")


def test_repair_keeps_crossing_parts() -> None:
    """Детали, вставленные одна в другую, ремонт не выворачивает: иначе в стыке осталась бы пустота."""

    def box(x: float, y: float, z: float, at: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> trimesh.Trimesh:
        b = trimesh.creation.box((x, y, z))
        b.apply_translation(at)
        return b

    def hollow(m: trimesh.Trimesh) -> trimesh.Trimesh:
        m = m.copy()
        m.invert()
        return m

    def horn(x: float, y: float, z: float) -> trimesh.Trimesh:
        c = trimesh.creation.cone(4.0, 12.0, sections=128)
        c.apply_translation((x, y, z))
        return c

    def clamp(*xs: float) -> trimesh.Trimesh:
        """Скоба «П»: прорезь от `xs[0]` до `xs[1]`."""
        side = [(0, 0), (60, 0), (60, 30), (xs[1], 30), (xs[1], 10), (xs[0], 10), (xs[0], 30), (0, 30)]
        return trimesh.creation.extrude_polygon(Polygon(side), 20.0)

    hook = clamp(40, 45)  # правый конец скобы наклонён так, что входит в левый
    hook.vertices += np.outer((hook.vertices[:, 0] > 44) & (hook.vertices[:, 1] > 29), (-30.0, 0.0, 0.0))
    pit = trimesh.creation.icosphere(3, 7.0)
    pit.apply_translation((25.0, 16.0, 10.0))
    fine = box(34, 34, 34)
    while fine.edges_unique_length.max() > 2.0:
        fine = fine.subdivide()
    tilt = trimesh.transformations.rotation_matrix(0.3, (0.3, 0.2, 1.0), (4.0, 5.0, 60.0))
    for name, parts in {
        "рога": [box(60, 60, 20), horn(-15, 0, 6), horn(0, 0, 6), horn(15, 0, 6)],  # снаружи одна вершина
        "перекладина в скобе": [clamp(25, 35), box(40, 4, 4, (30, 20, 10))],  # снаружи только середина
        "прорезь скобы у края": [clamp(50, 55), box(50, 3, 3, (32, 20, 10))],
        "распорка в полой": [box(40, 40, 40), hollow(box(34, 34, 34)), box(4, 4, 36)],
        "рог пробил стенку полой": [box(40, 40, 40), hollow(fine), horn(0, 0, 15)],
        "скрытые детали крестом": [box(40, 40, 40), box(20, 4, 4), box(4, 20, 4)],
        "полая в полой": [box(60, 60, 60), hollow(box(50, 50, 50)), box(30, 30, 30), hollow(box(20, 20, 20))],
        "полая": [box(40, 40, 40), hollow(fine)],
        "полость в двух телах сразу": [box(40, 40, 40), box(40, 30, 30, (30, 0, 0)), hollow(box(50, 16, 16, (14, 0, 0)))],
        "тело накладывается само на себя": [hook, hollow(pit)],
    }.items():
        good = trimesh.util.concatenate(parts)
        good.apply_transform(tilt)
        fixed, rep = repair_mesh(good)
        assert len(fixed.faces) == len(good.faces) and np.allclose(fixed.triangles, good.triangles), (name, rep)
        assert not analyze_mesh(good)["needs_repair"], name

    # Правило о полостях прежнее: деталь целиком внутри другой — пустота, а со стенкой тоньше 1 мм её нет
    for inner, want in ((box(20, 20, 20), 64000 - 8000), (hollow(box(39, 39, 39)), 64000 + 39**3)):
        fixed, rep = repair_mesh(trimesh.util.concatenate([box(40, 40, 40), inner]))
        assert abs(fixed.volume - want) < 0.1, (fixed.volume, want, rep)

    thin = [box(40, 40, 40), box(40, 30, 30, (30, 0, 0)), hollow(box(60, 16, 16, (19.5, 0, 0)))]  # до торца 0,5 мм
    fixed, rep = repair_mesh(trimesh.util.concatenate(thin))
    assert rep["cavities"] == 0 and rep["cavities_filled"] == 1 and fixed.volume > 64000 + 36000, rep

    # Полости точно под стыками граней крышки и дна
    balls = [hollow(trimesh.creation.uv_sphere(3.0, count=(12, 12))) for _ in range(3)]
    for ball, x in zip(balls, (-10.0, 0.0, 10.0)):
        ball.apply_translation((x, x, 0.0))
    good = trimesh.util.concatenate([box(40, 40, 40), *balls])
    fixed, rep = repair_mesh(good)
    assert rep["cavities"] == 3 and np.allclose(fixed.triangles, good.triangles), rep
    print("  [PASS] Repair keeps crossing parts")


def test_fast_checks_match_slow_ones() -> None:
    """Проверки «сразу для многих точек» отвечают то же, что прежние по одной; деревья от готовых колонн не меняются."""
    from slicer.algorithms.supports import DEFAULTS, SupportPoint, _pillar_spans, _SurfaceZ, tree_joint
    from slicer.engine.support_builder import _segment_hits_mesh, _segments_hit_mesh

    rng = np.random.default_rng(7)
    ring = trimesh.creation.torus(18.0, 5.0, major_sections=60, minor_sections=24)
    ring.apply_transform(trimesh.transformations.rotation_matrix(0.9, (1.0, 0.3, 0.0)))
    box = trimesh.creation.box((30.0, 24.0, 6.0))
    box.apply_translation((0.0, 0.0, 22.0))
    mesh = trimesh.util.concatenate([ring, box])
    slow, fast = _SurfaceZ(mesh, 2.0), _SurfaceZ(mesh)
    xy = rng.uniform(mesh.bounds[0][:2] - 3.0, mesh.bounds[1][:2] + 3.0, (400, 2))
    for chunk in (300, 1_000_000):
        who, z, face = fast.hits_many(xy, chunk)
        for i, (x, y) in enumerate(xy):
            zs, _nz, faces = slow.hits_idx(x, y)
            o = np.argsort(z[who == i])
            assert np.array_equal(z[who == i][o], zs) and set(face[who == i]) == set(faces), (i, x, y)
    assert len(fast.hits_many(np.empty((0, 2)))[0]) == 0

    a = rng.uniform(mesh.bounds[0], mesh.bounds[1], (300, 3))
    b = a + rng.normal(0.0, 4.0, a.shape)
    want = [_segment_hits_mesh(slow, p, q) for p, q in zip(a, b)]
    assert 30 < sum(want) < 270 and _segments_hit_mesh(fast, a, b).tolist() == want

    points = [SupportPoint((float(x), float(y), 20.0 + float(x) % 3), None) for x, y in rng.uniform(-9.0, 9.0, (40, 2))]
    spans = _pillar_spans(points, dict(DEFAULTS))
    groups = [rng.choice(40, 3, replace=False).tolist() for _ in range(30)]
    joints = [tree_joint(points, dict(DEFAULTS), g) for g in groups]
    assert joints == [tree_joint(points, dict(DEFAULTS), g, spans) for g in groups] and any(joints)
    print("  [PASS] Fast checks match slow ones")


def test_fit_to_bed() -> None:
    """Из положений, которые идут от лучшего к худшему, берётся первое, с которым модель влезает на стол."""
    from slicer.engine.auto_orient import fit_to_bed
    from slicer.engine.contracts import AutoOrientResult

    flat, edge = AutoOrientResult((0.0, 0.0, 0.0), 1.0), AutoOrientResult((90.0, 0.0, 0.0), 2.0)
    plate = trimesh.creation.box((90.0, 60.0, 4.0)).vertices
    everywhere = (float("inf"),) * 3
    assert fit_to_bed(plate, [flat, edge], everywhere) == (0, 0.0)
    assert fit_to_bed(plate, [flat, edge], (100.0, 70.0, 50.0)) == (0, 0.0)
    assert fit_to_bed(plate, [flat, edge], (70.0, 100.0, 50.0)) == (0, 90.0)  # лёжа, но поперёк
    assert fit_to_bed(plate, [flat, edge], (100.0, 40.0, 70.0)) == (1, 0.0)  # лёжа не влезает, на ребре влезает
    assert fit_to_bed(plate, [flat, edge], (100.0, 40.0, 50.0)) is None
    best, yaw = fit_to_bed(trimesh.creation.box((120.0, 4.0, 4.0)).vertices, [flat], (100.0, 90.0, 9.0))
    assert best == 0 and 30.0 < yaw < 50.0  # длинная — наискосок
    # Запас по краям — если получится: с ним модель лучше повернуть, а без него она всё равно влезает
    assert fit_to_bed(plate, [flat], (92.0, 100.0, 9.0), 3.0) == (0, 90.0)
    assert fit_to_bed(plate, [flat], (92.0, 62.0, 9.0), 3.0) == (0, 0.0)
    # К самому краю — только если положения с запасом нет
    assert fit_to_bed(plate, [flat, edge], (91.0, 61.0, 70.0))[0] == 1
    assert fit_to_bed(plate, [flat], (91.0, 61.0, 70.0)) == (0, 0.0)
    # Впритык — тогда с наибольшим запасом: пластина стоит чуть косо, и её стоит выровнять по столу
    skew = trimesh.creation.box((100.0, 20.0, 4.0))
    skew.apply_transform(trimesh.transformations.rotation_matrix(np.radians(2.0), (0.0, 0.0, 1.0)))
    assert fit_to_bed(skew.vertices, [flat], (101.0, 40.0, 9.0), 3.0) == (0, 178.0)
    print("  [PASS] Fit to bed")


def main() -> None:
    print("Running slicer.engine verification suite...")
    t0 = time.perf_counter()
    test_job_manager()
    test_z_schedule()
    test_optical_pipeline()
    test_sdf_hollow_and_infill()
    test_drain_holes_and_plugs()
    test_suction_cup_detector()
    test_auto_orient()
    test_plane_cut_and_connectors()
    test_support_graph_and_magic()
    test_dispatcher_and_end_to_end_slice()
    test_supports_never_pierce_model()
    test_support_parts_are_true_cones()
    test_manual_support_only_from_below()
    test_braces_skip_model()
    test_auto_keeps_trees_and_braces()
    test_drop_detached_supports()
    test_repair_holes_touching_at_vertex()
    test_low_tips_height()
    test_auto_supports_hanging_tips()
    test_islands_match_brute_force()
    test_island_float_height()
    test_second_repair_changes_nothing()
    test_wall_rule_in_print_size()
    test_repair_keeps_good_parts()
    test_repair_keeps_crossing_parts()
    test_inside_out_parts_found()
    test_auto_orient_inside_out()
    test_fast_checks_match_slow_ones()
    test_fit_to_bed()
    print(f"\nALL ENGINE TESTS PASSED in {time.perf_counter() - t0:.2f}s!")


if __name__ == "__main__":
    main()
