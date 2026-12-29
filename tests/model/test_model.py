"""Comprehensive standalone verification suite for slicer.model."""
from __future__ import annotations

import copy
import math
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import trimesh

# Ensure repo root is on sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from slicer.model import (
    AddNodeCommand,
    BuildPlate,
    CommandStack,
    EstimateInfo,
    HeightRange,
    IslandHit,
    ModelNode,
    ModifierCommand,
    ModifierKind,
    ModifierSpec,
    PrinterProfile,
    PrintSettings,
    ProfileStore,
    Project,
    RaftConfig,
    RemoveNodeCommand,
    ResinProfile,
    SliceStack,
    SuctionCupHit,
    SupportComplexity,
    SupportEdge,
    SupportEdgeKind,
    SupportGraph,
    SupportNode,
    SupportNodeKind,
    SupportProfile,
    SupportsCommand,
    Transform,
    TransformCommand,
    compute_layer_schedule,
    effective_exposure_s,
    effective_pwm,
    encode_layer_image,
    layer_cycle_time_s,
    layer_motion_params,
    layer_wait_time_s,
    load_project,
    read_project_manifest,
    read_project_thumbnail,
    resolve_settings_for_z,
    save_project,
    tsmc_motion_time_s,
)


def _box(dx: float = 20.0, dy: float = 10.0, dz: float = 15.0) -> trimesh.Trimesh:
    return trimesh.creation.box(extents=(dx, dy, dz))


def _sample_support_graph() -> SupportGraph:
    return SupportGraph(
        nodes=[
            SupportNode(id="tip_1", pos=(0.0, 0.0, 5.0), kind=SupportNodeKind.TIP, normal=(0.0, 0.0, -1.0)),
            SupportNode(id="joint_1", pos=(0.0, 0.0, 3.0), kind=SupportNodeKind.JOINT),
            SupportNode(id="foot_1", pos=(0.0, 0.0, 0.0), kind=SupportNodeKind.FOOT),
            SupportNode(id="tip_2", pos=(6.0, 0.0, 5.0), kind=SupportNodeKind.TIP, normal=(0.0, 0.0, -1.0)),
            SupportNode(id="foot_2", pos=(6.0, 0.0, 0.0), kind=SupportNodeKind.FOOT),
        ],
        edges=[
            SupportEdge(id="e1", a="tip_1", b="joint_1", d_start=0.4, d_end=1.0, kind=SupportEdgeKind.TOP),
            SupportEdge(id="e2", a="joint_1", b="foot_1", d_start=1.0, d_end=1.4, kind=SupportEdgeKind.MID),
            SupportEdge(id="e3", a="tip_2", b="foot_2", d_start=0.4, d_end=1.2, kind=SupportEdgeKind.MID),
            SupportEdge(id="e4", a="joint_1", b="foot_2", d_start=0.8, d_end=0.8, kind=SupportEdgeKind.BRACE),
        ],
        raft=RaftConfig(
            enabled=True,
            shape="skate",
            thickness_mm=1.0,
            margin_mm=2.0,
            slope_deg=45.0,
            density_pct=100.0,
        ),
        profile_name="Средний",
    )


def test_profiles_and_store() -> None:
    # 1. Workspace ProfileStore: the project's own profiles + seeded builtins
    ws_store = ProfileStore()
    printers = ws_store.list_printers()
    printer_names = {p.name for p in printers}
    expected_printers = {
        "Anycubic Photon M3 Plus",
        "Elegoo Saturn 4 Ultra",
        "Elegoo Mars 5 Ultra",
        "Phrozen Sonic Mini 8K S",
        "Prusa SL1S SPEED",
        "Custom R&D 16K Printer",
    }
    assert expected_printers.issubset(printer_names), f"Missing printers: {expected_printers - printer_names}"

    saturn = ws_store.get_printer("elegoo_saturn_4_ultra")
    assert saturn is not None and saturn.res_xy == (11520, 5120) and saturn.export_format == "goo"
    assert math.isclose(saturn.pixel_um[0], 19.0, rel_tol=1e-4)

    rd16k = ws_store.get_printer("custom_rd_16k")
    assert rd16k is not None and rd16k.res_x == 15120 and rd16k.supports_tsmc and rd16k.gcode_layer

    prusa = ws_store.get_printer("prusa_sl1s_speed")
    assert prusa is not None and prusa.export_format == "sl1s" and not prusa.supports_tsmc

    resins = {r.name: r for r in ws_store.list_resins()}
    for rname in ("Standard Grey", "ABS-Like Grey", "Tough/Engineering", "Castable Wax", "High-Temp Clear"):
        assert rname in resins, f"Missing resin: {rname}"
        assert resins[rname].density_g_ml > 0.9 and resins[rname].cost_per_liter > 0.0

    supports = {s.name: s for s in ws_store.list_supports()}
    for sname in ("Лёгкий", "Средний", "Тяжёлый"):
        assert sname in supports, f"Missing support profile: {sname}"
    assert ws_store.get_support("Light") is not None
    assert ws_store.get_support("Medium") is not None
    assert ws_store.get_support("Heavy") is not None

    # 2. Isolated CRUD + JSON Import/Export
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "profiles"
        root.mkdir(parents=True)
        # The window keeps its own file next to the profiles: it is not a printer
        (root / "window.json").write_text('{"autosave_min": 3}', encoding="utf-8")
        store = ProfileStore(root_dir=root, seed_builtins=True)
        assert len(store.list_printers()) == 6

        # A printer from the first program has other field names, import understands them
        (Path(tmp) / "old_demo.json").write_text(
            '{"name": "Old Demo 4K", "resolution_px": [3840, 2400], '
            '"build_mm": [134.4, 84.0, 150.0], "format": "pwmb"}',
            encoding="utf-8",
        )
        store.import_json("printer", Path(tmp) / "old_demo.json")
        store.reload()
        old = store.get_printer("Old Demo 4K")
        assert old is not None and old.res_xy == (3840, 2400) and old.export_format == "pwmb"

        # Custom CRUD
        custom_p = PrinterProfile(
            id="rd_proto_1",
            name="R&D Proto 1",
            res_xy=(8000, 4000),
            size_xyz=(160.0, 80.0, 200.0),
            pixel_pitch_xy=(20.0, 20.0),
            export_format="png_zip",
        )
        store.save_printer(custom_p)
        custom_r = ResinProfile(id="bio_clear", name="Bio Clear", density_g_ml=1.16, cost_per_liter=95.0)
        store.save_resin(custom_r)
        custom_s = PrintSettings(id="ultra_002", name="Ultra 0.02mm", layer_height_mm=0.02, exposure_s=1.4)
        store.save_print_settings(custom_s)
        custom_sp = SupportProfile(name="Micro", complexity=SupportComplexity.PRO, tip_d=0.22, pillar_d=0.6)
        store.save_support(custom_sp)

        store.reload()
        assert store.get_printer("rd_proto_1") is not None
        assert store.get_resin("bio_clear") is not None
        assert store.get_print_settings("ultra_002") is not None
        assert store.get_support("Micro") is not None

        # Export & import into fresh store
        exp_dir = Path(tmp) / "exports"
        p_exp = store.export_json("printer", "rd_proto_1", exp_dir / "p.json")
        r_exp = store.export_json("resin", "bio_clear", exp_dir / "r.json")
        ps_exp = store.export_json("print", "ultra_002", exp_dir / "ps.json")
        sp_exp = store.export_json("support", "Micro", exp_dir / "sp.json")

        store2 = ProfileStore(root_dir=Path(tmp) / "profiles2", seed_builtins=False)
        assert store2.import_json("printer", p_exp).name == "R&D Proto 1"
        assert store2.import_json("resin", r_exp).cost_per_liter == 95.0
        assert store2.import_json("print", ps_exp).layer_height_mm == 0.02
        assert store2.import_json("support", sp_exp).tip_d == 0.22

        assert store.delete_printer("rd_proto_1")
        assert store.delete_resin("bio_clear")
        assert store.delete_print_settings("ultra_002")
        assert store.delete_support("Micro")
        assert store.get_printer("rd_proto_1") is None


def test_tsmc_z_ranges_and_timing() -> None:
    ps = PrintSettings(
        layer_height_mm=0.05,
        bottom_layer_count=4,
        bottom_exposure_s=30.0,
        bottom_pwm=255,
        transition_layer_count=4,
        transition_type="linear",
        exposure_s=2.0,
        normal_pwm=200,
        wait_mode="rest_time",
        rest_before_lift_s=0.5,
        rest_after_lift_s=0.2,
        rest_after_retract_s=1.3,
        lift_dist_mm=(3.0, 4.0),
        lift_speed_mm_m=(60.0, 240.0),  # 3s + 1s = 4s
        retract_dist_mm=(4.0, 3.0),
        retract_speed_mm_m=(240.0, 60.0),  # 1s + 3s = 4s
        multi_param_enabled=True,
        height_ranges=[
            HeightRange(0.0, 1.0, {"layer_height_mm": 0.025, "exposure_s": 1.6}),
            HeightRange(1.0, 2.0, {"layer_height_mm": 0.10, "exposure_s": 3.5}),
        ],
    )

    # Z-range override resolution
    eff_low = ps.effective_for_z(0.5)
    assert math.isclose(eff_low["layer_height_mm"], 0.025)
    assert math.isclose(eff_low["exposure_s"], 1.6)
    resolved_mid = resolve_settings_for_z(ps, 1.5)
    assert math.isclose(resolved_mid.layer_height_mm, 0.10)
    assert math.isclose(resolved_mid.exposure_s, 3.5)
    eff_hi = ps.effective_for_z(5.0)
    assert math.isclose(eff_hi["layer_height_mm"], 0.05)

    # Variable layer height schedule
    sched = compute_layer_schedule(2.5, ps)
    # 0..1.0 at 0.025 -> 40 layers; 1.0..2.0 at 0.10 -> 10 layers; 2.0..2.5 at 0.05 -> 10 layers
    assert len(sched) == 60, f"Expected 60 variable layers, got {len(sched)}"
    assert math.isclose(sched[0][1], 0.025)
    assert math.isclose(sched[45][1], 0.10)
    assert math.isclose(sched[-1][1], 0.05)

    # Transition exposure ramp (linear)
    assert math.isclose(effective_exposure_s(ps, 0), 30.0)
    assert math.isclose(effective_exposure_s(ps, 3), 30.0)
    t_exps = [effective_exposure_s(ps, i) for i in range(4, 8)]
    assert all(t_exps[i] > t_exps[i + 1] for i in range(len(t_exps) - 1))
    assert math.isclose(t_exps[0], 24.4, abs_tol=1e-6)  # 2 + 28 * (4/5)
    assert math.isclose(effective_exposure_s(ps, 8), 2.0)
    assert effective_pwm(ps, 0) == 255
    assert 200 < effective_pwm(ps, 5) < 255
    assert effective_pwm(ps, 10) == 200

    # Cubic transition ramp drops faster than linear at midpoint
    ps_cubic = PrintSettings(
        bottom_layer_count=4,
        bottom_exposure_s=30.0,
        transition_layer_count=4,
        transition_type="cubic",
        exposure_s=2.0,
    )
    assert effective_exposure_s(ps_cubic, 5) < effective_exposure_s(ps, 5)

    # TSMC vs non-TSMC timing
    assert math.isclose(tsmc_motion_time_s((3.0, 4.0), (60.0, 240.0), True), 4.0)
    assert math.isclose(tsmc_motion_time_s((3.0, 4.0), (60.0, 240.0), False), 7.0)

    # Rest time vs light-off delay
    mp = layer_motion_params(ps, layer_index=10, z_mm=5.0, supports_tsmc=True)
    assert math.isclose(mp["lift_time_s"], 4.0)
    assert math.isclose(mp["retract_time_s"], 4.0)
    assert math.isclose(mp["wait_time_s"], 2.0)
    assert math.isclose(mp["total_layer_time_s"], 12.0)

    ps_lod = PrintSettings(wait_mode="light_off_delay", light_off_delay_s=10.5, bottom_light_off_delay_s=15.0)
    assert math.isclose(layer_wait_time_s(ps_lod, is_bottom=False, motion_time_s=8.0), 2.5)
    assert math.isclose(layer_wait_time_s(ps_lod, is_bottom=False, motion_time_s=12.0), 0.0)
    assert math.isclose(layer_wait_time_s(ps_lod, is_bottom=True, motion_time_s=10.0), 5.0)
    assert layer_cycle_time_s(ps, 10, z_mm=5.0) > 0.0


def test_scene_multiplate_estimate_and_collisions() -> None:
    printer = PrinterProfile(
        id="test_printer",
        name="Test Printer",
        res_xy=(4000, 2500),
        size_xyz=(120.0, 80.0, 150.0),
        supports_tsmc=True,
    )
    resin = ResinProfile(id="test_resin", name="Test Grey", density_g_ml=1.15, cost_per_liter=40.0)
    settings = PrintSettings(layer_height_mm=0.05, bottom_layer_count=5, transition_layer_count=5)
    proj = Project(name="MultiPlate Demo", printer=printer, resin=resin, settings=settings)

    # Track Qt signals
    events: list[tuple[str, object]] = []
    proj.signals.plate_added.connect(lambda pid: events.append(("plate_added", pid)))
    proj.signals.plate_removed.connect(lambda pid: events.append(("plate_removed", pid)))
    proj.signals.plate_changed.connect(lambda pid: events.append(("plate_changed", pid)))
    proj.signals.scene_changed.connect(lambda pid: events.append(("scene_changed", pid)))

    # ModelNode math, float32 GPU matrix, to_world/to_source, supports_stale
    mesh = _box(20.0, 10.0, 15.0)
    node = proj.active_plate().add_mesh(
        mesh,
        "PartA",
        Transform(
            pos_xyz=(10.0, -5.0, 0.0),
            rot_deg_xyz=(0.0, 0.0, 90.0),
            scale_pct_xyz=(100.0, 100.0, 100.0),
            mirror_xyz=(True, False, False),
            lift_mm=5.0,
        ),
    )
    mat = node.world_matrix()
    assert mat.shape == (4, 4) and mat.dtype == np.float32
    lo, hi = node.bbox()
    # Rotated 90 deg around Z -> extents become (10, 20, 15), centered at (10, -5), z=[5, 20]
    assert np.allclose(lo, [5.0, -15.0, 5.0], atol=1e-5)
    assert np.allclose(hi, [15.0, 5.0, 20.0], atol=1e-5)
    assert node.fits_on_bed(printer)

    p_src = np.array([3.0, -2.0, 4.0])
    d_src = np.array([0.0, 1.0, 0.0])
    pw, dw = node.to_world(p_src, d_src)
    ps_back, ds_back = node.to_source(pw, dw)
    assert np.allclose(ps_back, p_src, atol=1e-5)
    assert np.allclose(ds_back, d_src, atol=1e-5)

    # Support staleness rules
    node.supports = _sample_support_graph()
    node.mark_supports_fresh()
    assert not node.supports_stale
    # XY translation + Z rotation -> supports remain valid
    tf_xy = Transform(pos_xyz=(15.0, 2.0, 0.0), rot_deg_xyz=(0.0, 0.0, 180.0), mirror_xyz=(True, False, False), lift_mm=5.0)
    node.set_transform(tf_xy)
    assert not node.supports_stale
    # X tilt -> supports become stale
    tf_tilt = Transform(pos_xyz=(15.0, 2.0, 0.0), rot_deg_xyz=(20.0, 0.0, 180.0), lift_mm=5.0)
    node.set_transform(tf_tilt)
    assert node.supports_stale

    # Reset node to clean pose at origin, attach fresh supports directly underneath, then move & clone
    node.set_transform(Transform(pos_xyz=(0.0, 0.0, 0.0), lift_mm=5.0))
    node.supports = _sample_support_graph()
    node.mark_supports_fresh()
    node.set_transform(Transform(pos_xyz=(30.0, 20.0, 0.0), lift_mm=5.0))
    assert not node.supports_stale
    assert math.isclose(node.supports.nodes[0].pos[0], 30.0, abs_tol=1e-5)
    assert math.isclose(node.supports.nodes[0].pos[1], 20.0, abs_tol=1e-5)
    dups = proj.active_plate().duplicate([node.node_id], offset_xy=(25.0, 0.0))
    assert len(dups) == 1
    assert dups[0].source_mesh is node.source_mesh  # shared immutable mesh!
    assert dups[0].mesh_sha256 == node.mesh_sha256
    assert math.isclose(dups[0].supports.nodes[0].pos[0], 55.0, abs_tol=1e-5)

    proj.active_plate().drop_to_bed([dups[0].node_id])
    assert math.isclose(dups[0].bbox()[0][2], 0.0, abs_tol=1e-5)

    proj.active_plate().center([node.node_id])
    lo_c, hi_c = node.bbox()
    assert math.isclose(0.5 * (lo_c[0] + hi_c[0]), 0.0, abs_tol=1e-5)
    assert math.isclose(0.5 * (lo_c[1] + hi_c[1]), 0.0, abs_tol=1e-5)

    # Arrange plate with raft margin + optional rotation
    tall = proj.active_plate().add_mesh(_box(10.0, 45.0, 10.0), "TallBar")
    arranged_ok = proj.active_plate().arrange_plate(
        printer, margin_mm=4.0, allow_rotation=True, include_raft_margin=True
    )
    assert arranged_ok
    assert proj.active_plate().all_fit_on_bed(printer)
    # TallBar (10x45) rotated 90 deg -> 45x10
    assert tall.extents_xyz()[0] > tall.extents_xyz()[1]

    # Estimate check
    est = proj.estimate_plate()
    assert isinstance(est, EstimateInfo)
    assert est.layer_count == round(est.height_mm / settings.layer_height_mm)
    assert est.model_volume_ml > 0.0
    assert est.support_volume_ml > 0.0
    assert math.isclose(est.total_volume_ml, est.model_volume_ml + est.support_volume_ml, abs_tol=1e-3)
    assert math.isclose(est.weight_g, est.total_volume_ml * resin.density_g_ml, abs_tol=1e-2)
    assert math.isclose(est.cost, (est.total_volume_ml / 1000.0) * resin.cost_per_liter, abs_tol=1e-3)
    assert est.print_time_s > 60.0

    # Hollow modifier lowers estimated volume
    solid_vol = node.estimate_volume_mm3()
    node.modifier_stack.append(ModifierSpec(id="m1", kind=ModifierKind.HOLLOW, params={"wall_mm": 1.0}))
    hollow_vol = node.estimate_volume_mm3()
    assert 0.0 < hollow_vol < solid_vol

    # Collisions: clean after arrange
    assert len(proj.detect_collisions()) == 0

    # Force mesh-mesh + mesh-bed + support-mesh collisions
    p2 = proj.add_plate("Collision Plate")
    a = p2.add_mesh(_box(20.0, 20.0, 20.0), "BoxA", Transform(pos_xyz=(0.0, 0.0, 0.0)))
    b = p2.add_mesh(_box(20.0, 20.0, 20.0), "BoxB", Transform(pos_xyz=(10.0, 0.0, 0.0)))
    c = p2.add_mesh(_box(20.0, 20.0, 20.0), "OutOfBed", Transform(pos_xyz=(58.0, 0.0, 0.0)))
    # Add support strut on c crossing through b
    c.supports = SupportGraph(
        nodes=[
            SupportNode(id="st1", pos=(10.0, 0.0, 25.0), kind=SupportNodeKind.TIP),
            SupportNode(id="sf1", pos=(10.0, 0.0, 0.0), kind=SupportNodeKind.FOOT),
        ],
        edges=[SupportEdge(id="se1", a="st1", b="sf1", d_start=0.5, d_end=1.0, kind=SupportEdgeKind.MID)],
    )
    cols = proj.detect_collisions(p2.plate_id)
    kinds = {col.kind for col in cols}
    assert "mesh_mesh" in kinds
    assert "mesh_bed" in kinds
    assert "support_mesh" in kinds

    # Multi-plate operations: move_node_to_plate, 100-plate limit, cannot remove last plate
    moved = proj.move_node_to_plate(a.node_id, proj.plates[0].plate_id)
    assert moved.node_id == a.node_id
    assert proj.plates[0].get_node(a.node_id) is not None
    assert p2.get_node(a.node_id) is None

    proj.remove_plate(p2.plate_id)
    assert len(proj.plates) == 1
    try:
        proj.remove_plate(proj.plates[0].plate_id)
        raise AssertionError("Should not allow removing the last plate")
    except ValueError:
        pass

    # Up to 100 plates allowed, 101st raises
    for _ in range(99):
        proj.add_plate(activate=False)
    assert len(proj.plates) == 100
    try:
        proj.add_plate(activate=False)
        raise AssertionError("Should not allow 101 plates")
    except ValueError:
        pass
    assert any(ev[0] == "plate_added" for ev in events)
    assert any(ev[0] == "plate_removed" for ev in events)


def test_command_undo_redo_and_cap() -> None:
    proj = Project()
    pid = proj.active_plate().plate_id
    stack = CommandStack(max_steps=200)

    mesh = _box(15.0, 15.0, 15.0)
    node = ModelNode(name="Cube", source_mesh=mesh)

    # 1. AddNodeCommand
    stack.push(AddNodeCommand(proj, pid, node))
    assert proj.active_plate().get_node(node.node_id) is node
    assert stack.can_undo and not stack.can_redo
    stack.undo()
    assert proj.active_plate().get_node(node.node_id) is None
    stack.redo()
    assert proj.active_plate().get_node(node.node_id) is node
    assert node.source_mesh is mesh  # zero mesh copy!

    # 2. TransformCommand (never copies Trimesh!)
    t0 = Transform(pos_xyz=(0.0, 0.0, 0.0))
    t1 = Transform(pos_xyz=(25.0, -10.0, 0.0), rot_deg_xyz=(0.0, 0.0, 45.0))
    stack.push(TransformCommand(proj, pid, {node.node_id: t0}, {node.node_id: t1}, label="Move"))
    assert node.transform.pos_xyz == (25.0, -10.0, 0.0)
    assert node.source_mesh is mesh
    stack.undo()
    assert node.transform.pos_xyz == (0.0, 0.0, 0.0)
    stack.redo()
    assert node.transform.pos_xyz == (25.0, -10.0, 0.0)

    # 3. ModifierCommand
    m_after = [ModifierSpec(id="h1", kind=ModifierKind.HOLLOW, params={"wall_mm": 2.0})]
    stack.push(ModifierCommand(proj, pid, node.node_id, [], m_after))
    assert len(node.modifier_stack) == 1
    stack.undo()
    assert len(node.modifier_stack) == 0
    stack.redo()
    assert len(node.modifier_stack) == 1

    # 4. SupportsCommand
    sg = _sample_support_graph()
    stack.push(SupportsCommand(proj, pid, node.node_id, SupportGraph(), sg))
    assert len(node.supports.edges) == 4
    stack.undo()
    assert node.supports.is_empty()
    stack.redo()
    assert len(node.supports.edges) == 4

    # 5. CompositeCommand / transaction + rollback on error
    with stack.transaction("Batch Move + Hollow"):
        stack.push(
            TransformCommand(
                proj, pid, {node.node_id: t1}, {node.node_id: Transform(pos_xyz=(5.0, 5.0, 0.0))}
            )
        )
        stack.push(
            ModifierCommand(
                proj,
                pid,
                node.node_id,
                m_after,
                m_after + [ModifierSpec(id="hole1", kind=ModifierKind.HOLE, params={"diameter_mm": 3.0})],
            )
        )
    assert node.transform.pos_xyz == (5.0, 5.0, 0.0)
    assert len(node.modifier_stack) == 2
    stack.undo()
    assert node.transform.pos_xyz == (25.0, -10.0, 0.0)
    assert len(node.modifier_stack) == 1

    # Transaction rollback on exception
    try:
        with stack.transaction("Failing Tx"):
            stack.push(
                TransformCommand(
                    proj, pid, {node.node_id: t1}, {node.node_id: Transform(pos_xyz=(99.0, 0.0, 0.0))}
                )
            )
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert node.transform.pos_xyz == (25.0, -10.0, 0.0)

    # 6. RemoveNodeCommand preserves exact position
    node2 = ModelNode(name="Cube2", source_mesh=mesh)
    stack.push(AddNodeCommand(proj, pid, node2))
    stack.push(RemoveNodeCommand(proj, pid, [node.node_id]))
    assert [n.node_id for n in proj.active_plate().nodes] == [node2.node_id]
    stack.undo()
    assert [n.node_id for n in proj.active_plate().nodes] == [node.node_id, node2.node_id]

    # 7. Max 200-step cap
    stack.clear()
    for i in range(250):
        b_tf = Transform(pos_xyz=(float(i), 0.0, 0.0))
        a_tf = Transform(pos_xyz=(float(i + 1), 0.0, 0.0))
        stack.push(TransformCommand(proj, pid, {node.node_id: b_tf}, {node.node_id: a_tf}))
    assert stack.undo_count == 200
    assert node.transform.pos_xyz == (250.0, 0.0, 0.0)


def test_rproj_roundtrip() -> None:
    printer = PrinterProfile(
        id="custom_rd_16k",
        name="Custom R&D 16K Printer",
        vendor="Custom R&D",
        res_xy=(15120, 6230),
        size_xyz=(211.68, 118.37, 250.0),
        pixel_pitch_xy=(14.0, 19.0),
        export_format="png_zip",
        gcode_layer="; L{layer_index}\n",
    )
    resin = ResinProfile(id="abs_like_grey", name="ABS-Like Grey", density_g_ml=1.15, cost_per_liter=35.0)
    settings = PrintSettings(
        id="custom_mp",
        name="MultiParam 0.05",
        layer_height_mm=0.05,
        multi_param_enabled=True,
        height_ranges=[HeightRange(0.0, 4.0, {"layer_height_mm": 0.03, "exposure_s": 2.0})],
    )
    proj = Project(name="RProj Roundtrip", printer=printer, resin=resin, settings=settings)

    shared_mesh = _box(20.0, 15.0, 12.0)
    other_mesh = trimesh.creation.cylinder(radius=6.0, height=18.0, sections=24)

    n1 = proj.active_plate().add_mesh(
        shared_mesh,
        "HeroPart",
        Transform(pos_xyz=(-15.0, 5.0, 0.0), rot_deg_xyz=(10.0, 0.0, 30.0), lift_mm=5.0),
    )
    n1.modifier_stack = [
        ModifierSpec(id="mod_h", kind=ModifierKind.HOLLOW, params={"wall_mm": 2.2, "mode": "inner"}),
        ModifierSpec(
            id="mod_hole",
            kind=ModifierKind.HOLE,
            params={"pos_xyz": [0.0, 0.0, 0.0], "diameter_mm": 3.5, "shape": "hexagon"},
        ),
    ]
    n1.supports = _sample_support_graph()
    n1.mark_supports_fresh()

    # Clone shares the exact same mesh_sha256 -> deduplicated in meshes/<sha>.stl
    n1_clone = proj.active_plate().duplicate([n1.node_id], offset_xy=(35.0, 0.0))[0]
    p2 = proj.add_plate("Plate 2")
    n2 = p2.add_mesh(other_mesh, "Cylinder", Transform(pos_xyz=(0.0, 0.0, 0.0)))
    # Also place a third copy of shared_mesh on Plate 2
    p2.add_node(n1.clone(new_name="HeroPart Plate2"))

    preview = np.full((64, 64, 3), 128, dtype=np.uint8)

    with tempfile.TemporaryDirectory() as tmp:
        rproj_path = Path(tmp) / "test_project.rproj"
        save_project(proj, rproj_path, preview_rgb=preview)
        assert not proj.dirty
        assert rproj_path.exists()

        # Verify ZIP internal structure & mesh deduplication
        with zipfile.ZipFile(rproj_path, "r") as zf:
            names = set(zf.namelist())
            assert "manifest.json" in names
            assert "profiles/printer.json" in names
            assert "profiles/resin.json" in names
            assert "profiles/print_settings.json" in names
            assert "thumbnails/preview.png" in names
            mesh_entries = [n for n in names if n.startswith("meshes/")]
            # Only 2 unique meshes for 4 nodes across 2 plates!
            assert len(mesh_entries) == 2, f"Expected 2 deduped meshes, found {mesh_entries}"
            sup_entries = [n for n in names if n.startswith("supports/")]
            assert len(sup_entries) == 3  # n1, n1_clone, and HeroPart Plate2

        manifest = read_project_manifest(rproj_path)
        assert manifest["name"] == "RProj Roundtrip"
        assert manifest["active_plate_id"] == p2.plate_id
        thumb = read_project_thumbnail(rproj_path)
        assert thumb is not None and thumb.startswith(b"\x89PNG")

        loaded = load_project(rproj_path)
        assert loaded.name == proj.name
        assert len(loaded.plates) == 2
        assert loaded.active_plate_id == p2.plate_id
        assert loaded.printer.res_xy == (15120, 6230)
        assert loaded.printer.pixel_pitch_xy == (14.0, 19.0)
        assert loaded.resin.density_g_ml == 1.15
        assert loaded.settings.multi_param_enabled and len(loaded.settings.height_ranges) == 1

        ln1 = loaded.plates[0].get_node(n1.node_id)
        ln1c = loaded.plates[0].get_node(n1_clone.node_id)
        ln2 = loaded.plates[1].get_node(n2.node_id)
        assert ln1 is not None and ln1c is not None and ln2 is not None
        # Shared in-memory Trimesh object!
        assert ln1.source_mesh is ln1c.source_mesh
        assert ln1.source_mesh is not ln2.source_mesh
        assert ln1.transform == n1.transform
        assert len(ln1.modifier_stack) == 2
        assert ln1.modifier_stack[0].kind == ModifierKind.HOLLOW
        assert ln1.modifier_stack[1].params["shape"] == "hexagon"
        assert len(ln1.supports.nodes) == 5 and len(ln1.supports.edges) == 4
        assert ln1.supports.raft.shape == "skate" and ln1.supports.raft.margin_mm == 2.0


def test_slice_stack_and_2d_pixel_edits() -> None:
    res_xy = (128, 96)
    base0 = np.zeros((96, 128), dtype=np.uint8)
    base0[20:40, 30:60] = 255  # 20x30 lit block
    base1 = np.zeros((96, 128), dtype=np.uint8)
    base1[25:45, 35:65] = 200

    enc0 = encode_layer_image(base0, layer_index=0, z_mm=0.025, layer_height_mm=0.05, exposure_s=28.0)
    enc1 = encode_layer_image(base1, layer_index=1, z_mm=0.075, layer_height_mm=0.05, exposure_s=2.4)
    enc_empty = encode_layer_image(np.zeros((96, 128), dtype=np.uint8), layer_index=2, z_mm=0.125)

    stack = SliceStack(
        layers=[enc0, enc1, enc_empty],
        res_xy=res_xy,
        pixel_mm=(0.035, 0.035),
        islands=[IslandHit(layer_index=1, z_mm=0.075, centroid_xy_mm=(1.0, 2.0), area_mm2=0.5, pixel_count=20)],
        suction_cups=[
            SuctionCupHit(
                z_start_mm=0.05,
                z_end_mm=0.15,
                layer_start=1,
                layer_end=2,
                centroid_xyz_mm=(0.0, 0.0, 0.1),
                max_area_mm2=12.0,
                volume_ml=0.01,
            )
        ],
        estimate=EstimateInfo(layer_count=3, height_mm=0.15),
    )

    assert len(stack) == 3
    assert stack.layer_count == 3
    assert np.array_equal(stack.get_layer_image(0), base0)
    assert np.array_equal(stack.get_layer_image(1), base1)
    assert np.count_nonzero(stack.get_layer_image(2)) == 0

    # 1. Single pixel override
    stack.set_pixel_override(0, 5, 6, 180)
    img = stack.get_layer_image(0)
    assert img[6, 5] == 180
    assert stack.has_layer_edits(0)
    # Without edits, original is intact
    assert stack.get_layer_image(0, apply_edits=False)[6, 5] == 0

    # 2. Paint circular brush & square brush
    stack.paint_brush(0, 80.0, 50.0, radius_px=4.0, value=255, shape="circle")
    img = stack.get_layer_image(0)
    assert img[50, 80] == 255
    assert img[50, 84] == 255
    assert img[54, 84] == 0  # outside radius 4 circle

    # 3. Erase brush removes lit pixels from base0
    stack.erase_brush(0, 40.0, 30.0, radius_px=3.0, shape="square")
    img = stack.get_layer_image(0)
    assert img[30, 40] == 0
    assert img[28, 38] == 0

    # 4. Paint rect
    stack.paint_rect(0, 10, 10, 15, 14, value=128)
    img = stack.get_layer_image(0)
    assert np.all(img[10:15, 10:16] == 128)

    # 5. Copy edits to layer 2
    stack.copy_layer_edits(0, 2)
    assert stack.get_layer_image(2)[12, 12] == 128
    assert stack.edited_layer_indices() == [0, 2]

    # 6. Undo / Redo on layer 0
    assert stack.can_undo_layer_edit(0)
    assert stack.undo_layer_edit(0)  # undo paint_rect
    assert stack.get_layer_image(0)[12, 12] == 0
    assert stack.get_layer_image(0)[30, 40] == 0  # erase still active
    assert stack.undo_layer_edit(0)  # undo erase_brush
    assert stack.get_layer_image(0)[30, 40] == 255  # base0 restored!
    assert stack.redo_layer_edit(0)  # redo erase_brush
    assert stack.get_layer_image(0)[30, 40] == 0

    # Undo everything on layer 0 -> identical to base0
    while stack.undo_layer_edit(0):
        pass
    assert not stack.has_layer_edits(0)
    assert np.array_equal(stack.get_layer_image(0), base0)

    # 7. Bake edits permanently into layer 2
    baked = stack.bake_layer_edits(2)
    assert not stack.has_layer_edits(2)
    assert baked.lit_px > 0
    assert stack.get_layer_image(2, apply_edits=False)[12, 12] == 128

    # 8. Cropped read matches full image slice
    crop_img, (cx, cy, cw, ch) = stack.get_layer_crop(1)
    assert np.array_equal(crop_img, base1[cy : cy + ch, cx : cx + cw])

    # 9. Interop: decode `rle_u8_zlib` layout written by raster_ops.encode_layer_rle and native_core::encode
    import struct
    import zlib
    from slicer.model import EncodedLayer, decode_encoded_layer

    rle_w, rle_h = 8, 4
    expected_patch = np.zeros((rle_h, rle_w), dtype=np.uint8)
    expected_patch[0:2, :] = 255
    expected_patch[2:4, :] = 128
    lengths = np.array([16, 16], dtype="<u4")
    vals = np.array([255, 128], dtype=np.uint8)
    raw_rle = struct.pack("<3I", rle_h, rle_w, 2) + lengths.tobytes() + vals.tobytes()
    rle_layer = EncodedLayer(
        layer_index=0,
        z_mm=0.05,
        crop=(10, 20, rle_w, rle_h),
        data_zlib=zlib.compress(raw_rle),
        lit_px=32,
        encoding="rle_u8_zlib",
    )
    decoded = decode_encoded_layer(rle_layer, (64, 64))
    assert np.array_equal(decoded[20 : 20 + rle_h, 10 : 10 + rle_w], expected_patch)


def test_holes_follow_model() -> None:
    """Отверстие записано в координатах стола, но держится за своё место на модели."""
    mesh = trimesh.creation.box((20.0, 14.0, 10.0))
    project = Project(name="Holes")
    plate = project.active_plate()
    node = plate.add_mesh(mesh, name="Box")
    spec = ModifierSpec(
        id="h", kind=ModifierKind.HOLE,
        params={"pos_xyz": [10.0, 2.0, 5.0], "normal_xyz": [1.0, 0.0, 0.0], "diameter_mm": 3.0, "depth_mm": 4.0},
    )
    original = copy.deepcopy(spec)
    node.modifier_stack = [spec]

    def on_model(n: ModelNode) -> tuple[np.ndarray, np.ndarray]:
        m, p = n.world_matrix_f64(), n.modifier_stack[0].params
        out = m[:3, :3].T @ np.asarray(p["normal_xyz"])
        return (np.linalg.inv(m) @ (*p["pos_xyz"], 1.0))[:3], out / np.linalg.norm(out)

    place, out = on_model(node)
    poses = [
        Transform(pos_xyz=(30.0, -12.0, 0.0)),
        Transform(pos_xyz=(30.0, -12.0, 0.0), rot_deg_xyz=(25.0, -40.0, 70.0), lift_mm=6.0),
        Transform(rot_deg_xyz=(25.0, -40.0, 70.0), scale_pct_xyz=(150.0, 80.0, 220.0), mirror_xyz=(True, False, True)),
        Transform(),
    ]
    undo = CommandStack()
    for tf in poses:
        undo.push(TransformCommand(project, plate.plate_id, {node.node_id: copy.deepcopy(node.transform)}, {node.node_id: tf}))
        p, n = on_model(node)
        assert np.allclose(p, place, atol=1e-6) and np.allclose(n, out, atol=1e-6), (tf, p, n)
        assert abs(np.linalg.norm(node.modifier_stack[0].params["normal_xyz"]) - 1.0) < 1e-6
        assert node.modifier_stack[0].params["diameter_mm"] == 3.0
        twin = node.clone(offset_xy=(5.0, 7.0))
        assert np.allclose(on_model(twin)[0], place, atol=1e-6)
    assert np.allclose(node.modifier_stack[0].params["pos_xyz"], original.params["pos_xyz"], atol=1e-6)
    assert spec == original  # чужие копии (история отмены) не задеты
    while undo.undo() is not None:
        assert np.allclose(on_model(node)[0], place, atol=1e-6)
    assert np.allclose(node.modifier_stack[0].params["pos_xyz"], original.params["pos_xyz"], atol=1e-6)


def test_place_after_turn() -> None:
    """Повёрнутая модель остаётся на месте, а если тесно — встаёт рядом, на стол и мимо соседей."""
    printer = PrinterProfile(id="p", name="P", res_xy=(4000, 2500), size_xyz=(120.0, 80.0, 150.0))
    plate = BuildPlate(plate_id="1", name="1")
    node = plate.add_mesh(trimesh.creation.box((10.0, 10.0, 40.0)), "Башня")
    node.set_transform(Transform(pos_xyz=(50.0, 0.0, 0.0)))

    def box(x: float, y: float, w: float, h: float):
        return np.array([x - w / 2, y - h / 2]), np.array([x + w / 2, y + h / 2])

    assert plate.place_after_turn(node, [box(50, 0, 10, 10)], printer) == (0.0, 0.0, False)
    assert plate.place_after_turn(node, [box(50, 0, 40, 10)], printer) == (-10.0, 0.0, False)  # выходила за край стола
    assert plate.place_after_turn(node, [box(50, 0, 130, 10), box(50, 0, 40, 10)], printer) == (-10.0, 0.0, False)
    assert plate.place_after_turn(node, [box(50, 0, 130, 10)], printer) == (0.0, 0.0, False)  # больше стола

    other = plate.add_mesh(trimesh.creation.box((20.0, 20.0, 20.0)), "Соседка")
    other.set_transform(Transform(pos_xyz=(20.0, 0.0, 0.0)))
    dx, dy, crowded = plate.place_after_turn(node, [box(50, 0, 40, 10)], printer)
    lo, hi = box(50 + dx, dy, 40, 10)
    assert BuildPlate._no_overlap(lo, hi, [other.bbox()]) and abs(lo).max() <= 60 and abs(hi).max() <= 60, (dx, dy)
    assert not crowded
    other.set_transform(Transform(pos_xyz=(45.0, 0.0, 0.0)))  # пересекались и раньше: так их поставили
    assert plate.place_after_turn(node, [box(50, 0, 20, 10)], printer) == (0.0, 0.0, False)
    other.set_transform(Transform(pos_xyz=(0.0, 0.0, 0.0), scale_pct_xyz=(400.0, 390.0, 100.0)))
    assert plate.place_after_turn(node, [box(50, 0, 40, 10)], printer) == (-10.0, 0.0, True)  # свободного места нет

    # Новая модель и копии: без соседей место не меняется, больше стола — тоже
    assert BuildPlate.free_box_offset(*box(0, 0, 30, 30), [], printer) == (0.0, 0.0)
    assert BuildPlate.free_box_offset(*box(0, 0, 300, 30), [], printer) == (0.0, 0.0)


def main() -> None:
    tests = [
        ("profiles_and_store", test_profiles_and_store),
        ("tsmc_z_ranges_and_timing", test_tsmc_z_ranges_and_timing),
        ("scene_multiplate_estimate_and_collisions", test_scene_multiplate_estimate_and_collisions),
        ("command_undo_redo_and_cap", test_command_undo_redo_and_cap),
        ("rproj_roundtrip", test_rproj_roundtrip),
        ("slice_stack_and_2d_pixel_edits", test_slice_stack_and_2d_pixel_edits),
        ("holes_follow_model", test_holes_follow_model),
        ("place_after_turn", test_place_after_turn),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}")
    print(f"\nAll {len(tests)}/{len(tests)} slicer.model tests passed.")


if __name__ == "__main__":
    main()
