"""Compute and native-core engine package for slicer."""
from __future__ import annotations

from .auto_orient import auto_orient
from .connectors import (
    PlaneCutResult,
    auto_place_connectors_on_plane,
    build_connector_pair,
    plane_cut_mesh,
)
from .contracts import (
    AnalysisEngine,
    AutoOrientResult,
    CancelFlag,
    ConnectorSpec,
    HoleSpec,
    InfillSpec,
    JobHandle,
    JobLane,
    ProgressCallback,
    SliceEngine,
    SliceInput,
    SliceOpts,
    SliceResult,
    SupportEngine,
)
from .dispatcher import EngineDispatcher
from .infill import apply_infill_to_cavity_slice, infill_slice_mask
from .jobs import CancelToken, JobCancelled, JobManager
from .adapters import (
    analyze_mesh,
    generate_auto_supports,
    graph_to_support_points,
    make_text_mesh,
    merge_trees,
    overhang_faces,
    fill_thin_cavities,
    quad_remesh,
    repair_mesh,
    support_points_to_graph,
)
from .raster_ops import (
    apply_optical_pipeline,
    compute_z_schedule,
    encode_layer_rle,
    slice_plate,
)
from .sdf_hollow import (
    HollowBakeError,
    SDFHollowGrid,
    build_sdf_hollow,
    make_hole_cutter_and_plug,
    subtract_hole_specs_2d,
    subtract_holes_from_voxels,
)
from .suction import detect_suction_cups
from .support_builder import (
    MagicSupportResult,
    add_manual_support,
    add_tree_and_pillar_braces,
    build_graph_mesh,
    build_raft_mesh,
    raft_feet,
    magic_support_pipeline,
)

__all__ = [
    # Frozen contracts
    "AnalysisEngine",
    "AutoOrientResult",
    "CancelFlag",
    "ConnectorSpec",
    "HoleSpec",
    "InfillSpec",
    "JobHandle",
    "JobLane",
    "ProgressCallback",
    "SliceEngine",
    "SliceInput",
    "SliceOpts",
    "SliceResult",
    "SupportEngine",
    # Dispatcher & JobManager
    "EngineDispatcher",
    "CancelToken",
    "JobCancelled",
    "JobManager",
    # Raster & Optical Pipeline
    "apply_optical_pipeline",
    "compute_z_schedule",
    "encode_layer_rle",
    "slice_plate",
    # Hollow, Infill & Drain Holes
    "HollowBakeError",
    "SDFHollowGrid",
    "build_sdf_hollow",
    "make_hole_cutter_and_plug",
    "subtract_hole_specs_2d",
    "subtract_holes_from_voxels",
    "apply_infill_to_cavity_slice",
    "infill_slice_mask",
    # Analysis (Suction, Auto-Orient)
    "detect_suction_cups",
    "auto_orient",
    # Plane Cut + Connectors
    "PlaneCutResult",
    "auto_place_connectors_on_plane",
    "build_connector_pair",
    "plane_cut_mesh",
    # Supports & Magic Support
    "MagicSupportResult",
    "add_manual_support",
    "add_tree_and_pillar_braces",
    "build_graph_mesh",
    "build_raft_mesh",
    "raft_feet",
    "magic_support_pipeline",
    # Mesh & Support Algorithms, Qt-free Text
    "analyze_mesh",
    "generate_auto_supports",
    "graph_to_support_points",
    "make_text_mesh",
    "merge_trees",
    "overhang_faces",
    "quad_remesh",
    "repair_mesh",
    "support_points_to_graph",
]
