"""GPU-accelerated OpenGL 3.3 Core 3D viewport package for slicer."""
from __future__ import annotations

from .camera import OrbitCamera
from .gizmos import GizmoController, GizmoRenderer, SupportHandleInfo, transform_to_matrix
from .interface import (
    CameraPreset,
    GizmoMode,
    PickKind,
    PickResult,
    ViewMode,
    ViewportController,
    ViewportSignals,
)
from .mesh_gpu import MeshGPUCache, MeshGPUData, MeshHit, ray_aabb_intersect, raycast_mesh
from .overlays import MeasureCallout, ViewportHUD
from .shaders import ShaderCompileError, ShaderLibrary, ShaderProgram
from .widget import GPUViewport

__all__ = [
    "CameraPreset",
    "GPUViewport",
    "GizmoController",
    "GizmoMode",
    "GizmoRenderer",
    "MeasureCallout",
    "MeshGPUCache",
    "MeshGPUData",
    "MeshHit",
    "OrbitCamera",
    "PickKind",
    "PickResult",
    "ShaderCompileError",
    "ShaderLibrary",
    "ShaderProgram",
    "SupportHandleInfo",
    "ViewMode",
    "ViewportController",
    "ViewportHUD",
    "ViewportSignals",
    "ray_aabb_intersect",
    "raycast_mesh",
    "transform_to_matrix",
]
