"""Phase 0 frozen compute & native-core engine contracts for slicer."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from slicer.model.contracts import (
    CancelFlag,
    CollisionPair,
    EncodedLayer,
    EstimateInfo,
    HeightRange,
    IslandHit,
    ModifierKind,
    PrinterProfile,
    PrintSettings,
    ProgressCallback,
    SuctionCupHit,
    SupportGraph,
    SupportProfile,
)

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Engine Specification & Input/Output Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class InfillSpec:
    """Internal 3D infill lattice parameters for hollowed parts."""

    pattern: Literal["none", "grid", "hive", "scaffold"] = "grid"
    density_pct: float = 20.0
    wall_mm: float = 0.8
    cell_mm: float = 4.0
    angle_deg: float = 0.0


@dataclass
class HoleSpec:
    """Parametric drain/vent hole punched through a hollowed shell."""

    pos_xyz: tuple[float, float, float]
    normal_xyz: tuple[float, float, float]
    diameter_mm: float = 3.0
    depth_mm: float = 5.0
    shape: Literal["circle", "hexagon", "square"] = "circle"
    retain_plug: bool = False
    plug_clearance_mm: float = 0.15
    id: str = ""

    @classmethod
    def from_params(cls, params: dict[str, Any], hole_id: str = "") -> HoleSpec:
        """Отверстие из правок модели. Модель увеличили — глубина растёт вместе со стенкой сетки."""
        pos = params.get("pos_xyz", (0.0, 0.0, 0.0))
        out = params.get("normal_xyz", (0.0, 0.0, -1.0))
        shape = str(params.get("shape", "circle"))
        return cls(
            pos_xyz=(float(pos[0]), float(pos[1]), float(pos[2])),
            normal_xyz=(float(out[0]), float(out[1]), float(out[2])),
            diameter_mm=float(params.get("diameter_mm", 3.0)),
            depth_mm=float(params.get("depth_mm", 5.0)) * max(1.0, float(params.get("stretch", 1.0))),
            shape=shape if shape in ("circle", "hexagon", "square") else "circle",  # type: ignore[arg-type]
            retain_plug=bool(params.get("retain_plug", False)),
            plug_clearance_mm=float(params.get("plug_clearance_mm", 0.15)),
            id=hole_id,
        )

    @property
    def outer_r_mm(self) -> float:
        """Радиус круга, в который отверстие помещается целиком, с углами."""
        return self.diameter_mm / 2 * {"square": 1.42, "hexagon": 1.16}.get(self.shape, 1.0)


def hole_specs(node: Any) -> list[HoleSpec]:
    """Включённые дренажные отверстия модели, в нынешних координатах стола."""
    return [
        HoleSpec.from_params(m.params, m.id)
        for m in node.active_modifiers(ModifierKind.HOLE)
        if len(m.params.get("pos_xyz") or ()) == 3
    ]


@dataclass
class ConnectorSpec:
    """Parametric registration connector generated along a cut plane."""

    kind: Literal["pin", "dovetail", "snap"] = "pin"
    pos_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    normal_xyz: tuple[float, float, float] = (0.0, 0.0, 1.0)
    diameter_mm: float = 4.0
    depth_mm: float = 3.0
    tolerance_mm: float = 0.15
    chamfer_mm: float = 0.4
    id: str = ""


@dataclass
class SliceOpts:
    """Rasterization, optical AA/blur, tolerance compensation, and Z-range options."""

    aa_level: int = 4
    grey_level: int = 127
    blur_px: int = 0
    xy_tol_a_mm: float = 0.0
    xy_tol_b_mm: float = 0.0
    bottom_tol_a_mm: float = 0.0
    bottom_tol_b_mm: float = 0.0
    bottom_layer_count: int = 5
    shrinkage_pct: tuple[float, float, float] = (100.0, 100.0, 100.0)
    mirror_x: bool = False
    mirror_y: bool = False
    invert_mask: bool = False
    use_gpu: bool = True
    height_ranges: list[HeightRange] = field(default_factory=list)

    @classmethod
    def from_settings(
        cls,
        settings: PrintSettings,
        printer: PrinterProfile | None = None,
    ) -> SliceOpts:
        return cls(
            aa_level=settings.aa_level if settings.aa_enabled else 1,
            grey_level=settings.grey_level,
            blur_px=settings.image_blur_px if settings.image_blur_enabled else 0,
            xy_tol_a_mm=settings.xy_tolerance_a_mm,
            xy_tol_b_mm=settings.xy_tolerance_b_mm,
            bottom_tol_a_mm=settings.bottom_tolerance_a_mm,
            bottom_tol_b_mm=settings.bottom_tolerance_b_mm,
            bottom_layer_count=settings.bottom_layer_count,
            shrinkage_pct=settings.shrinkage_pct,
            mirror_x=printer.mirror_x if printer is not None else False,
            mirror_y=printer.mirror_y if printer is not None else False,
            invert_mask=printer.invert_mask if printer is not None else False,
            height_ranges=list(settings.height_ranges) if settings.multi_param_enabled else [],
        )


@dataclass
class SliceInput:
    """Prepared world-space mesh and per-object slicing modifiers."""

    node_id: str
    verts: NDArray[np.float32]  # shape (N, 3) float32 in bed mm
    faces: NDArray[np.uint32]  # shape (M, 3) uint32 triangle indices
    consistent_winding: bool = True
    is_support: bool = False
    hollow_wall_mm: float = 0.0
    hollow_mode: Literal["none", "inner", "outer", "bottom_through"] = "none"
    hollow_voxel_mm: float = 0.25
    hollow_keep_main: bool = False  # только самая большая полость, мелкие залить
    infill: InfillSpec | None = None
    holes: list[HoleSpec] = field(default_factory=list)
    negatives: list[tuple[NDArray[np.float32], NDArray[np.uint32]]] = field(default_factory=list)


@dataclass
class AutoOrientResult:
    """Scored candidate orientation returned by auto-orientation optimization."""

    rot_deg_xyz: tuple[float, float, float]
    score: float
    overhang_area_mm2: float = 0.0
    suction_score: float = 0.0
    height_mm: float = 0.0
    contact_area_mm2: float = 0.0


@dataclass
class SliceResult:
    """Complete output of slicing a build plate."""

    layers: list[EncodedLayer]
    res_xy: tuple[int, int]
    pixel_mm: tuple[float, float]
    crop: tuple[int, int, int, int]  # global union crop (x0, y0, width, height)
    layer_height_mm: float
    z_heights_mm: list[float] = field(default_factory=list)
    islands: list[IslandHit] = field(default_factory=list)
    suction_cups: list[SuctionCupHit] = field(default_factory=list)
    estimate: EstimateInfo = field(default_factory=EstimateInfo)
    backend: str = "python-hybrid"  # кто нарезал: "python-hybrid" | "rust-native"
    elapsed_s: float = 0.0


# ---------------------------------------------------------------------------
# Async Job Scheduling
# ---------------------------------------------------------------------------


class JobLane(StrEnum):
    """Execution lanes with distinct concurrency/preemption semantics."""

    INTERACTIVE = "interactive"  # hover raycast, gizmo preview (cancel-previous)
    COMPUTE = "compute"  # auto-orient, supports, hollow, islands
    SLICE = "slice"  # full-plate slicing & binary export


@runtime_checkable
class JobHandle(Protocol):
    """Handle to a background task submitted to `JobManager`."""

    @property
    def job_id(self) -> str: ...

    @property
    def lane(self) -> JobLane: ...

    @property
    def label(self) -> str: ...

    @property
    def is_cancelled(self) -> bool: ...

    @property
    def is_done(self) -> bool: ...

    def cancel(self) -> None: ...


# ---------------------------------------------------------------------------
# Engine Protocols (implemented by `EngineDispatcher`)
# ---------------------------------------------------------------------------


@runtime_checkable
class SliceEngine(Protocol):
    """Layer slicing contract."""

    @property
    def backend_name(self) -> str: ...

    def slice_plate(
        self,
        inputs: list[SliceInput],
        z_heights: NDArray[np.float32],
        res_xy: tuple[int, int],
        pixel_mm: tuple[float, float],
        opts: SliceOpts,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
    ) -> SliceResult: ...


@runtime_checkable
class SupportEngine(Protocol):
    """Support placement, editing, bracing, tree merging, and meshing contract."""

    @property
    def backend_name(self) -> str: ...

    def generate_auto(
        self,
        verts: NDArray[np.float32],
        faces: NDArray[np.uint32],
        profile: SupportProfile,
        existing: SupportGraph | None = None,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
    ) -> SupportGraph: ...

    def add_manual_support(
        self,
        verts: NDArray[np.float32],
        faces: NDArray[np.uint32],
        hit_pos: tuple[float, float, float],
        hit_normal: tuple[float, float, float],
        profile: SupportProfile,
        graph: SupportGraph,
    ) -> SupportGraph: ...

    def build_support_mesh(
        self,
        graph: SupportGraph,
        profile: SupportProfile,
    ) -> tuple[NDArray[np.float32], NDArray[np.uint32]]: ...

    def add_braces(
        self,
        graph: SupportGraph,
        profile: SupportProfile,
    ) -> SupportGraph: ...

    def merge_trees(
        self,
        graph: SupportGraph,
        profile: SupportProfile,
    ) -> SupportGraph: ...

    def check_collisions(
        self,
        verts: NDArray[np.float32],
        faces: NDArray[np.uint32],
        graph: SupportGraph,
    ) -> list[str]: ...


@runtime_checkable
class AnalysisEngine(Protocol):
    """Overhang, island, suction-cup, collision, raycast, and orientation analysis contract."""

    @property
    def backend_name(self) -> str: ...

    def detect_overhangs(
        self,
        verts: NDArray[np.float32],
        faces: NDArray[np.uint32],
        angle_deg: float,
        z_min_bed: float = 0.05,
    ) -> NDArray[np.bool_]: ...

    def detect_islands(
        self,
        layers: list[EncodedLayer],
        crop: tuple[int, int, int, int],
        res_xy: tuple[int, int],
        pixel_mm: tuple[float, float],
        layer_h: float,
        min_px: int = 4,
        lit_thresh: int = 127,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
    ) -> list[IslandHit]: ...

    def detect_suction_cups(
        self,
        verts: NDArray[np.float32],
        faces: NDArray[np.uint32],
        holes: list[HoleSpec],
        layer_h: float,
        voxel_mm: float = 0.5,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
    ) -> list[SuctionCupHit]: ...

    def detect_collisions(
        self,
        meshes: dict[str, tuple[NDArray[np.float32], NDArray[np.uint32]]],
        bed_size_xyz: tuple[float, float, float],
    ) -> list[CollisionPair]: ...

    def auto_orient(
        self,
        verts: NDArray[np.float32],
        faces: NDArray[np.uint32],
        candidates: int = 64,
        progress_cb: ProgressCallback | None = None,
        cancel_flag: CancelFlag | None = None,
    ) -> list[AutoOrientResult]: ...

    def raycast_batch(
        self,
        verts: NDArray[np.float32],
        faces: NDArray[np.uint32],
        origins: NDArray[np.float32],
        dirs: NDArray[np.float32],
    ) -> tuple[NDArray[np.float32], NDArray[np.int32]]: ...
