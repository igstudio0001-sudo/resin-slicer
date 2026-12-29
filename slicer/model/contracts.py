"""Phase 0 frozen data model contracts for slicer.

Zero internal dependencies: this module is the root of the contract DAG.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
from enum import StrEnum
from typing import Any, Callable, Literal, Protocol, runtime_checkable

from PySide6.QtCore import QObject, Signal

ProgressCallback = Callable[[float, str], None]


@runtime_checkable
class CancelFlag(Protocol):
    """Cancellation token protocol (compatible with threading.Event)."""

    def is_set(self) -> bool: ...


# ---------------------------------------------------------------------------
# Scene & Geometry Modifiers
# ---------------------------------------------------------------------------


@dataclass
class Transform:
    """World-space model transform (position, Euler rotation, % scale, mirror, lift)."""

    pos_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rot_deg_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale_pct_xyz: tuple[float, float, float] = (100.0, 100.0, 100.0)
    mirror_xyz: tuple[bool, bool, bool] = (False, False, False)
    lift_mm: float = 0.0

    def is_identity(self) -> bool:
        return (
            self.pos_xyz == (0.0, 0.0, 0.0)
            and self.rot_deg_xyz == (0.0, 0.0, 0.0)
            and self.scale_pct_xyz == (100.0, 100.0, 100.0)
            and self.mirror_xyz == (False, False, False)
            and self.lift_mm == 0.0
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pos_xyz": list(self.pos_xyz),
            "rot_deg_xyz": list(self.rot_deg_xyz),
            "scale_pct_xyz": list(self.scale_pct_xyz),
            "mirror_xyz": list(self.mirror_xyz),
            "lift_mm": float(self.lift_mm),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transform:
        pos = data.get("pos_xyz", (0.0, 0.0, 0.0))
        rot = data.get("rot_deg_xyz", (0.0, 0.0, 0.0))
        scale = data.get("scale_pct_xyz", (100.0, 100.0, 100.0))
        mirror = data.get("mirror_xyz", (False, False, False))
        return cls(
            pos_xyz=(float(pos[0]), float(pos[1]), float(pos[2])),
            rot_deg_xyz=(float(rot[0]), float(rot[1]), float(rot[2])),
            scale_pct_xyz=(float(scale[0]), float(scale[1]), float(scale[2])),
            mirror_xyz=(bool(mirror[0]), bool(mirror[1]), bool(mirror[2])),
            lift_mm=float(data.get("lift_mm", 0.0)),
        )


class ModifierKind(StrEnum):
    HOLLOW = "hollow"
    INFILL = "infill"
    HOLE = "hole"
    CUT = "cut"
    CONNECTOR = "connector"
    BOOLEAN = "boolean"
    TEXT = "text"


@dataclass
class ModifierSpec:
    """Non-destructive replayable modifier applied on top of an immutable source mesh."""

    id: str
    kind: ModifierKind
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": str(self.kind.value if isinstance(self.kind, ModifierKind) else self.kind),
            "params": dict(self.params),
            "enabled": bool(self.enabled),
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModifierSpec:
        return cls(
            id=str(data["id"]),
            kind=ModifierKind(data["kind"]),
            params=dict(data.get("params", {})),
            enabled=bool(data.get("enabled", True)),
            label=str(data.get("label", "")),
        )


# ---------------------------------------------------------------------------
# Support Graph
# ---------------------------------------------------------------------------


class SupportNodeKind(StrEnum):
    TIP = "tip"
    JOINT = "joint"
    FOOT = "foot"


class SupportEdgeKind(StrEnum):
    TOP = "top"
    MID = "mid"
    MINI = "mini"
    BRACE = "brace"
    TREE = "tree"


@dataclass
class SupportNode:
    """Vertex in a typed support graph."""

    id: str
    pos: tuple[float, float, float]
    kind: SupportNodeKind | Literal["tip", "joint", "foot"] = SupportNodeKind.TIP
    normal: tuple[float, float, float] = (0.0, 0.0, -1.0)


@dataclass
class SupportEdge:
    """Directed tapered strut between two support nodes."""

    a: str
    b: str
    d_start: float
    d_end: float
    kind: SupportEdgeKind | Literal["top", "mid", "mini", "brace", "tree"] = SupportEdgeKind.MID
    id: str = ""


@dataclass
class RaftConfig:
    """Build-plate raft parameters attached to a SupportGraph."""

    enabled: bool = True
    shape: Literal["skate", "plate", "cross_grid", "contour"] = "skate"
    thickness_mm: float = 1.0
    margin_mm: float = 1.5
    slope_deg: float = 45.0
    density_pct: float = 100.0


@dataclass
class SupportGraph:
    """Editable graph representation of supports for a model instance."""

    nodes: list[SupportNode] = field(default_factory=list)
    edges: list[SupportEdge] = field(default_factory=list)
    raft: RaftConfig = field(default_factory=RaftConfig)
    profile_name: str = "Средний"

    def node_map(self) -> dict[str, SupportNode]:
        return {n.id: n for n in self.nodes}

    def is_empty(self) -> bool:
        return not self.nodes and not self.edges


# ---------------------------------------------------------------------------
# Profiles & Print Settings
# ---------------------------------------------------------------------------


@dataclass
class PrinterProfile:
    """Hardware & export profile for commercial or custom R&D resin printers."""

    id: str = ""
    name: str = "Custom R&D"
    vendor: str = "Custom"
    machine_name: str = ""
    res_xy: tuple[int, int] = (4096, 2560)
    size_xyz: tuple[float, float, float] = (143.0, 89.0, 165.0)
    pixel_pitch_xy: tuple[float, float] | None = None  # micrometers; computed if None
    mirror_x: bool = False
    mirror_y: bool = False
    invert_mask: bool = False
    uv_pwm_max: int = 255
    supports_tsmc: bool = True
    supports_per_layer_params: bool = True
    export_format: str = "goo"  # "goo" | "sl1s" | "sl1" | "pwmb" | "png_zip" | "ctb_external"
    sdcp_host: str | None = None
    sdcp_mainboard_id: str | None = None
    gcode_start: str = ""
    gcode_layer: str = ""
    gcode_end: str = ""
    notes: str = ""

    @property
    def res_x(self) -> int:
        return self.res_xy[0]

    @property
    def res_y(self) -> int:
        return self.res_xy[1]

    @property
    def size_x_mm(self) -> float:
        return self.size_xyz[0]

    @property
    def size_y_mm(self) -> float:
        return self.size_xyz[1]

    @property
    def size_z_mm(self) -> float:
        return self.size_xyz[2]

    @property
    def pixel_mm(self) -> tuple[float, float]:
        if self.pixel_pitch_xy is not None:
            return (self.pixel_pitch_xy[0] / 1000.0, self.pixel_pitch_xy[1] / 1000.0)
        return (self.size_xyz[0] / self.res_xy[0], self.size_xyz[1] / self.res_xy[1])

    @property
    def pixel_um(self) -> tuple[float, float]:
        if self.pixel_pitch_xy is not None:
            return self.pixel_pitch_xy
        px, py = self.pixel_mm
        return (px * 1000.0, py * 1000.0)


@dataclass
class ResinProfile:
    """Material properties & cost profile."""

    id: str = ""
    name: str = "Standard Grey"
    brand: str = "Generic"
    density_g_ml: float = 1.12
    cost_per_liter: float = 32.0
    currency: str = "USD"
    recommended_layer_mm: float = 0.05
    default_support_profile: str = "Средний"
    notes: str = ""


@dataclass
class HeightRange:
    """Z-height interval with per-range print setting overrides (multi-parameter slicing)."""

    z_min_mm: float
    z_max_mm: float
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass
class PrintSettings:
    """Exposure, TSMC motion, optical compensation, and Z-range print parameters."""

    id: str = ""
    name: str = "Default 0.05mm"
    layer_height_mm: float = 0.05

    # Bottom / transition / normal exposure
    bottom_layer_count: int = 5
    bottom_exposure_s: float = 28.0
    bottom_pwm: int = 255
    transition_layer_count: int = 6
    transition_type: Literal["linear", "cubic"] = "linear"
    exposure_s: float = 2.4
    normal_pwm: int = 255

    # Wait / rest timing
    wait_mode: Literal["rest_time", "light_off_delay"] = "rest_time"
    rest_before_lift_s: float = 0.5
    rest_after_lift_s: float = 0.0
    rest_after_retract_s: float = 1.5
    light_off_delay_s: float = 0.0
    bottom_light_off_delay_s: float = 0.0

    # TSMC (Two-Stage Motion Control): (stage1_mm, stage2_mm) and (stage1_mm_m, stage2_mm_m)
    bottom_lift_dist_mm: tuple[float, float] = (3.0, 4.0)
    bottom_lift_speed_mm_m: tuple[float, float] = (45.0, 180.0)
    bottom_retract_dist_mm: tuple[float, float] = (4.0, 3.0)
    bottom_retract_speed_mm_m: tuple[float, float] = (180.0, 60.0)
    lift_dist_mm: tuple[float, float] = (3.0, 4.0)
    lift_speed_mm_m: tuple[float, float] = (60.0, 240.0)
    retract_dist_mm: tuple[float, float] = (4.0, 3.0)
    retract_speed_mm_m: tuple[float, float] = (240.0, 65.0)

    # Optical & dimensional compensation
    aa_enabled: bool = True
    aa_level: int = 4
    grey_level: int = 127
    image_blur_enabled: bool = False
    image_blur_px: int = 2
    xy_tolerance_a_mm: float = 0.0
    xy_tolerance_b_mm: float = 0.0
    bottom_tolerance_a_mm: float = 0.0
    bottom_tolerance_b_mm: float = 0.0
    shrinkage_pct: tuple[float, float, float] = (100.0, 100.0, 100.0)

    # Multi-parameter Z-range overrides
    multi_param_enabled: bool = False
    height_ranges: list[HeightRange] = field(default_factory=list)

    def effective_for_z(self, z_mm: float) -> dict[str, Any]:
        """Return merged parameter dict for height `z_mm` (applying matching Z-ranges)."""
        # Все остальные поля — числа, строки и кортежи: копировать их вглубь незачем,
        # а вызывается это для каждого слоя
        merged = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "height_ranges"}
        if self.multi_param_enabled:
            for hr in self.height_ranges:
                if hr.z_min_mm <= z_mm <= hr.z_max_mm:
                    merged.update(hr.overrides)
        return merged


class SupportComplexity(StrEnum):
    BASIC = "basic"
    ADVANCED = "advanced"
    PRO = "pro"


@dataclass
class SupportProfile:
    """Support generation profile across all 8 sections plus UI complexity tier."""

    name: str = "Средний"
    complexity: SupportComplexity = SupportComplexity.BASIC

    # 1. Top (contact tip)
    tip_shape: Literal["cone", "sphere", "bar"] = "cone"
    tip_d: float = 0.4
    contact_depth: float = 0.25
    tip_len: float = 2.5

    # 2. Middle (pillar/shaft)
    pillar_d: float = 1.0
    pillar_bottom_d: float = 1.2
    max_tilt_deg: float = 45.0

    # 3. Bottom (foot & model lift)
    foot_d: float = 2.5
    foot_h: float = 1.0
    lift: float = 5.0

    # 4. Raft
    raft: bool = True
    raft_shape: Literal["skate", "plate", "cross_grid", "contour"] = "skate"
    raft_h: float = 1.0
    raft_margin: float = 1.5
    raft_slope: float = 45.0

    # 5. Mini supports (model-to-model)
    mini: bool = True
    mini_len: float = 3.0
    mini_d: float = 0.5

    # 6. Cross-bracing
    brace_auto: bool = False
    brace_d: float = 1.0
    brace_start: float = 10.0
    brace_dz: float = 2.0
    brace_xy: float = 30.0

    # 7. Tree merging
    tree_enabled: bool = False
    tree_r: float = 8.0
    tree_max: int = 4
    tree_angle: float = 35.0
    tree_d: float = 1.6

    # 8. Auto placement
    angle: float = 45.0
    spacing: float = 3.0
    min_gap: float = 1.0
    voxel: float = 0.3
    cavity: bool = False
    adaptive: bool = True
    tips_h: float = 0.2  # подпирать выступы, висящие в воздухе не меньше этого, мм (0 — нет)

    def empty_graph(self) -> SupportGraph:
        """Набор без опор, с подошвой из этого профиля."""
        raft = RaftConfig(
            enabled=bool(self.raft),
            shape=self.raft_shape,
            thickness_mm=float(self.raft_h),
            margin_mm=float(self.raft_margin),
            slope_deg=float(self.raft_slope),
        )
        return SupportGraph(raft=raft, profile_name=self.name)

    def to_params(self) -> dict[str, Any]:
        """Параметры опор словарём, как их ждёт `slicer.algorithms.supports`."""
        return {
            "tip_d": self.tip_d,
            "contact_depth": self.contact_depth,
            "tip_len": self.tip_len,
            "pillar_d": self.pillar_d,
            "pillar_bottom_d": self.pillar_bottom_d,
            "foot_d": self.foot_d,
            "foot_h": self.foot_h,
            "lift": self.lift,
            "raft": self.raft,
            "raft_h": self.raft_h,
            "raft_margin": self.raft_margin,
            "raft_slope": self.raft_slope,
            "brace_auto": self.brace_auto,
            "brace_d": self.brace_d,
            "brace_start": self.brace_start,
            "brace_dz": self.brace_dz,
            "brace_xy": self.brace_xy,
            "mini": self.mini,
            "mini_len": self.mini_len,
            "mini_d": self.mini_d,
            "tree_r": self.tree_r,
            "tree_max": float(self.tree_max),
            "tree_angle": self.tree_angle,
            "tree_d": self.tree_d,
            "cavity": self.cavity,
            "adaptive": self.adaptive,
            "angle": self.angle,
            "spacing": self.spacing,
            "min_gap": self.min_gap,
            "voxel": self.voxel,
            "tips_h": self.tips_h,
        }


# ---------------------------------------------------------------------------
# Analysis, Estimates & Encoded Slice Layers
# ---------------------------------------------------------------------------


ISLAND_SAFE_MM = 0.2  # остров, который висит не дольше, срастается с деталью раньше, чем успевает уйти
ISLAND_SAFE_MM2 = 2.0  # ...если он при этом не успел вырасти в большое пятно


@dataclass
class IslandHit:
    """Unsupported floating region detected on a sliced layer."""

    layer_index: int
    z_mm: float
    centroid_xy_mm: tuple[float, float]
    area_mm2: float
    pixel_count: int
    bbox_px: tuple[int, int, int, int] = (0, 0, 0, 0)  # (x0, y0, x1, y1)
    id: str = ""
    float_mm: float | None = None  # сколько мм печатается сам по себе (None — не измерено)
    grown_mm2: float = 0.0  # до какой площади успевает вырасти, пока висит

    @property
    def dangerous(self) -> bool:
        """Крошка, которая срастётся с деталью через слой-другой, печати не мешает."""
        if self.float_mm is None:
            return True
        return self.float_mm > ISLAND_SAFE_MM + 1e-6 or self.grown_mm2 >= ISLAND_SAFE_MM2


@dataclass
class SuctionCupHit:
    """Enclosed suction cup or resin trap detected across Z layers."""

    z_start_mm: float
    z_end_mm: float
    layer_start: int
    layer_end: int
    centroid_xyz_mm: tuple[float, float, float]
    max_area_mm2: float
    volume_ml: float
    is_vented: bool = False
    severity: Literal["low", "medium", "high"] = "medium"
    id: str = ""


SuctionCupReport = SuctionCupHit


@dataclass
class CollisionPair:
    """Detected intersection between models, supports, or build-volume bounds."""

    node_a_id: str
    node_b_id: str
    overlap_mm: float = 0.0
    kind: Literal["mesh_mesh", "mesh_bed", "support_mesh"] = "mesh_mesh"


@dataclass
class EstimateInfo:
    """Live or post-slice print volume, weight, cost, and time summary."""

    layer_count: int = 0
    height_mm: float = 0.0
    model_volume_ml: float = 0.0
    support_volume_ml: float = 0.0
    total_volume_ml: float = 0.0
    weight_g: float = 0.0
    cost: float = 0.0
    currency: str = "USD"
    print_time_s: float = 0.0
    island_count: int = 0
    island_danger: int = 0  # из них таких, что без опоры не напечатаются
    suction_count: int = 0


@dataclass
class EncodedLayer:
    """Tight-cropped compressed single slice layer mask.

    `crop` is `(x0, y0, width, height)` in full-plate pixel coordinates.
    `data_zlib` holds zlib-compressed uint8 pixel payload for `crop` (empty bytes if blank).
    """

    layer_index: int
    z_mm: float
    crop: tuple[int, int, int, int]  # (x0, y0, width, height)
    data_zlib: bytes
    lit_px: int = 0
    encoding: Literal["raw_u8_zlib", "rle_u8_zlib"] = "raw_u8_zlib"
    layer_height_mm: float = 0.05
    exposure_s: float | None = None


# ---------------------------------------------------------------------------
# Project Signals Bus
# ---------------------------------------------------------------------------


class ProjectSignals(QObject):
    """Central typed Qt signal bus emitted by `Project` on state mutations."""

    plate_added = Signal(str)  # plate_id
    plate_removed = Signal(str)  # plate_id
    plate_changed = Signal(str)  # active plate_id
    plates_reordered = Signal()

    scene_changed = Signal(str)  # plate_id
    selection_changed = Signal(list)  # list[str] selected node_ids
    transform_changed = Signal(list)  # list[str] node_ids
    modifiers_changed = Signal(str)  # node_id
    supports_changed = Signal(str)  # node_id (or "" for full plate)

    slice_changed = Signal(str)  # plate_id
    slice_layer_edited = Signal(str, int)  # plate_id, layer_index

    profile_changed = Signal(str)  # "printer" | "resin" | "print" | "support"
    estimate_changed = Signal(object)  # EstimateInfo
    dirty_changed = Signal(bool)  # unsaved state
