"""Profile storage, serialization, built-in presets, and TSMC/Z-range timing helpers."""
from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from .contracts import (
    HeightRange,
    PrinterProfile,
    PrintSettings,
    ResinProfile,
    SupportComplexity,
    SupportProfile,
)

DEFAULT_PROFILES_ROOT = Path(__file__).resolve().parent.parent.parent / "profiles"

ProfileKind = Literal["printer", "resin", "print", "support"]


def _slugify(text: str, fallback: str = "profile") -> str:
    slug = re.sub(r"[^\w\-]+", "_", text.strip().lower(), flags=re.UNICODE).strip("_")
    return slug or fallback


# ---------------------------------------------------------------------------
# Serialization Helpers
# ---------------------------------------------------------------------------


def printer_to_dict(p: PrinterProfile) -> dict[str, Any]:
    return {
        "id": p.id or _slugify(p.name, "printer"),
        "name": p.name,
        "vendor": p.vendor,
        "machine_name": p.machine_name,
        "res_xy": [int(p.res_xy[0]), int(p.res_xy[1])],
        "size_xyz": [float(p.size_xyz[0]), float(p.size_xyz[1]), float(p.size_xyz[2])],
        "pixel_pitch_xy": (
            [float(p.pixel_pitch_xy[0]), float(p.pixel_pitch_xy[1])]
            if p.pixel_pitch_xy is not None
            else None
        ),
        "mirror_x": bool(p.mirror_x),
        "mirror_y": bool(p.mirror_y),
        "invert_mask": bool(p.invert_mask),
        "uv_pwm_max": int(p.uv_pwm_max),
        "supports_tsmc": bool(p.supports_tsmc),
        "supports_per_layer_params": bool(p.supports_per_layer_params),
        "export_format": str(p.export_format),
        "sdcp_host": p.sdcp_host,
        "sdcp_mainboard_id": p.sdcp_mainboard_id,
        "gcode_start": str(p.gcode_start),
        "gcode_layer": str(p.gcode_layer),
        "gcode_end": str(p.gcode_end),
        "notes": str(p.notes),
    }


def printer_from_dict(d: dict[str, Any]) -> PrinterProfile:
    """Parse a printer: our own JSON, flat JSON, or the first program's one (`resolution_px`, `build_mm`)."""
    name = str(d.get("name", "Custom R&D"))
    pid = str(d.get("id") or _slugify(name, "printer"))

    # Resolution: res_xy | resolution_px | (res_x, res_y)
    if "res_xy" in d:
        res_xy = (int(d["res_xy"][0]), int(d["res_xy"][1]))
    elif "resolution_px" in d:
        res_xy = (int(d["resolution_px"][0]), int(d["resolution_px"][1]))
    else:
        res_xy = (int(d.get("res_x", 4096)), int(d.get("res_y", 2560)))

    # Build volume: size_xyz | build_mm | (size_x_mm, size_y_mm, size_z_mm)
    if "size_xyz" in d:
        s = d["size_xyz"]
        size_xyz = (float(s[0]), float(s[1]), float(s[2]))
    elif "build_mm" in d:
        s = d["build_mm"]
        size_xyz = (float(s[0]), float(s[1]), float(s[2]))
    else:
        size_xyz = (
            float(d.get("size_x_mm", 143.0)),
            float(d.get("size_y_mm", 89.0)),
            float(d.get("size_z_mm", 165.0)),
        )

    # Pixel pitch in um (optional)
    pitch_xy: tuple[float, float] | None = None
    if d.get("pixel_pitch_xy") is not None:
        pp = d["pixel_pitch_xy"]
        pitch_xy = (float(pp[0]), float(pp[1]))
    elif "pixel_pitch_x_um" in d and "pixel_pitch_y_um" in d:
        pitch_xy = (float(d["pixel_pitch_x_um"]), float(d["pixel_pitch_y_um"]))

    vendor = str(d.get("vendor", ""))
    if not vendor:
        # Infer vendor from first token of name when the file has none
        first = name.split()[0] if name.split() else "Custom"
        vendor = first if first.lower() in {"anycubic", "elegoo", "phrozen", "prusa"} else "Custom"

    export_fmt = str(d.get("export_format", d.get("format", "goo")))

    return PrinterProfile(
        id=pid,
        name=name,
        vendor=vendor,
        machine_name=str(d.get("machine_name", name)),
        res_xy=res_xy,
        size_xyz=size_xyz,
        pixel_pitch_xy=pitch_xy,
        mirror_x=bool(d.get("mirror_x", False)),
        mirror_y=bool(d.get("mirror_y", False)),
        invert_mask=bool(d.get("invert_mask", False)),
        uv_pwm_max=int(d.get("uv_pwm_max", 255)),
        supports_tsmc=bool(d.get("supports_tsmc", True)),
        supports_per_layer_params=bool(d.get("supports_per_layer_params", True)),
        export_format=export_fmt,
        sdcp_host=d.get("sdcp_host"),
        sdcp_mainboard_id=d.get("sdcp_mainboard_id"),
        gcode_start=str(d.get("gcode_start", "")),
        gcode_layer=str(d.get("gcode_layer", "")),
        gcode_end=str(d.get("gcode_end", "")),
        notes=str(d.get("notes", "")),
    )


def resin_to_dict(r: ResinProfile) -> dict[str, Any]:
    d = asdict(r)
    d["id"] = r.id or _slugify(r.name, "resin")
    return d


def resin_from_dict(d: dict[str, Any]) -> ResinProfile:
    name = str(d.get("name", "Standard Grey"))
    return ResinProfile(
        id=str(d.get("id") or _slugify(name, "resin")),
        name=name,
        brand=str(d.get("brand", "Generic")),
        density_g_ml=float(d.get("density_g_ml", 1.12)),
        cost_per_liter=float(d.get("cost_per_liter", 32.0)),
        currency=str(d.get("currency", "USD")),
        recommended_layer_mm=float(d.get("recommended_layer_mm", 0.05)),
        default_support_profile=str(d.get("default_support_profile", "Средний")),
        notes=str(d.get("notes", "")),
    )


def _pair_float(val: Any, default: tuple[float, float]) -> tuple[float, float]:
    if val is None:
        return default
    if isinstance(val, (int, float)):
        return (float(val), 0.0)
    return (float(val[0]), float(val[1]))


def print_settings_to_dict(s: PrintSettings) -> dict[str, Any]:
    d = asdict(s)
    d["id"] = s.id or _slugify(s.name, "print")
    for k in (
        "bottom_lift_dist_mm",
        "bottom_lift_speed_mm_m",
        "bottom_retract_dist_mm",
        "bottom_retract_speed_mm_m",
        "lift_dist_mm",
        "lift_speed_mm_m",
        "retract_dist_mm",
        "retract_speed_mm_m",
        "shrinkage_pct",
    ):
        d[k] = list(d[k])
    d["height_ranges"] = [
        {
            "z_min_mm": float(hr.z_min_mm),
            "z_max_mm": float(hr.z_max_mm),
            "overrides": dict(hr.overrides),
        }
        for hr in s.height_ranges
    ]
    return d


def print_settings_from_dict(d: dict[str, Any]) -> PrintSettings:
    name = str(d.get("name", "Default 0.05mm"))
    shrink = d.get("shrinkage_pct", (100.0, 100.0, 100.0))
    ranges: list[HeightRange] = []
    for hr in d.get("height_ranges", []):
        ranges.append(
            HeightRange(
                z_min_mm=float(hr["z_min_mm"]),
                z_max_mm=float(hr["z_max_mm"]),
                overrides=dict(hr.get("overrides", {})),
            )
        )
    return PrintSettings(
        id=str(d.get("id") or _slugify(name, "print")),
        name=name,
        layer_height_mm=float(d.get("layer_height_mm", 0.05)),
        bottom_layer_count=int(d.get("bottom_layer_count", 5)),
        bottom_exposure_s=float(d.get("bottom_exposure_s", 28.0)),
        bottom_pwm=int(d.get("bottom_pwm", 255)),
        transition_layer_count=int(d.get("transition_layer_count", 6)),
        transition_type="cubic" if d.get("transition_type") == "cubic" else "linear",
        exposure_s=float(d.get("exposure_s", 2.4)),
        normal_pwm=int(d.get("normal_pwm", 255)),
        wait_mode=(
            "light_off_delay" if d.get("wait_mode") == "light_off_delay" else "rest_time"
        ),
        rest_before_lift_s=float(d.get("rest_before_lift_s", 0.5)),
        rest_after_lift_s=float(d.get("rest_after_lift_s", 0.0)),
        rest_after_retract_s=float(d.get("rest_after_retract_s", 1.5)),
        light_off_delay_s=float(d.get("light_off_delay_s", 0.0)),
        bottom_light_off_delay_s=float(d.get("bottom_light_off_delay_s", 0.0)),
        bottom_lift_dist_mm=_pair_float(d.get("bottom_lift_dist_mm"), (3.0, 4.0)),
        bottom_lift_speed_mm_m=_pair_float(d.get("bottom_lift_speed_mm_m"), (45.0, 180.0)),
        bottom_retract_dist_mm=_pair_float(d.get("bottom_retract_dist_mm"), (4.0, 3.0)),
        bottom_retract_speed_mm_m=_pair_float(d.get("bottom_retract_speed_mm_m"), (180.0, 60.0)),
        lift_dist_mm=_pair_float(d.get("lift_dist_mm"), (3.0, 4.0)),
        lift_speed_mm_m=_pair_float(d.get("lift_speed_mm_m"), (60.0, 240.0)),
        retract_dist_mm=_pair_float(d.get("retract_dist_mm"), (4.0, 3.0)),
        retract_speed_mm_m=_pair_float(d.get("retract_speed_mm_m"), (240.0, 65.0)),
        aa_enabled=bool(d.get("aa_enabled", True)),
        aa_level=int(d.get("aa_level", 4)),
        grey_level=int(d.get("grey_level", 127)),
        image_blur_enabled=bool(d.get("image_blur_enabled", False)),
        image_blur_px=int(d.get("image_blur_px", 2)),
        xy_tolerance_a_mm=float(d.get("xy_tolerance_a_mm", 0.0)),
        xy_tolerance_b_mm=float(d.get("xy_tolerance_b_mm", 0.0)),
        bottom_tolerance_a_mm=float(d.get("bottom_tolerance_a_mm", 0.0)),
        bottom_tolerance_b_mm=float(d.get("bottom_tolerance_b_mm", 0.0)),
        shrinkage_pct=(float(shrink[0]), float(shrink[1]), float(shrink[2])),
        multi_param_enabled=bool(d.get("multi_param_enabled", False)),
        height_ranges=ranges,
    )


def support_profile_to_dict(sp: SupportProfile) -> dict[str, Any]:
    d = asdict(sp)
    d["complexity"] = str(
        sp.complexity.value if isinstance(sp.complexity, SupportComplexity) else sp.complexity
    )
    return d


def support_profile_from_dict(d: dict[str, Any], name: str | None = None) -> SupportProfile:
    raw_complexity = d.get("complexity", SupportComplexity.BASIC.value)
    try:
        complexity = SupportComplexity(raw_complexity)
    except ValueError:
        complexity = SupportComplexity.BASIC

    tip_shape = d.get("tip_shape", "cone")
    if tip_shape not in ("cone", "sphere", "bar"):
        tip_shape = "cone"

    raft_shape = d.get("raft_shape", "skate")
    if raft_shape not in ("skate", "plate", "cross_grid", "contour"):
        raft_shape = "skate"

    return SupportProfile(
        name=str(name or d.get("name", "Средний")),
        complexity=complexity,
        tip_shape=tip_shape,
        tip_d=float(d.get("tip_d", 0.4)),
        contact_depth=float(d.get("contact_depth", 0.25)),
        tip_len=float(d.get("tip_len", 2.5)),
        pillar_d=float(d.get("pillar_d", 1.0)),
        pillar_bottom_d=float(d.get("pillar_bottom_d", 1.2)),
        max_tilt_deg=float(d.get("max_tilt_deg", 45.0)),
        foot_d=float(d.get("foot_d", 2.5)),
        foot_h=float(d.get("foot_h", 1.0)),
        lift=float(d.get("lift", 5.0)),
        raft=bool(d.get("raft", True)),
        raft_shape=raft_shape,
        raft_h=float(d.get("raft_h", 1.0)),
        raft_margin=float(d.get("raft_margin", 1.5)),
        raft_slope=float(d.get("raft_slope", 45.0)),
        mini=bool(d.get("mini", True)),
        mini_len=float(d.get("mini_len", 3.0)),
        mini_d=float(d.get("mini_d", 0.5)),
        brace_auto=bool(d.get("brace_auto", False)),
        brace_d=float(d.get("brace_d", 1.0)),
        brace_start=float(d.get("brace_start", 10.0)),
        brace_dz=float(d.get("brace_dz", 2.0)),
        brace_xy=float(d.get("brace_xy", 30.0)),
        tree_enabled=bool(d.get("tree_enabled", False)),
        tree_r=float(d.get("tree_r", 8.0)),
        tree_max=int(round(float(d.get("tree_max", 4)))),
        tree_angle=float(d.get("tree_angle", 35.0)),
        tree_d=float(d.get("tree_d", 1.6)),
        angle=float(d.get("angle", 45.0)),
        spacing=float(d.get("spacing", 3.0)),
        min_gap=float(d.get("min_gap", 1.0)),
        voxel=float(d.get("voxel", 0.3)),
        cavity=bool(d.get("cavity", False)),
        adaptive=bool(d.get("adaptive", True)),
        tips_h=float(d.get("tips_h", 0.2)),
    )


# ---------------------------------------------------------------------------
# PrintSettings Resolution: Z-Ranges, Transition Ramp, TSMC & Rest-Time Calc
# ---------------------------------------------------------------------------


def resolve_settings_for_z(settings: PrintSettings, z_mm: float) -> PrintSettings:
    """Return a concrete `PrintSettings` with matching Z-range overrides applied."""
    if not settings.multi_param_enabled or not settings.height_ranges:
        return copy.deepcopy(settings)
    merged = settings.effective_for_z(z_mm)
    merged["height_ranges"] = []
    merged["multi_param_enabled"] = False
    return print_settings_from_dict(merged)


def transition_factor(
    layer_index: int,
    bottom_layer_count: int,
    transition_layer_count: int,
    transition_type: Literal["linear", "cubic"] = "linear",
) -> float:
    """Return blend weight in `[0.0, 1.0]` (`1.0` = full bottom, `0.0` = full normal)."""
    if layer_index < bottom_layer_count:
        return 1.0
    if transition_layer_count <= 0:
        return 0.0
    step = layer_index - bottom_layer_count + 1
    if step > transition_layer_count:
        return 0.0
    t = step / float(transition_layer_count + 1)
    rem = 1.0 - t
    if transition_type == "cubic":
        return rem * rem * rem
    return rem


def effective_exposure_s(
    settings: PrintSettings,
    layer_index: int,
    z_mm: float | None = None,
) -> float:
    """Compute exposure seconds for `layer_index` with bottom/transition ramp and Z-ranges."""
    eff = settings.effective_for_z(z_mm) if z_mm is not None else asdict(settings)
    bottom_n = int(eff["bottom_layer_count"])
    trans_n = int(eff["transition_layer_count"])
    trans_type = "cubic" if eff.get("transition_type") == "cubic" else "linear"
    bottom_exp = float(eff["bottom_exposure_s"])
    normal_exp = float(eff["exposure_s"])
    w = transition_factor(layer_index, bottom_n, trans_n, trans_type)
    return normal_exp + (bottom_exp - normal_exp) * w


def effective_pwm(
    settings: PrintSettings,
    layer_index: int,
    z_mm: float | None = None,
) -> int:
    """Compute UV LED PWM (0..255) for `layer_index`."""
    eff = settings.effective_for_z(z_mm) if z_mm is not None else asdict(settings)
    bottom_n = int(eff["bottom_layer_count"])
    trans_n = int(eff["transition_layer_count"])
    trans_type = "cubic" if eff.get("transition_type") == "cubic" else "linear"
    b_pwm = int(eff["bottom_pwm"])
    n_pwm = int(eff["normal_pwm"])
    w = transition_factor(layer_index, bottom_n, trans_n, trans_type)
    return max(0, min(255, int(round(n_pwm + (b_pwm - n_pwm) * w))))


def tsmc_motion_time_s(
    dists_mm: tuple[float, float],
    speeds_mm_m: tuple[float, float],
    supports_tsmc: bool = True,
) -> float:
    """Compute Z-axis lift or retract travel duration in seconds.

    `dists_mm = (stage1_mm, stage2_mm)`, `speeds_mm_m = (stage1_mm_per_min, stage2_mm_per_min)`.
    When `supports_tsmc` is False, total distance runs at stage-1 speed.
    """
    d1, d2 = max(0.0, float(dists_mm[0])), max(0.0, float(dists_mm[1]))
    v1, v2 = float(speeds_mm_m[0]), float(speeds_mm_m[1])
    if not supports_tsmc:
        total_d = d1 + d2
        v = v1 if v1 > 0.0 else v2
        return (total_d / (v / 60.0)) if (total_d > 0.0 and v > 0.0) else 0.0
    t = 0.0
    if d1 > 0.0 and v1 > 0.0:
        t += d1 / (v1 / 60.0)
    if d2 > 0.0 and v2 > 0.0:
        t += d2 / (v2 / 60.0)
    return t


def layer_wait_time_s(
    settings: PrintSettings,
    is_bottom: bool,
    motion_time_s: float,
    z_mm: float | None = None,
) -> float:
    """Compute dark wait/rest time added beyond Z motion for one layer."""
    eff = settings.effective_for_z(z_mm) if z_mm is not None else asdict(settings)
    if eff.get("wait_mode") == "light_off_delay":
        lod = float(
            eff["bottom_light_off_delay_s"] if is_bottom else eff["light_off_delay_s"]
        )
        return max(0.0, lod - motion_time_s)
    return (
        max(0.0, float(eff["rest_before_lift_s"]))
        + max(0.0, float(eff["rest_after_lift_s"]))
        + max(0.0, float(eff["rest_after_retract_s"]))
    )


def layer_motion_params(
    settings: PrintSettings,
    layer_index: int,
    z_mm: float | None = None,
    supports_tsmc: bool = True,
) -> dict[str, Any]:
    """Resolve full per-layer exposure, PWM, TSMC motion, rest time, and cycle duration."""
    eff = settings.effective_for_z(z_mm) if z_mm is not None else asdict(settings)
    bottom_n = int(eff["bottom_layer_count"])
    trans_n = int(eff["transition_layer_count"])
    is_bottom = layer_index < bottom_n
    is_transition = (not is_bottom) and (layer_index < bottom_n + trans_n)

    if is_bottom:
        lift_dist = _pair_float(eff["bottom_lift_dist_mm"], (3.0, 4.0))
        lift_speed = _pair_float(eff["bottom_lift_speed_mm_m"], (45.0, 180.0))
        retract_dist = _pair_float(eff["bottom_retract_dist_mm"], (4.0, 3.0))
        retract_speed = _pair_float(eff["bottom_retract_speed_mm_m"], (180.0, 60.0))
    else:
        lift_dist = _pair_float(eff["lift_dist_mm"], (3.0, 4.0))
        lift_speed = _pair_float(eff["lift_speed_mm_m"], (60.0, 240.0))
        retract_dist = _pair_float(eff["retract_dist_mm"], (4.0, 3.0))
        retract_speed = _pair_float(eff["retract_speed_mm_m"], (240.0, 65.0))

    lift_t = tsmc_motion_time_s(lift_dist, lift_speed, supports_tsmc=supports_tsmc)
    retract_t = tsmc_motion_time_s(retract_dist, retract_speed, supports_tsmc=supports_tsmc)
    motion_t = lift_t + retract_t
    wait_t = layer_wait_time_s(settings, is_bottom, motion_t, z_mm=z_mm)
    exp_s = effective_exposure_s(settings, layer_index, z_mm=z_mm)
    pwm = effective_pwm(settings, layer_index, z_mm=z_mm)

    return {
        "layer_index": layer_index,
        "z_mm": z_mm,
        "is_bottom": is_bottom,
        "is_transition": is_transition,
        "exposure_s": exp_s,
        "pwm": pwm,
        "lift_dist_mm": lift_dist,
        "lift_speed_mm_m": lift_speed,
        "retract_dist_mm": retract_dist,
        "retract_speed_mm_m": retract_speed,
        "lift_time_s": lift_t,
        "retract_time_s": retract_t,
        "motion_time_s": motion_t,
        "wait_time_s": wait_t,
        "total_layer_time_s": exp_s + motion_t + wait_t,
    }


def layer_cycle_time_s(
    settings: PrintSettings,
    layer_index: int,
    z_mm: float | None = None,
    supports_tsmc: bool = True,
) -> float:
    """Return total duration (seconds) for printing `layer_index`."""
    return float(
        layer_motion_params(
            settings, layer_index, z_mm=z_mm, supports_tsmc=supports_tsmc
        )["total_layer_time_s"]
    )


def compute_layer_schedule(
    z_max_mm: float,
    settings: PrintSettings,
) -> list[tuple[float, float]]:
    """Build list of `(z_mid_mm, layer_height_mm)` from `0` up to `z_max_mm`.

    Supports multi-parameter Z-height ranges with variable `layer_height_mm`.
    """
    if z_max_mm <= 1e-6:
        return []
    schedule: list[tuple[float, float]] = []
    z_cur = 0.0
    max_layers = 200_000
    while z_cur < z_max_mm - 1e-6 and len(schedule) < max_layers:
        eff = settings.effective_for_z(z_cur) if settings.multi_param_enabled else None
        lh = float(eff["layer_height_mm"]) if eff is not None else float(settings.layer_height_mm)
        lh = max(0.005, lh)
        z_mid = z_cur + 0.5 * lh
        schedule.append((round(z_mid, 6), lh))
        z_cur += lh
    return schedule


# ---------------------------------------------------------------------------
# Built-In Presets Library
# ---------------------------------------------------------------------------


def builtin_printers() -> list[PrinterProfile]:
    return [
        PrinterProfile(
            id="anycubic_photon_m3_plus",
            name="Anycubic Photon M3 Plus",
            vendor="Anycubic",
            machine_name="Photon Mono X 6K / M3 Plus",
            res_xy=(5760, 3600),
            size_xyz=(198.15, 123.84, 245.0),
            pixel_pitch_xy=(34.4, 34.4),
            mirror_x=False,
            mirror_y=False,
            invert_mask=False,
            uv_pwm_max=255,
            supports_tsmc=True,
            supports_per_layer_params=True,
            export_format="pwmb",
            notes='9.25" 6K monochrome LCD (34.4 um).',
        ),
        PrinterProfile(
            id="elegoo_saturn_4_ultra",
            name="Elegoo Saturn 4 Ultra",
            vendor="Elegoo",
            machine_name="Saturn 4 Ultra",
            res_xy=(11520, 5120),
            size_xyz=(218.88, 122.88, 220.0),
            pixel_pitch_xy=(19.0, 24.0),
            mirror_x=True,
            mirror_y=False,
            invert_mask=False,
            uv_pwm_max=255,
            supports_tsmc=True,
            supports_per_layer_params=True,
            export_format="goo",
            notes='10" 12K monochrome LCD (19x24 um), tilt release, SDCP v3 LAN.',
        ),
        PrinterProfile(
            id="elegoo_mars_5_ultra",
            name="Elegoo Mars 5 Ultra",
            vendor="Elegoo",
            machine_name="Mars 5 Ultra",
            res_xy=(8520, 4320),
            size_xyz=(153.36, 77.76, 165.0),
            pixel_pitch_xy=(18.0, 18.0),
            mirror_x=True,
            mirror_y=False,
            invert_mask=False,
            uv_pwm_max=255,
            supports_tsmc=True,
            supports_per_layer_params=True,
            export_format="goo",
            notes='7" 9K monochrome LCD (18x18 um), tilt release, SDCP v3 LAN.',
        ),
        PrinterProfile(
            id="phrozen_sonic_mini_8k_s",
            name="Phrozen Sonic Mini 8K S",
            vendor="Phrozen",
            machine_name="Sonic Mini 8K S",
            res_xy=(7500, 3240),
            size_xyz=(165.0, 71.28, 180.0),
            pixel_pitch_xy=(22.0, 22.0),
            mirror_x=False,
            mirror_y=False,
            invert_mask=False,
            uv_pwm_max=255,
            supports_tsmc=True,
            supports_per_layer_params=True,
            export_format="goo",
            notes='7.1" 8K monochrome LCD (22 um).',
        ),
        PrinterProfile(
            id="prusa_sl1s_speed",
            name="Prusa SL1S SPEED",
            vendor="Prusa",
            machine_name="SL1S",
            res_xy=(2560, 1620),
            size_xyz=(127.0, 80.0, 150.0),
            pixel_pitch_xy=(49.6, 49.4),
            mirror_x=False,
            mirror_y=False,
            invert_mask=False,
            uv_pwm_max=255,
            supports_tsmc=False,
            supports_per_layer_params=False,
            export_format="sl1s",
            notes='5.96" monochrome LCD (49.6 um), open .sl1s ZIP format.',
        ),
        PrinterProfile(
            id="custom_rd_16k",
            name="Custom R&D 16K Printer",
            vendor="Custom R&D",
            machine_name="Custom-RD-16K",
            res_xy=(15120, 6230),
            size_xyz=(211.68, 118.37, 250.0),
            pixel_pitch_xy=(14.0, 19.0),
            mirror_x=False,
            mirror_y=False,
            invert_mask=False,
            uv_pwm_max=255,
            supports_tsmc=True,
            supports_per_layer_params=True,
            export_format="png_zip",
            gcode_start="; Custom R&D 16K Start\nG21\nG90\nG28 Z0\n",
            gcode_layer="; Layer {layer_index} Z={z_mm:.3f}mm EXP={exposure_s:.2f}s PWM={pwm}\n",
            gcode_end="; Custom R&D 16K End\nG1 Z{size_z_mm:.1f} F300\nM18\n",
            notes="Configurable 16K R&D MSLA platform with custom pixel pitch, PWM, TSMC & G-code hooks.",
        ),
    ]


def builtin_resins() -> list[ResinProfile]:
    return [
        ResinProfile(
            id="standard_grey",
            name="Standard Grey",
            brand="Generic",
            density_g_ml=1.12,
            cost_per_liter=28.0,
            currency="USD",
            recommended_layer_mm=0.05,
            default_support_profile="Средний",
            notes="General-purpose fast photopolymer resin.",
        ),
        ResinProfile(
            id="abs_like_grey",
            name="ABS-Like Grey",
            brand="Generic",
            density_g_ml=1.15,
            cost_per_liter=35.0,
            currency="USD",
            recommended_layer_mm=0.05,
            default_support_profile="Средний",
            notes="Higher impact resistance and lower brittleness for miniatures & enclosures.",
        ),
        ResinProfile(
            id="tough_engineering",
            name="Tough/Engineering",
            brand="Generic",
            density_g_ml=1.18,
            cost_per_liter=58.0,
            currency="USD",
            recommended_layer_mm=0.05,
            default_support_profile="Тяжёлый",
            notes="High-viscosity structural resin; benefits from longer rest-after-retract.",
        ),
        ResinProfile(
            id="castable_wax",
            name="Castable Wax",
            brand="Generic",
            density_g_ml=1.08,
            cost_per_liter=120.0,
            currency="USD",
            recommended_layer_mm=0.03,
            default_support_profile="Лёгкий",
            notes="Jewelry & dental burnout resin for fine 30 um details.",
        ),
        ResinProfile(
            id="high_temp_clear",
            name="High-Temp Clear",
            brand="Generic",
            density_g_ml=1.20,
            cost_per_liter=85.0,
            currency="USD",
            recommended_layer_mm=0.05,
            default_support_profile="Тяжёлый",
            notes="High HDT translucent engineering resin for molds and thermal fixtures.",
        ),
    ]


def builtin_print_settings() -> list[PrintSettings]:
    return [
        PrintSettings(
            id="standard_005",
            name="Standard 0.05mm",
            layer_height_mm=0.05,
            bottom_layer_count=5,
            bottom_exposure_s=28.0,
            transition_layer_count=6,
            exposure_s=2.4,
            rest_before_lift_s=0.5,
            rest_after_lift_s=0.0,
            rest_after_retract_s=1.5,
        ),
        PrintSettings(
            id="fine_detail_003",
            name="Fine Detail 0.03mm",
            layer_height_mm=0.03,
            bottom_layer_count=6,
            bottom_exposure_s=26.0,
            transition_layer_count=8,
            transition_type="cubic",
            exposure_s=1.9,
            rest_before_lift_s=0.5,
            rest_after_lift_s=0.0,
            rest_after_retract_s=2.0,
            aa_enabled=True,
            aa_level=8,
            image_blur_enabled=True,
            image_blur_px=2,
        ),
        PrintSettings(
            id="fast_draft_010",
            name="Fast Draft 0.10mm",
            layer_height_mm=0.10,
            bottom_layer_count=4,
            bottom_exposure_s=32.0,
            transition_layer_count=4,
            exposure_s=3.2,
            rest_before_lift_s=0.3,
            rest_after_lift_s=0.0,
            rest_after_retract_s=1.0,
            lift_speed_mm_m=(80.0, 300.0),
            retract_speed_mm_m=(300.0, 90.0),
        ),
    ]


def builtin_support_profiles() -> list[SupportProfile]:
    return [
        SupportProfile(
            name="Лёгкий",
            complexity=SupportComplexity.BASIC,
            tip_shape="cone",
            tip_d=0.3,
            contact_depth=0.2,
            tip_len=2.0,
            pillar_d=0.8,
            pillar_bottom_d=1.0,
            foot_d=2.0,
            foot_h=1.0,
            lift=5.0,
            raft=True,
            raft_shape="skate",
            raft_h=1.0,
            raft_margin=1.5,
            raft_slope=45.0,
            spacing=2.5,
        ),
        SupportProfile(
            name="Средний",
            complexity=SupportComplexity.BASIC,
            tip_shape="cone",
            tip_d=0.4,
            contact_depth=0.25,
            tip_len=2.5,
            pillar_d=1.0,
            pillar_bottom_d=1.2,
            foot_d=2.5,
            foot_h=1.0,
            lift=5.0,
            raft=True,
            raft_shape="skate",
            raft_h=1.0,
            raft_margin=1.5,
            raft_slope=45.0,
            spacing=3.0,
        ),
        SupportProfile(
            name="Тяжёлый",
            complexity=SupportComplexity.ADVANCED,
            tip_shape="cone",
            tip_d=0.6,
            contact_depth=0.35,
            tip_len=3.0,
            pillar_d=1.5,
            pillar_bottom_d=2.0,
            foot_d=3.5,
            foot_h=1.5,
            lift=7.0,
            raft=True,
            raft_shape="skate",
            raft_h=1.2,
            raft_margin=2.0,
            raft_slope=45.0,
            brace_auto=True,
            spacing=3.5,
        ),
    ]


# ---------------------------------------------------------------------------
# ProfileStore
# ---------------------------------------------------------------------------


class ProfileStore:
    """Manages Printer, Resin, PrintSettings, and Support profiles on disk.

    One JSON file per profile in `profiles/{printers,resins,prints,supports}/`.
    """

    def __init__(
        self,
        root_dir: Path | str | None = None,
        seed_builtins: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir) if root_dir is not None else DEFAULT_PROFILES_ROOT
        self.printers_dir = self.root_dir / "printers"
        self.resins_dir = self.root_dir / "resins"
        self.prints_dir = self.root_dir / "prints"
        self.supports_dir = self.root_dir / "supports"

        self._printers: dict[str, PrinterProfile] = {}
        self._resins: dict[str, ResinProfile] = {}
        self._prints: dict[str, PrintSettings] = {}
        self._supports: dict[str, SupportProfile] = {}

        self._ensure_dirs()
        if seed_builtins:
            self._seed_missing_builtins()
        self.reload()

    def _ensure_dirs(self) -> None:
        for d in (self.printers_dir, self.resins_dir, self.prints_dir, self.supports_dir):
            d.mkdir(parents=True, exist_ok=True)

    def _seed_missing_builtins(self) -> None:
        for p in builtin_printers():
            path = self.printers_dir / f"{_slugify(p.id or p.name, 'printer')}.json"
            if not path.exists():
                path.write_text(
                    json.dumps(printer_to_dict(p), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        for r in builtin_resins():
            path = self.resins_dir / f"{_slugify(r.id or r.name, 'resin')}.json"
            if not path.exists():
                path.write_text(
                    json.dumps(resin_to_dict(r), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        for s in builtin_print_settings():
            path = self.prints_dir / f"{_slugify(s.id or s.name, 'print')}.json"
            if not path.exists():
                path.write_text(
                    json.dumps(print_settings_to_dict(s), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        for sp in builtin_support_profiles():
            path = self.supports_dir / f"{_slugify(sp.name, 'support')}.json"
            if not path.exists():
                path.write_text(
                    json.dumps(support_profile_to_dict(sp), ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )

    def reload(self) -> None:
        """Load all profiles from disk."""
        self._printers.clear()
        self._resins.clear()
        self._prints.clear()
        self._supports.clear()

        for p in sorted(self.printers_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                prof = printer_from_dict(data)
                self._printers[prof.id] = prof
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue

        for p in sorted(self.resins_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                resin = resin_from_dict(data)
                self._resins[resin.id] = resin
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue

        for p in sorted(self.prints_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                ps = print_settings_from_dict(data)
                self._prints[ps.id] = ps
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                continue

        for p in sorted(self.supports_dir.glob("*.json")):
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                sp = support_profile_from_dict(data)
                self._supports[sp.name] = sp
            except (OSError, ValueError, KeyError, TypeError):
                continue

    # --- Printers CRUD --------------------------------------------------

    def list_printers(self) -> list[PrinterProfile]:
        return [copy.deepcopy(p) for p in self._printers.values()]

    def get_printer(self, key: str) -> PrinterProfile | None:
        if key in self._printers:
            return copy.deepcopy(self._printers[key])
        for p in self._printers.values():
            if p.name == key:
                return copy.deepcopy(p)
        return None

    def save_printer(self, profile: PrinterProfile) -> Path:
        if not profile.id:
            profile.id = _slugify(profile.name, "printer")
        self._printers[profile.id] = copy.deepcopy(profile)
        path = self.printers_dir / f"{_slugify(profile.id, 'printer')}.json"
        path.write_text(
            json.dumps(printer_to_dict(profile), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def delete_printer(self, key: str) -> bool:
        target = self.get_printer(key)
        if target is None:
            return False
        self._printers.pop(target.id, None)
        path = self.printers_dir / f"{_slugify(target.id, 'printer')}.json"
        if path.exists():
            path.unlink()
        return True

    # --- Resins CRUD ----------------------------------------------------

    def list_resins(self) -> list[ResinProfile]:
        return [copy.deepcopy(r) for r in self._resins.values()]

    def get_resin(self, key: str) -> ResinProfile | None:
        if key in self._resins:
            return copy.deepcopy(self._resins[key])
        for r in self._resins.values():
            if r.name == key:
                return copy.deepcopy(r)
        return None

    def save_resin(self, profile: ResinProfile) -> Path:
        if not profile.id:
            profile.id = _slugify(profile.name, "resin")
        self._resins[profile.id] = copy.deepcopy(profile)
        path = self.resins_dir / f"{_slugify(profile.id, 'resin')}.json"
        path.write_text(
            json.dumps(resin_to_dict(profile), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def delete_resin(self, key: str) -> bool:
        target = self.get_resin(key)
        if target is None:
            return False
        self._resins.pop(target.id, None)
        path = self.resins_dir / f"{_slugify(target.id, 'resin')}.json"
        if path.exists():
            path.unlink()
        return True

    # --- PrintSettings CRUD ---------------------------------------------

    def list_print_settings(self) -> list[PrintSettings]:
        return [copy.deepcopy(s) for s in self._prints.values()]

    def get_print_settings(self, key: str) -> PrintSettings | None:
        if key in self._prints:
            return copy.deepcopy(self._prints[key])
        for s in self._prints.values():
            if s.name == key:
                return copy.deepcopy(s)
        return None

    def save_print_settings(self, settings: PrintSettings) -> Path:
        if not settings.id:
            settings.id = _slugify(settings.name, "print")
        self._prints[settings.id] = copy.deepcopy(settings)
        path = self.prints_dir / f"{_slugify(settings.id, 'print')}.json"
        path.write_text(
            json.dumps(print_settings_to_dict(settings), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def delete_print_settings(self, key: str) -> bool:
        target = self.get_print_settings(key)
        if target is None:
            return False
        self._prints.pop(target.id, None)
        path = self.prints_dir / f"{_slugify(target.id, 'print')}.json"
        if path.exists():
            path.unlink()
        return True

    # --- SupportProfile CRUD --------------------------------------------

    def list_supports(self) -> list[SupportProfile]:
        return [copy.deepcopy(sp) for sp in self._supports.values()]

    def get_support(self, name: str) -> SupportProfile | None:
        if name in self._supports:
            return copy.deepcopy(self._supports[name])
        lower = name.strip().lower()
        alias_map = {"light": "Лёгкий", "medium": "Средний", "heavy": "Тяжёлый"}
        if lower in alias_map and alias_map[lower] in self._supports:
            return copy.deepcopy(self._supports[alias_map[lower]])
        return None

    def save_support(self, profile: SupportProfile) -> Path:
        self._supports[profile.name] = copy.deepcopy(profile)
        path = self.supports_dir / f"{_slugify(profile.name, 'support')}.json"
        path.write_text(
            json.dumps(support_profile_to_dict(profile), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return path

    def delete_support(self, name: str) -> bool:
        target = self.get_support(name)
        if target is None:
            return False
        self._supports.pop(target.name, None)
        path = self.supports_dir / f"{_slugify(target.name, 'support')}.json"
        if path.exists():
            path.unlink()
        return True

    # --- JSON Import / Export -------------------------------------------

    def export_json(self, kind: ProfileKind, key: str, dest: Path | str) -> Path:
        dest_path = Path(dest)
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        if kind == "printer":
            obj = self.get_printer(key)
            if obj is None:
                raise KeyError(f"Unknown printer profile: {key}")
            payload = {"kind": "printer", "data": printer_to_dict(obj)}
        elif kind == "resin":
            obj = self.get_resin(key)
            if obj is None:
                raise KeyError(f"Unknown resin profile: {key}")
            payload = {"kind": "resin", "data": resin_to_dict(obj)}
        elif kind == "print":
            obj = self.get_print_settings(key)
            if obj is None:
                raise KeyError(f"Unknown print settings: {key}")
            payload = {"kind": "print", "data": print_settings_to_dict(obj)}
        elif kind == "support":
            obj = self.get_support(key)
            if obj is None:
                raise KeyError(f"Unknown support profile: {key}")
            payload = {"kind": "support", "data": support_profile_to_dict(obj)}
        else:
            raise ValueError(f"Unsupported profile kind: {kind}")
        dest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return dest_path

    def import_json(
        self,
        kind: ProfileKind,
        src: Path | str,
        save: bool = True,
    ) -> PrinterProfile | ResinProfile | PrintSettings | SupportProfile:
        raw = json.loads(Path(src).read_text(encoding="utf-8"))
        data = raw["data"] if isinstance(raw, dict) and "data" in raw and "kind" in raw else raw
        if kind == "printer":
            obj = printer_from_dict(data)
            if save:
                self.save_printer(obj)
            return obj
        if kind == "resin":
            obj = resin_from_dict(data)
            if save:
                self.save_resin(obj)
            return obj
        if kind == "print":
            obj = print_settings_from_dict(data)
            if save:
                self.save_print_settings(obj)
            return obj
        if kind == "support":
            obj = support_profile_from_dict(data)
            if save:
                self.save_support(obj)
            return obj
        raise ValueError(f"Unsupported profile kind: {kind}")

    # --- Convenience Defaults -------------------------------------------

    def default_printer(self) -> PrinterProfile:
        return (
            self.get_printer("anycubic_photon_m3_plus")
            or next(iter(self._printers.values()), builtin_printers()[0])
        )

    def default_resin(self) -> ResinProfile:
        return (
            self.get_resin("standard_grey")
            or next(iter(self._resins.values()), builtin_resins()[0])
        )

    def default_print_settings(self) -> PrintSettings:
        return (
            self.get_print_settings("standard_005")
            or next(iter(self._prints.values()), builtin_print_settings()[0])
        )

    def default_support_profile(self) -> SupportProfile:
        return (
            self.get_support("Средний")
            or next(iter(self._supports.values()), builtin_support_profiles()[1])
        )
