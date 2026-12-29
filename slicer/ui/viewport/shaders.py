"""Clean OpenGL 3.3 Core GLSL shaders and program management for slicer.

All shaders strictly target `#version 330 core` for 100% reliability on Intel UHD
Graphics drivers as well as discrete NVIDIA/AMD GPUs.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

try:
    from OpenGL import GL as gl  # type: ignore[import-untyped]
except Exception:  # pragma: no cover - optional headless fallback
    gl = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 1. Fullscreen Viewport Background Gradient (#1C2029 top -> #12141A bottom)
# ---------------------------------------------------------------------------

BG_VERT = """#version 330 core
out vec2 v_uv;
void main() {
    // Fullscreen triangle via gl_VertexID (0, 1, 2)
    vec2 pos = vec2(
        (gl_VertexID == 1) ? 3.0 : -1.0,
        (gl_VertexID == 2) ? 3.0 : -1.0
    );
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.9999, 1.0);
}
"""

BG_FRAG = """#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform vec3 u_top_color;
uniform vec3 u_bot_color;

void main() {
    float t = clamp(v_uv.y, 0.0, 1.0);
    // Subtle vertical gradient + very gentle radial vignette
    vec3 col = mix(u_bot_color, u_top_color, smoothstep(0.0, 1.0, t));
    float d = length(v_uv - vec2(0.5, 0.55));
    col *= (1.0 - 0.08 * smoothstep(0.35, 0.95, d));
    frag_color = vec4(col, 1.0);
}
"""


# ---------------------------------------------------------------------------
# 2. Main Mesh PBR/MatCap Shader (Solid, XRay, Cavity, Wireframe, Overhang)
# ---------------------------------------------------------------------------

MESH_VERT = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in float a_overhang_mask;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat3 u_normal_mat;

out vec3 v_world_pos;
out vec3 v_world_normal;
out float v_overhang_mask;

void main() {
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_world_normal = normalize(u_normal_mat * a_normal);
    v_overhang_mask = a_overhang_mask;
    gl_Position = u_proj * u_view * wp;
}
"""

MESH_FRAG = """#version 330 core
in vec3 v_world_pos;
in vec3 v_world_normal;
in float v_overhang_mask;

out vec4 frag_color;

uniform vec3 u_cam_pos;
uniform int u_view_mode;          // 0=SOLID, 1=XRAY, 2=CAVITY, 3=WIREFRAME, 4=OVERHANG
uniform vec4 u_base_color;        // default resin blue-grey #5B8DBE
uniform float u_opacity;          // 0.0 .. 1.0
uniform int u_selected;           // 1 -> cyan tint #22C8E8
uniform int u_colliding;          // 1 -> red tint #EF4444
uniform int u_clip_enabled;       // 1 -> live Z-clip active
uniform float u_clip_z;           // clip plane height in mm
uniform float u_overhang_angle;   // threshold degrees (default 45.0)
uniform int u_use_overhang_mask;  // 1 -> highlight per-vertex overhang mask
uniform int u_is_wire_pass;       // 1 -> wireframe overlay pass

vec3 studio_shade(vec3 N, vec3 V, vec3 albedo) {
    // 3-point studio / MatCap-inspired lighting for resin CAD readability
    vec3 L_key  = normalize(vec3(0.45, -0.55, 0.72));
    vec3 L_fill = normalize(vec3(-0.65, 0.40, 0.35));
    vec3 L_rim  = normalize(vec3(-0.20, 0.75, 0.62));

    float ndl_key  = max(dot(N, L_key), 0.0);
    float ndl_fill = max(dot(N, L_fill), 0.0);
    float hemi     = 0.5 + 0.5 * N.z;

    // Half-Lambert wrap for softer resin shading
    float wrap_key = pow(ndl_key * 0.65 + 0.35, 1.5);

    vec3 H_key = normalize(L_key + V);
    float spec = pow(max(dot(N, H_key), 0.0), 42.0) * 0.28;

    float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.0);
    float rim = fresnel * (0.22 + 0.35 * max(dot(N, L_rim), 0.0));

    vec3 ambient = mix(vec3(0.11, 0.13, 0.17), vec3(0.24, 0.27, 0.33), hemi);
    vec3 col = albedo * (ambient + 0.72 * wrap_key + 0.24 * ndl_fill)
             + vec3(0.85, 0.92, 1.0) * spec
             + vec3(0.55, 0.78, 0.95) * rim;
    return col;
}

vec3 overhang_heatmap(vec3 world_N, vec3 world_pos, vec3 base_col) {
    // Downward component: +1.0 = straight down (0 deg from horizontal), 0.0 = vertical (90 deg)
    float down = dot(world_N, vec3(0.0, 0.0, -1.0));
    if (world_pos.z < 0.15) {
        return base_col;
    }
    if (u_use_overhang_mask != 0 && v_overhang_mask > 0.5) {
        return vec3(0.937, 0.267, 0.267); // #EF4444
    }
    if (down <= 0.02) {
        return base_col;
    }
    // angle between normal and -Z: 0 deg = flat bottom overhang, 90 deg = vertical wall
    float angle_from_down = degrees(acos(clamp(down, 0.0, 1.0)));

    float thresh = max(5.0, u_overhang_angle);
    // Smooth green -> yellow -> red gradient as surface tilts past threshold toward downward
    float t_warn = clamp(1.0 - (angle_from_down / (thresh + 20.0)), 0.0, 1.0);
    float t_red  = clamp(1.0 - (angle_from_down / max(1.0, thresh)), 0.0, 1.0);

    vec3 c_green  = vec3(0.180, 0.800, 0.443); // #2ECC71
    vec3 c_yellow = vec3(0.961, 0.620, 0.043); // #F59E0B
    vec3 c_red    = vec3(0.937, 0.267, 0.267); // #EF4444

    vec3 heat = mix(c_green, c_yellow, smoothstep(0.0, 0.65, t_warn));
    heat = mix(heat, c_red, smoothstep(0.05, 0.85, t_red));
    float blend = smoothstep(0.0, 0.35, t_warn);
    return mix(base_col, heat, blend * 0.92);
}

void main() {
    if (u_clip_enabled != 0 && v_world_pos.z > u_clip_z) {
        discard;
    }

    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 geom_N = normalize(v_world_normal);
    bool is_front = gl_FrontFacing;
    vec3 N = is_front ? geom_N : -geom_N;

    if (u_is_wire_pass != 0) {
        vec3 wcol = (u_selected != 0) ? vec3(0.133, 0.784, 0.910) : vec3(0.55, 0.70, 0.86);
        if (u_colliding != 0) wcol = vec3(0.937, 0.267, 0.267);
        frag_color = vec4(wcol, clamp(u_opacity * 0.9, 0.25, 1.0));
        return;
    }

    vec3 albedo = u_base_color.rgb;
    if (u_selected != 0) {
        albedo = mix(albedo, vec3(0.133, 0.784, 0.910), 0.58); // #22C8E8 cyan selection tint
    }
    if (u_colliding != 0) {
        albedo = mix(albedo, vec3(0.937, 0.267, 0.267), 0.72); // #EF4444 collision danger tint
    }

    // Mode 1: X-Ray (Fresnel translucent)
    if (u_view_mode == 1) {
        float ndv = abs(dot(N, V));
        float edge = pow(1.0 - ndv, 2.0);
        vec3 xray_col = mix(albedo * 0.45, vec3(0.20, 0.85, 0.98), edge);
        if (u_colliding != 0) {
            xray_col = mix(xray_col, vec3(0.96, 0.30, 0.30), 0.65);
        }
        float a = clamp((0.12 + 0.68 * edge) * u_opacity, 0.06, 0.88);
        frag_color = vec4(xray_col, a);
        return;
    }

    // Mode 2: Cavity (highlight internal walls in violet #A855F7)
    if (u_view_mode == 2) {
        if (!is_front) {
            vec3 cav_col = studio_shade(N, V, vec3(0.659, 0.333, 0.969)); // #A855F7
            frag_color = vec4(cav_col * 1.15, clamp(0.85 * u_opacity, 0.2, 0.95));
            return;
        }
        float edge = pow(1.0 - abs(dot(N, V)), 2.2);
        vec3 outer = studio_shade(N, V, albedo * 0.6);
        frag_color = vec4(outer, clamp((0.16 + 0.45 * edge) * u_opacity, 0.08, 0.65));
        return;
    }

    // Bright clipped interior tint when viewing backfaces under Z-clip
    if (!is_front) {
        vec3 interior_base = (u_clip_enabled != 0)
            ? vec3(0.18, 0.82, 0.92)   // bright cyan cut interior
            : vec3(0.28, 0.34, 0.44);
        vec3 col = studio_shade(N, V, interior_base) * (u_clip_enabled != 0 ? 1.15 : 0.85);
        frag_color = vec4(col, u_opacity);
        return;
    }

    // Mode 4: Overhang heatmap (or explicit overhang overlay mask in SOLID mode)
    if (u_view_mode == 4) {
        albedo = overhang_heatmap(geom_N, v_world_pos, albedo);
    } else if (u_use_overhang_mask != 0 && v_overhang_mask > 0.5) {
        albedo = mix(albedo, vec3(0.937, 0.267, 0.267), 0.82);
    }

    vec3 shaded = studio_shade(N, V, albedo);

    // Subtle selection rim glow
    if (u_selected != 0) {
        float sel_rim = pow(1.0 - max(dot(N, V), 0.0), 2.5);
        shaded += vec3(0.133, 0.784, 0.910) * sel_rim * 0.45;
    }

    // Subtle highlight band right along the Z-clip cut edge
    if (u_clip_enabled != 0) {
        float dz = u_clip_z - v_world_pos.z;
        if (dz >= 0.0 && dz < 0.6) {
            float cut_glow = 1.0 - (dz / 0.6);
            shaded = mix(shaded, vec3(0.25, 0.92, 1.0), cut_glow * 0.65);
        }
    }

    frag_color = vec4(shaded, u_opacity);
}
"""


# ---------------------------------------------------------------------------
# 3. Build Plate & Procedural Anti-Aliased Grid Shader
# ---------------------------------------------------------------------------

BED_VERT = """#version 330 core
layout(location = 0) in vec3 a_pos;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec2 v_bed_xy;

void main() {
    v_bed_xy = a_pos.xy;
    gl_Position = u_proj * u_view * vec4(a_pos, 1.0);
}
"""

BED_FRAG = """#version 330 core
in vec2 v_bed_xy;
out vec4 frag_color;

uniform vec2 u_bed_size;     // (size_x, size_y) in mm
uniform float u_grid_step;   // minor grid step (default 10.0 mm)
uniform float u_major_step;  // major grid step (default 50.0 mm)
uniform float u_alpha;       // auto-fades when camera is under bed

float grid_line(vec2 coord, float step_mm, float width_px) {
    vec2 scaled = coord / max(0.5, step_mm);
    vec2 grid = abs(fract(scaled - 0.5) - 0.5) / max(fwidth(scaled), vec2(1e-5));
    float line = min(grid.x, grid.y);
    return 1.0 - clamp(line / width_px, 0.0, 1.0);
}

void main() {
    vec3 bed_col   = vec3(0.137, 0.157, 0.204); // #232834
    vec3 minor_col = vec3(0.196, 0.224, 0.286); // #323949
    vec3 major_col = vec3(0.265, 0.305, 0.390);
    vec3 border_c  = vec3(0.000, 0.706, 0.847); // #00B4D8 accent border

    float g_minor = grid_line(v_bed_xy, u_grid_step, 1.15);
    float g_major = grid_line(v_bed_xy, u_major_step, 1.45);

    vec3 col = mix(bed_col, minor_col, g_minor * 0.78);
    col = mix(col, major_col, g_major * 0.90);

    // Subtle X (red) and Y (green) center axes through (0, 0)
    vec2 fw = max(fwidth(v_bed_xy), vec2(1e-4));
    float axis_x = 1.0 - clamp(abs(v_bed_xy.y) / (fw.y * 1.5), 0.0, 1.0);
    float axis_y = 1.0 - clamp(abs(v_bed_xy.x) / (fw.x * 1.5), 0.0, 1.0);
    col = mix(col, vec3(0.75, 0.28, 0.28), axis_x * 0.55);
    col = mix(col, vec3(0.24, 0.70, 0.42), axis_y * 0.55);

    // Crisp outer build-plate border
    vec2 half_sz = u_bed_size * 0.5;
    vec2 dist_edge = half_sz - abs(v_bed_xy);
    float edge_x = 1.0 - clamp(dist_edge.x / (fw.x * 2.0), 0.0, 1.0);
    float edge_y = 1.0 - clamp(dist_edge.y / (fw.y * 2.0), 0.0, 1.0);
    float edge = max(edge_x, edge_y);
    col = mix(col, border_c, edge * 0.85);

    frag_color = vec4(col, clamp(u_alpha * 0.92, 0.0, 1.0));
}
"""


# ---------------------------------------------------------------------------
# 4. Unlit / Overlay Shader (Gizmos, Wire Box, Markers, Ghost, Rings, Supports)
# ---------------------------------------------------------------------------

UNLIT_VERT = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_color;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_point_size;

out vec4 v_color;
out vec3 v_world_pos;

void main() {
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_color = a_color;
    gl_Position = u_proj * u_view * wp;
    gl_PointSize = u_point_size;
}
"""

UNLIT_FRAG = """#version 330 core
in vec4 v_color;
in vec3 v_world_pos;
out vec4 frag_color;

uniform vec4 u_tint;
uniform int u_use_vertex_color;
uniform int u_point_circle;    // 1 -> smooth anti-aliased circle sprite for GL_POINTS
uniform int u_clip_enabled;
uniform float u_clip_z;

void main() {
    if (u_clip_enabled != 0 && v_world_pos.z > u_clip_z) {
        discard;
    }

    vec4 col = (u_use_vertex_color != 0) ? (v_color * u_tint) : u_tint;

    if (u_point_circle != 0) {
        vec2 c = gl_PointCoord * 2.0 - 1.0;
        float r2 = dot(c, c);
        if (r2 > 1.0) discard;
        // White inner core ring for crisp marker visibility
        float ring = smoothstep(0.65, 0.82, r2);
        col.rgb = mix(col.rgb, vec3(1.0), ring * 0.45);
        col.a *= (1.0 - smoothstep(0.82, 1.0, r2));
    }

    frag_color = col;
}
"""


# ---------------------------------------------------------------------------
# 5. Slice Mask Overlay Quad Shader
# ---------------------------------------------------------------------------

SLICE_VERT = """#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec2 a_uv;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec2 v_uv;

void main() {
    v_uv = a_uv;
    gl_Position = u_proj * u_view * vec4(a_pos, 1.0);
}
"""

SLICE_FRAG = """#version 330 core
in vec2 v_uv;
out vec4 frag_color;

uniform sampler2D u_mask_tex;
uniform vec3 u_lit_color;
uniform float u_opacity;

void main() {
    float val = texture(u_mask_tex, v_uv).r;
    if (val < 0.015) {
        discard;
    }
    // Bright cyan-white slice cross-section proportional to AA greyscale value
    vec3 col = mix(u_lit_color, vec3(0.95, 0.99, 1.0), smoothstep(0.45, 0.98, val));
    frag_color = vec4(col, clamp(val * u_opacity, 0.0, 0.95));
}
"""


# ---------------------------------------------------------------------------
# Shader Program Wrapper
# ---------------------------------------------------------------------------


class ShaderCompileError(RuntimeError):
    """Raised when GLSL compilation or program linking fails."""


def _compile_stage(source: str, stage: int, label: str) -> int:
    if gl is None:
        raise ShaderCompileError("PyOpenGL is not available")
    shader = gl.glCreateShader(stage)
    gl.glShaderSource(shader, source)
    gl.glCompileShader(shader)
    ok = gl.glGetShaderiv(shader, gl.GL_COMPILE_STATUS)
    if not ok:
        log = gl.glGetShaderInfoLog(shader)
        if isinstance(log, bytes):
            log = log.decode("utf-8", errors="replace")
        gl.glDeleteShader(shader)
        raise ShaderCompileError(f"Shader compile error ({label}): {log}")
    return int(shader)


class ShaderProgram:
    """Thin, zero-leak OpenGL 3.3 shader program wrapper with uniform caching."""

    def __init__(self, name: str, vert_src: str, frag_src: str) -> None:
        self.name = name
        self.program_id: int = 0
        self._uniforms: dict[str, int] = {}

        if gl is None:
            raise ShaderCompileError("PyOpenGL is not available")

        vs = _compile_stage(vert_src, gl.GL_VERTEX_SHADER, f"{name}.vert")
        fs = 0
        try:
            fs = _compile_stage(frag_src, gl.GL_FRAGMENT_SHADER, f"{name}.frag")
            prog = gl.glCreateProgram()
            gl.glAttachShader(prog, vs)
            gl.glAttachShader(prog, fs)
            gl.glLinkProgram(prog)
            ok = gl.glGetProgramiv(prog, gl.GL_LINK_STATUS)
            if not ok:
                log = gl.glGetProgramInfoLog(prog)
                if isinstance(log, bytes):
                    log = log.decode("utf-8", errors="replace")
                gl.glDeleteProgram(prog)
                raise ShaderCompileError(f"Program link error ({name}): {log}")
            self.program_id = int(prog)
        finally:
            gl.glDeleteShader(vs)
            if fs:
                gl.glDeleteShader(fs)

    def use(self) -> None:
        if gl is not None and self.program_id:
            gl.glUseProgram(self.program_id)

    def loc(self, uniform_name: str) -> int:
        if uniform_name in self._uniforms:
            return self._uniforms[uniform_name]
        if gl is None or not self.program_id:
            return -1
        location = int(gl.glGetUniformLocation(self.program_id, uniform_name))
        self._uniforms[uniform_name] = location
        return location

    def set_int(self, name: str, value: int) -> None:
        l = self.loc(name)
        if l >= 0:
            gl.glUniform1i(l, int(value))

    def set_float(self, name: str, value: float) -> None:
        l = self.loc(name)
        if l >= 0:
            gl.glUniform1f(l, float(value))

    def set_vec2(self, name: str, x: float, y: float) -> None:
        l = self.loc(name)
        if l >= 0:
            gl.glUniform2f(l, float(x), float(y))

    def set_vec3(self, name: str, x: float, y: float, z: float) -> None:
        l = self.loc(name)
        if l >= 0:
            gl.glUniform3f(l, float(x), float(y), float(z))

    def set_vec4(self, name: str, x: float, y: float, z: float, w: float) -> None:
        l = self.loc(name)
        if l >= 0:
            gl.glUniform4f(l, float(x), float(y), float(z), float(w))

    def set_mat3(self, name: str, mat3: NDArray[np.float32]) -> None:
        l = self.loc(name)
        if l >= 0:
            arr = np.ascontiguousarray(mat3, dtype=np.float32)
            gl.glUniformMatrix3fv(l, 1, gl.GL_TRUE, arr)

    def set_mat4(self, name: str, mat4: NDArray[np.float32]) -> None:
        l = self.loc(name)
        if l >= 0:
            arr = np.ascontiguousarray(mat4, dtype=np.float32)
            gl.glUniformMatrix4fv(l, 1, gl.GL_TRUE, arr)

    def dispose(self) -> None:
        if gl is not None and self.program_id:
            try:
                gl.glDeleteProgram(self.program_id)
            except Exception:
                pass
            self.program_id = 0
        self._uniforms.clear()


class ShaderLibrary:
    """Owns all compiled OpenGL 3.3 Core programs for the viewport."""

    def __init__(self) -> None:
        self.bg: ShaderProgram | None = None
        self.mesh: ShaderProgram | None = None
        self.bed: ShaderProgram | None = None
        self.unlit: ShaderProgram | None = None
        self.slice: ShaderProgram | None = None
        self.compiled: bool = False

    def compile_all(self) -> None:
        self.dispose()
        self.bg = ShaderProgram("bg", BG_VERT, BG_FRAG)
        self.mesh = ShaderProgram("mesh", MESH_VERT, MESH_FRAG)
        self.bed = ShaderProgram("bed", BED_VERT, BED_FRAG)
        self.unlit = ShaderProgram("unlit", UNLIT_VERT, UNLIT_FRAG)
        self.slice = ShaderProgram("slice", SLICE_VERT, SLICE_FRAG)
        self.compiled = True

    def dispose(self) -> None:
        for attr in ("bg", "mesh", "bed", "unlit", "slice"):
            prog: Any = getattr(self, attr)
            if prog is not None:
                prog.dispose()
                setattr(self, attr, None)
        self.compiled = False
