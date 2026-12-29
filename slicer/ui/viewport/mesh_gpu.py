"""GPU VBO/VAO mesh cache with automatic eviction and vectorized CPU ray picking.

Key design guarantees:
- Each unique source mesh (keyed by `mesh_sha256`) is uploaded to the GPU ONCE.
- Move / Rotate / Scale NEVER rebuild or re-upload VBOs — only the 4x4 `u_model` uniform changes.
- Unused VAO/VBO/EBO handles are automatically evicted and freed on the GL thread (zero VRAM leaks).
- Ray-triangle picking runs via chunked AABB + NumPy vectorized Möller–Trumbore on CPU so it works
  identically on Intel UHD hardware GL, software GL, and headless offscreen tests.
"""
from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from slicer.engine.support_builder import build_raft_mesh
from slicer.model.contracts import (
    CancelFlag,
    RaftConfig,
    SupportGraph,
    SupportNodeKind,
)
from .interface import PickKind

try:
    from OpenGL import GL as gl  # type: ignore[import-untyped]
except Exception:  # pragma: no cover
    gl = None  # type: ignore[assignment]

_EPS = 1e-8
_CHUNK_TRIS = 512
_FLAT_FACE_LIMIT = 4096


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass
class MeshHit:
    """Result of ray-casting a single mesh instance."""

    distance: float
    pos_world: NDArray[np.float64]
    normal_world: NDArray[np.float64]
    face_index: int


@dataclass
class _OverhangOverride:
    mesh_key: str
    mask_values: NDArray[np.float32]  # length == entry.vertex_count
    vao: int = 0
    vbo: int = 0
    dirty: bool = True


@dataclass
class MeshGPUData:
    """CPU picking structures + lazy-uploaded OpenGL 3.3 Core buffers for one unique mesh."""

    key: str
    verts: NDArray[np.float32]          # (V, 3) source vertices
    faces: NDArray[np.int32]            # (F, 3) triangle indices
    face_normals: NDArray[np.float32]   # (F, 3) unit face normals
    bounds_min: NDArray[np.float64]     # (3,)
    bounds_max: NDArray[np.float64]     # (3,)
    chunk_min: NDArray[np.float32]      # (C, 3)
    chunk_max: NDArray[np.float32]      # (C, 3)

    # Interleaved [px, py, pz, nx, ny, nz, overhang_val] float32 buffer
    interleaved: NDArray[np.float32]
    indices: NDArray[np.uint32] | None
    indexed: bool
    vertex_count: int
    draw_count: int

    # OpenGL object handles (0 until uploaded on active GL context)
    vao: int = 0
    vbo: int = 0
    ebo: int = 0
    uploaded: bool = False


# ---------------------------------------------------------------------------
# Geometry Preparation Helpers
# ---------------------------------------------------------------------------


def _extract_verts_faces(mesh_obj: Any) -> tuple[NDArray[np.float32], NDArray[np.int32]]:
    """Accept `trimesh.Trimesh` or `(verts, faces)` tuple."""
    if isinstance(mesh_obj, tuple) and len(mesh_obj) == 2:
        v = np.ascontiguousarray(mesh_obj[0], dtype=np.float32)
        f = np.ascontiguousarray(mesh_obj[1], dtype=np.int32)
        return v.reshape(-1, 3), f.reshape(-1, 3)

    verts = np.ascontiguousarray(getattr(mesh_obj, "vertices", np.zeros((0, 3))), dtype=np.float32)
    faces = np.ascontiguousarray(getattr(mesh_obj, "faces", np.zeros((0, 3))), dtype=np.int32)
    return verts.reshape(-1, 3), faces.reshape(-1, 3)


def _compute_face_normals(verts: NDArray[np.float32], faces: NDArray[np.int32]) -> NDArray[np.float32]:
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float32)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (cross / norms).astype(np.float32)


def _compute_vertex_normals(
    verts: NDArray[np.float32],
    faces: NDArray[np.int32],
    face_normals: NDArray[np.float32],
) -> NDArray[np.float32]:
    vnorm = np.zeros_like(verts, dtype=np.float32)
    if len(faces) == 0:
        return vnorm
    # Area-weighted accumulation via unnormalized cross products
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    w_normals = np.cross(v1 - v0, v2 - v0).astype(np.float32)
    np.add.at(vnorm, faces[:, 0], w_normals)
    np.add.at(vnorm, faces[:, 1], w_normals)
    np.add.at(vnorm, faces[:, 2], w_normals)
    lens = np.linalg.norm(vnorm, axis=1, keepdims=True)
    bad = lens[:, 0] < 1e-12
    lens = np.where(lens > 1e-12, lens, 1.0)
    vnorm = vnorm / lens
    if np.any(bad):
        vnorm[bad] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    return vnorm


def _build_chunk_aabbs(
    verts: NDArray[np.float32],
    faces: NDArray[np.int32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    nf = len(faces)
    if nf == 0:
        z = np.zeros((0, 3), dtype=np.float32)
        return z, z
    n_chunks = (nf + _CHUNK_TRIS - 1) // _CHUNK_TRIS
    cmin = np.empty((n_chunks, 3), dtype=np.float32)
    cmax = np.empty((n_chunks, 3), dtype=np.float32)
    for ci in range(n_chunks):
        s = ci * _CHUNK_TRIS
        e = min(nf, s + _CHUNK_TRIS)
        pts = verts[faces[s:e].ravel()]
        cmin[ci] = pts.min(axis=0)
        cmax[ci] = pts.max(axis=0)
    return cmin, cmax


def _build_mesh_gpu_data(key: str, mesh_obj: Any) -> MeshGPUData:
    verts, faces = _extract_verts_faces(mesh_obj)
    nf = len(faces)
    nv = len(verts)

    if nv > 0:
        bmin = verts.min(axis=0).astype(np.float64)
        bmax = verts.max(axis=0).astype(np.float64)
    else:
        bmin = np.zeros(3, dtype=np.float64)
        bmax = np.zeros(3, dtype=np.float64)

    face_normals = _compute_face_normals(verts, faces)
    cmin, cmax = _build_chunk_aabbs(verts, faces)

    if nf == 0 or nv == 0:
        inter = np.zeros((0, 7), dtype=np.float32)
        return MeshGPUData(
            key=key,
            verts=verts,
            faces=faces,
            face_normals=face_normals,
            bounds_min=bmin,
            bounds_max=bmax,
            chunk_min=cmin,
            chunk_max=cmax,
            interleaved=inter,
            indices=None,
            indexed=False,
            vertex_count=0,
            draw_count=0,
        )

    if nf <= _FLAT_FACE_LIMIT:
        # Flat-expanded vertices: crisp CAD edges and exact 1:1 per-face overhang masks
        tri_verts = verts[faces].reshape(-1, 3)
        tri_norms = np.repeat(face_normals, 3, axis=0)
        # Default per-vertex overhang angle metric (0.0 = neutral until override)
        ovh = np.zeros((len(tri_verts), 1), dtype=np.float32)
        inter = np.ascontiguousarray(np.hstack((tri_verts, tri_norms, ovh)), dtype=np.float32)
        return MeshGPUData(
            key=key,
            verts=verts,
            faces=faces,
            face_normals=face_normals,
            bounds_min=bmin,
            bounds_max=bmax,
            chunk_min=cmin,
            chunk_max=cmax,
            interleaved=inter,
            indices=None,
            indexed=False,
            vertex_count=len(tri_verts),
            draw_count=len(tri_verts),
        )

    # Large meshes (> 4096 faces): compact indexed smooth VBO for low RAM/VRAM footprint
    vnorms = _compute_vertex_normals(verts, faces, face_normals)
    ovh = np.zeros((nv, 1), dtype=np.float32)
    inter = np.ascontiguousarray(np.hstack((verts, vnorms, ovh)), dtype=np.float32)
    idx = np.ascontiguousarray(faces.ravel(), dtype=np.uint32)
    return MeshGPUData(
        key=key,
        verts=verts,
        faces=faces,
        face_normals=face_normals,
        bounds_min=bmin,
        bounds_max=bmax,
        chunk_min=cmin,
        chunk_max=cmax,
        interleaved=inter,
        indices=idx,
        indexed=True,
        vertex_count=nv,
        draw_count=len(idx),
    )


# ---------------------------------------------------------------------------
# MeshGPUCache
# ---------------------------------------------------------------------------


class MeshGPUCache:
    """Caches OpenGL VAOs/VBOs keyed by `mesh_sha256` with automatic VRAM eviction."""

    def __init__(self) -> None:
        self._entries: dict[str, MeshGPUData] = {}
        self._overhang_overrides: dict[str, _OverhangOverride] = {}
        self._pending_vaos: list[int] = []
        self._pending_vbos: list[int] = []

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: str) -> bool:
        return key in self._entries

    def get(self, key: str) -> MeshGPUData | None:
        return self._entries.get(key)

    def get_or_register(self, key: str, mesh_obj: Any) -> MeshGPUData:
        """Return cached GPU/CPU mesh entry, preparing CPU data once if unseen."""
        existing = self._entries.get(key)
        if existing is not None:
            return existing
        entry = _build_mesh_gpu_data(key, mesh_obj)
        self._entries[key] = entry
        return entry

    def adopt(self, entry: MeshGPUData) -> None:
        """Take CPU data prepared elsewhere (e.g. a loader thread) for its `key`."""
        self._entries.setdefault(entry.key, entry)

    def set_overhang_override(
        self,
        node_id: str,
        mesh_key: str,
        face_mask: NDArray[np.bool_] | None,
    ) -> None:
        """Attach or clear a per-node boolean face overhang mask without rebuilding geometry."""
        old = self._overhang_overrides.pop(node_id, None)
        if old is not None:
            if old.vao:
                self._pending_vaos.append(old.vao)
            if old.vbo:
                self._pending_vbos.append(old.vbo)

        if face_mask is None:
            return

        entry = self._entries.get(mesh_key)
        if entry is None or entry.vertex_count == 0:
            return

        mask_arr = np.asarray(face_mask, dtype=np.bool_).ravel()
        nf = len(entry.faces)
        if len(mask_arr) != nf:
            # Safely clamp/pad if mismatch
            tmp = np.zeros(nf, dtype=np.bool_)
            n = min(nf, len(mask_arr))
            tmp[:n] = mask_arr[:n]
            mask_arr = tmp

        if not entry.indexed:
            vals = np.repeat(mask_arr.astype(np.float32), 3)
        else:
            vals = np.zeros(entry.vertex_count, dtype=np.float32)
            flagged = entry.faces[mask_arr]
            if len(flagged) > 0:
                vals[flagged.ravel()] = 1.0

        self._overhang_overrides[node_id] = _OverhangOverride(
            mesh_key=mesh_key,
            mask_values=np.ascontiguousarray(vals, dtype=np.float32),
            dirty=True,
        )

    def has_overhang_override(self, node_id: str) -> bool:
        return node_id in self._overhang_overrides

    def evict_unused(
        self,
        active_mesh_keys: set[str],
        active_node_ids: set[str] | None = None,
    ) -> int:
        """Evict entries not in `active_mesh_keys` and queue their GL handles for deletion."""
        stale_keys = [k for k in self._entries if k not in active_mesh_keys]
        for k in stale_keys:
            entry = self._entries.pop(k)
            if entry.vao:
                self._pending_vaos.append(entry.vao)
            if entry.vbo:
                self._pending_vbos.append(entry.vbo)
            if entry.ebo:
                self._pending_vbos.append(entry.ebo)

        if active_node_ids is not None:
            stale_nodes = [nid for nid in self._overhang_overrides if nid not in active_node_ids]
            for nid in stale_nodes:
                ov = self._overhang_overrides.pop(nid)
                if ov.vao:
                    self._pending_vaos.append(ov.vao)
                if ov.vbo:
                    self._pending_vbos.append(ov.vbo)

        return len(stale_keys)

    def flush_pending_deletes(self) -> None:
        """Delete queued OpenGL VAO/VBO handles (must be called with current GL context)."""
        if gl is None:
            self._pending_vaos.clear()
            self._pending_vbos.clear()
            return
        if self._pending_vaos:
            arr = np.array(self._pending_vaos, dtype=np.uint32)
            try:
                gl.glDeleteVertexArrays(len(arr), arr)
            except Exception:
                pass
            self._pending_vaos.clear()
        if self._pending_vbos:
            arr = np.array(self._pending_vbos, dtype=np.uint32)
            try:
                gl.glDeleteBuffers(len(arr), arr)
            except Exception:
                pass
            self._pending_vbos.clear()

    def ensure_uploaded(self, entry: MeshGPUData) -> bool:
        """Upload `entry` to GPU VAO/VBO/EBO on demand (requires current GL context)."""
        if entry.draw_count == 0 or gl is None:
            return False
        if entry.uploaded and entry.vao:
            return True

        stride = 7 * 4  # 7 float32s = 28 bytes
        vao = int(gl.glGenVertexArrays(1))
        vbo = int(gl.glGenBuffers(1))
        ebo = 0

        gl.glBindVertexArray(vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, entry.interleaved.nbytes, entry.interleaved, gl.GL_STATIC_DRAW)

        # layout(location = 0): vec3 a_pos
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(0))
        # layout(location = 1): vec3 a_normal
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(12))
        # layout(location = 2): float a_overhang_mask
        gl.glEnableVertexAttribArray(2)
        gl.glVertexAttribPointer(2, 1, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(24))

        if entry.indexed and entry.indices is not None:
            ebo = int(gl.glGenBuffers(1))
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, ebo)
            gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, entry.indices.nbytes, entry.indices, gl.GL_STATIC_DRAW)

        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)

        entry.vao = vao
        entry.vbo = vbo
        entry.ebo = ebo
        entry.uploaded = True
        return True

    def bind_for_draw(self, entry: MeshGPUData, node_id: str | None = None) -> bool:
        """Bind the right VAO (base or overhang-overridden) and draw the mesh."""
        if not self.ensure_uploaded(entry):
            return False

        vao_to_bind = entry.vao
        if node_id is not None and node_id in self._overhang_overrides:
            ov = self._overhang_overrides[node_id]
            if ov.mesh_key == entry.key:
                if ov.dirty or not ov.vao:
                    self._upload_overhang_override(entry, ov)
                if ov.vao:
                    vao_to_bind = ov.vao

        gl.glBindVertexArray(vao_to_bind)
        if entry.indexed:
            gl.glDrawElements(gl.GL_TRIANGLES, entry.draw_count, gl.GL_UNSIGNED_INT, ctypes.c_void_p(0))
        else:
            gl.glDrawArrays(gl.GL_TRIANGLES, 0, entry.draw_count)
        gl.glBindVertexArray(0)
        return True

    def _upload_overhang_override(self, entry: MeshGPUData, ov: _OverhangOverride) -> None:
        if gl is None or not entry.vbo:
            return
        stride = 7 * 4
        if not ov.vao:
            ov.vao = int(gl.glGenVertexArrays(1))
        if not ov.vbo:
            ov.vbo = int(gl.glGenBuffers(1))

        gl.glBindVertexArray(ov.vao)
        # Reuse shared geometry VBO for positions & normals
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, entry.vbo)
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, stride, ctypes.c_void_p(12))

        # Bind dedicated 1-float overhang mask buffer to location 2
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, ov.vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, ov.mask_values.nbytes, ov.mask_values, gl.GL_STATIC_DRAW)
        gl.glEnableVertexAttribArray(2)
        gl.glVertexAttribPointer(2, 1, gl.GL_FLOAT, gl.GL_FALSE, 4, ctypes.c_void_p(0))

        if entry.indexed and entry.ebo:
            gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, entry.ebo)

        gl.glBindVertexArray(0)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, 0)
        ov.dirty = False

    def dispose_all(self) -> None:
        """Immediately free all cached GL buffers (call while GL context is current)."""
        for entry in self._entries.values():
            if entry.vao:
                self._pending_vaos.append(entry.vao)
            if entry.vbo:
                self._pending_vbos.append(entry.vbo)
            if entry.ebo:
                self._pending_vbos.append(entry.ebo)
        for ov in self._overhang_overrides.values():
            if ov.vao:
                self._pending_vaos.append(ov.vao)
            if ov.vbo:
                self._pending_vbos.append(ov.vbo)
        self._entries.clear()
        self._overhang_overrides.clear()
        self.flush_pending_deletes()


# ---------------------------------------------------------------------------
# Vectorized CPU Ray-AABB & Möller–Trumbore Surface Picking
# ---------------------------------------------------------------------------


def ray_aabb_intersect(
    origin: NDArray[np.float64],
    direction: NDArray[np.float64],
    bmin: NDArray[np.float64],
    bmax: NDArray[np.float64],
) -> tuple[bool, float, float]:
    """Slab method ray-AABB intersection test."""
    parallel = np.abs(direction) <= 1e-12
    if np.any(parallel & ((origin < bmin) | (origin > bmax))):
        return (False, 0.0, 0.0)
    safe_d = np.where(parallel, 1.0, direction)
    inv_d = np.where(parallel, 0.0, 1.0 / safe_d)
    t0 = (bmin - origin) * inv_d
    t1 = (bmax - origin) * inv_d
    t_small = np.where(parallel, -np.inf, np.minimum(t0, t1))
    t_large = np.where(parallel, np.inf, np.maximum(t0, t1))
    tmin = float(np.max(t_small))
    tmax = float(np.min(t_large))
    if tmax < max(tmin, 0.0):
        return (False, tmin, tmax)
    return (True, tmin, tmax)


def raycast_mesh(
    entry: MeshGPUData,
    model_matrix: NDArray[np.float32],
    ray_origin: NDArray[np.float64],
    ray_dir: NDArray[np.float64],
    clip_z: float | None = None,
) -> MeshHit | None:
    """Fast chunked AABB + vectorized Möller–Trumbore raycast against a transformed mesh."""
    if len(entry.faces) == 0:
        return None

    m = np.asarray(model_matrix, dtype=np.float64)
    try:
        m_inv = np.linalg.inv(m)
    except np.linalg.LinAlgError:
        return None

    o_world = np.asarray(ray_origin, dtype=np.float64).reshape(3)
    d_world = np.asarray(ray_dir, dtype=np.float64).reshape(3)
    d_norm = float(np.linalg.norm(d_world))
    if d_norm < _EPS:
        return None
    d_world = d_world / d_norm

    o_local = (m_inv @ np.array([o_world[0], o_world[1], o_world[2], 1.0]))[:3]
    d_local = m_inv[:3, :3] @ d_world

    # 1. Whole-mesh AABB reject
    hit_box, _, _ = ray_aabb_intersect(o_local, d_local, entry.bounds_min, entry.bounds_max)
    if not hit_box:
        return None

    # 2. Chunk AABB cull (prunes ~95%+ of triangles on large meshes)
    nf = len(entry.faces)
    if len(entry.chunk_min) > 1:
        parallel = np.abs(d_local) <= 1e-12
        safe_d = np.where(parallel, 1.0, d_local)
        inv_d = np.where(parallel, 0.0, 1.0 / safe_d)
        cmin = entry.chunk_min.astype(np.float64)
        cmax = entry.chunk_max.astype(np.float64)
        t0 = (cmin - o_local) * inv_d
        t1 = (cmax - o_local) * inv_d
        t_small = np.where(parallel, -np.inf, np.minimum(t0, t1))
        t_large = np.where(parallel, np.inf, np.maximum(t0, t1))
        out_par = np.any(parallel & ((o_local < cmin) | (o_local > cmax)), axis=1)
        tmin = np.max(t_small, axis=1)
        tmax = np.min(t_large, axis=1)
        hit_chunks = np.flatnonzero((~out_par) & (tmax >= np.maximum(tmin, 0.0)))
        if len(hit_chunks) == 0:
            return None
        cand_ranges = [np.arange(ci * _CHUNK_TRIS, min(nf, (ci + 1) * _CHUNK_TRIS), dtype=np.int32) for ci in hit_chunks]
        cand_idx = np.concatenate(cand_ranges)
    else:
        cand_idx = np.arange(nf, dtype=np.int32)

    # 3. Vectorized Möller–Trumbore on candidate triangles
    f_cand = entry.faces[cand_idx]
    v0 = entry.verts[f_cand[:, 0]].astype(np.float64)
    v1 = entry.verts[f_cand[:, 1]].astype(np.float64)
    v2 = entry.verts[f_cand[:, 2]].astype(np.float64)

    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(d_local, e2)
    a = np.einsum("ij,ij->i", e1, h)
    valid = np.abs(a) > 1e-10
    if not np.any(valid):
        return None

    idx_v = np.flatnonzero(valid)
    inv_a = 1.0 / a[idx_v]
    s = o_local - v0[idx_v]
    u = inv_a * np.einsum("ij,ij->i", s, h[idx_v])
    m_u = (u >= -1e-6) & (u <= 1.0 + 1e-6)
    if not np.any(m_u):
        return None

    idx_v = idx_v[m_u]
    inv_a = inv_a[m_u]
    s = s[m_u]
    u = u[m_u]

    q = np.cross(s, e1[idx_v])
    v = inv_a * np.einsum("ij,j->i", q, d_local)
    m_v = (v >= -1e-6) & ((u + v) <= 1.0 + 1e-6)
    if not np.any(m_v):
        return None

    idx_v = idx_v[m_v]
    inv_a = inv_a[m_v]
    q = q[m_v]
    t = inv_a * np.einsum("ij,ij->i", e2[idx_v], q)
    m_t = t > 1e-6
    if not np.any(m_t):
        return None

    idx_v = idx_v[m_t]
    t = t[m_t]

    # Transform hit points to world space and apply optional Z-clip filter
    p_local = o_local[None, :] + t[:, None] * d_local[None, :]
    p_world = (p_local @ m[:3, :3].T) + m[:3, 3]

    if clip_z is not None:
        keep = p_world[:, 2] <= float(clip_z) + 1e-4
        if not np.any(keep):
            return None
        idx_v = idx_v[keep]
        p_world = p_world[keep]

    # Measure exact world-space distance along ray
    dists = np.einsum("ij,j->i", p_world - o_world[None, :], d_world)
    pos_mask = dists > 1e-6
    if not np.any(pos_mask):
        return None

    idx_v = idx_v[pos_mask]
    p_world = p_world[pos_mask]
    dists = dists[pos_mask]

    best = int(np.argmin(dists))
    face_index = int(cand_idx[idx_v[best]])
    pos_hit = p_world[best]
    dist_hit = float(dists[best])

    # Transform outward face normal via transpose(inverse(M[:3,:3]))
    normal_mat = m_inv[:3, :3].T
    n_world = normal_mat @ entry.face_normals[face_index].astype(np.float64)
    n_len = float(np.linalg.norm(n_world))
    if n_len > _EPS:
        n_world = n_world / n_len
    else:
        n_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    return MeshHit(
        distance=dist_hit,
        pos_world=pos_hit,
        normal_world=n_world,
        face_index=face_index,
    )


# ---------------------------------------------------------------------------
# Support Graph Mesh Builder & Picker (Full + Contact-Tips-Only for Under-Bed)
# ---------------------------------------------------------------------------


def _frustum_batch(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    r0: NDArray[np.float64],
    r1: NDArray[np.float64],
    sides: int = 8,
) -> NDArray[np.float32]:
    """Боковые стенки сразу многих усечённых конусов: `(M * sides * 6, 6)` — координата и нормаль."""
    axis = p1 - p0
    length = np.linalg.norm(axis, axis=1)
    ok = length >= 1e-5
    p0, p1, r0, r1, axis, length = p0[ok], p1[ok], r0[ok], r1[ok], axis[ok], length[ok]
    m = len(p0)
    if m == 0:
        return np.zeros((0, 6), dtype=np.float32)
    z_dir = axis / length[:, None]
    ref = np.where((np.abs(z_dir[:, 0]) < 0.85)[:, None], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    x_dir = np.cross(z_dir, ref)
    x_dir /= np.maximum(1e-9, np.linalg.norm(x_dir, axis=1))[:, None]
    y_dir = np.cross(z_dir, x_dir)

    ang = np.linspace(0.0, 2.0 * math.pi, sides, endpoint=False)
    dirs = np.cos(ang)[None, :, None] * x_dir[:, None, :] + np.sin(ang)[None, :, None] * y_dir[:, None, :]
    ring0 = p0[:, None, :] + dirs * np.maximum(0.05, r0)[:, None, None]
    ring1 = p1[:, None, :] + dirs * np.maximum(0.05, r1)[:, None, None]
    nrm = dirs + (z_dir * ((r0 - r1) / length)[:, None])[:, None, :]
    nrm /= np.maximum(1e-9, np.linalg.norm(nrm, axis=2))[:, :, None]

    a, b, c, d = ring0, np.roll(ring0, -1, axis=1), np.roll(ring1, -1, axis=1), ring1
    n0, n1 = nrm, np.roll(nrm, -1, axis=1)
    v = np.stack((a, b, c, a, c, d), axis=2)
    n = np.stack((n0, n1, n1, n0, n1, n0), axis=2)
    return np.concatenate((v, n), axis=3).reshape(-1, 6).astype(np.float32)


def _octahedron_batch(centers: NDArray[np.float64], radii: NDArray[np.float64]) -> NDArray[np.float32]:
    """Восьмигранники-«узелки» сразу во многих точках: `(M * 24, 6)`."""
    if len(centers) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    pts = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64)
    tri = pts[[[4, 0, 2], [4, 2, 1], [4, 1, 3], [4, 3, 0], [5, 2, 0], [5, 1, 2], [5, 3, 1], [5, 0, 3]]]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    v = tri.reshape(-1, 3)[None, :, :] * np.maximum(0.15, radii)[:, None, None] + centers[:, None, :]
    n = np.broadcast_to(np.repeat(nrm, 3, axis=0)[None, :, :], v.shape)
    return np.concatenate((v, n), axis=2).reshape(-1, 6).astype(np.float32)


def build_support_buffers(
    graph: SupportGraph | None,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Build `(full_interleaved, tips_only_interleaved)` `[x,y,z,nx,ny,nz,0]` buffers for a SupportGraph."""
    if graph is None or graph.is_empty():
        empty = np.zeros((0, 7), dtype=np.float32)
        return empty, empty

    nmap = graph.node_map()
    struts = [
        (*nmap[e.a].pos, *nmap[e.b].pos, 0.5 * float(e.d_start), 0.5 * float(e.d_end))
        for e in graph.edges
        if e.a in nmap and e.b in nmap
    ]
    by_kind: dict[str, list[tuple[float, float, float]]] = {"tip": [], "joint": [], "foot": []}
    for node in graph.nodes:
        kind = str(node.kind.value if isinstance(node.kind, SupportNodeKind) else node.kind)
        if kind in by_kind:
            by_kind[kind].append(node.pos)
    # Flat foot pad cylinder
    struts += [(x, y, z, x, y, z + 0.8, 1.3, 0.9) for x, y, z in by_kind["foot"]]

    s = np.asarray(struts, dtype=np.float64).reshape(-1, 8)
    tips = np.asarray(by_kind["tip"], dtype=np.float64).reshape(-1, 3)
    joints = np.asarray(by_kind["joint"], dtype=np.float64).reshape(-1, 3)

    def _pack(*parts: NDArray[np.float32]) -> NDArray[np.float32]:
        out = np.zeros((sum(len(p) for p in parts), 7), dtype=np.float32)
        if len(out):
            out[:, :6] = np.concatenate(parts, axis=0)
        return out

    full = _pack(
        _frustum_batch(s[:, 0:3], s[:, 3:6], s[:, 6], s[:, 7]),
        _octahedron_batch(tips, np.full(len(tips), 0.45)),
        _octahedron_batch(joints, np.full(len(joints), 0.55)),
    )
    return full, _pack(_octahedron_batch(tips, np.full(len(tips), 0.55)))


def build_raft_buffer(
    feet: list[tuple[float, float]], raft: RaftConfig, foot_d: float, cancel_flag: CancelFlag | None = None
) -> NDArray[np.float32]:
    """Рафт таким, каким он пойдёт в печать: `[x,y,z,nx,ny,nz,0]`, по три вершины на треугольник."""
    mesh = build_raft_mesh(feet, raft, foot_d, cancel_flag=cancel_flag)
    verts, faces = _extract_verts_faces(mesh)  # None — рафта нет: вершин и треугольников ноль
    out = np.zeros((3 * len(faces), 7), dtype=np.float32)
    out[:, :3] = verts[faces.ravel()]
    out[:, 3:6] = np.repeat(_compute_face_normals(verts, faces), 3, axis=0)
    return out


@dataclass
class SupportPickData:
    """Узлы и связи опор массивами: луч мыши проверяется сразу со всеми."""

    node_ids: list[str]
    centers: NDArray[np.float64]
    normals: NDArray[np.float64]
    radii: NDArray[np.float64]
    is_tip: NDArray[np.bool_]
    edge_ids: list[str]
    starts: NDArray[np.float64]
    runs: NDArray[np.float64]  # от начала связи до её конца
    edge_radii: NDArray[np.float64]
    is_brace: NDArray[np.bool_]


def support_pick_data(graph: SupportGraph | None) -> SupportPickData:
    nodes = graph.nodes if graph is not None else []
    nmap = graph.node_map() if graph is not None else {}
    edges = [e for e in graph.edges if e.a in nmap and e.b in nmap] if graph is not None else []
    kinds = [str(getattr(n.kind, "value", n.kind)) for n in nodes]
    ends = np.array([(nmap[e.a].pos, nmap[e.b].pos) for e in edges], dtype=np.float64).reshape(-1, 2, 3)
    return SupportPickData(
        node_ids=[n.id for n in nodes],
        centers=np.array([n.pos for n in nodes], dtype=np.float64).reshape(-1, 3),
        normals=np.array([n.normal for n in nodes], dtype=np.float64).reshape(-1, 3),
        radii=np.array([1.2 if k == "foot" else 0.9 for k in kinds], dtype=np.float64),
        is_tip=np.array([k == "tip" for k in kinds], dtype=bool),
        edge_ids=[e.id or f"{e.a}->{e.b}" for e in edges],
        starts=ends[:, 0],
        runs=ends[:, 1] - ends[:, 0],
        edge_radii=np.array([max(0.65, 0.575 * (float(e.d_start) + float(e.d_end))) for e in edges], dtype=np.float64),
        is_brace=np.array([str(getattr(e.kind, "value", e.kind)) == "brace" for e in edges], dtype=bool),
    )


def pick_support_graph(
    data: SupportPickData,
    ray_origin: NDArray[np.float64],
    ray_dir: NDArray[np.float64],
    tips_only: bool = False,
) -> tuple[PickKind, str, float, NDArray[np.float64], NDArray[np.float64]] | None:
    """Ближайший к глазу узел (шар) или связь (стержень) опор на луче."""
    o = np.asarray(ray_origin, dtype=np.float64).reshape(3)
    d = np.asarray(ray_dir, dtype=np.float64).reshape(3)
    dn = float(np.linalg.norm(d))
    if dn < _EPS or not data.node_ids:
        return None
    d = d / dn

    best_dist = float("inf")
    best_res: tuple[PickKind, str, float, NDArray[np.float64], NDArray[np.float64]] | None = None

    oc = o - data.centers
    b = oc @ d
    disc = b * b - ((oc * oc).sum(axis=1) - data.radii**2)
    root = np.sqrt(np.maximum(disc, 0.0))
    t = np.where(-b - root > 1e-4, -b - root, -b + root)
    t[(disc < 0.0) | (t <= 1e-4) | (tips_only & ~data.is_tip)] = np.inf
    i = int(np.argmin(t))
    if np.isfinite(t[i]):
        best_dist = float(t[i])
        best_res = (PickKind.SUPPORT_NODE, data.node_ids[i], best_dist, o + d * best_dist, data.normals[i])
    if tips_only or not data.edge_ids:
        return best_res

    # Ближайшие точки луча и отрезка: стержень задет, если между ними не больше его радиуса
    u, w0 = data.runs, o - data.starts
    ulen2, along = (u * u).sum(axis=1), u @ d
    denom = ulen2 - along * along
    skew = (ulen2 >= 1e-8) & (np.abs(denom) >= 1e-9)
    s_seg = np.clip(((u * w0).sum(axis=1) - along * (w0 @ d)) / np.where(skew, denom, 1.0), 0.0, 1.0)
    seg = data.starts + u * s_seg[:, None]
    t = (seg - o) @ d
    t[~skew | (t <= 1e-4) | (np.linalg.norm(o + t[:, None] * d - seg, axis=1) > data.edge_radii)] = np.inf
    i = int(np.argmin(t))
    if t[i] < best_dist:
        nrm = o + d * t[i] - seg[i]
        size = float(np.linalg.norm(nrm))
        nrm = nrm / size if size > 1e-6 else np.array([0.0, 0.0, 1.0])
        best_res = (PickKind.SUPPORT_EDGE, data.edge_ids[i], float(t[i]), seg[i], nrm)
    return best_res
