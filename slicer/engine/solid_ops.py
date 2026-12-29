"""Exact solid operations behind "bake": thin out the cavity surface, cut the infill out of the cavity and the
cavity out of the model.

`manifold3d` does not let other threads run while it works, and a big mesh takes it seconds: even called from
a background thread it would freeze the window. So big jobs run in a separate Python process — this very file
started as a script. That is why it imports nothing from the package.
"""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import manifold3d as m3d
import numpy as np

Mesh = tuple[np.ndarray, np.ndarray]  # (vertices, triangles), normals pointing out of the body

_SMALL_JOB = 40_000  # triangles: up to this the job takes a fraction of a second and is done in place
_MAX_CELLS = 6_000  # scaffold cells: two hundred triangles each, more would make a mesh too big to work with
_LibraryError = getattr(m3d, "ManifoldError", ValueError)  # older versions only report through `status()`


class NotSolidError(ValueError):
    """A mesh is not a closed body: it has holes or stuck-together parts."""


class TooDenseError(ValueError):
    """The infill has too many cells to turn into a mesh."""


def carve(
    void: Mesh,
    body: Mesh | None = None,
    *,
    void_tol: float = 0.0,
    body_tol: float = 0.0,
    unite_void: bool = False,
    lattice: tuple[str, float, float, float] | None = None,
    cancel_flag=None,
) -> Mesh:
    """`body` minus `void`, or just the finished `void` when there is no `body`.

    void_tol, body_tol : how far (mm) a surface may move while it is being thinned out; 0 — leave as it is.
    unite_void : `void` consists of overlapping parts, join them first.
    lattice : infill `(pattern, cell, half_wall, angle_deg)` that stays solid inside `void`.
    """
    job = {"void_v": void[0], "void_f": void[1], "void_tol": void_tol, "body_tol": body_tol, "unite_void": unite_void}
    size = len(void[1])
    if body is not None:
        job.update(body_v=body[0], body_f=body[1])
        size += len(body[1])
    if lattice is not None:
        pattern, cell, half_wall, angle = lattice
        job.update(pattern=pattern, cell=cell, half_wall=half_wall, angle=angle)
        cells = float(np.prod(np.ptp(void[0], axis=0) / cell + 1.0)) if pattern == "scaffold" else 0.0
        if cells > _MAX_CELLS:
            raise TooDenseError(f"{cells:.0f} infill cells")
        size += int(200 * cells)
    if size > _SMALL_JOB:
        try:
            return _solve_apart(job, cancel_flag)
        except OSError:  # a new process is not allowed here: the window will freeze for a while, but the job is done
            pass
    return _solve({key: np.asarray(value) for key, value in job.items()})


def _solve(job: dict[str, np.ndarray]) -> Mesh:
    try:
        return _solve_steps(job)
    except _LibraryError as exc:
        raise NotSolidError(str(exc)) from None


def _solve_steps(job: dict[str, np.ndarray]) -> Mesh:
    void = _solid(job["void_v"], job["void_f"])
    if job["unite_void"]:
        void = m3d.Manifold.batch_boolean(void.decompose(), m3d.OpType.Add)
    if job["void_tol"] > 0:
        void = void.simplify(float(job["void_tol"]))
    if "pattern" in job:
        box = np.array(void.bounding_box()).reshape(2, 3)
        void = void ^ _lattice_void(str(job["pattern"]), float(job["cell"]), float(job["half_wall"]), float(job["angle"]), *box)
    if "body_v" not in job:
        return _arrays(void)
    body = _solid(job["body_v"], job["body_f"])
    if job["body_tol"] > 0:
        body = body.simplify(float(job["body_tol"]))
    return _arrays(body - void)


def _solid(verts: np.ndarray, faces: np.ndarray) -> m3d.Manifold:
    made = m3d.Manifold(
        m3d.Mesh64(np.ascontiguousarray(verts, np.float64), np.ascontiguousarray(faces, np.uint64))
    )
    if made.status() != m3d.Error.NoError:
        raise NotSolidError(str(made.status()))
    return made


def _arrays(solid: m3d.Manifold) -> Mesh:
    if solid.status() != m3d.Error.NoError:
        raise NotSolidError(str(solid.status()))
    mesh = solid.to_mesh64()
    return np.array(mesh.vert_properties, np.float64)[:, :3], np.array(mesh.tri_verts, np.int64)


def _lattice_void(pattern: str, cell: float, half_wall: float, angle_deg: float, lo: np.ndarray, hi: np.ndarray) -> m3d.Manifold:
    """What the infill leaves empty within the box `lo`..`hi`: the same shapes as `infill_slice_mask`, as solids."""
    ca, sa = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    corners = np.array([(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]) @ ((ca, sa), (-sa, ca))
    # The box in the axes of the pattern, with a margin
    lo = np.array((*corners.min(axis=0), lo[2])) - 1.0
    hi = np.array((*corners.max(axis=0), hi[2])) + 1.0
    if pattern == "scaffold":
        void = _scaffold_void(cell, half_wall, lo, hi)
    elif 0.5 * cell <= half_wall:
        void = m3d.Manifold()
    else:
        half = 0.5 * cell - half_wall
        if pattern == "grid":
            shape = half * np.array(((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)))
            pitch, shifts = np.array((cell, cell)), (0.5,)
        elif pattern == "hive":
            turn = np.radians(30.0 + 60.0 * np.arange(6))
            shape = half / math.cos(math.radians(30.0)) * np.column_stack([np.cos(turn), np.sin(turn)])
            pitch, shifts = np.array((cell, cell * math.sqrt(3.0))), (0.0, 0.5)
        else:
            raise ValueError(f"Unknown infill pattern: {pattern!r}")
        first, last = np.floor(lo[:2] / pitch).astype(int) - 1, np.ceil(hi[:2] / pitch).astype(int) + 2
        places = np.stack(np.meshgrid(*(np.arange(a, b) for a, b in zip(first, last))), axis=-1).reshape(-1, 1, 2)
        prisms = m3d.CrossSection([p for s in shifts for p in (places + s) * pitch + shape]).extrude(hi[2] - lo[2])
        void = prisms.translate((0.0, 0.0, lo[2]))
    return void.rotate((0.0, 0.0, -angle_deg))


def _scaffold_void(cell: float, half_wall: float, lo: np.ndarray, hi: np.ndarray) -> m3d.Manifold:
    """Empty space of the scaffold infill. An eighth of its cell is cut out exactly, the rest are mirror copies."""
    side = 0.5 * cell
    slab = half_wall * math.sqrt(2.0)  # beams are crossings of slabs that lean at 45 degrees
    if side <= slab:
        return m3d.Manifold()
    # Between the slabs of one family there are square tunnels; here are the quarters of two of them
    a, b = slab, side - slab
    wedges = [((a, 0.0), (side, 0.0), (side, b)), ((0.0, a), (b, side), (0.0, side))]
    along_v = m3d.CrossSection([np.array(w) for w in wedges]).extrude(side)  # (u, z) -> pulled along v
    along_v = along_v.transform(((1.0, 0.0, 0.0, 0.0), (0.0, 0.0, -1.0, side), (0.0, 1.0, 0.0, 0.0)))
    along_u = along_v.transform(((0.0, 1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)))
    tie = m3d.CrossSection([np.array(((0.0, 0.0), (side, 0.0), (side, half_wall), (0.0, half_wall))),
                            np.array(((0.0, 0.0), (half_wall, 0.0), (half_wall, side), (0.0, side)))]).extrude(half_wall)
    piece = along_v + along_u - tie - tie.translate((0.0, 0.0, side - half_wall))
    if piece.is_empty():
        return m3d.Manifold()
    v, f = _arrays(piece)
    v[np.abs(v) < 1e-9 * side] = 0.0
    v[np.abs(v - side) < 1e-9 * side] = side

    first, last = np.floor(lo / side).astype(np.int64), np.ceil(hi / side).astype(np.int64)
    at = np.stack(np.meshgrid(*(np.arange(p, q) for p, q in zip(first, last)), indexing="ij"), axis=-1).reshape(-1, 3)
    odd = at % 2 == 1
    points = np.where(odd[:, None], side - v, v) + side * at[:, None]
    # Copies meet at the walls of their boxes, so there the triangles are left out, but at the outer sides they stay
    keep = np.ones((len(at), len(f)), bool)
    for axis in range(3):
        for wall, border in ((0.0, np.where(odd[:, axis], last[axis] - 1, first[axis])),
                             (side, np.where(odd[:, axis], first[axis], last[axis] - 1))):
            on_wall = (v[f][:, :, axis] == wall).all(axis=1)
            keep[:, on_wall] = (at[:, axis] == border)[:, None]
    faces = f + (np.arange(len(at)) * len(v))[:, None, None]
    flipped = odd.sum(axis=1) % 2 == 1
    faces[flipped] = faces[flipped][:, :, ::-1]
    faces = faces[keep]
    # The same corner in neighbouring copies becomes one
    key = np.rint((points.reshape(-1, 3) / side - first) * 1e5).astype(np.int64)
    span = (last - first + 1) * 100_000
    _, one, back = np.unique((key[:, 0] * span[1] + key[:, 1]) * span[2] + key[:, 2], return_index=True, return_inverse=True)
    used, faces = np.unique(back[faces], return_inverse=True)
    return _solid(points.reshape(-1, 3)[one][used], faces.reshape(-1, 3))


def _solve_apart(job: dict, cancel_flag) -> Mesh:
    """Do the job in a separate process; on cancel the process is stopped at once."""
    with tempfile.TemporaryDirectory(prefix="resin_bake_") as folder:
        task, answer = Path(folder, "task.npz"), Path(folder, "answer.npz")
        np.savez(task, **job)
        process = subprocess.Popen(
            [sys.executable, __file__, str(task), str(answer)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            while process.poll() is None:
                if cancel_flag is not None and cancel_flag.is_set():
                    raise RuntimeError("Baking cancelled")
                time.sleep(0.03)
            said = process.stderr.read().decode("utf-8", "replace").strip()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stderr.close()
        if not answer.is_file():
            raise RuntimeError(f"Baking process stopped with code {process.returncode}: {said[-300:]}")
        with np.load(answer) as made:
            if "not_solid" in made:
                raise NotSolidError(str(made["not_solid"]))
            return made["v"], made["f"]


if __name__ == "__main__":
    with np.load(sys.argv[1]) as _task:
        _job = {key: _task[key] for key in _task.files}
    try:
        _v, _f = _solve(_job)
        np.savez(sys.argv[2], v=_v, f=_f)
    except NotSolidError as _exc:
        np.savez(sys.argv[2], not_solid=str(_exc))
