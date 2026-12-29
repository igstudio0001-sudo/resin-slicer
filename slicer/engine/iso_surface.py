"""Closed triangle surface of the region `field > 0` on a regular voxel grid (marching cubes).

The 256-case table is built here instead of being typed in, under two rules that keep the surface closed
and manifold for any field: on a cube face positive corners that touch only diagonally stay apart (the two
cells sharing the face decide alike), and no triangle side runs across a cube face, except for the cut of
that face itself.

Cube corner number: `x + 2*y + 4*z` in grid steps. Cube edge: its lower corner and the axis it runs along.
"""
from __future__ import annotations

import numpy as np


def _build_table() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(triangle count, triangles as edge numbers, lower corner of edge, axis of edge)`."""
    edges = [(corner, axis) for axis in range(3) for corner in range(8) if not corner >> axis & 1]
    number = {frozenset((c, c | 1 << a)): i for i, (c, a) in enumerate(edges)}
    faces = []  # corners of every cube face, going round it as seen from outside
    for axis in range(3):
        b, c = 1 << (axis + 1) % 3, 1 << (axis + 2) % 3
        ring = [0, b, b | c, c]
        faces += [[corner | 1 << axis for corner in ring], ring[::-1]]
    face_edges = [{number[frozenset((f[i], f[(i + 1) % 4]))] for i in range(4)} for f in faces]

    def on_one_face(i: int, j: int) -> bool:
        return any(i in side and j in side for side in face_edges)

    def split(loop: list[int], i: int, j: int) -> list[tuple[int, int, int]] | None:
        """Triangulate `loop[i..j]` so that no diagonal lies on a cube face."""
        if j - i < 2:
            return []
        for k in range(i + 1, j):
            if (k - i > 1 and on_one_face(loop[i], loop[k])) or (j - k > 1 and on_one_face(loop[k], loop[j])):
                continue
            left, right = split(loop, i, k), split(loop, k, j)
            if left is not None and right is not None:
                return [*left, *right, (loop[i], loop[k], loop[j])]
        return None

    cases = []
    for signs in range(256):
        follow = {}  # the cut of a face: from the edge where positive corners end to the edge where they begin
        for f in faces:
            for first in range(4):
                if signs >> f[first - 1] & 1 or not signs >> f[first] & 1:
                    continue
                last = first
                while signs >> f[(last + 1) % 4] & 1:
                    last += 1
                follow[number[frozenset((f[last % 4], f[(last + 1) % 4]))]] = number[frozenset((f[first - 1], f[first]))]
        triangles = []
        while follow:
            loop = [next(iter(follow))]
            while (edge := follow.pop(loop[-1])) != loop[0]:
                loop.append(edge)
            triangles += split(loop, 0, len(loop) - 1)
        cases.append(triangles)

    count = np.array([len(t) for t in cases])
    table = np.zeros((256, count.max(), 3), np.int64)
    for signs, triangles in enumerate(cases):
        table[signs, : len(triangles)] = np.array(triangles, np.int64).reshape(-1, 3)
    return count, table, np.array([c for c, _ in edges]), np.array([a for _, a in edges])


_COUNT, _TABLE, _EDGE_CORNER, _EDGE_AXIS = _build_table()


def closed_surface(field_zyx: np.ndarray, x0: float, y_top: float, z0: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Surface around `field > 0`: `(vertices, faces)`, normals pointing out of the region.

    `field_zyx[k, j, i]` is taken at the voxel centre `(x0 + (i+.5)v, y_top - (j+.5)v, z0 + (k+.5)v)`; everything
    outside the grid counts as `-v`. The surface crosses a grid edge where the field, linear along it, is zero.
    """
    positive = field_zyx > 0
    if not positive.any():
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    spans = [np.nonzero(positive.any(axis=axes))[0] for axes in ((1, 2), (0, 2), (0, 1))]
    first = np.array([max(0, s[0] - 1) for s in spans])
    block = tuple(slice(a, s[-1] + 2) for a, s in zip(first, spans))
    field = np.pad(field_zyx[block], 1, constant_values=-v)
    first -= 1

    positive = field > 0
    nz, ny, nx = field.shape
    signs = np.zeros((nz - 1, ny - 1, nx - 1), np.uint8)
    for corner in range(8):
        i, j, k = corner & 1, corner >> 1 & 1, corner >> 2
        signs |= positive[k : nz - 1 + k, j : ny - 1 + j, i : nx - 1 + i].astype(np.uint8) << corner
    k, j, i = np.nonzero((signs > 0) & (signs < 255))
    kind = signs[k, j, i]
    cell = (k * ny + j) * nx + i

    # Every surface vertex sits on a grid edge; the edge number is the same in all cells around it
    step = np.array((1, nx, nx * ny))
    corner_step = (_EDGE_CORNER[:, None] >> np.arange(3) & 1) @ step
    count = _COUNT[kind]
    owner = np.repeat(np.arange(len(cell)), count)
    edge = _TABLE[kind[owner], np.arange(len(owner)) - np.repeat(np.cumsum(count) - count, count)]
    key, faces = np.unique((cell[owner][:, None] + corner_step[edge]) * 3 + _EDGE_AXIS[edge], return_inverse=True)

    start, axis = key // 3, key % 3
    flat = field.ravel()
    a = flat[start].astype(np.float64)
    b = flat[start + step[axis]].astype(np.float64)
    at = np.column_stack([start % nx, start // nx % ny, start // (nx * ny)]).astype(np.float64)
    # A little away from the grid nodes, so that vertices of different edges never coincide
    at[np.arange(len(at)), axis] += np.clip(a / (a - b), 1e-3, 1.0 - 1e-3)
    at = (at + first[::-1] + 0.5) * v
    return np.column_stack([x0 + at[:, 0], y_top - at[:, 1], z0 + at[:, 2]]), faces.reshape(-1, 3)
