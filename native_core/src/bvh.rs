//! Spatial acceleration BVH over triangle meshes:
//! - Binned SAH with median-split fallback AABB BVH
//! - Rayon-parallel Möller–Trumbore batch raycast
//! - Overhang face angle mask
//! - Support segment-capsule vs mesh collision detection
//! - Branch-and-bound closest-point queries

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::{extract_faces, extract_verts};

const LEAF_THRESHOLD: usize = 4;
const MAX_DEPTH: usize = 60;
const SAH_BINS: usize = 8;

#[derive(Clone, Copy, Debug)]
struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    #[inline]
    fn empty() -> Self {
        Self {
            min: [f32::INFINITY; 3],
            max: [f32::NEG_INFINITY; 3],
        }
    }

    #[inline]
    fn grow_point(&mut self, p: [f32; 3]) {
        for i in 0..3 {
            if p[i] < self.min[i] {
                self.min[i] = p[i];
            }
            if p[i] > self.max[i] {
                self.max[i] = p[i];
            }
        }
    }

    #[inline]
    fn grow_aabb(&mut self, other: &Aabb) {
        for i in 0..3 {
            if other.min[i] < self.min[i] {
                self.min[i] = other.min[i];
            }
            if other.max[i] > self.max[i] {
                self.max[i] = other.max[i];
            }
        }
    }

    #[inline]
    fn surface_area(&self) -> f32 {
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        2.0 * (dx * dy + dy * dz + dz * dx)
    }

    #[inline]
    fn overlaps(&self, min: [f32; 3], max: [f32; 3]) -> bool {
        self.min[0] <= max[0]
            && self.max[0] >= min[0]
            && self.min[1] <= max[1]
            && self.max[1] >= min[1]
            && self.min[2] <= max[2]
            && self.max[2] >= min[2]
    }
}

#[derive(Clone, Copy)]
struct BvhNode {
    aabb: Aabb,
    /// Internal: left child index. Leaf: start index in `tri_indices`.
    left_first: u32,
    /// Internal: right child index. Leaf: triangle count.
    right_count: u32,
    is_leaf: bool,
}

#[pyclass]
pub struct MeshBVH {
    tris: Vec<[[f32; 3]; 3]>,
    normals: Vec<[f32; 3]>,
    face_min_z: Vec<f32>,
    tri_indices: Vec<u32>,
    nodes: Vec<BvhNode>,
}

impl MeshBVH {
    pub(crate) fn from_raw(verts: &[[f32; 3]], faces: &[[u32; 3]]) -> Self {
        let m = faces.len();
        let mut tris = Vec::with_capacity(m);
        let mut normals = Vec::with_capacity(m);
        let mut face_min_z = Vec::with_capacity(m);
        let mut tri_aabbs = Vec::with_capacity(m);
        let mut centroids = Vec::with_capacity(m);

        for f in faces {
            let v0 = verts[f[0] as usize];
            let v1 = verts[f[1] as usize];
            let v2 = verts[f[2] as usize];
            tris.push([v0, v1, v2]);

            let e1 = sub3(v1, v0);
            let e2 = sub3(v2, v0);
            let n = cross3(e1, e2);
            let len = dot3(n, n).sqrt();
            if len > 1e-12 {
                normals.push([n[0] / len, n[1] / len, n[2] / len]);
            } else {
                normals.push([0.0, 0.0, 0.0]);
            }

            face_min_z.push(v0[2].min(v1[2]).min(v2[2]));

            let mut bb = Aabb::empty();
            bb.grow_point(v0);
            bb.grow_point(v1);
            bb.grow_point(v2);
            tri_aabbs.push(bb);
            centroids.push([
                (v0[0] + v1[0] + v2[0]) * (1.0 / 3.0),
                (v0[1] + v1[1] + v2[1]) * (1.0 / 3.0),
                (v0[2] + v1[2] + v2[2]) * (1.0 / 3.0),
            ]);
        }

        let mut tri_indices: Vec<u32> = (0..m as u32).collect();
        let mut nodes = Vec::with_capacity(m.saturating_mul(2).max(1));

        if m > 0 {
            build_node(
                0,
                m,
                0,
                &tri_aabbs,
                &centroids,
                &mut tri_indices,
                &mut nodes,
            );
        }

        Self {
            tris,
            normals,
            face_min_z,
            tri_indices,
            nodes,
        }
    }

    pub(crate) fn raycast_single(&self, origin: [f32; 3], dir: [f32; 3]) -> (f32, i32) {
        if self.nodes.is_empty() {
            return (f32::INFINITY, -1);
        }

        let inv_dir = [
            if dir[0].abs() > 1e-20 {
                1.0 / dir[0]
            } else {
                f32::INFINITY
            },
            if dir[1].abs() > 1e-20 {
                1.0 / dir[1]
            } else {
                f32::INFINITY
            },
            if dir[2].abs() > 1e-20 {
                1.0 / dir[2]
            } else {
                f32::INFINITY
            },
        ];

        let mut best_t = f32::INFINITY;
        let mut best_face: i32 = -1;

        if ray_aabb_dist(origin, inv_dir, &self.nodes[0].aabb, best_t).is_none() {
            return (best_t, best_face);
        }

        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.is_leaf {
                let start = node.left_first as usize;
                let end = start + node.right_count as usize;
                for &face_idx in &self.tri_indices[start..end] {
                    let tri = &self.tris[face_idx as usize];
                    if let Some(t) = moller_trumbore(origin, dir, tri[0], tri[1], tri[2]) {
                        if t < best_t {
                            best_t = t;
                            best_face = face_idx as i32;
                        }
                    }
                }
            } else {
                let l_idx = node.left_first;
                let r_idx = node.right_count;
                let d_l = ray_aabb_dist(origin, inv_dir, &self.nodes[l_idx as usize].aabb, best_t);
                let d_r = ray_aabb_dist(origin, inv_dir, &self.nodes[r_idx as usize].aabb, best_t);

                match (d_l, d_r) {
                    (Some(tl), Some(tr)) => {
                        // Push farther child first so nearer child is popped first.
                        if tl <= tr {
                            if sp + 2 <= stack.len() {
                                stack[sp] = r_idx;
                                stack[sp + 1] = l_idx;
                                sp += 2;
                            }
                        } else if sp + 2 <= stack.len() {
                            stack[sp] = l_idx;
                            stack[sp + 1] = r_idx;
                            sp += 2;
                        }
                    }
                    (Some(_), None) => {
                        if sp < stack.len() {
                            stack[sp] = l_idx;
                            sp += 1;
                        }
                    }
                    (None, Some(_)) => {
                        if sp < stack.len() {
                            stack[sp] = r_idx;
                            sp += 1;
                        }
                    }
                    (None, None) => {}
                }
            }
        }

        (best_t, best_face)
    }

    pub(crate) fn closest_point_single(&self, p: [f32; 3]) -> (f32, [f32; 3], i32) {
        if self.nodes.is_empty() {
            return (f32::INFINITY, [0.0, 0.0, 0.0], -1);
        }

        let mut best_dist_sq = f32::INFINITY;
        let mut best_pt = [0.0f32; 3];
        let mut best_face: i32 = -1;

        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        stack[0] = (0, point_aabb_dist_sq(p, &self.nodes[0].aabb));

        while sp > 0 {
            sp -= 1;
            let (node_idx, lower_bound) = stack[sp];
            if lower_bound >= best_dist_sq {
                continue;
            }
            let node = &self.nodes[node_idx as usize];
            if node.is_leaf {
                let start = node.left_first as usize;
                let end = start + node.right_count as usize;
                for &face_idx in &self.tri_indices[start..end] {
                    let tri = &self.tris[face_idx as usize];
                    let cp = closest_point_on_triangle(p, tri[0], tri[1], tri[2]);
                    let d = sub3(cp, p);
                    let d2 = dot3(d, d);
                    if d2 < best_dist_sq {
                        best_dist_sq = d2;
                        best_pt = cp;
                        best_face = face_idx as i32;
                    }
                }
            } else {
                let l_idx = node.left_first;
                let r_idx = node.right_count;
                let dl = point_aabb_dist_sq(p, &self.nodes[l_idx as usize].aabb);
                let dr = point_aabb_dist_sq(p, &self.nodes[r_idx as usize].aabb);

                if dl <= dr {
                    if dr < best_dist_sq && sp < stack.len() {
                        stack[sp] = (r_idx, dr);
                        sp += 1;
                    }
                    if dl < best_dist_sq && sp < stack.len() {
                        stack[sp] = (l_idx, dl);
                        sp += 1;
                    }
                } else {
                    if dl < best_dist_sq && sp < stack.len() {
                        stack[sp] = (l_idx, dl);
                        sp += 1;
                    }
                    if dr < best_dist_sq && sp < stack.len() {
                        stack[sp] = (r_idx, dr);
                        sp += 1;
                    }
                }
            }
        }

        (best_dist_sq.sqrt(), best_pt, best_face)
    }

    pub(crate) fn segment_capsule_collides(&self, a: [f32; 3], b: [f32; 3], radius: f32) -> bool {
        if self.nodes.is_empty() || radius < 0.0 {
            return false;
        }
        let r2 = radius * radius;
        let qmin = [
            a[0].min(b[0]) - radius,
            a[1].min(b[1]) - radius,
            a[2].min(b[2]) - radius,
        ];
        let qmax = [
            a[0].max(b[0]) + radius,
            a[1].max(b[1]) + radius,
            a[2].max(b[2]) + radius,
        ];

        if !self.nodes[0].aabb.overlaps(qmin, qmax) {
            return false;
        }

        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;

        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if node.is_leaf {
                let start = node.left_first as usize;
                let end = start + node.right_count as usize;
                for &face_idx in &self.tri_indices[start..end] {
                    let tri = &self.tris[face_idx as usize];
                    if seg_tri_dist_sq(a, b, tri[0], tri[1], tri[2]) <= r2 {
                        return true;
                    }
                }
            } else {
                let l_idx = node.left_first;
                let r_idx = node.right_count;
                if self.nodes[l_idx as usize].aabb.overlaps(qmin, qmax) && sp < stack.len() {
                    stack[sp] = l_idx;
                    sp += 1;
                }
                if self.nodes[r_idx as usize].aabb.overlaps(qmin, qmax) && sp < stack.len() {
                    stack[sp] = r_idx;
                    sp += 1;
                }
            }
        }

        false
    }
}

#[pymethods]
impl MeshBVH {
    #[new]
    fn new(
        verts: PyReadonlyArray2<'_, f32>,
        faces: PyReadonlyArray2<'_, u32>,
    ) -> PyResult<Self> {
        let v = extract_verts(&verts)?;
        let f = extract_faces(&faces, v.len())?;
        Ok(Self::from_raw(&v, &f))
    }

    /// Batch Möller–Trumbore raycast.
    ///
    /// Returns `(t_hits: float32[K], face_ids: int32[K])`. Misses return `(inf, -1)`.
    fn raycast_batch<'py>(
        &self,
        py: Python<'py>,
        origins: PyReadonlyArray2<'py, f32>,
        dirs: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(Bound<'py, PyArray1<f32>>, Bound<'py, PyArray1<i32>>)> {
        let orig = extract_verts(&origins)?;
        let dir = extract_verts(&dirs)?;
        if orig.len() != dir.len() {
            return Err(PyValueError::new_err(
                "origins and dirs must have identical row counts",
            ));
        }
        let k = orig.len();
        let (t_hits, face_ids): (Vec<f32>, Vec<i32>) = py.allow_threads(|| {
            (0..k)
                .into_par_iter()
                .map(|i| self.raycast_single(orig[i], dir[i]))
                .unzip()
        });
        Ok((t_hits.into_pyarray(py), face_ids.into_pyarray(py)))
    }

    /// Return boolean mask over faces that overhang flatter than `angle_deg` from horizontal
    /// and sit above `z_min_bed`.
    #[pyo3(signature = (angle_deg, z_min_bed = 0.05))]
    fn overhang_mask<'py>(
        &self,
        py: Python<'py>,
        angle_deg: f32,
        z_min_bed: f32,
    ) -> Bound<'py, PyArray1<bool>> {
        let threshold = -(angle_deg.clamp(0.0, 90.0).to_radians().cos());
        let mask: Vec<bool> = py.allow_threads(|| {
            self.normals
                .par_iter()
                .zip(self.face_min_z.par_iter())
                .map(|(n, &z_min)| n[2] < threshold && z_min >= z_min_bed)
                .collect()
        });
        mask.into_pyarray(py)
    }

    /// Batch segment-capsule collision check for support pillars/struts.
    ///
    /// Returns `bool[S]` where `True` indicates the capsule `(seg_a[i], seg_b[i], radii[i])`
    /// intersects or passes within `radii[i]` of the mesh.
    fn check_support_segments<'py>(
        &self,
        py: Python<'py>,
        seg_a: PyReadonlyArray2<'py, f32>,
        seg_b: PyReadonlyArray2<'py, f32>,
        radii: PyReadonlyArray1<'py, f32>,
    ) -> PyResult<Bound<'py, PyArray1<bool>>> {
        let a_pts = extract_verts(&seg_a)?;
        let b_pts = extract_verts(&seg_b)?;
        let r_arr = radii.as_array();
        let r_vec: Vec<f32> = r_arr.iter().copied().collect();
        if a_pts.len() != b_pts.len() || a_pts.len() != r_vec.len() {
            return Err(PyValueError::new_err(
                "seg_a, seg_b, and radii must have the same length",
            ));
        }
        let s = a_pts.len();
        let hits: Vec<bool> = py.allow_threads(|| {
            (0..s)
                .into_par_iter()
                .map(|i| self.segment_capsule_collides(a_pts[i], b_pts[i], r_vec[i]))
                .collect()
        });
        Ok(hits.into_pyarray(py))
    }

    /// Batch closest-point query on the triangle mesh.
    ///
    /// Returns `(dists: float32[K], closest_pts: float32[K, 3], face_ids: int32[K])`.
    fn closest_points<'py>(
        &self,
        py: Python<'py>,
        pts: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<i32>>,
    )> {
        let queries = extract_verts(&pts)?;
        let k = queries.len();
        let results: Vec<(f32, [f32; 3], i32)> = py.allow_threads(|| {
            queries
                .par_iter()
                .map(|&p| self.closest_point_single(p))
                .collect()
        });

        let mut dists = Vec::with_capacity(k);
        let mut closest_flat = Vec::with_capacity(k * 3);
        let mut face_ids = Vec::with_capacity(k);
        for (d, cp, fid) in results {
            dists.push(d);
            closest_flat.extend_from_slice(&cp);
            face_ids.push(fid);
        }

        let closest_arr = Array2::from_shape_vec((k, 3), closest_flat)
            .map_err(|e| PyValueError::new_err(format!("shape error: {e}")))?;

        Ok((
            dists.into_pyarray(py),
            closest_arr.into_pyarray(py),
            face_ids.into_pyarray(py),
        ))
    }

    #[getter]
    fn face_count(&self) -> usize {
        self.tris.len()
    }

    #[getter]
    fn node_count(&self) -> usize {
        self.nodes.len()
    }
}

// ---------------------------------------------------------------------------
// SAH + Median-Split BVH Builder
// ---------------------------------------------------------------------------

fn build_node(
    start: usize,
    end: usize,
    depth: usize,
    tri_aabbs: &[Aabb],
    centroids: &[[f32; 3]],
    tri_indices: &mut [u32],
    nodes: &mut Vec<BvhNode>,
) -> u32 {
    let node_idx = nodes.len() as u32;
    let count = end - start;

    let mut bounds = Aabb::empty();
    let mut cent_bounds = Aabb::empty();
    for &idx in &tri_indices[start..end] {
        bounds.grow_aabb(&tri_aabbs[idx as usize]);
        cent_bounds.grow_point(centroids[idx as usize]);
    }

    nodes.push(BvhNode {
        aabb: bounds,
        left_first: start as u32,
        right_count: count as u32,
        is_leaf: true,
    });

    if count <= LEAF_THRESHOLD || depth >= MAX_DEPTH {
        return node_idx;
    }

    let parent_sa = bounds.surface_area();
    let mut best_cost = f32::INFINITY;
    let mut best_axis: usize = 0;
    let mut best_split: f32 = 0.0;
    let mut found_sah = false;

    if parent_sa > 1e-12 {
        for axis in 0..3 {
            let cmin = cent_bounds.min[axis];
            let cmax = cent_bounds.max[axis];
            let extent = cmax - cmin;
            if extent <= 1e-9 {
                continue;
            }

            let mut bin_bounds = [Aabb::empty(); SAH_BINS];
            let mut bin_counts = [0usize; SAH_BINS];
            let inv_ext = (SAH_BINS as f32) / extent;

            for &idx in &tri_indices[start..end] {
                let c = centroids[idx as usize][axis];
                let mut b = ((c - cmin) * inv_ext) as usize;
                if b >= SAH_BINS {
                    b = SAH_BINS - 1;
                }
                bin_counts[b] += 1;
                bin_bounds[b].grow_aabb(&tri_aabbs[idx as usize]);
            }

            let mut left_area = [0.0f32; SAH_BINS - 1];
            let mut left_count = [0usize; SAH_BINS - 1];
            let mut cur_box = Aabb::empty();
            let mut cur_cnt = 0usize;
            for b in 0..(SAH_BINS - 1) {
                cur_cnt += bin_counts[b];
                if bin_counts[b] > 0 {
                    cur_box.grow_aabb(&bin_bounds[b]);
                }
                left_count[b] = cur_cnt;
                left_area[b] = if cur_cnt > 0 {
                    cur_box.surface_area()
                } else {
                    0.0
                };
            }

            cur_box = Aabb::empty();
            cur_cnt = 0;
            for b in (1..SAH_BINS).rev() {
                cur_cnt += bin_counts[b];
                if bin_counts[b] > 0 {
                    cur_box.grow_aabb(&bin_bounds[b]);
                }
                let l_cnt = left_count[b - 1];
                if l_cnt > 0 && cur_cnt > 0 {
                    let r_area = cur_box.surface_area();
                    let cost = 1.0
                        + (left_area[b - 1] * (l_cnt as f32) + r_area * (cur_cnt as f32))
                            / parent_sa;
                    if cost < best_cost {
                        best_cost = cost;
                        best_axis = axis;
                        best_split = cmin + extent * (b as f32) / (SAH_BINS as f32);
                        found_sah = true;
                    }
                }
            }
        }
    }

    let mid = if found_sah && best_cost < count as f32 {
        let mut i = start;
        let mut j = end;
        while i < j {
            if centroids[tri_indices[i] as usize][best_axis] < best_split {
                i += 1;
            } else {
                j -= 1;
                tri_indices.swap(i, j);
            }
        }
        if i == start || i == end {
            median_partition(start, end, &cent_bounds, centroids, tri_indices)
        } else {
            i
        }
    } else {
        median_partition(start, end, &cent_bounds, centroids, tri_indices)
    };

    if mid == start || mid == end {
        return node_idx;
    }

    let left_idx = build_node(
        start,
        mid,
        depth + 1,
        tri_aabbs,
        centroids,
        tri_indices,
        nodes,
    );
    let right_idx = build_node(
        mid,
        end,
        depth + 1,
        tri_aabbs,
        centroids,
        tri_indices,
        nodes,
    );

    nodes[node_idx as usize].left_first = left_idx;
    nodes[node_idx as usize].right_count = right_idx;
    nodes[node_idx as usize].is_leaf = false;
    node_idx
}

fn median_partition(
    start: usize,
    end: usize,
    cent_bounds: &Aabb,
    centroids: &[[f32; 3]],
    tri_indices: &mut [u32],
) -> usize {
    let ext = [
        cent_bounds.max[0] - cent_bounds.min[0],
        cent_bounds.max[1] - cent_bounds.min[1],
        cent_bounds.max[2] - cent_bounds.min[2],
    ];
    let axis = if ext[0] >= ext[1] && ext[0] >= ext[2] {
        0
    } else if ext[1] >= ext[2] {
        1
    } else {
        2
    };
    let mid_rel = (end - start) / 2;
    tri_indices[start..end].select_nth_unstable_by(mid_rel, |&a, &b| {
        centroids[a as usize][axis]
            .partial_cmp(&centroids[b as usize][axis])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    start + mid_rel
}

// ---------------------------------------------------------------------------
// Exact 3D Geometric Primitives
// ---------------------------------------------------------------------------

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn mul3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn ray_aabb_dist(origin: [f32; 3], inv_dir: [f32; 3], aabb: &Aabb, t_max: f32) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = t_max;
    for i in 0..3 {
        if inv_dir[i].is_finite() {
            let t1 = (aabb.min[i] - origin[i]) * inv_dir[i];
            let t2 = (aabb.max[i] - origin[i]) * inv_dir[i];
            tmin = tmin.max(t1.min(t2));
            tmax = tmax.min(t1.max(t2));
        } else if origin[i] < aabb.min[i] || origin[i] > aabb.max[i] {
            return None;
        }
        if tmin > tmax {
            return None;
        }
    }
    Some(tmin)
}

#[inline]
fn point_aabb_dist_sq(p: [f32; 3], aabb: &Aabb) -> f32 {
    let mut d2 = 0.0f32;
    for i in 0..3 {
        if p[i] < aabb.min[i] {
            let d = aabb.min[i] - p[i];
            d2 += d * d;
        } else if p[i] > aabb.max[i] {
            let d = p[i] - aabb.max[i];
            d2 += d * d;
        }
    }
    d2
}

#[inline]
fn moller_trumbore(
    origin: [f32; 3],
    dir: [f32; 3],
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> Option<f32> {
    let e1 = sub3(v1, v0);
    let e2 = sub3(v2, v0);
    let h = cross3(dir, e2);
    let det = dot3(e1, h);
    if det.abs() < 1e-8 {
        return None;
    }
    let inv_det = 1.0 / det;
    let s = sub3(origin, v0);
    let u = inv_det * dot3(s, h);
    if !(-1e-6..=1.0 + 1e-6).contains(&u) {
        return None;
    }
    let q = cross3(s, e1);
    let v = inv_det * dot3(dir, q);
    if v < -1e-6 || u + v > 1.0 + 1e-6 {
        return None;
    }
    let t = inv_det * dot3(e2, q);
    if t > 1e-6 {
        Some(t)
    } else {
        None
    }
}

/// Exact Voronoi-region closest point on triangle `(a, b, c)` to point `p`
/// (Christer Ericson, *Real-Time Collision Detection*, §5.1.5).
#[inline]
pub(crate) fn closest_point_on_triangle(
    p: [f32; 3],
    a: [f32; 3],
    b: [f32; 3],
    c: [f32; 3],
) -> [f32; 3] {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let ap = sub3(p, a);
    let d1 = dot3(ab, ap);
    let d2 = dot3(ac, ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }

    let bp = sub3(p, b);
    let d3 = dot3(ab, bp);
    let d4 = dot3(ac, bp);
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return add3(a, mul3(ab, v));
    }

    let cp = sub3(p, c);
    let d5 = dot3(ab, cp);
    let d6 = dot3(ac, cp);
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return add3(a, mul3(ac, w));
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return add3(b, mul3(sub3(c, b), w));
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    add3(a, add3(mul3(ab, v), mul3(ac, w)))
}

/// Exact squared distance between 3D line segments `(p1, q1)` and `(p2, q2)`.
#[inline]
fn seg_seg_dist_sq(p1: [f32; 3], q1: [f32; 3], p2: [f32; 3], q2: [f32; 3]) -> f32 {
    let d1 = sub3(q1, p1);
    let d2 = sub3(q2, p2);
    let r = sub3(p1, p2);
    let a = dot3(d1, d1);
    let e = dot3(d2, d2);
    let f = dot3(d2, r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = dot3(d1, r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = dot3(d1, d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    let c1 = add3(p1, mul3(d1, s));
    let c2 = add3(p2, mul3(d2, t));
    let diff = sub3(c1, c2);
    dot3(diff, diff)
}

/// Exact squared distance between 3D segment `(a, b)` and triangle `(v0, v1, v2)`.
fn seg_tri_dist_sq(
    a: [f32; 3],
    b: [f32; 3],
    v0: [f32; 3],
    v1: [f32; 3],
    v2: [f32; 3],
) -> f32 {
    let dir = sub3(b, a);
    let seg_len_sq = dot3(dir, dir);
    if seg_len_sq > 1e-12 {
        if let Some(t) = moller_trumbore(a, dir, v0, v1, v2) {
            if t <= 1.0 {
                return 0.0;
            }
        }
    }

    let ca = closest_point_on_triangle(a, v0, v1, v2);
    let da = sub3(ca, a);
    let mut best = dot3(da, da);

    let cb = closest_point_on_triangle(b, v0, v1, v2);
    let db = sub3(cb, b);
    best = best.min(dot3(db, db));

    best = best.min(seg_seg_dist_sq(a, b, v0, v1));
    best = best.min(seg_seg_dist_sq(a, b, v1, v2));
    best = best.min(seg_seg_dist_sq(a, b, v2, v0));
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bvh_raycast_and_closest() {
        let verts = [
            [0.0, 0.0, 1.0],
            [2.0, 0.0, 1.0],
            [0.0, 2.0, 1.0],
        ];
        let faces = [[0, 1, 2]];
        let bvh = MeshBVH::from_raw(&verts, &faces);

        let (t, fid) = bvh.raycast_single([0.5, 0.5, 0.0], [0.0, 0.0, 1.0]);
        assert_eq!(fid, 0);
        assert!((t - 1.0).abs() < 1e-5);

        let (d, cp, cfid) = bvh.closest_point_single([0.5, 0.5, 3.0]);
        assert_eq!(cfid, 0);
        assert!((d - 2.0).abs() < 1e-5);
        assert!((cp[2] - 1.0).abs() < 1e-5);

        assert!(bvh.segment_capsule_collides([0.5, 0.5, 0.0], [0.5, 0.5, 2.0], 0.1));
        assert!(!bvh.segment_capsule_collides([5.0, 5.0, 0.0], [5.0, 5.0, 2.0], 0.1));
    }
}
