//! High-performance 2D slicing & optical/tolerance post-processing pipeline:
//! - Z-bucketed triangle-plane intersection (shared-edge bit-exact ordering)
//! - Scanline nonzero & even-odd rasterization with sub-row anti-aliasing
//! - Hollowing (`SparseSDF` + procedural infill), drain holes, and negative meshes
//! - Exact 2D-EDT XY & bottom morphological tolerance compensation (A outer / B inner)
//! - Grey-level edge remapping & separable Gaussian image blur
//! - Rayon-parallel layer execution + tight-crop RLE+zlib compression

use std::collections::VecDeque;

use numpy::{PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use crate::encode::encode_layer_rle_zlib;
use crate::sdf::{edt_2d_sq, HoleConfig, InfillConfig, SparseSDF};
use crate::{check_cancel, extract_faces, extract_field, extract_field_any, extract_verts};

const MAX_Z_BUCKETS: usize = 2048;
const TALL_TRI_BUCKET_SPAN: usize = 16;

// ---------------------------------------------------------------------------
// PreparedMesh (Z-bucketed triangle mesh for O(intersecting) slicing)
// ---------------------------------------------------------------------------

#[pyclass]
#[derive(Clone)]
pub struct PreparedMesh {
    tris: Vec<[[f32; 3]; 3]>,
    normals: Vec<[f32; 3]>,
    tri_zmin: Vec<f32>,
    tri_zmax: Vec<f32>,
    mesh_zmin: f32,
    mesh_zmax: f32,
    bucket_dz: f32,
    buckets: Vec<Vec<u32>>,
    tall_tris: Vec<u32>,
    consistent_winding: bool,
}

impl PreparedMesh {
    pub(crate) fn from_raw(
        verts: &[[f32; 3]],
        faces: &[[u32; 3]],
        consistent_winding: bool,
    ) -> Self {
        let m = faces.len();
        let mut tris = Vec::with_capacity(m);
        let mut normals = Vec::with_capacity(m);
        let mut tri_zmin = Vec::with_capacity(m);
        let mut tri_zmax = Vec::with_capacity(m);
        let mut mesh_zmin = f32::INFINITY;
        let mut mesh_zmax = f32::NEG_INFINITY;

        for f in faces {
            let v0 = verts[f[0] as usize];
            let v1 = verts[f[1] as usize];
            let v2 = verts[f[2] as usize];
            let zmin = v0[2].min(v1[2]).min(v2[2]);
            let zmax = v0[2].max(v1[2]).max(v2[2]);
            // Skip strictly horizontal triangles (cannot cross a slice plane cleanly)
            if (zmax - zmin) <= 1e-12 {
                continue;
            }
            if zmin < mesh_zmin {
                mesh_zmin = zmin;
            }
            if zmax > mesh_zmax {
                mesh_zmax = zmax;
            }

            let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
            let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
            let n = [
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0],
            ];
            tris.push([v0, v1, v2]);
            normals.push(n);
            tri_zmin.push(zmin);
            tri_zmax.push(zmax);
        }

        if tris.is_empty() {
            return Self {
                tris,
                normals,
                tri_zmin,
                tri_zmax,
                mesh_zmin: 0.0,
                mesh_zmax: 0.0,
                bucket_dz: 1.0,
                buckets: Vec::new(),
                tall_tris: Vec::new(),
                consistent_winding,
            };
        }

        let span = (mesh_zmax - mesh_zmin).max(1e-4);
        let n_buckets = ((span / 0.1).ceil() as usize).clamp(1, MAX_Z_BUCKETS);
        let bucket_dz = span / (n_buckets as f32);
        let inv_dz = 1.0 / bucket_dz;

        let mut buckets = vec![Vec::<u32>::new(); n_buckets];
        let mut tall_tris = Vec::new();

        for i in 0..tris.len() {
            let b0 = (((tri_zmin[i] - mesh_zmin) * inv_dz).floor() as isize)
                .clamp(0, (n_buckets - 1) as isize) as usize;
            let b1 = (((tri_zmax[i] - mesh_zmin) * inv_dz).floor() as isize)
                .clamp(0, (n_buckets - 1) as isize) as usize;
            if b1 - b0 + 1 <= TALL_TRI_BUCKET_SPAN {
                for bucket in buckets.iter_mut().take(b1 + 1).skip(b0) {
                    bucket.push(i as u32);
                }
            } else {
                tall_tris.push(i as u32);
            }
        }

        Self {
            tris,
            normals,
            tri_zmin,
            tri_zmax,
            mesh_zmin,
            mesh_zmax,
            bucket_dz,
            buckets,
            tall_tris,
            consistent_winding,
        }
    }

    /// Compute oriented 2D intersection segments in world mm at height `z`.
    ///
    /// Segments are directed along `Z x normal` (material on the left).
    pub(crate) fn section_segments(&self, z: f32) -> Vec<([f32; 2], [f32; 2])> {
        if self.tris.is_empty() || z < self.mesh_zmin || z >= self.mesh_zmax {
            return Vec::new();
        }
        let b = (((z - self.mesh_zmin) / self.bucket_dz).floor() as isize)
            .clamp(0, (self.buckets.len() - 1) as isize) as usize;

        let bucket = &self.buckets[b];
        let mut segs = Vec::with_capacity(bucket.len().min(512));

        let mut eval_tri = |idx: usize| {
            if self.tri_zmin[idx] > z || self.tri_zmax[idx] <= z {
                return;
            }
            let tri = &self.tris[idx];
            let d = [tri[0][2] - z, tri[1][2] - z, tri[2][2] - z];
            let above = [d[0] > 0.0, d[1] > 0.0, d[2] > 0.0];

            const EDGES: [(usize, usize); 3] = [(0, 1), (1, 2), (2, 0)];
            let mut pts = [[0.0f32; 2]; 2];
            let mut count = 0usize;

            for &(a, b_v) in &EDGES {
                if above[a] != above[b_v] {
                    // Always interpolate from lower vertex to upper vertex so shared edges
                    // yield bit-identical endpoints with zero scanline gaps.
                    let (p, q, dp, dq) = if d[a] < d[b_v] {
                        (tri[a], tri[b_v], d[a], d[b_v])
                    } else {
                        (tri[b_v], tri[a], d[b_v], d[a])
                    };
                    let t = -dp / (dq - dp);
                    if count < 2 {
                        pts[count] = [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
                        count += 1;
                    }
                }
            }

            if count == 2 {
                let n = self.normals[idx];
                let dx = pts[1][0] - pts[0][0];
                let dy = pts[1][1] - pts[0][1];
                // Flip if segment is opposite to Z x normal = (-n.y, n.x)
                if dx * (-n[1]) + dy * n[0] < 0.0 {
                    segs.push((pts[1], pts[0]));
                } else {
                    segs.push((pts[0], pts[1]));
                }
            }
        };

        for &idx in bucket {
            eval_tri(idx as usize);
        }
        for &idx in &self.tall_tris {
            eval_tri(idx as usize);
        }

        segs
    }
}

#[pymethods]
impl PreparedMesh {
    #[new]
    #[pyo3(signature = (verts, faces, consistent_winding = true))]
    fn new(
        verts: PyReadonlyArray2<'_, f32>,
        faces: PyReadonlyArray2<'_, u32>,
        consistent_winding: bool,
    ) -> PyResult<Self> {
        let v = extract_verts(&verts)?;
        let f = extract_faces(&faces, v.len())?;
        Ok(Self::from_raw(&v, &f, consistent_winding))
    }

    #[getter]
    fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    #[getter]
    fn z_bounds(&self) -> (f32, f32) {
        (self.mesh_zmin, self.mesh_zmax)
    }

    #[getter]
    fn consistent_winding(&self) -> bool {
        self.consistent_winding
    }
}

// ---------------------------------------------------------------------------
// EncodedLayer Output Class (matching slicer.model.contracts.EncodedLayer)
// ---------------------------------------------------------------------------

#[pyclass]
#[derive(Clone)]
pub struct EncodedLayer {
    #[pyo3(get)]
    pub layer_index: usize,
    #[pyo3(get)]
    pub z_mm: f32,
    /// `(x0, y0, width, height)` in full-plate pixel coordinates.
    #[pyo3(get)]
    pub crop: (i32, i32, usize, usize),
    data_zlib_raw: Vec<u8>,
    #[pyo3(get)]
    pub lit_px: usize,
    #[pyo3(get)]
    pub lit_area_px: f64,
    #[pyo3(get)]
    pub encoding: String,
    #[pyo3(get)]
    pub layer_height_mm: f32,
    #[pyo3(get)]
    pub exposure_s: Option<f32>,
}

#[pymethods]
impl EncodedLayer {
    #[getter]
    fn data_zlib<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.data_zlib_raw)
    }
}

// ---------------------------------------------------------------------------
// Scanline Rasterizer (Nonzero / Even-Odd + Sub-Row AA)
// ---------------------------------------------------------------------------

/// Rasterize oriented 2D pixel-space segments into `out` (`ch * cw` `u8`, `0..=255`).
///
/// Uses exact horizontal fractional edge coverage across `aa` vertical sub-rows per pixel.
pub(crate) fn rasterize_segments_to_u8(
    segs: &[([f32; 2], [f32; 2])],
    cw: usize,
    ch: usize,
    aa: usize,
    consistent_winding: bool,
    out: &mut [u8],
) {
    out.fill(0);
    if segs.is_empty() || cw == 0 || ch == 0 {
        return;
    }

    let aa = aa.max(1);
    let aa_f = aa as f32;
    let total_sub = ch * aa;
    let cw_f = cw as f32;

    // Collect all sub-row crossings `(sub_row, x_px, winding_weight)`.
    let mut crossings: Vec<(u32, f32, i8)> = Vec::with_capacity(segs.len() * 2);
    for &(p0, p1) in segs {
        let (x0, y0, x1, y1, w): (f32, f32, f32, f32, i8) = if p0[1] <= p1[1] {
            (p0[0], p0[1] * aa_f, p1[0], p1[1] * aa_f, 1)
        } else {
            (p1[0], p1[1] * aa_f, p0[0], p0[1] * aa_f, -1)
        };
        let dy = y1 - y0;
        if dy <= 1e-12 {
            continue;
        }
        let r_start = (y0 - 0.5).ceil().clamp(0.0, total_sub as f32) as usize;
        let r_end = (y1 - 0.5).ceil().clamp(0.0, total_sub as f32) as usize;
        if r_end <= r_start {
            continue;
        }
        let inv_dy = (x1 - x0) / dy;
        for sr in r_start..r_end {
            let x = x0 + ((sr as f32) + 0.5 - y0) * inv_dy;
            crossings.push((sr as u32, x, w));
        }
    }

    if crossings.is_empty() {
        return;
    }

    crossings.sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    });

    if aa == 1 {
        let mut idx = 0usize;
        let n = crossings.len();
        while idx < n {
            let row = crossings[idx].0 as usize;
            let row_off = row * cw;
            let mut end = idx + 1;
            while end < n && crossings[end].0 as usize == row {
                end += 1;
            }

            let mut winding: i32 = 0;
            let mut parity: usize = 0;
            for k in idx..(end - 1) {
                winding += crossings[k].2 as i32;
                parity += 1;
                let filled = if consistent_winding {
                    winding != 0
                } else {
                    (parity & 1) == 1
                };
                if filled {
                    let xa = crossings[k].1.clamp(0.0, cw_f);
                    let xb = crossings[k + 1].1.clamp(0.0, cw_f);
                    let ja = (xa - 0.5).ceil().clamp(0.0, cw_f) as usize;
                    let jb = (xb - 0.5).ceil().clamp(0.0, cw_f) as usize;
                    if jb > ja {
                        out[row_off + ja..row_off + jb].fill(255u8);
                    }
                }
            }
            idx = end;
        }
    } else {
        // Sub-row AA: accumulate fractional coverage per pixel row, then write once.
        let mut row_acc = vec![0.0f32; cw];
        let mut active_row: Option<usize> = None;
        let scale = 255.0 / aa_f;

        let flush_row = |r: usize, acc: &mut [f32], dst: &mut [u8]| {
            let off = r * cw;
            for c in 0..cw {
                let v = acc[c];
                if v > 0.0 {
                    dst[off + c] = (v * scale).round().clamp(0.0, 255.0) as u8;
                    acc[c] = 0.0;
                }
            }
        };

        let mut idx = 0usize;
        let n = crossings.len();
        while idx < n {
            let sub_row = crossings[idx].0 as usize;
            let pix_row = sub_row / aa;
            if let Some(prev_r) = active_row {
                if prev_r != pix_row {
                    flush_row(prev_r, &mut row_acc, out);
                    active_row = Some(pix_row);
                }
            } else {
                active_row = Some(pix_row);
            }

            let mut end = idx + 1;
            while end < n && crossings[end].0 as usize == sub_row {
                end += 1;
            }

            let mut winding: i32 = 0;
            let mut parity: usize = 0;
            for k in idx..(end - 1) {
                winding += crossings[k].2 as i32;
                parity += 1;
                let filled = if consistent_winding {
                    winding != 0
                } else {
                    (parity & 1) == 1
                };
                if !filled {
                    continue;
                }
                let xa = crossings[k].1.clamp(0.0, cw_f);
                let xb = crossings[k + 1].1.clamp(0.0, cw_f);
                if xb <= xa {
                    continue;
                }
                let ja = xa.floor() as usize;
                let jb = xb.floor() as usize;
                if ja == jb {
                    if ja < cw {
                        row_acc[ja] += xb - xa;
                    }
                } else {
                    if ja < cw {
                        row_acc[ja] += (ja as f32 + 1.0) - xa;
                    }
                    let mid_end = jb.min(cw);
                    for val in row_acc.iter_mut().take(mid_end).skip(ja + 1) {
                        *val += 1.0;
                    }
                    if jb < cw {
                        row_acc[jb] += xb - (jb as f32);
                    }
                }
            }
            idx = end;
        }

        if let Some(last_r) = active_row {
            flush_row(last_r, &mut row_acc, out);
        }
    }
}

// ---------------------------------------------------------------------------
// 2D Optical & Dimensional Post-Processing
// ---------------------------------------------------------------------------

/// Subtract parametric drain/vent holes from a layer crop buffer at height `z_mm`.
fn subtract_holes_inplace(
    img: &mut [u8],
    cw: usize,
    ch: usize,
    holes: &[HoleConfig],
    z_mm: f32,
    crop_origin_mm: (f32, f32),
    pixel_mm: (f32, f32),
) {
    if holes.is_empty() || cw == 0 || ch == 0 {
        return;
    }
    let (x_left, y_top) = crop_origin_mm;
    let (px, py) = pixel_mm;
    let aa_half = 0.5 * px.max(py).max(1e-4);

    for hole in holes {
        let (z0, z1) = hole.z_bounds();
        if z_mm < z0 || z_mm > z1 {
            continue;
        }
        let (x0, x1, y0, y1) = hole.xy_bounds();
        let c0 = (((x0 - x_left) / px).floor() as isize - 1).clamp(0, cw as isize) as usize;
        let c1 = (((x1 - x_left) / px).ceil() as isize + 1).clamp(0, cw as isize) as usize;
        let r0 = (((y_top - y1) / py).floor() as isize - 1).clamp(0, ch as isize) as usize;
        let r1 = (((y_top - y0) / py).ceil() as isize + 1).clamp(0, ch as isize) as usize;
        if c1 <= c0 || r1 <= r0 {
            continue;
        }
        for r in r0..r1 {
            let y_mm = y_top - (r as f32 + 0.5) * py;
            let row_off = r * cw;
            for c in c0..c1 {
                let x_mm = x_left + (c as f32 + 0.5) * px;
                let d = hole.sdf(x_mm, y_mm, z_mm);
                if d < aa_half {
                    let cov = ((-d / (2.0 * aa_half)) + 0.5).clamp(0.0, 1.0);
                    let sub_val = (cov * 255.0).round() as u8;
                    img[row_off + c] = img[row_off + c].saturating_sub(sub_val);
                }
            }
        }
    }
}

/// Apply XY/Bottom morphological tolerance compensation (`a` outer contour, `b` inner holes).
///
/// Positive mm expands cured material; negative mm erodes cured material.
/// Uses exact $O(W \cdot H)$ 2D Euclidean Distance Transform for arbitrary sub-pixel radii.
fn apply_tolerance_compensation(
    img: &mut [u8],
    cw: usize,
    ch: usize,
    tol_a_mm: f32,
    tol_b_mm: f32,
    pixel_mm: (f32, f32),
) {
    if (tol_a_mm.abs() < 1e-4 && tol_b_mm.abs() < 1e-4) || cw == 0 || ch == 0 {
        return;
    }
    let avg_px = 0.5 * (pixel_mm.0 + pixel_mm.1);
    if avg_px <= 1e-6 {
        return;
    }
    let ra = tol_a_mm / avg_px;
    let rb = if tol_b_mm.abs() >= 1e-4 {
        tol_b_mm / avg_px
    } else {
        ra
    };

    let n = cw * ch;
    let mut bin = vec![0u8; n];
    let mut any_lit = false;
    for i in 0..n {
        if img[i] > 127 {
            bin[i] = 1;
            any_lit = true;
        }
    }
    if !any_lit {
        return;
    }

    // Fast uniform path when outer and inner offsets are equal.
    if (ra - rb).abs() < 1e-3 {
        if ra > 0.0 {
            let d_out = edt_2d_sq(&bin, cw, ch, 1);
            for i in 0..n {
                if bin[i] == 0 {
                    let dist = d_out[i].sqrt();
                    let cov = (ra - dist + 0.5).clamp(0.0, 1.0);
                    let v = (cov * 255.0).round() as u8;
                    if v > img[i] {
                        img[i] = v;
                    }
                }
            }
        } else {
            let erode_r = -ra;
            let d_in = edt_2d_sq(&bin, cw, ch, 0);
            for i in 0..n {
                if bin[i] != 0 {
                    let dist = d_in[i].sqrt();
                    if dist <= erode_r + 0.5 {
                        let cov = (dist - erode_r + 0.5).clamp(0.0, 1.0);
                        let v = (cov * 255.0).round() as u8;
                        img[i] = img[i].min(v);
                    }
                }
            }
        }
        return;
    }

    // Dual A (outer boundary) / B (inner holes) compensation:
    // Flood-fill background from image border to classify exterior (2) vs inner holes (3).
    let mut bg_class = vec![0u8; n];
    let mut queue = VecDeque::with_capacity((cw + ch) * 2);
    for c in 0..cw {
        let top = c;
        let bot = (ch - 1) * cw + c;
        if bin[top] == 0 && bg_class[top] == 0 {
            bg_class[top] = 2;
            queue.push_back(top);
        }
        if bin[bot] == 0 && bg_class[bot] == 0 {
            bg_class[bot] = 2;
            queue.push_back(bot);
        }
    }
    for r in 1..ch.saturating_sub(1) {
        let l = r * cw;
        let ri = r * cw + (cw - 1);
        if bin[l] == 0 && bg_class[l] == 0 {
            bg_class[l] = 2;
            queue.push_back(l);
        }
        if bin[ri] == 0 && bg_class[ri] == 0 {
            bg_class[ri] = 2;
            queue.push_back(ri);
        }
    }
    while let Some(idx) = queue.pop_front() {
        let c = idx % cw;
        let r = idx / cw;
        let nbs = [
            if c > 0 { Some(idx - 1) } else { None },
            if c + 1 < cw { Some(idx + 1) } else { None },
            if r > 0 { Some(idx - cw) } else { None },
            if r + 1 < ch { Some(idx + cw) } else { None },
        ];
        for nb in nbs.into_iter().flatten() {
            if bin[nb] == 0 && bg_class[nb] == 0 {
                bg_class[nb] = 2;
                queue.push_back(nb);
            }
        }
    }
    for i in 0..n {
        if bin[i] == 0 && bg_class[i] == 0 {
            bg_class[i] = 3; // inner hole background
        }
    }

    let d_to_ext = edt_2d_sq(&bg_class, cw, ch, 2);
    let d_to_hole = edt_2d_sq(&bg_class, cw, ch, 3);
    let d_to_solid = edt_2d_sq(&bin, cw, ch, 1);

    for i in 0..n {
        if bin[i] != 0 {
            // Solid pixel: erode from exterior by -ra (if ra < 0) and from holes by -rb (if rb < 0).
            let mut keep = 1.0f32;
            if ra < 0.0 {
                let d = d_to_ext[i].sqrt();
                keep = keep.min((d + ra + 0.5).clamp(0.0, 1.0));
            }
            if rb < 0.0 {
                let d = d_to_hole[i].sqrt();
                keep = keep.min((d + rb + 0.5).clamp(0.0, 1.0));
            }
            let v = (keep * 255.0).round() as u8;
            img[i] = img[i].min(v);
        } else if bg_class[i] == 2 && ra > 0.0 {
            let d = d_to_solid[i].sqrt();
            let cov = (ra - d + 0.5).clamp(0.0, 1.0);
            img[i] = img[i].max((cov * 255.0).round() as u8);
        } else if bg_class[i] == 3 && rb > 0.0 {
            let d = d_to_solid[i].sqrt();
            let cov = (rb - d + 0.5).clamp(0.0, 1.0);
            img[i] = img[i].max((cov * 255.0).round() as u8);
        }
    }
}

/// Grey-level remapping: lifts intermediate anti-aliased pixels (`1..=254`)
/// into `[grey_level, 255]` while preserving `0` (off) and `255` (full on).
fn apply_grey_level(img: &mut [u8], grey_level: u8) {
    if grey_level == 0 {
        return;
    }
    let gl = grey_level as u32;
    let span = 255u32 - gl;
    let mut lut = [0u8; 256];
    lut[255] = 255;
    for (v, slot) in lut.iter_mut().enumerate().take(255).skip(1) {
        *slot = (gl + ((v as u32) * span + 127) / 255).min(255) as u8;
    }
    for p in img.iter_mut() {
        *p = lut[*p as usize];
    }
}

/// Separable Gaussian image blur with radius `blur_px` pixels.
fn apply_gaussian_blur(img: &mut [u8], cw: usize, ch: usize, blur_px: u32) {
    let r = blur_px as usize;
    if r == 0 || cw == 0 || ch == 0 {
        return;
    }
    let sigma = ((r as f32) * 0.5).max(0.5);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let klen = 2 * r + 1;
    let mut kernel = vec![0.0f32; klen];
    let mut ksum = 0.0f32;
    for (i, slot) in kernel.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f32;
        let w = (-d * d * inv_2s2).exp();
        *slot = w;
        ksum += w;
    }
    for slot in &mut kernel {
        *slot /= ksum;
    }

    let mut tmp = vec![0.0f32; cw * ch];
    // Horizontal pass
    for row in 0..ch {
        let off = row * cw;
        for col in 0..cw {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sc = (col as isize + ki as isize - r as isize).clamp(0, (cw - 1) as isize)
                    as usize;
                acc += (img[off + sc] as f32) * kw;
            }
            tmp[off + col] = acc;
        }
    }

    // Vertical pass
    for row in 0..ch {
        let off = row * cw;
        for col in 0..cw {
            let mut acc = 0.0f32;
            for (ki, &kw) in kernel.iter().enumerate() {
                let sr = (row as isize + ki as isize - r as isize).clamp(0, (ch - 1) as isize)
                    as usize;
                acc += tmp[sr * cw + col] * kw;
            }
            img[off + col] = acc.round().clamp(0.0, 255.0) as u8;
        }
    }
}

/// Apply optional mirror_x, mirror_y, and invert_mask in-place.
fn apply_mirror_invert(
    img: &mut [u8],
    cw: usize,
    ch: usize,
    mirror_x: bool,
    mirror_y: bool,
    invert_mask: bool,
) {
    if mirror_x {
        for r in 0..ch {
            img[r * cw..(r + 1) * cw].reverse();
        }
    }
    if mirror_y {
        for r in 0..(ch / 2) {
            let opp = ch - 1 - r;
            let (top, bot) = img.split_at_mut(opp * cw);
            top[r * cw..(r + 1) * cw].swap_with_slice(&mut bot[..cw]);
        }
    }
    if invert_mask {
        for p in img.iter_mut() {
            *p = 255 - *p;
        }
    }
}

// ---------------------------------------------------------------------------
// Input Extraction Helpers & Parallel `slice_layers`
// ---------------------------------------------------------------------------

struct SliceJobObject {
    mesh: PreparedMesh,
    hollow_sdf: Option<SparseSDF>,
    hollow_wall_mm: f32,
    hollow_mode: String,
    infill: Option<InfillConfig>,
    holes: Vec<HoleConfig>,
    negatives: Vec<PreparedMesh>,
}

impl SliceJobObject {
    fn has_modifiers(&self) -> bool {
        (self.hollow_sdf.is_some() && self.hollow_wall_mm > 0.0 && self.hollow_mode != "none")
            || !self.holes.is_empty()
            || !self.negatives.is_empty()
    }
}

struct SliceOptions {
    aa_level: usize,
    grey_level: u8,
    blur_px: u32,
    xy_tol_a_mm: f32,
    xy_tol_b_mm: f32,
    bottom_tol_a_mm: f32,
    bottom_tol_b_mm: f32,
    bottom_layer_count: usize,
    shrink_xyz: (f32, f32, f32),
    mirror_x: bool,
    mirror_y: bool,
    invert_mask: bool,
}

impl SliceOptions {
    fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let aa_level: usize = extract_field::<usize>(obj, "aa_level")?.unwrap_or(1).max(1);
        let grey_level: u8 = extract_field::<u8>(obj, "grey_level")?.unwrap_or(0);
        let blur_px: u32 = extract_field::<u32>(obj, "blur_px")?.unwrap_or(0);
        let xy_tol_a_mm: f32 = extract_field(obj, "xy_tol_a_mm")?.unwrap_or(0.0);
        let xy_tol_b_mm: f32 = extract_field(obj, "xy_tol_b_mm")?.unwrap_or(0.0);
        let bottom_tol_a_mm: f32 = extract_field(obj, "bottom_tol_a_mm")?.unwrap_or(0.0);
        let bottom_tol_b_mm: f32 = extract_field(obj, "bottom_tol_b_mm")?.unwrap_or(0.0);
        let bottom_layer_count: usize = extract_field(obj, "bottom_layer_count")?
            .or(extract_field(obj, "bottom_n")?)
            .unwrap_or(0);

        let shrink_raw: (f32, f32, f32) = extract_field(obj, "shrinkage_pct")?
            .or(extract_field(obj, "shrink_xyz")?)
            .unwrap_or((100.0, 100.0, 100.0));
        // Support both percentage (100.0 = 1.0x) and factor if <= 5.0
        let norm_s = |s: f32| -> f32 {
            if s <= 0.0 || !s.is_finite() {
                1.0
            } else if s > 5.0 {
                s / 100.0
            } else {
                s
            }
        };
        let shrink_xyz = (
            norm_s(shrink_raw.0),
            norm_s(shrink_raw.1),
            norm_s(shrink_raw.2),
        );

        let mirror_x: bool = extract_field(obj, "mirror_x")?.unwrap_or(false);
        let mirror_y: bool = extract_field(obj, "mirror_y")?.unwrap_or(false);
        let invert_mask: bool = extract_field(obj, "invert_mask")?.unwrap_or(false);

        Ok(Self {
            aa_level,
            grey_level,
            blur_px,
            xy_tol_a_mm,
            xy_tol_b_mm,
            bottom_tol_a_mm,
            bottom_tol_b_mm,
            bottom_layer_count,
            shrink_xyz,
            mirror_x,
            mirror_y,
            invert_mask,
        })
    }
}

fn parse_slice_object(item: &Bound<'_, PyAny>) -> PyResult<SliceJobObject> {
    // Allow passing PreparedMesh directly for simple slicing calls.
    if let Ok(pm) = item.downcast::<PreparedMesh>() {
        return Ok(SliceJobObject {
            mesh: pm.borrow().clone(),
            hollow_sdf: None,
            hollow_wall_mm: 0.0,
            hollow_mode: "none".to_string(),
            infill: None,
            holes: Vec::new(),
            negatives: Vec::new(),
        });
    }

    let consistent_winding: bool =
        extract_field(item, "consistent_winding")?.unwrap_or(true);

    let mut raw_vf: Option<(Vec<[f32; 3]>, Vec<[u32; 3]>)> = None;
    let mesh = if let Some(mesh_obj) = extract_field_any(item, "mesh")? {
        mesh_obj
            .downcast::<PreparedMesh>()
            .map_err(|_| PyValueError::new_err("`mesh` must be a PreparedMesh instance"))?
            .borrow()
            .clone()
    } else {
        let verts_obj = extract_field_any(item, "verts")?.ok_or_else(|| {
            PyValueError::new_err("SliceInput must provide `mesh` (PreparedMesh) or `verts`/`faces`")
        })?;
        let faces_obj = extract_field_any(item, "faces")?.ok_or_else(|| {
            PyValueError::new_err("SliceInput must provide `faces` alongside `verts`")
        })?;
        let verts_arr: PyReadonlyArray2<'_, f32> = verts_obj.extract()?;
        let faces_arr: PyReadonlyArray2<'_, u32> = faces_obj.extract()?;
        let v = extract_verts(&verts_arr)?;
        let f = extract_faces(&faces_arr, v.len())?;
        let pm = PreparedMesh::from_raw(&v, &f, consistent_winding);
        raw_vf = Some((v, f));
        pm
    };

    let hollow_wall_mm: f32 = extract_field(item, "hollow_wall_mm")?.unwrap_or(0.0);
    let hollow_mode: String = extract_field::<String>(item, "hollow_mode")?
        .unwrap_or_else(|| "none".to_string())
        .to_ascii_lowercase();

    let mut hollow_sdf = if let Some(sdf_obj) = extract_field_any(item, "hollow_sdf")? {
        Some(
            sdf_obj
                .downcast::<SparseSDF>()
                .map_err(|_| PyValueError::new_err("`hollow_sdf` must be a SparseSDF instance"))?
                .borrow()
                .clone(),
        )
    } else {
        None
    };

    if hollow_sdf.is_none() && hollow_wall_mm > 0.0 && hollow_mode != "none" {
        if let Some((ref v, ref f)) = raw_vf {
            let sdf = SparseSDF::from_raw(v, f, 0.25, 256).map_err(PyValueError::new_err)?;
            hollow_sdf = Some(sdf);
        }
    }

    let infill = if let Some(inf_obj) = extract_field_any(item, "infill")? {
        Some(InfillConfig::from_py(&inf_obj)?)
    } else {
        None
    };

    let mut holes = Vec::new();
    if let Some(holes_obj) = extract_field_any(item, "holes")? {
        for h in holes_obj.try_iter()? {
            holes.push(HoleConfig::from_py(&h?)?);
        }
    }

    let mut negatives = Vec::new();
    if let Some(negs_obj) = extract_field_any(item, "negatives")? {
        for neg_res in negs_obj.try_iter()? {
            let neg = neg_res?;
            if let Ok(pm) = neg.downcast::<PreparedMesh>() {
                negatives.push(pm.borrow().clone());
            } else if let Ok((v_arr, f_arr)) =
                neg.extract::<(PyReadonlyArray2<'_, f32>, PyReadonlyArray2<'_, u32>)>()
            {
                let v = extract_verts(&v_arr)?;
                let f = extract_faces(&f_arr, v.len())?;
                if !f.is_empty() {
                    negatives.push(PreparedMesh::from_raw(&v, &f, true));
                }
            }
        }
    }

    Ok(SliceJobObject {
        mesh,
        hollow_sdf,
        hollow_wall_mm,
        hollow_mode,
        infill,
        holes,
        negatives,
    })
}

/// Tight-crop a `(ch, cw)` layer buffer and encode with RLE+zlib.
fn tight_crop_and_encode(
    img: &[u8],
    global_crop: (i32, i32, usize, usize),
    layer_index: usize,
    z_mm: f32,
    layer_height_mm: f32,
) -> EncodedLayer {
    let (gx0, gy0, gw, gh) = global_crop;
    let mut min_x = gw;
    let mut min_y = gh;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut lit_px = 0usize;
    let mut sum_val = 0u64;

    for r in 0..gh {
        let row = r * gw;
        for c in 0..gw {
            let v = img[row + c];
            if v != 0 {
                sum_val += v as u64;
                if v > 127 {
                    lit_px += 1;
                }
                if c < min_x {
                    min_x = c;
                }
                if c > max_x {
                    max_x = c;
                }
                if r < min_y {
                    min_y = r;
                }
                if r > max_y {
                    max_y = r;
                }
            }
        }
    }

    if sum_val == 0 {
        return EncodedLayer {
            layer_index,
            z_mm,
            crop: (gx0, gy0, 0, 0),
            data_zlib_raw: Vec::new(),
            lit_px: 0,
            lit_area_px: 0.0,
            encoding: "rle_u8_zlib".to_string(),
            layer_height_mm,
            exposure_s: None,
        };
    }

    let tw = max_x - min_x + 1;
    let th = max_y - min_y + 1;
    let mut tight = Vec::with_capacity(tw * th);
    for r in min_y..=max_y {
        let start = r * gw + min_x;
        tight.extend_from_slice(&img[start..start + tw]);
    }
    let data_zlib_raw = encode_layer_rle_zlib(&tight, th as u32, tw as u32);

    EncodedLayer {
        layer_index,
        z_mm,
        crop: (gx0 + min_x as i32, gy0 + min_y as i32, tw, th),
        data_zlib_raw,
        lit_px,
        lit_area_px: (sum_val as f64) / 255.0,
        encoding: "rle_u8_zlib".to_string(),
        layer_height_mm,
        exposure_s: None,
    }
}

/// Slice a single layer `layer_index` at height `z_mm`.
#[allow(clippy::too_many_arguments)]
fn slice_single_layer(
    layer_index: usize,
    z_mm: f32,
    layer_height_mm: f32,
    objects: &[SliceJobObject],
    res_xy: (u32, u32),
    pixel_mm: (f32, f32),
    crop: (i32, i32, usize, usize),
    opts: &SliceOptions,
) -> EncodedLayer {
    let (cx0, cy0, cw, ch) = crop;
    let half_w = (res_xy.0 as f32) * 0.5;
    let half_h = (res_xy.1 as f32) * 0.5;
    let (px_mm, py_mm) = pixel_mm;
    let (sx, sy, sz) = opts.shrink_xyz;
    let z_query = z_mm / sz;

    let crop_origin_mm = (
        (cx0 as f32 - half_w) * px_mm,
        (half_h - cy0 as f32) * py_mm,
    );

    let to_px = |segs_mm: Vec<([f32; 2], [f32; 2])>| -> Vec<([f32; 2], [f32; 2])> {
        segs_mm
            .into_iter()
            .map(|(a, b)| {
                (
                    [
                        (a[0] * sx) / px_mm + half_w - cx0 as f32,
                        half_h - (a[1] * sy) / py_mm - cy0 as f32,
                    ],
                    [
                        (b[0] * sx) / px_mm + half_w - cx0 as f32,
                        half_h - (b[1] * sy) / py_mm - cy0 as f32,
                    ],
                )
            })
            .collect()
    };

    let mut plate = vec![0u8; cw * ch];
    let mut obj_buf = vec![0u8; cw * ch];
    let mut neg_buf = vec![0u8; cw * ch];

    // Group unmodified consistent-winding meshes together so overlapping shells union via winding.
    let mut plain_nz_segs: Vec<([f32; 2], [f32; 2])> = Vec::new();
    let mut plain_eo_indices: Vec<usize> = Vec::new();
    let mut mod_indices: Vec<usize> = Vec::new();

    for (idx, obj) in objects.iter().enumerate() {
        if obj.has_modifiers() {
            mod_indices.push(idx);
        } else if obj.mesh.consistent_winding {
            let segs = obj.mesh.section_segments(z_query);
            if !segs.is_empty() {
                plain_nz_segs.extend(to_px(segs));
            }
        } else {
            plain_eo_indices.push(idx);
        }
    }

    if !plain_nz_segs.is_empty() {
        rasterize_segments_to_u8(&plain_nz_segs, cw, ch, opts.aa_level, true, &mut plate);
    }

    for idx in plain_eo_indices {
        let segs = objects[idx].mesh.section_segments(z_query);
        if segs.is_empty() {
            continue;
        }
        let segs_px = to_px(segs);
        rasterize_segments_to_u8(&segs_px, cw, ch, opts.aa_level, false, &mut obj_buf);
        for (dst, &src) in plate.iter_mut().zip(obj_buf.iter()) {
            if src > *dst {
                *dst = src;
            }
        }
    }

    for idx in mod_indices {
        let obj = &objects[idx];
        let segs = obj.mesh.section_segments(z_query);
        let has_segs = !segs.is_empty();
        if has_segs {
            let segs_px = to_px(segs);
            rasterize_segments_to_u8(
                &segs_px,
                cw,
                ch,
                opts.aa_level,
                obj.mesh.consistent_winding,
                &mut obj_buf,
            );
        } else {
            obj_buf.fill(0);
        }

        if let Some(ref sdf) = obj.hollow_sdf {
            if obj.hollow_wall_mm > 0.0 && obj.hollow_mode != "none" {
                let adj_origin = (crop_origin_mm.0 / sx, crop_origin_mm.1 / sy);
                let adj_px = (px_mm / sx, py_mm / sy);
                if obj.hollow_mode == "outer" {
                    let shell = sdf.eval_outer_shell_buf(
                        z_query,
                        obj.hollow_wall_mm,
                        adj_origin,
                        adj_px,
                        cw,
                        ch,
                    );
                    for (dst, &s) in obj_buf.iter_mut().zip(shell.iter()) {
                        if s > *dst {
                            *dst = s;
                        }
                    }
                }
                let cavity = sdf.eval_hollow_slice_buf(
                    z_query,
                    obj.hollow_wall_mm,
                    &obj.hollow_mode,
                    obj.infill.as_ref(),
                    adj_origin,
                    adj_px,
                    cw,
                    ch,
                );
                for (dst, &cav) in obj_buf.iter_mut().zip(cavity.iter()) {
                    *dst = dst.saturating_sub(cav);
                }
            }
        }

        for neg in &obj.negatives {
            let nsegs = neg.section_segments(z_query);
            if nsegs.is_empty() {
                continue;
            }
            let nsegs_px = to_px(nsegs);
            rasterize_segments_to_u8(
                &nsegs_px,
                cw,
                ch,
                opts.aa_level,
                neg.consistent_winding,
                &mut neg_buf,
            );
            for (dst, &nv) in obj_buf.iter_mut().zip(neg_buf.iter()) {
                *dst = dst.saturating_sub(nv);
            }
        }

        if !obj.holes.is_empty() {
            let adj_origin = (crop_origin_mm.0 / sx, crop_origin_mm.1 / sy);
            let adj_px = (px_mm / sx, py_mm / sy);
            subtract_holes_inplace(&mut obj_buf, cw, ch, &obj.holes, z_query, adj_origin, adj_px);
        }

        for (dst, &src) in plate.iter_mut().zip(obj_buf.iter()) {
            if src > *dst {
                *dst = src;
            }
        }
    }

    // Optical & dimensional compensation post-processing
    let is_bottom = layer_index < opts.bottom_layer_count;
    let (tol_a, tol_b) =
        if is_bottom && (opts.bottom_tol_a_mm.abs() > 1e-4 || opts.bottom_tol_b_mm.abs() > 1e-4) {
            (opts.bottom_tol_a_mm, opts.bottom_tol_b_mm)
        } else {
            (opts.xy_tol_a_mm, opts.xy_tol_b_mm)
        };
    apply_tolerance_compensation(&mut plate, cw, ch, tol_a, tol_b, pixel_mm);
    apply_grey_level(&mut plate, opts.grey_level);
    apply_gaussian_blur(&mut plate, cw, ch, opts.blur_px);
    apply_mirror_invert(
        &mut plate,
        cw,
        ch,
        opts.mirror_x,
        opts.mirror_y,
        opts.invert_mask,
    );

    tight_crop_and_encode(&plate, crop, layer_index, z_mm, layer_height_mm)
}

/// Slice a list of `SliceInput` (or `PreparedMesh`) objects across arbitrary `z_heights`
/// in parallel using Rayon, returning tight-crop RLE+zlib `EncodedLayer`s.
#[pyfunction]
#[pyo3(signature = (meshes, z_heights, res_xy, pixel_mm, crop, opts, progress_cb = None, cancel_flag = None))]
#[allow(clippy::too_many_arguments)]
pub fn slice_layers<'py>(
    py: Python<'py>,
    meshes: &Bound<'py, PyAny>,
    z_heights: PyReadonlyArray1<'py, f32>,
    res_xy: (u32, u32),
    pixel_mm: (f32, f32),
    crop: (i32, i32, usize, usize),
    opts: &Bound<'py, PyAny>,
    progress_cb: Option<Bound<'py, PyAny>>,
    cancel_flag: Option<Bound<'py, PyAny>>,
) -> PyResult<Vec<EncodedLayer>> {
    let zs: Vec<f32> = z_heights.as_array().iter().copied().collect();
    let n_layers = zs.len();
    if n_layers == 0 {
        return Ok(Vec::new());
    }
    if crop.2 == 0 || crop.3 == 0 {
        return Err(PyValueError::new_err("crop width and height must be > 0"));
    }
    if pixel_mm.0 <= 0.0 || pixel_mm.1 <= 0.0 {
        return Err(PyValueError::new_err("pixel_mm must be positive"));
    }

    let parsed_opts = SliceOptions::from_py(opts)?;
    let mut objects = Vec::new();
    for item in meshes.try_iter()? {
        objects.push(parse_slice_object(&item?)?);
    }

    // Derive per-layer height from consecutive z_heights (supports multi-parameter Z-ranges).
    let layer_heights: Vec<f32> = (0..n_layers)
        .map(|i| {
            if n_layers == 1 {
                (zs[0] * 2.0).max(0.01)
            } else if i == 0 {
                (zs[1] - zs[0]).max(0.005)
            } else {
                (zs[i] - zs[i - 1]).max(0.005)
            }
        })
        .collect();

    let chunk_size = (n_layers / 16).clamp(4, 32);
    let mut results: Vec<EncodedLayer> = Vec::with_capacity(n_layers);
    let mut start = 0usize;

    while start < n_layers {
        if check_cancel(&cancel_flag)? {
            return Err(PyRuntimeError::new_err("SliceCancelled"));
        }
        let end = (start + chunk_size).min(n_layers);

        let chunk_out: Vec<EncodedLayer> = py.allow_threads(|| {
            (start..end)
                .into_par_iter()
                .map(|i| {
                    slice_single_layer(
                        i,
                        zs[i],
                        layer_heights[i],
                        &objects,
                        res_xy,
                        pixel_mm,
                        crop,
                        &parsed_opts,
                    )
                })
                .collect()
        });
        results.extend(chunk_out);
        start = end;

        if let Some(ref cb) = progress_cb {
            let frac = (start as f64) / (n_layers as f64);
            let msg = format!("Slicing layer {start}/{n_layers}");
            cb.call1((frac, msg))?;
        }
    }

    Ok(results)
}
