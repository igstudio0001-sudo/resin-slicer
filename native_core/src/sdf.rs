//! Memory-capped (<=256 MB) 8x8x8 sparse brick Signed Distance Field (SDF):
//! - Slice-consistent 3D voxelization + exact linear-time Felzenszwalb 3D EDT
//! - Sparse 8x8x8 brick compression discarding far-exterior empty bricks
//! - Hollow slice mask evaluation (`inner` / `outer`) + procedural 3D infill (`grid`, `hive`, `scaffold`)
//! - Watertight Surface Nets hollow mesh baking
//! - Enclosed cavity & downward suction-cup detection with drain-hole venting

use std::collections::{HashMap, VecDeque};

use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray2, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::raster::{rasterize_segments_to_u8, PreparedMesh};
use crate::{extract_faces, extract_field, extract_verts};

const BRICK_DIM: usize = 8;
const BRICK_VOXELS: usize = BRICK_DIM * BRICK_DIM * BRICK_DIM; // 512 f32s = 2 KB
const INF_DIST_SQ: f32 = 1.0e20;

// ---------------------------------------------------------------------------
// Shared Exact Linear-Time 1D / 2D Euclidean Distance Transform
// ---------------------------------------------------------------------------

/// Felzenszwalb & Huttenlocher exact $O(N)$ 1D squared Euclidean distance transform.
///
/// `v` must have length `>= f.len()`, `z` must have length `>= f.len() + 1`.
pub(crate) fn edt_1d_sq(f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    if n == 0 {
        return;
    }

    let mut k: usize = 0;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;

    for q in 1..n {
        if f[q] >= INF_DIST_SQ * 0.5 {
            continue;
        }
        if k == 0 && f[v[0]] >= INF_DIST_SQ * 0.5 {
            v[0] = q;
            z[0] = f32::NEG_INFINITY;
            z[1] = f32::INFINITY;
            continue;
        }
        let qf = q as f32;
        loop {
            let vk = v[k] as f32;
            let s = ((f[q] + qf * qf) - (f[v[k]] + vk * vk)) / (2.0 * (qf - vk));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    z[0] = f32::NEG_INFINITY;
                    z[1] = f32::INFINITY;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }

    if f[v[0]] >= INF_DIST_SQ * 0.5 {
        out.fill(INF_DIST_SQ);
        return;
    }

    let mut cur = 0usize;
    for q in 0..n {
        let qf = q as f32;
        while z[cur + 1] < qf {
            cur += 1;
        }
        let d = qf - (v[cur] as f32);
        out[q] = d * d + f[v[cur]];
    }
}

/// Exact 2D squared Euclidean distance to the nearest pixel with `mask[i] == target_val`.
pub(crate) fn edt_2d_sq(mask: &[u8], w: usize, h: usize, target_val: u8) -> Vec<f32> {
    let n = w * h;
    if n == 0 {
        return Vec::new();
    }

    let mut tmp = vec![INF_DIST_SQ; n];
    let mut out = vec![INF_DIST_SQ; n];
    let max_dim = w.max(h);
    let mut f_buf = vec![0.0f32; max_dim];
    let mut o_buf = vec![0.0f32; max_dim];
    let mut v_buf = vec![0usize; max_dim];
    let mut z_buf = vec![0.0f32; max_dim + 1];

    // Pass 1: along X (rows)
    for r in 0..h {
        let row_off = r * w;
        for c in 0..w {
            f_buf[c] = if mask[row_off + c] == target_val {
                0.0
            } else {
                INF_DIST_SQ
            };
        }
        edt_1d_sq(&f_buf[..w], &mut o_buf[..w], &mut v_buf, &mut z_buf);
        tmp[row_off..row_off + w].copy_from_slice(&o_buf[..w]);
    }

    // Pass 2: along Y (columns)
    for c in 0..w {
        for r in 0..h {
            f_buf[r] = tmp[r * w + c];
        }
        edt_1d_sq(&f_buf[..h], &mut o_buf[..h], &mut v_buf, &mut z_buf);
        for r in 0..h {
            out[r * w + c] = o_buf[r];
        }
    }

    out
}

/// Exact 3D squared EDT in-place over a flat `(nz, ny, nx)` volume (Rayon-parallel).
fn edt_3d_sq_inplace(vol: &mut [f32], nx: usize, ny: usize, nz: usize) {
    let slice_len = nx * ny;
    if slice_len == 0 || nz == 0 {
        return;
    }

    // Pass 1 (X) and Pass 2 (Y) per Z slice in parallel.
    vol.par_chunks_mut(slice_len).for_each(|slice| {
        let max_xy = nx.max(ny);
        let mut f_buf = vec![0.0f32; max_xy];
        let mut o_buf = vec![0.0f32; max_xy];
        let mut v_buf = vec![0usize; max_xy];
        let mut z_buf = vec![0.0f32; max_xy + 1];

        for r in 0..ny {
            let off = r * nx;
            f_buf[..nx].copy_from_slice(&slice[off..off + nx]);
            edt_1d_sq(&f_buf[..nx], &mut o_buf[..nx], &mut v_buf, &mut z_buf);
            slice[off..off + nx].copy_from_slice(&o_buf[..nx]);
        }

        for c in 0..nx {
            for r in 0..ny {
                f_buf[r] = slice[r * nx + c];
            }
            edt_1d_sq(&f_buf[..ny], &mut o_buf[..ny], &mut v_buf, &mut z_buf);
            for r in 0..ny {
                slice[r * nx + c] = o_buf[r];
            }
        }
    });

    // Pass 3 (Z) across rows (ny) in parallel, collecting columns into scratch.
    let z_pass_rows: Vec<Vec<f32>> = (0..ny)
        .into_par_iter()
        .map(|r| {
            let mut row_out = vec![0.0f32; nz * nx];
            let mut f_buf = vec![0.0f32; nz];
            let mut o_buf = vec![0.0f32; nz];
            let mut v_buf = vec![0usize; nz];
            let mut z_buf = vec![0.0f32; nz + 1];
            let row_off = r * nx;
            for c in 0..nx {
                for k in 0..nz {
                    f_buf[k] = vol[k * slice_len + row_off + c];
                }
                edt_1d_sq(&f_buf, &mut o_buf, &mut v_buf, &mut z_buf);
                for k in 0..nz {
                    row_out[k * nx + c] = o_buf[k];
                }
            }
            row_out
        })
        .collect();

    for (r, row_out) in z_pass_rows.into_iter().enumerate() {
        let row_off = r * nx;
        for k in 0..nz {
            let dst = k * slice_len + row_off;
            let src = k * nx;
            vol[dst..dst + nx].copy_from_slice(&row_out[src..src + nx]);
        }
    }
}

// ---------------------------------------------------------------------------
// Infill & Drain Hole Configurations (matching slicer.engine.contracts)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum InfillPattern {
    None,
    Grid,
    Hive,
    Scaffold,
}

#[derive(Clone, Debug)]
pub(crate) struct InfillConfig {
    pub pattern: InfillPattern,
    pub density_pct: f32,
    pub wall_mm: f32,
    pub cell_mm: f32,
    pub cos_a: f32,
    pub sin_a: f32,
}

impl InfillConfig {
    pub(crate) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        let pat_str: String = extract_field(obj, "pattern")?.unwrap_or_else(|| "none".to_string());
        let pattern = match pat_str.to_ascii_lowercase().as_str() {
            "grid" => InfillPattern::Grid,
            "hive" | "hex" | "honeycomb" => InfillPattern::Hive,
            "scaffold" | "gyroid" | "octet" | "lattice" => InfillPattern::Scaffold,
            _ => InfillPattern::None,
        };
        let density_pct: f32 = extract_field(obj, "density_pct")?.unwrap_or(20.0);
        let wall_mm: f32 = extract_field::<f32>(obj, "wall_mm")?.unwrap_or(0.8).max(0.2);
        let cell_mm_raw: f32 = extract_field::<f32>(obj, "cell_mm")?.unwrap_or(4.0);
        let cell_mm = if cell_mm_raw > 0.2 {
            cell_mm_raw
        } else {
            let d = (density_pct / 100.0).clamp(0.05, 0.95);
            (wall_mm / d).max(wall_mm * 1.5)
        };
        let angle_deg: f32 = extract_field(obj, "angle_deg")?.unwrap_or(0.0);
        let rad = angle_deg.to_radians();
        Ok(Self {
            pattern,
            density_pct,
            wall_mm,
            cell_mm,
            cos_a: rad.cos(),
            sin_a: rad.sin(),
        })
    }

    /// Signed distance to procedural infill struts in mm (<= 0 means solid infill strut).
    #[inline]
    pub(crate) fn sdf(&self, x: f32, y: f32, z: f32) -> f32 {
        if self.pattern == InfillPattern::None || self.density_pct <= 0.0 {
            return f32::INFINITY;
        }
        let rx = x * self.cos_a - y * self.sin_a;
        let ry = x * self.sin_a + y * self.cos_a;
        let hw = 0.5 * self.wall_mm;
        let p = self.cell_mm.max(self.wall_mm * 1.25);

        match self.pattern {
            InfillPattern::None => f32::INFINITY,
            InfillPattern::Grid => {
                let dx = wrap_sym(rx, p).abs();
                let dy = wrap_sym(ry, p).abs();
                dx.min(dy) - hw
            }
            InfillPattern::Hive => {
                // Exact 2D honeycomb hexagonal cell edge distance.
                let s = p / 1.732_050_8; // hex circumradius so flat-to-flat spacing == p
                let hx = rx / s;
                let hy = ry / s;
                // Axial hex coordinates (pointy-top)
                let q = (1.732_050_8 / 3.0) * hx - (1.0 / 3.0) * hy;
                let r = (2.0 / 3.0) * hy;
                let t = -q - r;

                let mut rq = q.round();
                let mut rr = r.round();
                let rt = t.round();
                let dq = (rq - q).abs();
                let dr = (rr - r).abs();
                let dt = (rt - t).abs();
                if dq > dr && dq > dt {
                    rq = -rr - rt;
                } else if dr > dt {
                    rr = -rq - rt;
                }

                // Hex center in normalized space
                let cx = 1.732_050_8 * (rq + rr * 0.5);
                let cy = 1.5 * rr;
                let lx = (hx - cx).abs();
                let ly = (hy - cy).abs();
                // Distance from center along hex boundary normal (inradius = sqrt(3)/2)
                let apothem = (lx).max(0.5 * lx + 0.866_025_4 * ly);
                let dist_to_wall = (0.866_025_4 - apothem).abs() * s;
                dist_to_wall - hw
            }
            InfillPattern::Scaffold => {
                // 3D diagonal cross-truss lattice (resin drains freely through open cells).
                let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
                let u1 = wrap_sym((rx + z) * inv_s2, p);
                let v1 = wrap_sym((ry + z) * inv_s2, p);
                let u2 = wrap_sym((rx - z) * inv_s2, p);
                let v2 = wrap_sym((ry - z) * inv_s2, p);
                let d1 = (u1 * u1 + v1 * v1).sqrt();
                let d2 = (u2 * u2 + v2 * v2).sqrt();
                let d3 = (u1 * u1 + v2 * v2).sqrt();
                let d4 = (u2 * u2 + v1 * v1).sqrt();
                d1.min(d2).min(d3).min(d4) - hw
            }
        }
    }
}

#[inline]
fn wrap_sym(val: f32, period: f32) -> f32 {
    let m = val.rem_euclid(period);
    if m > 0.5 * period {
        m - period
    } else {
        m
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HoleShape {
    Circle,
    Hexagon,
    Square,
}

#[derive(Clone, Debug)]
pub(crate) struct HoleConfig {
    pub a: [f32; 3],
    pub axis: [f32; 3], // unit vector along hole depth
    pub u: [f32; 3],    // orthonormal tangent 1
    pub v: [f32; 3],    // orthonormal tangent 2
    pub depth: f32,
    pub radius: f32,
    pub shape: HoleShape,
}

impl HoleConfig {
    pub(crate) fn from_py(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        // Support both HoleSpec dataclass/dict (pos_xyz, normal_xyz, diameter_mm, depth_mm, shape)
        // and legacy tuple `(a_xyz, b_xyz, radius)`.
        if let Ok((a, b, r)) = obj.extract::<([f32; 3], [f32; 3], f32)>() {
            return Ok(Self::from_segment(a, b, r, HoleShape::Circle));
        }

        let pos: [f32; 3] = extract_field(obj, "pos_xyz")?.unwrap_or([0.0, 0.0, 0.0]);
        let normal: [f32; 3] = extract_field(obj, "normal_xyz")?.unwrap_or([0.0, 0.0, -1.0]);
        let diameter: f32 = extract_field(obj, "diameter_mm")?.unwrap_or(3.0);
        let depth: f32 = extract_field(obj, "depth_mm")?.unwrap_or(5.0);
        let shape_str: String = extract_field(obj, "shape")?.unwrap_or_else(|| "circle".to_string());
        let shape = match shape_str.to_ascii_lowercase().as_str() {
            "hexagon" | "hex" => HoleShape::Hexagon,
            "square" | "rect" => HoleShape::Square,
            _ => HoleShape::Circle,
        };

        // Hole drills inward along -normal (starting slightly outside surface for clean punch).
        let nlen = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        let dir = if nlen > 1e-6 {
            [-normal[0] / nlen, -normal[1] / nlen, -normal[2] / nlen]
        } else {
            [0.0, 0.0, 1.0]
        };
        let pad = 0.25f32;
        let a = [
            pos[0] - dir[0] * pad,
            pos[1] - dir[1] * pad,
            pos[2] - dir[2] * pad,
        ];
        let b = [
            pos[0] + dir[0] * depth,
            pos[1] + dir[1] * depth,
            pos[2] + dir[2] * depth,
        ];
        Ok(Self::from_segment(a, b, 0.5 * diameter.max(0.1), shape))
    }

    fn from_segment(a: [f32; 3], b: [f32; 3], radius: f32, shape: HoleShape) -> Self {
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let dz = b[2] - a[2];
        let depth = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-4);
        let axis = [dx / depth, dy / depth, dz / depth];
        let up = if axis[2].abs() < 0.9 {
            [0.0, 0.0, 1.0]
        } else {
            [1.0, 0.0, 0.0]
        };
        let ux = axis[1] * up[2] - axis[2] * up[1];
        let uy = axis[2] * up[0] - axis[0] * up[2];
        let uz = axis[0] * up[1] - axis[1] * up[0];
        let ulen = (ux * ux + uy * uy + uz * uz).sqrt().max(1e-6);
        let u = [ux / ulen, uy / ulen, uz / ulen];
        let v = [
            axis[1] * u[2] - axis[2] * u[1],
            axis[2] * u[0] - axis[0] * u[2],
            axis[0] * u[1] - axis[1] * u[0],
        ];
        Self {
            a,
            axis,
            u,
            v,
            depth,
            radius,
            shape,
        }
    }

    /// Signed distance to the hole prism in mm (<= 0 means inside hole volume).
    #[inline]
    pub(crate) fn sdf(&self, x: f32, y: f32, z: f32) -> f32 {
        let px = x - self.a[0];
        let py = y - self.a[1];
        let pz = z - self.a[2];
        let t = px * self.axis[0] + py * self.axis[1] + pz * self.axis[2];
        let axial_dist = if t < 0.0 {
            -t
        } else if t > self.depth {
            t - self.depth
        } else {
            0.0
        };

        let lu = px * self.u[0] + py * self.u[1] + pz * self.u[2];
        let lv = px * self.v[0] + py * self.v[1] + pz * self.v[2];
        let radial_dist = match self.shape {
            HoleShape::Circle => (lu * lu + lv * lv).sqrt() - self.radius,
            HoleShape::Square => lu.abs().max(lv.abs()) - self.radius,
            HoleShape::Hexagon => {
                let ax = lu.abs();
                let ay = lv.abs();
                ax.max(0.5 * ax + 0.866_025_4 * ay) - self.radius * 0.866_025_4
            }
        };

        if axial_dist > 0.0 && radial_dist > 0.0 {
            (axial_dist * axial_dist + radial_dist * radial_dist).sqrt()
        } else {
            axial_dist.max(radial_dist)
        }
    }

    #[inline]
    pub(crate) fn z_bounds(&self) -> (f32, f32) {
        let z0 = self.a[2];
        let z1 = self.a[2] + self.axis[2] * self.depth;
        (z0.min(z1) - self.radius, z0.max(z1) + self.radius)
    }

    #[inline]
    pub(crate) fn xy_bounds(&self) -> (f32, f32, f32, f32) {
        let x0 = self.a[0];
        let x1 = self.a[0] + self.axis[0] * self.depth;
        let y0 = self.a[1];
        let y1 = self.a[1] + self.axis[1] * self.depth;
        (
            x0.min(x1) - self.radius,
            x0.max(x1) + self.radius,
            y0.min(y1) - self.radius,
            y0.max(y1) + self.radius,
        )
    }
}

// ---------------------------------------------------------------------------
// Suction Cup / Enclosed Cavity Report
// ---------------------------------------------------------------------------

#[pyclass]
#[derive(Clone, Debug)]
pub struct SuctionCupReport {
    #[pyo3(get)]
    pub z_start_mm: f32,
    #[pyo3(get)]
    pub z_end_mm: f32,
    #[pyo3(get)]
    pub layer_start: usize,
    #[pyo3(get)]
    pub layer_end: usize,
    #[pyo3(get)]
    pub centroid_xyz_mm: (f32, f32, f32),
    #[pyo3(get)]
    pub max_area_mm2: f32,
    #[pyo3(get)]
    pub volume_ml: f32,
    #[pyo3(get)]
    pub is_vented: bool,
    #[pyo3(get)]
    pub severity: String,
    #[pyo3(get)]
    pub id: String,
}

// ---------------------------------------------------------------------------
// Sparse 8x8x8 Brick Voxel SDF
// ---------------------------------------------------------------------------

#[pyclass]
#[derive(Clone)]
pub struct SparseSDF {
    origin: [f32; 3],
    voxel_mm: f32,
    dims: [usize; 3],
    brick_dims: [usize; 3],
    /// `-1` means unallocated far-exterior brick (distance >= `bg_dist_mm`).
    brick_index: Vec<i32>,
    /// Allocated 8x8x8 bricks (each 512 f32s = 2 KB).
    bricks: Vec<[f32; BRICK_VOXELS]>,
    bg_dist_mm: f32,
}

impl SparseSDF {
    #[inline]
    fn get_voxel(&self, ix: usize, iy: usize, iz: usize) -> f32 {
        if ix >= self.dims[0] || iy >= self.dims[1] || iz >= self.dims[2] {
            return self.bg_dist_mm;
        }
        let bx = ix / BRICK_DIM;
        let by = iy / BRICK_DIM;
        let bz = iz / BRICK_DIM;
        let b_flat = (bz * self.brick_dims[1] + by) * self.brick_dims[0] + bx;
        let slot = self.brick_index[b_flat];
        if slot < 0 {
            return self.bg_dist_mm;
        }
        let lx = ix % BRICK_DIM;
        let ly = iy % BRICK_DIM;
        let lz = iz % BRICK_DIM;
        self.bricks[slot as usize][(lz * BRICK_DIM + ly) * BRICK_DIM + lx]
    }

    /// Trilinearly interpolated SDF query at world coordinates `(x, y, z)` in mm.
    #[inline]
    pub(crate) fn sample_trilinear(&self, x: f32, y: f32, z: f32) -> f32 {
        let fx = (x - self.origin[0]) / self.voxel_mm - 0.5;
        let fy = (y - self.origin[1]) / self.voxel_mm - 0.5;
        let fz = (z - self.origin[2]) / self.voxel_mm - 0.5;

        if fx < -1.0
            || fy < -1.0
            || fz < -1.0
            || fx >= self.dims[0] as f32
            || fy >= self.dims[1] as f32
            || fz >= self.dims[2] as f32
        {
            return self.bg_dist_mm;
        }

        let x0 = fx.floor();
        let y0 = fy.floor();
        let z0 = fz.floor();
        let tx = (fx - x0).clamp(0.0, 1.0);
        let ty = (fy - y0).clamp(0.0, 1.0);
        let tz = (fz - z0).clamp(0.0, 1.0);

        let ix0 = x0.max(0.0) as usize;
        let iy0 = y0.max(0.0) as usize;
        let iz0 = z0.max(0.0) as usize;
        let ix1 = (ix0 + 1).min(self.dims[0] - 1);
        let iy1 = (iy0 + 1).min(self.dims[1] - 1);
        let iz1 = (iz0 + 1).min(self.dims[2] - 1);

        let c000 = self.get_voxel(ix0, iy0, iz0);
        let c100 = self.get_voxel(ix1, iy0, iz0);
        let c010 = self.get_voxel(ix0, iy1, iz0);
        let c110 = self.get_voxel(ix1, iy1, iz0);
        let c001 = self.get_voxel(ix0, iy0, iz1);
        let c101 = self.get_voxel(ix1, iy0, iz1);
        let c011 = self.get_voxel(ix0, iy1, iz1);
        let c111 = self.get_voxel(ix1, iy1, iz1);

        let c00 = c000 + (c100 - c000) * tx;
        let c10 = c010 + (c110 - c010) * tx;
        let c01 = c001 + (c101 - c001) * tx;
        let c11 = c011 + (c111 - c011) * tx;

        let c0 = c00 + (c10 - c00) * ty;
        let c1 = c01 + (c11 - c01) * ty;
        c0 + (c1 - c0) * tz
    }

    /// Evaluate the 2D hollow cavity subtraction mask (`ch * cw` uint8, `255` = hollow cavity)
    /// at height `z_mm`.
    ///
    /// Note: `crop_origin_mm = (x_left_mm, y_top_mm)` where image row 0 is at `y_top_mm`
    /// and rows increase downward (`y_mm = y_top_mm - (row + 0.5) * py`).
    pub(crate) fn eval_hollow_slice_buf(
        &self,
        z_mm: f32,
        wall_mm: f32,
        mode: &str,
        infill: Option<&InfillConfig>,
        crop_origin_mm: (f32, f32),
        pixel_mm: (f32, f32),
        cw: usize,
        ch: usize,
    ) -> Vec<u8> {
        let mut out = vec![0u8; cw * ch];
        if cw == 0 || ch == 0 || wall_mm <= 0.0 || mode == "none" {
            return out;
        }
        let z_min = self.origin[2];
        let z_max = self.origin[2] + (self.dims[2] as f32) * self.voxel_mm;
        if z_mm < z_min || z_mm > z_max {
            return out;
        }

        let (x_left, y_top) = crop_origin_mm;
        let (px, py) = pixel_mm;
        let aa_half = 0.5 * px.max(py).max(1e-4);
        let threshold = if mode == "outer" { 0.0 } else { -wall_mm };

        let x_lo_mm = self.origin[0];
        let x_hi_mm = self.origin[0] + (self.dims[0] as f32) * self.voxel_mm;
        let y_lo_mm = self.origin[1];
        let y_hi_mm = self.origin[1] + (self.dims[1] as f32) * self.voxel_mm;

        let c0 = (((x_lo_mm - x_left) / px).floor() as isize).clamp(0, cw as isize) as usize;
        let c1 = (((x_hi_mm - x_left) / px).ceil() as isize).clamp(0, cw as isize) as usize;
        let r0 = (((y_top - y_hi_mm) / py).floor() as isize).clamp(0, ch as isize) as usize;
        let r1 = (((y_top - y_lo_mm) / py).ceil() as isize).clamp(0, ch as isize) as usize;
        if c1 <= c0 || r1 <= r0 {
            return out;
        }

        for r in r0..r1 {
            let y_mm = y_top - (r as f32 + 0.5) * py;
            let row_off = r * cw;
            for c in c0..c1 {
                let x_mm = x_left + (c as f32 + 0.5) * px;
                let d = self.sample_trilinear(x_mm, y_mm, z_mm);
                // Cavity where d < threshold
                let mut cav_dist = threshold - d; // positive inside cavity
                if cav_dist <= -aa_half {
                    continue;
                }
                if let Some(inf) = infill {
                    let inf_d = inf.sdf(x_mm, y_mm, z_mm);
                    // Infill solid where inf_d <= 0 -> remove from cavity
                    cav_dist = cav_dist.min(inf_d);
                }
                if cav_dist > -aa_half {
                    let cov = ((cav_dist / (2.0 * aa_half)) + 0.5).clamp(0.0, 1.0);
                    out[row_off + c] = (cov * 255.0).round() as u8;
                }
            }
        }
        out
    }

    /// Evaluate the outer-offset shell (`0 <= sdf <= wall_mm`) for `"outer"` hollow mode.
    pub(crate) fn eval_outer_shell_buf(
        &self,
        z_mm: f32,
        wall_mm: f32,
        crop_origin_mm: (f32, f32),
        pixel_mm: (f32, f32),
        cw: usize,
        ch: usize,
    ) -> Vec<u8> {
        let mut out = vec![0u8; cw * ch];
        if cw == 0 || ch == 0 || wall_mm <= 0.0 {
            return out;
        }
        let (x_left, y_top) = crop_origin_mm;
        let (px, py) = pixel_mm;
        let aa_half = 0.5 * px.max(py).max(1e-4);

        let x_lo_mm = self.origin[0] - wall_mm;
        let x_hi_mm = self.origin[0] + (self.dims[0] as f32) * self.voxel_mm + wall_mm;
        let y_lo_mm = self.origin[1] - wall_mm;
        let y_hi_mm = self.origin[1] + (self.dims[1] as f32) * self.voxel_mm + wall_mm;

        let c0 = (((x_lo_mm - x_left) / px).floor() as isize).clamp(0, cw as isize) as usize;
        let c1 = (((x_hi_mm - x_left) / px).ceil() as isize).clamp(0, cw as isize) as usize;
        let r0 = (((y_top - y_hi_mm) / py).floor() as isize).clamp(0, ch as isize) as usize;
        let r1 = (((y_top - y_lo_mm) / py).ceil() as isize).clamp(0, ch as isize) as usize;
        if c1 <= c0 || r1 <= r0 {
            return out;
        }

        for r in r0..r1 {
            let y_mm = y_top - (r as f32 + 0.5) * py;
            let row_off = r * cw;
            for c in c0..c1 {
                let x_mm = x_left + (c as f32 + 0.5) * px;
                let d = self.sample_trilinear(x_mm, y_mm, z_mm);
                let shell_in = (wall_mm - d).min(d); // positive when 0 < d < wall_mm
                if shell_in > -aa_half {
                    let cov = ((shell_in / (2.0 * aa_half)) + 0.5).clamp(0.0, 1.0);
                    out[row_off + c] = (cov * 255.0).round() as u8;
                }
            }
        }
        out
    }

    pub(crate) fn from_raw(
        verts: &[[f32; 3]],
        faces: &[[u32; 3]],
        mut voxel_mm: f32,
        max_mb: usize,
    ) -> Result<Self, String> {
        if verts.is_empty() || faces.is_empty() {
            return Err("cannot build SparseSDF from empty mesh".to_string());
        }
        if voxel_mm <= 0.0 || !voxel_mm.is_finite() {
            return Err("voxel_mm must be positive and finite".to_string());
        }

        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in verts {
            for i in 0..3 {
                lo[i] = lo[i].min(v[i]);
                hi[i] = hi[i].max(v[i]);
            }
        }
        let ext = [
            (hi[0] - lo[0]).max(voxel_mm),
            (hi[1] - lo[1]).max(voxel_mm),
            (hi[2] - lo[2]).max(voxel_mm),
        ];

        // Hard memory cap for 7.8 GB RAM machines:
        // Peak working memory during dual EDT is ~10 bytes/voxel (1B occ + 4B in + 4B out + scratch).
        let cap_bytes = (max_mb.clamp(8, 256)) * 1024 * 1024;
        let max_voxels = (cap_bytes / 10).max(65_536);
        let pad: usize = 4;

        let (nx, ny, nz) = loop {
            let nx = (ext[0] / voxel_mm).ceil() as usize + 2 * pad;
            let ny = (ext[1] / voxel_mm).ceil() as usize + 2 * pad;
            let nz = (ext[2] / voxel_mm).ceil() as usize + 2 * pad;
            let total = nx.saturating_mul(ny).saturating_mul(nz);
            if total <= max_voxels {
                break (nx, ny, nz);
            }
            voxel_mm *= 1.25;
        };

        let origin = [
            lo[0] - (pad as f32) * voxel_mm,
            lo[1] - (pad as f32) * voxel_mm,
            lo[2] - (pad as f32) * voxel_mm,
        ];
        let prepared = PreparedMesh::from_raw(verts, faces, true);
        let slice_len = nx * ny;
        let total_vox = slice_len * nz;

        // 1. Slice-consistent 3D voxelization in parallel (1 byte/voxel).
        // Voxel (ix, iy, iz) center is at (origin[0] + (ix+0.5)*v, origin[1] + (iy+0.5)*v, origin[2] + (iz+0.5)*v).
        let mut occ = vec![0u8; total_vox];
        occ.par_chunks_mut(slice_len)
            .enumerate()
            .for_each(|(iz, slice)| {
                let z = origin[2] + (iz as f32 + 0.5) * voxel_mm;
                let segs_mm = prepared.section_segments(z);
                if segs_mm.is_empty() {
                    return;
                }
                let segs_px: Vec<([f32; 2], [f32; 2])> = segs_mm
                    .into_iter()
                    .map(|(a, b)| {
                        (
                            [(a[0] - origin[0]) / voxel_mm, (a[1] - origin[1]) / voxel_mm],
                            [(b[0] - origin[0]) / voxel_mm, (b[1] - origin[1]) / voxel_mm],
                        )
                    })
                    .collect();
                rasterize_segments_to_u8(&segs_px, nx, ny, 1, true, slice);
                for v in slice.iter_mut() {
                    *v = u8::from(*v > 127);
                }
            });

        // 2. Compute interior EDT (distance from occ==1 to occ==0) in 4B/voxel buffer.
        let mut dist_buf: Vec<f32> = occ
            .par_iter()
            .map(|&o| if o == 0 { 0.0 } else { INF_DIST_SQ })
            .collect();
        edt_3d_sq_inplace(&mut dist_buf, nx, ny, nz);

        // Store negative signed distance for interior voxels; prepare exterior EDT in a second pass.
        // To stay within 5-6 bytes/voxel peak, compute exterior EDT into a second buffer only if needed,
        // or swap sign after computing exterior distances per-voxel:
        // Actually, interior voxels keep `-sqrt(d_in)*v`; exterior voxels need `+sqrt(d_out)*v`.
        // We compute `d_out` in-place on a reusable buffer only for exterior voxels by encoding
        // interior values into `sdf_dense` after `d_out` pass!
        let mut ext_buf: Vec<f32> = occ
            .par_iter()
            .map(|&o| if o != 0 { 0.0 } else { INF_DIST_SQ })
            .collect();
        edt_3d_sq_inplace(&mut ext_buf, nx, ny, nz);

        // Combine signed distance in mm into `dist_buf` and drop `ext_buf` + `occ`.
        dist_buf
            .par_iter_mut()
            .zip(ext_buf.par_iter())
            .zip(occ.par_iter())
            .for_each(|((d_in, &d_out), &o)| {
                if o != 0 {
                    *d_in = -(d_in.sqrt() - 0.5).max(0.0) * voxel_mm;
                } else {
                    *d_in = (d_out.sqrt() - 0.5).max(0.0) * voxel_mm;
                }
            });
        drop(ext_buf);
        drop(occ);

        // 3. Compress into 8x8x8 sparse bricks, discarding far-exterior bricks.
        let bx_n = (nx + BRICK_DIM - 1) / BRICK_DIM;
        let by_n = (ny + BRICK_DIM - 1) / BRICK_DIM;
        let bz_n = (nz + BRICK_DIM - 1) / BRICK_DIM;
        let total_bricks = bx_n * by_n * bz_n;
        let band_mm = (4.0 * voxel_mm).max(4.0);
        let bg_dist_mm = band_mm + voxel_mm;

        let mut brick_index = vec![-1i32; total_bricks];
        let mut bricks: Vec<[f32; BRICK_VOXELS]> = Vec::new();
        let max_bricks = (cap_bytes / (BRICK_VOXELS * 4)).max(1024);

        for bz in 0..bz_n {
            for by in 0..by_n {
                for bx in 0..bx_n {
                    let mut min_d = f32::INFINITY;
                    let mut data = [bg_dist_mm; BRICK_VOXELS];

                    for lz in 0..BRICK_DIM {
                        let iz = bz * BRICK_DIM + lz;
                        if iz >= nz {
                            continue;
                        }
                        for ly in 0..BRICK_DIM {
                            let iy = by * BRICK_DIM + ly;
                            if iy >= ny {
                                continue;
                            }
                            let src_row = (iz * ny + iy) * nx;
                            let dst_row = (lz * BRICK_DIM + ly) * BRICK_DIM;
                            for lx in 0..BRICK_DIM {
                                let ix = bx * BRICK_DIM + lx;
                                if ix >= nx {
                                    continue;
                                }
                                let d = dist_buf[src_row + ix];
                                data[dst_row + lx] = d;
                                if d < min_d {
                                    min_d = d;
                                }
                            }
                        }
                    }

                    if min_d < band_mm && bricks.len() < max_bricks {
                        let slot = bricks.len() as i32;
                        bricks.push(data);
                        brick_index[(bz * by_n + by) * bx_n + bx] = slot;
                    }
                }
            }
        }

        Ok(Self {
            origin,
            voxel_mm,
            dims: [nx, ny, nz],
            brick_dims: [bx_n, by_n, bz_n],
            brick_index,
            bricks,
            bg_dist_mm,
        })
    }

    /// Extract a watertight triangle mesh of the hollowed shell (+ optional infill)
    /// using dual Surface Nets over the sparse brick grid.
    fn bake_hollow_mesh_raw(
        &self,
        wall_mm: f32,
        infill: Option<&InfillConfig>,
    ) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let [nx, ny, nz] = self.dims;
        if nx < 2 || ny < 2 || nz < 2 {
            return (Vec::new(), Vec::new());
        }

        let eval_field = |ix: usize, iy: usize, iz: usize| -> f32 {
            let d = self.get_voxel(ix, iy, iz);
            if wall_mm <= 0.0 {
                return d;
            }
            // Hollow shell: inside where d <= 0 AND d >= -wall_mm -> max(d, -wall_mm - d) <= 0
            let shell = d.max(-wall_mm - d);
            if let Some(inf) = infill {
                if d < 0.0 {
                    let x = self.origin[0] + (ix as f32 + 0.5) * self.voxel_mm;
                    let y = self.origin[1] + (iy as f32 + 0.5) * self.voxel_mm;
                    let z = self.origin[2] + (iz as f32 + 0.5) * self.voxel_mm;
                    let inf_in = d.max(inf.sdf(x, y, z));
                    return shell.min(inf_in);
                }
            }
            shell
        };

        // Cube corner offsets and 12 cube edges for Surface Nets vertex placement.
        const CORNERS: [[usize; 3]; 8] = [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [1, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 1],
        ];
        const EDGES: [[usize; 2]; 12] = [
            [0, 1],
            [2, 3],
            [4, 5],
            [6, 7],
            [0, 2],
            [1, 3],
            [4, 6],
            [5, 7],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];

        let mut cell_to_vert: HashMap<(usize, usize, usize), u32> = HashMap::new();
        let mut verts: Vec<[f32; 3]> = Vec::new();
        let mut faces: Vec<[u32; 3]> = Vec::new();

        // Only iterate over cells inside or adjacent to allocated bricks.
        let [bx_n, by_n, bz_n] = self.brick_dims;
        for bz in 0..bz_n {
            for by in 0..by_n {
                for bx in 0..bx_n {
                    if self.brick_index[(bz * by_n + by) * bx_n + bx] < 0 {
                        continue;
                    }
                    let z0 = bz * BRICK_DIM;
                    let z1 = ((bz + 1) * BRICK_DIM).min(nz - 1);
                    let y0 = by * BRICK_DIM;
                    let y1 = ((by + 1) * BRICK_DIM).min(ny - 1);
                    let x0 = bx * BRICK_DIM;
                    let x1 = ((bx + 1) * BRICK_DIM).min(nx - 1);

                    for iz in z0..z1 {
                        for iy in y0..y1 {
                            for ix in x0..x1 {
                                let mut vals = [0.0f32; 8];
                                let mut mask = 0u8;
                                for (ci, c) in CORNERS.iter().enumerate() {
                                    let v = eval_field(ix + c[0], iy + c[1], iz + c[2]);
                                    vals[ci] = v;
                                    if v <= 0.0 {
                                        mask |= 1 << ci;
                                    }
                                }
                                if mask == 0 || mask == 0xFF {
                                    continue;
                                }

                                // Place dual vertex at average of zero-crossing edge intersections.
                                let mut sum = [0.0f32; 3];
                                let mut cnt = 0.0f32;
                                for &[a, b] in &EDGES {
                                    let va = vals[a];
                                    let vb = vals[b];
                                    if (va <= 0.0) != (vb <= 0.0) {
                                        let t = (va / (va - vb)).clamp(0.0, 1.0);
                                        let ca = CORNERS[a];
                                        let cb = CORNERS[b];
                                        sum[0] += ca[0] as f32 + t * (cb[0] as f32 - ca[0] as f32);
                                        sum[1] += ca[1] as f32 + t * (cb[1] as f32 - ca[1] as f32);
                                        sum[2] += ca[2] as f32 + t * (cb[2] as f32 - ca[2] as f32);
                                        cnt += 1.0;
                                    }
                                }
                                let inv = if cnt > 0.0 { 1.0 / cnt } else { 0.5 };
                                let vx = self.origin[0]
                                    + (ix as f32 + 0.5 + sum[0] * inv) * self.voxel_mm;
                                let vy = self.origin[1]
                                    + (iy as f32 + 0.5 + sum[1] * inv) * self.voxel_mm;
                                let vz = self.origin[2]
                                    + (iz as f32 + 0.5 + sum[2] * inv) * self.voxel_mm;
                                let vid = verts.len() as u32;
                                verts.push([vx, vy, vz]);
                                cell_to_vert.insert((ix, iy, iz), vid);
                            }
                        }
                    }
                }
            }
        }

        // Emit dual quads for every sign-changing grid edge shared by 4 active cells.
        for (&(ix, iy, iz), &v0) in &cell_to_vert {
            let s0 = eval_field(ix, iy, iz) <= 0.0;

            // X-axis edge between (ix, iy, iz) and (ix+1, iy, iz) shared by (iy-1..iy, iz-1..iz)
            if iy > 0 && iz > 0 && ix + 1 < nx {
                let s1 = eval_field(ix + 1, iy, iz) <= 0.0;
                if s0 != s1 {
                    if let (Some(&v1), Some(&v2), Some(&v3)) = (
                        cell_to_vert.get(&(ix, iy - 1, iz)),
                        cell_to_vert.get(&(ix, iy - 1, iz - 1)),
                        cell_to_vert.get(&(ix, iy, iz - 1)),
                    ) {
                        if s0 {
                            faces.push([v0, v1, v2]);
                            faces.push([v0, v2, v3]);
                        } else {
                            faces.push([v0, v2, v1]);
                            faces.push([v0, v3, v2]);
                        }
                    }
                }
            }

            // Y-axis edge between (ix, iy, iz) and (ix, iy+1, iz) shared by (ix-1..ix, iz-1..iz)
            if ix > 0 && iz > 0 && iy + 1 < ny {
                let s1 = eval_field(ix, iy + 1, iz) <= 0.0;
                if s0 != s1 {
                    if let (Some(&v1), Some(&v2), Some(&v3)) = (
                        cell_to_vert.get(&(ix, iy, iz - 1)),
                        cell_to_vert.get(&(ix - 1, iy, iz - 1)),
                        cell_to_vert.get(&(ix - 1, iy, iz)),
                    ) {
                        if s0 {
                            faces.push([v0, v1, v2]);
                            faces.push([v0, v2, v3]);
                        } else {
                            faces.push([v0, v2, v1]);
                            faces.push([v0, v3, v2]);
                        }
                    }
                }
            }

            // Z-axis edge between (ix, iy, iz) and (ix, iy, iz+1) shared by (ix-1..ix, iy-1..iy)
            if ix > 0 && iy > 0 && iz + 1 < nz {
                let s1 = eval_field(ix, iy, iz + 1) <= 0.0;
                if s0 != s1 {
                    if let (Some(&v1), Some(&v2), Some(&v3)) = (
                        cell_to_vert.get(&(ix - 1, iy, iz)),
                        cell_to_vert.get(&(ix - 1, iy - 1, iz)),
                        cell_to_vert.get(&(ix, iy - 1, iz)),
                    ) {
                        if s0 {
                            faces.push([v0, v1, v2]);
                            faces.push([v0, v2, v3]);
                        } else {
                            faces.push([v0, v2, v1]);
                            faces.push([v0, v3, v2]);
                        }
                    }
                }
            }
        }

        (verts, faces)
    }

    /// Detect enclosed cavities and downward-opening suction cups across Z slices.
    fn detect_cavities_and_suction_raw(
        &self,
        holes: &[HoleConfig],
        layer_h: f32,
    ) -> Vec<SuctionCupReport> {
        let [nx, ny, nz] = self.dims;
        if nx < 3 || ny < 3 || nz < 2 {
            return Vec::new();
        }
        let lh = layer_h.max(0.005);
        let slice_len = nx * ny;
        let v_area = self.voxel_mm * self.voxel_mm;
        let v_vol_ml = (self.voxel_mm * self.voxel_mm * self.voxel_mm) / 1000.0;

        #[derive(Clone)]
        struct PocketTrack {
            z_start: usize,
            z_end: usize,
            sum_x: f64,
            sum_y: f64,
            sum_z: f64,
            total_vox: usize,
            max_slice_vox: usize,
            vented_below: bool,
            hole_vented: bool,
        }

        let mut tracks: Vec<PocketTrack> = Vec::new();
        // Per-voxel track ID on the previous Z slice (-1 = none/solid/exterior).
        let mut prev_track = vec![-1i32; slice_len];
        let mut prev_exterior = vec![1u8; slice_len];
        let mut cur_solid = vec![0u8; slice_len];
        let mut cur_exterior = vec![0u8; slice_len];
        let mut cur_track = vec![-1i32; slice_len];
        let mut queue: VecDeque<usize> = VecDeque::with_capacity(nx * 4);

        for iz in 0..nz {
            let z_mm = self.origin[2] + (iz as f32 + 0.5) * self.voxel_mm;

            // 1. Evaluate solid slice (sdf <= 0) minus drain holes.
            for iy in 0..ny {
                let y_mm = self.origin[1] + (iy as f32 + 0.5) * self.voxel_mm;
                let row_off = iy * nx;
                for ix in 0..nx {
                    let mut solid = self.get_voxel(ix, iy, iz) <= 0.0;
                    if solid && !holes.is_empty() {
                        let x_mm = self.origin[0] + (ix as f32 + 0.5) * self.voxel_mm;
                        for h in holes {
                            if h.sdf(x_mm, y_mm, z_mm) <= 0.0 {
                                solid = false;
                                break;
                            }
                        }
                    }
                    cur_solid[row_off + ix] = u8::from(solid);
                }
            }

            // 2. 4-connected BFS flood fill from slice perimeter to mark open-vat exterior air.
            cur_exterior.fill(0);
            queue.clear();
            for ix in 0..nx {
                let top = ix;
                let bot = (ny - 1) * nx + ix;
                if cur_solid[top] == 0 && cur_exterior[top] == 0 {
                    cur_exterior[top] = 1;
                    queue.push_back(top);
                }
                if cur_solid[bot] == 0 && cur_exterior[bot] == 0 {
                    cur_exterior[bot] = 1;
                    queue.push_back(bot);
                }
            }
            for iy in 1..(ny - 1) {
                let left = iy * nx;
                let right = iy * nx + (nx - 1);
                if cur_solid[left] == 0 && cur_exterior[left] == 0 {
                    cur_exterior[left] = 1;
                    queue.push_back(left);
                }
                if cur_solid[right] == 0 && cur_exterior[right] == 0 {
                    cur_exterior[right] = 1;
                    queue.push_back(right);
                }
            }

            while let Some(idx) = queue.pop_front() {
                let ix = idx % nx;
                let iy = idx / nx;
                if ix > 0 {
                    let nb = idx - 1;
                    if cur_solid[nb] == 0 && cur_exterior[nb] == 0 {
                        cur_exterior[nb] = 1;
                        queue.push_back(nb);
                    }
                }
                if ix + 1 < nx {
                    let nb = idx + 1;
                    if cur_solid[nb] == 0 && cur_exterior[nb] == 0 {
                        cur_exterior[nb] = 1;
                        queue.push_back(nb);
                    }
                }
                if iy > 0 {
                    let nb = idx - nx;
                    if cur_solid[nb] == 0 && cur_exterior[nb] == 0 {
                        cur_exterior[nb] = 1;
                        queue.push_back(nb);
                    }
                }
                if iy + 1 < ny {
                    let nb = idx + nx;
                    if cur_solid[nb] == 0 && cur_exterior[nb] == 0 {
                        cur_exterior[nb] = 1;
                        queue.push_back(nb);
                    }
                }
            }

            // 3. Connected-component label all interior air pockets (cur_solid == 0 && cur_exterior == 0).
            cur_track.fill(-1);
            for start in 0..slice_len {
                if cur_solid[start] != 0 || cur_exterior[start] != 0 || cur_track[start] >= 0 {
                    continue;
                }
                queue.clear();
                queue.push_back(start);
                cur_track[start] = -2; // visited sentinel

                let mut comp_cells: Vec<usize> = Vec::new();
                let mut matched_track: i32 = -1;
                let mut touches_prev_ext = false;
                let mut touches_hole = false;

                while let Some(idx) = queue.pop_front() {
                    comp_cells.push(idx);
                    if prev_track[idx] >= 0 && matched_track < 0 {
                        matched_track = prev_track[idx];
                    }
                    if prev_exterior[idx] != 0 {
                        touches_prev_ext = true;
                    }
                    let ix = idx % nx;
                    let iy = idx / nx;
                    if !holes.is_empty() && !touches_hole {
                        let x_mm = self.origin[0] + (ix as f32 + 0.5) * self.voxel_mm;
                        let y_mm = self.origin[1] + (iy as f32 + 0.5) * self.voxel_mm;
                        for h in holes {
                            if h.sdf(x_mm, y_mm, z_mm) <= self.voxel_mm {
                                touches_hole = true;
                                break;
                            }
                        }
                    }

                    let neighbors = [
                        if ix > 0 { Some(idx - 1) } else { None },
                        if ix + 1 < nx { Some(idx + 1) } else { None },
                        if iy > 0 { Some(idx - nx) } else { None },
                        if iy + 1 < ny { Some(idx + nx) } else { None },
                    ];
                    for nb in neighbors.into_iter().flatten() {
                        if cur_solid[nb] == 0 && cur_exterior[nb] == 0 && cur_track[nb] == -1 {
                            cur_track[nb] = -2;
                            queue.push_back(nb);
                        }
                    }
                }

                let tid = if matched_track >= 0 {
                    matched_track as usize
                } else {
                    let id = tracks.len();
                    tracks.push(PocketTrack {
                        z_start: iz,
                        z_end: iz,
                        sum_x: 0.0,
                        sum_y: 0.0,
                        sum_z: 0.0,
                        total_vox: 0,
                        max_slice_vox: 0,
                        vented_below: touches_prev_ext,
                        hole_vented: touches_hole,
                    });
                    id
                };

                let tr = &mut tracks[tid];
                tr.z_end = iz;
                tr.total_vox += comp_cells.len();
                if comp_cells.len() > tr.max_slice_vox {
                    tr.max_slice_vox = comp_cells.len();
                }
                if touches_prev_ext {
                    tr.vented_below = true;
                }
                if touches_hole {
                    tr.hole_vented = true;
                }
                for &idx in &comp_cells {
                    let ix = idx % nx;
                    let iy = idx / nx;
                    tr.sum_x += (self.origin[0] + (ix as f32 + 0.5) * self.voxel_mm) as f64;
                    tr.sum_y += (self.origin[1] + (iy as f32 + 0.5) * self.voxel_mm) as f64;
                    tr.sum_z += z_mm as f64;
                    cur_track[idx] = tid as i32;
                }
            }

            std::mem::swap(&mut prev_track, &mut cur_track);
            std::mem::swap(&mut prev_exterior, &mut cur_exterior);
        }

        let mut reports = Vec::new();
        for (i, tr) in tracks.into_iter().enumerate() {
            let max_area_mm2 = (tr.max_slice_vox as f32) * v_area;
            if tr.total_vox < 4 || max_area_mm2 < 1.0 {
                continue;
            }
            let z_start_mm = self.origin[2] + (tr.z_start as f32) * self.voxel_mm;
            let z_end_mm = self.origin[2] + ((tr.z_end + 1) as f32) * self.voxel_mm;
            let layer_start = (z_start_mm.max(0.0) / lh).floor() as usize;
            let layer_end = (z_end_mm.max(0.0) / lh).ceil() as usize;
            let inv_n = 1.0 / (tr.total_vox as f64);
            let centroid = (
                (tr.sum_x * inv_n) as f32,
                (tr.sum_y * inv_n) as f32,
                (tr.sum_z * inv_n) as f32,
            );
            let volume_ml = (tr.total_vox as f32) * v_vol_ml;
            let is_vented = tr.vented_below || tr.hole_vented;
            let severity = if is_vented {
                "low"
            } else if max_area_mm2 >= 50.0 || volume_ml >= 0.5 {
                "high"
            } else if max_area_mm2 >= 10.0 {
                "medium"
            } else {
                "low"
            };

            reports.push(SuctionCupReport {
                z_start_mm,
                z_end_mm,
                layer_start,
                layer_end,
                centroid_xyz_mm: centroid,
                max_area_mm2,
                volume_ml,
                is_vented,
                severity: severity.to_string(),
                id: format!("cup_{i}"),
            });
        }

        reports
    }
}

#[pymethods]
impl SparseSDF {
    /// Build a memory-capped sparse 8x8x8 brick SDF from a triangle mesh.
    #[staticmethod]
    #[pyo3(signature = (verts, faces, voxel_mm, max_mb = 256))]
    fn from_mesh(
        py: Python<'_>,
        verts: PyReadonlyArray2<'_, f32>,
        faces: PyReadonlyArray2<'_, u32>,
        voxel_mm: f32,
        max_mb: usize,
    ) -> PyResult<Self> {
        let v = extract_verts(&verts)?;
        let f = extract_faces(&faces, v.len())?;
        py.allow_threads(|| Self::from_raw(&v, &f, voxel_mm, max_mb))
            .map_err(PyValueError::new_err)
    }

    /// Evaluate the hollow cavity subtraction mask at `z_mm` as `(ch, cw)` `uint8`.
    #[allow(clippy::too_many_arguments)]
    fn hollow_slice<'py>(
        &self,
        py: Python<'py>,
        z_mm: f32,
        wall_mm: f32,
        mode: &str,
        infill: Option<Bound<'py, PyAny>>,
        crop_origin_mm: (f32, f32),
        pixel_mm: (f32, f32),
        cw: usize,
        ch: usize,
    ) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let infill_cfg = match infill {
            Some(ref obj) if !obj.is_none() => Some(InfillConfig::from_py(obj)?),
            _ => None,
        };
        let mode_owned = mode.to_ascii_lowercase();
        let buf = py.allow_threads(|| {
            self.eval_hollow_slice_buf(
                z_mm,
                wall_mm,
                &mode_owned,
                infill_cfg.as_ref(),
                crop_origin_mm,
                pixel_mm,
                cw,
                ch,
            )
        });
        let arr = Array2::from_shape_vec((ch, cw), buf)
            .map_err(|e| PyValueError::new_err(format!("shape error: {e}")))?;
        Ok(arr.into_pyarray(py))
    }

    /// Bake the hollowed shell (+ optional procedural infill) into a watertight triangle mesh.
    ///
    /// Returns `(verts: float32[V, 3], faces: uint32[F, 3])`.
    #[pyo3(signature = (wall_mm, infill = None))]
    fn bake_hollow_mesh<'py>(
        &self,
        py: Python<'py>,
        wall_mm: f32,
        infill: Option<Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray2<u32>>)> {
        let infill_cfg = match infill {
            Some(ref obj) if !obj.is_none() => Some(InfillConfig::from_py(obj)?),
            _ => None,
        };
        let (verts, faces) =
            py.allow_threads(|| self.bake_hollow_mesh_raw(wall_mm, infill_cfg.as_ref()));

        let nv = verts.len();
        let nf = faces.len();
        let mut v_flat = Vec::with_capacity(nv * 3);
        for v in verts {
            v_flat.extend_from_slice(&v);
        }
        let mut f_flat = Vec::with_capacity(nf * 3);
        for f in faces {
            f_flat.extend_from_slice(&f);
        }
        let v_arr = Array2::from_shape_vec((nv, 3), v_flat)
            .map_err(|e| PyValueError::new_err(format!("verts shape error: {e}")))?;
        let f_arr = Array2::from_shape_vec((nf, 3), f_flat)
            .map_err(|e| PyValueError::new_err(format!("faces shape error: {e}")))?;
        Ok((v_arr.into_pyarray(py), f_arr.into_pyarray(py)))
    }

    /// Detect enclosed resin traps and downward-opening suction cups across Z slices.
    fn detect_cavities_and_suction(
        &self,
        py: Python<'_>,
        holes: &Bound<'_, PyAny>,
        layer_h: f32,
    ) -> PyResult<Vec<SuctionCupReport>> {
        let mut hole_cfgs = Vec::new();
        for item in holes.try_iter()? {
            hole_cfgs.push(HoleConfig::from_py(&item?)?);
        }
        let reports =
            py.allow_threads(|| self.detect_cavities_and_suction_raw(&hole_cfgs, layer_h));
        Ok(reports)
    }

    #[getter]
    fn voxel_mm(&self) -> f32 {
        self.voxel_mm
    }

    #[getter]
    fn dims(&self) -> (usize, usize, usize) {
        (self.dims[0], self.dims[1], self.dims[2])
    }

    #[getter]
    fn allocated_bricks(&self) -> usize {
        self.bricks.len()
    }

    #[getter]
    fn memory_bytes(&self) -> usize {
        self.brick_index.len() * std::mem::size_of::<i32>()
            + self.bricks.len() * BRICK_VOXELS * std::mem::size_of::<f32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_edt_1d_and_2d() {
        let f = [INF_DIST_SQ, INF_DIST_SQ, 0.0, INF_DIST_SQ, INF_DIST_SQ];
        let mut out = [0.0f32; 5];
        let mut v = [0usize; 5];
        let mut z = [0.0f32; 6];
        edt_1d_sq(&f, &mut out, &mut v, &mut z);
        assert_eq!(out, [4.0, 1.0, 0.0, 1.0, 4.0]);

        let mask = [
            0u8, 0, 0,
            0, 1, 0,
            0, 0, 0,
        ];
        let d2 = edt_2d_sq(&mask, 3, 3, 0);
        assert!((d2[4] - 1.0).abs() < 1e-5);
        assert!((d2[0] - 0.0).abs() < 1e-5);
    }
}
