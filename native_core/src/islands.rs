//! Fast Rayon-parallel chunked post-slice floating island detection.
//!
//! Algorithm:
//! - Skips build-plate layers (`layer_index == 0` or `(i - 0.5) * layer_h < 0.1 mm`).
//! - Processes contiguous chunks of layers in parallel so each compressed layer is decoded
//!   once per chunk (only chunk boundaries are decoded twice).
//! - Finds connected components of "new" lit pixels (`cur & !prev`) that have zero 8-connected
//!   overlap with "old" pixels (`cur & prev`).
//! - Computes both centroid and exact 2D EDT interior anchor point (`anchor_xy_mm`) so automatic
//!   support placement lands strictly inside C-shaped or ring-shaped islands.

use std::collections::VecDeque;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use crate::encode::decode_layer_lit_mask;
use crate::sdf::edt_2d_sq;
use crate::{extract_field, extract_field_any};

const ON_PLATE_MM: f64 = 0.1;

#[pyclass]
#[derive(Clone, Debug)]
pub struct IslandHit {
    #[pyo3(get)]
    pub layer_index: usize,
    #[pyo3(get)]
    pub z_mm: f32,
    #[pyo3(get)]
    pub centroid_xy_mm: (f32, f32),
    /// Deepest interior point via 2D Euclidean Distance Transform (for support placement).
    #[pyo3(get)]
    pub anchor_xy_mm: (f32, f32),
    #[pyo3(get)]
    pub area_mm2: f32,
    #[pyo3(get)]
    pub pixel_count: usize,
    /// `(x0, y0, x1, y1)` in global crop pixel coordinates.
    #[pyo3(get)]
    pub bbox_px: (u32, u32, u32, u32),
    #[pyo3(get)]
    pub id: String,
}

struct RawLayerInput {
    layer_index: usize,
    z_mm: f32,
    crop: (i32, i32, usize, usize),
    encoding: String,
    data: Vec<u8>,
}

/// Decode one compressed layer into a `(ch, cw)` binary lit mask aligned to global `crop`.
fn decode_into_global(
    layer: &RawLayerInput,
    global_crop: (i32, i32, usize, usize),
    lit_thresh: u8,
) -> Result<Vec<u8>, String> {
    let (gx0, gy0, gw, gh) = global_crop;
    let mut full = vec![0u8; gw * gh];
    let (lx0, ly0, lw, lh) = layer.crop;
    if layer.data.is_empty() || lw == 0 || lh == 0 {
        return Ok(full);
    }

    let (dh, dw, local) = decode_layer_lit_mask(&layer.data, &layer.encoding, lw, lh, lit_thresh)?;
    if dw == gw && dh == gh && lx0 == gx0 && ly0 == gy0 {
        return Ok(local);
    }

    let dx = lx0 - gx0;
    let dy = ly0 - gy0;
    for r in 0..dh {
        let gr = r as i32 + dy;
        if gr < 0 || gr >= gh as i32 {
            continue;
        }
        let dst_row = (gr as usize) * gw;
        let src_row = r * dw;
        for c in 0..dw {
            let gc = c as i32 + dx;
            if gc < 0 || gc >= gw as i32 {
                continue;
            }
            full[dst_row + gc as usize] = local[src_row + c];
        }
    }
    Ok(full)
}

#[inline]
fn is_on_plate(layer_idx: usize, layer_h: f32) -> bool {
    layer_idx == 0 || ((layer_idx as f64) - 0.5) * (layer_h as f64) < ON_PLATE_MM - 1e-9
}

/// Detect all floating islands on `cur` relative to `prev` within `(gw, gh)`.
#[allow(clippy::too_many_arguments)]
fn detect_layer_islands(
    layer_index: usize,
    z_mm: f32,
    cur: &[u8],
    prev: &[u8],
    global_crop: (i32, i32, usize, usize),
    res_xy: (u32, u32),
    pixel_mm: (f32, f32),
    min_px: usize,
) -> Vec<IslandHit> {
    let (gx0, gy0, gw, gh) = global_crop;
    let total = gw * gh;
    if total == 0 {
        return Vec::new();
    }

    // 1. Tight bounding box of new pixels (`cur == 1 && prev == 0`).
    let mut min_x = gw;
    let mut min_y = gh;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut any_new = false;

    for r in 0..gh {
        let row = r * gw;
        for c in 0..gw {
            let idx = row + c;
            if cur[idx] != 0 && prev[idx] == 0 {
                any_new = true;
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
    if !any_new {
        return Vec::new();
    }

    // Expand bbox by 1 pixel so 8-connected old neighbors on the border are captured.
    let bx0 = min_x.saturating_sub(1);
    let by0 = min_y.saturating_sub(1);
    let bx1 = (max_x + 2).min(gw);
    let by1 = (max_y + 2).min(gh);
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    let sub_len = bw * bh;

    let mut is_new = vec![0u8; sub_len];
    let mut is_old = vec![0u8; sub_len];
    for r in 0..bh {
        let g_row = (by0 + r) * gw + bx0;
        let s_row = r * bw;
        for c in 0..bw {
            let cv = cur[g_row + c];
            if cv != 0 {
                if prev[g_row + c] != 0 {
                    is_old[s_row + c] = 1;
                } else {
                    is_new[s_row + c] = 1;
                }
            }
        }
    }

    // 2. 8-connected 1-pixel dilation of `is_old` -> `near_old`.
    let mut near_old = vec![0u8; sub_len];
    for r in 0..bh {
        for c in 0..bw {
            if is_old[r * bw + c] != 0 {
                let r_lo = r.saturating_sub(1);
                let r_hi = (r + 1).min(bh - 1);
                let c_lo = c.saturating_sub(1);
                let c_hi = (c + 1).min(bw - 1);
                for nr in r_lo..=r_hi {
                    let row = nr * bw;
                    for nc in c_lo..=c_hi {
                        near_old[row + nc] = 1;
                    }
                }
            }
        }
    }

    // 3. BFS 8-connected components of `is_new` seeded from orphan pixels (`is_new && !near_old`).
    let mut visited = vec![0u8; sub_len];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut comp_pts: Vec<(usize, usize)> = Vec::new();
    let mut hits = Vec::new();

    let half_w = (res_xy.0 as f32) * 0.5;
    let half_h = (res_xy.1 as f32) * 0.5;
    let (px_mm, py_mm) = pixel_mm;

    for r in 0..bh {
        for c in 0..bw {
            let start = r * bw + c;
            if is_new[start] == 0 || near_old[start] != 0 || visited[start] != 0 {
                continue;
            }

            visited[start] = 1;
            queue.clear();
            queue.push_back(start);
            comp_pts.clear();

            let mut touches_old = false;
            let mut cmin_x = c;
            let mut cmax_x = c;
            let mut cmin_y = r;
            let mut cmax_y = r;

            while let Some(idx) = queue.pop_front() {
                let cx = idx % bw;
                let cy = idx / bw;
                comp_pts.push((cx, cy));
                if near_old[idx] != 0 {
                    touches_old = true;
                }
                if cx < cmin_x {
                    cmin_x = cx;
                }
                if cx > cmax_x {
                    cmax_x = cx;
                }
                if cy < cmin_y {
                    cmin_y = cy;
                }
                if cy > cmax_y {
                    cmax_y = cy;
                }

                let r_lo = cy.saturating_sub(1);
                let r_hi = (cy + 1).min(bh - 1);
                let c_lo = cx.saturating_sub(1);
                let c_hi = (cx + 1).min(bw - 1);
                for nr in r_lo..=r_hi {
                    let row = nr * bw;
                    for nc in c_lo..=c_hi {
                        let nb = row + nc;
                        if is_new[nb] != 0 && visited[nb] == 0 {
                            visited[nb] = 1;
                            queue.push_back(nb);
                        }
                    }
                }
            }

            if touches_old || comp_pts.len() < min_px {
                continue;
            }

            let pixel_count = comp_pts.len();
            let mut sx_sum = 0.0f64;
            let mut sy_sum = 0.0f64;
            for &(px, py) in &comp_pts {
                sx_sum += (bx0 + px) as f64;
                sy_sum += (by0 + py) as f64;
            }
            let cx_crop = (sx_sum / pixel_count as f64) as f32;
            let cy_crop = (sy_sum / pixel_count as f64) as f32;

            // Exact 2D Euclidean Distance Transform on padded component mask to locate
            // the deepest interior anchor point for support placement.
            let cw_c = cmax_x - cmin_x + 1;
            let ch_c = cmax_y - cmin_y + 1;
            let pw = cw_c + 2;
            let ph = ch_c + 2;
            let mut pad_mask = vec![0u8; pw * ph];
            for &(px, py) in &comp_pts {
                pad_mask[(py - cmin_y + 1) * pw + (px - cmin_x + 1)] = 1;
            }
            let dist_sq = edt_2d_sq(&pad_mask, pw, ph, 0);
            let mut best_d = -1.0f32;
            let mut best_ax = cx_crop;
            let mut best_ay = cy_crop;
            for &(px, py) in &comp_pts {
                let d = dist_sq[(py - cmin_y + 1) * pw + (px - cmin_x + 1)];
                if d > best_d {
                    best_d = d;
                    best_ax = (bx0 + px) as f32;
                    best_ay = (by0 + py) as f32;
                }
            }

            let to_mm = |col_crop: f32, row_crop: f32| -> (f32, f32) {
                let x_mm = (gx0 as f32 + col_crop + 0.5 - half_w) * px_mm;
                let y_mm = (half_h - (gy0 as f32 + row_crop + 0.5)) * py_mm;
                (x_mm, y_mm)
            };

            let comp_idx = hits.len();
            hits.push(IslandHit {
                layer_index,
                z_mm,
                centroid_xy_mm: to_mm(cx_crop, cy_crop),
                anchor_xy_mm: to_mm(best_ax, best_ay),
                area_mm2: (pixel_count as f32) * px_mm * py_mm,
                pixel_count,
                bbox_px: (
                    (bx0 + cmin_x) as u32,
                    (by0 + cmin_y) as u32,
                    (bx0 + cmax_x + 1) as u32,
                    (by0 + cmax_y + 1) as u32,
                ),
                id: format!("isl_{layer_index}_{comp_idx}"),
            });
        }
    }

    hits
}

/// Fast Rayon-parallel post-slice floating island detector.
///
/// Accepts a list of `EncodedLayer` objects (either Rust `resin_core.EncodedLayer`,
/// Python `slicer.model.contracts.EncodedLayer`, or dicts).
#[pyfunction]
#[pyo3(signature = (layers, crop, res_xy, pixel_mm, layer_h, min_px = 4, lit_thresh = 127))]
#[allow(clippy::too_many_arguments)]
pub fn find_islands(
    py: Python<'_>,
    layers: &Bound<'_, PyAny>,
    crop: (i32, i32, usize, usize),
    res_xy: (u32, u32),
    pixel_mm: (f32, f32),
    layer_h: f32,
    min_px: usize,
    lit_thresh: u8,
) -> PyResult<Vec<IslandHit>> {
    if crop.2 == 0 || crop.3 == 0 {
        return Ok(Vec::new());
    }

    // Extract raw bytes and metadata once under the GIL.
    let mut raw_layers = Vec::new();
    for (idx, item_res) in layers.try_iter()?.enumerate() {
        let item = item_res?;
        let layer_index: usize = extract_field(&item, "layer_index")?
            .or(extract_field(&item, "index")?)
            .unwrap_or(idx);
        let z_mm: f32 = extract_field(&item, "z_mm")?.unwrap_or((idx as f32 + 0.5) * layer_h);
        let layer_crop: (i32, i32, usize, usize) =
            extract_field(&item, "crop")?.unwrap_or(crop);
        let encoding: String =
            extract_field(&item, "encoding")?.unwrap_or_else(|| "rle_u8_zlib".to_string());

        let data_obj = extract_field_any(&item, "data_zlib")?
            .or(extract_field_any(&item, "data")?)
            .ok_or_else(|| {
                PyValueError::new_err(
                    "Each layer must provide `data_zlib` or `data` bytes attribute",
                )
            })?;
        let data: Vec<u8> = if let Ok(b) = data_obj.downcast::<PyBytes>() {
            b.as_bytes().to_vec()
        } else {
            data_obj.extract::<Vec<u8>>()?
        };

        raw_layers.push(RawLayerInput {
            layer_index,
            z_mm,
            crop: layer_crop,
            encoding,
            data,
        });
    }

    let n = raw_layers.len();
    if n < 2 {
        return Ok(Vec::new());
    }

    let mut first = 1usize;
    while first < n && is_on_plate(first, layer_h) {
        first += 1;
    }
    if first >= n {
        return Ok(Vec::new());
    }

    let result: Result<Vec<IslandHit>, String> = py.allow_threads(|| {
        let rem = n - first;
        let chunk_size = (rem / 8).clamp(8, 32);
        let mut ranges = Vec::new();
        let mut a = first;
        while a < n {
            let b = (a + chunk_size).min(n);
            ranges.push((a, b));
            a = b;
        }

        let chunk_hits: Result<Vec<Vec<IslandHit>>, String> = ranges
            .into_par_iter()
            .map(|(start, end)| {
                let mut local_hits = Vec::new();
                let mut prev = decode_into_global(&raw_layers[start - 1], crop, lit_thresh)?;
                for i in start..end {
                    let cur = decode_into_global(&raw_layers[i], crop, lit_thresh)?;
                    let found = detect_layer_islands(
                        raw_layers[i].layer_index,
                        raw_layers[i].z_mm,
                        &cur,
                        &prev,
                        crop,
                        res_xy,
                        pixel_mm,
                        min_px,
                    );
                    local_hits.extend(found);
                    prev = cur;
                }
                Ok(local_hits)
            })
            .collect();

        let mut all: Vec<IslandHit> = chunk_hits?.into_iter().flatten().collect();
        all.sort_by_key(|h| (h.layer_index, h.bbox_px.1, h.bbox_px.0));
        Ok(all)
    });

    result.map_err(PyValueError::new_err)
}
