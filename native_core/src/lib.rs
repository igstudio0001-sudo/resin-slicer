//! `resin_core` — PyO3 (`abi3-py312`) native Rust acceleration module for `resin_slicer` v2.
//!
//! Exports:
//! - `PreparedMesh`, `EncodedLayer`, `slice_layers` (`raster`)
//! - `MeshBVH` (`bvh`)
//! - `SparseSDF`, `SuctionCupReport` (`sdf`)
//! - `IslandHit`, `find_islands` (`islands`)
//! - `encode_goo_rle`, `encode_pw0_rle` (`encode`)
//! - `version`

mod bvh;
mod encode;
mod islands;
mod raster;
mod sdf;

use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Extract `(N, 3)` `float32` vertex array (contiguous or strided) into `Vec<[f32; 3]>`.
pub(crate) fn extract_verts(verts: &PyReadonlyArray2<'_, f32>) -> PyResult<Vec<[f32; 3]>> {
    let arr = verts.as_array();
    let (n, cols) = arr.dim();
    if cols != 3 {
        return Err(PyValueError::new_err(format!(
            "Expected vertex array with shape (N, 3), got ({n}, {cols})"
        )));
    }
    let mut out = Vec::with_capacity(n);
    if let Some(slice) = arr.as_slice() {
        for chunk in slice.chunks_exact(3) {
            out.push([chunk[0], chunk[1], chunk[2]]);
        }
    } else {
        for i in 0..n {
            out.push([arr[[i, 0]], arr[[i, 1]], arr[[i, 2]]]);
        }
    }
    Ok(out)
}

/// Extract `(M, 3)` `uint32` triangle face index array and validate bounds against `num_verts`.
pub(crate) fn extract_faces(
    faces: &PyReadonlyArray2<'_, u32>,
    num_verts: usize,
) -> PyResult<Vec<[u32; 3]>> {
    let arr = faces.as_array();
    let (m, cols) = arr.dim();
    if cols != 3 {
        return Err(PyValueError::new_err(format!(
            "Expected face array with shape (M, 3), got ({m}, {cols})"
        )));
    }
    let mut out = Vec::with_capacity(m);
    let max_v = num_verts as u32;
    if let Some(slice) = arr.as_slice() {
        for chunk in slice.chunks_exact(3) {
            if chunk[0] >= max_v || chunk[1] >= max_v || chunk[2] >= max_v {
                return Err(PyValueError::new_err(format!(
                    "Face index out of bounds for {num_verts} vertices: [{}, {}, {}]",
                    chunk[0], chunk[1], chunk[2]
                )));
            }
            out.push([chunk[0], chunk[1], chunk[2]]);
        }
    } else {
        for i in 0..m {
            let f = [arr[[i, 0]], arr[[i, 1]], arr[[i, 2]]];
            if f[0] >= max_v || f[1] >= max_v || f[2] >= max_v {
                return Err(PyValueError::new_err(format!(
                    "Face index out of bounds for {num_verts} vertices: [{}, {}, {}]",
                    f[0], f[1], f[2]
                )));
            }
            out.push(f);
        }
    }
    Ok(out)
}

/// Fetch an optional field from either a Python `dict` or an object/dataclass attribute.
pub(crate) fn extract_field<'py, T>(obj: &Bound<'py, PyAny>, name: &str) -> PyResult<Option<T>>
where
    T: FromPyObject<'py>,
{
    if let Some(val) = extract_field_any(obj, name)? {
        return Ok(Some(val.extract()?));
    }
    Ok(None)
}

/// Fetch an optional raw `Bound<'py, PyAny>` field from a Python `dict` or attribute.
pub(crate) fn extract_field_any<'py>(
    obj: &Bound<'py, PyAny>,
    name: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if let Ok(dict) = obj.downcast::<PyDict>() {
        if let Some(val) = dict.get_item(name)? {
            if !val.is_none() {
                return Ok(Some(val));
            }
        }
        return Ok(None);
    }
    match obj.getattr(name) {
        Ok(attr) if !attr.is_none() => Ok(Some(attr)),
        _ => Ok(None),
    }
}

/// Poll an optional `threading.Event`-compatible cancel token (`cancel_flag.is_set()`).
pub(crate) fn check_cancel(cancel_flag: &Option<Bound<'_, PyAny>>) -> PyResult<bool> {
    if let Some(flag) = cancel_flag {
        if !flag.is_none() {
            return flag.call_method0("is_set")?.is_truthy();
        }
    }
    Ok(false)
}

/// Return crate version string.
#[pyfunction]
fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Python extension module entry point (`resin_core`).
#[pymodule]
fn resin_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<raster::PreparedMesh>()?;
    m.add_class::<raster::EncodedLayer>()?;
    m.add_class::<bvh::MeshBVH>()?;
    m.add_class::<sdf::SparseSDF>()?;
    m.add_class::<sdf::SuctionCupReport>()?;
    m.add_class::<islands::IslandHit>()?;

    m.add_function(wrap_pyfunction!(raster::slice_layers, m)?)?;
    m.add_function(wrap_pyfunction!(islands::find_islands, m)?)?;
    m.add_function(wrap_pyfunction!(encode::encode_goo_rle, m)?)?;
    m.add_function(wrap_pyfunction!(encode::encode_pw0_rle, m)?)?;
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}
