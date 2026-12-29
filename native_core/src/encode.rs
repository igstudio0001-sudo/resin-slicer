//! Fast binary RLE encoders for Elegoo `.goo` v1.2, Anycubic `.pwmb` (PW0),
//! and internal tight-crop RLE+zlib layer compression.

use std::io::{Read, Write};

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use numpy::PyReadonlyArray2;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Maximum run length representable in a 28-bit Elegoo `.goo` RLE chunk.
const GOO_MAX_RUN: usize = 0x0FFF_FFFF;
/// Maximum run length for PW0 extended colors (0x0 and 0xF): 12 bits.
const PW0_EXT_LIMIT: usize = 0x0FFF;
/// Maximum run length for PW0 intermediate shades (0x1..=0xE): 4 bits.
const PW0_SHORT_LIMIT: usize = 0x0F;

/// Encode a contiguous pixel buffer into Elegoo `.goo` v1.2 RLE payload + checksum.
///
/// Format rules (Elegoo GOO Format Spec v1.2):
/// - Covers 100% of `pixels.len()` pixels in row-major order.
/// - Header byte: `[type:2][len_width:2][len_low_nibble:4]`:
///   - `0b00`: all-black (`0x00`)
///   - `0b01`: greyscale (`0x01..=0xFE`), followed immediately by 1 grey byte
///   - `0b11`: all-white (`0xFF`)
/// - Length width selector (`len_width`):
///   - `0b00`: 4-bit length (`1..=15`) -> 0 extra bytes
///   - `0b01`: 12-bit length (`16..=4095`) -> 1 extra byte (`len >> 4`)
///   - `0b10`: 20-bit length (`4096..=1_048_575`) -> 2 extra bytes LE
///   - `0b11`: 28-bit length (`1_048_576..=268_435_455`) -> 3 extra bytes LE
/// - Checksum byte = `(-sum(payload_bytes)) & 0xFF`.
pub(crate) fn encode_goo_rle_slice(pixels: &[u8]) -> (Vec<u8>, u8) {
    if pixels.is_empty() {
        return (Vec::new(), 0);
    }

    // Reserve a modest estimate to avoid repeated reallocations on 6K-16K frames.
    let mut out = Vec::with_capacity((pixels.len() / 32).max(256));
    let mut i = 0usize;
    let n = pixels.len();

    while i < n {
        let val = pixels[i];
        let start = i;
        i += 1;
        while i < n && pixels[i] == val {
            i += 1;
        }
        let mut rem = i - start;

        let chunk_type: u8 = match val {
            0x00 => 0b00,
            0xFF => 0b11,
            _ => 0b01,
        };

        while rem > 0 {
            let count = rem.min(GOO_MAX_RUN);
            rem -= count;
            write_goo_chunk(&mut out, chunk_type, val, count);
        }
    }

    let sum: u8 = out.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    let checksum = sum.wrapping_neg();
    (out, checksum)
}

#[inline]
fn write_goo_chunk(out: &mut Vec<u8>, chunk_type: u8, gray_val: u8, count: usize) {
    let type_bits = chunk_type << 6;
    let low_nibble = (count & 0x0F) as u8;

    if count <= 0x0F {
        out.push(type_bits | (0b00 << 4) | low_nibble);
        if chunk_type == 0b01 {
            out.push(gray_val);
        }
    } else if count <= 0x0FFF {
        out.push(type_bits | (0b01 << 4) | low_nibble);
        if chunk_type == 0b01 {
            out.push(gray_val);
        }
        out.push(((count >> 4) & 0xFF) as u8);
    } else if count <= 0x000F_FFFF {
        out.push(type_bits | (0b10 << 4) | low_nibble);
        if chunk_type == 0b01 {
            out.push(gray_val);
        }
        out.push(((count >> 4) & 0xFF) as u8);
        out.push(((count >> 12) & 0xFF) as u8);
    } else {
        out.push(type_bits | (0b11 << 4) | low_nibble);
        if chunk_type == 0b01 {
            out.push(gray_val);
        }
        out.push(((count >> 4) & 0xFF) as u8);
        out.push(((count >> 12) & 0xFF) as u8);
        out.push(((count >> 20) & 0xFF) as u8);
    }
}

/// Encode a contiguous pixel buffer into Anycubic 4-bit PW0 RLE payload + lit count.
///
/// Format rules (compatible with `slicer/exporters/pwmb.py` & UVtools):
/// - Upper 4 bits of each pixel (`v >> 4`) select one of 16 grey levels `0..=15`.
/// - Colors `0` (black) and `15` (white): 2 bytes `(col << 4) | (len >> 8)`, `len & 0xFF`
///   with max run length `4095`.
/// - Intermediate colors `1..=14`: 1 byte `(col << 4) | len` with max run length `15`.
/// - `lit_count` counts non-zero input pixels (`v != 0`).
pub(crate) fn encode_pw0_rle_slice(pixels: &[u8]) -> (Vec<u8>, usize) {
    if pixels.is_empty() {
        return (Vec::new(), 0);
    }

    let mut out = Vec::with_capacity((pixels.len() / 32).max(256));
    let mut lit_count = 0usize;
    let mut i = 0usize;
    let n = pixels.len();

    while i < n {
        let p0 = pixels[i];
        let col = p0 >> 4;
        if p0 != 0 {
            lit_count += 1;
        }
        let start = i;
        i += 1;
        while i < n && (pixels[i] >> 4) == col {
            if pixels[i] != 0 {
                lit_count += 1;
            }
            i += 1;
        }
        let mut rem = i - start;

        if col == 0 || col == 15 {
            while rem > 0 {
                let clen = rem.min(PW0_EXT_LIMIT);
                rem -= clen;
                out.push((col << 4) | ((clen >> 8) as u8 & 0x0F));
                out.push((clen & 0xFF) as u8);
            }
        } else {
            while rem > 0 {
                let clen = rem.min(PW0_SHORT_LIMIT);
                rem -= clen;
                out.push((col << 4) | (clen as u8 & 0x0F));
            }
        }
    }

    (out, lit_count)
}

/// Internal tight-crop RLE+zlib layer encoder (binary-compatible with `slicer/engine/raster_ops.py`).
///
/// Uncompressed layout:
/// - `[h: u32 LE, w: u32 LE, n_runs: u32 LE]` (12 bytes)
/// - `lengths: [u32 LE; n_runs]`
/// - `vals: [u8; n_runs]`
pub(crate) fn encode_layer_rle_zlib(pixels: &[u8], h: u32, w: u32) -> Vec<u8> {
    let total = (h as usize) * (w as usize);
    if total == 0 || pixels.is_empty() {
        return Vec::new();
    }

    let mut lengths: Vec<u32> = Vec::with_capacity(256);
    let mut vals: Vec<u8> = Vec::with_capacity(256);
    let mut i = 0usize;
    let n = pixels.len().min(total);

    while i < n {
        let v = pixels[i];
        let start = i;
        i += 1;
        while i < n && pixels[i] == v {
            i += 1;
        }
        lengths.push((i - start) as u32);
        vals.push(v);
    }

    let n_runs = lengths.len() as u32;
    let mut raw = Vec::with_capacity(12 + lengths.len() * 4 + vals.len());
    raw.extend_from_slice(&h.to_le_bytes());
    raw.extend_from_slice(&w.to_le_bytes());
    raw.extend_from_slice(&n_runs.to_le_bytes());
    for &len in &lengths {
        raw.extend_from_slice(&len.to_le_bytes());
    }
    raw.extend_from_slice(&vals);

    let mut encoder = ZlibEncoder::new(Vec::with_capacity(raw.len() / 2 + 16), Compression::fast());
    let _ = encoder.write_all(&raw);
    encoder.finish().unwrap_or_default()
}

/// Decode a layer payload (`"rle_u8_zlib"` or `"raw_u8_zlib"`) directly into a
/// binary lit mask (`0` or `1` per pixel where `val > lit_thresh`).
pub(crate) fn decode_layer_lit_mask(
    data: &[u8],
    encoding: &str,
    expected_w: usize,
    expected_h: usize,
    lit_thresh: u8,
) -> Result<(usize, usize, Vec<u8>), String> {
    if data.is_empty() || expected_w == 0 || expected_h == 0 {
        return Ok((expected_h, expected_w, vec![0u8; expected_h * expected_w]));
    }

    let mut decoder = ZlibDecoder::new(data);
    let mut raw = Vec::new();
    decoder
        .read_to_end(&mut raw)
        .map_err(|e| format!("zlib decompress failed: {e}"))?;

    if encoding == "raw_u8_zlib" {
        let total = expected_w * expected_h;
        if raw.len() != total {
            return Err(format!(
                "raw_u8_zlib length mismatch: expected {} ({}x{}), got {}",
                total,
                expected_w,
                expected_h,
                raw.len()
            ));
        }
        let mask: Vec<u8> = raw
            .into_iter()
            .map(|v| u8::from(v > lit_thresh))
            .collect();
        return Ok((expected_h, expected_w, mask));
    }

    // Default: "rle_u8_zlib" format ([h: u32, w: u32, n: u32, lengths: u32[n], vals: u8[n]])
    if raw.len() < 12 {
        return Err("rle_u8_zlib buffer shorter than 12-byte header".to_string());
    }
    let h = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let w = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    let n_runs = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;

    let vals_offset = 12usize
        .checked_add(n_runs.checked_mul(4).ok_or("rle run count overflow")?)
        .ok_or("rle offset overflow")?;
    let needed = vals_offset
        .checked_add(n_runs)
        .ok_or("rle total size overflow")?;
    if raw.len() < needed {
        return Err(format!(
            "rle_u8_zlib buffer truncated: need {} bytes, got {}",
            needed,
            raw.len()
        ));
    }

    let total = h.checked_mul(w).ok_or("layer dimension overflow")?;
    let mut mask = vec![0u8; total];
    let mut pos = 0usize;
    for k in 0..n_runs {
        let lo = 12 + k * 4;
        let run_len = u32::from_le_bytes([raw[lo], raw[lo + 1], raw[lo + 2], raw[lo + 3]]) as usize;
        let val = raw[vals_offset + k];
        let end = pos.saturating_add(run_len).min(total);
        if val > lit_thresh && end > pos {
            mask[pos..end].fill(1u8);
        }
        pos = end;
        if pos >= total {
            break;
        }
    }

    Ok((h, w, mask))
}

/// Extract contiguous `u8` pixels from any 2D NumPy `uint8` array view (contiguous or strided).
fn extract_u8_image(arr: numpy::ndarray::ArrayView2<'_, u8>) -> Vec<u8> {
    if let Some(slice) = arr.as_slice() {
        return slice.to_vec();
    }
    let (h, w) = arr.dim();
    let mut buf = Vec::with_capacity(h * w);
    for r in 0..h {
        for c in 0..w {
            buf.push(arr[[r, c]]);
        }
    }
    buf
}

/// PyO3 binding: encode an 8-bit grayscale `(H, W)` image to Elegoo `.goo` v1.2 RLE.
///
/// Returns `(payload_bytes, checksum_byte)`.
#[pyfunction]
pub fn encode_goo_rle<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, u8>,
) -> PyResult<(Bound<'py, PyBytes>, u8)> {
    let arr = img.as_array();
    let (h, w) = arr.dim();
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("img must have non-zero width and height"));
    }
    let (payload, checksum) = if let Some(slice) = arr.as_slice() {
        py.allow_threads(|| encode_goo_rle_slice(slice))
    } else {
        let owned = extract_u8_image(arr);
        py.allow_threads(|| encode_goo_rle_slice(&owned))
    };
    Ok((PyBytes::new(py, &payload), checksum))
}

/// PyO3 binding: encode an 8-bit grayscale `(H, W)` image to Anycubic 4-bit PW0 RLE.
///
/// Returns `(payload_bytes, lit_count)`.
#[pyfunction]
pub fn encode_pw0_rle<'py>(
    py: Python<'py>,
    img: PyReadonlyArray2<'py, u8>,
) -> PyResult<(Bound<'py, PyBytes>, usize)> {
    let arr = img.as_array();
    let (h, w) = arr.dim();
    if h == 0 || w == 0 {
        return Err(PyValueError::new_err("img must have non-zero width and height"));
    }
    let (payload, lit_count) = if let Some(slice) = arr.as_slice() {
        py.allow_threads(|| encode_pw0_rle_slice(slice))
    } else {
        let owned = extract_u8_image(arr);
        py.allow_threads(|| encode_pw0_rle_slice(&owned))
    };
    Ok((PyBytes::new(py, &payload), lit_count))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_goo_rle(data: &[u8], expected_len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(expected_len);
        let mut i = 0usize;
        while i < data.len() {
            let b0 = data[i];
            i += 1;
            let ty = (b0 >> 6) & 0x03;
            let len_sel = (b0 >> 4) & 0x03;
            let val = match ty {
                0b00 => 0x00,
                0b11 => 0xFF,
                0b01 => {
                    let g = data[i];
                    i += 1;
                    g
                }
                _ => panic!("unexpected diff chunk in test"),
            };
            let mut count = (b0 & 0x0F) as usize;
            if len_sel >= 1 {
                count |= (data[i] as usize) << 4;
                i += 1;
            }
            if len_sel >= 2 {
                count |= (data[i] as usize) << 12;
                i += 1;
            }
            if len_sel >= 3 {
                count |= (data[i] as usize) << 20;
                i += 1;
            }
            out.resize(out.len() + count, val);
        }
        out
    }

    #[test]
    fn test_goo_rle_roundtrip_and_checksum() {
        let mut pixels = vec![0u8; 5000];
        pixels.extend(std::iter::repeat(128u8).take(17));
        pixels.extend(std::iter::repeat(255u8).take(70000));
        pixels.extend(std::iter::repeat(42u8).take(5));
        let (encoded, csum) = encode_goo_rle_slice(&pixels);
        let check: u8 = encoded
            .iter()
            .fold(0u8, |acc, &b| acc.wrapping_add(b))
            .wrapping_add(csum);
        assert_eq!(check, 0);
        let decoded = decode_goo_rle(&encoded, pixels.len());
        assert_eq!(decoded, pixels);
    }

    #[test]
    fn test_pw0_rle_counts() {
        let mut pixels = vec![0u8; 4100];
        pixels.extend(std::iter::repeat(0x80u8).take(20));
        pixels.extend(std::iter::repeat(0xFFu8).take(100));
        let (encoded, lit) = encode_pw0_rle_slice(&pixels);
        assert_eq!(lit, 120);
        assert!(!encoded.is_empty());
    }
}
