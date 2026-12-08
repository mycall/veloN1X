//! Host conversions for the FP4-Local storage formats.

/// E2M1 code (sign in bit 3) -> value.
pub const E2M1: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];

/// OCP E4M3 ("fn": no infinities, 0x7F/0xFF = NaN) byte -> f32, exact.
pub fn e4m3(b: u8) -> f32 {
    let s = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let e = ((b >> 3) & 0xF) as i32;
    let m = (b & 7) as f32;
    if e == 15 && (b & 7) == 7 { return f32::NAN; }
    if e == 0 { s * m / 8.0 * 2f32.powi(-6) } else { s * (1.0 + m / 8.0) * 2f32.powi(e - 7) }
}

/// The PLE table has one global scale for the whole model. For each E4M3
/// group scale, keep the low and high FP16 bytes for all 16 E2M1 codes.
pub(crate) struct PleRowDecoder(Box<[[[u8; 16]; 2]; 256]>);

impl PleRowDecoder {
    pub(crate) fn new(global_scale: f32) -> Self {
        let mut table = Box::new([[[0; 16]; 2]; 256]);
        for (scale_byte, planes) in table.iter_mut().enumerate() {
            let scale = e4m3(scale_byte as u8) * global_scale;
            for (code, &value) in E2M1.iter().enumerate() {
                let [lo, hi] = half::f16::from_f32(value * scale).to_bits().to_le_bytes();
                planes[0][code] = lo;
                planes[1][code] = hi;
            }
        }
        Self(table)
    }

    /// 80 packed bytes followed by 10 group scales yield 160 FP16 values.
    pub(crate) fn decode(&self, raw: &[u8], out: &mut [u16]) {
        let codes = raw[..80].chunks_exact(8);
        let scales = &raw[80..90];
        for ((packed, &scale), dst) in codes.zip(scales).zip(out[..160].chunks_exact_mut(16)) {
            let planes = &self.0[scale as usize];
            #[cfg(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little"))]
            // SAFETY: packed has 8 bytes, each table 16 bytes, and dst has 16 writable u16s.
            // ST2 interleaves the low and high bytes in the native little-endian layout.
            unsafe {
                use std::arch::aarch64::*;
                let bytes = vld1_u8(packed.as_ptr());
                let both = vcombine_u8(bytes, bytes);
                let codes = vzip1q_u8(vandq_u8(both, vdupq_n_u8(15)), vshrq_n_u8::<4>(both));
                let lo = vqtbl1q_u8(vld1q_u8(planes[0].as_ptr()), codes);
                let hi = vqtbl1q_u8(vld1q_u8(planes[1].as_ptr()), codes);
                vst2q_u8(dst.as_mut_ptr().cast(), uint8x16x2_t(lo, hi));
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "neon", target_endian = "little")))]
            for (pair, &byte) in dst.chunks_exact_mut(2).zip(packed) {
                let lookup = |code: u8| u16::from_le_bytes([planes[0][code as usize], planes[1][code as usize]]);
                pair[0] = lookup(byte & 15);
                pair[1] = lookup(byte >> 4);
            }
        }
    }
}

/// Scalar reference used by --wp05-xcheck and --wp05-off row.
pub(crate) fn ple_row_reference(raw: &[u8], gs: f32, out: &mut [u16]) {
    for b in 0..10 {
        let s = e4m3(raw[80 + b]) * gs;
        for j in 0..8 {
            let byte = raw[b * 8 + j];
            out[b * 16 + 2 * j] = half::f16::from_f32(E2M1[(byte & 0xF) as usize] * s).to_bits();
            out[b * 16 + 2 * j + 1] = half::f16::from_f32(E2M1[(byte >> 4) as usize] * s).to_bits();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_packed_bytes_and_scales_match_scalar() {
        // A different scale in each group catches cross-group indexing. Each byte
        // appears at every scale. Both nibbles, signed zeros and NaN scales are exercised.
        for gs in [3.3242e-5, f32::from_bits(1), 2f32.powi(-24), 1.00048828125, 65504.0] {
            let decoder = PleRowDecoder::new(gs);
            let mut raw = [0u8; 91];
            let row = &mut raw[1..];
            let mut expected = [0u16; 160];
            let mut actual = [0x1234; 162];
            for scale in 0u8..=255 {
                for (group, byte) in row[80..].iter_mut().enumerate() {
                    *byte = scale.wrapping_add(group as u8);
                }
                for start in (0..256).step_by(8) {
                    for (i, byte) in row[..80].iter_mut().enumerate() {
                        *byte = (start + i) as u8;
                    }
                    ple_row_reference(row, gs, &mut expected);
                    decoder.decode(row, &mut actual[1..161]);
                    assert_eq!(actual[1..161], expected, "scale={scale}, start={start}, gs={gs}");
                }
            }
            assert_eq!((actual[0], actual[161]), (0x1234, 0x1234));
        }
    }
}
