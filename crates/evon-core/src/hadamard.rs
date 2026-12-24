//! Deterministic 256-dim Signed Walsh-Hadamard Transform (`HyperHadamard-256`).
//!
//! Bit-for-bit aligned with the Metal kernels in `crates/evon-metal/shaders/hyper_hadamard_256.metal`
//! and the verified C++/Metal engine (`EVON_KV_HADAMARD=1`).

use crate::CoreError;

/// Fixed head dimension for Qwen4-35B-A3B QSA attention.
pub const HADAMARD_DIM: usize = 256;

/// Normalization factor `1 / sqrt(256)`.
const INV_SQRT_256: f32 = 0.0625;

/// Deterministic Rademacher sign `s[i] in {-1.0, +1.0}` for index `i`.
#[inline]
#[must_use]
pub const fn rademacher_sign_256(i: u32) -> f32 {
    let mut h = i.wrapping_add(1).wrapping_mul(0x9e37_79b1);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    if (h & 1) != 0 {
        -1.0
    } else {
        1.0
    }
}

/// CPU reference implementation of normalized signed Walsh-Hadamard-256 rotation.
#[derive(Debug, Default, Clone, Copy)]
pub struct HyperHadamard256;

impl HyperHadamard256 {
    /// Forward transform: `y = (1/16) * H_256(s * x)` applied per 256-float row.
    pub fn forward_rows(input: &[f32], output: &mut [f32]) -> Result<(), CoreError> {
        Self::transform_rows(input, output, false)
    }

    /// Inverse transform: `x = (1/16) * s * H_256(y)` applied per 256-float row.
    pub fn inverse_rows(input: &[f32], output: &mut [f32]) -> Result<(), CoreError> {
        Self::transform_rows(input, output, true)
    }

    /// Fused inverse transform + sigmoid gating (`HADG`): `out[i] = inv(x)[i] * sigmoid(gate[i])`.
    pub fn inverse_gated_rows(
        input: &[f32],
        gate: &[f32],
        output: &mut [f32],
    ) -> Result<(), CoreError> {
        if input.len() != gate.len() || input.len() != output.len() {
            return Err(CoreError::InvalidShape(
                "input, gate, and output must have identical length".into(),
            ));
        }
        Self::transform_rows(input, output, true)?;
        for (y, &g) in output.iter_mut().zip(gate.iter()) {
            *y /= 1.0 + (-g).exp();
        }
        Ok(())
    }

    fn transform_rows(input: &[f32], output: &mut [f32], inv: bool) -> Result<(), CoreError> {
        if input.len() != output.len() || !input.len().is_multiple_of(HADAMARD_DIM) {
            return Err(CoreError::InvalidShape(format!(
                "lengths must match and be multiples of {HADAMARD_DIM}, got {} and {}",
                input.len(),
                output.len()
            )));
        }
        let mut buf = [0.0f32; HADAMARD_DIM];
        for (src, dst) in input
            .chunks_exact(HADAMARD_DIM)
            .zip(output.chunks_exact_mut(HADAMARD_DIM))
        {
            for (i, (&x, b)) in src.iter().zip(buf.iter_mut()).enumerate() {
                *b = if inv {
                    x
                } else {
                    x * rademacher_sign_256(i as u32)
                };
            }
            let mut len = 1usize;
            while len < HADAMARD_DIM {
                let step = len << 1;
                let mut i = 0usize;
                while i < HADAMARD_DIM {
                    for j in 0..len {
                        let u = buf[i + j];
                        let v = buf[i + j + len];
                        buf[i + j] = u + v;
                        buf[i + j + len] = u - v;
                    }
                    i += step;
                }
                len = step;
            }
            for (i, (&b, y)) in buf.iter().zip(dst.iter_mut()).enumerate() {
                let val = b * INV_SQRT_256;
                *y = if inv {
                    val * rademacher_sign_256(i as u32)
                } else {
                    val
                };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_norm_preservation() {
        let mut x = [0.0f32; HADAMARD_DIM * 2];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin() * 3.0) + if i % 64 == 7 { 25.0 } else { 0.0 };
        }
        let mut y = [0.0f32; HADAMARD_DIM * 2];
        let mut z = [0.0f32; HADAMARD_DIM * 2];
        HyperHadamard256::forward_rows(&x, &mut y).unwrap();
        HyperHadamard256::inverse_rows(&y, &mut z).unwrap();

        let max_err = x
            .iter()
            .zip(z.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "roundtrip max_err={max_err}");

        // Rotation suppresses extreme channel outlier peaks for Q4_0 quantization
        let peak_in = x[..HADAMARD_DIM]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        let peak_rot = y[..HADAMARD_DIM]
            .iter()
            .map(|v| v.abs())
            .fold(0.0f32, f32::max);
        assert!(
            peak_rot < peak_in * 0.5,
            "expected outlier spread: in={peak_in}, rot={peak_rot}"
        );
    }

    #[test]
    fn inverse_gated_matches_two_step() {
        let x: Vec<f32> = (0..HADAMARD_DIM).map(|i| (i as f32 * 0.11).cos()).collect();
        let g: Vec<f32> = (0..HADAMARD_DIM).map(|i| (i as f32 * 0.05) - 4.0).collect();
        let mut fused = vec![0.0f32; HADAMARD_DIM];
        let mut sep = vec![0.0f32; HADAMARD_DIM];
        HyperHadamard256::inverse_gated_rows(&x, &g, &mut fused).unwrap();
        HyperHadamard256::inverse_rows(&x, &mut sep).unwrap();
        for (a, &gi) in sep.iter_mut().zip(g.iter()) {
            *a /= 1.0 + (-gi).exp();
        }
        let max_err = fused
            .iter()
            .zip(sep.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-6);
    }
}
