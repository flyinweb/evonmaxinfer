//! `Q4_0` block packing/unpacking (`32` values per block, `f16` scale + 16 packed bytes).

/// Elements per `Q4_0` block.
pub const Q4_0_BLOCK_SIZE: usize = 32;

/// Compact 18-byte `Q4_0` quantization block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockQ4_0 {
    /// Block scale factor (`max(|x|) / -8.0` stored as f32 for portable arithmetic).
    pub scale: f32,
    /// Two 4-bit unsigned codes (`q + 8`) packed per byte.
    pub qs: [u8; Q4_0_BLOCK_SIZE / 2],
}

/// Quantizes 32 floats into a [`BlockQ4_0`].
#[must_use]
pub fn pack_q4_0_block(src: &[f32; Q4_0_BLOCK_SIZE]) -> BlockQ4_0 {
    let mut amax = 0.0f32;
    let mut vmax = 0.0f32;
    for &x in src {
        if x.abs() > amax {
            amax = x.abs();
            vmax = x;
        }
    }
    let scale = vmax / -8.0;
    let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
    let mut qs = [0u8; Q4_0_BLOCK_SIZE / 2];
    for i in 0..(Q4_0_BLOCK_SIZE / 2) {
        let q0 = ((src[i] * inv_scale + 8.5).floor() as i32).clamp(0, 15) as u8;
        let q1 = ((src[i + 16] * inv_scale + 8.5).floor() as i32).clamp(0, 15) as u8;
        qs[i] = q0 | (q1 << 4);
    }
    BlockQ4_0 { scale, qs }
}

/// Dequantizes a [`BlockQ4_0`] back into 32 floats.
#[must_use]
pub fn unpack_q4_0_block(blk: &BlockQ4_0) -> [f32; Q4_0_BLOCK_SIZE] {
    let mut dst = [0.0f32; Q4_0_BLOCK_SIZE];
    for i in 0..(Q4_0_BLOCK_SIZE / 2) {
        let b = blk.qs[i];
        let x0 = (i32::from(b & 0x0f) - 8) as f32;
        let x1 = (i32::from(b >> 4) - 8) as f32;
        dst[i] = x0 * blk.scale;
        dst[i + 16] = x1 * blk.scale;
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;
    use evon_core::{HyperHadamard256, HADAMARD_DIM};

    #[test]
    fn hyperhadamard_reduces_q4_0_outlier_mse() {
        let mut x = [0.0f32; HADAMARD_DIM];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (i as f32 * 0.23).sin() * 0.5;
        }
        // Realistic LLM attention head: several outlier channels spread across blocks.
        for &idx in &[5usize, 37, 73, 109, 133, 197, 229] {
            x[idx] = if idx % 2 == 0 { 16.0 } else { -16.0 };
        }

        // Unrotated Q4_0 MSE
        let mut raw_recon = [0.0f32; HADAMARD_DIM];
        for i in 0..8 {
            let blk: [f32; 32] = x[i * 32..(i + 1) * 32].try_into().unwrap();
            let rec = unpack_q4_0_block(&pack_q4_0_block(&blk));
            raw_recon[i * 32..(i + 1) * 32].copy_from_slice(&rec);
        }
        let mse_raw: f32 = x
            .iter()
            .zip(raw_recon.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();

        // HyperHadamard-256 rotated Q4_0 MSE
        let mut rot = [0.0f32; HADAMARD_DIM];
        HyperHadamard256::forward_rows(&x, &mut rot).unwrap();
        let mut rot_q = [0.0f32; HADAMARD_DIM];
        for i in 0..8 {
            let blk: [f32; 32] = rot[i * 32..(i + 1) * 32].try_into().unwrap();
            let rec = unpack_q4_0_block(&pack_q4_0_block(&blk));
            rot_q[i * 32..(i + 1) * 32].copy_from_slice(&rec);
        }
        let mut had_recon = [0.0f32; HADAMARD_DIM];
        HyperHadamard256::inverse_rows(&rot_q, &mut had_recon).unwrap();
        let mse_had: f32 = x
            .iter()
            .zip(had_recon.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum();

        assert!(
            mse_had < mse_raw,
            "expected HyperHadamard to lower MSE on multi-outlier head: raw={mse_raw}, had={mse_had}"
        );
    }
}
