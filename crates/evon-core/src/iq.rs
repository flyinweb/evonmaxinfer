//! Pure-Rust CPU reference implementations for GGML importance-quantization (`IQ`) MoE ops.
//!
//! Matches `ggml-quants.c` (`IQ2_XXS`, `IQ2_XS`, `IQ1_S`, `IQ1_M`) and `qwen4exp.cpp`
//! (`softmax` over all experts -> top-8 -> renormalized weights -> SwiGLU experts + shared expert).

use crate::iq_tables::{IQ1S_DELTA, IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, KMASK_IQ2XS, KSIGNS_IQ2XS};
use crate::ops::{f16_to_f32, matvec_q4_k_ref, matvec_q8_0_ref};
use crate::{CoreError, DType};

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn check_iq_row(name: &str, src: &[u8], k: usize, block_bytes: usize) -> Result<usize, CoreError> {
    if k == 0 || !k.is_multiple_of(256) {
        return Err(CoreError::InvalidShape(format!(
            "{name} k={k} must be a nonzero multiple of 256"
        )));
    }
    let nb = k / 256;
    let need = nb * block_bytes;
    if src.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "{name} row bytes {} < required {need}",
            src.len()
        )));
    }
    Ok(nb)
}

/// Non-linear 4-bit quantization lookup table matching GGML `kvalues_iq4nl`.
pub const KVALUES_IQ4_NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Dequantizes a single GGML `IQ4_NL` row (32 elements / 18 bytes per block).
pub fn dequantize_iq4_nl_row(raw: &[u8], out: &mut [f32]) -> Result<(), CoreError> {
    let k = out.len();
    if k == 0 || !k.is_multiple_of(32) {
        return Err(CoreError::InvalidShape(format!(
            "IQ4_NL k={k} must be a nonzero multiple of 32"
        )));
    }
    let nb = k / 32;
    let need = nb * 18;
    if raw.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "IQ4_NL row bytes {} < required {need}",
            raw.len()
        )));
    }
    for ib in 0..nb {
        let blk = &raw[ib * 18..(ib + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..18];
        let base = ib * 32;
        for j in 0..16 {
            out[base + j] = d * f32::from(KVALUES_IQ4_NL[usize::from(qs[j] & 0x0F)]);
            out[base + 16 + j] = d * f32::from(KVALUES_IQ4_NL[usize::from(qs[j] >> 4)]);
        }
    }
    Ok(())
}

/// Dequantizes a single GGML `IQ2_XXS` row (`k` elements, multiple of 256; 66 bytes/block).
pub fn dequantize_iq2_xxs_row(src: &[u8], k: usize) -> Result<Vec<f32>, CoreError> {
    let nb = check_iq_row("IQ2_XXS", src, k, 66)?;
    let mut out = vec![0.0f32; k];
    for ib in 0..nb {
        let blk = &src[ib * 66..(ib + 1) * 66];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for ib32 in 0..8 {
            let off = 2 + ib32 * 8;
            let aux0 = u32::from_le_bytes([blk[off], blk[off + 1], blk[off + 2], blk[off + 3]]);
            let aux1 = u32::from_le_bytes([blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7]]);
            let db = d * (0.5 + ((aux1 >> 28) as f32)) * 0.25;
            for l in 0..4 {
                let g_idx = ((aux0 >> (8 * l)) & 0xFF) as usize;
                let grid = IQ2XXS_GRID[g_idx].to_le_bytes();
                let s_idx = ((aux1 >> (7 * l)) & 0x7F) as usize;
                let signs = KSIGNS_IQ2XS[s_idx];
                let base = ib * 256 + ib32 * 32 + l * 8;
                for j in 0..8 {
                    let sgn = if (signs & KMASK_IQ2XS[j]) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out[base + j] = db * f32::from(grid[j]) * sgn;
                }
            }
        }
    }
    Ok(out)
}

/// Dequantizes a single GGML `IQ2_XS` row (`k` elements, multiple of 256; 74 bytes/block).
pub fn dequantize_iq2_xs_row(src: &[u8], k: usize) -> Result<Vec<f32>, CoreError> {
    let nb = check_iq_row("IQ2_XS", src, k, 74)?;
    let mut out = vec![0.0f32; k];
    for ib in 0..nb {
        let blk = &src[ib * 74..(ib + 1) * 74];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for ib32 in 0..8 {
            let sc = blk[66 + ib32];
            let db0 = d * (0.5 + f32::from(sc & 0x0F)) * 0.25;
            let db1 = d * (0.5 + f32::from(sc >> 4)) * 0.25;
            for l in 0..4 {
                let q_off = 2 + (4 * ib32 + l) * 2;
                let q = u16::from_le_bytes([blk[q_off], blk[q_off + 1]]);
                let g_idx = usize::from(q & 511);
                let grid = IQ2XS_GRID[g_idx].to_le_bytes();
                let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
                let dl = if l < 2 { db0 } else { db1 };
                let base = ib * 256 + ib32 * 32 + l * 8;
                for j in 0..8 {
                    let sgn = if (signs & KMASK_IQ2XS[j]) != 0 {
                        -1.0
                    } else {
                        1.0
                    };
                    out[base + j] = dl * f32::from(grid[j]) * sgn;
                }
            }
        }
    }
    Ok(out)
}

/// Dequantizes a single GGML `IQ1_S` row (`k` elements, multiple of 256; 50 bytes/block).
pub fn dequantize_iq1_s_row(src: &[u8], k: usize) -> Result<Vec<f32>, CoreError> {
    let nb = check_iq_row("IQ1_S", src, k, 50)?;
    let mut out = vec![0.0f32; k];
    for ib in 0..nb {
        let blk = &src[ib * 50..(ib + 1) * 50];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for ib32 in 0..8 {
            let qh_off = 34 + ib32 * 2;
            let qh = u16::from_le_bytes([blk[qh_off], blk[qh_off + 1]]);
            let dl = d * ((2 * ((qh >> 12) & 7) + 1) as f32);
            let delta = if (qh & 0x8000) != 0 {
                -IQ1S_DELTA
            } else {
                IQ1S_DELTA
            };
            for l in 0..4 {
                let qs = blk[2 + ib32 * 4 + l];
                let g_idx = usize::from(qs) | (usize::from((qh >> (3 * l)) & 7) << 8);
                let grid = IQ1S_GRID[g_idx].to_le_bytes();
                let base = ib * 256 + ib32 * 32 + l * 8;
                for j in 0..8 {
                    out[base + j] = dl * (f32::from(grid[j] as i8) + delta);
                }
            }
        }
    }
    Ok(out)
}

/// Dequantizes a single GGML `IQ1_M` row (`k` elements, multiple of 256; 56 bytes/block).
pub fn dequantize_iq1_m_row(src: &[u8], k: usize) -> Result<Vec<f32>, CoreError> {
    let nb = check_iq_row("IQ1_M", src, k, 56)?;
    let mut out = vec![0.0f32; k];
    for ib in 0..nb {
        let blk = &src[ib * 56..(ib + 1) * 56];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let scale_u16 =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d = f16_to_f32(scale_u16);

        for ib32 in 0..8 {
            let scw = sc[ib32 / 2];
            let sh = 6 * (ib32 & 1);
            let dl1 = d * ((2 * ((scw >> sh) & 7) + 1) as f32);
            let dl2 = d * ((2 * ((scw >> (sh + 3)) & 7) + 1) as f32);
            let q0 = blk[ib32 * 4];
            let q1 = blk[ib32 * 4 + 1];
            let q2 = blk[ib32 * 4 + 2];
            let q3 = blk[ib32 * 4 + 3];
            let qh0 = blk[32 + ib32 * 2];
            let qh1 = blk[32 + ib32 * 2 + 1];

            let idx = [
                usize::from(q0) | ((usize::from(qh0) << 8) & 0x700),
                usize::from(q1) | ((usize::from(qh0) << 4) & 0x700),
                usize::from(q2) | ((usize::from(qh1) << 8) & 0x700),
                usize::from(q3) | ((usize::from(qh1) << 4) & 0x700),
            ];
            let delta = [
                if (qh0 & 0x08) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh0 & 0x80) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh1 & 0x08) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh1 & 0x80) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            for l in 0..4 {
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                let dl = if l < 2 { dl1 } else { dl2 };
                let base = ib * 256 + ib32 * 32 + l * 8;
                for j in 0..8 {
                    out[base + j] = dl * (f32::from(grid[j] as i8) + delta[l]);
                }
            }
        }
    }
    Ok(out)
}

fn matvec_iq_generic(
    name: &str,
    weights: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
    block_bytes: usize,
    dequant: fn(&[u8], usize) -> Result<Vec<f32>, CoreError>,
) -> Result<Vec<f32>, CoreError> {
    if k == 0 || n == 0 || !k.is_multiple_of(256) || x.len() != k {
        return Err(CoreError::InvalidShape(format!(
            "{name} matvec invalid shape (k={k}, n={n}, x={})",
            x.len()
        )));
    }
    let row_bytes = (k / 256) * block_bytes;
    let need = row_bytes
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidShape(format!("{name} byte size overflow")))?;
    if weights.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "{name} bytes {} < required {need}",
            weights.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    for (r, y) in out.iter_mut().enumerate() {
        let row = dequant(&weights[r * row_bytes..(r + 1) * row_bytes], k)?;
        *y = dot_f32(&row, x);
    }
    Ok(out)
}

/// CPU reference matrix-vector multiply `y = W @ x` for `IQ2_XXS` (`[k, n]` GGML layout).
pub fn matvec_iq2_xxs_ref(
    weights: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Result<Vec<f32>, CoreError> {
    matvec_iq_generic("IQ2_XXS", weights, x, k, n, 66, dequantize_iq2_xxs_row)
}

/// CPU reference matrix-vector multiply `y = W @ x` for `IQ2_XS` (`[k, n]` GGML layout).
pub fn matvec_iq2_xs_ref(
    weights: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Result<Vec<f32>, CoreError> {
    matvec_iq_generic("IQ2_XS", weights, x, k, n, 74, dequantize_iq2_xs_row)
}

/// CPU reference matrix-vector multiply `y = W @ x` for `IQ1_S` (`[k, n]` GGML layout).
pub fn matvec_iq1_s_ref(
    weights: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Result<Vec<f32>, CoreError> {
    matvec_iq_generic("IQ1_S", weights, x, k, n, 50, dequantize_iq1_s_row)
}

/// CPU reference matrix-vector multiply `y = W @ x` for `IQ1_M` (`[k, n]` GGML layout).
pub fn matvec_iq1_m_ref(
    weights: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Result<Vec<f32>, CoreError> {
    matvec_iq_generic("IQ1_M", weights, x, k, n, 56, dequantize_iq1_m_row)
}

/// CPU reference matrix-vector multiply against one expert slice inside a 3D GGML `*_exps` tensor.
pub fn matvec_moe_expert_ref(
    dtype: DType,
    exps_weights: &[u8],
    expert_id: usize,
    x: &[f32],
    k: usize,
    n: usize,
) -> Result<Vec<f32>, CoreError> {
    let expert_bytes = dtype
        .tensor_nbytes(&[k as u64, n as u64])
        .ok_or_else(|| CoreError::InvalidShape(format!("unsupported MoE dtype {dtype:?}")))?;
    let start = expert_id
        .checked_mul(expert_bytes)
        .ok_or_else(|| CoreError::InvalidShape("expert offset overflow".into()))?;
    let end = start
        .checked_add(expert_bytes)
        .ok_or_else(|| CoreError::InvalidShape("expert end overflow".into()))?;
    if end > exps_weights.len() {
        return Err(CoreError::InvalidShape(format!(
            "expert {expert_id} range [{start}, {end}) exceeds len {}",
            exps_weights.len()
        )));
    }
    let slice = &exps_weights[start..end];
    match dtype {
        DType::Iq2Xxs => matvec_iq2_xxs_ref(slice, x, k, n),
        DType::Iq2Xs => matvec_iq2_xs_ref(slice, x, k, n),
        DType::Iq1S => matvec_iq1_s_ref(slice, x, k, n),
        DType::Iq1M => matvec_iq1_m_ref(slice, x, k, n),
        DType::Q4K => matvec_q4_k_ref(slice, x, k, n),
        DType::Q8_0 => matvec_q8_0_ref(slice, x, k, n),
        other => Err(CoreError::InvalidShape(format!(
            "unsupported MoE expert dtype {other:?}"
        ))),
    }
}

/// Qwen4 MoE router: numerically stable `softmax(logits)` -> select `top_k` (descending prob,
/// tie-break smaller expert ID) -> renormalize selected weights so their sum is `1.0`.
pub fn moe_route_top8_ref(
    logits: &[f32],
    top_k: usize,
) -> Result<(Vec<usize>, Vec<f32>), CoreError> {
    if logits.is_empty() || top_k == 0 || top_k > logits.len() {
        return Err(CoreError::InvalidShape(format!(
            "invalid moe_route_top8_ref args (len={}, top_k={top_k})",
            logits.len()
        )));
    }
    let max_v = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = Vec::with_capacity(logits.len());
    let mut sum_exp = 0.0f32;
    for &v in logits {
        let e = (v - max_v).exp();
        probs.push(e);
        sum_exp += e;
    }
    let inv_sum = 1.0 / sum_exp;
    for p in &mut probs {
        *p *= inv_sum;
    }

    let mut ids: Vec<usize> = (0..logits.len()).collect();
    ids.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then_with(|| a.cmp(&b)));
    ids.truncate(top_k);
    let raw_w: Vec<f32> = ids.iter().map(|&i| probs[i]).collect();
    let w_sum: f32 = raw_w.iter().sum();
    let inv_w = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };
    let weights = raw_w.into_iter().map(|w| w * inv_w).collect();
    Ok((ids, weights))
}

/// Full single-layer Qwen4 sparse MoE + shared expert + `EVFM` merge CPU reference.
#[allow(clippy::too_many_arguments)]
pub fn moe_layer_ffn_ref(
    x: &[f32],
    w_router_f32: &[f32],
    w_shexp_gate_f32: &[f32],
    w_gate_shexp_q8_0: &[u8],
    w_up_shexp_q8_0: &[u8],
    w_down_shexp_q8_0: &[u8],
    gate_exps_dtype: DType,
    w_gate_exps: &[u8],
    w_up_exps: &[u8],
    down_exps_dtype: DType,
    w_down_exps: &[u8],
    n_embd: usize,
    n_expert: usize,
    n_expert_used: usize,
    n_ff_exp: usize,
    n_ff_shexp: usize,
) -> Result<Vec<f32>, CoreError> {
    let (router_logits, shexp_out) = crate::ops::ffn_shexp_and_router_ref(
        x,
        w_router_f32,
        w_shexp_gate_f32,
        w_gate_shexp_q8_0,
        w_up_shexp_q8_0,
        w_down_shexp_q8_0,
        n_embd,
        n_expert,
        n_ff_shexp,
    )?;
    let (exp_ids, exp_weights) = moe_route_top8_ref(&router_logits, n_expert_used)?;
    let mut out = shexp_out;
    for (&eid, &ew) in exp_ids.iter().zip(exp_weights.iter()) {
        let g = matvec_moe_expert_ref(gate_exps_dtype, w_gate_exps, eid, x, n_embd, n_ff_exp)?;
        let u = matvec_moe_expert_ref(gate_exps_dtype, w_up_exps, eid, x, n_embd, n_ff_exp)?;
        let mid: Vec<f32> = g
            .iter()
            .zip(u.iter())
            .map(|(&gv, &uv)| silu(gv) * uv)
            .collect();
        let d = matvec_moe_expert_ref(down_exps_dtype, w_down_exps, eid, &mid, n_ff_exp, n_embd)?;
        for (o, &dv) in out.iter_mut().zip(d.iter()) {
            *o += dv * ew;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq_tables::IQ1S_GRID_GPU;

    #[test]
    fn iq1s_grid_matches_gpu_table_exactly() {
        for i in 0..2048 {
            let bytes = IQ1S_GRID[i].to_le_bytes();
            let packed = IQ1S_GRID_GPU[i];
            for j in 0..4 {
                let lo = (packed >> (8 * j)) & 0xF;
                let hi = (packed >> (8 * j + 4)) & 0xF;
                assert_eq!(lo as i32, i32::from(bytes[j] as i8) + 1);
                assert_eq!(hi as i32, i32::from(bytes[j + 4] as i8) + 1);
            }
        }
    }

    #[test]
    fn all_four_iq_dequantizers_match_spec() {
        // IQ2_XXS: d=1.0, ib32=0 has aux0=(1,2,3,4), aux1=(0x0 << 28) -> db=0.5*0.25=0.125
        let mut b_xxs = vec![0u8; 66];
        b_xxs[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        b_xxs[2..6].copy_from_slice(&[1, 2, 3, 4]);
        let d_xxs = dequantize_iq2_xxs_row(&b_xxs, 256).unwrap();
        let g1 = IQ2XXS_GRID[1].to_le_bytes();
        let s0 = KSIGNS_IQ2XS[0];
        let exp0 = 0.125
            * f32::from(g1[0])
            * if (s0 & KMASK_IQ2XS[0]) != 0 {
                -1.0
            } else {
                1.0
            };
        assert!((d_xxs[0] - exp0).abs() < 1e-6);

        // IQ2_XS: d=1.0, sc[0]=0x21 (ls1=1 -> 1.5*0.25, ls2=2 -> 2.5*0.25)
        let mut b_xs = vec![0u8; 74];
        b_xs[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        b_xs[2..4].copy_from_slice(&((5u16 << 9) | 7).to_le_bytes());
        b_xs[66] = 0x21;
        let d_xs = dequantize_iq2_xs_row(&b_xs, 256).unwrap();
        let g7 = IQ2XS_GRID[7].to_le_bytes();
        let s5 = KSIGNS_IQ2XS[5];
        let exp_xs = (1.5 * 0.25)
            * f32::from(g7[0])
            * if (s5 & KMASK_IQ2XS[0]) != 0 {
                -1.0
            } else {
                1.0
            };
        assert!((d_xs[0] - exp_xs).abs() < 1e-6);

        // IQ1_S: d=0.5, qh[0]=0x9001 -> delta=-0.125, scale=2*1+1=3, g_idx=qs[0]|(1<<8)
        let mut b_1s = vec![0u8; 50];
        b_1s[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        b_1s[2] = 17;
        b_1s[34..36].copy_from_slice(&0x9001u16.to_le_bytes());
        let d_1s = dequantize_iq1_s_row(&b_1s, 256).unwrap();
        let g1s = IQ1S_GRID[17 | 0x100].to_le_bytes();
        assert!((d_1s[0] - (0.5 * 3.0 * (f32::from(g1s[0] as i8) - 0.125))).abs() < 1e-6);

        // IQ1_M: assemble scale_u16 = 0x3C00 (1.0f16) across sc[0..4] top nibbles
        let mut b_1m = vec![0u8; 56];
        b_1m[0] = 9;
        b_1m[32] = 0x09; // g0 hi=1, delta0=-0.125
                         // sc[0]=0x0001 (bits12..15=0, ls0=1 -> dl1=3), sc[1]=0x0000, sc[2]=0xC000 (0x0C00), sc[3]=0x3000
        b_1m[48..50].copy_from_slice(&0x0001u16.to_le_bytes());
        b_1m[50..52].copy_from_slice(&0x0000u16.to_le_bytes());
        b_1m[52..54].copy_from_slice(&0xC000u16.to_le_bytes());
        b_1m[54..56].copy_from_slice(&0x3000u16.to_le_bytes());
        let d_1m = dequantize_iq1_m_row(&b_1m, 256).unwrap();
        let g1m = IQ1S_GRID[9 | 0x100].to_le_bytes();
        assert!((d_1m[0] - (1.0 * 3.0 * (f32::from(g1m[0] as i8) - 0.125))).abs() < 1e-6);
    }

    #[test]
    fn iq_shape_errors_and_router_invariants() {
        assert!(dequantize_iq2_xxs_row(&[], 128).is_err());
        assert!(dequantize_iq2_xs_row(&[0u8; 10], 256).is_err());
        assert!(dequantize_iq1_s_row(&[0u8; 50], 0).is_err());
        assert!(dequantize_iq1_m_row(&[0u8; 10], 256).is_err());

        let mut logits = vec![-2.0f32; 256];
        logits[7] = 5.0;
        logits[3] = 5.0; // tie with 7 -> smaller index 3 must come first
        logits[42] = 4.0;
        for (i, &id) in [10usize, 11, 12, 13, 14].iter().enumerate() {
            logits[id] = 3.0 - i as f32 * 0.1;
        }
        let (ids, w) = moe_route_top8_ref(&logits, 8).unwrap();
        assert_eq!(ids, vec![3, 7, 42, 10, 11, 12, 13, 14]);
        let sum: f32 = w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((w[0] - w[1]).abs() < 1e-6);
        assert!(w.windows(2).all(|p| p[0] >= p[1]));
    }
}
