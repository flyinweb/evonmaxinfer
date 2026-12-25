//! CPU reference implementations for fused decode ops (`EVHC`, `EVBA`) and QSA `SelectionVector`.

use crate::CoreError;

/// CPU reference for `EVHC` (`kernel_evon_hc_lo_inject`).
///
/// Transforms `[n_lo + hc, nt]` row-major input into planar contiguous output:
/// - `[0 .. nt * n_lo)`: `silu(x * (1 / hc))`
/// - `[nt * n_lo .. nt * (n_lo + hc))`: `2 * sigmoid(x * (1 / hc))`
pub fn evon_hc_lo_inject_ref(
    input: &[f32],
    n_lo: usize,
    hc: usize,
    nt: usize,
    output: &mut [f32],
) -> Result<(), CoreError> {
    let stride = n_lo + hc;
    let expected = stride * nt;
    if input.len() != expected || output.len() != expected || hc == 0 {
        return Err(CoreError::InvalidShape(format!(
            "EVHC expected len={expected} (n_lo={n_lo}, hc={hc}, nt={nt})"
        )));
    }
    let inv_hc = 1.0 / (hc as f32);
    let (lo_out, in_out) = output.split_at_mut(nt * n_lo);
    for t in 0..nt {
        let row = &input[t * stride..(t + 1) * stride];
        for i in 0..n_lo {
            let u = row[i] * inv_hc;
            lo_out[t * n_lo + i] = u / (1.0 + (-u).exp());
        }
        for j in 0..hc {
            let u = row[n_lo + j] * inv_hc;
            in_out[t * hc + j] = 2.0 / (1.0 + (-u).exp());
        }
    }
    Ok(())
}

/// CPU reference for `EVBA` (`kernel_evon_deltanet_ba`).
///
/// Transforms `[2 * H, nt]` `ba` plus `[H]` `dt` and `[H]` `a` into planar output:
/// - `[0 .. nt * H)`: `beta = sigmoid(ba[0..H])`
/// - `[nt * H .. 2 * nt * H)`: `gate = softplus(ba[H..2H] + dt) * a`
pub fn evon_deltanet_ba_ref(
    ba: &[f32],
    dt: &[f32],
    a: &[f32],
    nt: usize,
    output: &mut [f32],
) -> Result<(), CoreError> {
    let h = dt.len();
    let expected = 2 * h * nt;
    if a.len() != h || ba.len() != expected || output.len() != expected || h == 0 {
        return Err(CoreError::InvalidShape(format!(
            "EVBA expected H={h}, ba/out len={expected}"
        )));
    }
    let (b_out, g_out) = output.split_at_mut(nt * h);
    for t in 0..nt {
        let row = &ba[t * 2 * h..(t + 1) * 2 * h];
        for i in 0..h {
            b_out[t * h + i] = 1.0 / (1.0 + (-row[i]).exp());
            let x = row[h + i] + dt[i];
            let sp = if x > 20.0 { x } else { x.exp().ln_1p() };
            g_out[t * h + i] = sp * a[i];
        }
    }
    Ok(())
}

/// CPU reference for `EVDN` (`kernel_evon_rms_norm_sigmoid_mul`).
///
/// Computes per-`(h, t)` RMSNorm over `d` elements scaled by `w[0..d]` and multiplied by
/// `sigmoid(z[t * z_tok_stride + h * d .. + d])`.
#[allow(clippy::too_many_arguments)]
pub fn evon_rms_norm_sigmoid_mul_ref(
    x: &[f32],
    w: &[f32],
    z: &[f32],
    d: usize,
    h: usize,
    nt: usize,
    z_tok_stride: usize,
    eps: f32,
) -> Result<Vec<f32>, CoreError> {
    let rows = h * nt;
    let expected = rows * d;
    if d == 0
        || h == 0
        || nt == 0
        || x.len() != expected
        || w.len() != d
        || z_tok_stride < h * d
        || z.len() < (nt - 1) * z_tok_stride + h * d
    {
        return Err(CoreError::InvalidShape(format!(
            "EVDN shape mismatch (d={d}, h={h}, nt={nt}, z_tok_stride={z_tok_stride})"
        )));
    }
    let mut out = vec![0.0f32; expected];
    for row in 0..rows {
        let t = row / h;
        let head = row % h;
        let xr = &x[row * d..(row + 1) * d];
        let zr = &z[t * z_tok_stride + head * d..t * z_tok_stride + (head + 1) * d];
        let yr = &mut out[row * d..(row + 1) * d];
        let sum_sq: f32 = xr.iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / (d as f32) + eps).sqrt();
        for i in 0..d {
            let g = 1.0 / (1.0 + (-zr[i]).exp());
            yr[i] = (xr[i] * inv_rms) * w[i] * g;
        }
    }
    Ok(out)
}

/// CPU reference for `EVFM` (`kernel_evon_ffn_merge_gated`).
///
/// Computes `out[t, i] = moe[t, i] + shexp[t, i] * sigmoid(sg[t])`.
pub fn evon_ffn_merge_gated_ref(
    moe: &[f32],
    shexp: &[f32],
    sg: &[f32],
    d: usize,
    nt: usize,
) -> Result<Vec<f32>, CoreError> {
    let expected = d * nt;
    if d == 0 || nt == 0 || moe.len() != expected || shexp.len() != expected || sg.len() != nt {
        return Err(CoreError::InvalidShape(format!(
            "EVFM shape mismatch (d={d}, nt={nt})"
        )));
    }
    let mut out = vec![0.0f32; expected];
    for (t, &sg_t) in sg.iter().enumerate() {
        let g = 1.0 / (1.0 + (-sg_t).exp());
        let base = t * d;
        for i in 0..d {
            out[base + i] = moe[base + i] + shexp[base + i] * g;
        }
    }
    Ok(out)
}

/// CPU reference for Velox-style QSA `SelectionVector` late materialization.
///
/// Expands selected pool indices (`top_k`) + `tail_idxs` into a compact `i32` index array
/// padded with `sentinel = -1` to a multiple of 32 (avoiding the 128 MiB F16 mask buffer at 64K).
pub fn qsa_selvec_ref(
    top_k: &[i32],
    pool_scores: &[f32],
    pool_idxs: &[i32],
    kpool: usize,
    tail_idxs: &[i32],
    n_kv: i32,
) -> Vec<i32> {
    let mut out = Vec::with_capacity(top_k.len() * kpool + tail_idxs.len() + 32);
    for &pid in top_k {
        let live = pid >= 0
            && (pid as usize) < pool_scores.len()
            && pool_scores[pid as usize].is_finite()
            && pool_scores[pid as usize] >= 0.0;
        for k in 0..kpool {
            if live {
                let idx = pool_idxs[(pid as usize) * kpool + k];
                out.push(if idx >= 0 && idx < n_kv { idx } else { -1 });
            } else {
                out.push(-1);
            }
        }
    }
    for &t in tail_idxs {
        out.push(if t >= 0 && t < n_kv { t } else { -1 });
    }
    let padded = out.len().div_ceil(32) * 32;
    out.resize(padded, -1);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evhc_and_evba_shapes_and_values() {
        let input = vec![4.0f32, -4.0, 0.0, 4.0, 0.0, 0.0];
        let mut out = vec![0.0f32; 6];
        evon_hc_lo_inject_ref(&input, 2, 4, 1, &mut out).unwrap();
        // u=1.0 -> silu(1.0) = 1/(1+e^-1); u=0 -> 2*sigmoid(0) = 1.0
        assert!((out[0] - (1.0 / (1.0 + (-1.0f32).exp()))).abs() < 1e-6);
        assert!((out[2] - 1.0).abs() < 1e-6);

        let ba = vec![0.0f32, 0.0, 25.0, 0.0];
        let dt = vec![0.0f32, 0.0];
        let a = vec![-2.0f32, -3.0];
        let mut bg = vec![0.0f32; 4];
        evon_deltanet_ba_ref(&ba, &dt, &a, 1, &mut bg).unwrap();
        assert!((bg[0] - 0.5).abs() < 1e-6);
        assert!((bg[2] - (-50.0)).abs() < 1e-5);
    }

    #[test]
    fn selvec_pads_to_32_and_filters_dead_pools() {
        let top_k = [0, 1];
        let scores = [1.5f32, f32::NEG_INFINITY];
        let pool_idxs = [10, 11, 12, 13];
        let tail = [100, 1024]; // 1024 >= n_kv -> sentinel
        let sv = qsa_selvec_ref(&top_k, &scores, &pool_idxs, 2, &tail, 1024);
        assert_eq!(sv.len(), 32);
        assert_eq!(&sv[..6], &[10, 11, -1, -1, 100, -1]);
    }

    #[test]
    fn evdn_and_evfm_shapes_and_values() {
        let x = vec![1.0f32, -1.0, 1.0, -1.0];
        let w = vec![2.0f32, 2.0, 2.0, 2.0];
        let z = vec![0.0f32; 8]; // strided token stride 8
        let y = evon_rms_norm_sigmoid_mul_ref(&x, &w, &z, 4, 1, 1, 8, 1e-6).unwrap();
        // rms=1.0, w=2.0, sigmoid(0)=0.5 -> y[i] == x[i]
        for (a, b) in x.iter().zip(y.iter()) {
            assert!((a - b).abs() < 1e-5);
        }

        let moe = vec![1.0f32, 2.0, 3.0, 4.0];
        let shexp = vec![2.0f32, 4.0, 6.0, 8.0];
        let sg = vec![0.0f32, 0.0];
        let m = evon_ffn_merge_gated_ref(&moe, &shexp, &sg, 2, 2).unwrap();
        assert_eq!(m, vec![2.0, 4.0, 6.0, 8.0]);
    }
}
