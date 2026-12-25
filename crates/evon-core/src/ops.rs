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

/// Converts an IEEE-754 binary16 bit pattern to `f32`.
#[must_use]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = (bits >> 10) & 0x1F;
    let mant = u32::from(bits & 0x03FF);

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: normalize leading 1 into implicit bit.
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let exp32 = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | exp32 | (m << 13));
    }
    if exp == 31 {
        let exp32 = 0xFFu32 << 23;
        return f32::from_bits(sign | exp32 | (mant << 13));
    }
    let exp32 = (u32::from(exp) + (127 - 15)) << 23;
    f32::from_bits(sign | exp32 | (mant << 13))
}

#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Converts IEEE 754 `bfloat16` bits to `f32`.
#[inline]
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Converts IEEE 754 `f32` to `bfloat16` (round-to-nearest-even).
#[inline]
#[must_use]
pub fn f32_to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let round = ((bits >> 16) & 1).wrapping_add(0x7FFF);
    (bits.wrapping_add(round) >> 16) as u16
}

/// Converts IEEE 754 `f32` to `f16` bits (round-to-nearest-even).
#[inline]
#[must_use]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return if mant == 0 {
            (sign | 0x7C00) as u16
        } else {
            (sign | 0x7E00) as u16
        };
    }
    let exp16 = exp - 127 + 15;
    if exp16 >= 31 {
        return (sign | 0x7C00) as u16;
    }
    if exp16 <= 0 {
        if exp16 < -10 {
            return sign as u16;
        }
        let m = (mant | 0x0080_0000) >> (1 - exp16);
        let rounded = (m + 0x1000) >> 13;
        return (sign | rounded) as u16;
    }
    let half_m = (mant + 0x0FFF + ((mant >> 13) & 1)) >> 13;
    if half_m == 0x0400 {
        let e = (exp16 + 1) as u32;
        if e >= 31 {
            return (sign | 0x7C00) as u16;
        }
        return (sign | (e << 10)) as u16;
    }
    (sign | ((exp16 as u32) << 10) | half_m) as u16
}

/// CPU reference matrix-vector product `y = W * x` for row-major little-endian `BF16` weights (`[k, n]`).
pub fn matvec_bf16_ref(
    w: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
    out: &mut [f32],
) -> Result<(), CoreError> {
    if k == 0 || n == 0 || x.len() != k || out.len() != n {
        return Err(CoreError::InvalidShape(format!(
            "matvec BF16 shape mismatch (k={k}, n={n}, x={}, out={})",
            x.len(),
            out.len()
        )));
    }
    let row_bytes = k
        .checked_mul(2)
        .ok_or_else(|| CoreError::InvalidShape("BF16 row_bytes overflow".into()))?;
    let need = row_bytes
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidShape("BF16 weights overflow".into()))?;
    if w.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "BF16 weights {} < required {need}",
            w.len()
        )));
    }
    for (r, dst) in out.iter_mut().enumerate() {
        let row = &w[r * row_bytes..(r + 1) * row_bytes];
        let mut acc = 0.0f32;
        for (j, &xv) in x.iter().enumerate() {
            let bits = u16::from_le_bytes([row[j * 2], row[j * 2 + 1]]);
            acc += bf16_to_f32(bits) * xv;
        }
        *dst = acc;
    }
    Ok(())
}

/// Dequantizes a single GGML `Q8_0` row (`k` elements, multiple of 32).
pub fn dequantize_q8_0_row(src: &[u8], k: usize) -> Result<Vec<f32>, CoreError> {
    if k == 0 || !k.is_multiple_of(32) {
        return Err(CoreError::InvalidShape(format!(
            "Q8_0 k={k} must be a nonzero multiple of 32"
        )));
    }
    let nb = k / 32;
    let need = nb * 34;
    if src.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "Q8_0 row bytes {} < required {need}",
            src.len()
        )));
    }
    let mut out = vec![0.0f32; k];
    for ib in 0..nb {
        let blk = &src[ib * 34..(ib + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let base = ib * 32;
        for j in 0..32 {
            out[base + j] = (blk[2 + j] as i8 as f32) * d;
        }
    }
    Ok(out)
}

/// CPU reference matrix-vector product `y = W * x` for GGML `Q8_0` weights (`[k, n]`).
pub fn matvec_q8_0_ref(
    weights: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Result<Vec<f32>, CoreError> {
    if x.len() != k || n == 0 || k == 0 || !k.is_multiple_of(32) {
        return Err(CoreError::InvalidShape(format!(
            "matvec Q8_0 shape mismatch (k={k}, n={n}, x={})",
            x.len()
        )));
    }
    let row_bytes = (k / 32) * 34;
    let need = row_bytes
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidShape("Q8_0 weight size overflow".into()))?;
    if weights.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "Q8_0 weights {} < required {need}",
            weights.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    let mut row_f32 = vec![0.0f32; k];
    for (r, dst) in out.iter_mut().enumerate() {
        let src = &weights[r * row_bytes..(r + 1) * row_bytes];
        for ib in 0..(k / 32) {
            let blk = &src[ib * 34..(ib + 1) * 34];
            let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let base = ib * 32;
            for j in 0..32 {
                row_f32[base + j] = (blk[2 + j] as i8 as f32) * d;
            }
        }
        *dst = dot_f32(&row_f32, x);
    }
    Ok(out)
}

/// Dequantizes a single GGML `Q4_K` row (`k` elements, multiple of 256).
pub fn dequantize_q4_k_row(src: &[u8], k: usize) -> Result<Vec<f32>, CoreError> {
    if k == 0 || !k.is_multiple_of(256) {
        return Err(CoreError::InvalidShape(format!(
            "Q4_K k={k} must be a nonzero multiple of 256"
        )));
    }
    let nb = k / 256;
    let need = nb * 144;
    if src.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "Q4_K row bytes {} < required {need}",
            src.len()
        )));
    }
    let mut out = vec![0.0f32; k];
    for ib in 0..nb {
        let blk = &src[ib * 144..(ib + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let base = ib * 256;
        for iq in 0..4 {
            let (sc1, m1) = get_scale_min_k4(iq * 2, scales);
            let (sc2, m2) = get_scale_min_k4(iq * 2 + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            let q = &qs[iq * 32..(iq + 1) * 32];
            let ob = base + iq * 64;
            for l in 0..32 {
                out[ob + l] = d1 * f32::from(q[l] & 0x0F) - min1;
                out[ob + 32 + l] = d2 * f32::from(q[l] >> 4) - min2;
            }
        }
    }
    Ok(out)
}

/// CPU reference matrix-vector product `y = W * x` for GGML `Q4_K` weights (`[k, n]`).
pub fn matvec_q4_k_ref(
    weights: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Result<Vec<f32>, CoreError> {
    if x.len() != k || n == 0 || k == 0 || !k.is_multiple_of(256) {
        return Err(CoreError::InvalidShape(format!(
            "matvec Q4_K shape mismatch (k={k}, n={n}, x={})",
            x.len()
        )));
    }
    let row_bytes = (k / 256) * 144;
    let need = row_bytes
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidShape("Q4_K weight size overflow".into()))?;
    if weights.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "Q4_K weights {} < required {need}",
            weights.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    for (r, dst) in out.iter_mut().enumerate() {
        let row = dequantize_q4_k_row(&weights[r * row_bytes..(r + 1) * row_bytes], k)?;
        *dst = dot_f32(&row, x);
    }
    Ok(out)
}

/// Dequantizes a single GGML `Q5_K` row (`k` elements, multiple of 256).
pub fn dequantize_q5_k_row(src: &[u8], k: usize) -> Result<Vec<f32>, CoreError> {
    if k == 0 || !k.is_multiple_of(256) {
        return Err(CoreError::InvalidShape(format!(
            "Q5_K k={k} must be a nonzero multiple of 256"
        )));
    }
    let nb = k / 256;
    let need = nb * 176;
    if src.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "Q5_K row bytes {} < required {need}",
            src.len()
        )));
    }
    let mut out = vec![0.0f32; k];
    for ib in 0..nb {
        let blk = &src[ib * 176..(ib + 1) * 176];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qh = &blk[16..48];
        let qs = &blk[48..176];
        let base = ib * 256;
        for iq in 0..4 {
            let (sc1, m1) = get_scale_min_k4(iq * 2, scales);
            let (sc2, m2) = get_scale_min_k4(iq * 2 + 1, scales);
            let d1 = d * f32::from(sc1);
            let min1 = dmin * f32::from(m1);
            let d2 = d * f32::from(sc2);
            let min2 = dmin * f32::from(m2);
            let u1 = 1u8 << (2 * iq);
            let u2 = 2u8 << (2 * iq);
            let ql = &qs[iq * 32..(iq + 1) * 32];
            let ob = base + iq * 64;
            for l in 0..32 {
                let h1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
                let h2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
                out[ob + l] = d1 * f32::from((ql[l] & 0x0F) + h1) - min1;
                out[ob + 32 + l] = d2 * f32::from((ql[l] >> 4) + h2) - min2;
            }
        }
    }
    Ok(out)
}

/// CPU reference matrix-vector product `y = W * x` for GGML `Q5_K` weights (`[k, n]`).
pub fn matvec_q5_k_ref(
    weights: &[u8],
    x: &[f32],
    k: usize,
    n: usize,
) -> Result<Vec<f32>, CoreError> {
    if x.len() != k || n == 0 || k == 0 || !k.is_multiple_of(256) {
        return Err(CoreError::InvalidShape(format!(
            "matvec Q5_K shape mismatch (k={k}, n={n}, x={})",
            x.len()
        )));
    }
    let row_bytes = (k / 256) * 176;
    let need = row_bytes
        .checked_mul(n)
        .ok_or_else(|| CoreError::InvalidShape("Q5_K weight size overflow".into()))?;
    if weights.len() < need {
        return Err(CoreError::InvalidShape(format!(
            "Q5_K weights {} < required {need}",
            weights.len()
        )));
    }
    let mut out = vec![0.0f32; n];
    for (r, dst) in out.iter_mut().enumerate() {
        let row = dequantize_q5_k_row(&weights[r * row_bytes..(r + 1) * row_bytes], k)?;
        *dst = dot_f32(&row, x);
    }
    Ok(out)
}

/// CPU reference for per-stream grouped HC RMSNorm (`res_hc: [n_embd, hc]`).
pub fn mega_hc_norm_ref(
    res_hc: &[f32],
    w_norm: &[f32],
    n_embd: usize,
    hc: usize,
    eps: f32,
) -> Result<Vec<f32>, CoreError> {
    let total = n_embd * hc;
    if n_embd == 0 || hc == 0 || res_hc.len() != total || w_norm.len() != total {
        return Err(CoreError::InvalidShape(format!(
            "mega_hc_norm shape mismatch (n_embd={n_embd}, hc={hc})"
        )));
    }
    let mut xn = vec![0.0f32; total];
    for s in 0..hc {
        let base = s * n_embd;
        let xr = &res_hc[base..base + n_embd];
        let wr = &w_norm[base..base + n_embd];
        let yr = &mut xn[base..base + n_embd];
        let sum_sq: f32 = xr.iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / (n_embd as f32) + eps).sqrt();
        for i in 0..n_embd {
            yr[i] = xr[i] * inv_rms * wr[i];
        }
    }
    Ok(xn)
}

/// CPU reference for fused `HC_POST + RMSNorm(next)` (`res_hc[s, i] += block_out[i] * inject[s]`).
pub fn mega_hc_post_norm_ref(
    res_hc: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    w_norm_next: &[f32],
    n_embd: usize,
    hc: usize,
    eps: f32,
) -> Result<Vec<f32>, CoreError> {
    let total = n_embd * hc;
    if n_embd == 0
        || hc == 0
        || res_hc.len() != total
        || block_out.len() != n_embd
        || inject.len() != hc
        || w_norm_next.len() != total
    {
        return Err(CoreError::InvalidShape(format!(
            "mega_hc_post_norm shape mismatch (n_embd={n_embd}, hc={hc})"
        )));
    }
    for (s, &inj_s) in inject.iter().enumerate() {
        let base = s * n_embd;
        for i in 0..n_embd {
            res_hc[base + i] += block_out[i] * inj_s;
        }
    }
    mega_hc_norm_ref(res_hc, w_norm_next, n_embd, hc, eps)
}

/// CPU reference for fused `mega_hc_down_q8_0`: `Q8_0 matvec + scale(1/hc) + silu(lo) + 2*sigmoid(inject)`.
pub fn mega_hc_down_q8_0_ref(
    w_down_inject: &[u8],
    xn: &[f32],
    hc_dim: usize,
    n_lo: usize,
    hc: usize,
) -> Result<(Vec<f32>, Vec<f32>), CoreError> {
    if hc == 0 || n_lo == 0 {
        return Err(CoreError::InvalidShape(format!(
            "mega_hc_down shape mismatch (n_lo={n_lo}, hc={hc})"
        )));
    }
    let y = matvec_q8_0_ref(w_down_inject, xn, hc_dim, n_lo + hc)?;
    let inv_hc = 1.0 / (hc as f32);
    let lo = y[..n_lo].iter().map(|&v| silu(v * inv_hc)).collect();
    let inject = y[n_lo..]
        .iter()
        .map(|&v| 2.0 * sigmoid(v * inv_hc))
        .collect();
    Ok((lo, inject))
}

/// CPU reference for fused `mega_hc_up_mix_q4_k`: `Q4_K matvec + sigmoid(gate) * xn + mean(hc)`.
pub fn mega_hc_up_mix_q4_k_ref(
    w_up: &[u8],
    lo: &[f32],
    xn: &[f32],
    n_lo: usize,
    n_embd: usize,
    hc: usize,
) -> Result<Vec<f32>, CoreError> {
    if hc == 0 || n_embd == 0 || xn.len() != n_embd * hc {
        return Err(CoreError::InvalidShape(format!(
            "mega_hc_up_mix shape mismatch (n_lo={n_lo}, n_embd={n_embd}, hc={hc})"
        )));
    }
    let gate = matvec_q4_k_ref(w_up, lo, n_lo, n_embd * hc)?;
    let inv_hc = 1.0 / (hc as f32);
    let mut mixed = vec![0.0f32; n_embd];
    for (i, out_i) in mixed.iter_mut().enumerate().take(n_embd) {
        let mut acc = 0.0f32;
        for s in 0..hc {
            let idx = s * n_embd + i;
            acc += xn[idx] * sigmoid(gate[idx]);
        }
        *out_i = acc * inv_hc;
    }
    Ok(mixed)
}

/// CPU reference for single-token fused DeltaNet step (`conv1d + SiLU + L2_norm + EVBA + recurrence + EVDN`).
///
/// State layout:
/// - `conv_state`: `[3 * conv_dim]` (`tap * conv_dim + c`, tap `0` oldest .. tap `2` newest)
/// - `conv_w`: `[conv_dim * 4]` (4 contiguous taps per channel `c`, GGML dims `[4, conv_dim]`)
/// - `state`: `[n_v_heads * head_dim * head_dim]` transposed (`state[h * D * D + i20 * D + is]`)
#[allow(clippy::too_many_arguments)]
pub fn mega_gdn_step_ref(
    qkvz: &[f32],
    ba: &[f32],
    conv_state: &mut [f32],
    conv_w: &[f32],
    ssm_dt: &[f32],
    ssm_a: &[f32],
    ssm_norm: &[f32],
    state: &mut [f32],
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    eps: f32,
) -> Result<Vec<f32>, CoreError> {
    let key_dim = n_k_heads * head_dim;
    let value_dim = n_v_heads * head_dim;
    let conv_dim = 2 * key_dim + value_dim;
    if n_k_heads == 0
        || n_v_heads == 0
        || head_dim == 0
        || qkvz.len() != conv_dim + value_dim
        || ba.len() != 2 * n_v_heads
        || conv_state.len() != 3 * conv_dim
        || conv_w.len() != 4 * conv_dim
        || ssm_dt.len() != n_v_heads
        || ssm_a.len() != n_v_heads
        || ssm_norm.len() != head_dim
        || state.len() != n_v_heads * head_dim * head_dim
    {
        return Err(CoreError::InvalidShape(format!(
            "mega_gdn_step shape mismatch (nk={n_k_heads}, nv={n_v_heads}, d={head_dim})"
        )));
    }

    // 1. Causal depthwise conv1d (k=4) + SiLU + state shift.
    let mut conv_out = vec![0.0f32; conv_dim];
    for c in 0..conv_dim {
        let s0 = conv_state[c];
        let s1 = conv_state[conv_dim + c];
        let s2 = conv_state[2 * conv_dim + c];
        let x3 = qkvz[c];
        let w = &conv_w[c * 4..(c + 1) * 4];
        let acc = s0 * w[0] + s1 * w[1] + s2 * w[2] + x3 * w[3];
        conv_out[c] = silu(acc);
        conv_state[c] = s1;
        conv_state[conv_dim + c] = s2;
        conv_state[2 * conv_dim + c] = x3;
    }

    // 2. L2-normalize q and k heads.
    for kh in 0..n_k_heads {
        let qb = kh * head_dim;
        let qn: f32 = conv_out[qb..qb + head_dim].iter().map(|v| v * v).sum();
        let inv_q = 1.0 / (qn + eps).sqrt();
        for v in &mut conv_out[qb..qb + head_dim] {
            *v *= inv_q;
        }
        let kb = key_dim + kh * head_dim;
        let kn: f32 = conv_out[kb..kb + head_dim].iter().map(|v| v * v).sum();
        let inv_k = 1.0 / (kn + eps).sqrt();
        for v in &mut conv_out[kb..kb + head_dim] {
            *v *= inv_k;
        }
    }

    // 3-5. Per value head: EVBA + transposed DeltaNet recurrence + EVDN.
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0.0f32; value_dim];
    let mut y = vec![0.0f32; head_dim];
    for h in 0..n_v_heads {
        let kh = h % n_k_heads;
        let q = &conv_out[kh * head_dim..(kh + 1) * head_dim];
        let k = &conv_out[key_dim + kh * head_dim..key_dim + (kh + 1) * head_dim];
        let v = &conv_out[2 * key_dim + h * head_dim..2 * key_dim + (h + 1) * head_dim];

        let beta = sigmoid(ba[h]);
        let xg = ba[n_v_heads + h] + ssm_dt[h];
        let sp = if xg > 20.0 { xg } else { xg.exp().ln_1p() };
        let g_exp = (sp * ssm_a[h]).exp();

        let s_head = &mut state[h * head_dim * head_dim..(h + 1) * head_dim * head_dim];
        for i20 in 0..head_dim {
            let row = &mut s_head[i20 * head_dim..(i20 + 1) * head_dim];
            let mut s_k = 0.0f32;
            for is in 0..head_dim {
                row[is] *= g_exp;
                s_k += row[is] * k[is];
            }
            let delta = (v[i20] - s_k) * beta;
            let mut yi = 0.0f32;
            for is in 0..head_dim {
                row[is] += k[is] * delta;
                yi += row[is] * q[is];
            }
            y[i20] = yi * scale;
        }

        let sum_sq: f32 = y.iter().map(|val| val * val).sum();
        let inv_rms = 1.0 / (sum_sq / (head_dim as f32) + eps).sqrt();
        let z = &qkvz[conv_dim + h * head_dim..conv_dim + (h + 1) * head_dim];
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        for i in 0..head_dim {
            oh[i] = (y[i] * inv_rms) * ssm_norm[i] * sigmoid(z[i]);
        }
    }

    Ok(out)
}

/// CPU reference for Qwen4 FFN router logits (`F32 [2048, 256]`) + shared expert gate scalar
/// (`sigmoid(dot(w_sg, x))`) + gated SwiGLU shared expert output (`Q8_0` gate/up/down).
#[allow(clippy::too_many_arguments)]
pub fn ffn_shexp_and_router_ref(
    x: &[f32],
    w_router_f32: &[f32],
    w_shexp_gate_f32: &[f32],
    w_gate_q8_0: &[u8],
    w_up_q8_0: &[u8],
    w_down_q8_0: &[u8],
    n_embd: usize,
    n_expert: usize,
    n_ff_shexp: usize,
) -> Result<(Vec<f32>, Vec<f32>), CoreError> {
    if x.len() != n_embd
        || w_router_f32.len() != n_embd * n_expert
        || w_shexp_gate_f32.len() != n_embd
    {
        return Err(CoreError::InvalidShape(format!(
            "ffn_shexp_and_router shape mismatch (n_embd={n_embd}, n_expert={n_expert}, n_ff={n_ff_shexp})"
        )));
    }
    let mut router_logits = vec![0.0f32; n_expert];
    for (r, out) in router_logits.iter_mut().enumerate() {
        *out = dot_f32(&w_router_f32[r * n_embd..(r + 1) * n_embd], x);
    }
    let sg = sigmoid(dot_f32(w_shexp_gate_f32, x));
    let gate = matvec_q8_0_ref(w_gate_q8_0, x, n_embd, n_ff_shexp)?;
    let up = matvec_q8_0_ref(w_up_q8_0, x, n_embd, n_ff_shexp)?;
    let mid: Vec<f32> = gate
        .iter()
        .zip(up.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect();
    let down = matvec_q8_0_ref(w_down_q8_0, &mid, n_ff_shexp, n_embd)?;
    let shexp_out = down.into_iter().map(|v| v * sg).collect();
    Ok((router_logits, shexp_out))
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

    #[test]
    fn dtype_nbytes_and_f16_conversion() {
        use crate::DType;
        assert_eq!(DType::F32.tensor_nbytes(&[2048, 256]), Some(2_097_152));
        assert_eq!(DType::Q8_0.tensor_nbytes(&[8192, 260]), Some(2_263_040));
        assert_eq!(DType::Q4K.tensor_nbytes(&[2048, 12288]), Some(14_155_776));
        assert_eq!(DType::Q5K.tensor_nbytes(&[2048, 248320]), Some(349_634_560));
        assert_eq!(DType::BF16.tensor_nbytes(&[2048, 64]), Some(262_144));
        assert_eq!(
            DType::Iq2Xxs.tensor_nbytes(&[2048, 512, 256]),
            Some(69_206_016)
        );
        assert_eq!(DType::Iq2Xs.tensor_nbytes(&[256, 1]), Some(74));
        assert_eq!(
            DType::Iq4Nl.tensor_nbytes(&[2048, 248320]),
            Some(286_064_640)
        );
        assert_eq!(DType::Q4K.tensor_nbytes(&[100, 1]), None);
        assert_eq!(DType::Unknown(99).tensor_nbytes(&[32]), None);

        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xBC00), -1.0);
        assert_eq!(f16_to_f32(0x3800), 0.5);
        assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-12);
    }

    #[test]
    fn q8_0_q4_k_q5_k_dequant_and_mega_ops() {
        let mut q8 = vec![0u8; 34];
        q8[0..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for i in 0..32 {
            q8[2 + i] = (i as i8 + 1) as u8;
        }
        let dq8 = dequantize_q8_0_row(&q8, 32).unwrap();
        assert!((dq8[0] - 0.5).abs() < 1e-6);
        assert!((dq8[31] - 16.0).abs() < 1e-6);

        let mut q4 = vec![0u8; 144];
        q4[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q4[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        q4[4] = 2;
        q4[8] = 1;
        q4[5] = 3;
        q4[9] = 2;
        q4[16] = 0x5A;
        let dq4 = dequantize_q4_k_row(&q4, 256).unwrap();
        assert!((dq4[0] - (2.0 * 10.0 - 0.5)).abs() < 1e-6);
        assert!((dq4[32] - (3.0 * 5.0 - 1.0)).abs() < 1e-6);

        let mut q5 = vec![0u8; 176];
        q5[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
        q5[2..4].copy_from_slice(&0x3800u16.to_le_bytes());
        q5[4] = 2;
        q5[8] = 1;
        q5[5] = 3;
        q5[9] = 2;
        q5[16] = 0x03;
        q5[48] = 0x5A;
        let dq5 = dequantize_q5_k_row(&q5, 256).unwrap();
        assert!((dq5[0] - (2.0 * 26.0 - 0.5)).abs() < 1e-6);
        assert!((dq5[32] - (3.0 * 21.0 - 1.0)).abs() < 1e-6);

        let nk = 2usize;
        let nv = 4usize;
        let d = 8usize;
        let conv_dim = 2 * nk * d + nv * d;
        let qkvz: Vec<f32> = (0..conv_dim + nv * d)
            .map(|i| (i as f32 * 0.05).sin())
            .collect();
        let ba = vec![0.2f32; 2 * nv];
        let mut conv_state = vec![0.1f32; 3 * conv_dim];
        let conv_w = vec![0.25f32; 4 * conv_dim];
        let dt = vec![0.0f32; nv];
        let a = vec![-0.1f32; nv];
        let ssm_norm = vec![1.0f32; d];
        let mut state = vec![0.0f32; nv * d * d];
        let out = mega_gdn_step_ref(
            &qkvz,
            &ba,
            &mut conv_state,
            &conv_w,
            &dt,
            &a,
            &ssm_norm,
            &mut state,
            nk,
            nv,
            d,
            1e-6,
        )
        .unwrap();
        assert_eq!(out.len(), nv * d);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
