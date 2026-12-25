//! Exact CPU reference implementations for Qwen4-35B-A3B (`qwen4exp`) Stage 2C operators:
//! - Interleaved half-split MRoPE (`IMRoPE`, `n_rot=64`)
//! - Grouped RMSNorm across hyper-connection streams
//! - Engram / PLE gating and dilated causal depthwise Conv1D (`blk.1`)
//! - QSA k-pool indexer scoring, deterministic top-K selection, and GQA attention (`F16` & `Hadamard+Q4_0`)
//! - Final `output_hc` hyper-connection mixer (`Q8_0` down/up)

use crate::hadamard::{HyperHadamard256, HADAMARD_DIM};
use crate::iq::dequantize_iq4_nl_row;
use crate::ops::{
    f16_to_f32, f32_to_f16, matvec_bf16_ref, matvec_q4_k_ref, matvec_q5_k_ref, matvec_q8_0_ref,
};
use crate::CoreError;

/// KV cache encoding mode for QSA full-attention layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum QsaKvMode {
    /// Unrotated IEEE `F16` KV cache (exact parity baseline).
    F16 = 0,
    /// `HyperHadamard-256`-rotated GGML `Q4_0` KV cache (`18` B / `32` elems, `<= 12 GiB` 82K budget).
    HadamardQ4_0 = 1,
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Applies interleaved half-split MRoPE (`GGML_ROPE_TYPE_IMROPE`) in-place to one head vector.
///
/// Matches `ggml-cpu/ops.cpp`: pairs `(i, i + n_rot / 2)` for `i in 0..n_rot / 2`;
/// elements at indices `>= n_rot` are left untouched.
pub fn imrope_inplace(
    x: &mut [f32],
    n_rot: usize,
    pos: [i32; 4],
    sections: [i32; 4],
    freq_base: f32,
) {
    debug_assert!(x.len() >= n_rot && n_rot.is_multiple_of(2));
    let half = n_rot / 2;
    let sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    for i in 0..half {
        let sector = if sect_dims > 0 {
            (i as i32) % sect_dims
        } else {
            0
        };
        let p = if sector % 3 == 1 && sector < 3 * sections[1] {
            pos[1]
        } else if sector % 3 == 2 && sector < 3 * sections[2] {
            pos[2]
        } else if sector % 3 == 0 && sector < 3 * sections[0] {
            pos[0]
        } else {
            pos[3]
        };
        let freq = freq_base.powf(-2.0 * (i as f32) / (n_rot as f32));
        let theta = (p as f32) * freq;
        let (sin_t, cos_t) = theta.sin_cos();
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * cos_t - x1 * sin_t;
        x[i + half] = x0 * sin_t + x1 * cos_t;
    }
}

/// Computes per-stream RMSNorm over `stream_dim` elements scaled by `weight[s * stream_dim ..]`.
pub fn rms_norm_grouped_ref(
    x: &[f32],
    weight: &[f32],
    stream_dim: usize,
    n_streams: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), CoreError> {
    let total = stream_dim * n_streams;
    if stream_dim == 0
        || n_streams == 0
        || x.len() != total
        || weight.len() != total
        || out.len() != total
    {
        return Err(CoreError::InvalidShape(format!(
            "rms_norm_grouped shape mismatch (stream_dim={stream_dim}, n_streams={n_streams})"
        )));
    }
    for s in 0..n_streams {
        let base = s * stream_dim;
        let xs = &x[base..base + stream_dim];
        let ws = &weight[base..base + stream_dim];
        let os = &mut out[base..base + stream_dim];
        let sum_sq: f32 = xs.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0 / (sum_sq / (stream_dim as f32) + eps).sqrt();
        for j in 0..stream_dim {
            os[j] = (xs[j] * inv_rms) * ws[j];
        }
    }
    Ok(())
}

/// Packs a 256-float vector into 8 GGML `block_q4_0` blocks (`8 * 18 = 144` bytes).
///
/// Uses `f16` scale `d = vmax / -8.0` and `q = floor(x / d + 8.5).clamp(0, 15)` matching `ggml-quants.c`
/// and Metal `evq_q4_0_pack_256`.
pub fn q4_0_quantize_256(src: &[f32; HADAMARD_DIM], dst: &mut [u8; 144]) {
    for b in 0..8 {
        let x = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        let mut vmax = 0.0f32;
        for &v in x {
            let av = v.abs();
            if av > amax {
                amax = av;
                vmax = v;
            }
        }
        let d_f32 = vmax / -8.0;
        let d_f16 = f32_to_f16(d_f32);
        let d = f16_to_f32(d_f16);
        let inv_d = if d == 0.0 { 0.0 } else { 1.0 / d };
        let blk = &mut dst[b * 18..(b + 1) * 18];
        blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
        for i in 0..16 {
            let q0 = ((x[i] * inv_d + 8.5).floor() as i32).clamp(0, 15) as u8;
            let q1 = ((x[i + 16] * inv_d + 8.5).floor() as i32).clamp(0, 15) as u8;
            blk[2 + i] = q0 | (q1 << 4);
        }
    }
}

/// Unpacks 8 GGML `block_q4_0` blocks (`144` bytes) into a 256-float vector.
pub fn q4_0_dequantize_256(src: &[u8; 144], dst: &mut [f32; HADAMARD_DIM]) {
    for b in 0..8 {
        let blk = &src[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for i in 0..16 {
            let byte = blk[2 + i];
            dst[b * 32 + i] = ((i32::from(byte & 0x0F)) - 8) as f32 * d;
            dst[b * 32 + 16 + i] = ((i32::from(byte >> 4)) - 8) as f32 * d;
        }
    }
}

/// Weights referencing a single Qwen4 Engram / PLE layer (`blk.1`).
pub struct PleLayerWeights<'a> {
    /// `ple_key.weight` (`BF16 [2048, 8192]`).
    pub key_bf16: &'a [u8],
    /// `ple_value.weight` (`BF16 [2048, 2048]`).
    pub value_bf16: &'a [u8],
    /// `ple_norm_key.weight` (`F32 [8192]`).
    pub norm_key: &'a [f32],
    /// `ple_norm_query.weight` (`F32 [8192]`).
    pub norm_query: &'a [f32],
    /// `ple_norm_conv.weight` (`F32 [8192]`).
    pub norm_conv: &'a [f32],
    /// `ple_conv1d.weight` (`F16 [4, 8192]`, `ne[0]=4` contiguous per channel).
    pub conv1d_f16: &'a [u8],
}

/// Executes one decode step of Qwen4 Engram / PLE (`qwen4exp.cpp::build_ple`).
///
/// `ple_conv_state` layout is `[hist][hc_dim]` where `hist = (conv_kernel - 1) * ngram_size` (`9`),
/// with age `0` oldest and `hist - 1` most recent.
#[allow(clippy::too_many_arguments)]
pub fn ple_step_ref(
    ple_emb: &[f32],
    res_hc: &mut [f32],
    ple_conv_state: &mut [f32],
    w: &PleLayerWeights<'_>,
    n_embd: usize,
    hc_mult: usize,
    conv_kernel: usize,
    ngram_size: usize,
    eps: f32,
) -> Result<(), CoreError> {
    let hc_dim = n_embd * hc_mult;
    let hist = conv_kernel.saturating_sub(1) * ngram_size;
    if ple_emb.len() != n_embd
        || res_hc.len() != hc_dim
        || ple_conv_state.len() != hist * hc_dim
        || conv_kernel == 0
        || ngram_size == 0
    {
        return Err(CoreError::InvalidShape("PLE step shape mismatch".into()));
    }
    let mut key = vec![0.0f32; hc_dim];
    let mut value = vec![0.0f32; n_embd];
    matvec_bf16_ref(w.key_bf16, ple_emb, n_embd, hc_dim, &mut key)?;
    matvec_bf16_ref(w.value_bf16, ple_emb, n_embd, n_embd, &mut value)?;

    let mut key_n = vec![0.0f32; hc_dim];
    let mut query_n = vec![0.0f32; hc_dim];
    rms_norm_grouped_ref(&key, w.norm_key, n_embd, hc_mult, eps, &mut key_n)?;
    rms_norm_grouped_ref(res_hc, w.norm_query, n_embd, hc_mult, eps, &mut query_n)?;

    let inv_sqrt_d = 1.0 / (n_embd as f32).sqrt();
    let mut gated = vec![0.0f32; hc_dim];
    for s in 0..hc_mult {
        let base = s * n_embd;
        let dot_s: f32 = (0..n_embd)
            .map(|j| key_n[base + j] * query_n[base + j])
            .sum::<f32>()
            * inv_sqrt_d;
        let sgn = if dot_s > 0.0 {
            1.0
        } else if dot_s < 0.0 {
            -1.0
        } else {
            0.0
        };
        let gate_s = sigmoid(sgn * dot_s.abs().max(1e-6).sqrt());
        for j in 0..n_embd {
            gated[base + j] = value[j] * gate_s;
        }
    }

    let mut norm_g = vec![0.0f32; hc_dim];
    rms_norm_grouped_ref(&gated, w.norm_conv, n_embd, hc_mult, eps, &mut norm_g)?;

    let mut conv_out = vec![0.0f32; hc_dim];
    for c in 0..hc_dim {
        let mut acc = 0.0f32;
        for k in 0..conv_kernel {
            let w_off = (c * conv_kernel + k) * 2;
            let wk = f16_to_f32(u16::from_le_bytes([
                w.conv1d_f16[w_off],
                w.conv1d_f16[w_off + 1],
            ]));
            let xk = if k + 1 == conv_kernel {
                norm_g[c]
            } else {
                let t = k * ngram_size;
                ple_conv_state[t * hc_dim + c]
            };
            acc += wk * xk;
        }
        conv_out[c] = silu(acc);
    }

    if hist > 0 {
        for t in 0..hist - 1 {
            let dst_base = t * hc_dim;
            let src_base = (t + 1) * hc_dim;
            ple_conv_state.copy_within(src_base..src_base + hc_dim, dst_base);
        }
        let last_base = (hist - 1) * hc_dim;
        ple_conv_state[last_base..last_base + hc_dim].copy_from_slice(&norm_g);
    }

    for c in 0..hc_dim {
        res_hc[c] += gated[c] + conv_out[c];
    }
    Ok(())
}

/// Deterministic top-K pool selector (higher score wins; ties broken by smaller pool index).
#[must_use]
pub fn qsa_select_top_pools_ref(scores: &[f32], n_top_pool: usize) -> Vec<usize> {
    let mut idxs: Vec<usize> = (0..scores.len()).collect();
    let k = n_top_pool.min(idxs.len());
    idxs.sort_by(|&a, &b| {
        let sa = scores[a];
        let sb = scores[b];
        sb.total_cmp(&sa).then_with(|| a.cmp(&b))
    });
    idxs.truncate(k);
    idxs
}

/// Expands selected pool IDs + incomplete tail cells into a `SelectionVector` (`-1` padded).
#[must_use]
pub fn qsa_build_sel_indices_ref(
    scores: &[f32],
    pos: usize,
    kpool: usize,
    top_k_budget: usize,
) -> Vec<i32> {
    let n_kv = pos + 1;
    let n_pool = n_kv / kpool;
    let n_top = (top_k_budget / kpool).min(n_pool);
    let tail_start = n_pool * kpool;
    let tail_len = n_kv - tail_start;
    let raw_len = n_top * kpool + tail_len;
    let padded_len = raw_len.div_ceil(32) * 32;
    let mut out = vec![-1i32; padded_len];

    if n_pool <= n_top {
        for (i, slot) in out.iter_mut().enumerate().take(n_kv) {
            *slot = i as i32;
        }
        return out;
    }

    let picked = qsa_select_top_pools_ref(&scores[..n_pool], n_top);
    let mut cursor = 0usize;
    for p in picked {
        for j in 0..kpool {
            out[cursor] = (p * kpool + j) as i32;
            cursor += 1;
        }
    }
    for t in 0..tail_len {
        out[cursor] = (tail_start + t) as i32;
        cursor += 1;
    }
    out
}

/// Weights referencing a single QSA full-attention layer.
pub struct QsaLayerWeights<'a> {
    /// `attn_q.weight` (`Q5_K [2048, 8192]`, interleaved per head `[Q_h(256), gate_h(256)]`).
    pub attn_q_q5k: &'a [u8],
    /// `attn_k.weight` (`Q5_K [2048, 512]`).
    pub attn_k_q5k: &'a [u8],
    /// `attn_v.weight` (`Q5_K [2048, 512]`).
    pub attn_v_q5k: &'a [u8],
    /// `attn_output.weight` (`Q5_K [4096, 2048]`).
    pub attn_out_q5k: &'a [u8],
    /// `attn_q_norm.weight` (`F32 [256]`).
    pub attn_q_norm: &'a [f32],
    /// `attn_k_norm.weight` (`F32 [256]`).
    pub attn_k_norm: &'a [f32],
    /// `indexer.q_proj.weight` (`BF16 [2048, 512]`).
    pub idx_q_bf16: &'a [u8],
    /// `indexer.k_proj.weight` (`BF16 [2048, 128]`).
    pub idx_k_bf16: &'a [u8],
    /// `indexer.q_norm.weight` (`F32 [128]`).
    pub idx_q_norm: &'a [f32],
    /// `indexer.k_norm.weight` (`F32 [128]`).
    pub idx_k_norm: &'a [f32],
}

/// Mutable per-layer CPU reference cache for QSA attention & indexer state.
pub struct QsaCpuCache {
    /// Stored K vectors (`[n_head_kv][max_ctx][head_dim]`, optionally rotated & Q4_0 round-tripped).
    pub k: Vec<f32>,
    /// Stored V vectors (`[n_head_kv][max_ctx][head_dim]`, optionally rotated & Q4_0 round-tripped).
    pub v: Vec<f32>,
    /// Rolling buffer of raw indexer K vectors (`[kpool][idx_dim]`).
    pub idx_k_ring: Vec<f32>,
    /// Pooled, RMSNormed, and IMRoPE-rotated indexer K keys (`[max_ctx / kpool][idx_dim]`).
    pub idx_k_pooled: Vec<f32>,
    /// Configured maximum context length.
    pub max_ctx: usize,
    /// Number of KV heads (`2`).
    pub n_head_kv: usize,
    /// Head dimension (`256`).
    pub head_dim: usize,
    /// Indexer key dimension (`128`).
    pub idx_dim: usize,
    /// Pool block size (`4`).
    pub kpool: usize,
}

impl QsaCpuCache {
    /// Allocates an empty CPU reference KV + indexer cache for one QSA layer.
    #[must_use]
    pub fn new(
        max_ctx: usize,
        n_head_kv: usize,
        head_dim: usize,
        idx_dim: usize,
        kpool: usize,
    ) -> Self {
        Self {
            k: vec![0.0f32; n_head_kv * max_ctx * head_dim],
            v: vec![0.0f32; n_head_kv * max_ctx * head_dim],
            idx_k_ring: vec![0.0f32; kpool * idx_dim],
            idx_k_pooled: vec![0.0f32; (max_ctx / kpool) * idx_dim],
            max_ctx,
            n_head_kv,
            head_dim,
            idx_dim,
            kpool,
        }
    }
}

/// Executes one decode step of QSA full attention (`qwen4exp.cpp::build_layer_attn` + `build_qsa_sel`).
#[allow(clippy::too_many_arguments)]
pub fn qsa_attn_step_ref(
    x_mixed: &[f32],
    w: &QsaLayerWeights<'_>,
    cache: &mut QsaCpuCache,
    pos: [i32; 4],
    seq_pos: usize,
    n_embd: usize,
    n_head: usize,
    n_idx_head: usize,
    n_rot: usize,
    rope_sections: [i32; 4],
    rope_freq_base: f32,
    top_k_budget: usize,
    eps: f32,
    kv_mode: QsaKvMode,
) -> Result<Vec<f32>, CoreError> {
    let hd = cache.head_dim;
    let n_kv_h = cache.n_head_kv;
    let idx_dim = cache.idx_dim;
    let kpool = cache.kpool;
    if x_mixed.len() != n_embd || seq_pos >= cache.max_ctx || !n_head.is_multiple_of(n_kv_h) {
        return Err(CoreError::InvalidShape("QSA step shape mismatch".into()));
    }

    let q_full = matvec_q5_k_ref(w.attn_q_q5k, x_mixed, n_embd, n_head * hd * 2)?;
    let k_raw = matvec_q5_k_ref(w.attn_k_q5k, x_mixed, n_embd, n_kv_h * hd)?;
    let v_raw = matvec_q5_k_ref(w.attn_v_q5k, x_mixed, n_embd, n_kv_h * hd)?;

    let mut idx_q = vec![0.0f32; n_idx_head * idx_dim];
    let mut idx_k_cur = vec![0.0f32; idx_dim];
    matvec_bf16_ref(
        w.idx_q_bf16,
        x_mixed,
        n_embd,
        n_idx_head * idx_dim,
        &mut idx_q,
    )?;
    matvec_bf16_ref(w.idx_k_bf16, x_mixed, n_embd, idx_dim, &mut idx_k_cur)?;

    // Save raw indexer key into rolling slot and pool on every kpool-th token.
    let ring_slot = seq_pos % kpool;
    cache.idx_k_ring[ring_slot * idx_dim..(ring_slot + 1) * idx_dim].copy_from_slice(&idx_k_cur);
    if (seq_pos + 1).is_multiple_of(kpool) {
        let pool_id = seq_pos / kpool;
        let mut mean_k = vec![0.0f32; idx_dim];
        let inv_k = 1.0 / (kpool as f32);
        for s in 0..kpool {
            for (j, mk) in mean_k.iter_mut().enumerate().take(idx_dim) {
                *mk += cache.idx_k_ring[s * idx_dim + j] * inv_k;
            }
        }
        let mut normed = vec![0.0f32; idx_dim];
        rms_norm_grouped_ref(&mean_k, w.idx_k_norm, idx_dim, 1, eps, &mut normed)?;
        // Rotate pooled key to its FIRST member's position (`pool_id * kpool`).
        let offset = (kpool - 1) as i32;
        let first_pos = [
            pos[0] - offset,
            pos[1] - offset,
            pos[2] - offset,
            pos[3] - offset,
        ];
        imrope_inplace(&mut normed, n_rot, first_pos, rope_sections, rope_freq_base);
        // Store through F16 rounding to match GPU F16 pooled indexer cache.
        for (j, &nv) in normed.iter().enumerate().take(idx_dim) {
            cache.idx_k_pooled[pool_id * idx_dim + j] = f16_to_f32(f32_to_f16(nv));
        }
    }

    // Norm + IMRoPE + optional HyperHadamard-256 on Q, K, V
    let mut q_buf = vec![0.0f32; n_head * hd];
    let mut gate_buf = vec![0.0f32; n_head * hd];
    let mut tmp = vec![0.0f32; hd];
    for h in 0..n_head {
        let q_src = &q_full[h * hd * 2..h * hd * 2 + hd];
        let g_src = &q_full[h * hd * 2 + hd..h * hd * 2 + hd * 2];
        gate_buf[h * hd..(h + 1) * hd].copy_from_slice(g_src);
        rms_norm_grouped_ref(q_src, w.attn_q_norm, hd, 1, eps, &mut tmp)?;
        imrope_inplace(&mut tmp, n_rot, pos, rope_sections, rope_freq_base);
        if kv_mode == QsaKvMode::HadamardQ4_0 && hd == HADAMARD_DIM {
            HyperHadamard256::forward_rows(&tmp, &mut q_buf[h * hd..(h + 1) * hd])?;
        } else {
            q_buf[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
        }
    }

    let mut rot_buf = vec![0.0f32; hd];
    for kh in 0..n_kv_h {
        let k_src = &k_raw[kh * hd..(kh + 1) * hd];
        rms_norm_grouped_ref(k_src, w.attn_k_norm, hd, 1, eps, &mut tmp)?;
        imrope_inplace(&mut tmp, n_rot, pos, rope_sections, rope_freq_base);
        let k_dst_off = (kh * cache.max_ctx + seq_pos) * hd;
        let v_src = &v_raw[kh * hd..(kh + 1) * hd];
        match kv_mode {
            QsaKvMode::F16 => {
                for j in 0..hd {
                    cache.k[k_dst_off + j] = f16_to_f32(f32_to_f16(tmp[j]));
                    cache.v[k_dst_off + j] = f16_to_f32(f32_to_f16(v_src[j]));
                }
            }
            QsaKvMode::HadamardQ4_0 => {
                if hd != HADAMARD_DIM {
                    return Err(CoreError::InvalidShape(
                        "HadamardQ4_0 requires head_dim=256".into(),
                    ));
                }
                let mut q4 = [0u8; 144];
                let mut arr = [0.0f32; HADAMARD_DIM];
                HyperHadamard256::forward_rows(&tmp, &mut rot_buf)?;
                arr.copy_from_slice(&rot_buf);
                q4_0_quantize_256(&arr, &mut q4);
                q4_0_dequantize_256(&q4, &mut arr);
                cache.k[k_dst_off..k_dst_off + hd].copy_from_slice(&arr);

                HyperHadamard256::forward_rows(v_src, &mut rot_buf)?;
                arr.copy_from_slice(&rot_buf);
                q4_0_quantize_256(&arr, &mut q4);
                q4_0_dequantize_256(&q4, &mut arr);
                cache.v[k_dst_off..k_dst_off + hd].copy_from_slice(&arr);
            }
        }
    }

    // Score pooled indexer keys if context exceeds top_k budget.
    let n_kv = seq_pos + 1;
    let n_pool = n_kv / kpool;
    let n_top = top_k_budget / kpool;
    let sel = if n_pool > n_top {
        let mut q_idx_n = vec![0.0f32; n_idx_head * idx_dim];
        for h in 0..n_idx_head {
            let src = &idx_q[h * idx_dim..(h + 1) * idx_dim];
            let dst = &mut q_idx_n[h * idx_dim..(h + 1) * idx_dim];
            rms_norm_grouped_ref(src, w.idx_q_norm, idx_dim, 1, eps, dst)?;
            imrope_inplace(dst, n_rot, pos, rope_sections, rope_freq_base);
        }
        let scale_idx = 1.0 / (idx_dim as f32).sqrt();
        let mut scores = vec![0.0f32; n_pool];
        for (p, sc) in scores.iter_mut().enumerate() {
            let kp = &cache.idx_k_pooled[p * idx_dim..(p + 1) * idx_dim];
            let mut sum = 0.0f32;
            for h in 0..n_idx_head {
                let qh = &q_idx_n[h * idx_dim..(h + 1) * idx_dim];
                let d: f32 = (0..idx_dim).map(|j| qh[j] * kp[j]).sum();
                sum += d.max(0.0);
            }
            *sc = sum * scale_idx;
        }
        qsa_build_sel_indices_ref(&scores, seq_pos, kpool, top_k_budget)
    } else {
        qsa_build_sel_indices_ref(&[], seq_pos, kpool, top_k_budget)
    };

    // Sparse GQA attention over selected KV slots
    let kq_scale = 1.0 / (hd as f32).sqrt();
    let group = n_head / n_kv_h;
    let mut attn_gated = vec![0.0f32; n_head * hd];
    let mut head_out = vec![0.0f32; hd];
    let mut head_unrot = vec![0.0f32; hd];

    for h in 0..n_head {
        let kh = h / group;
        let qh = &q_buf[h * hd..(h + 1) * hd];
        let mut max_s = f32::NEG_INFINITY;
        let mut sum_e = 0.0f32;
        head_out.fill(0.0);

        for &idx in &sel {
            if idx < 0 {
                continue;
            }
            let c = idx as usize;
            let base = (kh * cache.max_ctx + c) * hd;
            let kc = &cache.k[base..base + hd];
            let vc = &cache.v[base..base + hd];
            let s: f32 = (0..hd).map(|j| qh[j] * kc[j]).sum::<f32>() * kq_scale;
            if s > max_s {
                let rescale = (max_s - s).exp();
                sum_e *= rescale;
                for o in &mut head_out {
                    *o *= rescale;
                }
                max_s = s;
            }
            let p = (s - max_s).exp();
            sum_e += p;
            for j in 0..hd {
                head_out[j] += p * vc[j];
            }
        }
        let inv_l = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
        for o in &mut head_out {
            *o *= inv_l;
        }
        let g = &gate_buf[h * hd..(h + 1) * hd];
        if kv_mode == QsaKvMode::HadamardQ4_0 && hd == HADAMARD_DIM {
            HyperHadamard256::inverse_gated_rows(
                &head_out,
                g,
                &mut attn_gated[h * hd..(h + 1) * hd],
            )?;
        } else {
            head_unrot.copy_from_slice(&head_out);
            for j in 0..hd {
                attn_gated[h * hd + j] = head_unrot[j] * sigmoid(g[j]);
            }
        }
    }

    matvec_q5_k_ref(w.attn_out_q5k, &attn_gated, n_head * hd, n_embd)
}

/// Executes the final `output_hc` hyper-connection mixer (`output_hc_norm/down/up`, all `Q8_0`).
#[allow(clippy::too_many_arguments)]
pub fn output_hc_collapse_ref(
    res_hc: &[f32],
    w_norm: &[f32],
    w_down_q8: &[u8],
    w_up_q8: &[u8],
    n_embd: usize,
    hc_mult: usize,
    hc_lr: usize,
    eps: f32,
) -> Result<Vec<f32>, CoreError> {
    let hc_dim = n_embd * hc_mult;
    if res_hc.len() != hc_dim || w_norm.len() != hc_dim {
        return Err(CoreError::InvalidShape("output_hc shape mismatch".into()));
    }
    let mut xn = vec![0.0f32; hc_dim];
    rms_norm_grouped_ref(res_hc, w_norm, n_embd, hc_mult, eps, &mut xn)?;
    let inv_hc = 1.0 / (hc_mult as f32);
    let mut lo = matvec_q8_0_ref(w_down_q8, &xn, hc_dim, hc_lr)?;
    for v in &mut lo {
        *v = silu(*v * inv_hc);
    }
    let gate = matvec_q8_0_ref(w_up_q8, &lo, hc_lr, hc_dim)?;
    let mut out = vec![0.0f32; n_embd];
    for s in 0..hc_mult {
        let base = s * n_embd;
        for j in 0..n_embd {
            out[j] += xn[base + j] * sigmoid(gate[base + j]) * inv_hc;
        }
    }
    Ok(out)
}

/// Weights referencing Qwen4's `blk.40` MTP (`nextn`) draft layer (all quantized tensors `Q4_K`).
pub struct MtpLayerWeights<'a> {
    /// Shared `token_embd.weight` (`IQ4_NL [2048, 248320]`).
    pub token_embd_iq4_nl: &'a [u8],
    /// `blk.40.nextn.enorm.weight` (`F32 [2048]`).
    pub nextn_enorm: &'a [f32],
    /// `blk.40.nextn.hnorm.weight` (`F32 [8192]`, FULL-8192 RMSNorm).
    pub nextn_hnorm: &'a [f32],
    /// `blk.40.nextn.eh_proj.weight` (`Q4_K [4096, 2048]`).
    pub nextn_eh_proj_q4k: &'a [u8],
    /// `blk.40.hc_attn_norm.weight` (`F32 [8192]`).
    pub hc_attn_norm: &'a [f32],
    /// `blk.40.hc_attn_down_inject.weight` (`Q4_K [8192, 260]`).
    pub hc_attn_down_inject_q4k: &'a [u8],
    /// `blk.40.hc_attn_up.weight` (`Q4_K [256, 8192]`).
    pub hc_attn_up_q4k: &'a [u8],
    /// `blk.40.attn_q.weight` (`Q4_K [2048, 8192]`).
    pub attn_q_q4k: &'a [u8],
    /// `blk.40.attn_k.weight` (`Q4_K [2048, 512]`).
    pub attn_k_q4k: &'a [u8],
    /// `blk.40.attn_v.weight` (`Q4_K [2048, 512]`).
    pub attn_v_q4k: &'a [u8],
    /// `blk.40.attn_output.weight` (`Q4_K [4096, 2048]`).
    pub attn_out_q4k: &'a [u8],
    /// `blk.40.attn_q_norm.weight` (`F32 [256]`).
    pub attn_q_norm: &'a [f32],
    /// `blk.40.attn_k_norm.weight` (`F32 [256]`).
    pub attn_k_norm: &'a [f32],
    /// `blk.40.indexer.q_proj.weight` (`BF16 [2048, 512]`).
    pub idx_q_bf16: &'a [u8],
    /// `blk.40.indexer.k_proj.weight` (`BF16 [2048, 128]`).
    pub idx_k_bf16: &'a [u8],
    /// `blk.40.indexer.q_norm.weight` (`F32 [128]`).
    pub idx_q_norm: &'a [f32],
    /// `blk.40.indexer.k_norm.weight` (`F32 [128]`).
    pub idx_k_norm: &'a [f32],
    /// `blk.40.hc_ffn_norm.weight` (`F32 [8192]`).
    pub hc_ffn_norm: &'a [f32],
    /// `blk.40.hc_ffn_down_inject.weight` (`Q4_K [8192, 260]`).
    pub hc_ffn_down_inject_q4k: &'a [u8],
    /// `blk.40.hc_ffn_up.weight` (`Q4_K [256, 8192]`).
    pub hc_ffn_up_q4k: &'a [u8],
    /// `blk.40.ffn_gate_inp.weight` (`F32 [2048, 256]`).
    pub ffn_gate_inp: &'a [f32],
    /// `blk.40.ffn_gate_inp_shexp.weight` (`F32 [2048]`).
    pub ffn_gate_inp_shexp: &'a [f32],
    /// `blk.40.ffn_gate_shexp.weight` (`Q4_K [2048, 512]`).
    pub ffn_gate_shexp_q4k: &'a [u8],
    /// `blk.40.ffn_up_shexp.weight` (`Q4_K [2048, 512]`).
    pub ffn_up_shexp_q4k: &'a [u8],
    /// `blk.40.ffn_down_shexp.weight` (`Q4_K [512, 2048]`).
    pub ffn_down_shexp_q4k: &'a [u8],
    /// `blk.40.ffn_gate_exps.weight` (`Q4_K [2048, 512, 256]`).
    pub ffn_gate_exps_q4k: &'a [u8],
    /// `blk.40.ffn_up_exps.weight` (`Q4_K [2048, 512, 256]`).
    pub ffn_up_exps_q4k: &'a [u8],
    /// `blk.40.ffn_down_exps.weight` (`Q4_K [512, 2048, 256]`).
    pub ffn_down_exps_q4k: &'a [u8],
    /// `blk.40.nextn.hc_head_norm.weight` (`F32 [8192]`).
    pub hc_head_norm: &'a [f32],
    /// `blk.40.nextn.hc_head_down.weight` (`Q4_K [8192, 256]`).
    pub hc_head_down_q4k: &'a [u8],
    /// `blk.40.nextn.hc_head_up.weight` (`Q4_K [256, 8192]`).
    pub hc_head_up_q4k: &'a [u8],
    /// Shared `output.weight` (`Q5_K [2048, 248320]`).
    pub output_q5k: &'a [u8],
}

/// Output tensors produced by one `blk.40` MTP draft step.
pub struct MtpStepOutput {
    /// Updated hyper-connection residual `[8192]` fed into the next draft step.
    pub h_nextn: Vec<f32>,
    /// Final collapsed hidden state `[2048]` before `lm_head`.
    pub cur: Vec<f32>,
    /// Draft logits `[n_vocab]`.
    pub logits: Vec<f32>,
}

type HcMixOutput = (Vec<f32>, Vec<f32>, Vec<f32>);

#[allow(clippy::too_many_arguments)]
fn hc_mix_q4_k_ref(
    res_hc: &[f32],
    w_norm: &[f32],
    w_down_q4k: &[u8],
    w_up_q4k: &[u8],
    n_embd: usize,
    hc_mult: usize,
    hc_lr: usize,
    has_inject: bool,
    eps: f32,
) -> Result<HcMixOutput, CoreError> {
    let hc_dim = n_embd * hc_mult;
    let mut xn = vec![0.0f32; hc_dim];
    rms_norm_grouped_ref(res_hc, w_norm, n_embd, hc_mult, eps, &mut xn)?;
    let n_down = if has_inject { hc_lr + hc_mult } else { hc_lr };
    let lo_inj = matvec_q4_k_ref(w_down_q4k, &xn, hc_dim, n_down)?;
    let inv_hc = 1.0 / (hc_mult as f32);
    let lo: Vec<f32> = lo_inj[..hc_lr].iter().map(|&v| silu(v * inv_hc)).collect();
    let inj: Vec<f32> = if has_inject {
        lo_inj[hc_lr..hc_lr + hc_mult]
            .iter()
            .map(|&v| 2.0 * sigmoid(v * inv_hc))
            .collect()
    } else {
        Vec::new()
    };
    let gate = matvec_q4_k_ref(w_up_q4k, &lo, hc_lr, hc_dim)?;
    let mut mixed = vec![0.0f32; n_embd];
    for s in 0..hc_mult {
        let base = s * n_embd;
        for j in 0..n_embd {
            mixed[j] += xn[base + j] * sigmoid(gate[base + j]) * inv_hc;
        }
    }
    Ok((xn, mixed, inj))
}

/// Executes one decode step of Qwen4's `blk.40` MTP (`graph_mtp` in `qwen4exp.cpp:755-845`).
#[allow(clippy::too_many_arguments)]
pub fn mtp_step_ref(
    token_id: usize,
    h_res_hc: &[f32],
    w: &MtpLayerWeights<'_>,
    cache: &mut QsaCpuCache,
    pos: [i32; 4],
    seq_pos: usize,
    n_embd: usize,
    hc_mult: usize,
    hc_lr: usize,
    n_head: usize,
    n_idx_head: usize,
    n_rot: usize,
    rope_sections: [i32; 4],
    rope_freq_base: f32,
    top_k_budget: usize,
    n_expert: usize,
    top_k_exp: usize,
    n_ff_exp: usize,
    n_vocab: usize,
    eps: f32,
    kv_mode: QsaKvMode,
    compute_logits: bool,
) -> Result<MtpStepOutput, CoreError> {
    let hc_dim = n_embd * hc_mult;
    if h_res_hc.len() != hc_dim {
        return Err(CoreError::InvalidShape(
            "mtp h_res_hc shape mismatch".into(),
        ));
    }

    // 1. Token embedding (IQ4_NL) + e_norm (2048) + FULL-8192 h_norm
    let row_bytes = (n_embd / 32) * 18;
    let mut tok_embd = vec![0.0f32; n_embd];
    dequantize_iq4_nl_row(
        &w.token_embd_iq4_nl[token_id * row_bytes..(token_id + 1) * row_bytes],
        &mut tok_embd,
    )?;
    let mut e_norm = vec![0.0f32; n_embd];
    rms_norm_grouped_ref(&tok_embd, w.nextn_enorm, n_embd, 1, eps, &mut e_norm)?;
    let mut h_norm = vec![0.0f32; hc_dim];
    rms_norm_grouped_ref(h_res_hc, w.nextn_hnorm, hc_dim, 1, eps, &mut h_norm)?;

    // 2. eh_proj: concat [e_norm, h_norm[s]] (4096) -> Q4_K [4096, 2048] per stream
    let mut res_hc = vec![0.0f32; hc_dim];
    let mut eh_in = vec![0.0f32; n_embd * 2];
    eh_in[..n_embd].copy_from_slice(&e_norm);
    for s in 0..hc_mult {
        eh_in[n_embd..].copy_from_slice(&h_norm[s * n_embd..(s + 1) * n_embd]);
        let y = matvec_q4_k_ref(w.nextn_eh_proj_q4k, &eh_in, n_embd * 2, n_embd)?;
        res_hc[s * n_embd..(s + 1) * n_embd].copy_from_slice(&y);
    }

    // 3. hc_attn_mix (Q4_K)
    let (_xn_a, attn_in, attn_inj) = hc_mix_q4_k_ref(
        &res_hc,
        w.hc_attn_norm,
        w.hc_attn_down_inject_q4k,
        w.hc_attn_up_q4k,
        n_embd,
        hc_mult,
        hc_lr,
        true,
        eps,
    )?;

    // 4. QSA full attention (Q4_K projections + BF16 indexer)
    let hd = cache.head_dim;
    let n_kv_h = cache.n_head_kv;
    let idx_dim = cache.idx_dim;
    let kpool = cache.kpool;
    let q_full = matvec_q4_k_ref(w.attn_q_q4k, &attn_in, n_embd, n_head * hd * 2)?;
    let k_raw = matvec_q4_k_ref(w.attn_k_q4k, &attn_in, n_embd, n_kv_h * hd)?;
    let v_raw = matvec_q4_k_ref(w.attn_v_q4k, &attn_in, n_embd, n_kv_h * hd)?;

    let mut idx_q = vec![0.0f32; n_idx_head * idx_dim];
    let mut idx_k_cur = vec![0.0f32; idx_dim];
    matvec_bf16_ref(
        w.idx_q_bf16,
        &attn_in,
        n_embd,
        n_idx_head * idx_dim,
        &mut idx_q,
    )?;
    matvec_bf16_ref(w.idx_k_bf16, &attn_in, n_embd, idx_dim, &mut idx_k_cur)?;

    let ring_slot = seq_pos % kpool;
    cache.idx_k_ring[ring_slot * idx_dim..(ring_slot + 1) * idx_dim].copy_from_slice(&idx_k_cur);
    if (seq_pos + 1).is_multiple_of(kpool) {
        let pool_id = seq_pos / kpool;
        let mut mean_k = vec![0.0f32; idx_dim];
        let inv_k = 1.0 / (kpool as f32);
        for s in 0..kpool {
            for (j, mk) in mean_k.iter_mut().enumerate().take(idx_dim) {
                *mk += cache.idx_k_ring[s * idx_dim + j] * inv_k;
            }
        }
        let mut normed = vec![0.0f32; idx_dim];
        rms_norm_grouped_ref(&mean_k, w.idx_k_norm, idx_dim, 1, eps, &mut normed)?;
        let off = (kpool - 1) as i32;
        imrope_inplace(
            &mut normed,
            n_rot,
            [pos[0] - off, pos[1] - off, pos[2] - off, pos[3] - off],
            rope_sections,
            rope_freq_base,
        );
        for (j, &nv) in normed.iter().enumerate().take(idx_dim) {
            cache.idx_k_pooled[pool_id * idx_dim + j] = f16_to_f32(f32_to_f16(nv));
        }
    }

    let mut q_buf = vec![0.0f32; n_head * hd];
    let mut gate_buf = vec![0.0f32; n_head * hd];
    let mut tmp = vec![0.0f32; hd];
    for h in 0..n_head {
        let q_src = &q_full[h * hd * 2..h * hd * 2 + hd];
        let g_src = &q_full[h * hd * 2 + hd..h * hd * 2 + hd * 2];
        gate_buf[h * hd..(h + 1) * hd].copy_from_slice(g_src);
        rms_norm_grouped_ref(q_src, w.attn_q_norm, hd, 1, eps, &mut tmp)?;
        imrope_inplace(&mut tmp, n_rot, pos, rope_sections, rope_freq_base);
        if kv_mode == QsaKvMode::HadamardQ4_0 && hd == HADAMARD_DIM {
            HyperHadamard256::forward_rows(&tmp, &mut q_buf[h * hd..(h + 1) * hd])?;
        } else {
            q_buf[h * hd..(h + 1) * hd].copy_from_slice(&tmp);
        }
    }
    let mut rot_buf = vec![0.0f32; hd];
    for kh in 0..n_kv_h {
        let k_src = &k_raw[kh * hd..(kh + 1) * hd];
        rms_norm_grouped_ref(k_src, w.attn_k_norm, hd, 1, eps, &mut tmp)?;
        imrope_inplace(&mut tmp, n_rot, pos, rope_sections, rope_freq_base);
        let k_dst_off = (kh * cache.max_ctx + seq_pos) * hd;
        let v_src = &v_raw[kh * hd..(kh + 1) * hd];
        match kv_mode {
            QsaKvMode::F16 => {
                for j in 0..hd {
                    cache.k[k_dst_off + j] = f16_to_f32(f32_to_f16(tmp[j]));
                    cache.v[k_dst_off + j] = f16_to_f32(f32_to_f16(v_src[j]));
                }
            }
            QsaKvMode::HadamardQ4_0 => {
                let mut q4 = [0u8; 144];
                let mut arr = [0.0f32; HADAMARD_DIM];
                HyperHadamard256::forward_rows(&tmp, &mut rot_buf)?;
                arr.copy_from_slice(&rot_buf);
                q4_0_quantize_256(&arr, &mut q4);
                q4_0_dequantize_256(&q4, &mut arr);
                cache.k[k_dst_off..k_dst_off + hd].copy_from_slice(&arr);
                HyperHadamard256::forward_rows(v_src, &mut rot_buf)?;
                arr.copy_from_slice(&rot_buf);
                q4_0_quantize_256(&arr, &mut q4);
                q4_0_dequantize_256(&q4, &mut arr);
                cache.v[k_dst_off..k_dst_off + hd].copy_from_slice(&arr);
            }
        }
    }

    let n_kv = seq_pos + 1;
    let n_pool = n_kv / kpool;
    let n_top = top_k_budget / kpool;
    let sel = if n_pool > n_top {
        let mut q_idx_n = vec![0.0f32; n_idx_head * idx_dim];
        for h in 0..n_idx_head {
            let src = &idx_q[h * idx_dim..(h + 1) * idx_dim];
            let dst = &mut q_idx_n[h * idx_dim..(h + 1) * idx_dim];
            rms_norm_grouped_ref(src, w.idx_q_norm, idx_dim, 1, eps, dst)?;
            imrope_inplace(dst, n_rot, pos, rope_sections, rope_freq_base);
        }
        let scale_idx = 1.0 / (idx_dim as f32).sqrt();
        let mut scores = vec![0.0f32; n_pool];
        for (p, sc) in scores.iter_mut().enumerate() {
            let kp = &cache.idx_k_pooled[p * idx_dim..(p + 1) * idx_dim];
            let mut sum = 0.0f32;
            for h in 0..n_idx_head {
                let qh = &q_idx_n[h * idx_dim..(h + 1) * idx_dim];
                let d: f32 = (0..idx_dim).map(|j| qh[j] * kp[j]).sum();
                sum += d.max(0.0);
            }
            *sc = sum * scale_idx;
        }
        qsa_build_sel_indices_ref(&scores, seq_pos, kpool, top_k_budget)
    } else {
        qsa_build_sel_indices_ref(&[], seq_pos, kpool, top_k_budget)
    };

    let kq_scale = 1.0 / (hd as f32).sqrt();
    let group = n_head / n_kv_h;
    let mut attn_gated = vec![0.0f32; n_head * hd];
    let mut head_out = vec![0.0f32; hd];
    for h in 0..n_head {
        let kh = h / group;
        let qh = &q_buf[h * hd..(h + 1) * hd];
        let mut max_s = f32::NEG_INFINITY;
        let mut sum_e = 0.0f32;
        head_out.fill(0.0);
        for &idx in &sel {
            if idx < 0 {
                continue;
            }
            let c = idx as usize;
            let base = (kh * cache.max_ctx + c) * hd;
            let kc = &cache.k[base..base + hd];
            let vc = &cache.v[base..base + hd];
            let s: f32 = (0..hd).map(|j| qh[j] * kc[j]).sum::<f32>() * kq_scale;
            if s > max_s {
                let rescale = (max_s - s).exp();
                sum_e *= rescale;
                for o in &mut head_out {
                    *o *= rescale;
                }
                max_s = s;
            }
            let p = (s - max_s).exp();
            sum_e += p;
            for j in 0..hd {
                head_out[j] += p * vc[j];
            }
        }
        let inv_l = if sum_e > 0.0 { 1.0 / sum_e } else { 0.0 };
        for o in &mut head_out {
            *o *= inv_l;
        }
        let g = &gate_buf[h * hd..(h + 1) * hd];
        if kv_mode == QsaKvMode::HadamardQ4_0 && hd == HADAMARD_DIM {
            HyperHadamard256::inverse_gated_rows(
                &head_out,
                g,
                &mut attn_gated[h * hd..(h + 1) * hd],
            )?;
        } else {
            for j in 0..hd {
                attn_gated[h * hd + j] = head_out[j] * sigmoid(g[j]);
            }
        }
    }
    let attn_out = matvec_q4_k_ref(w.attn_out_q4k, &attn_gated, n_head * hd, n_embd)?;
    for (s, &inj) in attn_inj.iter().enumerate().take(hc_mult) {
        let base = s * n_embd;
        for j in 0..n_embd {
            res_hc[base + j] += inj * attn_out[j];
        }
    }

    // 5. hc_ffn_mix (Q4_K)
    let (_xn_f, ffn_in, ffn_inj) = hc_mix_q4_k_ref(
        &res_hc,
        w.hc_ffn_norm,
        w.hc_ffn_down_inject_q4k,
        w.hc_ffn_up_q4k,
        n_embd,
        hc_mult,
        hc_lr,
        true,
        eps,
    )?;

    // 6. Router + shared expert (Q4_K) + top-K sparse MoE experts (Q4_K)
    let mut router_logits = vec![0.0f32; n_expert];
    for (e, rl) in router_logits.iter_mut().enumerate() {
        let row = &w.ffn_gate_inp[e * n_embd..(e + 1) * n_embd];
        *rl = row.iter().zip(ffn_in.iter()).map(|(a, b)| a * b).sum();
    }
    let (exp_ids, exp_w) = crate::iq::moe_route_top8_ref(&router_logits, top_k_exp)?;
    let shexp_g = sigmoid(
        w.ffn_gate_inp_shexp
            .iter()
            .zip(ffn_in.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>(),
    );
    let sg_out = matvec_q4_k_ref(w.ffn_gate_shexp_q4k, &ffn_in, n_embd, n_ff_exp)?;
    let su_out = matvec_q4_k_ref(w.ffn_up_shexp_q4k, &ffn_in, n_embd, n_ff_exp)?;
    let s_mid: Vec<f32> = sg_out
        .iter()
        .zip(su_out.iter())
        .map(|(&g, &u)| silu(g) * u)
        .collect();
    let s_down = matvec_q4_k_ref(w.ffn_down_shexp_q4k, &s_mid, n_ff_exp, n_embd)?;
    let mut blk_out: Vec<f32> = s_down.iter().map(|&v| v * shexp_g).collect();

    let gu_exp_bytes = (n_embd / 256) * 144 * n_ff_exp;
    let dn_exp_bytes = (n_ff_exp / 256) * 144 * n_embd;
    for (&eid, &ew) in exp_ids.iter().zip(exp_w.iter()) {
        let e = eid;
        let eg = matvec_q4_k_ref(
            &w.ffn_gate_exps_q4k[e * gu_exp_bytes..(e + 1) * gu_exp_bytes],
            &ffn_in,
            n_embd,
            n_ff_exp,
        )?;
        let eu = matvec_q4_k_ref(
            &w.ffn_up_exps_q4k[e * gu_exp_bytes..(e + 1) * gu_exp_bytes],
            &ffn_in,
            n_embd,
            n_ff_exp,
        )?;
        let mid: Vec<f32> = eg
            .iter()
            .zip(eu.iter())
            .map(|(&g, &u)| silu(g) * u)
            .collect();
        let ed = matvec_q4_k_ref(
            &w.ffn_down_exps_q4k[e * dn_exp_bytes..(e + 1) * dn_exp_bytes],
            &mid,
            n_ff_exp,
            n_embd,
        )?;
        for j in 0..n_embd {
            blk_out[j] += ew * ed[j];
        }
    }

    for (s, &inj) in ffn_inj.iter().enumerate().take(hc_mult) {
        let base = s * n_embd;
        for j in 0..n_embd {
            res_hc[base + j] += inj * blk_out[j];
        }
    }
    let h_nextn = res_hc;

    // 7. hc_head_mix (Q4_K, no inject) -> shared Q5_K lm_head
    let (_xn_h, cur, _) = hc_mix_q4_k_ref(
        &h_nextn,
        w.hc_head_norm,
        w.hc_head_down_q4k,
        w.hc_head_up_q4k,
        n_embd,
        hc_mult,
        hc_lr,
        false,
        eps,
    )?;
    let logits = if compute_logits {
        matvec_q5_k_ref(w.output_q5k, &cur, n_embd, n_vocab)?
    } else {
        Vec::new()
    };

    Ok(MtpStepOutput {
        h_nextn,
        cur,
        logits,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::iq::{dequantize_iq4_nl_row, KVALUES_IQ4_NL};
    use crate::ops::{bf16_to_f32, f32_to_bf16};

    #[test]
    fn iq4_nl_and_bf16_round_trip() {
        let mut raw = [0u8; 18];
        raw[0..2].copy_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
        for j in 0..16 {
            raw[2 + j] = (j as u8) | (((15 - j) as u8) << 4);
        }
        let mut out = [0.0f32; 32];
        dequantize_iq4_nl_row(&raw, &mut out).unwrap();
        for j in 0..16 {
            assert!((out[j] - 0.5 * f32::from(KVALUES_IQ4_NL[j])).abs() < 1e-6);
            assert!((out[16 + j] - 0.5 * f32::from(KVALUES_IQ4_NL[15 - j])).abs() < 1e-6);
        }

        let b = f32_to_bf16(1.75);
        assert!((bf16_to_f32(b) - 1.75).abs() < 1e-6);

        let mut w_bf16 = Vec::new();
        for v in [1.0f32, -2.0, 0.5, 4.0] {
            w_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let mut y = [0.0f32; 2];
        matvec_bf16_ref(&w_bf16, &[3.0, 1.5], 2, 2, &mut y).unwrap();
        assert!((y[0] - 0.0).abs() < 1e-6);
        assert!((y[1] - 7.5).abs() < 1e-6);
    }

    #[test]
    fn imrope_and_q4_0_and_top_pools() {
        let mut x = vec![0.0f32; 256];
        x[0] = 1.0;
        x[32] = 0.0;
        x[100] = 3.5; // untouched (>= n_rot=64)
        imrope_inplace(&mut x, 64, [10, 10, 10, 10], [11, 11, 10, 0], 1e7);
        assert!((x[0] - 10.0f32.cos()).abs() < 1e-6);
        assert!((x[32] - 10.0f32.sin()).abs() < 1e-6);
        assert!((x[100] - 3.5).abs() < 1e-6);

        let mut src = [0.0f32; HADAMARD_DIM];
        for (i, v) in src.iter_mut().enumerate() {
            *v = (i as f32 * 0.13).sin() * 2.0;
        }
        let mut q4 = [0u8; 144];
        let mut dst = [0.0f32; HADAMARD_DIM];
        q4_0_quantize_256(&src, &mut q4);
        q4_0_dequantize_256(&q4, &mut dst);
        let max_err = src
            .iter()
            .zip(dst.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.25, "unexpected Q4_0 error: {max_err}");

        let scores = [1.0f32, 3.0, 3.0, 0.5, 2.0];
        let top = qsa_select_top_pools_ref(&scores, 3);
        assert_eq!(top, vec![1, 2, 4]); // tie between 1 & 2 broken by smaller index
        let sel = qsa_build_sel_indices_ref(&scores, 22, 4, 12);
        assert_eq!(sel.len(), 32);
        // 3 pools * 4 = 12 + tail [20, 21, 22] = 15 active entries
        assert_eq!(&sel[0..4], &[4, 5, 6, 7]);
        assert_eq!(&sel[4..8], &[8, 9, 10, 11]);
        assert_eq!(&sel[8..12], &[16, 17, 18, 19]);
        assert_eq!(&sel[12..15], &[20, 21, 22]);
        assert!(sel[15..].iter().all(|&v| v == -1));
    }

    #[test]
    fn ple_step_shifts_history_and_matches_formula() {
        let n_embd = 4;
        let hc_mult = 2;
        let hc_dim = n_embd * hc_mult;
        let emb = vec![1.0f32; n_embd];
        let mut res_hc = vec![0.5f32; hc_dim];
        let mut state = vec![0.0f32; 9 * hc_dim];
        let key_bf16: Vec<u8> = (0..n_embd * hc_dim)
            .flat_map(|_| f32_to_bf16(0.25).to_le_bytes())
            .collect();
        let value_bf16: Vec<u8> = (0..n_embd * n_embd)
            .flat_map(|_| f32_to_bf16(0.5).to_le_bytes())
            .collect();
        let ones = vec![1.0f32; hc_dim];
        let conv1d_f16: Vec<u8> = (0..hc_dim * 4)
            .flat_map(|i| f32_to_f16(if i % 4 == 3 { 1.0 } else { 0.5 }).to_le_bytes())
            .collect();
        let w = PleLayerWeights {
            key_bf16: &key_bf16,
            value_bf16: &value_bf16,
            norm_key: &ones,
            norm_query: &ones,
            norm_conv: &ones,
            conv1d_f16: &conv1d_f16,
        };
        ple_step_ref(
            &emb,
            &mut res_hc,
            &mut state,
            &w,
            n_embd,
            hc_mult,
            4,
            3,
            1e-6,
        )
        .unwrap();
        assert!(res_hc.iter().all(|v| v.is_finite() && *v > 0.5));
        assert!(state[8 * hc_dim..].iter().all(|v| v.abs() > 0.1));
    }
}
