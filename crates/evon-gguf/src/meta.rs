//! Parsed `qwen4exp` architecture hyperparameters from GGUF shard 1 metadata.

use crate::{GgufError, GgufFile, GgufMetadataValue};

/// Complete `qwen4exp` runtime metadata required by the pure Rust + Metal forward pass.
#[derive(Debug, Clone)]
pub struct Qwen4GgufMeta {
    /// Number of trunk transformer layers (`40` for Qwen4-35B-A3B).
    pub n_layers: usize,
    /// Number of MTP draft layers (`1`, `blk.40`).
    pub n_mtp_layers: usize,
    /// Model embedding dimension (`2048`).
    pub n_embd: usize,
    /// Hyper-connection residual stream multiplicity (`4`).
    pub hc_mult: usize,
    /// Hyper-connection bottleneck dimension (`256`).
    pub hc_low_rank: usize,
    /// Query attention head count (`16`).
    pub n_head: usize,
    /// Key/value head count for GQA (`2`).
    pub n_head_kv: usize,
    /// Attention head dimension (`256`).
    pub head_dim: usize,
    /// Vocabulary size (`248320`, derived from `token_embd.weight`).
    pub n_vocab: usize,
    /// Total MoE experts per layer (`256`).
    pub n_expert: usize,
    /// Active MoE experts per token (`8`).
    pub n_expert_used: usize,
    /// Per-expert FFN intermediate width (`512`).
    pub n_ff_exp: usize,
    /// Shared expert FFN intermediate width (`512`).
    pub n_ff_shexp: usize,
    /// RMSNorm epsilon (`1e-6`).
    pub rms_eps: f32,
    /// Rotary dimension count (`64`).
    pub rope_dim: usize,
    /// Rotary frequency base (`1e7`).
    pub rope_freq_base: f32,
    /// Interleaved MRoPE dimension sections (`[11, 11, 10, 0]`).
    pub rope_sections: [i32; 4],
    /// Per-layer recurrent flag (`true` = DeltaNet, `false` = QSA full attention).
    pub recurrent_layers: Vec<bool>,
    /// Per-layer QSA key-pool compression ratio (`0` for DeltaNet, `4` for QSA).
    pub compress_ratios: Vec<u32>,
    /// QSA indexer query head count (`4`).
    pub indexer_n_head: usize,
    /// QSA indexer head dimension (`128`).
    pub indexer_head_size: usize,
    /// QSA sparse token budget (`2048`).
    pub indexer_top_k: usize,
    /// QSA pool block size (`4`).
    pub indexer_kpool: usize,
    /// Layer indices hosting an Engram / PLE module (`[1]`).
    pub ple_layers: Vec<usize>,
    /// PLE n-gram window size (`3`).
    pub ple_ngram_size: usize,
    /// PLE hash heads per n-gram order (`8`).
    pub ple_heads_per_ngram: usize,
    /// PLE dilated causal conv kernel size (`4`).
    pub ple_conv_kernel: usize,
    /// PLE EOS boundary token ID (`248044`).
    pub ple_eos_token_id: i32,
    /// PLE multimodal image placeholder token ID (`248056`).
    pub ple_image_token_id: i32,
    /// PLE per-head embedding width (`128`).
    pub ple_head_dim: usize,
    /// PLE n-gram hash multipliers (`len == ple_ngram_size`).
    pub ple_layer_multipliers: Vec<u64>,
    /// PLE per-head table row offsets (`len == (ngram_size - 1) * heads_per_ngram`).
    pub ple_head_offsets: Vec<u32>,
    /// PLE per-head vocabulary sizes (`len == (ngram_size - 1) * heads_per_ngram`).
    pub ple_head_vocab_sizes: Vec<u32>,
}

fn req_u64(gguf: &GgufFile, key: &str) -> Result<u64, GgufError> {
    gguf.meta_u64(key)
        .ok_or_else(|| GgufError::Format(format!("missing u64 metadata key `{key}`")))
}

fn read_u32_vec(gguf: &GgufFile, key: &str) -> Result<Vec<u32>, GgufError> {
    match gguf.metadata.get(key) {
        Some(GgufMetadataValue::UintArray(v)) => Ok(v.iter().map(|&x| x as u32).collect()),
        Some(GgufMetadataValue::IntArray(v)) => Ok(v.iter().map(|&x| x as u32).collect()),
        _ => Err(GgufError::Format(format!(
            "missing integer array metadata key `{key}`"
        ))),
    }
}

impl Qwen4GgufMeta {
    /// Extracts complete `qwen4exp` architecture metadata from a mapped shard 1 GGUF file.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let block_count = req_u64(gguf, "qwen4exp.block_count")? as usize;
        let n_mtp_layers = gguf.meta_u64("qwen4exp.nextn_predict_layers").unwrap_or(0) as usize;
        let n_layers = block_count.checked_sub(n_mtp_layers).ok_or_else(|| {
            GgufError::Format(format!(
                "block_count={block_count} < nextn_predict_layers={n_mtp_layers}"
            ))
        })?;
        let n_embd = req_u64(gguf, "qwen4exp.embedding_length")? as usize;
        let hc_mult = req_u64(gguf, "qwen4exp.hyper_connection.count")? as usize;
        let hc_low_rank = req_u64(gguf, "qwen4exp.hyper_connection.low_rank")? as usize;
        let n_head = req_u64(gguf, "qwen4exp.attention.head_count")? as usize;
        let n_head_kv = req_u64(gguf, "qwen4exp.attention.head_count_kv")? as usize;
        let head_dim = req_u64(gguf, "qwen4exp.attention.key_length")? as usize;
        let n_vocab = gguf
            .tensor("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .ok_or_else(|| GgufError::Format("missing token_embd.weight dims".into()))?
            as usize;
        let n_expert = req_u64(gguf, "qwen4exp.expert_count")? as usize;
        let n_expert_used = req_u64(gguf, "qwen4exp.expert_used_count")? as usize;
        let n_ff_exp = req_u64(gguf, "qwen4exp.expert_feed_forward_length")? as usize;
        let n_ff_shexp = req_u64(gguf, "qwen4exp.expert_shared_feed_forward_length")? as usize;
        let rms_eps = gguf
            .meta_f64("qwen4exp.attention.layer_norm_rms_epsilon")
            .unwrap_or(1e-6) as f32;

        let rope_dim = req_u64(gguf, "qwen4exp.rope.dimension_count")? as usize;
        let rope_freq_base = gguf
            .meta_f64("qwen4exp.rope.freq_base")
            .unwrap_or(10_000_000.0) as f32;
        let mut rope_sections = [0i32; 4];
        match gguf.metadata.get("qwen4exp.rope.dimension_sections") {
            Some(GgufMetadataValue::IntArray(v)) => {
                for (i, &x) in v.iter().take(4).enumerate() {
                    rope_sections[i] = x as i32;
                }
            }
            Some(GgufMetadataValue::UintArray(v)) => {
                for (i, &x) in v.iter().take(4).enumerate() {
                    rope_sections[i] = x as i32;
                }
            }
            _ => {
                return Err(GgufError::Format(
                    "missing qwen4exp.rope.dimension_sections".into(),
                ));
            }
        }

        let recurrent_layers: Vec<bool> =
            if let Some(arr) = gguf.meta_bool_array("qwen4exp.attention.recurrent_layers") {
                arr.iter().take(n_layers).copied().collect()
            } else {
                let interval = gguf
                    .meta_u64("qwen4exp.full_attention_interval")
                    .unwrap_or(4) as usize;
                (0..n_layers).map(|i| (i + 1) % interval != 0).collect()
            };
        if recurrent_layers.len() != n_layers {
            return Err(GgufError::Format(format!(
                "recurrent_layers len {} != n_layers {n_layers}",
                recurrent_layers.len()
            )));
        }

        let compress_ratios_all = read_u32_vec(gguf, "qwen4exp.attention.compress_ratios")?;
        let compress_ratios: Vec<u32> = compress_ratios_all.into_iter().take(n_layers).collect();
        let indexer_kpool = compress_ratios
            .iter()
            .copied()
            .find(|&r| r > 0)
            .unwrap_or(4) as usize;
        let indexer_n_head = req_u64(gguf, "qwen4exp.attention.indexer.head_count")? as usize;
        let indexer_head_size = req_u64(gguf, "qwen4exp.attention.indexer.key_length")? as usize;
        let indexer_top_k = req_u64(gguf, "qwen4exp.attention.indexer.top_k")? as usize;

        let ple_layers = match gguf.metadata.get("qwen4exp.ple.layers") {
            Some(GgufMetadataValue::UintArray(v)) => v.iter().map(|&x| x as usize).collect(),
            Some(GgufMetadataValue::IntArray(v)) => v.iter().map(|&x| x as usize).collect(),
            _ => Vec::new(),
        };

        let (
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_head_dim,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        ) = if !ple_layers.is_empty() {
            let eos = req_u64(gguf, "qwen4exp.ple.eos_token_id")? as i32;
            let img = gguf
                .meta_u64("qwen4exp.ple.image_token_id")
                .map_or(eos, |v| v as i32);
            let mults = gguf
                .meta_u64_array("qwen4exp.ple.layer_multipliers")
                .ok_or_else(|| GgufError::Format("missing qwen4exp.ple.layer_multipliers".into()))?
                .to_vec();
            let offs = read_u32_vec(gguf, "qwen4exp.ple.head_offsets")?;
            let vocs = read_u32_vec(gguf, "qwen4exp.ple.head_vocab_sizes")?;
            (
                req_u64(gguf, "qwen4exp.ple.ngram_size")? as usize,
                req_u64(gguf, "qwen4exp.ple.heads_per_ngram")? as usize,
                req_u64(gguf, "qwen4exp.ple.conv_kernel")? as usize,
                eos,
                img,
                req_u64(gguf, "qwen4exp.embedding_length_per_layer_input")? as usize,
                mults,
                offs,
                vocs,
            )
        } else {
            (0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), Vec::new())
        };

        Ok(Self {
            n_layers,
            n_mtp_layers,
            n_embd,
            hc_mult,
            hc_low_rank,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            rms_eps,
            rope_dim,
            rope_freq_base,
            rope_sections,
            recurrent_layers,
            compress_ratios,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_kpool,
            ple_layers,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_head_dim,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        })
    }

    /// Returns the total number of QSA full-attention layers (`10` for Qwen4-35B-A3B).
    #[must_use]
    pub fn n_qsa_layers(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| !r).count()
    }

    /// Returns the total number of DeltaNet recurrent layers (`30` for Qwen4-35B-A3B).
    #[must_use]
    pub fn n_gdn_layers(&self) -> usize {
        self.recurrent_layers.iter().filter(|&&r| r).count()
    }

    /// Returns the total number of PLE hash heads (`16` for Qwen4-35B-A3B).
    #[must_use]
    pub fn ple_n_heads(&self) -> usize {
        self.ple_ngram_size.saturating_sub(1) * self.ple_heads_per_ngram
    }

    /// Returns the dilated causal conv history length (`(conv_kernel - 1) * ngram_size = 9`).
    #[must_use]
    pub fn ple_conv_hist(&self) -> usize {
        self.ple_conv_kernel.saturating_sub(1) * self.ple_ngram_size
    }
}
