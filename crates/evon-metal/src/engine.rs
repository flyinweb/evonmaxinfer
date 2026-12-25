//! Complete end-to-end pure Rust + Metal Qwen4-35B-A3B (`qwen4exp`) inference engine.

/// Generation controls for [`Qwen4NativeEngine::generate_with_callback`].
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Maximum new tokens to generate.
    pub max_tokens: usize,
    /// Sampling temperature (`<= 0.0` selects deterministic greedy `argmax`).
    pub temperature: f32,
    /// Nucleus sampling cutoff (`0.0 < top_p <= 1.0`).
    pub top_p: f32,
    /// Top-K cutoff (`0` disables top-K truncation).
    pub top_k: usize,
    /// Presence penalty (strictly `0.0` in coding mode).
    pub presence_penalty: f32,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            seed: None,
        }
    }
}

/// Statistics returned by [`Qwen4NativeEngine::prefill_tokens`].
#[derive(Debug, Clone)]
pub struct PrefillStats {
    /// Next-token logits computed at the final prompt position.
    pub logits: Vec<f32>,
    /// Number of prompt tokens processed.
    pub n_tokens: usize,
    /// Wall-clock prefill latency in milliseconds.
    pub prefill_ms: f64,
    /// Prompt throughput in tokens per second.
    pub prefill_tok_s: f64,
}

/// Complete generation output and timing telemetry from [`Qwen4NativeEngine`].
#[derive(Debug, Clone)]
pub struct GenerateOutput {
    /// Generated token IDs (excluding prompt).
    pub token_ids: Vec<u32>,
    /// Decoded UTF-8 assistant text (with special EOS tokens stripped).
    pub text: String,
    /// Number of prompt tokens.
    pub prompt_tokens: usize,
    /// Number of generated completion tokens.
    pub completion_tokens: usize,
    /// Time to first generated token in milliseconds.
    pub ttft_ms: f64,
    /// Prompt prefill throughput in tokens per second.
    pub prefill_tok_s: f64,
    /// Decode phase wall-clock duration in milliseconds.
    pub decode_ms: f64,
    /// Decode throughput in tokens per second.
    pub decode_tok_s: f64,
    /// OpenAI finish reason (`"stop"` or `"length"`).
    pub finish_reason: String,
    /// Process physical memory footprint in GiB after generation.
    pub phys_footprint_gib: f64,
}

#[cfg(target_os = "macos")]
mod macos {
    use std::path::Path;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use evon_core::{dequantize_iq4_nl_row, DType, QsaKvMode};
    use evon_gguf::{
        qwen4_ple_ngram_hashes, EngramPleCache, GgufFile, Qwen4GgufMeta, Qwen4Tokenizer,
    };
    use metal::{Buffer, MTLDispatchType};

    use crate::{
        EvonMetalContext, MetalError, ModelHeadOffsets, MtpLayerOffsets, MtpMetalState,
        PersistentMoeLayerDesc, PleLayerOffsets, QsaLayerOffsets, Qwen4MetalState,
    };

    use super::{GenerateOptions, GenerateOutput, PrefillStats};

    fn phys_footprint_gib() -> f64 {
        #[repr(C)]
        struct RUsageInfoV4 {
            data: [u64; 36],
        }
        extern "C" {
            fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut RUsageInfoV4) -> i32;
        }
        let mut info = RUsageInfoV4 { data: [0u64; 36] };
        let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 4, &mut info) };
        if rc == 0 {
            (info.data[9] as f64) / (1024.0 * 1024.0 * 1024.0)
        } else {
            0.0
        }
    }

    fn argmax(v: &[f32]) -> u32 {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0)
    }

    fn xorshift64(state: &mut u64) -> f32 {
        let mut x = *state;
        if x == 0 {
            x = 0x9e37_79b9_7f4a_7c15;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        ((x >> 40) as f32) / ((1u64 << 24) as f32)
    }

    fn sample_token(logits: &[f32], opts: &GenerateOptions, rng: &mut u64) -> u32 {
        if opts.temperature <= 0.0 {
            return argmax(logits);
        }
        let inv_t = 1.0 / opts.temperature.max(1e-5);
        let mut top: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        let k = if opts.top_k > 0 {
            opts.top_k.min(top.len())
        } else {
            top.len().min(64)
        };
        top.select_nth_unstable_by(k.saturating_sub(1), |a, b| b.1.total_cmp(&a.1));
        top.truncate(k);
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        let max_l = top[0].1 * inv_t;
        let mut probs: Vec<(u32, f32)> = Vec::with_capacity(k);
        let mut sum = 0.0f32;
        for (id, l) in top {
            let p = (l * inv_t - max_l).exp();
            probs.push((id, p));
            sum += p;
        }
        if sum <= 0.0 {
            return probs[0].0;
        }
        for (_, p) in &mut probs {
            *p /= sum;
        }
        let top_p = opts.top_p.clamp(0.01, 1.0);
        let mut cum = 0.0f32;
        let mut kept = 0usize;
        for (_, p) in &probs {
            cum += *p;
            kept += 1;
            if cum >= top_p {
                break;
            }
        }
        let target = xorshift64(rng) * cum;
        let mut acc = 0.0f32;
        for &(id, p) in &probs[..kept] {
            acc += p;
            if target <= acc {
                return id;
            }
        }
        probs[kept - 1].0
    }

    fn map_moe_dtype(dt: DType) -> Result<u32, MetalError> {
        match dt {
            DType::Iq2Xxs => Ok(16),
            DType::Iq2Xs => Ok(17),
            DType::Iq1S => Ok(19),
            DType::Iq1M => Ok(29),
            DType::Q4K => Ok(12),
            other => Err(MetalError::Runtime(format!(
                "unsupported MoE dtype {other:?}"
            ))),
        }
    }

    /// Pure Rust + Metal stateful Qwen4-35B-A3B inference engine (`evon-metal` + `evon-gguf`).
    ///
    /// Note: field declaration order keeps `weights_buf` dropped BEFORE `_s1` unmaps the shard.
    pub struct Qwen4NativeEngine {
        /// Metal compute context and precompiled shaders.
        pub ctx: EvonMetalContext,
        /// Target 40L unified-memory execution state.
        pub state: Qwen4MetalState,
        /// Dedicated `blk.40` MTP draft layer state.
        pub mtp_state: MtpMetalState,
        weights_buf: Buffer,
        layer_descs: Vec<PersistentMoeLayerDesc>,
        qsa_layers: Vec<QsaLayerOffsets>,
        ple_offsets: Option<PleLayerOffsets>,
        head: ModelHeadOffsets,
        /// Offsets for `blk.40` MTP draft layer (retained for Stage 2C-3B speculative verify).
        #[allow(dead_code)]
        mtp_offsets: MtpLayerOffsets,
        ple_cache: EngramPleCache,
        /// GGUF model metadata.
        pub meta: Qwen4GgufMeta,
        /// Exact `qwen4` BPE tokenizer loaded from shard 1.
        pub tokenizer: Qwen4Tokenizer,
        /// Shard 1 backing mmap (kept alive strictly after `weights_buf` drops).
        _s1: GgufFile,
        /// Active sequence token history (used for Engram PLE n-gram hashing).
        token_history: Vec<i32>,
        /// Next sequence position index.
        seq_pos: usize,
        /// Maximum context length allocated.
        max_ctx: usize,
    }

    impl Qwen4NativeEngine {
        /// Loads both GGUF shards read-only and initializes all Metal execution states.
        pub fn load(
            model_dir: impl AsRef<Path>,
            max_ctx: usize,
            kv_mode: QsaKvMode,
        ) -> Result<Self, MetalError> {
            let dir = model_dir.as_ref();
            let s1 = GgufFile::open(dir.join("evon-00001-of-00002.gguf"))?;
            let s2 = GgufFile::open(dir.join("evon-00002-of-00002.gguf"))?;
            let meta = Qwen4GgufMeta::from_gguf(&s1)?;
            let tokenizer = Qwen4Tokenizer::from_gguf(&s1)?;
            let ctx = EvonMetalContext::new()?;
            let zview = ctx.map_zero_copy(s1.as_bytes())?;
            let weights_buf = zview.single_buffer()?;

            let ple_tensor = s2
                .tensor("per_layer_token_embd.weight")
                .ok_or_else(|| MetalError::Runtime("missing per_layer_token_embd.weight".into()))?;
            let ple_base_off = s2.tensor_file_offset(ple_tensor)?;
            let ple_row_bytes = (meta.ple_head_dim / 32) * 18;
            let ple_cache = EngramPleCache::open(
                dir.join("evon-00002-of-00002.gguf"),
                ple_base_off,
                ple_tensor.dims[1] as usize,
                ple_row_bytes,
                64 * 1024 * 1024,
            )?;

            let off_of = |name: &str| -> Result<(u64, DType, u64), MetalError> {
                let info = s1
                    .tensor(name)
                    .ok_or_else(|| MetalError::Runtime(format!("missing tensor {name}")))?;
                let off = s1.tensor_file_offset(info)?;
                let len = s1.tensor_byte_len(info)?;
                let (_buf, boff) = zview.resolve(off, len)?;
                Ok((boff, info.dtype, len as u64))
            };

            let mut layer_descs = Vec::with_capacity(meta.n_layers);
            let mut qsa_layers = Vec::with_capacity(meta.n_qsa_layers());
            let mut gdn_slot = 0u32;
            let mut qsa_slot = 0usize;
            for il in 0..meta.n_layers {
                let p = |suf: &str| format!("blk.{il}.{suf}");
                let is_recr = meta.recurrent_layers[il];
                let (hc_ad, _, _) = off_of(&p("hc_attn_down_inject.weight"))?;
                let (hc_au, _, _) = off_of(&p("hc_attn_up.weight"))?;
                let (hc_an, _, _) = off_of(&p("hc_attn_norm.weight"))?;
                let (hc_fd, _, _) = off_of(&p("hc_ffn_down_inject.weight"))?;
                let (hc_fu, _, _) = off_of(&p("hc_ffn_up.weight"))?;
                let (hc_fn, _, _) = off_of(&p("hc_ffn_norm.weight"))?;

                let (qkv_off, ba_off, cv_off, dt_off, a_off, sn_off, so_off, cur_gdn) = if is_recr {
                    let s = gdn_slot;
                    gdn_slot += 1;
                    (
                        off_of(&p("attn_qkv_gate.weight"))?.0,
                        off_of(&p("ssm_beta_alpha.weight"))?.0,
                        off_of(&p("ssm_conv1d.weight"))?.0,
                        off_of(&p("ssm_dt.bias"))?.0,
                        off_of(&p("ssm_a"))?.0,
                        off_of(&p("ssm_norm.weight"))?.0,
                        off_of(&p("ssm_out.weight"))?.0,
                        s,
                    )
                } else {
                    let qs = qsa_slot;
                    qsa_slot += 1;
                    qsa_layers.push(QsaLayerOffsets {
                        layer_idx: il,
                        qsa_slot: qs,
                        attn_q_off: off_of(&p("attn_q.weight"))?.0,
                        attn_k_off: off_of(&p("attn_k.weight"))?.0,
                        attn_v_off: off_of(&p("attn_v.weight"))?.0,
                        attn_out_off: off_of(&p("attn_output.weight"))?.0,
                        q_norm_off: off_of(&p("attn_q_norm.weight"))?.0,
                        k_norm_off: off_of(&p("attn_k_norm.weight"))?.0,
                        idx_q_off: off_of(&p("indexer.q_proj.weight"))?.0,
                        idx_k_off: off_of(&p("indexer.k_proj.weight"))?.0,
                        idx_q_norm_off: off_of(&p("indexer.q_norm.weight"))?.0,
                        idx_k_norm_off: off_of(&p("indexer.k_norm.weight"))?.0,
                    });
                    (0, 0, 0, 0, 0, 0, 0, 0)
                };

                let (ge_off, ge_dt, lge) = off_of(&p("ffn_gate_exps.weight"))?;
                let (ue_off, _, _) = off_of(&p("ffn_up_exps.weight"))?;
                let (de_off, de_dt, lde) = off_of(&p("ffn_down_exps.weight"))?;
                layer_descs.push(PersistentMoeLayerDesc {
                    is_recr: u32::from(is_recr),
                    gdn_slot: cur_gdn,
                    hc_attn_down_off: hc_ad,
                    hc_attn_up_off: hc_au,
                    hc_attn_norm_off: hc_an,
                    hc_ffn_down_off: hc_fd,
                    hc_ffn_up_off: hc_fu,
                    hc_ffn_norm_off: hc_fn,
                    attn_qkv_gate_off: qkv_off,
                    ssm_beta_alpha_off: ba_off,
                    ssm_conv1d_off: cv_off,
                    ssm_dt_off: dt_off,
                    ssm_a_off: a_off,
                    ssm_norm_off: sn_off,
                    ssm_out_off: so_off,
                    ffn_gate_inp_off: off_of(&p("ffn_gate_inp.weight"))?.0,
                    ffn_gate_inp_shexp_off: off_of(&p("ffn_gate_inp_shexp.weight"))?.0,
                    ffn_gate_shexp_off: off_of(&p("ffn_gate_shexp.weight"))?.0,
                    ffn_up_shexp_off: off_of(&p("ffn_up_shexp.weight"))?.0,
                    ffn_down_shexp_off: off_of(&p("ffn_down_shexp.weight"))?.0,
                    ffn_gate_exps_off: ge_off,
                    ffn_up_exps_off: ue_off,
                    ffn_down_exps_off: de_off,
                    moe_gate_exp_bytes: lge / (meta.n_expert as u64),
                    moe_down_exp_bytes: lde / (meta.n_expert as u64),
                    moe_gate_dtype: map_moe_dtype(ge_dt)?,
                    moe_down_dtype: map_moe_dtype(de_dt)?,
                    n_ff_exp: meta.n_ff_exp as u32,
                    _pad_moe: 0,
                });
            }

            let ple_offsets = if let Some(&il) = meta.ple_layers.first() {
                let p = |suf: &str| format!("blk.{il}.{suf}");
                Some(PleLayerOffsets {
                    layer_idx: il,
                    key_off: off_of(&p("ple_key.weight"))?.0,
                    value_off: off_of(&p("ple_value.weight"))?.0,
                    norm_key_off: off_of(&p("ple_norm_key.weight"))?.0,
                    norm_query_off: off_of(&p("ple_norm_query.weight"))?.0,
                    norm_conv_off: off_of(&p("ple_norm_conv.weight"))?.0,
                    conv1d_off: off_of(&p("ple_conv1d.weight"))?.0,
                })
            } else {
                None
            };

            let head = ModelHeadOffsets {
                token_embd_off: off_of("token_embd.weight")?.0,
                output_hc_norm_off: off_of("output_hc_norm.weight")?.0,
                output_hc_down_off: off_of("output_hc_down.weight")?.0,
                output_hc_up_off: off_of("output_hc_up.weight")?.0,
                output_weight_off: off_of("output.weight")?.0,
            };

            let mp = |suf: &str| format!("blk.40.{suf}");
            let (m_ge, _, m_lge) = off_of(&mp("ffn_gate_exps.weight"))?;
            let (m_de, _, m_lde) = off_of(&mp("ffn_down_exps.weight"))?;
            let mtp_offsets = MtpLayerOffsets {
                nextn_enorm_off: off_of(&mp("nextn.enorm.weight"))?.0,
                nextn_hnorm_off: off_of(&mp("nextn.hnorm.weight"))?.0,
                nextn_eh_proj_off: off_of(&mp("nextn.eh_proj.weight"))?.0,
                hc_attn_norm_off: off_of(&mp("hc_attn_norm.weight"))?.0,
                hc_attn_down_off: off_of(&mp("hc_attn_down_inject.weight"))?.0,
                hc_attn_up_off: off_of(&mp("hc_attn_up.weight"))?.0,
                attn_q_off: off_of(&mp("attn_q.weight"))?.0,
                attn_k_off: off_of(&mp("attn_k.weight"))?.0,
                attn_v_off: off_of(&mp("attn_v.weight"))?.0,
                attn_out_off: off_of(&mp("attn_output.weight"))?.0,
                q_norm_off: off_of(&mp("attn_q_norm.weight"))?.0,
                k_norm_off: off_of(&mp("attn_k_norm.weight"))?.0,
                idx_q_off: off_of(&mp("indexer.q_proj.weight"))?.0,
                idx_k_off: off_of(&mp("indexer.k_proj.weight"))?.0,
                idx_q_norm_off: off_of(&mp("indexer.q_norm.weight"))?.0,
                idx_k_norm_off: off_of(&mp("indexer.k_norm.weight"))?.0,
                hc_ffn_norm_off: off_of(&mp("hc_ffn_norm.weight"))?.0,
                hc_ffn_down_off: off_of(&mp("hc_ffn_down_inject.weight"))?.0,
                hc_ffn_up_off: off_of(&mp("hc_ffn_up.weight"))?.0,
                ffn_gate_inp_off: off_of(&mp("ffn_gate_inp.weight"))?.0,
                ffn_gate_inp_shexp_off: off_of(&mp("ffn_gate_inp_shexp.weight"))?.0,
                ffn_gate_shexp_off: off_of(&mp("ffn_gate_shexp.weight"))?.0,
                ffn_up_shexp_off: off_of(&mp("ffn_up_shexp.weight"))?.0,
                ffn_down_shexp_off: off_of(&mp("ffn_down_shexp.weight"))?.0,
                ffn_gate_exps_off: m_ge,
                ffn_up_exps_off: off_of(&mp("ffn_up_exps.weight"))?.0,
                ffn_down_exps_off: m_de,
                hc_head_norm_off: off_of(&mp("nextn.hc_head_norm.weight"))?.0,
                hc_head_down_off: off_of(&mp("nextn.hc_head_down.weight"))?.0,
                hc_head_up_off: off_of(&mp("nextn.hc_head_up.weight"))?.0,
                moe_gu_exp_bytes: m_lge / (meta.n_expert as u64),
                moe_dn_exp_bytes: m_lde / (meta.n_expert as u64),
            };

            let state = Qwen4MetalState::new(
                ctx.device(),
                &layer_descs,
                meta.n_gdn_layers(),
                meta.n_qsa_layers(),
                max_ctx,
                kv_mode,
                meta.n_vocab,
            );
            let mtp_state = MtpMetalState::new(ctx.device(), max_ctx, kv_mode, meta.n_vocab);
            // Release borrow of `s1` before moving it into `Self`.
            drop(zview);

            Ok(Self {
                ctx,
                state,
                mtp_state,
                weights_buf,
                layer_descs,
                qsa_layers,
                ple_offsets,
                head,
                mtp_offsets,
                ple_cache,
                meta,
                tokenizer,
                _s1: s1,
                token_history: Vec::new(),
                seq_pos: 0,
                max_ctx,
            })
        }

        /// Returns the maximum allocated context length.
        #[must_use]
        pub fn max_ctx(&self) -> usize {
            self.max_ctx
        }

        /// Returns the total KV + recurrent state memory in bytes.
        #[must_use]
        pub fn state_bytes(&self) -> u64 {
            self.state.state_bytes() + self.mtp_state.state_bytes()
        }

        /// Resets recurrent and KV cache states for a fresh sequence.
        pub fn reset(&mut self) {
            self.state.reset();
            self.mtp_state.reset();
            self.token_history.clear();
            self.seq_pos = 0;
        }

        fn gather_ple(&mut self, pos: usize) -> Result<Vec<f32>, MetalError> {
            let ids = qwen4_ple_ngram_hashes(
                &self.token_history,
                pos,
                self.meta.ple_eos_token_id,
                &self.meta.ple_layer_multipliers,
                &self.meta.ple_head_vocab_sizes,
                &self.meta.ple_head_offsets,
                self.meta.ple_heads_per_ngram,
            );
            let mut out = vec![0.0f32; self.meta.n_embd];
            for (h, &rid) in ids.iter().enumerate() {
                let raw = self.ple_cache.get_row(rid as usize)?;
                let dst = &mut out[h * self.meta.ple_head_dim..(h + 1) * self.meta.ple_head_dim];
                dequantize_iq4_nl_row(raw, dst)?;
            }
            Ok(out)
        }

        fn step_target(&mut self, tok: u32, compute_logits: bool) -> Result<Vec<f32>, MetalError> {
            if self.seq_pos >= self.max_ctx {
                return Err(MetalError::Runtime(format!(
                    "context limit reached ({}/{})",
                    self.seq_pos, self.max_ctx
                )));
            }
            let pos = self.seq_pos;
            self.token_history.push(tok as i32);
            let pe = self.gather_ple(pos)?;
            self.state.write_ple_emb(&pe);
            let cb = self.ctx.queue().new_command_buffer();
            let save_h = if compute_logits {
                Some((self.mtp_state.h_in.as_ref(), 0u64))
            } else {
                None
            };
            if pos > 4096 && compute_logits {
                let enc =
                    cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                self.state.encode_full_40l_forward_fast_ex(
                    &self.ctx,
                    enc,
                    &self.weights_buf,
                    &self.layer_descs,
                    &self.qsa_layers,
                    self.ple_offsets.as_ref(),
                    &self.head,
                    tok,
                    pos as u32,
                    [pos as i32; 4],
                    self.meta.rope_sections,
                    self.meta.rope_freq_base,
                    self.meta.indexer_top_k as u32,
                    self.meta.indexer_kpool as u32,
                    self.meta.n_expert as u32,
                    self.meta.n_expert_used as u32,
                    self.meta.rms_eps,
                    true,
                );
                enc.end_encoding();
            } else {
                let enc = cb.new_compute_command_encoder();
                self.state.encode_full_40l_forward_ex(
                    &self.ctx,
                    enc,
                    &self.weights_buf,
                    &self.layer_descs,
                    &self.qsa_layers,
                    self.ple_offsets.as_ref(),
                    &self.head,
                    tok,
                    pos as u32,
                    [pos as i32; 4],
                    self.meta.rope_sections,
                    self.meta.rope_freq_base,
                    self.meta.indexer_top_k as u32,
                    self.meta.indexer_kpool as u32,
                    self.meta.n_expert as u32,
                    self.meta.n_expert_used as u32,
                    self.meta.rms_eps,
                    640,
                    compute_logits,
                    save_h,
                );
                enc.end_encoding();
            }
            cb.commit();
            cb.wait_until_completed();
            self.seq_pos += 1;
            if compute_logits {
                Ok(self.state.read_logits(self.meta.n_vocab))
            } else {
                Ok(Vec::new())
            }
        }

        /// Prefills `tokens` from position 0, skipping `lm_head` on all non-final tokens.
        pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<PrefillStats, MetalError> {
            if tokens.is_empty() {
                return Err(MetalError::Runtime("empty prompt".into()));
            }
            if tokens.len() >= self.max_ctx {
                return Err(MetalError::Runtime(format!(
                    "prompt length {} exceeds max_ctx {}",
                    tokens.len(),
                    self.max_ctx
                )));
            }
            self.reset();
            let t0 = Instant::now();
            let mut logits = Vec::new();
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = i + 1 == tokens.len();
                logits = self.step_target(tok, is_last)?;
            }
            let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
            let prefill_tok_s = (tokens.len() as f64) / (prefill_ms / 1e3).max(1e-9);
            Ok(PrefillStats {
                logits,
                n_tokens: tokens.len(),
                prefill_ms,
                prefill_tok_s,
            })
        }

        /// Runs one target decode step at `self.seq_pos` and returns next-token logits.
        pub fn decode_token(&mut self, token: u32) -> Result<Vec<f32>, MetalError> {
            self.step_target(token, true)
        }

        /// Runs prefill + streaming decode with strict `presence_penalty == 0.0` enforcement.
        pub fn generate_with_callback(
            &mut self,
            prompt_tokens: &[u32],
            opts: &GenerateOptions,
            mut on_token: impl FnMut(u32, &str),
        ) -> Result<GenerateOutput, MetalError> {
            if opts.presence_penalty != 0.0 {
                return Err(MetalError::Runtime(format!(
                    "coding mode requires presence_penalty == 0.0, got {}",
                    opts.presence_penalty
                )));
            }
            let pf = self.prefill_tokens(prompt_tokens)?;
            let mut rng = opts.seed.unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42)
            });

            let mut generated = Vec::with_capacity(opts.max_tokens.min(4096));
            let mut raw_bytes = Vec::new();
            let mut emitted_len = 0usize;
            let mut logits = pf.logits;
            let mut finish_reason = "length".to_string();
            let mut decode_start: Option<Instant> = None;

            for step in 0..opts.max_tokens {
                if step > 0 && decode_start.is_none() {
                    decode_start = Some(Instant::now());
                }
                let next_tok = sample_token(&logits, opts, &mut rng);
                if self.tokenizer.is_eos(next_tok) {
                    finish_reason = "stop".to_string();
                    break;
                }
                generated.push(next_tok);
                raw_bytes.extend_from_slice(self.tokenizer.decode_token_bytes(next_tok));
                let full_str = String::from_utf8_lossy(&raw_bytes);
                if let Some(delta) = full_str.get(emitted_len..) {
                    if !delta.is_empty() && !delta.ends_with('\u{FFFD}') {
                        on_token(next_tok, delta);
                        emitted_len = full_str.len();
                    }
                }
                if self.seq_pos + 1 >= self.max_ctx || step + 1 >= opts.max_tokens {
                    break;
                }
                logits = self.decode_token(next_tok)?;
            }

            let decode_ms = decode_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
            let decode_toks = generated.len().saturating_sub(1);
            let decode_tok_s = if decode_ms > 0.0 {
                (decode_toks as f64) / (decode_ms / 1e3)
            } else {
                0.0
            };
            let text = self.tokenizer.decode(&generated, false);
            Ok(GenerateOutput {
                token_ids: generated.clone(),
                text,
                prompt_tokens: pf.n_tokens,
                completion_tokens: generated.len(),
                ttft_ms: pf.prefill_ms,
                prefill_tok_s: pf.prefill_tok_s,
                decode_ms,
                decode_tok_s,
                finish_reason,
                phys_footprint_gib: phys_footprint_gib(),
            })
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos::Qwen4NativeEngine;
