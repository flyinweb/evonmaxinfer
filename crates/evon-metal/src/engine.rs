//! Complete end-to-end pure Rust + Metal Qwen4-35B-A3B (`qwen4exp`) inference engine.

/// Generation controls for `Qwen4NativeEngine::generate_with_callback`.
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
    /// Number of speculative draft tokens proposed by `blk.40` MTP (`0..=5`).
    pub mtp_draft_k: usize,
    /// Dynamically adapts `mtp_draft_k` between `1` and `mtp_draft_k` via lossless AIMD streaks.
    pub adaptive_mtp: bool,
    /// Optional `<think>` reasoning token budget enabling 8-gram loop early-exit.
    pub reasoning_budget: Option<usize>,
    /// Optional deterministic RNG seed.
    pub seed: Option<u64>,
    /// Optional strict JSON / JSON Schema constraint enforced at token level (`draft_k = 0`).
    pub json_constraint: Option<evon_sampler::StructuredOutputSpec>,
    /// When `true`, bans `<tool_call>` / `</tool_call>` tokens (used for `tool_choice: "none"`).
    pub ban_tool_calls: bool,
    /// Optional Manus "Mask, Don't Remove" allowed tool names enforced during decode.
    /// `None` = unrestricted; `Some(vec![])` = ban all tool calls; `Some(names)` = mask to subset.
    pub allowed_tools: Option<Vec<String>>,
    /// Optional client stop sequences (stops generation once matched in decoded output).
    pub stop_sequences: Vec<String>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            max_tokens: 256,
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            mtp_draft_k: 2,
            adaptive_mtp: false,
            reasoning_budget: None,
            seed: None,
            json_constraint: None,
            ban_tool_calls: false,
            allowed_tools: None,
            stop_sequences: Vec::new(),
        }
    }
}

/// Hierarchical prefix anchor boundary checkpointed on `128`-token alignment.
#[derive(Debug, Clone)]
pub struct AnchorBoundary {
    /// Exact token offset of the boundary (rounded down to `& !127`).
    pub token_offset: usize,
    /// Target Oracle storage tier (`SGA_KEEP`, `SGA_DEFAULT`, or `PGA`).
    pub tier: evon_kv::SgaTier,
    /// Optional visibility scope (`None` = public shared SGA, `Some` = tenant/session private).
    pub scope: Option<String>,
    /// Friendly label (`"auto-tools"`, `"auto-sys"`, `"cache-bp-0"`, etc.).
    pub label: String,
    /// Optional dynamic pack ID.
    pub pack_id: Option<String>,
    /// Optional pack generation.
    pub generation: u64,
}

/// Statistics returned by `Qwen4NativeEngine::prefill_tokens`.
#[derive(Debug, Clone)]
pub struct PrefillStats {
    /// Next-token logits computed at the final prompt position.
    pub logits: Vec<f32>,
    /// Number of prompt tokens processed (total prompt length including reused prefix).
    pub n_tokens: usize,
    /// Number of leading prompt tokens reused from the live KV/GDN prefix cache.
    pub cached_prompt_tokens: usize,
    /// Wall-clock prefill latency in milliseconds.
    pub prefill_ms: f64,
    /// Prompt throughput in tokens per second.
    pub prefill_tok_s: f64,
    /// Cache tier that served the prefix hit (`"L1_SLOT"`, `"L2_HOT_RAM"`, `"SGA_KEEP"`, `"SGA_DEFAULT"`, `"PGA"`, or `"MISS"`).
    pub cache_hit_tier: String,
    /// Label of the matched checkpoint, if any.
    pub matched_checkpoint_label: Option<String>,
    /// First token index where live prompt diverged from nearest `SGA_KEEP`/`SGA_DEFAULT` candidate.
    pub diverged_at_token: Option<usize>,
    /// Closest visible `SGA_KEEP`/`SGA_DEFAULT` candidate ID/label.
    pub nearest_candidate_id: Option<String>,
}

/// Configuration for the bounded NVMe + optional RAM prefix checkpoint store.
#[derive(Debug, Clone)]
pub struct PrefixCacheConfig {
    /// Directory storing `EVONSNAP` v2 `.evonsnap` files (`None` disables disk persistence).
    pub snapshot_dir: Option<std::path::PathBuf>,
    /// Maximum SSD bytes occupied by indexed `.evonsnap` files (default `20 GiB`).
    pub max_ssd_bytes: u64,
    /// Optional hot RAM fallback budget in bytes (default `0` when `snapshot_dir` is set).
    pub hot_ram_budget_bytes: u64,
    /// Hard active-core ceiling in GiB enforced before admitting RAM checkpoints.
    pub max_active_core_gib: f64,
}

impl Default for PrefixCacheConfig {
    fn default() -> Self {
        Self {
            snapshot_dir: None,
            max_ssd_bytes: evon_kv::DEFAULT_NVME_CACHE_BYTES,
            hot_ram_budget_bytes: 0,
            max_active_core_gib: 12.0,
        }
    }
}

/// A starter or custom prompt prefix to pre-compile into a pinned `EVONSNAP` v2 cartridge.
#[derive(Debug, Clone)]
pub struct WarmupPrefixSpec {
    /// Stable human-readable cartridge ID (e.g., `"pi-agent-low"`, `"dsh-coding-low"`).
    pub name: String,
    /// Tokenized prompt prefix (aligned down to a multiple of `64` tokens).
    pub tokens: Vec<u32>,
    /// Optional `L0` `<tools>` base boundary token count (checkpointed separately for reuse across system edits).
    pub l0_tools_tokens: Option<usize>,
    /// Target Oracle storage tier (default `SgaTier::Keep`).
    pub tier: evon_kv::SgaTier,
    /// Optional tenant visibility scope (`None` = public shared SGA).
    pub scope: Option<String>,
    /// Optional owning dynamic pack ID.
    pub pack_id: Option<String>,
    /// Monotonic pack generation counter.
    pub generation: u64,
}

impl WarmupPrefixSpec {
    /// Convenience constructor for a public `SGA_KEEP` pinned cartridge with no separate `L0` split.
    #[must_use]
    pub fn simple(name: impl Into<String>, tokens: Vec<u32>) -> Self {
        Self {
            name: name.into(),
            tokens,
            l0_tools_tokens: None,
            tier: evon_kv::SgaTier::Keep,
            scope: None,
            pack_id: None,
            generation: 0,
        }
    }
}

/// Result summary for a single warmed cartridge.
#[derive(Debug, Clone)]
pub struct WarmupReport {
    /// Cartridge identifier.
    pub name: String,
    /// Exact cached token count (`0` if skipped as `< 64` tokens).
    pub cached_tokens: usize,
    /// Source: `"nvme_cached"`, `"promoted_from_recycle"`, `"compiled_to_nvme"`, `"preempted_partial"`, `"already_warm"`, or `"skipped_short"`.
    pub source: &'static str,
    /// Wall-clock duration spent preparing/indexing this cartridge (ms).
    pub elapsed_ms: f64,
    /// Persisted `.evonsnap` size on disk in bytes (`0` if not persisted).
    pub file_bytes: u64,
}

/// Live hardware, KV, recurrent, and prefix memory measurements (`Issue #41`).
#[derive(Debug, Clone, Default)]
pub struct LiveEngineDiagnostics {
    /// Live `MTLDevice::currentAllocatedSize()` in bytes.
    pub metal_allocated_bytes: u64,
    /// `MTLDevice::recommendedMaxWorkingSetSize()` in bytes.
    pub metal_recommended_max_working_set_bytes: u64,
    /// `MTLDevice::maxBufferLength()` in bytes.
    pub metal_max_buffer_length_bytes: u64,
    /// Whether device uses Apple unified memory.
    pub has_unified_memory: bool,
    /// Sum of engine-allocated `MTLBuffer`s (KV + recurrent + scratch + paged/prefix).
    pub metal_engine_buffers_bytes: u64,
    /// Zero-copy mmap Shard 1 weight bytes.
    pub mapped_weights_bytes: u64,
    /// Total allocated KV + recurrent GPU buffers (slots + paged pool + MTP).
    pub kv_allocated_bytes: u64,
    /// Allocated QSA + MTP KV + pooled indexer bytes (excluding recurrent state).
    pub qsa_mtp_kv_allocated_bytes: u64,
    /// Allocated recurrent state bytes (SSM + conv + PLE conv + idx ring).
    pub recurrent_allocated_bytes: u64,
    /// Live valid KV + active recurrent bytes (`0` when idle/reset).
    pub kv_valid_bytes: u64,
    /// Live valid tokens resident across active slots.
    pub kv_valid_tokens: usize,
    /// Number of slots holding live sequence history (`> 0` tokens).
    pub resident_slots: usize,
    /// Maximum slots allocated by this engine.
    pub max_slots: usize,
    /// Hot in-RAM prefix pool bytes currently occupied (`0` in single-slot disk-backed mode).
    pub prefix_hot_used_bytes: u64,
    /// Hot in-RAM prefix pool capacity (`0` in single-slot disk-backed mode).
    pub prefix_hot_budget_bytes: u64,
    /// Bounded Engram/PLE flat-slab LRU capacity (`64 MiB`).
    pub ple_lru_slab_bytes: u64,
    /// Disk-backed `EVONSNAP` v2 bytes currently indexed.
    pub prefix_disk_used_bytes: u64,
    /// Configured SSD ceiling in bytes.
    pub prefix_disk_budget_bytes: u64,
    /// Indexed `.evonsnap` v2 file count.
    pub nvme_entries: usize,
    /// Pinned startup cartridge count.
    pub pinned_cartridges: usize,
    /// Whether engine runs in multi-slot paged KV mode.
    pub paged_kv_mode: bool,
    /// Oracle 4-zone SGA/PGA entry and byte breakdown.
    pub sga_tiers: evon_kv::SgaTierStats,
}

/// Lightweight telemetry snapshot of the prefix checkpoint store.
#[derive(Debug, Clone, Default)]
pub struct PrefixCacheStats {
    /// Whether an NVMe checkpoint store is active.
    pub nvme_enabled: bool,
    /// Number of indexed `.evonsnap` files on SSD.
    pub nvme_entries: usize,
    /// Number of pinned startup cartridges.
    pub pinned_cartridges: usize,
    /// Total SSD bytes occupied by indexed `.evonsnap` files.
    pub nvme_bytes: u64,
    /// Configured SSD byte ceiling.
    pub max_ssd_bytes: u64,
    /// Number of prefixes restored from NVMe/cache.
    pub cache_hits_total: u64,
    /// Total prompt tokens saved via restore or live reuse.
    pub cached_tokens_total: u64,
    /// Most recent checkpoint restore latency (ms).
    pub last_restore_ms: f64,
    /// Most recent checkpoint save latency (ms).
    pub last_save_ms: f64,
    /// Oracle 4-zone SGA/PGA stats.
    pub sga_tiers: evon_kv::SgaTierStats,
}

/// Complete generation output and timing telemetry from `Qwen4NativeEngine`.
#[derive(Debug, Clone)]
pub struct GenerateOutput {
    /// Generated token IDs (excluding prompt).
    pub token_ids: Vec<u32>,
    /// Decoded UTF-8 assistant text (with special EOS tokens stripped).
    pub text: String,
    /// Number of prompt tokens.
    pub prompt_tokens: usize,
    /// Number of leading prompt tokens reused from the live KV/GDN prefix cache.
    pub cached_prompt_tokens: usize,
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
    /// Number of draft tokens proposed by `blk.40` MTP during decode.
    pub mtp_drafted: usize,
    /// Number of draft tokens accepted by the target model during decode.
    pub mtp_accepted: usize,
    /// OpenAI finish reason (`"stop"` or `"length"`).
    pub finish_reason: String,
    /// Early-exit reason emitted by `ReasoningBudgetSampler`, if triggered.
    pub reasoning_stop_reason: Option<String>,
    /// Process physical memory footprint in GiB after generation.
    pub phys_footprint_gib: f64,
    /// Active decode mode (`"target_only"` or `"target_plus_mtp"`).
    pub decode_mode: String,
    /// Bounded ordered per-token provenance (`"target"`, `"draft"`, or `"forced"`, up to 256 entries).
    pub token_sources: Vec<String>,
    /// Whether `token_sources` was truncated because `completion_tokens > 256`.
    pub token_sources_truncated: bool,
    /// Cache tier that served the prefix hit (`"L1_SLOT"`, `"L2_HOT_RAM"`, `"SGA_KEEP"`, `"SGA_DEFAULT"`, `"PGA"`, or `"MISS"`).
    pub cache_hit_tier: String,
    /// Label of matched checkpoint, if any.
    pub matched_checkpoint_label: Option<String>,
    /// Exact token index where prompt diverged from nearest `SGA_KEEP`/`SGA_DEFAULT` entry.
    pub diverged_at_token: Option<usize>,
    /// Closest visible `SGA_KEEP`/`SGA_DEFAULT` candidate ID/label.
    pub nearest_candidate_id: Option<String>,
}

/// Maximum number of ordered per-token provenance records stored per request.
pub const MAX_TOKEN_PROVENANCE_ENTRIES: usize = 256;

#[cfg(target_os = "macos")]
mod macos {
    use std::path::Path;
    use std::time::{Instant, SystemTime, UNIX_EPOCH};

    use evon_core::{dequantize_iq4_nl_row, DType, QsaKvMode};
    use evon_gguf::{
        qwen4_ple_ngram_hashes, EngramPleCache, GgufFile, Qwen4GgufMeta, Qwen4Tokenizer,
    };
    use evon_sampler::{
        AllowedToolsAutomaton, JsonConstraintAutomaton, ReasoningBudgetSampler, StopReason,
    };
    use metal::MTLDispatchType;

    use crate::{
        encode_full_40l_forward_multislot_paged, BatchLogitsMode, BatchSlotRun, BatchTokenEntry,
        EvonMetalContext, LiveEngineDiagnostics, MetalError, ModelHeadOffsets, MtpBatchScratch,
        MtpLayerOffsets, MtpMetalState, PagedKvGpuPool, PersistentMoeLayerDesc, PleLayerOffsets,
        QsaLayerOffsets, Qwen4BatchScratch, Qwen4MetalState, RecurrentPrefixCache, BATCH_MAX,
        MAX_LOGITS_SLOTS,
    };

    use super::{
        AnchorBoundary, GenerateOptions, GenerateOutput, PrefillStats, PrefixCacheConfig,
        PrefixCacheStats, WarmupPrefixSpec, WarmupReport,
    };

    fn ensure_cb_completed(cb: &metal::CommandBufferRef, stage: &str) -> Result<(), MetalError> {
        let status = cb.status();
        if status != metal::MTLCommandBufferStatus::Completed {
            return Err(MetalError::Runtime(format!(
                "Metal command buffer failed in {stage} (status={status:?})"
            )));
        }
        Ok(())
    }

    fn phys_footprint_gib() -> f64 {
        let mut usage: libc::rusage_info_v4 = unsafe { std::mem::zeroed() };
        let pid = unsafe { libc::getpid() };
        // SAFETY: `usage` is a valid zero-initialized `rusage_info_v4` matching `RUSAGE_INFO_V4`.
        let rc = unsafe {
            libc::proc_pid_rusage(
                pid,
                libc::RUSAGE_INFO_V4,
                (&mut usage as *mut libc::rusage_info_v4).cast(),
            )
        };
        if rc == 0 {
            (usage.ri_phys_footprint as f64) / (1024.0 * 1024.0 * 1024.0)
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

    /// Computes normalized truncated top-K / top-P probability distribution.
    fn top_k_top_p_probs(logits: &[f32], opts: &GenerateOptions) -> Vec<(u32, f32)> {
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
        if k == 0 {
            return vec![(0, 1.0)];
        }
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
            return vec![(probs[0].0, 1.0)];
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
        probs.truncate(kept);
        let inv_cum = 1.0 / cum.max(1e-9);
        for (_, p) in &mut probs {
            *p *= inv_cum;
        }
        probs
    }

    fn sample_from_probs(probs: &[(u32, f32)], rng: &mut u64) -> u32 {
        let u = xorshift64(rng);
        let mut acc = 0.0f32;
        for &(id, p) in probs {
            acc += p;
            if u <= acc {
                return id;
            }
        }
        probs.last().map(|&(id, _)| id).unwrap_or(0)
    }

    fn sample_token(logits: &[f32], opts: &GenerateOptions, rng: &mut u64) -> u32 {
        if opts.temperature <= 0.0 {
            return argmax(logits);
        }
        let probs = top_k_top_p_probs(logits, opts);
        sample_from_probs(&probs, rng)
    }

    fn lookup_prob(probs: &[(u32, f32)], tok: u32) -> f32 {
        probs
            .iter()
            .find(|&&(id, _)| id == tok)
            .map(|&(_, p)| p)
            .unwrap_or(0.0)
    }

    /// Samples from normalized residual `max(0, p - q)` for lossless speculative verification.
    fn sample_residual(p: &[(u32, f32)], q: &[(u32, f32)], rng: &mut u64) -> u32 {
        let mut res: Vec<(u32, f32)> = Vec::with_capacity(p.len());
        let mut sum = 0.0f32;
        for &(id, pv) in p {
            let diff = (pv - lookup_prob(q, id)).max(0.0);
            if diff > 0.0 {
                res.push((id, diff));
                sum += diff;
            }
        }
        if sum <= 0.0 {
            return sample_from_probs(p, rng);
        }
        for (_, v) in &mut res {
            *v /= sum;
        }
        sample_from_probs(&res, rng)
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
        /// Per-slot target 40L unified-memory execution states (`len() == max_slots`).
        pub slots: Vec<Qwen4MetalState>,
        /// Dedicated `blk.40` MTP draft layer state (single-stream slot `0`).
        pub mtp_state: MtpMetalState,
        /// Target 40L multi-token batch scratch + 2-slot rollback snapshots.
        pub batch: Qwen4BatchScratch,
        /// Batched `blk.40` MTP scratch + ring snapshot.
        pub mtp_batch: MtpBatchScratch,
        /// Shared physical GPU KV pool (active when `max_slots > 1`).
        paged_kv: Option<PagedKvGpuPool>,
        /// Per-slot logical-to-physical page tables mirroring GPU `slot.page_table`.
        slot_page_tables: Vec<Vec<u32>>,
        /// Single-entry hot recurrent prefix snapshot for zero-copy cross-session reuse.
        prefix_cache: Option<RecurrentPrefixCache>,
        weights_buf: crate::ShardWeights,
        layer_descs: Vec<PersistentMoeLayerDesc>,
        qsa_layers: Vec<QsaLayerOffsets>,
        ple_offsets: Option<PleLayerOffsets>,
        head: ModelHeadOffsets,
        mtp_offsets: MtpLayerOffsets,
        ple_cache: EngramPleCache,
        /// GGUF model metadata.
        pub meta: Qwen4GgufMeta,
        /// Exact `qwen4` BPE tokenizer loaded from shard 1.
        pub tokenizer: Qwen4Tokenizer,
        /// Shard 1 backing mmap (kept alive strictly after `weights_buf` drops).
        _s1: GgufFile,
        /// Per-slot active sequence token histories (used for Engram PLE n-gram hashing).
        slot_histories: Vec<Vec<i32>>,
        /// Next target sequence position index (single-stream slot `0`).
        seq_pos: usize,
        /// Next `blk.40` MTP sequence position index (`target_pos - 1` when synced).
        mtp_pos: usize,
        /// Pending accepted tokens not yet fed into `blk.40` MTP KV cache.
        mtp_sync_toks: Vec<u32>,
        /// Corresponding target `h_out` vectors (`8192` floats each) for `mtp_sync_toks`.
        mtp_sync_h: Vec<f32>,
        /// `true` iff `batch.h_out_ring[BATCH_MAX]` holds exact `h_target[seq_pos - 1]` and
        /// live target/MTP state matches `slot_histories[0][..seq_pos]`.
        live_h_prev_valid: bool,
        /// Maximum context length allocated per slot.
        max_ctx: usize,
        /// Contiguous low-ID BPE prefix for lossless greedy FR-Spec MTP draft head (`0` disables).
        frspec_base: u32,
        /// Bitset tracking unique token IDs already inserted into `mtp_batch.extra_ids`.
        frspec_seen: Box<[u64; 3880]>,
        /// Active entry count inside `mtp_batch.extra_ids` (`<= FRSPEC_EXTRA_CAP`).
        frspec_extra_len: usize,
        /// Deterministic model/tokenizer compatibility fingerprint for `EVONSNAP` v2.
        model_fingerprint: [u8; 32],
        /// Optional bounded NVMe SSD checkpoint index (`20 GiB` default, `< 4 MiB` RAM).
        nvme_index: Option<evon_kv::NvmeCheckpointIndex>,
        /// Lightweight shadow path tracker for Marconi branch-point discovery & divergence diags.
        hiradix: evon_kv::HiRadixTree,
        /// Optional bounded L2 Hot-RAM SGA payload pool (`0 B` on `< 24 GiB` hosts).
        hot_ram_cache: evon_kv::HotRamSgaCache,
        /// High-water mark of dirty token slots written in `slots[0]` since reset/restore.
        slot0_dirty_tokens: usize,
        /// High-water mark of dirty token slots written in `mtp_state` since reset/restore.
        mtp_dirty_tokens: usize,
        /// Tenant scope that produced the currently live `slots[0]` history.
        last_live_scope: Option<String>,
        /// Cumulative prefix cache telemetry counters.
        prefix_stats: PrefixCacheStats,
        /// Cumulative bytes of the shard1 file mapped read-only (for active-core check).
        shard1_bytes: u64,
    }

    type DraftList = Vec<(u32, Option<Vec<(u32, f32)>>)>;

    impl Qwen4NativeEngine {
        /// Samples one token from `logits` using the exact engine sampling rules.
        #[must_use]
        pub fn sample_logits(logits: &[f32], opts: &GenerateOptions, rng: &mut u64) -> u32 {
            sample_token(logits, opts, rng)
        }

        /// Returns the current process physical memory footprint in GiB (`ri_phys_footprint`).
        #[must_use]
        pub fn phys_footprint_gib() -> f64 {
            phys_footprint_gib()
        }

        /// Loads both GGUF shards read-only and initializes a single-slot Metal execution state.
        pub fn load(
            model_dir: impl AsRef<Path>,
            max_ctx: usize,
            kv_mode: QsaKvMode,
        ) -> Result<Self, MetalError> {
            Self::load_concurrent(model_dir, max_ctx, kv_mode, 1)
        }

        /// Loads both GGUF shards read-only and initializes `max_slots` independent execution
        /// states sized to stay within the 12.0 GiB Apple Silicon active-core ceiling.
        pub fn load_concurrent(
            model_dir: impl AsRef<Path>,
            max_ctx: usize,
            kv_mode: QsaKvMode,
            max_slots: usize,
        ) -> Result<Self, MetalError> {
            let max_slots = max_slots.clamp(1, MAX_LOGITS_SLOTS);
            let dir = model_dir.as_ref();
            let s1 = GgufFile::open(dir.join("evon-00001-of-00002.gguf"))?;
            let s2 = GgufFile::open(dir.join("evon-00002-of-00002.gguf"))?;
            let meta = Qwen4GgufMeta::from_gguf(&s1)?;
            let tokenizer = Qwen4Tokenizer::from_gguf(&s1)?;
            let shard1_gib = (s1.as_bytes().len() as f64) / (1024.0 * 1024.0 * 1024.0);
            let ctx = EvonMetalContext::new()?;
            let (slot_ctx, paged_pool_opt) = if max_slots > 1 {
                let kv_budget_gib = match ctx.chip_profile() {
                    crate::ChipProfile::M2Max38c => 11.6,
                    crate::ChipProfile::M1Pro14c => 10.30,
                };
                let mut pool = evon_kv::PagedKvPool::for_memory_budget(
                    kv_budget_gib,
                    shard1_gib,
                    0.345,
                    max_slots,
                );
                if matches!(kv_mode, QsaKvMode::F16) {
                    let bytes_per_tok_f16 = meta.n_qsa_layers() * (4 * 512 + 64);
                    let scaled = (pool.total_pages() * evon_kv::QSA_MTP_KV_BYTES_PER_TOKEN)
                        / bytes_per_tok_f16.max(1);
                    pool = evon_kv::PagedKvPool::with_capacity_pages(scaled.max(16), max_slots);
                }
                let cap_ctx = max_ctx.min(pool.capacity_tokens() & !63);
                (cap_ctx.max(256), Some(pool))
            } else {
                (max_ctx, None)
            };
            let zview = ctx.map_zero_copy(s1.as_bytes())?;
            let weights_buf = zview.into_shard_weights();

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
                weights_buf.validate_range(off, len)?;
                Ok((off, info.dtype, len as u64))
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

            let (slots, paged_kv, prefix_cache): (
                Vec<Qwen4MetalState>,
                Option<PagedKvGpuPool>,
                Option<RecurrentPrefixCache>,
            ) = if let Some(pool) = paged_pool_opt {
                let ss = (0..max_slots)
                    .map(|_| {
                        Qwen4MetalState::new_paged_slot(
                            ctx.device(),
                            &layer_descs,
                            meta.n_gdn_layers(),
                            meta.n_qsa_layers(),
                            slot_ctx,
                            kv_mode,
                            meta.n_vocab,
                        )
                    })
                    .collect();
                let gp = PagedKvGpuPool::new(ctx.device(), pool, meta.n_qsa_layers(), kv_mode);
                let pc = RecurrentPrefixCache::new(
                    ctx.device(),
                    meta.n_gdn_layers(),
                    meta.n_qsa_layers(),
                );
                (ss, Some(gp), Some(pc))
            } else {
                let ss = (0..max_slots)
                    .map(|_| {
                        Qwen4MetalState::new(
                            ctx.device(),
                            &layer_descs,
                            meta.n_gdn_layers(),
                            meta.n_qsa_layers(),
                            slot_ctx,
                            kv_mode,
                            meta.n_vocab,
                        )
                    })
                    .collect();
                (ss, None, None)
            };
            let mtp_ctx =
                if max_slots > 1 && matches!(ctx.chip_profile(), crate::ChipProfile::M1Pro14c) {
                    slot_ctx.min(256)
                } else {
                    slot_ctx
                };
            let mtp_state = MtpMetalState::new(ctx.device(), mtp_ctx, kv_mode, meta.n_vocab);
            let prefill_batch_cap = if max_slots == 1 {
                let chip_default = match ctx.chip_profile() {
                    // v0.1.36 Stage-3b: compact phase_arena (18,560 f32/tok) + half moe_dn_part
                    // (-56 MiB total) unlocked zero-swap B=1024 on M1 Pro 16 GiB (MoE 52.56 -> 41.06 s).
                    crate::ChipProfile::M1Pro14c => crate::PREFILL_BATCH_MAX,
                    _ => crate::PREFILL_BATCH_MAX,
                };
                std::env::var("EVON_PREFILL_BATCH_CAP")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .map(|v| (v.clamp(BATCH_MAX, crate::PREFILL_BATCH_MAX) / BATCH_MAX) * BATCH_MAX)
                    .unwrap_or(chip_default)
            } else {
                BATCH_MAX
            };
            let batch = Qwen4BatchScratch::new(
                ctx.device(),
                meta.n_gdn_layers(),
                meta.n_qsa_layers(),
                slot_ctx,
                meta.n_vocab,
                prefill_batch_cap,
            );
            let mtp_batch = MtpBatchScratch::new(ctx.device(), mtp_ctx, prefill_batch_cap);

            let shard1_bytes = s1.as_bytes().len() as u64;
            let model_fingerprint = evon_kv::compute_model_fingerprint(&[
                shard1_bytes,
                meta.n_layers as u64,
                meta.n_embd as u64,
                meta.n_vocab as u64,
                meta.n_expert as u64,
                meta.n_ff_exp as u64,
                tokenizer.vocab_size() as u64,
                tokenizer.eos_token_id() as u64,
            ]);

            Ok(Self {
                ctx,
                slots,
                mtp_state,
                batch,
                mtp_batch,
                paged_kv,
                slot_page_tables: (0..max_slots).map(|_| Vec::new()).collect(),
                prefix_cache,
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
                slot_histories: (0..max_slots).map(|_| Vec::new()).collect(),
                seq_pos: 0,
                mtp_pos: 0,
                mtp_sync_toks: Vec::new(),
                mtp_sync_h: Vec::new(),
                live_h_prev_valid: false,
                max_ctx: slot_ctx,
                frspec_base: std::env::var("EVON_FRSPEC_BASE")
                    .ok()
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(crate::batch::FRSPEC_DEFAULT_BASE),
                frspec_seen: Box::new([0u64; 3880]),
                frspec_extra_len: 0,
                model_fingerprint,
                nvme_index: None,
                hiradix: evon_kv::HiRadixTree::new(),
                hot_ram_cache: evon_kv::HotRamSgaCache::new(0),
                slot0_dirty_tokens: 0,
                mtp_dirty_tokens: 0,
                last_live_scope: None,
                prefix_stats: PrefixCacheStats::default(),
                shard1_bytes,
            })
        }

        fn reset_frspec_shortlist(&mut self, prompt_tokens: &[u32]) {
            if self.frspec_base == 0 || self.frspec_base as usize >= self.meta.n_vocab {
                self.frspec_extra_len = 0;
                return;
            }
            self.frspec_seen.fill(0);
            self.frspec_extra_len = 0;
            let ctrls = self.tokenizer.control_token_ids();
            for t in ctrls {
                self.record_frspec_token(t);
            }
            for &t in prompt_tokens {
                self.record_frspec_token(t);
            }
        }

        #[inline]
        fn record_frspec_token(&mut self, tok: u32) {
            if self.frspec_base == 0
                || tok < self.frspec_base
                || tok as usize >= self.meta.n_vocab
                || self.frspec_extra_len >= crate::batch::FRSPEC_EXTRA_CAP
            {
                return;
            }
            let wi = (tok >> 6) as usize;
            let bit = 1u64 << (tok & 63);
            if wi < self.frspec_seen.len() && (self.frspec_seen[wi] & bit) == 0 {
                self.frspec_seen[wi] |= bit;
                unsafe {
                    *self
                        .mtp_batch
                        .extra_ids
                        .contents()
                        .cast::<u32>()
                        .add(self.frspec_extra_len) = tok;
                }
                self.frspec_extra_len += 1;
            }
        }

        /// Returns the maximum allocated context length per slot.
        #[must_use]
        pub fn max_ctx(&self) -> usize {
            self.max_ctx
        }

        /// Returns the number of allocated concurrent sequence slots.
        #[must_use]
        pub fn max_slots(&self) -> usize {
            self.slots.len()
        }

        /// Returns live Metal, KV, recurrent, and prefix memory measurements (`< 2 µs`, Issue `#41`).
        #[must_use]
        pub fn live_diagnostics(&self) -> LiveEngineDiagnostics {
            let (
                metal_allocated_bytes,
                metal_recommended_max_working_set_bytes,
                metal_max_buffer_length_bytes,
                has_unified_memory,
            ) = self.ctx.metal_memory_info();
            let recurrent_per_slot = |s: &Qwen4MetalState| -> u64 {
                s.ssm_state.length()
                    + s.conv_a.length()
                    + s.conv_b.length()
                    + s.ple_conv_state.length()
                    + s.idx_k_ring.length()
                    + s.page_table.length()
            };
            let recurrent_allocated_bytes: u64 =
                self.slots.iter().map(recurrent_per_slot).sum::<u64>()
                    + self.mtp_state.idx_k_ring.length();
            let qsa_mtp_kv_allocated_bytes = if let Some(ref gp) = self.paged_kv {
                gp.gpu_bytes()
                    + self.mtp_state.kv_k.length()
                    + self.mtp_state.kv_v.length()
                    + self.mtp_state.idx_k_pooled.length()
            } else {
                self.slots
                    .iter()
                    .map(|s| s.kv_k.length() + s.kv_v.length() + s.idx_k_pooled.length())
                    .sum::<u64>()
                    + self.mtp_state.kv_k.length()
                    + self.mtp_state.kv_v.length()
                    + self.mtp_state.idx_k_pooled.length()
            };
            let kv_allocated_bytes = qsa_mtp_kv_allocated_bytes + recurrent_allocated_bytes;
            let metal_engine_buffers_bytes = self.state_bytes();

            let (
                kv_valid_bytes,
                kv_valid_tokens,
                resident_slots,
                prefix_hot_used_bytes,
                prefix_hot_budget_bytes,
            ) = if let Some(ref gp) = self.paged_kv {
                let res_slots = self.slot_histories.iter().filter(|h| !h.is_empty()).count();
                let valid_toks: usize = self.slot_histories.iter().map(Vec::len).sum();
                let active_kv_bytes = (gp.pool.active_pages()
                    * evon_kv::PAGE_TOKENS
                    * self.meta.n_qsa_layers()
                    * 640) as u64;
                let rec_active = (res_slots as u64) * evon_kv::RECURRENT_SLOT_BYTES;
                let hot_used = (gp.pool.cached_prefix_pages()
                    * evon_kv::PAGE_TOKENS
                    * self.meta.n_qsa_layers()
                    * 640) as u64;
                (
                    active_kv_bytes + rec_active,
                    valid_toks,
                    res_slots,
                    hot_used,
                    gp.gpu_bytes(),
                )
            } else {
                let valid = usize::from(self.seq_pos > 0);
                let kv_v = if self.seq_pos > 0 {
                    let qsa_b = (self.seq_pos * self.meta.n_qsa_layers() * 640) as u64;
                    let mtp_b = (self.mtp_pos * 640) as u64;
                    qsa_b + mtp_b + evon_kv::CHECKPOINT_FIXED_STATE_BYTES
                } else {
                    0
                };
                (kv_v, self.seq_pos, valid, 0, 0)
            };

            let pst = self.prefix_cache_stats();
            LiveEngineDiagnostics {
                metal_allocated_bytes,
                metal_recommended_max_working_set_bytes,
                metal_max_buffer_length_bytes,
                has_unified_memory,
                metal_engine_buffers_bytes,
                mapped_weights_bytes: self.shard1_bytes,
                kv_allocated_bytes,
                qsa_mtp_kv_allocated_bytes,
                recurrent_allocated_bytes,
                kv_valid_bytes,
                kv_valid_tokens,
                resident_slots,
                max_slots: self.slots.len(),
                prefix_hot_used_bytes: if self.paged_kv.is_some() {
                    prefix_hot_used_bytes
                } else {
                    self.hot_ram_cache.used_bytes()
                },
                prefix_hot_budget_bytes: if self.paged_kv.is_some() {
                    prefix_hot_budget_bytes
                } else {
                    self.hot_ram_cache.budget_bytes()
                },
                ple_lru_slab_bytes: 64 * 1024 * 1024,
                prefix_disk_used_bytes: pst.nvme_bytes,
                prefix_disk_budget_bytes: pst.max_ssd_bytes,
                nvme_entries: pst.nvme_entries,
                pinned_cartridges: pst.pinned_cartridges,
                paged_kv_mode: self.paged_kv.is_some(),
                sga_tiers: pst.sga_tiers,
            }
        }

        /// Returns the total KV + recurrent + batch scratch + snapshot memory in bytes.
        #[must_use]
        pub fn state_bytes(&self) -> u64 {
            let slots_bytes: u64 = self.slots.iter().map(Qwen4MetalState::state_bytes).sum();
            let pool_bytes = self.paged_kv.as_ref().map_or(0, PagedKvGpuPool::gpu_bytes);
            let prefix_bytes = self
                .prefix_cache
                .as_ref()
                .map_or(0, RecurrentPrefixCache::gpu_bytes);
            slots_bytes
                + pool_bytes
                + prefix_bytes
                + self.mtp_state.state_bytes()
                + self.batch.total_bytes()
                + self.mtp_batch.total_bytes()
        }

        /// Returns the shared physical GPU KV pool when running in paged multi-slot mode.
        #[must_use]
        pub fn paged_kv_pool(&self) -> Option<&PagedKvGpuPool> {
            self.paged_kv.as_ref()
        }

        /// Returns the active logical-to-physical page table for `slot_id`.
        #[must_use]
        pub fn slot_page_table(&self, slot_id: usize) -> &[u32] {
            &self.slot_page_tables[slot_id]
        }

        fn ensure_slot_writable_pages(
            &mut self,
            slot_id: usize,
            start_pos: usize,
            end_pos: usize,
        ) -> Result<(), MetalError> {
            if self.paged_kv.is_none() || end_pos <= start_pos {
                return Ok(());
            }
            let first_lp = start_pos / evon_kv::PAGE_TOKENS;
            let last_lp = (end_pos - 1) / evon_kv::PAGE_TOKENS;
            while self.slot_page_tables[slot_id].len() <= last_lp {
                let lp = self.slot_page_tables[slot_id].len();
                let pid = self
                    .paged_kv
                    .as_mut()
                    .unwrap()
                    .pool
                    .alloc_page()
                    .ok_or_else(|| MetalError::Runtime("paged KV pool exhausted".into()))?;
                self.slot_page_tables[slot_id].push(pid);
                self.slots[slot_id].write_page_table_entry(lp, pid);
            }
            for lp in first_lp..=last_lp {
                let pid = self.slot_page_tables[slot_id][lp];
                if self.paged_kv.as_ref().unwrap().pool.refcount(pid) > 1 {
                    let _ = self.cow_fork_slot_page(slot_id, lp)?;
                }
            }
            Ok(())
        }

        /// Performs copy-on-write fork for `logical_page` in `slot_id`.
        ///
        /// Returns `(physical_page_id, did_fork)`.
        pub fn cow_fork_slot_page(
            &mut self,
            slot_id: usize,
            logical_page: usize,
        ) -> Result<(u32, bool), MetalError> {
            let old_pid = *self.slot_page_tables[slot_id]
                .get(logical_page)
                .ok_or_else(|| {
                    MetalError::Runtime(format!(
                        "slot {slot_id} logical page {logical_page} out of range"
                    ))
                })?;
            let Some(gpu_pool) = self.paged_kv.as_mut() else {
                return Ok((old_pid, false));
            };
            let (new_pid, forked) = gpu_pool
                .pool
                .cow_fork_page(old_pid)
                .ok_or_else(|| MetalError::Runtime("paged KV pool exhausted during CoW".into()))?;
            if forked {
                let cb = self.ctx.queue().new_command_buffer();
                gpu_pool.encode_copy_page(cb, old_pid, new_pid);
                cb.commit();
                cb.wait_until_completed();
                self.slot_page_tables[slot_id][logical_page] = new_pid;
                self.slots[slot_id].write_page_table_entry(logical_page, new_pid);
            }
            Ok((new_pid, forked))
        }

        /// Seals all full 64-token pages currently in `slot_id` into the shared prefix cache and
        /// snapshots its recurrent state for zero-copy cross-session reuse.
        pub fn capture_prefix_snapshot(&mut self, slot_id: usize) -> Result<usize, MetalError> {
            let (Some(gpu_pool), Some(cache)) =
                (self.paged_kv.as_mut(), self.prefix_cache.as_mut())
            else {
                return Ok(0);
            };
            let hist_len = self.slot_histories[slot_id].len();
            if hist_len < evon_kv::PAGE_TOKENS || !hist_len.is_multiple_of(evon_kv::PAGE_TOKENS) {
                return Ok(0);
            }
            let n_pages = hist_len / evon_kv::PAGE_TOKENS;
            if self.slot_page_tables[slot_id].len() < n_pages {
                return Ok(0);
            }
            let toks: Vec<u32> = self.slot_histories[slot_id]
                .iter()
                .map(|&t| t as u32)
                .collect();
            let hashes = RecurrentPrefixCache::chained_page_hashes(&toks);
            for (lp, &h) in hashes.iter().enumerate() {
                let pid = self.slot_page_tables[slot_id][lp];
                if let Some(canon_pid) = gpu_pool.pool.seal_prefix_page(pid, h) {
                    if canon_pid != pid {
                        self.slot_page_tables[slot_id][lp] = canon_pid;
                        self.slots[slot_id].write_page_table_entry(lp, canon_pid);
                    }
                }
            }
            let slot = &self.slots[slot_id];
            let live_conv = if !slot.conv_flip {
                &slot.conv_a
            } else {
                &slot.conv_b
            };
            let cb = self.ctx.queue().new_command_buffer();
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(
                &slot.ssm_state,
                0,
                &cache.ssm_state,
                0,
                cache.ssm_state.length(),
            );
            blit.copy_from_buffer(
                live_conv,
                0,
                &cache.conv_state,
                0,
                cache.conv_state.length(),
            );
            blit.copy_from_buffer(
                &slot.ple_conv_state,
                0,
                &cache.ple_conv_state,
                0,
                cache.ple_conv_state.length(),
            );
            blit.copy_from_buffer(
                &slot.idx_k_ring,
                0,
                &cache.idx_k_ring,
                0,
                cache.idx_k_ring.length(),
            );
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            cache.tokens = toks;
            cache.page_hashes = hashes;
            Ok(n_pages)
        }

        /// Attempts to attach `slot_id` zero-copy to the cached shared prompt prefix.
        ///
        /// Returns the number of cached prefix tokens attached (`0` on miss or evicted page).
        pub fn attach_shared_prefix(
            &mut self,
            slot_id: usize,
            prompt_tokens: &[u32],
        ) -> Result<usize, MetalError> {
            let matches = self.prefix_cache.as_ref().is_some_and(|c| {
                !c.tokens.is_empty()
                    && prompt_tokens.len() > c.tokens.len()
                    && prompt_tokens[..c.tokens.len()] == c.tokens[..]
            });
            if !matches {
                return Ok(0);
            }
            let hashes = self.prefix_cache.as_ref().unwrap().page_hashes.clone();
            let mut attached = Vec::with_capacity(hashes.len());
            if let Some(gpu_pool) = self.paged_kv.as_mut() {
                for &h in &hashes {
                    if let Some(pid) = gpu_pool.pool.try_attach_prefix_page(h) {
                        attached.push(pid);
                    } else {
                        for pid in attached {
                            gpu_pool.pool.release_page(pid);
                        }
                        return Ok(0);
                    }
                }
            } else {
                return Ok(0);
            }

            // Release any prior slot pages/history now that all prefix pages are pinned.
            self.reset_slot(slot_id);
            for (lp, &pid) in attached.iter().enumerate() {
                self.slots[slot_id].write_page_table_entry(lp, pid);
            }
            self.slot_page_tables[slot_id] = attached;

            let cache = self.prefix_cache.as_ref().unwrap();
            let slot = &mut self.slots[slot_id];
            let cb = self.ctx.queue().new_command_buffer();
            let blit = cb.new_blit_command_encoder();
            blit.copy_from_buffer(
                &cache.ssm_state,
                0,
                &slot.ssm_state,
                0,
                cache.ssm_state.length(),
            );
            blit.copy_from_buffer(
                &cache.conv_state,
                0,
                &slot.conv_a,
                0,
                cache.conv_state.length(),
            );
            blit.copy_from_buffer(
                &cache.ple_conv_state,
                0,
                &slot.ple_conv_state,
                0,
                cache.ple_conv_state.length(),
            );
            blit.copy_from_buffer(
                &cache.idx_k_ring,
                0,
                &slot.idx_k_ring,
                0,
                cache.idx_k_ring.length(),
            );
            blit.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            slot.conv_flip = false;

            let cached_len = cache.tokens.len();
            self.slot_histories[slot_id] = cache.tokens.iter().map(|&t| t as i32).collect();
            if slot_id == 0 {
                self.seq_pos = cached_len;
            }
            Ok(cached_len)
        }

        /// Returns the `EVONSNAP` v2 KV mode tag matching `slots[0].kv_mode`.
        #[inline]
        fn kv_mode_tag(&self) -> u8 {
            match self.slots[0].kv_mode {
                QsaKvMode::F16 => evon_kv::KV_MODE_TAG_F16,
                QsaKvMode::HadamardQ4_0 => evon_kv::KV_MODE_TAG_HADAMARD_Q4_0,
            }
        }

        /// Returns the deterministic 32-byte model/tokenizer compatibility fingerprint.
        #[must_use]
        pub fn model_fingerprint(&self) -> [u8; 32] {
            self.model_fingerprint
        }

        /// Returns the shard1 byte size mapped read-only by this engine.
        #[must_use]
        pub fn shard1_bytes(&self) -> u64 {
            self.shard1_bytes
        }

        /// Returns the detected Metal GPU device name.
        #[must_use]
        pub fn device_name(&self) -> String {
            self.ctx.device_name()
        }

        /// Returns the active Apple Silicon wave-geometry profile.
        #[must_use]
        pub fn chip_profile(&self) -> crate::ChipProfile {
            self.ctx.chip_profile()
        }

        /// Configures the bounded NVMe SSD checkpoint store (`20 GiB` default, `< 4 MiB` RAM).
        pub fn configure_prefix_cache(&mut self, cfg: PrefixCacheConfig) -> Result<(), MetalError> {
            let tag = self.kv_mode_tag();
            self.hot_ram_cache = evon_kv::HotRamSgaCache::new(cfg.hot_ram_budget_bytes);
            if let Some(dir) = cfg.snapshot_dir {
                let idx = evon_kv::NvmeCheckpointIndex::open(
                    dir,
                    cfg.max_ssd_bytes,
                    &self.model_fingerprint,
                    tag,
                )
                .map_err(|e| MetalError::Runtime(format!("open nvme prefix cache: {e}")))?;
                let mut tiers = idx.tier_stats();
                tiers.hot_ram_used_bytes = self.hot_ram_cache.used_bytes();
                tiers.hot_ram_budget_bytes = self.hot_ram_cache.budget_bytes();
                self.prefix_stats.nvme_enabled = true;
                self.prefix_stats.nvme_entries = idx.len();
                self.prefix_stats.pinned_cartridges = idx.pinned_count();
                self.prefix_stats.nvme_bytes = idx.total_disk_bytes();
                self.prefix_stats.max_ssd_bytes = idx.max_disk_bytes();
                self.prefix_stats.sga_tiers = tiers;
                self.nvme_index = Some(idx);
            } else {
                self.nvme_index = None;
                self.prefix_stats.nvme_enabled = false;
                self.prefix_stats.nvme_entries = 0;
                self.prefix_stats.pinned_cartridges = 0;
                self.prefix_stats.nvme_bytes = 0;
                self.prefix_stats.max_ssd_bytes = 0;
                self.prefix_stats.sga_tiers = evon_kv::SgaTierStats::default();
            }
            Ok(())
        }

        /// Returns a snapshot of prefix cache stats.
        #[must_use]
        pub fn prefix_cache_stats(&self) -> PrefixCacheStats {
            let mut st = self.prefix_stats.clone();
            if let Some(ref idx) = self.nvme_index {
                let mut tiers = idx.tier_stats();
                tiers.hot_ram_used_bytes = self.hot_ram_cache.used_bytes();
                tiers.hot_ram_budget_bytes = self.hot_ram_cache.budget_bytes();
                st.nvme_enabled = true;
                st.nvme_entries = idx.len();
                st.pinned_cartridges = idx.pinned_count();
                st.nvme_bytes = idx.total_disk_bytes();
                st.max_ssd_bytes = idx.max_disk_bytes();
                st.sga_tiers = tiers;
            }
            st
        }

        /// Demotes older generations of `pack_id` from `SGA_KEEP -> SGA_RECYCLE`.
        pub fn demote_pack_to_recycle(&mut self, pack_id: &str, keep_generation: u64) -> usize {
            self.nvme_index.as_mut().map_or(0, |idx| {
                idx.demote_pack_to_recycle(pack_id, keep_generation)
            })
        }

        /// Removes or demotes entries owned by `pack_id`.
        pub fn remove_pack(&mut self, pack_id: &str, purge_disk: bool) -> usize {
            let n = self
                .nvme_index
                .as_mut()
                .map_or(0, |idx| idx.remove_pack(pack_id, purge_disk));
            if purge_disk {
                self.hot_ram_cache.clear();
            }
            n
        }

        /// Clears indexed prefix checkpoints (unpinned only when `include_pinned == false`).
        pub fn clear_prefix_checkpoints(&mut self, include_pinned: bool) {
            if let Some(ref mut idx) = self.nvme_index {
                idx.clear(include_pinned);
                self.prefix_stats.nvme_entries = idx.len();
                self.prefix_stats.pinned_cartridges = idx.pinned_count();
                self.prefix_stats.nvme_bytes = idx.total_disk_bytes();
            }
            if include_pinned {
                self.hot_ram_cache.clear();
            }
        }

        /// Streams `slots[0]` (+ optional `blk.40` MTP state & `h_prev`) directly into an
        /// `EVONSNAP` v2 file on NVMe SSD with zero large heap allocations (`0o600` on Unix).
        #[allow(clippy::too_many_arguments)]
        fn save_slot0_checkpoint_nvme_ex(
            &mut self,
            tokens: &[u32],
            sync_mtp: bool,
            scope: Option<&str>,
            label: &str,
            pinned: bool,
            is_anchor: bool,
            tier: evon_kv::SgaTier,
            pack_id: Option<&str>,
            generation: u64,
        ) -> Result<u64, MetalError> {
            if self.paged_kv.is_some() {
                return Ok(0);
            }
            let n_tok = tokens.len();
            if n_tok < evon_kv::PAGE_TOKENS || !n_tok.is_multiple_of(evon_kv::PAGE_TOKENS) {
                return Ok(0);
            }
            let has_mtp = sync_mtp && self.mtp_pos + 1 == n_tok && self.mtp_sync_toks.is_empty();
            let tag = self.kv_mode_tag();
            let expected_payload = evon_kv::expected_v2_payload_bytes(n_tok as u32, tag, has_mtp)
                .map_err(|e| MetalError::Runtime(e.to_string()))?;
            let needed = evon_kv::SNAPSHOT_V2_HEADER_BYTES + (n_tok as u64) * 4 + expected_payload;

            let (filename, path) = {
                let Some(ref mut idx) = self.nvme_index else {
                    return Ok(0);
                };
                idx.evict_for_bytes(needed);
                let fname = idx.filename_for(scope, label, tokens, is_anchor);
                let p = idx.path_for(&fname);
                (fname, p)
            };

            let t0 = Instant::now();
            let slot = &self.slots[0];
            let live_conv = if !slot.conv_flip {
                &slot.conv_a
            } else {
                &slot.conv_b
            };
            let elem = slot.kv_elem_bytes as usize;
            let s0_max_ctx = slot.max_ctx;
            let s0_kv_layer_bytes = 2 * s0_max_ctx * elem;
            let s0_head_stride = s0_max_ctx * elem;
            let s0_pool_layer_bytes = (s0_max_ctx / 4).max(1) * 256;
            let copy_kv_bytes = n_tok * elem;
            let copy_pool_bytes = (n_tok / 4) * 256;
            let n_qsa = slot.n_qsa;

            let mtp_n = n_tok - 1;
            let mtp_max_ctx = self.mtp_state.max_ctx;
            let mtp_head_stride = mtp_max_ctx * elem;
            let mtp_copy_kv_bytes = mtp_n * elem;
            let mtp_copy_pool_bytes = (mtp_n / 4) * 256;

            let ssm_ptr = slot.ssm_state.contents().cast::<u8>();
            let conv_ptr = live_conv.contents().cast::<u8>();
            let ple_ptr = slot.ple_conv_state.contents().cast::<u8>();
            let ring_ptr = slot.idx_k_ring.contents().cast::<u8>();
            let kv_k_ptr = slot.kv_k.contents().cast::<u8>();
            let kv_v_ptr = slot.kv_v.contents().cast::<u8>();
            let pool_ptr = slot.idx_k_pooled.contents().cast::<u8>();
            let h_prev_ptr = unsafe {
                self.batch
                    .h_out_ring
                    .contents()
                    .cast::<u8>()
                    .add(self.batch.batch_cap * 8192 * 4)
            };
            let mtp_ring_ptr = self.mtp_state.idx_k_ring.contents().cast::<u8>();
            let mtp_kv_k_ptr = self.mtp_state.kv_k.contents().cast::<u8>();
            let mtp_kv_v_ptr = self.mtp_state.kv_v.contents().cast::<u8>();
            let mtp_pool_ptr = self.mtp_state.idx_k_pooled.contents().cast::<u8>();

            let mut hot_buf: Option<Vec<u8>> = if tier == evon_kv::SgaTier::Keep
                && self.hot_ram_cache.budget_bytes() >= expected_payload
            {
                Some(Vec::with_capacity(expected_payload as usize))
            } else {
                None
            };

            let (_hdr, file_bytes) = evon_kv::write_v2_streaming_0600(
                &path,
                self.model_fingerprint,
                tag,
                has_mtp,
                pinned,
                tokens,
                expected_payload,
                |sink| {
                    let mut write_seg = |slice: &[u8]| -> Result<(), evon_kv::KvError> {
                        if let Some(ref mut hb) = hot_buf {
                            hb.extend_from_slice(slice);
                        }
                        sink.write_all(slice)
                    };
                    unsafe {
                        write_seg(std::slice::from_raw_parts(
                            ssm_ptr,
                            evon_kv::CHECKPOINT_SSM_BYTES as usize,
                        ))?;
                        write_seg(std::slice::from_raw_parts(
                            conv_ptr,
                            evon_kv::CHECKPOINT_CONV_BYTES as usize,
                        ))?;
                        write_seg(std::slice::from_raw_parts(
                            ple_ptr,
                            evon_kv::CHECKPOINT_PLE_CONV_BYTES as usize,
                        ))?;
                        write_seg(std::slice::from_raw_parts(
                            ring_ptr,
                            evon_kv::CHECKPOINT_QSA_RING_BYTES as usize,
                        ))?;
                        for qs in 0..n_qsa {
                            for kh in 0..2 {
                                let off = qs * s0_kv_layer_bytes + kh * s0_head_stride;
                                write_seg(std::slice::from_raw_parts(
                                    kv_k_ptr.add(off),
                                    copy_kv_bytes,
                                ))?;
                            }
                        }
                        for qs in 0..n_qsa {
                            for kh in 0..2 {
                                let off = qs * s0_kv_layer_bytes + kh * s0_head_stride;
                                write_seg(std::slice::from_raw_parts(
                                    kv_v_ptr.add(off),
                                    copy_kv_bytes,
                                ))?;
                            }
                        }
                        for qs in 0..n_qsa {
                            let off = qs * s0_pool_layer_bytes;
                            write_seg(std::slice::from_raw_parts(
                                pool_ptr.add(off),
                                copy_pool_bytes,
                            ))?;
                        }
                        if has_mtp {
                            write_seg(std::slice::from_raw_parts(
                                h_prev_ptr,
                                evon_kv::CHECKPOINT_MTP_H_PREV_BYTES as usize,
                            ))?;
                            write_seg(std::slice::from_raw_parts(
                                mtp_ring_ptr,
                                evon_kv::CHECKPOINT_MTP_RING_BYTES as usize,
                            ))?;
                            for kh in 0..2 {
                                let off = kh * mtp_head_stride;
                                write_seg(std::slice::from_raw_parts(
                                    mtp_kv_k_ptr.add(off),
                                    mtp_copy_kv_bytes,
                                ))?;
                            }
                            for kh in 0..2 {
                                let off = kh * mtp_head_stride;
                                write_seg(std::slice::from_raw_parts(
                                    mtp_kv_v_ptr.add(off),
                                    mtp_copy_kv_bytes,
                                ))?;
                            }
                            write_seg(std::slice::from_raw_parts(
                                mtp_pool_ptr,
                                mtp_copy_pool_bytes,
                            ))?;
                        }
                    }
                    Ok(())
                },
            )
            .map_err(|e| MetalError::Runtime(format!("save EVONSNAP v2: {e}")))?;

            if let Some(hb) = hot_buf {
                self.hot_ram_cache
                    .insert(filename.clone(), std::sync::Arc::new(hb));
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            self.prefix_stats.last_save_ms = elapsed_ms;
            if let Some(ref mut idx) = self.nvme_index {
                idx.register(
                    filename,
                    evon_kv::NvmeCheckpointEntry {
                        path,
                        scope: scope.map(evon_kv::canonical_scope_tag),
                        label: label.to_string(),
                        tokens: tokens.to_vec(),
                        has_mtp_kv: has_mtp,
                        pinned: pinned || tier == evon_kv::SgaTier::Keep,
                        is_anchor,
                        file_bytes,
                        last_access: 0,
                        created_ms: SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0),
                        tier,
                        pack_id: pack_id.map(str::to_string),
                        generation,
                        hit_count: 0,
                        saved_compute_ms: 0.0,
                    },
                );
                self.prefix_stats.nvme_entries = idx.len();
                self.prefix_stats.pinned_cartridges = idx.pinned_count();
                self.prefix_stats.nvme_bytes = idx.total_disk_bytes();
            }
            Ok(file_bytes)
        }

        /// Streams an `EVONSNAP` v2 file directly from NVMe into `slots[0]` (+ `blk.40` MTP state
        /// & `h_prev`), verifying CRC32 before committing and zeroing any stale dirty tails.
        fn restore_slot0_checkpoint_nvme_with_tier(
            &mut self,
            entry: &evon_kv::NvmeCheckpointEntry,
        ) -> Result<(usize, &'static str), MetalError> {
            let t0 = Instant::now();
            let tag = self.kv_mode_tag();
            let s0_max_ctx = self.slots[0].max_ctx;
            let mtp_max_ctx = self.mtp_state.max_ctx;
            let old_dirty_s0 = self
                .slot0_dirty_tokens
                .max(self.seq_pos.saturating_add(32))
                .min(s0_max_ctx);
            let old_dirty_mtp = self
                .mtp_dirty_tokens
                .max(self.mtp_pos.saturating_add(16))
                .min(mtp_max_ctx);

            let n_tok = entry.tokens.len();
            let has_mtp = entry.has_mtp_kv;
            let slot = &self.slots[0];
            let elem = slot.kv_elem_bytes as usize;
            let s0_kv_layer_bytes = 2 * s0_max_ctx * elem;
            let s0_head_stride = s0_max_ctx * elem;
            let s0_pool_layer_bytes = (s0_max_ctx / 4).max(1) * 256;
            let copy_kv_bytes = n_tok * elem;
            let copy_pool_bytes = (n_tok / 4) * 256;
            let n_qsa = slot.n_qsa;

            let mtp_n = n_tok - 1;
            let mtp_head_stride = mtp_max_ctx * elem;
            let mtp_copy_kv_bytes = mtp_n * elem;
            let mtp_copy_pool_bytes = (mtp_n / 4) * 256;

            let ssm_ptr = slot.ssm_state.contents().cast::<u8>();
            let conv_a_ptr = slot.conv_a.contents().cast::<u8>();
            let ple_ptr = slot.ple_conv_state.contents().cast::<u8>();
            let ring_ptr = slot.idx_k_ring.contents().cast::<u8>();
            let kv_k_ptr = slot.kv_k.contents().cast::<u8>();
            let kv_v_ptr = slot.kv_v.contents().cast::<u8>();
            let pool_ptr = slot.idx_k_pooled.contents().cast::<u8>();
            let h_prev_ptr = unsafe {
                self.batch
                    .h_out_ring
                    .contents()
                    .cast::<u8>()
                    .add(self.batch.batch_cap * 8192 * 4)
            };
            let mtp_ring_ptr = self.mtp_state.idx_k_ring.contents().cast::<u8>();
            let mtp_kv_k_ptr = self.mtp_state.kv_k.contents().cast::<u8>();
            let mtp_kv_v_ptr = self.mtp_state.kv_v.contents().cast::<u8>();
            let mtp_pool_ptr = self.mtp_state.idx_k_pooled.contents().cast::<u8>();

            let fname_key = entry
                .path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let hot_hit = self.hot_ram_cache.get(&fname_key);
            let mut tier_label = entry.tier.as_str();
            let (has_mtp_restored, tokens) = if let Some(buf) = hot_hit {
                // Fast L2 Hot-RAM memcpy path (`< 3 ms`, verified payload on insert).
                let mut cur = 0usize;
                let mut copy_seg = |dst: *mut u8, len: usize| {
                    unsafe {
                        std::ptr::copy_nonoverlapping(buf.as_ptr().add(cur), dst, len);
                    }
                    cur += len;
                };
                copy_seg(ssm_ptr, evon_kv::CHECKPOINT_SSM_BYTES as usize);
                copy_seg(conv_a_ptr, evon_kv::CHECKPOINT_CONV_BYTES as usize);
                copy_seg(ple_ptr, evon_kv::CHECKPOINT_PLE_CONV_BYTES as usize);
                copy_seg(ring_ptr, evon_kv::CHECKPOINT_QSA_RING_BYTES as usize);
                for qs in 0..n_qsa {
                    for kh in 0..2 {
                        let off = qs * s0_kv_layer_bytes + kh * s0_head_stride;
                        unsafe { copy_seg(kv_k_ptr.add(off), copy_kv_bytes) };
                    }
                }
                for qs in 0..n_qsa {
                    for kh in 0..2 {
                        let off = qs * s0_kv_layer_bytes + kh * s0_head_stride;
                        unsafe { copy_seg(kv_v_ptr.add(off), copy_kv_bytes) };
                    }
                }
                for qs in 0..n_qsa {
                    let off = qs * s0_pool_layer_bytes;
                    unsafe { copy_seg(pool_ptr.add(off), copy_pool_bytes) };
                }
                if has_mtp {
                    copy_seg(h_prev_ptr, evon_kv::CHECKPOINT_MTP_H_PREV_BYTES as usize);
                    copy_seg(mtp_ring_ptr, evon_kv::CHECKPOINT_MTP_RING_BYTES as usize);
                    for kh in 0..2 {
                        let off = kh * mtp_head_stride;
                        unsafe { copy_seg(mtp_kv_k_ptr.add(off), mtp_copy_kv_bytes) };
                    }
                    for kh in 0..2 {
                        let off = kh * mtp_head_stride;
                        unsafe { copy_seg(mtp_kv_v_ptr.add(off), mtp_copy_kv_bytes) };
                    }
                    copy_seg(mtp_pool_ptr, mtp_copy_pool_bytes);
                }
                tier_label = "L2_HOT_RAM";
                (has_mtp, entry.tokens.clone())
            } else {
                let res = evon_kv::read_v2_streaming_verified(
                    &entry.path,
                    &self.model_fingerprint,
                    tag,
                    |src, _len| {
                        unsafe {
                            src.read_exact(std::slice::from_raw_parts_mut(
                                ssm_ptr,
                                evon_kv::CHECKPOINT_SSM_BYTES as usize,
                            ))?;
                            src.read_exact(std::slice::from_raw_parts_mut(
                                conv_a_ptr,
                                evon_kv::CHECKPOINT_CONV_BYTES as usize,
                            ))?;
                            src.read_exact(std::slice::from_raw_parts_mut(
                                ple_ptr,
                                evon_kv::CHECKPOINT_PLE_CONV_BYTES as usize,
                            ))?;
                            src.read_exact(std::slice::from_raw_parts_mut(
                                ring_ptr,
                                evon_kv::CHECKPOINT_QSA_RING_BYTES as usize,
                            ))?;
                            for qs in 0..n_qsa {
                                for kh in 0..2 {
                                    let off = qs * s0_kv_layer_bytes + kh * s0_head_stride;
                                    src.read_exact(std::slice::from_raw_parts_mut(
                                        kv_k_ptr.add(off),
                                        copy_kv_bytes,
                                    ))?;
                                }
                            }
                            for qs in 0..n_qsa {
                                for kh in 0..2 {
                                    let off = qs * s0_kv_layer_bytes + kh * s0_head_stride;
                                    src.read_exact(std::slice::from_raw_parts_mut(
                                        kv_v_ptr.add(off),
                                        copy_kv_bytes,
                                    ))?;
                                }
                            }
                            for qs in 0..n_qsa {
                                let off = qs * s0_pool_layer_bytes;
                                src.read_exact(std::slice::from_raw_parts_mut(
                                    pool_ptr.add(off),
                                    copy_pool_bytes,
                                ))?;
                            }
                            if has_mtp {
                                src.read_exact(std::slice::from_raw_parts_mut(
                                    h_prev_ptr,
                                    evon_kv::CHECKPOINT_MTP_H_PREV_BYTES as usize,
                                ))?;
                                src.read_exact(std::slice::from_raw_parts_mut(
                                    mtp_ring_ptr,
                                    evon_kv::CHECKPOINT_MTP_RING_BYTES as usize,
                                ))?;
                                for kh in 0..2 {
                                    let off = kh * mtp_head_stride;
                                    src.read_exact(std::slice::from_raw_parts_mut(
                                        mtp_kv_k_ptr.add(off),
                                        mtp_copy_kv_bytes,
                                    ))?;
                                }
                                for kh in 0..2 {
                                    let off = kh * mtp_head_stride;
                                    src.read_exact(std::slice::from_raw_parts_mut(
                                        mtp_kv_v_ptr.add(off),
                                        mtp_copy_kv_bytes,
                                    ))?;
                                }
                                src.read_exact(std::slice::from_raw_parts_mut(
                                    mtp_pool_ptr,
                                    mtp_copy_pool_bytes,
                                ))?;
                            }
                        }
                        Ok(())
                    },
                );
                let (hdr, toks) = match res {
                    Ok(v) => v,
                    Err(e) => {
                        if let Some(ref mut idx) = self.nvme_index {
                            idx.remove_by_path(&entry.path);
                        }
                        self.reset_slot(0);
                        return Err(MetalError::Runtime(format!(
                            "corrupt EVONSNAP v2 dropped: {e}"
                        )));
                    }
                };
                (hdr.has_mtp_kv, toks)
            };

            // Zero any previously dirty tail beyond the restored range so zero stale bytes remain.
            unsafe {
                if old_dirty_s0 > n_tok {
                    let z_len = (old_dirty_s0.min(s0_max_ctx) - n_tok) * elem;
                    let zp_start = n_tok / 4;
                    let zp_end = old_dirty_s0.min(s0_max_ctx).div_ceil(4);
                    let zp_len = zp_end.saturating_sub(zp_start) * 256;
                    for qs in 0..n_qsa {
                        for kh in 0..2 {
                            let off = qs * s0_kv_layer_bytes + kh * s0_head_stride + n_tok * elem;
                            std::ptr::write_bytes(kv_k_ptr.add(off), 0, z_len);
                            std::ptr::write_bytes(kv_v_ptr.add(off), 0, z_len);
                        }
                        if zp_len > 0 {
                            let poff = qs * s0_pool_layer_bytes + zp_start * 256;
                            std::ptr::write_bytes(pool_ptr.add(poff), 0, zp_len);
                        }
                    }
                }
                if has_mtp_restored && old_dirty_mtp > mtp_n {
                    let z_len = (old_dirty_mtp.min(mtp_max_ctx) - mtp_n) * elem;
                    let zp_start = mtp_n / 4;
                    let zp_end = old_dirty_mtp.min(mtp_max_ctx).div_ceil(4);
                    let zp_len = zp_end.saturating_sub(zp_start) * 256;
                    for kh in 0..2 {
                        let off = kh * mtp_head_stride + mtp_n * elem;
                        std::ptr::write_bytes(mtp_kv_k_ptr.add(off), 0, z_len);
                        std::ptr::write_bytes(mtp_kv_v_ptr.add(off), 0, z_len);
                    }
                    if zp_len > 0 {
                        std::ptr::write_bytes(mtp_pool_ptr.add(zp_start * 256), 0, zp_len);
                    }
                } else if !has_mtp_restored {
                    self.mtp_state.reset();
                }
            }

            self.slots[0].conv_flip = false;
            self.slot0_dirty_tokens = n_tok;
            self.mtp_dirty_tokens = if has_mtp_restored { mtp_n } else { 0 };
            self.seq_pos = n_tok;
            self.mtp_pos = if has_mtp_restored { mtp_n } else { 0 };
            self.mtp_sync_toks.clear();
            self.mtp_sync_h.clear();
            self.live_h_prev_valid = false;
            self.slot_histories[0] = tokens.iter().map(|&t| t as i32).collect();

            self.prefix_stats.last_restore_ms = t0.elapsed().as_secs_f64() * 1e3;
            Ok((n_tok, tier_label))
        }

        fn restore_slot0_checkpoint_nvme(
            &mut self,
            entry: &evon_kv::NvmeCheckpointEntry,
        ) -> Result<usize, MetalError> {
            self.restore_slot0_checkpoint_nvme_with_tier(entry)
                .map(|(n, _)| n)
        }

        /// Streams `slot_id` + its `PagedKvGpuPool` pages into an `EVONSNAP` v2 file (`has_mtp=false`).
        /// Used for multi-slot startup cartridge warmup and scoped tenant persistence (`Issue #42`).
        fn save_paged_slot_checkpoint_nvme(
            &mut self,
            slot_id: usize,
            tokens: &[u32],
            scope: Option<&str>,
            label: &str,
            pinned: bool,
            is_anchor: bool,
        ) -> Result<u64, MetalError> {
            let Some(ref gpu_pool) = self.paged_kv else {
                return Ok(0);
            };
            let n_tok = tokens.len();
            if n_tok < evon_kv::PAGE_TOKENS || !n_tok.is_multiple_of(evon_kv::PAGE_TOKENS) {
                return Ok(0);
            }
            let n_pages = n_tok / evon_kv::PAGE_TOKENS;
            if self.slot_page_tables[slot_id].len() < n_pages {
                return Ok(0);
            }
            let tag = self.kv_mode_tag();
            let expected_payload = evon_kv::expected_v2_payload_bytes(n_tok as u32, tag, false)
                .map_err(|e| MetalError::Runtime(e.to_string()))?;
            let needed = evon_kv::SNAPSHOT_V2_HEADER_BYTES + (n_tok as u64) * 4 + expected_payload;
            let (filename, path) = {
                let Some(ref mut idx) = self.nvme_index else {
                    return Ok(0);
                };
                idx.evict_for_bytes(needed);
                let fname = idx.filename_for(scope, label, tokens, is_anchor);
                let p = idx.path_for(&fname);
                (fname, p)
            };

            let t0 = Instant::now();
            let slot = &self.slots[slot_id];
            let live_conv = if !slot.conv_flip {
                &slot.conv_a
            } else {
                &slot.conv_b
            };
            let elem = gpu_pool.kv_elem_bytes as usize;
            let phys_max_ctx = gpu_pool.phys_max_ctx();
            let kv_layer_bytes = gpu_pool.kv_layer_bytes() as usize;
            let head_stride = phys_max_ctx * elem;
            let pool_layer_bytes = gpu_pool.pooled_layer_bytes() as usize;
            let page_kv_bytes = evon_kv::PAGE_TOKENS * elem;
            let page_pool_bytes = (evon_kv::PAGE_TOKENS / 4) * 256;
            let n_qsa = gpu_pool.n_qsa;
            let page_table = &self.slot_page_tables[slot_id][..n_pages];

            let ssm_ptr = slot.ssm_state.contents().cast::<u8>();
            let conv_ptr = live_conv.contents().cast::<u8>();
            let ple_ptr = slot.ple_conv_state.contents().cast::<u8>();
            let ring_ptr = slot.idx_k_ring.contents().cast::<u8>();
            let kv_k_ptr = gpu_pool.kv_k.contents().cast::<u8>();
            let kv_v_ptr = gpu_pool.kv_v.contents().cast::<u8>();
            let pool_ptr = gpu_pool.idx_k_pooled.contents().cast::<u8>();

            let (_hdr, file_bytes) = evon_kv::write_v2_streaming_0600(
                &path,
                self.model_fingerprint,
                tag,
                false,
                pinned,
                tokens,
                expected_payload,
                |sink| {
                    unsafe {
                        sink.write_all(std::slice::from_raw_parts(
                            ssm_ptr,
                            evon_kv::CHECKPOINT_SSM_BYTES as usize,
                        ))?;
                        sink.write_all(std::slice::from_raw_parts(
                            conv_ptr,
                            evon_kv::CHECKPOINT_CONV_BYTES as usize,
                        ))?;
                        sink.write_all(std::slice::from_raw_parts(
                            ple_ptr,
                            evon_kv::CHECKPOINT_PLE_CONV_BYTES as usize,
                        ))?;
                        sink.write_all(std::slice::from_raw_parts(
                            ring_ptr,
                            evon_kv::CHECKPOINT_QSA_RING_BYTES as usize,
                        ))?;
                        for qs in 0..n_qsa {
                            for kh in 0..2 {
                                let base = qs * kv_layer_bytes + kh * head_stride;
                                for &pid in page_table {
                                    let off = base + (pid as usize) * page_kv_bytes;
                                    sink.write_all(std::slice::from_raw_parts(
                                        kv_k_ptr.add(off),
                                        page_kv_bytes,
                                    ))?;
                                }
                            }
                        }
                        for qs in 0..n_qsa {
                            for kh in 0..2 {
                                let base = qs * kv_layer_bytes + kh * head_stride;
                                for &pid in page_table {
                                    let off = base + (pid as usize) * page_kv_bytes;
                                    sink.write_all(std::slice::from_raw_parts(
                                        kv_v_ptr.add(off),
                                        page_kv_bytes,
                                    ))?;
                                }
                            }
                        }
                        for qs in 0..n_qsa {
                            let base = qs * pool_layer_bytes;
                            for &pid in page_table {
                                let off = base + (pid as usize) * page_pool_bytes;
                                sink.write_all(std::slice::from_raw_parts(
                                    pool_ptr.add(off),
                                    page_pool_bytes,
                                ))?;
                            }
                        }
                    }
                    Ok(())
                },
            )
            .map_err(|e| MetalError::Runtime(format!("save paged EVONSNAP v2: {e}")))?;

            self.prefix_stats.last_save_ms = t0.elapsed().as_secs_f64() * 1e3;
            if let Some(ref mut idx) = self.nvme_index {
                idx.register(
                    filename,
                    evon_kv::NvmeCheckpointEntry {
                        path,
                        scope: scope.map(evon_kv::canonical_scope_tag),
                        label: label.to_string(),
                        tokens: tokens.to_vec(),
                        has_mtp_kv: false,
                        pinned,
                        is_anchor,
                        file_bytes,
                        last_access: 0,
                        created_ms: SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .map(|d| d.as_millis() as u64)
                            .unwrap_or(0),
                        tier: if pinned {
                            evon_kv::SgaTier::Keep
                        } else if scope.is_some() {
                            evon_kv::SgaTier::Pga
                        } else {
                            evon_kv::SgaTier::Default
                        },
                        pack_id: None,
                        generation: 0,
                        hit_count: 0,
                        saved_compute_ms: 0.0,
                    },
                );
                self.prefix_stats.nvme_entries = idx.len();
                self.prefix_stats.pinned_cartridges = idx.pinned_count();
                self.prefix_stats.nvme_bytes = idx.total_disk_bytes();
            }
            Ok(file_bytes)
        }

        /// Restores an `EVONSNAP` v2 entry (either `has_mtp=false` or `has_mtp=true`) into
        /// `slot_id`'s freshly allocated `PagedKvGpuPool` pages with CRC32 verification (`Issue #42`).
        pub fn restore_paged_slot_checkpoint_nvme(
            &mut self,
            slot_id: usize,
            entry: &evon_kv::NvmeCheckpointEntry,
        ) -> Result<usize, MetalError> {
            if self.paged_kv.is_none() {
                return Ok(0);
            }
            let n_tok = entry.tokens.len();
            if n_tok < evon_kv::PAGE_TOKENS || !n_tok.is_multiple_of(evon_kv::PAGE_TOKENS) {
                return Ok(0);
            }
            let t0 = Instant::now();
            self.reset_slot(slot_id);
            self.ensure_slot_writable_pages(slot_id, 0, n_tok)?;
            let n_pages = n_tok / evon_kv::PAGE_TOKENS;
            let tag = self.kv_mode_tag();
            let target_bytes = evon_kv::expected_v2_payload_bytes(n_tok as u32, tag, false)
                .map_err(|e| MetalError::Runtime(e.to_string()))?;

            let gpu_pool = self.paged_kv.as_ref().unwrap();
            let slot = &self.slots[slot_id];
            let elem = gpu_pool.kv_elem_bytes as usize;
            let phys_max_ctx = gpu_pool.phys_max_ctx();
            let kv_layer_bytes = gpu_pool.kv_layer_bytes() as usize;
            let head_stride = phys_max_ctx * elem;
            let pool_layer_bytes = gpu_pool.pooled_layer_bytes() as usize;
            let page_kv_bytes = evon_kv::PAGE_TOKENS * elem;
            let page_pool_bytes = (evon_kv::PAGE_TOKENS / 4) * 256;
            let n_qsa = gpu_pool.n_qsa;
            let page_table = &self.slot_page_tables[slot_id][..n_pages];

            let ssm_ptr = slot.ssm_state.contents().cast::<u8>();
            let conv_a_ptr = slot.conv_a.contents().cast::<u8>();
            let ple_ptr = slot.ple_conv_state.contents().cast::<u8>();
            let ring_ptr = slot.idx_k_ring.contents().cast::<u8>();
            let kv_k_ptr = gpu_pool.kv_k.contents().cast::<u8>();
            let kv_v_ptr = gpu_pool.kv_v.contents().cast::<u8>();
            let pool_ptr = gpu_pool.idx_k_pooled.contents().cast::<u8>();

            let res = evon_kv::read_v2_streaming_verified(
                &entry.path,
                &self.model_fingerprint,
                tag,
                |src, total_payload_len| {
                    unsafe {
                        src.read_exact(std::slice::from_raw_parts_mut(
                            ssm_ptr,
                            evon_kv::CHECKPOINT_SSM_BYTES as usize,
                        ))?;
                        src.read_exact(std::slice::from_raw_parts_mut(
                            conv_a_ptr,
                            evon_kv::CHECKPOINT_CONV_BYTES as usize,
                        ))?;
                        src.read_exact(std::slice::from_raw_parts_mut(
                            ple_ptr,
                            evon_kv::CHECKPOINT_PLE_CONV_BYTES as usize,
                        ))?;
                        src.read_exact(std::slice::from_raw_parts_mut(
                            ring_ptr,
                            evon_kv::CHECKPOINT_QSA_RING_BYTES as usize,
                        ))?;
                        for qs in 0..n_qsa {
                            for kh in 0..2 {
                                let base = qs * kv_layer_bytes + kh * head_stride;
                                for &pid in page_table {
                                    let off = base + (pid as usize) * page_kv_bytes;
                                    src.read_exact(std::slice::from_raw_parts_mut(
                                        kv_k_ptr.add(off),
                                        page_kv_bytes,
                                    ))?;
                                }
                            }
                        }
                        for qs in 0..n_qsa {
                            for kh in 0..2 {
                                let base = qs * kv_layer_bytes + kh * head_stride;
                                for &pid in page_table {
                                    let off = base + (pid as usize) * page_kv_bytes;
                                    src.read_exact(std::slice::from_raw_parts_mut(
                                        kv_v_ptr.add(off),
                                        page_kv_bytes,
                                    ))?;
                                }
                            }
                        }
                        for qs in 0..n_qsa {
                            let base = qs * pool_layer_bytes;
                            for &pid in page_table {
                                let off = base + (pid as usize) * page_pool_bytes;
                                src.read_exact(std::slice::from_raw_parts_mut(
                                    pool_ptr.add(off),
                                    page_pool_bytes,
                                ))?;
                            }
                        }
                    }
                    let extra = (total_payload_len as u64).saturating_sub(target_bytes);
                    if extra > 0 {
                        src.skip_exact(extra)?;
                    }
                    Ok(())
                },
            );

            let (_hdr, tokens) = match res {
                Ok(v) => v,
                Err(e) => {
                    if let Some(ref mut idx) = self.nvme_index {
                        idx.remove_by_path(&entry.path);
                    }
                    self.reset_slot(slot_id);
                    return Err(MetalError::Runtime(format!(
                        "corrupt paged EVONSNAP v2 dropped: {e}"
                    )));
                }
            };

            self.slots[slot_id].conv_flip = false;
            self.slot_histories[slot_id] = tokens.iter().map(|&t| t as i32).collect();
            self.prefix_stats.last_restore_ms = t0.elapsed().as_secs_f64() * 1e3;
            Ok(n_tok)
        }

        /// Looks up and restores the longest strictly-matching scoped `EVONSNAP` v2 prefix
        /// into `slot_id` in paged multi-slot mode (`Issue #42`).
        pub fn restore_paged_slot_lcp_nvme(
            &mut self,
            slot_id: usize,
            tokens: &[u32],
            scope: Option<&str>,
        ) -> usize {
            if self.paged_kv.is_none() || tokens.len() < evon_kv::PAGE_TOKENS + 1 {
                return 0;
            }
            let lcp_opt = self
                .nvme_index
                .as_mut()
                .and_then(|idx| idx.find_lcp_key(tokens, scope, false, true))
                .filter(|ent| ent.tokens.len().is_multiple_of(BATCH_MAX));
            let Some(entry) = lcp_opt else {
                return 0;
            };
            match self.restore_paged_slot_checkpoint_nvme(slot_id, &entry) {
                Ok(restored) if restored > 0 => {
                    self.prefix_stats.cache_hits_total += 1;
                    self.prefix_stats.cached_tokens_total += restored as u64;
                    restored
                }
                _ => 0,
            }
        }

        /// Captures an aligned `EVONSNAP` v2 checkpoint from `slot_id` in paged multi-slot mode
        /// (`scope = None` only for approved public system/tools anchors; private turns carry `Some(scope)`).
        pub fn capture_paged_slot_nvme(
            &mut self,
            slot_id: usize,
            scope: Option<&str>,
            label: &str,
            is_anchor: bool,
        ) -> Result<u64, MetalError> {
            if self.paged_kv.is_none() || self.nvme_index.is_none() {
                return Ok(0);
            }
            let hist_len = self.slot_histories[slot_id].len();
            if hist_len < BATCH_MAX || !hist_len.is_multiple_of(BATCH_MAX) {
                return Ok(0);
            }
            let toks: Vec<u32> = self.slot_histories[slot_id]
                .iter()
                .map(|&t| t as u32)
                .collect();
            if self
                .nvme_index
                .as_ref()
                .is_some_and(|idx| idx.find_exact(&toks, scope, false).is_some())
            {
                return Ok(0);
            }
            self.save_paged_slot_checkpoint_nvme(slot_id, &toks, scope, label, false, is_anchor)
        }

        /// Eagerly pre-warms starter/custom prefix cartridges into pinned `EVONSNAP` v2 files on
        /// NVMe SSD so brand-new user sessions start with `< 2 s` TTFT from request #1.
        pub fn warmup_prefixes(
            &mut self,
            specs: &[WarmupPrefixSpec],
        ) -> Result<Vec<WarmupReport>, MetalError> {
            let mut reports = Vec::with_capacity(specs.len());
            let never_preempt = std::sync::atomic::AtomicUsize::new(0);
            for spec in specs {
                let (rep, _preempted) = self.warmup_prefix_preemptible(spec, &never_preempt)?;
                reports.push(rep);
            }
            Ok(reports)
        }

        /// Compiles one prefix spec in `128`-token preemptible chunks. If `live_waiters > 0`
        /// between chunks, checkpoints progress to `SGA_DEFAULT` and returns `(report, true)` so
        /// live chat runs immediately within `< 300 ms`.
        pub fn warmup_prefix_preemptible(
            &mut self,
            spec: &WarmupPrefixSpec,
            live_waiters: &std::sync::atomic::AtomicUsize,
        ) -> Result<(WarmupReport, bool), MetalError> {
            let t0 = Instant::now();
            if self.nvme_index.is_none() {
                return Ok((
                    WarmupReport {
                        name: spec.name.clone(),
                        cached_tokens: 0,
                        source: "skipped_short",
                        elapsed_ms: 0.0,
                        file_bytes: 0,
                    },
                    false,
                ));
            }
            let is_paged = self.paged_kv.is_some();
            let aligned = (spec.tokens.len().min(self.max_ctx.saturating_sub(1))) & !127;
            if aligned < evon_kv::PAGE_TOKENS {
                return Ok((
                    WarmupReport {
                        name: spec.name.clone(),
                        cached_tokens: 0,
                        source: "skipped_short",
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                        file_bytes: 0,
                    },
                    false,
                ));
            }
            let prefix = &spec.tokens[..aligned];
            let scope_ref = spec.scope.as_deref();
            let pinned = spec.tier == evon_kv::SgaTier::Keep;

            // Fast path 1: already exact & warm in target tier.
            if let Some(ent) = self
                .nvme_index
                .as_ref()
                .and_then(|idx| idx.find_exact(prefix, scope_ref, !is_paged).cloned())
                .filter(|e| {
                    e.tier == spec.tier && (spec.pack_id.is_none() || e.pack_id == spec.pack_id)
                })
            {
                return Ok((
                    WarmupReport {
                        name: spec.name.clone(),
                        cached_tokens: aligned,
                        source: "nvme_cached",
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                        file_bytes: ent.file_bytes,
                    },
                    false,
                ));
            }

            // Fast path 2: instant rollback from `SGA_RECYCLE` / `SGA_DEFAULT` (`< 1 ms`, 0 GPU).
            if pinned {
                if let Some(ref pk) = spec.pack_id {
                    if let Some(ent) = self.nvme_index.as_mut().and_then(|idx| {
                        idx.promote_recycle_if_exact(
                            prefix,
                            scope_ref,
                            !is_paged,
                            pk,
                            spec.generation,
                        )
                    }) {
                        self.prefix_stats.pinned_cartridges =
                            self.nvme_index.as_ref().map_or(0, |i| i.pinned_count());
                        return Ok((
                            WarmupReport {
                                name: spec.name.clone(),
                                cached_tokens: aligned,
                                source: "promoted_from_recycle",
                                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                                file_bytes: ent.file_bytes,
                            },
                            false,
                        ));
                    }
                }
            }

            // Compile from longest matching prefix aligned to BATCH_MAX=128.
            let start_off = if let Some(lcp) = self
                .nvme_index
                .as_mut()
                .and_then(|idx| idx.find_lcp_key(prefix, scope_ref, !is_paged, true))
                .filter(|ent| ent.tokens.len().is_multiple_of(BATCH_MAX))
            {
                if is_paged {
                    self.restore_paged_slot_checkpoint_nvme(0, &lcp)
                        .unwrap_or(0)
                } else {
                    self.restore_slot0_checkpoint_nvme(&lcp).unwrap_or(0)
                }
            } else {
                self.reset_slot(0);
                0
            };

            let l0_target = spec
                .l0_tools_tokens
                .map(|u| u & !127)
                .filter(|&u| u >= BATCH_MAX && u < aligned);
            let mut cur = start_off;
            let mut l0_saved = l0_target.is_none_or(|t| {
                self.nvme_index
                    .as_ref()
                    .is_some_and(|idx| idx.find_exact(&prefix[..t], scope_ref, !is_paged).is_some())
            });

            if is_paged {
                while cur < prefix.len() {
                    if cur > start_off
                        && live_waiters.load(std::sync::atomic::Ordering::Relaxed) > 0
                    {
                        let b = self.save_paged_slot_checkpoint_nvme(
                            0,
                            &prefix[..cur],
                            scope_ref,
                            &format!("{}-partial", spec.name),
                            false,
                            true,
                        )?;
                        self.reset_slot(0);
                        return Ok((
                            WarmupReport {
                                name: spec.name.clone(),
                                cached_tokens: cur,
                                source: "preempted_partial",
                                elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                                file_bytes: b,
                            },
                            true,
                        ));
                    }
                    let next_end = if !l0_saved {
                        l0_target.unwrap().min(cur + BATCH_MAX)
                    } else {
                        (cur + BATCH_MAX).min(prefix.len())
                    };
                    let entries: Vec<BatchTokenEntry> = (cur..next_end)
                        .map(|pos| BatchTokenEntry {
                            slot_id: 0,
                            token_id: prefix[pos],
                            seq_pos: pos as u32,
                            wants_logits: false,
                        })
                        .collect();
                    let _ = self.step_multislot(&entries, false)?;
                    cur = next_end;
                    if !l0_saved && Some(cur) == l0_target {
                        let _ = self.save_paged_slot_checkpoint_nvme(
                            0,
                            &prefix[..cur],
                            scope_ref,
                            &format!("{}-l0-tools", spec.name),
                            true,
                            true,
                        )?;
                        l0_saved = true;
                    }
                }
                let file_bytes = self.save_paged_slot_checkpoint_nvme(
                    0, prefix, scope_ref, &spec.name, pinned, true,
                )?;
                self.reset_slot(0);
                return Ok((
                    WarmupReport {
                        name: spec.name.clone(),
                        cached_tokens: aligned,
                        source: "compiled_to_nvme",
                        elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                        file_bytes,
                    },
                    false,
                ));
            }

            // Single-slot preemptible 128-token chunked warmup with automatic L0 <tools> split.
            while cur < prefix.len() {
                if cur > start_off && live_waiters.load(std::sync::atomic::Ordering::Relaxed) > 0 {
                    let b = self.save_slot0_checkpoint_nvme_ex(
                        &prefix[..cur],
                        true,
                        scope_ref,
                        &format!("{}-partial", spec.name),
                        false,
                        true,
                        evon_kv::SgaTier::Default,
                        None,
                        0,
                    )?;
                    self.reset_slot(0);
                    return Ok((
                        WarmupReport {
                            name: spec.name.clone(),
                            cached_tokens: cur,
                            source: "preempted_partial",
                            elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                            file_bytes: b,
                        },
                        true,
                    ));
                }
                let chunk_cap = if !l0_saved {
                    l0_target.unwrap()
                } else {
                    prefix.len()
                };
                let step = if live_waiters.load(std::sync::atomic::Ordering::Relaxed) == 0
                    && spec.pack_id.is_none()
                {
                    // Startup eager warmup uses full double-buffered prefill_chunks_range to chunk_cap.
                    chunk_cap
                } else {
                    (cur + BATCH_MAX).min(chunk_cap)
                };
                self.prefill_chunks_range(&prefix[..step], cur, true, BatchLogitsMode::None)?;
                cur = step;
                if !l0_saved && Some(cur) == l0_target {
                    let _ = self.save_slot0_checkpoint_nvme_ex(
                        &prefix[..cur],
                        true,
                        scope_ref,
                        &format!("{}-l0-tools", spec.name),
                        true,
                        true,
                        evon_kv::SgaTier::Keep,
                        None,
                        0,
                    )?;
                    l0_saved = true;
                }
            }
            let file_bytes = self.save_slot0_checkpoint_nvme_ex(
                prefix,
                true,
                scope_ref,
                &spec.name,
                pinned,
                true,
                spec.tier,
                spec.pack_id.as_deref(),
                spec.generation,
            )?;
            self.reset_slot(0);
            Ok((
                WarmupReport {
                    name: spec.name.clone(),
                    cached_tokens: aligned,
                    source: "compiled_to_nvme",
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1e3,
                    file_bytes,
                },
                false,
            ))
        }

        /// Runs double-buffered async `B=64` prefill chunks over `tokens[start_off..tokens.len()]`.
        fn prefill_chunks_range(
            &mut self,
            tokens: &[u32],
            start_off: usize,
            sync_mtp: bool,
            last_logits_mode: BatchLogitsMode,
        ) -> Result<(), MetalError> {
            let mut inflight: [Option<metal::CommandBuffer>; 2] = [None, None];
            let mut chunk_idx = 0usize;
            let mut off = start_off;
            while off < tokens.len() {
                let slot = chunk_idx & 1;
                if let Some(prev) = inflight[slot].take() {
                    prev.wait_until_completed();
                    ensure_cb_completed(&prev, "prefill_chunks_range")?;
                }
                let rem = tokens.len() - off;
                let cap = self.batch.batch_cap;
                let nb = if rem >= BATCH_MAX {
                    (rem & !127).min(cap)
                } else {
                    rem
                };
                let is_last = off + nb == tokens.len();
                let chunk = &tokens[off..off + nb];
                for &tok in chunk {
                    self.slot_histories[0].push(tok as i32);
                }
                self.batch.write_token_ids_slot(slot, chunk);
                let ple_batch = self.gather_ple_batch_slot0(off, nb)?;
                for (b, pe) in ple_batch.iter().enumerate() {
                    self.batch.write_ple_emb_slot(slot, b, pe);
                }
                let cb = self.ctx.queue().new_command_buffer();
                let enc =
                    cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                let pt_buf = self.slots[0].page_table.clone();
                let paged_arg = self.paged_kv.as_ref().map(|p| (p, pt_buf.as_ref()));
                self.slots[0].encode_full_40l_forward_batch_paged(
                    &self.ctx,
                    enc,
                    &self.batch,
                    &self.weights_buf,
                    &self.layer_descs,
                    &self.qsa_layers,
                    self.ple_offsets.as_ref(),
                    &self.head,
                    nb,
                    off as u32,
                    self.meta.rope_sections,
                    self.meta.rope_freq_base,
                    self.meta.indexer_top_k as u32,
                    self.meta.indexer_kpool as u32,
                    self.meta.n_expert as u32,
                    self.meta.n_expert_used as u32,
                    self.meta.rms_eps,
                    0,
                    if is_last {
                        last_logits_mode
                    } else {
                        BatchLogitsMode::None
                    },
                    slot,
                    false,
                    false,
                    paged_arg,
                );
                enc.end_encoding();

                // Sync blk.40 MTP KV cache in the same chunk command buffer.
                // v0.1.39 (`FRN-053`): single-pass zero-extra-VRAM aliased sync (5-GEMM eh_proj
                // + mode=2 hc_attn_down) when m_len/nb >= BATCH_MAX; legacy <= BATCH_MAX loop for tail.
                if sync_mtp && off == 0 && nb >= 2 {
                    let m_len = nb - 1;
                    self.mtp_batch.write_token_ids_slot(slot, &chunk[1..nb]);
                    if self.batch.batch_cap > BATCH_MAX && m_len >= BATCH_MAX {
                        let enc_m = cb.compute_command_encoder_with_dispatch_type(
                            MTLDispatchType::Concurrent,
                        );
                        self.mtp_state.encode_mtp_kv_sync_aliased(
                            &self.ctx,
                            enc_m,
                            &self.batch,
                            &self.weights_buf,
                            &self.mtp_offsets,
                            &self.head,
                            (self.mtp_batch.token_ids_buf(slot), 0),
                            (&self.batch.h_out_ring, 0),
                            m_len,
                            0,
                            self.meta.rope_sections,
                            self.meta.rope_freq_base,
                            self.meta.indexer_kpool as u32,
                            self.meta.rms_eps,
                        );
                        enc_m.end_encoding();
                    } else {
                        let mut m_off = 0usize;
                        while m_off < m_len {
                            let step = (m_len - m_off).min(BATCH_MAX);
                            let blit = cb.new_blit_command_encoder();
                            blit.copy_from_buffer(
                                &self.batch.h_out_ring,
                                (m_off * 8192 * 4) as u64,
                                &self.mtp_batch.h_in_batch,
                                0,
                                (step * 8192 * 4) as u64,
                            );
                            blit.end_encoding();
                            let enc_m = cb.compute_command_encoder_with_dispatch_type(
                                MTLDispatchType::Concurrent,
                            );
                            self.mtp_state.encode_mtp_batch(
                                &self.ctx,
                                enc_m,
                                &self.mtp_batch,
                                &self.weights_buf,
                                &self.mtp_offsets,
                                &self.head,
                                (self.mtp_batch.token_ids_buf(slot), (m_off * 4) as u64),
                                (&self.mtp_batch.h_in_batch, 0),
                                (&self.mtp_batch.argmax_out, 0),
                                step,
                                m_off as u32,
                                self.meta.rope_sections,
                                self.meta.rope_freq_base,
                                self.meta.indexer_top_k as u32,
                                self.meta.indexer_kpool as u32,
                                self.meta.n_expert as u32,
                                self.meta.n_expert_used as u32,
                                self.meta.n_ff_exp as u32,
                                self.meta.rms_eps,
                                0,
                                false,
                                self.meta.n_vocab,
                            );
                            enc_m.end_encoding();
                            m_off += step;
                        }
                    }
                    self.mtp_pos = m_len;
                    self.mtp_dirty_tokens = self.mtp_dirty_tokens.max(self.mtp_pos);
                } else if sync_mtp && off > 0 {
                    self.mtp_batch.write_token_ids_slot(slot, chunk);
                    if self.batch.batch_cap > BATCH_MAX && nb >= BATCH_MAX {
                        let blit = cb.new_blit_command_encoder();
                        blit.copy_from_buffer(
                            &self.batch.h_out_ring,
                            (cap * 8192 * 4) as u64,
                            &self.batch.xn,
                            0,
                            8192 * 4,
                        );
                        blit.copy_from_buffer(
                            &self.batch.h_out_ring,
                            0,
                            &self.batch.xn,
                            8192 * 4,
                            ((nb - 1) * 8192 * 4) as u64,
                        );
                        blit.end_encoding();
                        let enc_m = cb.compute_command_encoder_with_dispatch_type(
                            MTLDispatchType::Concurrent,
                        );
                        self.mtp_state.encode_mtp_kv_sync_aliased(
                            &self.ctx,
                            enc_m,
                            &self.batch,
                            &self.weights_buf,
                            &self.mtp_offsets,
                            &self.head,
                            (self.mtp_batch.token_ids_buf(slot), 0),
                            (&self.batch.xn, 0),
                            nb,
                            (off - 1) as u32,
                            self.meta.rope_sections,
                            self.meta.rope_freq_base,
                            self.meta.indexer_kpool as u32,
                            self.meta.rms_eps,
                        );
                        enc_m.end_encoding();
                    } else {
                        let mut m_off = 0usize;
                        while m_off < nb {
                            let step = (nb - m_off).min(BATCH_MAX);
                            let blit = cb.new_blit_command_encoder();
                            if m_off == 0 {
                                blit.copy_from_buffer(
                                    &self.batch.h_out_ring,
                                    (cap * 8192 * 4) as u64,
                                    &self.mtp_batch.h_in_batch,
                                    0,
                                    8192 * 4,
                                );
                                if step > 1 {
                                    blit.copy_from_buffer(
                                        &self.batch.h_out_ring,
                                        0,
                                        &self.mtp_batch.h_in_batch,
                                        8192 * 4,
                                        ((step - 1) * 8192 * 4) as u64,
                                    );
                                }
                            } else {
                                blit.copy_from_buffer(
                                    &self.batch.h_out_ring,
                                    ((m_off - 1) * 8192 * 4) as u64,
                                    &self.mtp_batch.h_in_batch,
                                    0,
                                    (step * 8192 * 4) as u64,
                                );
                            }
                            blit.end_encoding();
                            let enc_m = cb.compute_command_encoder_with_dispatch_type(
                                MTLDispatchType::Concurrent,
                            );
                            self.mtp_state.encode_mtp_batch(
                                &self.ctx,
                                enc_m,
                                &self.mtp_batch,
                                &self.weights_buf,
                                &self.mtp_offsets,
                                &self.head,
                                (self.mtp_batch.token_ids_buf(slot), (m_off * 4) as u64),
                                (&self.mtp_batch.h_in_batch, 0),
                                (&self.mtp_batch.argmax_out, 0),
                                step,
                                (off - 1 + m_off) as u32,
                                self.meta.rope_sections,
                                self.meta.rope_freq_base,
                                self.meta.indexer_top_k as u32,
                                self.meta.indexer_kpool as u32,
                                self.meta.n_expert as u32,
                                self.meta.n_expert_used as u32,
                                self.meta.n_ff_exp as u32,
                                self.meta.rms_eps,
                                0,
                                false,
                                self.meta.n_vocab,
                            );
                            enc_m.end_encoding();
                            m_off += step;
                        }
                    }
                    self.mtp_pos = off - 1 + nb;
                    self.mtp_dirty_tokens = self.mtp_dirty_tokens.max(self.mtp_pos);
                }

                // Keep h_target[off + nb - 1] in slot `cap` (`h_prev`)
                let blit_prev = cb.new_blit_command_encoder();
                blit_prev.copy_from_buffer(
                    &self.batch.h_out_ring,
                    ((nb - 1) * 8192 * 4) as u64,
                    &self.batch.h_out_ring,
                    (cap * 8192 * 4) as u64,
                    8192 * 4,
                );
                blit_prev.end_encoding();

                cb.commit();
                inflight[slot] = Some(cb.to_owned());
                off += nb;
                self.slot0_dirty_tokens = self.slot0_dirty_tokens.max(off);
                chunk_idx += 1;
            }
            for slot_cb in &mut inflight {
                if let Some(cb) = slot_cb.take() {
                    cb.wait_until_completed();
                    ensure_cb_completed(&cb, "prefill_chunks_range_drain")?;
                }
            }
            Ok(())
        }

        /// Resets recurrent and KV cache state for a single concurrent slot.
        pub fn reset_slot(&mut self, slot_id: usize) {
            assert!(slot_id < self.slots.len(), "slot_id out of range");
            if let Some(gpu_pool) = self.paged_kv.as_mut() {
                for pid in self.slot_page_tables[slot_id].drain(..) {
                    gpu_pool.pool.release_page(pid);
                }
            } else {
                self.slot_page_tables[slot_id].clear();
            }
            self.slots[slot_id].reset();
            self.slot_histories[slot_id].clear();
            if slot_id == 0 {
                self.mtp_state.reset();
                self.seq_pos = 0;
                self.mtp_pos = 0;
                self.mtp_sync_toks.clear();
                self.mtp_sync_h.clear();
                self.live_h_prev_valid = false;
                self.slot0_dirty_tokens = 0;
                self.mtp_dirty_tokens = 0;
                self.last_live_scope = None;
            }
        }

        /// Resets recurrent and KV cache states across all slots for fresh sequences.
        pub fn reset(&mut self) {
            for slot_id in 0..self.slots.len() {
                self.reset_slot(slot_id);
            }
        }

        fn flush_mtp_sync_chunks(&mut self, max_take: usize) {
            while !self.mtp_sync_toks.is_empty() && self.mtp_sync_toks.len() >= max_take {
                let take = BATCH_MAX.min(self.mtp_sync_toks.len());
                self.mtp_batch.write_token_ids(&self.mtp_sync_toks[..take]);
                unsafe {
                    let dst = self.mtp_batch.h_in_batch.contents().cast::<f32>();
                    std::ptr::copy_nonoverlapping(self.mtp_sync_h.as_ptr(), dst, take * 8192);
                }
                let cb_f = self.ctx.queue().new_command_buffer();
                let enc_f =
                    cb_f.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                self.mtp_state.encode_mtp_batch(
                    &self.ctx,
                    enc_f,
                    &self.mtp_batch,
                    &self.weights_buf,
                    &self.mtp_offsets,
                    &self.head,
                    (&self.mtp_batch.token_ids, 0),
                    (&self.mtp_batch.h_in_batch, 0),
                    (&self.mtp_batch.argmax_out, 0),
                    take,
                    self.mtp_pos as u32,
                    self.meta.rope_sections,
                    self.meta.rope_freq_base,
                    self.meta.indexer_top_k as u32,
                    self.meta.indexer_kpool as u32,
                    self.meta.n_expert as u32,
                    self.meta.n_expert_used as u32,
                    self.meta.n_ff_exp as u32,
                    self.meta.rms_eps,
                    0,
                    false,
                    self.meta.n_vocab,
                );
                enc_f.end_encoding();
                cb_f.commit();
                cb_f.wait_until_completed();
                self.mtp_pos += take;
                self.mtp_sync_toks.drain(0..take);
                self.mtp_sync_h.drain(0..take * 8192);
            }
        }

        fn gather_ple_from_history(
            ple_cache: &mut EngramPleCache,
            meta: &Qwen4GgufMeta,
            history: &[i32],
            pos: usize,
        ) -> Result<Vec<f32>, MetalError> {
            let ids = qwen4_ple_ngram_hashes(
                history,
                pos,
                meta.ple_eos_token_id,
                &meta.ple_layer_multipliers,
                &meta.ple_head_vocab_sizes,
                &meta.ple_head_offsets,
                meta.ple_heads_per_ngram,
            );
            let row_ids: Vec<usize> = ids.iter().map(|&r| r as usize).collect();
            ple_cache.prefetch_rows_parallel(&row_ids, evon_gguf::DEFAULT_PREAD_WORKERS)?;
            let mut out = vec![0.0f32; meta.n_embd];
            for (h, &rid) in row_ids.iter().enumerate() {
                let raw = ple_cache
                    .peek_row(rid)
                    .ok_or_else(|| MetalError::Runtime("ple row missing after prefetch".into()))?;
                let dst = &mut out[h * meta.ple_head_dim..(h + 1) * meta.ple_head_dim];
                dequantize_iq4_nl_row(raw, dst)?;
            }
            Ok(out)
        }

        fn gather_ple_batch_slot0(
            &mut self,
            start_pos: usize,
            count: usize,
        ) -> Result<Vec<Vec<f32>>, MetalError> {
            if count <= 1 {
                return if count == 0 {
                    Ok(Vec::new())
                } else {
                    Ok(vec![self.gather_ple(start_pos)?])
                };
            }
            let h_per_tok = self.meta.ple_head_offsets.len();
            let mut all_ids: Vec<usize> = Vec::with_capacity(count * h_per_tok);
            let mut per_tok_lens: Vec<usize> = Vec::with_capacity(count);
            for i in 0..count {
                let ids = qwen4_ple_ngram_hashes(
                    &self.slot_histories[0],
                    start_pos + i,
                    self.meta.ple_eos_token_id,
                    &self.meta.ple_layer_multipliers,
                    &self.meta.ple_head_vocab_sizes,
                    &self.meta.ple_head_offsets,
                    self.meta.ple_heads_per_ngram,
                );
                per_tok_lens.push(ids.len());
                all_ids.extend(ids.into_iter().map(|r| r as usize));
            }
            self.ple_cache
                .prefetch_rows_parallel(&all_ids, evon_gguf::DEFAULT_PREAD_WORKERS)?;
            let mut outs = Vec::with_capacity(count);
            let mut cursor = 0usize;
            for len in per_tok_lens {
                let mut out = vec![0.0f32; self.meta.n_embd];
                for h in 0..len {
                    let rid = all_ids[cursor + h];
                    let raw = self.ple_cache.peek_row(rid).ok_or_else(|| {
                        MetalError::Runtime("ple row missing after batch prefetch".into())
                    })?;
                    let dst =
                        &mut out[h * self.meta.ple_head_dim..(h + 1) * self.meta.ple_head_dim];
                    dequantize_iq4_nl_row(raw, dst)?;
                }
                cursor += len;
                outs.push(out);
            }
            Ok(outs)
        }

        fn gather_ple(&mut self, pos: usize) -> Result<Vec<f32>, MetalError> {
            Self::gather_ple_from_history(
                &mut self.ple_cache,
                &self.meta,
                &self.slot_histories[0],
                pos,
            )
        }

        /// Executes one heterogeneous multi-slot forward step across `entries` (`1..=BATCH_MAX`),
        /// sharing a single read of dense and MoE weights across all active slots.
        ///
        /// Returns `(slot_id, argmax_token, optional_logits)` for every entry with
        /// `entry.wants_logits == true` (in packed batch order).
        #[allow(clippy::type_complexity)]
        pub fn step_multislot(
            &mut self,
            entries: &[BatchTokenEntry],
            read_logits: bool,
        ) -> Result<Vec<(usize, u32, Option<Vec<f32>>)>, MetalError> {
            if entries.is_empty() || entries.len() > BATCH_MAX {
                return Err(MetalError::Runtime(format!(
                    "multislot batch length {} out of range 1..={BATCH_MAX}",
                    entries.len()
                )));
            }

            // Group entries into contiguous per-slot runs (zero reorder when already grouped by
            // ContinuousBatchScheduler, safe grouping for arbitrary caller ordering).
            let mut slot_order: Vec<usize> = Vec::with_capacity(self.slots.len());
            let mut per_slot: Vec<Vec<BatchTokenEntry>> = vec![Vec::new(); self.slots.len()];
            for &entry in entries {
                if entry.slot_id >= self.slots.len() {
                    return Err(MetalError::Runtime(format!(
                        "slot_id {} out of range (max_slots={})",
                        entry.slot_id,
                        self.slots.len()
                    )));
                }
                if (entry.seq_pos as usize) >= self.max_ctx {
                    return Err(MetalError::Runtime(format!(
                        "slot {} context limit reached ({}/{})",
                        entry.slot_id, entry.seq_pos, self.max_ctx
                    )));
                }
                if per_slot[entry.slot_id].is_empty() {
                    slot_order.push(entry.slot_id);
                }
                per_slot[entry.slot_id].push(entry);
            }

            let mut packed_entries: Vec<BatchTokenEntry> = Vec::with_capacity(entries.len());
            let mut runs: Vec<BatchSlotRun> = Vec::with_capacity(slot_order.len());
            let mut logit_indices: Vec<usize> = Vec::with_capacity(MAX_LOGITS_SLOTS);
            let mut logit_slots: Vec<usize> = Vec::with_capacity(MAX_LOGITS_SLOTS);

            for &slot_id in &slot_order {
                let grp = &mut per_slot[slot_id];
                grp.sort_by_key(|e| e.seq_pos);
                let expected_pos = self.slot_histories[slot_id].len() as u32;
                if grp[0].seq_pos != expected_pos {
                    return Err(MetalError::Runtime(format!(
                        "slot {slot_id} seq_pos mismatch: expected {expected_pos}, got {}",
                        grp[0].seq_pos
                    )));
                }
                for (j, e) in grp.iter().enumerate() {
                    if e.seq_pos != expected_pos + j as u32 {
                        return Err(MetalError::Runtime(format!(
                            "slot {slot_id} non-contiguous seq_pos in batch"
                        )));
                    }
                }
                let batch_offset = packed_entries.len();
                for &e in grp.iter() {
                    let b_idx = packed_entries.len();
                    if e.wants_logits {
                        logit_indices.push(b_idx);
                        logit_slots.push(e.slot_id);
                    }
                    self.slot_histories[slot_id].push(e.token_id as i32);
                    packed_entries.push(e);
                }
                runs.push(BatchSlotRun {
                    slot_id,
                    batch_offset,
                    len: grp.len(),
                    seq_pos: expected_pos,
                });
            }

            if logit_indices.len() > MAX_LOGITS_SLOTS {
                return Err(MetalError::Runtime(format!(
                    "multislot requested {} logits slots (max {MAX_LOGITS_SLOTS})",
                    logit_indices.len()
                )));
            }

            for run in &runs {
                self.ensure_slot_writable_pages(
                    run.slot_id,
                    run.seq_pos as usize,
                    (run.seq_pos as usize) + run.len,
                )?;
            }

            let packed_toks: Vec<u32> = packed_entries.iter().map(|e| e.token_id).collect();
            self.batch.write_token_ids(&packed_toks);
            let h_per_tok = self.meta.ple_head_offsets.len();
            let mut all_ids: Vec<usize> = Vec::with_capacity(packed_entries.len() * h_per_tok);
            let mut per_tok_lens: Vec<usize> = Vec::with_capacity(packed_entries.len());
            for e in &packed_entries {
                let ids = qwen4_ple_ngram_hashes(
                    &self.slot_histories[e.slot_id],
                    e.seq_pos as usize,
                    self.meta.ple_eos_token_id,
                    &self.meta.ple_layer_multipliers,
                    &self.meta.ple_head_vocab_sizes,
                    &self.meta.ple_head_offsets,
                    self.meta.ple_heads_per_ngram,
                );
                per_tok_lens.push(ids.len());
                all_ids.extend(ids.into_iter().map(|r| r as usize));
            }
            self.ple_cache
                .prefetch_rows_parallel(&all_ids, evon_gguf::DEFAULT_PREAD_WORKERS)?;
            let mut cursor = 0usize;
            for (b_idx, len) in per_tok_lens.into_iter().enumerate() {
                let mut pe = vec![0.0f32; self.meta.n_embd];
                for h in 0..len {
                    let rid = all_ids[cursor + h];
                    let raw = self.ple_cache.peek_row(rid).ok_or_else(|| {
                        MetalError::Runtime("ple row missing after multislot prefetch".into())
                    })?;
                    let dst = &mut pe[h * self.meta.ple_head_dim..(h + 1) * self.meta.ple_head_dim];
                    dequantize_iq4_nl_row(raw, dst)?;
                }
                cursor += len;
                self.batch.write_ple_emb(b_idx, &pe);
            }

            self.live_h_prev_valid = false;
            let cb = self.ctx.queue().new_command_buffer();
            let enc = cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            encode_full_40l_forward_multislot_paged(
                &self.ctx,
                enc,
                &mut self.slots,
                &self.batch,
                &self.weights_buf,
                &self.layer_descs,
                &self.qsa_layers,
                self.ple_offsets.as_ref(),
                &self.head,
                &runs,
                &logit_indices,
                self.meta.rope_sections,
                self.meta.rope_freq_base,
                self.meta.indexer_top_k as u32,
                self.meta.indexer_kpool as u32,
                self.meta.n_expert as u32,
                self.meta.n_expert_used as u32,
                self.meta.rms_eps,
                false,
                self.paged_kv.as_ref(),
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            ensure_cb_completed(cb, "step_multislot")?;

            let mut out = Vec::with_capacity(logit_slots.len());
            for (out_i, &slot_id) in logit_slots.iter().enumerate() {
                let tok = self.batch.read_argmax_slot(out_i);
                let logits = if read_logits {
                    Some(self.batch.read_logits_slot(out_i))
                } else {
                    None
                };
                out.push((slot_id, tok, logits));
            }
            Ok(out)
        }

        fn copy_h_slot_to_prev(&self, slot: usize) {
            unsafe {
                let base = self.batch.h_out_ring.contents().cast::<f32>();
                std::ptr::copy_nonoverlapping(
                    base.add(slot * 8192),
                    base.add(self.batch.batch_cap * 8192),
                    8192,
                );
            }
        }

        /// Batched `prefill_tokens` (`BATCH_MAX = 8`) updating both target 40L and `blk.40` MTP.
        pub fn prefill_tokens(&mut self, tokens: &[u32]) -> Result<PrefillStats, MetalError> {
            self.prefill_tokens_ex(tokens, true)
        }

        /// Batched `prefill_tokens_ex` (`BATCH_MAX = 64`) with optional `blk.40` MTP KV sync.
        pub fn prefill_tokens_ex(
            &mut self,
            tokens: &[u32],
            sync_mtp: bool,
        ) -> Result<PrefillStats, MetalError> {
            self.prefill_tokens_scoped(tokens, sync_mtp, None, None)
        }

        /// Scoped batched prefill integrating in-place live reuse, bounded NVMe `EVONSNAP` v2
        /// LCP restore, automatic System+Tools anchor promotion, and pre-`<think>` checkpointing.
        pub fn prefill_tokens_scoped(
            &mut self,
            tokens: &[u32],
            sync_mtp: bool,
            cache_scope: Option<&str>,
            user_anchor_tokens: Option<usize>,
        ) -> Result<PrefillStats, MetalError> {
            let anchors = user_anchor_tokens
                .map(|u| {
                    vec![AnchorBoundary {
                        token_offset: u,
                        tier: evon_kv::SgaTier::Default,
                        scope: None,
                        label: "auto-sys".to_string(),
                        pack_id: None,
                        generation: 0,
                    }]
                })
                .unwrap_or_default();
            self.prefill_tokens_with_anchors(tokens, sync_mtp, cache_scope, &anchors)
        }

        /// Hierarchical multi-anchor batched prefill integrating `L1_SLOT` -> `L2_HOT_RAM` ->
        /// `SGA_KEEP` / `SGA_DEFAULT` / `PGA` NVMe restore, `HiRadixTree` speculative branch-point
        /// discovery, Marconi utility tracking, and exact token-level divergence diagnostics.
        pub fn prefill_tokens_with_anchors(
            &mut self,
            tokens: &[u32],
            sync_mtp: bool,
            cache_scope: Option<&str>,
            anchors: &[AnchorBoundary],
        ) -> Result<PrefillStats, MetalError> {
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
            let scope_tag = cache_scope.map(evon_kv::canonical_scope_tag);
            let branch_pts = self
                .hiradix
                .observe_and_find_branch_points(scope_tag.as_deref(), tokens);
            let div_diag = self.nvme_index.as_ref().map(|idx| {
                evon_kv::HiRadixTree::diagnose_divergence(
                    idx.entries(),
                    tokens,
                    scope_tag.as_deref(),
                )
            });

            let scope_matches_live = match (&self.last_live_scope, cache_scope) {
                (None, None) => true,
                (Some(a), Some(b)) => a == b,
                _ => false,
            };
            let can_reuse_prefix = scope_matches_live
                && self.live_h_prev_valid
                && self.seq_pos > 0
                && self.seq_pos < tokens.len()
                && self.slot_histories[0].len() == self.seq_pos
                && (!sync_mtp || self.mtp_pos + self.mtp_sync_toks.len() + 1 == self.seq_pos)
                && tokens[..self.seq_pos]
                    .iter()
                    .zip(self.slot_histories[0].iter())
                    .all(|(&a, &b)| a as i32 == b);
            let t0 = Instant::now();
            let mut cache_hit_tier = "MISS".to_string();
            let mut matched_label: Option<String> = None;
            let cached_tokens = if can_reuse_prefix {
                if sync_mtp && !self.mtp_sync_toks.is_empty() {
                    self.flush_mtp_sync_chunks(1);
                }
                self.prefix_stats.cache_hits_total += 1;
                self.prefix_stats.cached_tokens_total += self.seq_pos as u64;
                cache_hit_tier = "L1_SLOT".to_string();
                matched_label = Some("live-slot".to_string());
                self.seq_pos
            } else {
                let lcp_opt = if self.paged_kv.is_none() {
                    self.nvme_index
                        .as_mut()
                        .and_then(|idx| idx.find_lcp_key(tokens, cache_scope, sync_mtp, true))
                        .filter(|ent| ent.tokens.len().is_multiple_of(BATCH_MAX))
                } else {
                    None
                };
                if let Some(entry) = lcp_opt {
                    match self.restore_slot0_checkpoint_nvme_with_tier(&entry) {
                        Ok((restored, tier_lbl)) => {
                            let est_saved_ms = (restored as f64) * 1.65;
                            if let Some(ref mut idx) = self.nvme_index {
                                idx.record_hit(&entry.path, est_saved_ms);
                            }
                            self.prefix_stats.cache_hits_total += 1;
                            self.prefix_stats.cached_tokens_total += restored as u64;
                            cache_hit_tier = tier_lbl.to_string();
                            matched_label = Some(entry.label.clone());
                            restored
                        }
                        Err(_) => {
                            self.reset_slot(0);
                            0
                        }
                    }
                } else {
                    self.reset_slot(0);
                    0
                }
            };
            self.live_h_prev_valid = false;
            let extra = tokens.len() - cached_tokens;
            self.ensure_slot_writable_pages(0, cached_tokens, tokens.len())?;
            self.slot_histories[0].reserve(extra + 64);

            // Ordered multi-anchor checkpoints (L0 tools, L1 system, cache_control, Marconi branch points, PGA tail).
            let c_end = (tokens.len() - 1) & !127;
            let capture_enabled = self.paged_kv.is_none() && self.nvme_index.is_some();
            let mut targets: Vec<AnchorBoundary> = Vec::new();
            if capture_enabled {
                for a in anchors {
                    let c = (a.token_offset & !127).min(c_end);
                    if c >= evon_kv::PAGE_TOKENS && c > cached_tokens {
                        if let Some(pos) = targets.iter().position(|t| t.token_offset == c) {
                            // Prefer Keep tier over Default if two anchors land on same boundary.
                            if a.tier == evon_kv::SgaTier::Keep {
                                targets[pos] = AnchorBoundary {
                                    token_offset: c,
                                    ..a.clone()
                                };
                            }
                        } else {
                            targets.push(AnchorBoundary {
                                token_offset: c,
                                ..a.clone()
                            });
                        }
                    }
                }
                for bp in branch_pts {
                    let c = bp.min(c_end);
                    if c >= evon_kv::PAGE_TOKENS
                        && c > cached_tokens
                        && !targets.iter().any(|t| t.token_offset == c)
                    {
                        targets.push(AnchorBoundary {
                            token_offset: c,
                            tier: if cache_scope.is_some() {
                                evon_kv::SgaTier::Pga
                            } else {
                                evon_kv::SgaTier::Default
                            },
                            scope: cache_scope.map(str::to_string),
                            label: "hiradix-bp".to_string(),
                            pack_id: None,
                            generation: 0,
                        });
                    }
                }
                targets.sort_by_key(|a| a.token_offset);
            }

            let mut cur = cached_tokens;
            for a in targets {
                if a.token_offset <= cur {
                    continue;
                }
                let already = self.nvme_index.as_ref().is_some_and(|idx| {
                    idx.find_exact(&tokens[..a.token_offset], a.scope.as_deref(), sync_mtp)
                        .is_some()
                });
                if already {
                    continue;
                }
                self.prefill_chunks_range(
                    &tokens[..a.token_offset],
                    cur,
                    sync_mtp,
                    BatchLogitsMode::None,
                )?;
                cur = a.token_offset;
                let _ = self.save_slot0_checkpoint_nvme_ex(
                    &tokens[..cur],
                    sync_mtp,
                    a.scope.as_deref(),
                    &a.label,
                    a.tier == evon_kv::SgaTier::Keep,
                    true,
                    a.tier,
                    a.pack_id.as_deref(),
                    a.generation,
                );
            }

            let need_end_capture = capture_enabled
                && cache_scope.is_some()
                && c_end >= evon_kv::PAGE_TOKENS
                && c_end > cur
                && self.nvme_index.as_ref().is_some_and(|idx| {
                    idx.find_exact(&tokens[..c_end], cache_scope, sync_mtp)
                        .is_none()
                });
            if need_end_capture && c_end > cur {
                self.prefill_chunks_range(&tokens[..c_end], cur, sync_mtp, BatchLogitsMode::None)?;
                cur = c_end;
                let is_scope_anchor =
                    self.nvme_index
                        .as_ref()
                        .zip(cache_scope)
                        .is_some_and(|(idx, sc)| {
                            let want_sc = evon_kv::canonical_scope_tag(sc);
                            let scope_anchors: Vec<usize> = idx
                                .entries()
                                .filter(|e| {
                                    !e.pinned
                                        && e.is_anchor
                                        && e.scope.as_deref() == Some(want_sc.as_str())
                                })
                                .map(|e| e.tokens.len())
                                .collect();
                            if scope_anchors.is_empty() {
                                true
                            } else {
                                let first = *scope_anchors.iter().min().unwrap();
                                c_end >= first + 2048
                                    && scope_anchors.iter().all(|&a| c_end.abs_diff(a) >= 2048)
                            }
                        });
                let label = if is_scope_anchor { "anchor" } else { "tail" };
                let _ = self.save_slot0_checkpoint_nvme_ex(
                    &tokens[..c_end],
                    sync_mtp,
                    cache_scope,
                    label,
                    false,
                    is_scope_anchor,
                    evon_kv::SgaTier::Pga,
                    None,
                    0,
                );
            }

            self.prefill_chunks_range(tokens, cur, sync_mtp, BatchLogitsMode::LastOnly)?;

            self.seq_pos = tokens.len();
            self.slot0_dirty_tokens = self.slot0_dirty_tokens.max(self.seq_pos);
            self.live_h_prev_valid = true;
            self.last_live_scope = cache_scope.map(str::to_string);
            let logits = self.batch.read_logits_slot(0);
            let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
            let prefill_tok_s = (extra as f64) / (prefill_ms / 1e3).max(1e-9);
            let (diverged_at_token, nearest_candidate_id) = match div_diag {
                Some(d) => (d.diverged_at_token, d.nearest_candidate_id),
                None => (None, None),
            };
            Ok(PrefillStats {
                logits,
                n_tokens: tokens.len(),
                cached_prompt_tokens: cached_tokens,
                prefill_ms,
                prefill_tok_s,
                cache_hit_tier,
                matched_checkpoint_label: matched_label,
                diverged_at_token,
                nearest_candidate_id,
            })
        }

        /// Runs one target decode step at `self.seq_pos` via optimized `bat_b1` path.
        pub fn decode_token(&mut self, token: u32) -> Result<Vec<f32>, MetalError> {
            if self.seq_pos >= self.max_ctx {
                return Err(MetalError::Runtime(format!(
                    "context limit reached ({}/{})",
                    self.seq_pos, self.max_ctx
                )));
            }
            let pos = self.seq_pos;
            self.ensure_slot_writable_pages(0, pos, pos + 1)?;
            self.slot_histories[0].push(token as i32);
            self.batch.write_token_ids(&[token]);
            let pe = self.gather_ple(pos)?;
            self.batch.write_ple_emb(0, &pe);
            let cb = self.ctx.queue().new_command_buffer();
            let enc = cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            let pt_buf = self.slots[0].page_table.clone();
            let paged_arg = self.paged_kv.as_ref().map(|p| (p, pt_buf.as_ref()));
            self.slots[0].encode_full_40l_forward_batch_paged(
                &self.ctx,
                enc,
                &self.batch,
                &self.weights_buf,
                &self.layer_descs,
                &self.qsa_layers,
                self.ple_offsets.as_ref(),
                &self.head,
                1,
                pos as u32,
                self.meta.rope_sections,
                self.meta.rope_freq_base,
                self.meta.indexer_top_k as u32,
                self.meta.indexer_kpool as u32,
                self.meta.n_expert as u32,
                self.meta.n_expert_used as u32,
                self.meta.rms_eps,
                0,
                BatchLogitsMode::LastOnly,
                0,
                false,
                false,
                paged_arg,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            ensure_cb_completed(cb, "decode_token")?;
            self.copy_h_slot_to_prev(0);
            self.seq_pos += 1;
            self.live_h_prev_valid = true;
            Ok(self.batch.read_logits_slot(0))
        }

        /// Greedy single-token target decode returning GPU argmax via `bat_b1` (zero 1 MB memcpy).
        fn decode_token_argmax(&mut self, token: u32) -> Result<u32, MetalError> {
            if self.seq_pos >= self.max_ctx {
                return Err(MetalError::Runtime(format!(
                    "context limit reached ({}/{})",
                    self.seq_pos, self.max_ctx
                )));
            }
            let pos = self.seq_pos;
            self.ensure_slot_writable_pages(0, pos, pos + 1)?;
            self.slot_histories[0].push(token as i32);
            self.batch.write_token_ids(&[token]);
            let pe = self.gather_ple(pos)?;
            self.batch.write_ple_emb(0, &pe);
            let cb = self.ctx.queue().new_command_buffer();
            let enc = cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            let pt_buf = self.slots[0].page_table.clone();
            let paged_arg = self.paged_kv.as_ref().map(|p| (p, pt_buf.as_ref()));
            self.slots[0].encode_full_40l_forward_batch_paged(
                &self.ctx,
                enc,
                &self.batch,
                &self.weights_buf,
                &self.layer_descs,
                &self.qsa_layers,
                self.ple_offsets.as_ref(),
                &self.head,
                1,
                pos as u32,
                self.meta.rope_sections,
                self.meta.rope_freq_base,
                self.meta.indexer_top_k as u32,
                self.meta.indexer_kpool as u32,
                self.meta.n_expert as u32,
                self.meta.n_expert_used as u32,
                self.meta.rms_eps,
                0,
                BatchLogitsMode::LastOnly,
                0,
                false,
                false,
                paged_arg,
            );
            enc.end_encoding();
            cb.commit();
            cb.wait_until_completed();
            ensure_cb_completed(cb, "decode_token_argmax")?;
            self.copy_h_slot_to_prev(0);
            self.seq_pos += 1;
            self.live_h_prev_valid = true;
            Ok(self.batch.read_argmax_slot(0))
        }

        fn emit_token(
            &self,
            tok: u32,
            raw_bytes: &mut Vec<u8>,
            emitted_len: &mut usize,
            on_token: &mut impl FnMut(u32, &str),
        ) {
            raw_bytes.extend_from_slice(self.tokenizer.decode_token_bytes(tok));
            let full_str = String::from_utf8_lossy(raw_bytes);
            if let Some(delta) = full_str.get(*emitted_len..) {
                if !delta.is_empty() && !delta.ends_with('\u{FFFD}') {
                    on_token(tok, delta);
                    *emitted_len = full_str.len();
                }
            }
        }

        /// Runs batched `blk.40` sync + draft (`n_tok = sync.len() + 1`), returning draft logits `d_0`
        /// and optionally chaining a second draft `d_1` when `draft_k == 2`.
        fn run_mtp_drafts(
            &mut self,
            last_tok: u32,
            draft_k: usize,
            opts: &GenerateOptions,
            rng: &mut u64,
        ) -> DraftList {
            // Flush any oversized MTP sync backlog (e.g. after ReasoningBudgetSampler forced tokens).
            self.flush_mtp_sync_chunks(BATCH_MAX);

            let m = self.mtp_sync_toks.len();
            let n_sync = m + 1;
            let mut toks = Vec::with_capacity(n_sync);
            toks.extend_from_slice(&self.mtp_sync_toks);
            toks.push(last_tok);
            self.mtp_batch.write_token_ids(&toks);
            unsafe {
                let dst = self.mtp_batch.h_in_batch.contents().cast::<f32>();
                if m > 0 {
                    std::ptr::copy_nonoverlapping(self.mtp_sync_h.as_ptr(), dst, m * 8192);
                }
                let prev = self
                    .batch
                    .h_out_ring
                    .contents()
                    .cast::<f32>()
                    .add(self.batch.batch_cap * 8192);
                std::ptr::copy_nonoverlapping(prev, dst.add(m * 8192), 8192);
            }
            let start_pos = self.mtp_pos;
            let fuse_kn = draft_k >= 2
                && opts.temperature <= 0.0
                && start_pos + n_sync + draft_k - 1 < self.max_ctx;
            let cb = self.ctx.queue().new_command_buffer();
            let enc = cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
            let frspec_arg = if opts.temperature <= 0.0
                && self.frspec_base > 0
                && (self.frspec_base as usize) < self.meta.n_vocab
            {
                Some((self.frspec_base, self.frspec_extra_len as u32))
            } else {
                None
            };
            self.mtp_state.encode_mtp_batch_frspec(
                &self.ctx,
                enc,
                &self.mtp_batch,
                &self.weights_buf,
                &self.mtp_offsets,
                &self.head,
                (&self.mtp_batch.token_ids, 0),
                (&self.mtp_batch.h_in_batch, 0),
                (&self.mtp_batch.argmax_out, 0),
                n_sync,
                start_pos as u32,
                self.meta.rope_sections,
                self.meta.rope_freq_base,
                self.meta.indexer_top_k as u32,
                self.meta.indexer_kpool as u32,
                self.meta.n_expert as u32,
                self.meta.n_expert_used as u32,
                self.meta.n_ff_exp as u32,
                self.meta.rms_eps,
                0,
                true,
                self.meta.n_vocab,
                frspec_arg,
            );
            enc.end_encoding();
            // Save ring state right after `d_0` finishes (exact post-`d_0` ring for rollback)
            if draft_k >= 2 {
                let blit = cb.new_blit_command_encoder();
                blit.copy_from_buffer(
                    &self.mtp_state.idx_k_ring,
                    0,
                    &self.mtp_batch.idx_k_ring_snap,
                    0,
                    (4 * 128 * 4) as u64,
                );
                blit.end_encoding();
            }
            // Single-CB fused greedy `d_1..d_{k-1}` drafts (zero CPU-GPU sync bubble!)
            if fuse_kn {
                for step in 1..draft_k {
                    let h_off = if step == 1 {
                        (m * 8192 * 4) as u64
                    } else {
                        0u64
                    };
                    let enc_s =
                        cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                    self.mtp_state.encode_mtp_batch_frspec(
                        &self.ctx,
                        enc_s,
                        &self.mtp_batch,
                        &self.weights_buf,
                        &self.mtp_offsets,
                        &self.head,
                        (&self.mtp_batch.argmax_out, ((step - 1) * 4) as u64),
                        (&self.mtp_batch.h_out_batch, h_off),
                        (&self.mtp_batch.argmax_out, (step * 4) as u64),
                        1,
                        (start_pos + n_sync + step - 1) as u32,
                        self.meta.rope_sections,
                        self.meta.rope_freq_base,
                        self.meta.indexer_top_k as u32,
                        self.meta.indexer_kpool as u32,
                        self.meta.n_expert as u32,
                        self.meta.n_expert_used as u32,
                        self.meta.n_ff_exp as u32,
                        self.meta.rms_eps,
                        0,
                        true,
                        self.meta.n_vocab,
                        frspec_arg,
                    );
                    enc_s.end_encoding();
                }
                self.mtp_state.restore_ring_snapshot(cb, &self.mtp_batch, 0);
            }
            cb.commit();
            cb.wait_until_completed();

            // `blk.40` KV cache now holds exact entries up to `start_pos + n_sync - 1` (`== self.seq_pos - 1`).
            self.mtp_pos = start_pos + n_sync;
            self.mtp_sync_toks.clear();
            self.mtp_sync_h.clear();

            if fuse_kn {
                let mut drafts = Vec::with_capacity(draft_k);
                for step in 0..draft_k {
                    let d = self.mtp_batch.read_argmax_slot(step);
                    drafts.push((d, None));
                    if self.tokenizer.is_eos(d) {
                        break;
                    }
                }
                return drafts;
            }

            let (d0, q0) = if opts.temperature <= 0.0 {
                (self.mtp_batch.read_argmax_slot(0), None)
            } else {
                let l0 = self.mtp_state.read_logits(self.meta.n_vocab);
                let probs = top_k_top_p_probs(&l0, opts);
                let tok = sample_from_probs(&probs, rng);
                (tok, Some(probs))
            };
            let mut drafts = vec![(d0, q0)];

            if draft_k >= 2
                && !self.tokenizer.is_eos(d0)
                && self.mtp_pos + draft_k - 1 < self.max_ctx
            {
                let mut prev_d = d0;
                for step in 1..draft_k {
                    self.mtp_batch.write_token_ids(&[prev_d]);
                    let h_off = if step == 1 {
                        (m * 8192 * 4) as u64
                    } else {
                        0u64
                    };
                    let cb2 = self.ctx.queue().new_command_buffer();
                    let enc2 =
                        cb2.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                    self.mtp_state.encode_mtp_batch_frspec(
                        &self.ctx,
                        enc2,
                        &self.mtp_batch,
                        &self.weights_buf,
                        &self.mtp_offsets,
                        &self.head,
                        (&self.mtp_batch.token_ids, 0),
                        (&self.mtp_batch.h_out_batch, h_off),
                        (&self.mtp_batch.argmax_out, 0),
                        1,
                        (self.mtp_pos + step - 1) as u32,
                        self.meta.rope_sections,
                        self.meta.rope_freq_base,
                        self.meta.indexer_top_k as u32,
                        self.meta.indexer_kpool as u32,
                        self.meta.n_expert as u32,
                        self.meta.n_expert_used as u32,
                        self.meta.n_ff_exp as u32,
                        self.meta.rms_eps,
                        0,
                        true,
                        self.meta.n_vocab,
                        frspec_arg,
                    );
                    enc2.end_encoding();
                    if step + 1 == draft_k {
                        self.mtp_state
                            .restore_ring_snapshot(cb2, &self.mtp_batch, 0);
                    }
                    cb2.commit();
                    cb2.wait_until_completed();

                    let (ds, qs) = if opts.temperature <= 0.0 {
                        (self.mtp_batch.read_argmax_slot(0), None)
                    } else {
                        let ls = self.mtp_state.read_logits(self.meta.n_vocab);
                        let probs = top_k_top_p_probs(&ls, opts);
                        let tok = sample_from_probs(&probs, rng);
                        (tok, Some(probs))
                    };
                    let stop = self.tokenizer.is_eos(ds);
                    drafts.push((ds, qs));
                    if stop {
                        if step + 1 < draft_k {
                            let cb_rb = self.ctx.queue().new_command_buffer();
                            self.mtp_state
                                .restore_ring_snapshot(cb_rb, &self.mtp_batch, 0);
                            cb_rb.commit();
                            cb_rb.wait_until_completed();
                        }
                        break;
                    }
                    prev_d = ds;
                }
            }
            drafts
        }

        /// Benchmarks a single forward pass at arbitrary context position `pos` (`n_tok = 1..=3`,
        /// using `fast_l1_conc` for `n_tok == 1 && !use_batch_b1`, else `encode_full_40l_forward_batch`).
        pub fn bench_forward_at_pos(
            &mut self,
            pos: u32,
            n_tok: usize,
            use_batch_for_1: bool,
            iters: usize,
        ) -> f64 {
            let toks = [100u32, 200, 300];
            self.batch.write_token_ids(&toks[..n_tok]);
            let mut ts = Vec::with_capacity(iters);
            for it in 0..(iters + 3) {
                let cb = self.ctx.queue().new_command_buffer();
                let enc =
                    cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                if n_tok == 1 && !use_batch_for_1 {
                    self.slots[0].encode_full_40l_forward_fast_ex(
                        &self.ctx,
                        enc,
                        &self.weights_buf,
                        &self.layer_descs,
                        &self.qsa_layers,
                        self.ple_offsets.as_ref(),
                        &self.head,
                        toks[0],
                        pos,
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
                } else {
                    self.slots[0].encode_full_40l_forward_batch(
                        &self.ctx,
                        enc,
                        &self.batch,
                        &self.weights_buf,
                        &self.layer_descs,
                        &self.qsa_layers,
                        self.ple_offsets.as_ref(),
                        &self.head,
                        n_tok,
                        pos,
                        self.meta.rope_sections,
                        self.meta.rope_freq_base,
                        self.meta.indexer_top_k as u32,
                        self.meta.indexer_kpool as u32,
                        self.meta.n_expert as u32,
                        self.meta.n_expert_used as u32,
                        self.meta.rms_eps,
                        n_tok.saturating_sub(1),
                        if n_tok == 1 {
                            BatchLogitsMode::LastOnly
                        } else {
                            BatchLogitsMode::All
                        },
                    );
                }
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                if it >= 3 {
                    ts.push(crate::command_buffer_gpu_seconds(cb) * 1e3);
                }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            ts[ts.len() / 2]
        }

        /// Benchmarks a single `blk.40` MTP draft batch at context position `pos` (`n_tok = 1..=3`).
        pub fn bench_mtp_at_pos(&mut self, pos: u32, n_tok: usize, iters: usize) -> f64 {
            let toks = [200u32, 300, 400];
            self.mtp_batch.write_token_ids(&toks[..n_tok]);
            let mut ts = Vec::with_capacity(iters);
            for it in 0..(iters + 3) {
                let cb = self.ctx.queue().new_command_buffer();
                let enc =
                    cb.compute_command_encoder_with_dispatch_type(MTLDispatchType::Concurrent);
                self.mtp_state.encode_mtp_batch(
                    &self.ctx,
                    enc,
                    &self.mtp_batch,
                    &self.weights_buf,
                    &self.mtp_offsets,
                    &self.head,
                    (&self.mtp_batch.token_ids, 0),
                    (&self.mtp_batch.h_in_batch, 0),
                    (&self.mtp_batch.argmax_out, 0),
                    n_tok,
                    pos,
                    self.meta.rope_sections,
                    self.meta.rope_freq_base,
                    self.meta.indexer_top_k as u32,
                    self.meta.indexer_kpool as u32,
                    self.meta.n_expert as u32,
                    self.meta.n_expert_used as u32,
                    self.meta.n_ff_exp as u32,
                    self.meta.rms_eps,
                    0,
                    true,
                    self.meta.n_vocab,
                );
                enc.end_encoding();
                cb.commit();
                cb.wait_until_completed();
                if it >= 3 {
                    ts.push(crate::command_buffer_gpu_seconds(cb) * 1e3);
                }
            }
            ts.sort_by(|a, b| a.total_cmp(b));
            ts[ts.len() / 2]
        }

        /// Runs batched prefill + optional zero-copy MTP speculative decode (`mtp_draft_k = 0..=5`).
        pub fn generate_with_callback(
            &mut self,
            prompt_tokens: &[u32],
            opts: &GenerateOptions,
            on_token: impl FnMut(u32, &str),
        ) -> Result<GenerateOutput, MetalError> {
            self.generate_with_scope_and_callback(prompt_tokens, opts, None, None, on_token)
        }

        /// Scoped generation using NVMe-backed LCP prefix restore, auto System+Tools anchors,
        /// and pre-`<think>` checkpoint capture.
        pub fn generate_with_scope_and_callback(
            &mut self,
            prompt_tokens: &[u32],
            opts: &GenerateOptions,
            cache_scope: Option<&str>,
            user_anchor_tokens: Option<usize>,
            on_token: impl FnMut(u32, &str),
        ) -> Result<GenerateOutput, MetalError> {
            let anchors = user_anchor_tokens
                .map(|u| {
                    vec![AnchorBoundary {
                        token_offset: u,
                        tier: evon_kv::SgaTier::Default,
                        scope: None,
                        label: "auto-sys".to_string(),
                        pack_id: None,
                        generation: 0,
                    }]
                })
                .unwrap_or_default();
            self.generate_with_anchors_and_callback(
                prompt_tokens,
                opts,
                cache_scope,
                &anchors,
                on_token,
            )
        }

        /// Hierarchical multi-anchor generation with optional Manus `allowed_tools` logit masking
        /// and `HiRadixTree` / Oracle SGA hit & divergence telemetry.
        pub fn generate_with_anchors_and_callback(
            &mut self,
            prompt_tokens: &[u32],
            opts: &GenerateOptions,
            cache_scope: Option<&str>,
            anchors: &[AnchorBoundary],
            mut on_token: impl FnMut(u32, &str),
        ) -> Result<GenerateOutput, MetalError> {
            if opts.presence_penalty != 0.0 {
                return Err(MetalError::Runtime(format!(
                    "coding mode requires presence_penalty == 0.0, got {}",
                    opts.presence_penalty
                )));
            }
            let mut json_automaton = opts
                .json_constraint
                .as_ref()
                .filter(|s| s.is_json())
                .cloned()
                .map(JsonConstraintAutomaton::new);
            let mut tool_mask = opts
                .allowed_tools
                .as_ref()
                .filter(|v| !v.is_empty())
                .cloned()
                .map(AllowedToolsAutomaton::new);
            let ban_tc =
                opts.ban_tool_calls || opts.allowed_tools.as_ref().is_some_and(Vec::is_empty);
            let has_constraint = json_automaton.is_some() || tool_mask.is_some() || ban_tc;
            // Force exact target-only decode when constrained decoding or tool banning runs with
            // stochastic sampling (`temperature > 0.0`). In greedy mode (`temperature <= 0.0`),
            // `FRN-046` runs unified constrained `blk.40` MTP + spaced-aware FSM syntax drafts,
            // verifying every token against exact `pick_constrained` argmax (`LAW-010`).
            let draft_k = if has_constraint && opts.temperature > 0.0 {
                0
            } else {
                opts.mtp_draft_k.min(crate::SNAP_MAX)
            };
            let decode_mode = if draft_k > 0 {
                "target_plus_mtp".to_string()
            } else {
                "target_only".to_string()
            };
            let mut token_sources: Vec<String> =
                Vec::with_capacity(opts.max_tokens.min(crate::MAX_TOKEN_PROVENANCE_ENTRIES));
            let mut token_sources_truncated = false;
            let mut record_source = |src: &str| {
                if token_sources.len() < crate::MAX_TOKEN_PROVENANCE_ENTRIES {
                    token_sources.push(src.to_string());
                } else {
                    token_sources_truncated = true;
                }
            };
            let is_allowed_token = |id: u32,
                                    tok: &Qwen4Tokenizer,
                                    auto: Option<&JsonConstraintAutomaton>,
                                    tmask: Option<&AllowedToolsAutomaton>,
                                    ban_tool_calls: bool|
             -> bool {
                if ban_tool_calls {
                    let sp = tok.special();
                    if id == sp.tool_call_start || id == sp.tool_call_end {
                        return false;
                    }
                    let s = tok.decode_token_bytes(id);
                    if s == b"<tool_call>"
                        || s == b"</tool_call>"
                        || s.windows(11).any(|w| w == b"<tool_call>")
                    {
                        return false;
                    }
                }
                if let Some(tm) = tmask {
                    if tok.is_eos(id) {
                        if !tm.is_accepting() {
                            return false;
                        }
                    } else if !tm.allows_bytes(tok.decode_token_bytes(id)) {
                        return false;
                    }
                }
                if let Some(a) = auto {
                    if tok.is_eos(id) {
                        return a.is_accepting();
                    }
                    if tok.is_special(id) {
                        return false;
                    }
                    return a.allows_bytes(tok.decode_token_bytes(id));
                }
                true
            };
            let pick_constrained = |logits: &[f32],
                                    opts: &GenerateOptions,
                                    rng: &mut u64,
                                    tok: &Qwen4Tokenizer,
                                    auto: Option<&JsonConstraintAutomaton>,
                                    tmask: Option<&AllowedToolsAutomaton>,
                                    ban_tool_calls: bool|
             -> u32 {
                let is_allowed = |id: u32| is_allowed_token(id, tok, auto, tmask, ban_tool_calls);
                if auto.is_none() && tmask.is_none() && !ban_tool_calls {
                    return sample_token(logits, opts, rng);
                }
                // Fast path: check top-64 highest logits first (99.9%+ hit rate, <0.05 ms).
                let mut top: Vec<(u32, f32)> = Vec::with_capacity(65);
                for (idx, &v) in logits.iter().enumerate() {
                    if !v.is_finite() {
                        continue;
                    }
                    if top.len() < 64 || v > top.last().map_or(f32::NEG_INFINITY, |x| x.1) {
                        top.push((idx as u32, v));
                        top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                        if top.len() > 64 {
                            top.pop();
                        }
                    }
                }
                if opts.temperature <= 0.0 {
                    for &(id, _) in &top {
                        if is_allowed(id) {
                            return id;
                        }
                    }
                } else {
                    let mut masked: Vec<(u32, f32)> = top
                        .iter()
                        .copied()
                        .filter(|&(id, _)| is_allowed(id))
                        .collect();
                    if !masked.is_empty() {
                        let k = if opts.top_k > 0 {
                            opts.top_k.min(masked.len())
                        } else {
                            masked.len()
                        };
                        masked.truncate(k);
                        let max_l = masked[0].1;
                        let inv_t = 1.0 / opts.temperature.max(1e-6);
                        let mut sum = 0.0f32;
                        for &mut (_, ref mut v) in &mut masked {
                            *v = ((*v - max_l) * inv_t).exp();
                            sum += *v;
                        }
                        if sum > 0.0 {
                            let r = xorshift64(rng) * sum;
                            let mut acc = 0.0f32;
                            for &(id, p) in &masked {
                                acc += p;
                                if r <= acc {
                                    return id;
                                }
                            }
                        }
                        return masked[0].0;
                    }
                }
                // Exhaustive fallback scan across full vocab if all top-64 tokens were masked.
                let mut best_id = None;
                let mut best_v = f32::NEG_INFINITY;
                for (idx, &v) in logits.iter().enumerate() {
                    let id = idx as u32;
                    if v > best_v && is_allowed(id) {
                        best_v = v;
                        best_id = Some(id);
                    }
                }
                best_id.unwrap_or_else(|| tok.eos_token_id())
            };
            if opts.temperature <= 0.0 && draft_k > 0 {
                self.reset_frspec_shortlist(prompt_tokens);
            }
            let pf =
                self.prefill_tokens_with_anchors(prompt_tokens, draft_k > 0, cache_scope, anchors)?;
            let mut rng = opts.seed.unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(42)
            });

            let mut generated = Vec::with_capacity(opts.max_tokens.min(4096));
            let mut raw_bytes = Vec::new();
            let mut emitted_len = 0usize;
            let mut finish_reason = "length".to_string();
            let mut mtp_drafted = 0usize;
            let mut mtp_accepted = 0usize;
            let mut reasoning_sampler = opts.reasoning_budget.map(|budget| {
                let start_seq: Vec<i32> = self
                    .tokenizer
                    .encode("<think>", true)
                    .into_iter()
                    .map(|t| t as i32)
                    .collect();
                let end_seq: Vec<i32> = self
                    .tokenizer
                    .encode("</think>", true)
                    .into_iter()
                    .map(|t| t as i32)
                    .collect();
                let forced: Vec<i32> = self
                    .tokenizer
                    .encode(
                        "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n",
                        true,
                    )
                    .into_iter()
                    .map(|t| t as i32)
                    .collect();
                let mut rs = ReasoningBudgetSampler::new(start_seq, end_seq, forced, budget);
                let tail_start = prompt_tokens.len().saturating_sub(16);
                for &pt in &prompt_tokens[tail_start..] {
                    rs.accept(pt as i32, true);
                }
                rs
            });
            let format_stop = |rs: &Option<ReasoningBudgetSampler>| {
                rs.as_ref().and_then(|s| {
                    s.last_stop_reason().map(|r| match r {
                        StopReason::BudgetExhausted => "budget_exhausted".to_string(),
                        StopReason::RepetitionLoop8Gram => "repetition_loop_8gram".to_string(),
                    })
                })
            };
            if opts.max_tokens == 0 {
                return Ok(GenerateOutput {
                    token_ids: generated,
                    text: String::new(),
                    prompt_tokens: pf.n_tokens,
                    cached_prompt_tokens: pf.cached_prompt_tokens,
                    completion_tokens: 0,
                    ttft_ms: pf.prefill_ms,
                    prefill_tok_s: pf.prefill_tok_s,
                    decode_ms: 0.0,
                    decode_tok_s: 0.0,
                    mtp_drafted: 0,
                    mtp_accepted: 0,
                    finish_reason,
                    reasoning_stop_reason: format_stop(&reasoning_sampler),
                    phys_footprint_gib: phys_footprint_gib(),
                    decode_mode,
                    token_sources,
                    token_sources_truncated,
                    cache_hit_tier: pf.cache_hit_tier,
                    matched_checkpoint_label: pf.matched_checkpoint_label,
                    diverged_at_token: pf.diverged_at_token,
                    nearest_candidate_id: pf.nearest_candidate_id,
                });
            }

            let mut first_tok = pick_constrained(
                &pf.logits,
                opts,
                &mut rng,
                &self.tokenizer,
                json_automaton.as_ref(),
                tool_mask.as_ref(),
                ban_tc,
            );
            if let Some(rs) = reasoning_sampler.as_ref() {
                if let Some(ft) = rs.next_forced_token() {
                    first_tok = ft as u32;
                }
            }
            if self.tokenizer.is_eos(first_tok) {
                return Ok(GenerateOutput {
                    token_ids: generated,
                    text: String::new(),
                    prompt_tokens: pf.n_tokens,
                    cached_prompt_tokens: pf.cached_prompt_tokens,
                    completion_tokens: 0,
                    ttft_ms: pf.prefill_ms,
                    prefill_tok_s: pf.prefill_tok_s,
                    decode_ms: 0.0,
                    decode_tok_s: 0.0,
                    mtp_drafted: 0,
                    mtp_accepted: 0,
                    finish_reason: "stop".into(),
                    reasoning_stop_reason: format_stop(&reasoning_sampler),
                    phys_footprint_gib: phys_footprint_gib(),
                    decode_mode,
                    token_sources,
                    token_sources_truncated,
                    cache_hit_tier: pf.cache_hit_tier,
                    matched_checkpoint_label: pf.matched_checkpoint_label,
                    diverged_at_token: pf.diverged_at_token,
                    nearest_candidate_id: pf.nearest_candidate_id,
                });
            }
            generated.push(first_tok);
            record_source(
                if reasoning_sampler
                    .as_ref()
                    .and_then(ReasoningBudgetSampler::next_forced_token)
                    .is_some()
                {
                    "forced"
                } else {
                    "target"
                },
            );
            if let Some(a) = json_automaton.as_mut() {
                a.push_bytes(self.tokenizer.decode_token_bytes(first_tok));
            }
            if let Some(tm) = tool_mask.as_mut() {
                tm.push_bytes(self.tokenizer.decode_token_bytes(first_tok));
            }
            self.record_frspec_token(first_tok);
            self.emit_token(first_tok, &mut raw_bytes, &mut emitted_len, &mut on_token);
            if let Some(rs) = reasoning_sampler.as_mut() {
                let utf8_ok = std::str::from_utf8(&raw_bytes).is_ok();
                rs.accept(first_tok as i32, utf8_ok);
            }
            let mut last_tok = first_tok;

            let decode_start = Instant::now();
            if draft_k == 0
                || self.seq_pos + 1 >= self.max_ctx
                || generated.len() >= opts.max_tokens
            {
                while generated.len() < opts.max_tokens && self.seq_pos + 1 < self.max_ctx {
                    let forced_tok = reasoning_sampler
                        .as_ref()
                        .and_then(ReasoningBudgetSampler::next_forced_token)
                        .map(|t| t as u32);
                    let next_tok = if let Some(ft) = forced_tok {
                        let _ = self.decode_token_argmax(last_tok)?;
                        ft
                    } else if has_constraint {
                        let logits = self.decode_token(last_tok)?;
                        pick_constrained(
                            &logits,
                            opts,
                            &mut rng,
                            &self.tokenizer,
                            json_automaton.as_ref(),
                            tool_mask.as_ref(),
                            ban_tc,
                        )
                    } else if opts.temperature <= 0.0 {
                        self.decode_token_argmax(last_tok)?
                    } else {
                        let logits = self.decode_token(last_tok)?;
                        sample_token(&logits, opts, &mut rng)
                    };
                    if self.tokenizer.is_eos(next_tok) {
                        finish_reason = "stop".to_string();
                        break;
                    }
                    generated.push(next_tok);
                    record_source(if forced_tok.is_some() {
                        "forced"
                    } else {
                        "target"
                    });
                    if let Some(a) = json_automaton.as_mut() {
                        a.push_bytes(self.tokenizer.decode_token_bytes(next_tok));
                    }
                    if let Some(tm) = tool_mask.as_mut() {
                        tm.push_bytes(self.tokenizer.decode_token_bytes(next_tok));
                    }
                    self.emit_token(next_tok, &mut raw_bytes, &mut emitted_len, &mut on_token);
                    if !opts.stop_sequences.is_empty() {
                        let cur = String::from_utf8_lossy(&raw_bytes);
                        if opts
                            .stop_sequences
                            .iter()
                            .any(|s| !s.is_empty() && cur.ends_with(s))
                        {
                            finish_reason = "stop".to_string();
                            break;
                        }
                    }
                    if let Some(rs) = reasoning_sampler.as_mut() {
                        let utf8_ok = std::str::from_utf8(&raw_bytes).is_ok();
                        rs.accept(next_tok as i32, utf8_ok);
                    }
                    last_tok = next_tok;
                }
            } else {
                let mut cur_k = if opts.adaptive_mtp && draft_k >= 2 {
                    2.min(draft_k)
                } else {
                    draft_k
                };
                let mut full_acc_streak = 0u32;
                let mut pending_rb: Option<metal::CommandBuffer> = None;
                let mut ver_toks: Vec<u32> = Vec::with_capacity(crate::SNAP_MAX + 1);
                let mut hit_stop_seq = false;

                let loop_res: Result<(), MetalError> = (|| {
                    while generated.len() < opts.max_tokens && self.seq_pos + 1 < self.max_ctx {
                        let remaining = opts.max_tokens - generated.len();
                        let forcing_now = reasoning_sampler
                            .as_ref()
                            .and_then(ReasoningBudgetSampler::next_forced_token)
                            .map(|t| t as u32);
                        let max_k_here = cur_k
                            .min(remaining.saturating_sub(1))
                            .min(self.max_ctx.saturating_sub(self.seq_pos + 2));

                        if forcing_now.is_some()
                            || max_k_here == 0
                            || (self.mtp_pos == 0 && self.seq_pos < 2)
                        {
                            // Single-token target step via batch path (keeps h_out_ring[0] valid)
                            let p = self.seq_pos;
                            self.ensure_slot_writable_pages(0, p, p + 1)?;
                            self.slot_histories[0].push(last_tok as i32);
                            self.batch.write_token_ids(&[last_tok]);
                            let pe = self.gather_ple(p)?;
                            self.batch.write_ple_emb(0, &pe);
                            let cb = self.ctx.queue().new_command_buffer();
                            let enc = cb.compute_command_encoder_with_dispatch_type(
                                MTLDispatchType::Concurrent,
                            );
                            let pt_buf = self.slots[0].page_table.clone();
                            let paged_arg = self.paged_kv.as_ref().map(|p| (p, pt_buf.as_ref()));
                            self.slots[0].encode_full_40l_forward_batch_paged(
                                &self.ctx,
                                enc,
                                &self.batch,
                                &self.weights_buf,
                                &self.layer_descs,
                                &self.qsa_layers,
                                self.ple_offsets.as_ref(),
                                &self.head,
                                1,
                                p as u32,
                                self.meta.rope_sections,
                                self.meta.rope_freq_base,
                                self.meta.indexer_top_k as u32,
                                self.meta.indexer_kpool as u32,
                                self.meta.n_expert as u32,
                                self.meta.n_expert_used as u32,
                                self.meta.rms_eps,
                                0,
                                BatchLogitsMode::LastOnly,
                                0,
                                false,
                                false,
                                paged_arg,
                            );
                            enc.end_encoding();
                            cb.commit();
                            cb.wait_until_completed();
                            ensure_cb_completed(cb, "generate_single_step")?;
                            if let Some(rb) = pending_rb.take() {
                                ensure_cb_completed(&rb, "rollback_async")?;
                            }
                            self.flush_mtp_sync_chunks(BATCH_MAX - crate::SNAP_MAX - 1);
                            self.mtp_sync_toks.push(last_tok);
                            self.mtp_sync_h.extend_from_slice(
                                self.batch.h_out_slot_slice(self.batch.batch_cap),
                            );
                            self.copy_h_slot_to_prev(0);
                            self.seq_pos = p + 1;
                            let next_tok = if let Some(ft) = forcing_now {
                                ft
                            } else if has_constraint {
                                if opts.temperature <= 0.0 {
                                    let raw = self.batch.read_argmax_slot(0);
                                    if is_allowed_token(
                                        raw,
                                        &self.tokenizer,
                                        json_automaton.as_ref(),
                                        tool_mask.as_ref(),
                                        ban_tc,
                                    ) {
                                        raw
                                    } else {
                                        pick_constrained(
                                            self.batch.logits_slot_slice(0),
                                            opts,
                                            &mut rng,
                                            &self.tokenizer,
                                            json_automaton.as_ref(),
                                            tool_mask.as_ref(),
                                            ban_tc,
                                        )
                                    }
                                } else {
                                    pick_constrained(
                                        self.batch.logits_slot_slice(0),
                                        opts,
                                        &mut rng,
                                        &self.tokenizer,
                                        json_automaton.as_ref(),
                                        tool_mask.as_ref(),
                                        ban_tc,
                                    )
                                }
                            } else if opts.temperature <= 0.0 {
                                self.batch.read_argmax_slot(0)
                            } else {
                                let logits = self.batch.read_logits_slot(0);
                                sample_token(&logits, opts, &mut rng)
                            };
                            if self.tokenizer.is_eos(next_tok) {
                                finish_reason = "stop".to_string();
                                break;
                            }
                            generated.push(next_tok);
                            record_source(if forcing_now.is_some() {
                                "forced"
                            } else {
                                "target"
                            });
                            if let Some(a) = json_automaton.as_mut() {
                                a.push_bytes(self.tokenizer.decode_token_bytes(next_tok));
                            }
                            if let Some(tm) = tool_mask.as_mut() {
                                tm.push_bytes(self.tokenizer.decode_token_bytes(next_tok));
                            }
                            self.record_frspec_token(next_tok);
                            self.emit_token(
                                next_tok,
                                &mut raw_bytes,
                                &mut emitted_len,
                                &mut on_token,
                            );
                            if !opts.stop_sequences.is_empty() {
                                let cur = String::from_utf8_lossy(&raw_bytes);
                                if opts
                                    .stop_sequences
                                    .iter()
                                    .any(|s| !s.is_empty() && cur.ends_with(s))
                                {
                                    finish_reason = "stop".to_string();
                                    break;
                                }
                            }
                            if let Some(rs) = reasoning_sampler.as_mut() {
                                let utf8_ok = std::str::from_utf8(&raw_bytes).is_ok();
                                rs.accept(next_tok as i32, utf8_ok);
                            }
                            last_tok = next_tok;
                            continue;
                        }

                        // 1. Draft via spaced-aware canonical FSM (FRN-046, 0.00 ms GPU) when
                        //    >= 2 valid syntax tokens are available in greedy strict json_schema
                        //    mode; otherwise draft via blk.40 MTP (syncing any deferred backlog).
                        let mut cpu_fsm_drafts: Vec<u32> = Vec::new();
                        if opts.temperature <= 0.0 && self.live_h_prev_valid {
                            if let Some(a) = json_automaton.as_ref() {
                                let max_k_json = draft_k
                                    .min(remaining.saturating_sub(1))
                                    .min(self.max_ctx.saturating_sub(self.seq_pos + 2));
                                if max_k_json >= 2 {
                                    let cand_bytes = a.propose_canonical_literal_bytes(64);
                                    if !cand_bytes.is_empty() {
                                        if let Ok(cand_str) = std::str::from_utf8(&cand_bytes) {
                                            let encoded = self.tokenizer.encode(cand_str, false);
                                            let mut probe_a = a.clone();
                                            let mut consumed = 0usize;
                                            for tok_id in encoded {
                                                if cpu_fsm_drafts.len() >= max_k_json {
                                                    break;
                                                }
                                                if self.tokenizer.is_special(tok_id)
                                                    || self.tokenizer.is_eos(tok_id)
                                                {
                                                    break;
                                                }
                                                let tb = self.tokenizer.decode_token_bytes(tok_id);
                                                if tb.is_empty()
                                                    || consumed + tb.len() > cand_bytes.len()
                                                    || &cand_bytes[consumed..consumed + tb.len()]
                                                        != tb
                                                {
                                                    break;
                                                }
                                                if ban_tc
                                                    && (tb == b"<tool_call>"
                                                        || tb == b"</tool_call>"
                                                        || tb
                                                            .windows(11)
                                                            .any(|w| w == b"<tool_call>"))
                                                {
                                                    break;
                                                }
                                                if !probe_a.allows_bytes(tb) {
                                                    break;
                                                }
                                                probe_a.push_bytes(tb);
                                                consumed += tb.len();
                                                cpu_fsm_drafts.push(tok_id);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        let (drafts, used_cpu_draft): (DraftList, bool) =
                            if cpu_fsm_drafts.len() >= 2 {
                                (
                                    cpu_fsm_drafts.into_iter().map(|t| (t, None)).collect(),
                                    true,
                                )
                            } else {
                                (
                                    self.run_mtp_drafts(last_tok, max_k_here, opts, &mut rng),
                                    false,
                                )
                            };
                        let k_eff = drafts.len();
                        mtp_drafted += k_eff;

                        // 2. Verify `[last_tok, d_0, .., d_{k_eff-1}]` in ONE batched target forward
                        self.live_h_prev_valid = false;
                        let p = self.seq_pos;
                        let n_ver = k_eff + 1;
                        self.ensure_slot_writable_pages(0, p, p + n_ver)?;
                        ver_toks.clear();
                        ver_toks.push(last_tok);
                        for &(dt, _) in &drafts {
                            ver_toks.push(dt);
                        }
                        self.slot_histories[0].extend(ver_toks.iter().map(|&t| t as i32));
                        self.batch.write_token_ids(&ver_toks);
                        let ple_batch = self.gather_ple_batch_slot0(p, n_ver)?;
                        for (i, pe) in ple_batch.iter().enumerate() {
                            self.batch.write_ple_emb(i, pe);
                        }
                        let cb = self.ctx.queue().new_command_buffer();
                        let enc = cb.compute_command_encoder_with_dispatch_type(
                            MTLDispatchType::Concurrent,
                        );
                        let pt_buf = self.slots[0].page_table.clone();
                        let paged_arg = self.paged_kv.as_ref().map(|p| (p, pt_buf.as_ref()));
                        self.slots[0].encode_full_40l_forward_batch_paged(
                            &self.ctx,
                            enc,
                            &self.batch,
                            &self.weights_buf,
                            &self.layer_descs,
                            &self.qsa_layers,
                            self.ple_offsets.as_ref(),
                            &self.head,
                            n_ver,
                            p as u32,
                            self.meta.rope_sections,
                            self.meta.rope_freq_base,
                            self.meta.indexer_top_k as u32,
                            self.meta.indexer_kpool as u32,
                            self.meta.n_expert as u32,
                            self.meta.n_expert_used as u32,
                            self.meta.rms_eps,
                            k_eff,
                            BatchLogitsMode::All,
                            0,
                            false,
                            false,
                            paged_arg,
                        );
                        enc.end_encoding();
                        cb.commit();
                        cb.wait_until_completed();
                        ensure_cb_completed(cb, "generate_mtp_verify")?;
                        if let Some(rb) = pending_rb.take() {
                            ensure_cb_completed(&rb, "rollback_async")?;
                        }

                        // 3. Exact greedy or lossless rejection sampling verification
                        let mut n_acc = 0usize;
                        let mut hit_eos = false;
                        let mut next_tok = 0u32;
                        let mut rejected = false;
                        for (i, (draft_tok, q_opt)) in drafts.iter().enumerate() {
                            if opts.temperature <= 0.0 {
                                let target_tok = if has_constraint {
                                    let raw = self.batch.read_argmax_slot(i);
                                    if is_allowed_token(
                                        raw,
                                        &self.tokenizer,
                                        json_automaton.as_ref(),
                                        tool_mask.as_ref(),
                                        ban_tc,
                                    ) {
                                        raw
                                    } else {
                                        pick_constrained(
                                            self.batch.logits_slot_slice(i),
                                            opts,
                                            &mut rng,
                                            &self.tokenizer,
                                            json_automaton.as_ref(),
                                            tool_mask.as_ref(),
                                            ban_tc,
                                        )
                                    }
                                } else {
                                    self.batch.read_argmax_slot(i)
                                };
                                if *draft_tok == target_tok {
                                    n_acc += 1;
                                    mtp_accepted += 1;
                                    if self.tokenizer.is_eos(*draft_tok) {
                                        hit_eos = true;
                                        break;
                                    }
                                    generated.push(*draft_tok);
                                    record_source("draft");
                                    if let Some(a) = json_automaton.as_mut() {
                                        a.push_bytes(self.tokenizer.decode_token_bytes(*draft_tok));
                                    }
                                    if let Some(tm) = tool_mask.as_mut() {
                                        tm.push_bytes(
                                            self.tokenizer.decode_token_bytes(*draft_tok),
                                        );
                                    }
                                    self.emit_token(
                                        *draft_tok,
                                        &mut raw_bytes,
                                        &mut emitted_len,
                                        &mut on_token,
                                    );
                                    if !opts.stop_sequences.is_empty() {
                                        let cur = String::from_utf8_lossy(&raw_bytes);
                                        if opts
                                            .stop_sequences
                                            .iter()
                                            .any(|s| !s.is_empty() && cur.ends_with(s))
                                        {
                                            hit_stop_seq = true;
                                            break;
                                        }
                                    }
                                    if let Some(rs) = reasoning_sampler.as_mut() {
                                        let utf8_ok = std::str::from_utf8(&raw_bytes).is_ok();
                                        rs.accept(*draft_tok as i32, utf8_ok);
                                        if let Some(ft) = rs.next_forced_token() {
                                            next_tok = ft as u32;
                                            rejected = true;
                                            break;
                                        }
                                    }
                                } else {
                                    next_tok = target_tok;
                                    rejected = true;
                                    break;
                                }
                            } else {
                                let t_logits = self.batch.read_logits_slot(i);
                                let p_probs = top_k_top_p_probs(&t_logits, opts);
                                let q_probs = q_opt.as_deref().unwrap_or(&[]);
                                let pv = lookup_prob(&p_probs, *draft_tok);
                                let qv = lookup_prob(q_probs, *draft_tok);
                                let ratio = if qv > 0.0 { (pv / qv).min(1.0) } else { 0.0 };
                                if xorshift64(&mut rng) < ratio {
                                    n_acc += 1;
                                    mtp_accepted += 1;
                                    if self.tokenizer.is_eos(*draft_tok) {
                                        hit_eos = true;
                                        break;
                                    }
                                    generated.push(*draft_tok);
                                    record_source("draft");
                                    self.emit_token(
                                        *draft_tok,
                                        &mut raw_bytes,
                                        &mut emitted_len,
                                        &mut on_token,
                                    );
                                    if let Some(rs) = reasoning_sampler.as_mut() {
                                        let utf8_ok = std::str::from_utf8(&raw_bytes).is_ok();
                                        rs.accept(*draft_tok as i32, utf8_ok);
                                        if let Some(ft) = rs.next_forced_token() {
                                            next_tok = ft as u32;
                                            rejected = true;
                                            break;
                                        }
                                    }
                                } else {
                                    next_tok = sample_residual(&p_probs, q_probs, &mut rng);
                                    rejected = true;
                                    break;
                                }
                            }
                        }

                        if hit_eos || hit_stop_seq {
                            let n_keep = if hit_eos {
                                n_acc.saturating_sub(1)
                            } else {
                                n_acc
                            };
                            if n_keep < k_eff {
                                let cb_rb = self.ctx.queue().new_command_buffer();
                                self.slots[0].restore_batch_snapshot(cb_rb, &self.batch, n_keep);
                                cb_rb.commit();
                                cb_rb.wait_until_completed();
                                ensure_cb_completed(cb_rb, "rollback_eos")?;
                            }
                            self.slot_histories[0].truncate(p + n_keep + 1);
                            self.seq_pos = p + n_keep + 1;
                            if used_cpu_draft {
                                self.flush_mtp_sync_chunks(BATCH_MAX - crate::SNAP_MAX - 1);
                                self.mtp_sync_toks.push(last_tok);
                                self.mtp_sync_h.extend_from_slice(
                                    self.batch.h_out_slot_slice(self.batch.batch_cap),
                                );
                            }
                            for (i, &(draft_tok, _)) in drafts.iter().enumerate().take(n_keep) {
                                self.mtp_sync_toks.push(draft_tok);
                                self.mtp_sync_h
                                    .extend_from_slice(self.batch.h_out_slot_slice(i));
                            }
                            self.copy_h_slot_to_prev(n_keep);
                            self.live_h_prev_valid = true;
                            finish_reason = "stop".to_string();
                            break;
                        }

                        if !rejected && n_acc == k_eff {
                            next_tok = if has_constraint {
                                if opts.temperature <= 0.0 {
                                    let raw = self.batch.read_argmax_slot(k_eff);
                                    if is_allowed_token(
                                        raw,
                                        &self.tokenizer,
                                        json_automaton.as_ref(),
                                        tool_mask.as_ref(),
                                        ban_tc,
                                    ) {
                                        raw
                                    } else {
                                        pick_constrained(
                                            self.batch.logits_slot_slice(k_eff),
                                            opts,
                                            &mut rng,
                                            &self.tokenizer,
                                            json_automaton.as_ref(),
                                            tool_mask.as_ref(),
                                            ban_tc,
                                        )
                                    }
                                } else {
                                    pick_constrained(
                                        self.batch.logits_slot_slice(k_eff),
                                        opts,
                                        &mut rng,
                                        &self.tokenizer,
                                        json_automaton.as_ref(),
                                        tool_mask.as_ref(),
                                        ban_tc,
                                    )
                                }
                            } else if opts.temperature <= 0.0 {
                                self.batch.read_argmax_slot(k_eff)
                            } else {
                                let bonus_logits = self.batch.read_logits_slot(k_eff);
                                sample_token(&bonus_logits, opts, &mut rng)
                            };
                        }
                        if let Some(rs) = reasoning_sampler.as_ref() {
                            if let Some(ft) = rs.next_forced_token() {
                                next_tok = ft as u32;
                            }
                        }

                        // 4. Async mid-loop rollback enqueue (FIFO-ordered before next target verify;
                        //    checked after next CB wait and drained unconditionally on all loop exits).
                        if n_acc < k_eff {
                            let cb_rb = self.ctx.queue().new_command_buffer();
                            self.slots[0].restore_batch_snapshot(cb_rb, &self.batch, n_acc);
                            cb_rb.commit();
                            pending_rb = Some(cb_rb.to_owned());
                        }

                        if !used_cpu_draft && opts.adaptive_mtp && draft_k >= 2 {
                            // Lossless AIMD adaptive MTP draft width controller (`1..=draft_k`, exact v0.1.18 schedule):
                            // starts at `k=2`, ramps `+1` on full acceptance (2-streak from `k=1`),
                            // drops immediately to `1` on 0 accept or `n_acc.min(cur_k - 1)` on partial miss.
                            if n_acc == 0 {
                                cur_k = 1;
                                full_acc_streak = 0;
                            } else if n_acc < k_eff {
                                full_acc_streak = 0;
                                cur_k = n_acc.min(cur_k.saturating_sub(1)).max(1);
                            } else {
                                full_acc_streak += 1;
                                let need = if cur_k == 1 { 2 } else { 1 };
                                if cur_k < draft_k && full_acc_streak >= need {
                                    cur_k += 1;
                                    full_acc_streak = 0;
                                }
                            }
                        }

                        // Truncate slot history to exact committed prefix `[0 .. p + n_acc + 1]`
                        self.slot_histories[0].truncate(p + n_acc + 1);
                        self.seq_pos = p + n_acc + 1;

                        // Record deferred blk.40 sync tokens bounded <= BATCH_MAX (4.0 MiB).
                        if used_cpu_draft {
                            self.flush_mtp_sync_chunks(BATCH_MAX - crate::SNAP_MAX - 1);
                            self.mtp_sync_toks.push(last_tok);
                            self.mtp_sync_h.extend_from_slice(
                                self.batch.h_out_slot_slice(self.batch.batch_cap),
                            );
                        }
                        for (i, &(draft_tok, _)) in drafts.iter().enumerate().take(n_acc) {
                            self.mtp_sync_toks.push(draft_tok);
                            self.mtp_sync_h
                                .extend_from_slice(self.batch.h_out_slot_slice(i));
                        }
                        self.copy_h_slot_to_prev(n_acc);
                        self.live_h_prev_valid = true;

                        if self.tokenizer.is_eos(next_tok) {
                            finish_reason = "stop".to_string();
                            break;
                        }
                        if generated.len() < opts.max_tokens {
                            generated.push(next_tok);
                            record_source(if forcing_now.is_some() {
                                "forced"
                            } else {
                                "target"
                            });
                            if let Some(a) = json_automaton.as_mut() {
                                a.push_bytes(self.tokenizer.decode_token_bytes(next_tok));
                            }
                            if let Some(tm) = tool_mask.as_mut() {
                                tm.push_bytes(self.tokenizer.decode_token_bytes(next_tok));
                            }
                            self.record_frspec_token(next_tok);
                            self.emit_token(
                                next_tok,
                                &mut raw_bytes,
                                &mut emitted_len,
                                &mut on_token,
                            );
                            if !opts.stop_sequences.is_empty() {
                                let cur = String::from_utf8_lossy(&raw_bytes);
                                if opts
                                    .stop_sequences
                                    .iter()
                                    .any(|s| !s.is_empty() && cur.ends_with(s))
                                {
                                    finish_reason = "stop".to_string();
                                    break;
                                }
                            }
                            if let Some(rs) = reasoning_sampler.as_mut() {
                                let utf8_ok = std::str::from_utf8(&raw_bytes).is_ok();
                                rs.accept(next_tok as i32, utf8_ok);
                            }
                            last_tok = next_tok;
                        }
                    }
                    Ok(())
                })();

                // Mandatory exit drain on ALL exit paths (EOS, max_tokens, max_ctx, Err; F-02).
                // Drain unconditionally before returning, but propagate primary loop_res first
                // so verify/MTP errors are never masked by rollback drain errors (AUD-029-B1 FLAW-06).
                let rb_res = if let Some(rb) = pending_rb.take() {
                    rb.wait_until_completed();
                    ensure_cb_completed(&rb, "rollback_async_drain")
                } else {
                    Ok(())
                };
                loop_res?;
                rb_res?;
            }

            let decode_ms = decode_start.elapsed().as_secs_f64() * 1e3;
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
                cached_prompt_tokens: pf.cached_prompt_tokens,
                completion_tokens: generated.len(),
                ttft_ms: pf.prefill_ms,
                prefill_tok_s: pf.prefill_tok_s,
                decode_ms,
                decode_tok_s,
                mtp_drafted,
                mtp_accepted,
                finish_reason,
                reasoning_stop_reason: format_stop(&reasoning_sampler),
                phys_footprint_gib: phys_footprint_gib(),
                decode_mode,
                token_sources,
                token_sources_truncated,
                cache_hit_tier: pf.cache_hit_tier,
                matched_checkpoint_label: pf.matched_checkpoint_label,
                diverged_at_token: pf.diverged_at_token,
                nearest_candidate_id: pf.nearest_candidate_id,
            })
        }
    }
}

#[cfg(target_os = "macos")]
pub use macos::Qwen4NativeEngine;
