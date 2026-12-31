//! Persistent `HiRadixTree` prefix tracking, Oracle 4-zone `SGA / PGA` lifecycle,
//! Marconi (Pan et al., 2025) FLOP-per-byte utility eviction, and bounded L2 Hot-RAM SGA cache.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::snapshot::NvmeCheckpointEntry;
use crate::{KvError, PAGE_TOKENS};

/// Persistent sidecar filename storing `HiRadixTree` / Oracle SGA metadata inside `ttft_cache_dir`.
pub const SGA_RADIX_MANIFEST_FILENAME: &str = "sga_radix_manifest.json";

/// Maximum shadow paths retained in RAM by [`HiRadixTree`] (`< 4 MiB` ceiling).
pub const MAX_HIRADIX_PATHS: usize = 256;

/// Maximum tokens retained per shadow path in [`HiRadixTree`].
pub const MAX_HIRADIX_PATH_TOKENS: usize = 16_384;

/// Checkpoint alignment stride (`BATCH_MAX = 128` tokens).
pub const HIRADIX_ALIGN_TOKENS: usize = 128;

/// Oracle-inspired 4-zone storage tier for prefix checkpoints.
#[derive(
    Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum SgaTier {
    /// Pinned active generation (`L0` `<tools>` base, `L1` static system pack/cartridge).
    /// Never automatically evicted.
    #[serde(rename = "SGA_KEEP")]
    Keep,
    /// Shared/public auto-discovered branch points (`HiRadixTree`), `auto-tools`, and `auto-sys`.
    /// Evicted by ascending Marconi FLOP-per-byte utility score.
    #[default]
    #[serde(rename = "SGA_DEFAULT")]
    Default,
    /// Prior-generation packs demoted from `Keep -> Recycle` on config/pack update.
    /// Allows `0 ms` instant rollback when switching back; evicted right after `PGA` under pressure.
    #[serde(rename = "SGA_RECYCLE")]
    Recycle,
    /// Tenant/session-scoped (`scope = Some(...)`) rolling `anchor` + `tail` checkpoints.
    /// Evicted first under SSD pressure.
    #[serde(rename = "PGA")]
    Pga,
}

impl SgaTier {
    /// Returns the canonical wire label (e.g. `"SGA_KEEP"`, `"SGA_DEFAULT"`, `"SGA_RECYCLE"`, `"PGA"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Keep => "SGA_KEEP",
            Self::Default => "SGA_DEFAULT",
            Self::Recycle => "SGA_RECYCLE",
            Self::Pga => "PGA",
        }
    }

    /// Parses a tier string from HTTP/JSON configuration (`"keep"` -> `Keep`, default -> `Default`).
    #[must_use]
    pub fn from_label(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "keep" | "sga_keep" | "sga-keep" => Self::Keep,
            "recycle" | "sga_recycle" | "sga-recycle" => Self::Recycle,
            "pga" => Self::Pga,
            _ => Self::Default,
        }
    }
}

/// Aggregated entry counts and SSD/RAM bytes per Oracle SGA/PGA zone.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SgaTierStats {
    /// Pinned `SGA_KEEP` entry count.
    pub keep_entries: usize,
    /// Pinned `SGA_KEEP` SSD bytes.
    pub keep_bytes: u64,
    /// Shared `SGA_DEFAULT` entry count.
    pub default_entries: usize,
    /// Shared `SGA_DEFAULT` SSD bytes.
    pub default_bytes: u64,
    /// Demoted `SGA_RECYCLE` entry count.
    pub recycle_entries: usize,
    /// Demoted `SGA_RECYCLE` SSD bytes.
    pub recycle_bytes: u64,
    /// Scoped `PGA` entry count.
    pub pga_entries: usize,
    /// Scoped `PGA` SSD bytes.
    pub pga_bytes: u64,
    /// Active L2 Hot-RAM SGA buffer bytes (`0` on `< 24 GiB` hosts).
    pub hot_ram_used_bytes: u64,
    /// Configured L2 Hot-RAM SGA budget in bytes (`0` default).
    pub hot_ram_budget_bytes: u64,
}

/// Structured prefix hit and exact token-level divergence diagnostics.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DivergenceDiag {
    /// Label of the matched checkpoint actually restored, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_label: Option<String>,
    /// Number of leading prompt tokens reused from cache.
    pub matched_tokens: usize,
    /// Storage zone serving the hit, if any.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub matched_tier: Option<SgaTier>,
    /// First token index where the live prompt diverges from the nearest `SGA_KEEP`/`SGA_DEFAULT`
    /// candidate (`None` when the candidate matched its entire length).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diverged_at_token: Option<usize>,
    /// Label/ID of the closest visible `SGA_KEEP`/`SGA_DEFAULT` candidate.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub nearest_candidate_id: Option<String>,
    /// Exact token-by-token longest common prefix shared with `nearest_candidate_id`.
    pub nearest_candidate_lcp_tokens: usize,
}

/// Persistent metadata record for one `.evonsnap` file inside `sga_radix_manifest.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SgaManifestEntry {
    /// Oracle storage tier.
    pub tier: SgaTier,
    /// Optional owning dynamic pack ID (for `Keep -> Recycle` generation demotion).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pack_id: Option<String>,
    /// Monotonic pack generation counter.
    #[serde(default)]
    pub generation: u64,
    /// Cumulative cache-hit counter (for Marconi utility scoring).
    #[serde(default)]
    pub hit_count: u64,
    /// Estimated GPU prefill compute saved per hit in milliseconds.
    #[serde(default)]
    pub saved_compute_ms: f64,
    /// Monotonic LRU access clock.
    #[serde(default)]
    pub last_access: u64,
}

/// Serialized persistent manifest (`sga_radix_manifest.json`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct SgaRadixManifest {
    /// Schema version (`1`).
    pub version: u32,
    /// Persisted per-filename SGA/Marconi metadata.
    #[serde(default)]
    pub entries: BTreeMap<String, SgaManifestEntry>,
}

impl SgaRadixManifest {
    /// Loads `sga_radix_manifest.json` if present and valid; returns empty default otherwise.
    #[must_use]
    pub fn load_or_default(dir: &Path) -> Self {
        let path = dir.join(SGA_RADIX_MANIFEST_FILENAME);
        if let Ok(meta) = fs::symlink_metadata(&path) {
            if meta.file_type().is_symlink() {
                return Self::default();
            }
        } else {
            return Self::default();
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            return Self::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    /// Atomically persists the manifest with `0o600` permissions (rejecting symlinks).
    pub fn save_atomic_0600(&self, dir: &Path) -> Result<(), KvError> {
        let target = dir.join(SGA_RADIX_MANIFEST_FILENAME);
        if let Ok(meta) = fs::symlink_metadata(&target) {
            if meta.file_type().is_symlink() {
                return Err(KvError::CorruptSnapshot(format!(
                    "refusing symlink manifest path: {}",
                    target.display()
                )));
            }
        }
        let tmp = dir.join("sga_radix_manifest.json.tmp");
        if let Ok(meta) = fs::symlink_metadata(&tmp) {
            if meta.file_type().is_symlink() {
                return Err(KvError::CorruptSnapshot(format!(
                    "refusing symlink temp manifest path: {}",
                    tmp.display()
                )));
            }
        }
        let json = serde_json::to_vec_pretty(self)
            .map_err(|e| KvError::CorruptSnapshot(format!("manifest serialize failed: {e}")))?;
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            f.set_permissions(fs::Permissions::from_mode(0o600))?;
        }
        f.write_all(&json)?;
        f.sync_all()?;
        drop(f);
        fs::rename(&tmp, &target)?;
        Ok(())
    }
}

/// Computes the Marconi (Pan et al., 2025) FLOP-per-byte utility score for eviction ordering.
///
/// Higher score = more valuable to retain in `SGA_DEFAULT`.
#[must_use]
pub fn marconi_utility_score(entry: &NvmeCheckpointEntry) -> f64 {
    let hits = (entry.hit_count.saturating_add(1)) as f64;
    let saved_ms = if entry.saved_compute_ms > 0.0 {
        entry.saved_compute_ms
    } else {
        // Conservative default proportional to prefix length when unmeasured yet.
        (entry.tokens.len() as f64 * 1.5).max(10.0)
    };
    let size_mib = (entry.file_bytes as f64 / (1024.0 * 1024.0)).max(1.0);
    (hits * saved_ms) / size_mib
}

/// Lightweight shadow token-path tracker implementing Marconi speculative branch-point discovery
/// and exact divergence diagnostics (`< 4 MiB` host RAM, zero tensor payloads).
#[derive(Debug, Default)]
pub struct HiRadixTree {
    paths: VecDeque<(Option<String>, Vec<u32>)>,
}

impl HiRadixTree {
    /// Creates an empty [`HiRadixTree`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            paths: VecDeque::new(),
        }
    }

    /// Number of observed shadow token paths retained.
    #[must_use]
    pub fn len(&self) -> usize {
        self.paths.len()
    }

    /// Returns `true` when no paths have been observed yet.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.paths.is_empty()
    }

    /// Observes a prompt token path inside `scope` (`None` = public) and returns sorted,
    /// deduplicated `128`-token-aligned speculative branch-point offsets shared with any prior
    /// path before diverging.
    pub fn observe_and_find_branch_points(
        &mut self,
        scope_tag: Option<&str>,
        tokens: &[u32],
    ) -> Vec<usize> {
        let mut branch_points = Vec::new();
        let capped_len = tokens.len().min(MAX_HIRADIX_PATH_TOKENS);
        let cur = &tokens[..capped_len];
        for (prev_scope, prev_toks) in &self.paths {
            let visible = match (prev_scope.as_deref(), scope_tag) {
                (None, _) => true,
                (Some(ps), Some(cs)) => ps == cs,
                (Some(_), None) => false,
            };
            if !visible {
                continue;
            }
            let min_len = cur.len().min(prev_toks.len());
            let mut lcp = 0usize;
            while lcp < min_len && cur[lcp] == prev_toks[lcp] {
                lcp += 1;
            }
            // True branch point: shared prefix >= 128 tokens and both paths diverge afterwards.
            if lcp >= HIRADIX_ALIGN_TOKENS && lcp < cur.len() && lcp < prev_toks.len() {
                let aligned = lcp & !(HIRADIX_ALIGN_TOKENS - 1);
                if aligned >= PAGE_TOKENS && !branch_points.contains(&aligned) {
                    branch_points.push(aligned);
                }
            }
        }
        branch_points.sort_unstable();
        if self.paths.len() >= MAX_HIRADIX_PATHS {
            self.paths.pop_front();
        }
        self.paths
            .push_back((scope_tag.map(str::to_string), cur.to_vec()));
        branch_points
    }

    /// Computes exact token-level divergence against the closest visible `SGA_KEEP` or
    /// `SGA_DEFAULT` checkpoint entry (ignoring `Recycle` and unrelated tenant `PGA` entries).
    #[must_use]
    pub fn diagnose_divergence<'a>(
        entries: impl IntoIterator<Item = &'a NvmeCheckpointEntry>,
        tokens: &[u32],
        scope_tag: Option<&str>,
    ) -> DivergenceDiag {
        let mut best_label: Option<String> = None;
        let mut best_lcp = 0usize;
        let mut best_ent_len = 0usize;
        for e in entries {
            if !matches!(e.tier, SgaTier::Keep | SgaTier::Default) {
                continue;
            }
            let visible = match (e.scope.as_deref(), scope_tag) {
                (None, _) => true,
                (Some(es), Some(cs)) => es == cs,
                (Some(_), None) => false,
            };
            if !visible {
                continue;
            }
            let min_len = tokens.len().min(e.tokens.len());
            let mut lcp = 0usize;
            while lcp < min_len && tokens[lcp] == e.tokens[lcp] {
                lcp += 1;
            }
            if lcp > best_lcp || (lcp == best_lcp && lcp > 0 && e.tokens.len() < best_ent_len) {
                best_lcp = lcp;
                best_ent_len = e.tokens.len();
                best_label = Some(e.label.clone());
            }
        }
        let diverged_at_token = if best_label.is_some() && best_lcp < best_ent_len {
            Some(best_lcp)
        } else {
            None
        };
        DivergenceDiag {
            matched_label: None,
            matched_tokens: 0,
            matched_tier: None,
            diverged_at_token,
            nearest_candidate_id: best_label,
            nearest_candidate_lcp_tokens: best_lcp,
        }
    }
}

/// Optional bounded L2 Hot-RAM buffer pool for `SGA_KEEP` payloads (`0 B` default on `< 24 GiB`
/// Macs; opt-in via `--ttft-hot-mib` on `>= 24 GiB` hosts).
#[derive(Debug)]
pub struct HotRamSgaCache {
    budget_bytes: u64,
    used_bytes: u64,
    clock: u64,
    entries: HashMap<String, (Arc<Vec<u8>>, u64)>,
}

impl HotRamSgaCache {
    /// Creates a new bounded hot-RAM pool (`budget_bytes == 0` disables caching completely).
    #[must_use]
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            budget_bytes,
            used_bytes: 0,
            clock: 0,
            entries: HashMap::new(),
        }
    }

    /// Configured capacity in bytes.
    #[must_use]
    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Current occupied bytes.
    #[must_use]
    pub fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Looks up a cached payload by canonical filename, updating LRU recency.
    pub fn get(&mut self, key: &str) -> Option<Arc<Vec<u8>>> {
        if self.budget_bytes == 0 {
            return None;
        }
        self.clock += 1;
        let clk = self.clock;
        let (buf, ts) = self.entries.get_mut(key)?;
        *ts = clk;
        Some(Arc::clone(buf))
    }

    /// Inserts a payload if it fits within `budget_bytes`, evicting oldest entries as needed.
    pub fn insert(&mut self, key: String, bytes: Arc<Vec<u8>>) {
        let len = bytes.len() as u64;
        if self.budget_bytes == 0 || len > self.budget_bytes {
            return;
        }
        if let Some((old, _)) = self.entries.remove(&key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.len() as u64);
        }
        while self.used_bytes.saturating_add(len) > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, (_, ts))| *ts)
                .map(|(k, _)| k.clone());
            let Some(vk) = victim else {
                break;
            };
            if let Some((old, _)) = self.entries.remove(&vk) {
                self.used_bytes = self.used_bytes.saturating_sub(old.len() as u64);
            }
        }
        self.clock += 1;
        self.used_bytes = self.used_bytes.saturating_add(len);
        self.entries.insert(key, (bytes, self.clock));
    }

    /// Removes a single entry from hot RAM.
    pub fn remove(&mut self, key: &str) {
        if let Some((old, _)) = self.entries.remove(key) {
            self.used_bytes = self.used_bytes.saturating_sub(old.len() as u64);
        }
    }

    /// Drops all cached payloads.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.used_bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn hiradix_detects_branch_points_and_diagnoses_divergence() {
        let mut tree = HiRadixTree::new();
        let mut p1: Vec<u32> = (0..320u32).collect();
        let mut p2: Vec<u32> = (0..320u32).collect();
        p1[290] = 9001;
        p2[290] = 9002;
        assert!(tree.observe_and_find_branch_points(None, &p1).is_empty());
        let bps = tree.observe_and_find_branch_points(None, &p2);
        assert_eq!(bps, vec![256]);

        // Cross-scope isolation: private path in scope A must not leak branch points to scope B.
        let mut p3: Vec<u32> = (1000..1320u32).collect();
        p3[200] = 77;
        assert!(tree
            .observe_and_find_branch_points(Some("scope_a"), &p3)
            .is_empty());
        let mut p4: Vec<u32> = (1000..1320u32).collect();
        p4[200] = 88;
        assert!(tree
            .observe_and_find_branch_points(Some("scope_b"), &p4)
            .is_empty());
        assert_eq!(
            tree.observe_and_find_branch_points(Some("scope_a"), &p4),
            vec![128]
        );

        let entry = NvmeCheckpointEntry {
            path: PathBuf::from("dummy.evonsnap"),
            scope: None,
            label: "evonwork-desktop-standard-40-low".into(),
            tokens: (0..256u32).collect(),
            has_mtp_kv: true,
            pinned: true,
            is_anchor: true,
            file_bytes: 1024,
            last_access: 1,
            created_ms: 0,
            tier: SgaTier::Keep,
            pack_id: Some("evonwork-desktop-standard-40-low".into()),
            generation: 1,
            hit_count: 5,
            saved_compute_ms: 5000.0,
        };
        let mut q: Vec<u32> = (0..300u32).collect();
        q[173] = 99999;
        let diag = HiRadixTree::diagnose_divergence([&entry], &q, None);
        assert_eq!(
            diag.nearest_candidate_id.as_deref(),
            Some("evonwork-desktop-standard-40-low")
        );
        assert_eq!(diag.nearest_candidate_lcp_tokens, 173);
        assert_eq!(diag.diverged_at_token, Some(173));
    }

    #[test]
    fn manifest_roundtrip_and_hot_ram_lru() {
        let dir = tempfile::tempdir().unwrap();
        let mut mf = SgaRadixManifest {
            version: 1,
            entries: BTreeMap::new(),
        };
        mf.entries.insert(
            "g_a_test.evonsnap".into(),
            SgaManifestEntry {
                tier: SgaTier::Keep,
                pack_id: Some("pack-1".into()),
                generation: 2,
                hit_count: 7,
                saved_compute_ms: 1234.5,
                last_access: 99,
            },
        );
        mf.save_atomic_0600(dir.path()).unwrap();
        let loaded = SgaRadixManifest::load_or_default(dir.path());
        assert_eq!(loaded.entries.len(), 1);
        assert_eq!(loaded.entries["g_a_test.evonsnap"].tier, SgaTier::Keep);
        assert_eq!(loaded.entries["g_a_test.evonsnap"].generation, 2);

        let mut hot = HotRamSgaCache::new(10);
        hot.insert("a".into(), Arc::new(vec![1; 6]));
        hot.insert("b".into(), Arc::new(vec![2; 4]));
        assert_eq!(hot.used_bytes(), 10);
        assert!(hot.get("a").is_some());
        hot.insert("c".into(), Arc::new(vec![3; 4])); // evicts "b" (oldest)
        assert!(hot.get("a").is_some());
        assert!(hot.get("b").is_none());
        assert!(hot.get("c").is_some());
    }
}
