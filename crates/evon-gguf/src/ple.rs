//! Bounded LRU `pread` cache for Qwen4-35B-A3B's 10.7 GiB disk-backed Engram/PLE table.
//!
//! Using positional `read_at` (`pread`) keeps page-cache bloat out of the 12.0 GiB active core
//! budget (`EVONINFER_PLE_MIB=64`).

use std::collections::{HashMap, VecDeque};
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::GgufError;

/// Hit/miss counters exposed to `/metrics`.
#[derive(Debug, Default, Clone, Copy)]
pub struct PleCacheStats {
    /// Total cache hits.
    pub hits: u64,
    /// Total disk `pread` misses.
    pub misses: u64,
    /// Total LRU evictions.
    pub evictions: u64,
    /// Current cached bytes.
    pub cached_bytes: usize,
}

/// Fixed-memory LRU cache backed by direct positional file reads.
pub struct EngramPleCache {
    file: File,
    base_offset: u64,
    row_bytes: usize,
    n_rows: usize,
    max_rows: usize,
    map: HashMap<usize, Vec<u8>>,
    order: VecDeque<usize>,
    stats: PleCacheStats,
}

impl EngramPleCache {
    /// Opens a disk-backed PLE table capped to `cap_bytes` of heap memory.
    pub fn open(
        path: impl AsRef<Path>,
        base_offset: u64,
        n_rows: usize,
        row_bytes: usize,
        cap_bytes: usize,
    ) -> Result<Self, GgufError> {
        if row_bytes == 0 {
            return Err(GgufError::Format("ple row_bytes must be > 0".into()));
        }
        let file = File::open(path)?;
        let max_rows = (cap_bytes / row_bytes).max(1);
        Ok(Self {
            file,
            base_offset,
            row_bytes,
            n_rows,
            max_rows,
            map: HashMap::with_capacity(max_rows.min(65_536)),
            order: VecDeque::with_capacity(max_rows.min(65_536)),
            stats: PleCacheStats::default(),
        })
    }

    /// Reads `row` from cache or issues a positional `pread`, evicting LRU entries as needed.
    pub fn get_row(&mut self, row: usize) -> Result<&[u8], GgufError> {
        if row >= self.n_rows {
            return Err(GgufError::RowOutOfBounds {
                row,
                n_rows: self.n_rows,
            });
        }
        if self.map.contains_key(&row) {
            self.stats.hits += 1;
            if let Some(pos) = self.order.iter().position(|&r| r == row) {
                self.order.remove(pos);
            }
            self.order.push_back(row);
            return Ok(self.map.get(&row).expect("key checked above"));
        }

        self.stats.misses += 1;
        let mut buf = vec![0u8; self.row_bytes];
        let offset = self
            .base_offset
            .checked_add((row as u64) * (self.row_bytes as u64))
            .ok_or_else(|| GgufError::Format("ple offset overflow".into()))?;
        #[cfg(unix)]
        self.file.read_exact_at(&mut buf, offset)?;
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = self.file.try_clone()?;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(&mut buf)?;
        }

        while self.order.len() >= self.max_rows {
            if let Some(old) = self.order.pop_front() {
                if self.map.remove(&old).is_some() {
                    self.stats.evictions += 1;
                }
            }
        }
        self.order.push_back(row);
        self.map.insert(row, buf);
        self.stats.cached_bytes = self.map.len() * self.row_bytes;
        Ok(self.map.get(&row).expect("just inserted"))
    }

    /// Returns current cache hit/miss/eviction statistics.
    #[must_use]
    pub fn stats(&self) -> PleCacheStats {
        self.stats
    }
}

/// Computes Qwen4 PLE n-gram hash row IDs for the token at `pos` with EOS window reset.
#[must_use]
pub fn qwen4_ple_ngram_hashes(
    tokens: &[i32],
    pos: usize,
    eos_token_id: i32,
    multipliers: &[u64],
    head_vocab_sizes: &[u32],
    head_offsets: &[u32],
    heads_per_ngram: usize,
) -> Vec<u32> {
    qwen4_ple_ngram_hashes_multimodal(
        tokens,
        &[],
        pos,
        eos_token_id,
        eos_token_id,
        multipliers,
        head_vocab_sizes,
        head_offsets,
        heads_per_ngram,
    )
}

/// Computes Qwen4 PLE n-gram hash row IDs with multimodal image/embedding slot substitution.
///
/// Mirrors `qwen4exp.cpp`: when `is_embd[idx]` is `true`, substitutes `image_token_id`
/// (falling back to `eos_token_id` when `image_token_id == 0`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn qwen4_ple_ngram_hashes_multimodal(
    tokens: &[i32],
    is_embd: &[bool],
    pos: usize,
    eos_token_id: i32,
    image_token_id: i32,
    multipliers: &[u64],
    head_vocab_sizes: &[u32],
    head_offsets: &[u32],
    heads_per_ngram: usize,
) -> Vec<u32> {
    let n_gram = multipliers.len();
    let mut ids = Vec::with_capacity((n_gram.saturating_sub(1)) * heads_per_ngram);
    if pos >= tokens.len() || n_gram < 2 {
        return ids;
    }
    let img_tok = if image_token_id != 0 {
        image_token_id
    } else {
        eos_token_id
    };
    let tok_at = |idx: usize| -> i32 {
        if is_embd.get(idx).copied().unwrap_or(false) {
            img_tok
        } else {
            tokens[idx]
        }
    };
    let mut hash = (tok_at(pos) as u64).wrapping_mul(multipliers[0]);
    let mut cut = false;
    for (j, &mult) in multipliers.iter().enumerate().skip(1) {
        let prev = if cut || pos < j {
            cut = true;
            eos_token_id
        } else {
            let t = tok_at(pos - j);
            if t < 0 || t == eos_token_id {
                cut = true;
                eos_token_id
            } else {
                t
            }
        };
        hash ^= (prev as u64).wrapping_mul(mult);
        for g in 0..heads_per_ngram {
            let h = (j - 1) * heads_per_ngram + g;
            let row = (hash % u64::from(head_vocab_sizes[h])) as u32 + head_offsets[h];
            ids.push(row);
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn bounded_lru_evicts_oldest_rows() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ple.bin");
        let mut f = File::create(&path).unwrap();
        for r in 0u8..8 {
            f.write_all(&[r; 16]).unwrap();
        }
        let mut cache = EngramPleCache::open(&path, 0, 8, 16, 32).unwrap(); // cap = 2 rows
        assert_eq!(cache.get_row(0).unwrap()[0], 0);
        assert_eq!(cache.get_row(1).unwrap()[0], 1);
        assert_eq!(cache.get_row(0).unwrap()[0], 0); // hit promotes 0
        assert_eq!(cache.get_row(2).unwrap()[0], 2); // evicts 1
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 3);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().cached_bytes, 32);
    }

    #[test]
    fn ngram_hash_resets_at_eos() {
        let mult = [3u64, 5, 7];
        let voc = [100u32, 100];
        let off = [0u32, 100];
        let a = qwen4_ple_ngram_hashes(&[99, 2, 10, 20], 3, 2, &mult, &voc, &off, 1);
        let b = qwen4_ple_ngram_hashes(&[42, 2, 10, 20], 3, 2, &mult, &voc, &off, 1);
        assert_eq!(a, b);
    }

    #[test]
    fn ngram_hash_substitutes_image_token_for_embd_slots() {
        let mult = [3u64, 5, 7];
        let voc = [100u32, 100];
        let off = [0u32, 100];
        let img = 151_655;
        let with_flag = qwen4_ple_ngram_hashes_multimodal(
            &[999, 10, 20],
            &[true, false, false],
            2,
            2,
            img,
            &mult,
            &voc,
            &off,
            1,
        );
        let explicit = qwen4_ple_ngram_hashes(&[img, 10, 20], 2, 2, &mult, &voc, &off, 1);
        assert_eq!(with_flag, explicit);
    }
}
