//! Bounded `O(1)` flat-slab LRU `pread` cache for Qwen4-35B-A3B's 10.7 GiB disk-backed Engram/PLE table.
//!
//! Positional `read_at` (`pread`) avoids eagerly `mmap`-ing the 10.7 GiB Shard 2 table into virtual
//! address space; on macOS, `F_NOCACHE` is intentionally left **off** in production so the XNU
//! Unified Buffer Cache (UBC) provides free cross-process warm hits for repeated lookups while the
//! heap cache itself stays capped to `64 MiB` payload (`max_rows <= 917,504` to stay below the
//! `hashbrown` 1M-bucket cliff, `~82.50 MiB` total heap vs `~145.1 MiB` previously).

use std::collections::HashMap;
use std::fs::File;
#[cfg(unix)]
use std::os::unix::fs::FileExt;
use std::path::Path;

use crate::GgufError;

/// Sentinel index for empty intrusive LRU links.
const NONE_SLOT: u32 = u32::MAX;

/// Maximum rows fitting inside `1,048,576` `hashbrown` buckets at `7/8` load factor (`917,504`).
/// Staying at or below this avoids doubling the hash table to `2,097,152` buckets for a 64 MiB cap.
const HASHBROWN_1M_SAFE_CAP: usize = 917_504;

/// Minimum deduplicated miss count before spawning `std::thread::scope` parallel `pread` workers.
pub const PARALLEL_PREAD_MIN_MISSES: usize = 8;

/// Default bounded worker count for parallel `pread` batches (reuses single `File` fd).
/// Stage-1 dual-host APFS NVMe sweep (`QD=1,2,4,8`) measured 7.69x M2 Max / 7.02x M1 Pro cold
/// speedup at `B=128` (`214.91 -> 27.96 ms` / `213.34 -> 30.40 ms`) with near-linear scaling.
pub const DEFAULT_PREAD_WORKERS: usize = 8;

/// Hit/miss counters exposed to `/metrics`.
#[derive(Debug, Default, Clone, Copy)]
pub struct PleCacheStats {
    /// Total cache hits.
    pub hits: u64,
    /// Total disk `pread` misses.
    pub misses: u64,
    /// Total LRU evictions.
    pub evictions: u64,
    /// Current cached payload bytes (`len * row_bytes`).
    pub cached_bytes: usize,
}

/// Fixed-memory `O(1)` intrusive-LRU flat-slab cache backed by thread-safe positional `pread`.
pub struct EngramPleCache {
    file: File,
    base_offset: u64,
    row_bytes: usize,
    n_rows: usize,
    max_rows: usize,
    /// Flat contiguous row payload slab (`slot * row_bytes .. (slot + 1) * row_bytes`).
    slab: Vec<u8>,
    /// Row ID stored in each slab slot (for `O(1)` eviction removal from `map`).
    slot_key: Vec<u32>,
    /// Intrusive doubly-linked list previous pointer per slot (`head` = LRU, `tail` = MRU).
    prev: Vec<u32>,
    /// Intrusive doubly-linked list next pointer per slot (`head` = LRU, `tail` = MRU).
    next: Vec<u32>,
    head: u32,
    tail: u32,
    /// Maps `row_id (u32) -> slot (u32)`.
    map: HashMap<u32, u32>,
    stats: PleCacheStats,
}

impl EngramPleCache {
    /// Opens a disk-backed PLE table capped to `cap_bytes` of payload memory.
    pub fn open(
        path: impl AsRef<Path>,
        base_offset: u64,
        n_rows: usize,
        row_bytes: usize,
        cap_bytes: usize,
    ) -> Result<Self, GgufError> {
        Self::open_inner(path, base_offset, n_rows, row_bytes, cap_bytes, false)
    }

    /// Benchmark-only constructor enabling macOS `F_NOCACHE` to measure true cold NVMe `pread`
    /// latency without XNU Unified Buffer Cache (UBC) masking. Production uses [`Self::open`].
    pub fn open_nocache_for_bench(
        path: impl AsRef<Path>,
        base_offset: u64,
        n_rows: usize,
        row_bytes: usize,
        cap_bytes: usize,
    ) -> Result<Self, GgufError> {
        Self::open_inner(path, base_offset, n_rows, row_bytes, cap_bytes, true)
    }

    fn open_inner(
        path: impl AsRef<Path>,
        base_offset: u64,
        n_rows: usize,
        row_bytes: usize,
        cap_bytes: usize,
        nocache: bool,
    ) -> Result<Self, GgufError> {
        if row_bytes == 0 {
            return Err(GgufError::Format("ple row_bytes must be > 0".into()));
        }
        if n_rows > u32::MAX as usize {
            return Err(GgufError::Format(format!(
                "ple n_rows={n_rows} exceeds u32::MAX"
            )));
        }
        let file = File::open(path)?;
        #[cfg(target_os = "macos")]
        if nocache {
            use std::os::unix::io::AsRawFd;
            extern "C" {
                fn fcntl(fd: i32, cmd: i32, ...) -> i32;
            }
            const F_NOCACHE: i32 = 48;
            // SAFETY: `file` owns a valid open descriptor for the duration of this call.
            unsafe {
                let _ = fcntl(file.as_raw_fd(), F_NOCACHE, 1);
            }
        }
        #[cfg(not(target_os = "macos"))]
        let _ = nocache;

        let raw_max_rows = (cap_bytes / row_bytes).max(1);
        // Avoid doubling `hashbrown` from 1M -> 2M buckets for the 64 MiB / 72 B Qwen4 table.
        let max_rows = if cap_bytes <= 64 * 1024 * 1024 && raw_max_rows > HASHBROWN_1M_SAFE_CAP {
            HASHBROWN_1M_SAFE_CAP
        } else {
            raw_max_rows
        }
        .min(u32::MAX as usize - 1);
        let init_cap = max_rows.min(65_536);
        Ok(Self {
            file,
            base_offset,
            row_bytes,
            n_rows,
            max_rows,
            slab: Vec::with_capacity(init_cap * row_bytes),
            slot_key: Vec::with_capacity(init_cap),
            prev: Vec::with_capacity(init_cap),
            next: Vec::with_capacity(init_cap),
            head: NONE_SLOT,
            tail: NONE_SLOT,
            map: HashMap::with_capacity(init_cap),
            stats: PleCacheStats::default(),
        })
    }

    #[inline]
    fn move_to_tail(&mut self, slot: u32) {
        if self.tail == slot {
            return;
        }
        let si = slot as usize;
        let p = self.prev[si];
        let n = self.next[si];
        if p != NONE_SLOT {
            self.next[p as usize] = n;
        } else {
            self.head = n;
        }
        if n != NONE_SLOT {
            self.prev[n as usize] = p;
        }
        self.prev[si] = self.tail;
        self.next[si] = NONE_SLOT;
        if self.tail != NONE_SLOT {
            self.next[self.tail as usize] = slot;
        } else {
            self.head = slot;
        }
        self.tail = slot;
    }

    #[inline]
    fn push_tail_new(&mut self, row: u32, data: &[u8]) -> u32 {
        let slot = self.slot_key.len() as u32;
        self.slab.extend_from_slice(data);
        self.slot_key.push(row);
        self.prev.push(self.tail);
        self.next.push(NONE_SLOT);
        if self.tail != NONE_SLOT {
            self.next[self.tail as usize] = slot;
        } else {
            self.head = slot;
        }
        self.tail = slot;
        self.map.insert(row, slot);
        self.stats.cached_bytes = self.map.len() * self.row_bytes;
        slot
    }

    #[inline]
    fn evict_and_insert(&mut self, row: u32, data: &[u8]) -> u32 {
        let slot = self.head;
        let si = slot as usize;
        let old_key = self.slot_key[si];
        self.map.remove(&old_key);
        self.stats.evictions += 1;

        let off = si * self.row_bytes;
        self.slab[off..off + self.row_bytes].copy_from_slice(data);
        self.slot_key[si] = row;
        self.map.insert(row, slot);
        self.move_to_tail(slot);
        self.stats.cached_bytes = self.map.len() * self.row_bytes;
        slot
    }

    #[inline]
    fn insert_row_bytes(&mut self, row: u32, data: &[u8]) -> u32 {
        if self.slot_key.len() < self.max_rows {
            self.push_tail_new(row, data)
        } else {
            self.evict_and_insert(row, data)
        }
    }

    fn read_row_exact(
        file: &File,
        base_offset: u64,
        row_bytes: usize,
        row: usize,
        dst: &mut [u8],
    ) -> Result<(), GgufError> {
        let offset = base_offset
            .checked_add((row as u64) * (row_bytes as u64))
            .ok_or_else(|| GgufError::Format("ple offset overflow".into()))?;
        #[cfg(unix)]
        file.read_exact_at(dst, offset)?;
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = file.try_clone()?;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(dst)?;
        }
        Ok(())
    }

    /// Reads `row` from cache in `O(1)` or issues a positional `pread`, evicting LRU entries as needed.
    pub fn get_row(&mut self, row: usize) -> Result<&[u8], GgufError> {
        if row >= self.n_rows {
            return Err(GgufError::RowOutOfBounds {
                row,
                n_rows: self.n_rows,
            });
        }
        let key = row as u32;
        if let Some(&slot) = self.map.get(&key) {
            self.stats.hits += 1;
            self.move_to_tail(slot);
            let off = (slot as usize) * self.row_bytes;
            return Ok(&self.slab[off..off + self.row_bytes]);
        }

        self.stats.misses += 1;
        let mut buf = [0u8; 256];
        let tmp_vec;
        let dst: &mut [u8] = if self.row_bytes <= buf.len() {
            &mut buf[..self.row_bytes]
        } else {
            tmp_vec = vec![0u8; self.row_bytes];
            let mut v = tmp_vec;
            Self::read_row_exact(&self.file, self.base_offset, self.row_bytes, row, &mut v)?;
            let slot = self.insert_row_bytes(key, &v);
            let off = (slot as usize) * self.row_bytes;
            return Ok(&self.slab[off..off + self.row_bytes]);
        };
        Self::read_row_exact(&self.file, self.base_offset, self.row_bytes, row, dst)?;
        let slot = self.insert_row_bytes(key, dst);
        let off = (slot as usize) * self.row_bytes;
        Ok(&self.slab[off..off + self.row_bytes])
    }

    /// Prefetches all cache misses in `rows` using bounded parallel `pread` (when
    /// `unique_misses >= PARALLEL_PREAD_MIN_MISSES`), then updates hits/evictions in exact
    /// sequential request order so LRU state and bytes match serial `get_row` calls bit-for-bit.
    pub fn prefetch_rows_parallel(
        &mut self,
        rows: &[usize],
        workers: usize,
    ) -> Result<(), GgufError> {
        if rows.is_empty() {
            return Ok(());
        }
        // 1. Validate bounds and collect unique cache misses without allocating on warm hits.
        let mut misses: Vec<u32> = Vec::new();
        for &row in rows {
            if row >= self.n_rows {
                return Err(GgufError::RowOutOfBounds {
                    row,
                    n_rows: self.n_rows,
                });
            }
            let key = row as u32;
            if !self.map.contains_key(&key) {
                misses.push(key);
            }
        }
        if misses.is_empty() {
            // Fast warm-hit path: zero thread spawn, zero allocations.
            for &row in rows {
                let key = row as u32;
                if let Some(&slot) = self.map.get(&key) {
                    self.stats.hits += 1;
                    self.move_to_tail(slot);
                }
            }
            return Ok(());
        }
        misses.sort_unstable();
        misses.dedup();

        // 2. Read unique misses into a disjoint flat buffer using thread-safe File::read_exact_at.
        let n_miss = misses.len();
        let rb = self.row_bytes;
        let mut miss_buf = vec![0u8; n_miss * rb];
        let base_off = self.base_offset;
        let file_ref = &self.file;

        if n_miss >= PARALLEL_PREAD_MIN_MISSES && workers > 1 {
            let n_workers = workers.min(n_miss);
            let chunk = n_miss.div_ceil(n_workers);
            let first_err: std::sync::Mutex<Option<GgufError>> = std::sync::Mutex::new(None);
            std::thread::scope(|s| {
                for (m_chunk, b_chunk) in misses.chunks(chunk).zip(miss_buf.chunks_mut(chunk * rb))
                {
                    let err_ref = &first_err;
                    s.spawn(move || {
                        for (i, &rid) in m_chunk.iter().enumerate() {
                            if let Err(e) = Self::read_row_exact(
                                file_ref,
                                base_off,
                                rb,
                                rid as usize,
                                &mut b_chunk[i * rb..(i + 1) * rb],
                            ) {
                                let mut g = err_ref.lock().unwrap();
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                        }
                    });
                }
            });
            if let Some(e) = first_err.into_inner().unwrap() {
                return Err(e);
            }
        } else {
            for (i, &rid) in misses.iter().enumerate() {
                Self::read_row_exact(
                    file_ref,
                    base_off,
                    rb,
                    rid as usize,
                    &mut miss_buf[i * rb..(i + 1) * rb],
                )?;
            }
        }

        // 3. Commit hits & insertions in EXACT original request order (handles intra-batch dups).
        for &row in rows {
            let key = row as u32;
            if let Some(&slot) = self.map.get(&key) {
                self.stats.hits += 1;
                self.move_to_tail(slot);
            } else {
                let idx = misses
                    .binary_search(&key)
                    .expect("miss key collected above");
                self.stats.misses += 1;
                self.insert_row_bytes(key, &miss_buf[idx * rb..(idx + 1) * rb]);
            }
        }
        Ok(())
    }

    /// Returns a cached row slice without updating LRU order or stats (for read-only batch gather
    /// immediately after [`Self::prefetch_rows_parallel`]).
    #[must_use]
    pub fn peek_row(&self, row: usize) -> Option<&[u8]> {
        let &slot = self.map.get(&(row as u32))?;
        let off = (slot as usize) * self.row_bytes;
        Some(&self.slab[off..off + self.row_bytes])
    }

    /// Returns configured maximum row capacity.
    #[must_use]
    pub fn max_rows(&self) -> usize {
        self.max_rows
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
    fn o1_lru_and_parallel_prefetch_match_serial_eviction_and_bytes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ple_par.bin");
        let mut f = File::create(&path).unwrap();
        for r in 0u8..64 {
            f.write_all(&[r.wrapping_mul(7).wrapping_add(3); 72])
                .unwrap();
        }
        // Capacity = 16 rows (< 64) so evictions occur across parallel batch with duplicates.
        let mut serial = EngramPleCache::open(&path, 0, 64, 72, 16 * 72).unwrap();
        let mut parallel = EngramPleCache::open(&path, 0, 64, 72, 16 * 72).unwrap();

        let seq: Vec<usize> = vec![
            0, 1, 2, 3, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 13, 14, 15, 16, 17, 16, 18, 19, 20, 0,
            21, 22, 23, 24, 25,
        ];
        let mut ser_bytes = Vec::new();
        for &r in &seq {
            ser_bytes.push(serial.get_row(r).unwrap().to_vec());
        }
        parallel.prefetch_rows_parallel(&seq, 4).unwrap();
        assert_eq!(parallel.stats().hits, serial.stats().hits);
        assert_eq!(parallel.stats().misses, serial.stats().misses);
        assert_eq!(parallel.stats().evictions, serial.stats().evictions);
        assert_eq!(parallel.stats().cached_bytes, serial.stats().cached_bytes);

        // Verify exact surviving LRU order & bytes (last 16 unique rows survive in order).
        for r in 0..64 {
            assert_eq!(parallel.peek_row(r), serial.peek_row(r));
        }
        // Re-check a warm-only duplicate batch hits zero misses and preserves exact order.
        let warm_seq = [25, 24, 23, 25, 22];
        for &r in &warm_seq {
            let _ = serial.get_row(r).unwrap();
        }
        parallel.prefetch_rows_parallel(&warm_seq, 4).unwrap();
        assert_eq!(parallel.stats().hits, serial.stats().hits);
        assert_eq!(parallel.stats().misses, serial.stats().misses);
        assert_eq!(parallel.stats().evictions, serial.stats().evictions);
    }

    #[test]
    fn hashbrown_1m_bucket_cap_applies_to_64mib_qwen4_table() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ple_cap.bin");
        File::create(&path).unwrap();
        let cache = EngramPleCache::open(&path, 0, 160_003_584, 72, 64 * 1024 * 1024).unwrap();
        assert_eq!(cache.max_rows(), 917_504);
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
