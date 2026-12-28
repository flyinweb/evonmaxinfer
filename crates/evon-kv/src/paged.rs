//! Fixed-page unified KV pool with zero-copy prefix sharing, CoW fork, and LRU eviction.
//!
//! Sized explicitly against the 12.0 GiB Apple Silicon active-core ceiling for Qwen4-35B-A3B
//! (`30 GDN + 10 QSA + blk.40 MTP`, `HyperHadamard-256 + Q4_0` KV mode).

use std::collections::{HashMap, VecDeque};

/// Tokens stored per logical KV page (aligned with `indexer_kpool = 4` → 16 pools/page).
pub const PAGE_TOKENS: usize = 64;

/// Exact KV + pooled-indexer bytes per token across 10 QSA layers + `blk.40` MTP (`HadamardQ4_0`).
///
/// Per layer: `2 (K,V) * 2 kv_heads * 144 B + 64 B pooled indexer K = 640 B/tok`.
/// Across 11 layers (`10 QSA + 1 MTP`): `11 * 640 = 7,040 B/tok`.
pub const QSA_MTP_KV_BYTES_PER_TOKEN: usize = 7_040;

/// Fixed recurrent state budget per concurrent sequence slot (`63.125 MiB`).
///
/// Covers 30L DeltaNet SSM (`60 MiB`) + 30L Conv (`2.8125 MiB`) + PLE conv (`0.28125 MiB`)
/// and `32 KiB` slot metadata headroom. For exact full checkpoint payload sizing (including
/// `idx_k_ring` and `h_prev`), see `crate::snapshot::checkpoint_fixed_state_bytes`.
pub const RECURRENT_SLOT_BYTES: u64 = 66_191_360;

/// Metadata for a single physical KV page inside [`PagedKvPool`].
#[derive(Debug, Clone)]
struct PageMeta {
    refcount: u32,
    prefix_hash: Option<u64>,
}

/// Memory-budgeted paged KV pool supporting zero-copy prefix sharing across concurrent slots.
#[derive(Debug)]
pub struct PagedKvPool {
    max_slots: usize,
    total_pages: usize,
    pages: Vec<PageMeta>,
    free_list: Vec<u32>,
    /// Maps content prefix hash → physical page ID (pages stay cached while `refcount == 0`).
    prefix_map: HashMap<u64, u32>,
    /// FIFO/LRU queue of evictable `refcount == 0` prefix-cached pages (front = oldest).
    lru_queue: VecDeque<u32>,
}

impl PagedKvPool {
    /// Constructs a pool explicitly sized from the remaining active-core memory budget.
    ///
    /// Computes `usable = max_active_core_gib - shard1_gib - runtime_overhead_gib - max_slots * RECURRENT_SLOT_BYTES`.
    #[must_use]
    pub fn for_memory_budget(
        max_active_core_gib: f64,
        shard1_gib: f64,
        runtime_overhead_gib: f64,
        max_slots: usize,
    ) -> Self {
        let gib = (1024u64 * 1024 * 1024) as f64;
        let budget_bytes =
            ((max_active_core_gib - shard1_gib - runtime_overhead_gib).max(0.0) * gib) as u64;
        let rec_bytes = RECURRENT_SLOT_BYTES.saturating_mul(max_slots as u64);
        let kv_budget = budget_bytes.saturating_sub(rec_bytes);
        let bytes_per_page = (PAGE_TOKENS * QSA_MTP_KV_BYTES_PER_TOKEN) as u64;
        let total_pages = (kv_budget / bytes_per_page) as usize;
        Self::with_capacity_pages(total_pages, max_slots)
    }

    /// Constructs a pool with an explicit physical page count (useful for unit tests).
    #[must_use]
    pub fn with_capacity_pages(total_pages: usize, max_slots: usize) -> Self {
        let pages = (0..total_pages)
            .map(|_| PageMeta {
                refcount: 0,
                prefix_hash: None,
            })
            .collect();
        let free_list = (0..total_pages as u32).rev().collect();
        Self {
            max_slots,
            total_pages,
            pages,
            free_list,
            prefix_map: HashMap::new(),
            lru_queue: VecDeque::new(),
        }
    }

    /// Allocates one unshared writable page from the free list or evicts the oldest LRU prefix page.
    pub fn alloc_page(&mut self) -> Option<u32> {
        let pid = self.take_free_or_evict()?;
        let meta = &mut self.pages[pid as usize];
        meta.refcount = 1;
        meta.prefix_hash = None;
        Some(pid)
    }

    /// Attaches to an existing cached prefix page (zero-copy `refcount += 1`), or allocates a new
    /// page bound to `prefix_hash`. Returns `(page_id, cache_hit)`.
    pub fn attach_or_alloc_prefix_page(&mut self, prefix_hash: u64) -> Option<(u32, bool)> {
        if let Some(&pid) = self.prefix_map.get(&prefix_hash) {
            let meta = &mut self.pages[pid as usize];
            if meta.refcount == 0 {
                self.lru_queue.retain(|&p| p != pid);
            }
            meta.refcount += 1;
            return Some((pid, true));
        }
        let pid = self.take_free_or_evict()?;
        let meta = &mut self.pages[pid as usize];
        meta.refcount = 1;
        meta.prefix_hash = Some(prefix_hash);
        self.prefix_map.insert(prefix_hash, pid);
        Some((pid, false))
    }

    /// Attempts to attach to an existing cached prefix page (`refcount += 1`).
    ///
    /// Unlike [`Self::attach_or_alloc_prefix_page`], returns `None` on a cache miss without
    /// allocating a physical page.
    pub fn try_attach_prefix_page(&mut self, prefix_hash: u64) -> Option<u32> {
        let pid = *self.prefix_map.get(&prefix_hash)?;
        let meta = &mut self.pages[pid as usize];
        if meta.refcount == 0 {
            self.lru_queue.retain(|&p| p != pid);
        }
        meta.refcount += 1;
        Some(pid)
    }

    /// Binds an allocated active page (`refcount > 0`) to `prefix_hash` for zero-copy sharing.
    ///
    /// If `prefix_hash` is already cached on a different physical page, attaches to that existing
    /// page, releases `page_id` (deduplicating), and returns `Some(existing_pid)`.
    pub fn seal_prefix_page(&mut self, page_id: u32, prefix_hash: u64) -> Option<u32> {
        let idx = page_id as usize;
        if self.pages.get(idx)?.refcount == 0 {
            return None;
        }
        if let Some(&existing_pid) = self.prefix_map.get(&prefix_hash) {
            if existing_pid == page_id {
                return Some(page_id);
            }
            let existing_meta = &mut self.pages[existing_pid as usize];
            if existing_meta.refcount == 0 {
                self.lru_queue.retain(|&p| p != existing_pid);
            }
            existing_meta.refcount += 1;
            self.release_page(page_id);
            return Some(existing_pid);
        }
        if let Some(old_h) = self.pages[idx].prefix_hash.take() {
            self.prefix_map.remove(&old_h);
        }
        self.pages[idx].prefix_hash = Some(prefix_hash);
        self.prefix_map.insert(prefix_hash, page_id);
        Some(page_id)
    }

    /// Performs copy-on-write fork for a logical page handle.
    ///
    /// If `refcount == 1`, detaches any prefix hash and returns `(page_id, false)` in-place.
    /// If `refcount > 1`, decrements the shared page refcount and allocates a fresh page `(new_id, true)`.
    pub fn cow_fork_page(&mut self, page_id: u32) -> Option<(u32, bool)> {
        let idx = page_id as usize;
        let meta = self.pages.get_mut(idx)?;
        debug_assert!(meta.refcount > 0, "cannot CoW-fork page with refcount=0");
        if meta.refcount == 1 {
            if let Some(h) = meta.prefix_hash.take() {
                self.prefix_map.remove(&h);
            }
            return Some((page_id, false));
        }
        // Allocate replacement first so we never mutate state on OOM.
        let new_pid = self.take_free_or_evict()?;
        let old = &mut self.pages[idx];
        old.refcount -= 1;
        let new_meta = &mut self.pages[new_pid as usize];
        new_meta.refcount = 1;
        new_meta.prefix_hash = None;
        Some((new_pid, true))
    }

    /// Releases one reference to `page_id`.
    ///
    /// Pages bound to a `prefix_hash` stay cached in the LRU queue when `refcount` hits `0`
    /// until evicted under allocation pressure.
    pub fn release_page(&mut self, page_id: u32) {
        let idx = page_id as usize;
        let Some(meta) = self.pages.get_mut(idx) else {
            return;
        };
        if meta.refcount == 0 {
            return;
        }
        meta.refcount -= 1;
        if meta.refcount == 0 {
            if meta.prefix_hash.is_some() {
                self.lru_queue.push_back(page_id);
            } else {
                self.free_list.push(page_id);
            }
        }
    }

    fn take_free_or_evict(&mut self) -> Option<u32> {
        if let Some(pid) = self.free_list.pop() {
            return Some(pid);
        }
        while let Some(pid) = self.lru_queue.pop_front() {
            let meta = &mut self.pages[pid as usize];
            if meta.refcount == 0 {
                if let Some(h) = meta.prefix_hash.take() {
                    self.prefix_map.remove(&h);
                }
                return Some(pid);
            }
        }
        None
    }

    /// Maximum concurrent sequence slots this pool was budgeted for.
    #[must_use]
    pub fn max_slots(&self) -> usize {
        self.max_slots
    }

    /// Total number of physical KV pages in the pool.
    #[must_use]
    pub fn total_pages(&self) -> usize {
        self.total_pages
    }

    /// Total token capacity across all physical pages (`total_pages * PAGE_TOKENS`).
    #[must_use]
    pub fn capacity_tokens(&self) -> usize {
        self.total_pages * PAGE_TOKENS
    }

    /// Number of pages currently referenced by at least one live sequence (`refcount > 0`).
    #[must_use]
    pub fn active_pages(&self) -> usize {
        self.pages.iter().filter(|m| m.refcount > 0).count()
    }

    /// Number of `refcount == 0` pages retained in the LRU prefix cache.
    #[must_use]
    pub fn cached_prefix_pages(&self) -> usize {
        self.lru_queue.len()
    }

    /// Number of completely free uncached pages.
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.free_list.len()
    }

    /// Total KV pool backing memory in bytes (`total_pages * PAGE_TOKENS * QSA_MTP_KV_BYTES_PER_TOKEN`).
    #[must_use]
    pub fn kv_pool_bytes(&self) -> u64 {
        (self.total_pages * PAGE_TOKENS * QSA_MTP_KV_BYTES_PER_TOKEN) as u64
    }

    /// Current reference count for `page_id` (or `0` if out of range).
    #[must_use]
    pub fn refcount(&self, page_id: u32) -> u32 {
        self.pages.get(page_id as usize).map_or(0, |m| m.refcount)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_4_slots_exceeds_300k_tokens_under_12gib() {
        let pool = PagedKvPool::for_memory_budget(12.0, 9.435, 0.15, 4);
        assert!(
            pool.capacity_tokens() >= 300_000,
            "expected >= 300K tok, got {}",
            pool.capacity_tokens()
        );
        let total = 9.435_f64 * 1024.0_f64.powi(3)
            + 0.15 * 1024.0_f64.powi(3)
            + (4 * RECURRENT_SLOT_BYTES) as f64
            + pool.kv_pool_bytes() as f64;
        assert!(total <= 12.0 * 1024.0_f64.powi(3));
    }

    #[test]
    fn budget_8_slots_exceeds_250k_tokens_under_12gib() {
        let pool = PagedKvPool::for_memory_budget(12.0, 9.435, 0.15, 8);
        assert!(
            pool.capacity_tokens() >= 250_000,
            "expected >= 250K tok, got {}",
            pool.capacity_tokens()
        );
    }

    #[test]
    fn prefix_sharing_across_4_sessions_uses_one_physical_page() {
        let mut pool = PagedKvPool::with_capacity_pages(4, 4);
        let (p0, h0) = pool.attach_or_alloc_prefix_page(0xABCD).unwrap();
        assert!(!h0);
        for _ in 0..3 {
            let (pi, hi) = pool.attach_or_alloc_prefix_page(0xABCD).unwrap();
            assert!(hi);
            assert_eq!(pi, p0);
        }
        assert_eq!(pool.active_pages(), 1);
        assert_eq!(pool.refcount(p0), 4);
        assert_eq!(pool.free_pages(), 3);
    }

    #[test]
    fn cow_fork_inplace_when_unique_and_copies_when_shared() {
        let mut pool = PagedKvPool::with_capacity_pages(4, 2);
        let (p0, _) = pool.attach_or_alloc_prefix_page(0x1111).unwrap();
        // Refcount == 1 -> mutates in-place (false).
        let (same, forked) = pool.cow_fork_page(p0).unwrap();
        assert_eq!(same, p0);
        assert!(!forked);

        let (p1, _) = pool.attach_or_alloc_prefix_page(0x2222).unwrap();
        let (p1_shared, hit) = pool.attach_or_alloc_prefix_page(0x2222).unwrap();
        assert!(hit);
        assert_eq!(p1, p1_shared);
        assert_eq!(pool.refcount(p1), 2);
        // Refcount == 2 -> allocates fresh page (true) and leaves p1 at refcount 1.
        let (p_new, forked2) = pool.cow_fork_page(p1).unwrap();
        assert!(forked2);
        assert_ne!(p_new, p1);
        assert_eq!(pool.refcount(p1), 1);
        assert_eq!(pool.refcount(p_new), 1);
    }

    #[test]
    fn lru_evicts_oldest_unreferenced_prefix_page() {
        let mut pool = PagedKvPool::with_capacity_pages(2, 2);
        let (p0, _) = pool.attach_or_alloc_prefix_page(1).unwrap();
        let (p1, _) = pool.attach_or_alloc_prefix_page(2).unwrap();
        pool.release_page(p0);
        pool.release_page(p1);
        assert_eq!(pool.active_pages(), 0);
        assert_eq!(pool.cached_prefix_pages(), 2);

        // New alloc must evict oldest (hash 1 / p0), keeping hash 2 / p1 warm.
        let p_evicted = pool.alloc_page().unwrap();
        assert_eq!(p_evicted, p0);
        let (p1_again, hit) = pool.attach_or_alloc_prefix_page(2).unwrap();
        assert!(hit);
        assert_eq!(p1_again, p1);
        // Pool is now full with active pages.
        assert!(pool.alloc_page().is_none());
    }

    #[test]
    fn release_uncached_pages_returns_all_to_free_list() {
        let mut pool = PagedKvPool::with_capacity_pages(3, 2);
        let a = pool.alloc_page().unwrap();
        let b = pool.alloc_page().unwrap();
        let c = pool.alloc_page().unwrap();
        assert_eq!(pool.free_pages(), 0);
        pool.release_page(a);
        pool.release_page(b);
        pool.release_page(c);
        assert_eq!(pool.active_pages(), 0);
        assert_eq!(pool.free_pages(), 3);
        assert_eq!(pool.cached_prefix_pages(), 0);
    }

    #[test]
    fn try_attach_prefix_page_miss_does_not_allocate() {
        let mut pool = PagedKvPool::with_capacity_pages(2, 2);
        assert!(pool.try_attach_prefix_page(0xDEAD).is_none());
        assert_eq!(pool.free_pages(), 2);
        assert_eq!(pool.active_pages(), 0);

        let (p0, hit) = pool.attach_or_alloc_prefix_page(0xDEAD).unwrap();
        assert!(!hit);
        pool.release_page(p0);
        assert_eq!(pool.cached_prefix_pages(), 1);
        assert_eq!(pool.try_attach_prefix_page(0xDEAD), Some(p0));
        assert_eq!(pool.refcount(p0), 1);
        assert_eq!(pool.cached_prefix_pages(), 0);
    }

    #[test]
    fn seal_prefix_page_binds_and_deduplicates() {
        let mut pool = PagedKvPool::with_capacity_pages(3, 2);
        let p0 = pool.alloc_page().unwrap();
        assert_eq!(pool.seal_prefix_page(p0, 0x1001), Some(p0));
        assert_eq!(pool.seal_prefix_page(p0, 0x1001), Some(p0));
        assert_eq!(pool.refcount(p0), 1);

        // Sealing another active page with the same hash deduplicates to p0.
        let p1 = pool.alloc_page().unwrap();
        assert_eq!(pool.seal_prefix_page(p1, 0x1001), Some(p0));
        assert_eq!(pool.refcount(p0), 2);
        assert_eq!(pool.refcount(p1), 0);
        assert_eq!(pool.free_pages(), 2);
    }
}
