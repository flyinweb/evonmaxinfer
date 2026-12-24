//! Hard 12.0 GiB physical-memory budget enforcement for 16 GB Apple Silicon Macs.

use serde::{Deserialize, Serialize};

use crate::CoreError;

/// Maximum permitted active-core memory (`active_shard + dirty phys_footprint`) in GiB.
pub const HARD_ACTIVE_CORE_GIB: f64 = 12.0;

/// Maximum permitted peak resident set size (RSS) in GiB.
pub const HARD_PEAK_RSS_GIB: f64 = 11.5;

/// Bytes in one GiB (`1024^3`).
pub const GIB_BYTES: f64 = 1_073_741_824.0;

/// Bytes in one MiB (`1024^2`).
pub const MIB_BYTES: f64 = 1_048_576.0;

/// Point-in-time process memory reading.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct MemorySnapshot {
    /// Active transformer/expert mmap shard size in bytes (read-only file-backed pages).
    pub active_shard_bytes: u64,
    /// Dirty physical footprint (`ri_phys_footprint` on macOS) in bytes.
    pub dirty_footprint_bytes: u64,
    /// Resident set size in bytes.
    pub rss_bytes: u64,
    /// System swap delta since server start in bytes.
    pub swap_delta_bytes: u64,
}

impl MemorySnapshot {
    /// Returns `active_shard_bytes + dirty_footprint_bytes` in GiB.
    #[must_use]
    pub fn active_core_gib(&self) -> f64 {
        (self
            .active_shard_bytes
            .saturating_add(self.dirty_footprint_bytes)) as f64
            / GIB_BYTES
    }

    /// Returns dirty footprint in GiB.
    #[must_use]
    pub fn dirty_gib(&self) -> f64 {
        self.dirty_footprint_bytes as f64 / GIB_BYTES
    }

    /// Returns RSS in GiB.
    #[must_use]
    pub fn rss_gib(&self) -> f64 {
        self.rss_bytes as f64 / GIB_BYTES
    }

    /// Returns swap delta in MiB.
    #[must_use]
    pub fn swap_delta_mb(&self) -> f64 {
        self.swap_delta_bytes as f64 / MIB_BYTES
    }
}

/// Configurable physical-memory ceiling with strict zero-swap checks.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MemoryBudget {
    /// Active core hard cap in GiB (defaults to `12.0`).
    pub max_active_core_gib: f64,
    /// Peak RSS hard cap in GiB (defaults to `11.5`).
    pub max_peak_rss_gib: f64,
    /// Allow nonzero swap delta (defaults to `false`).
    pub allow_swap: bool,
}

impl Default for MemoryBudget {
    fn default() -> Self {
        Self {
            max_active_core_gib: HARD_ACTIVE_CORE_GIB,
            max_peak_rss_gib: HARD_PEAK_RSS_GIB,
            allow_swap: false,
        }
    }
}

impl MemoryBudget {
    /// Validates a [`MemorySnapshot`] against this budget.
    pub fn check(&self, snap: &MemorySnapshot) -> Result<(), CoreError> {
        let core = snap.active_core_gib();
        if core > self.max_active_core_gib {
            return Err(CoreError::MemoryBudgetViolated(format!(
                "active core {core:.3} GiB exceeds {:.3} GiB",
                self.max_active_core_gib
            )));
        }
        let rss = snap.rss_gib();
        if rss > self.max_peak_rss_gib {
            return Err(CoreError::MemoryBudgetViolated(format!(
                "rss {rss:.3} GiB exceeds {:.3} GiB",
                self.max_peak_rss_gib
            )));
        }
        if !self.allow_swap && snap.swap_delta_bytes > 0 {
            return Err(CoreError::MemoryBudgetViolated(format!(
                "swap delta {:.2} MB must be 0.0 MB",
                snap.swap_delta_mb()
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_accepts_qualified_80k_snapshot() {
        let budget = MemoryBudget::default();
        let snap = MemorySnapshot {
            active_shard_bytes: 10_131_267_680,
            dirty_footprint_bytes: 915_000_000,
            rss_bytes: 11_090_000_000,
            swap_delta_bytes: 0,
        };
        assert!(budget.check(&snap).is_ok());
    }

    #[test]
    fn budget_rejects_swap_and_overcap() {
        let budget = MemoryBudget::default();
        let swap = MemorySnapshot {
            active_shard_bytes: 10_131_267_680,
            dirty_footprint_bytes: 500_000_000,
            rss_bytes: 10_600_000_000,
            swap_delta_bytes: 1024,
        };
        assert!(budget.check(&swap).is_err());

        let over = MemorySnapshot {
            active_shard_bytes: 10_131_267_680,
            dirty_footprint_bytes: 3_000_000_000,
            rss_bytes: 10_600_000_000,
            swap_delta_bytes: 0,
        };
        assert!(budget.check(&over).is_err());
    }
}
