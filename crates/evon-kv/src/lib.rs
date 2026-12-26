//! HyperHadamard-rotated `Q4_0` KV quantization and `EVONSNAP` NVMe prefix snapshots.

pub mod paged;
pub mod q4;
pub mod snapshot;

pub use paged::{PagedKvPool, PAGE_TOKENS, QSA_MTP_KV_BYTES_PER_TOKEN, RECURRENT_SLOT_BYTES};
pub use q4::{pack_q4_0_block, unpack_q4_0_block, BlockQ4_0, Q4_0_BLOCK_SIZE};
pub use snapshot::{PrefixSnapshot, SnapshotHeader, SNAPSHOT_MAGIC, SNAPSHOT_VERSION};

/// Errors produced by KV quantization or snapshot persistence.
#[derive(Debug, thiserror::Error)]
pub enum KvError {
    /// Filesystem I/O failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// Snapshot magic, version, length, or CRC32 check failed.
    #[error("corrupt snapshot: {0}")]
    CorruptSnapshot(String),
}
