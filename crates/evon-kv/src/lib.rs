//! HyperHadamard-rotated `Q4_0` KV quantization and `EVONSNAP` NVMe prefix snapshots.

pub mod paged;
pub mod q4;
pub mod radix;
pub mod snapshot;

pub use paged::{PagedKvPool, PAGE_TOKENS, QSA_MTP_KV_BYTES_PER_TOKEN, RECURRENT_SLOT_BYTES};
pub use q4::{pack_q4_0_block, unpack_q4_0_block, BlockQ4_0, Q4_0_BLOCK_SIZE};
pub use radix::{
    marconi_utility_score, DivergenceDiag, HiRadixTree, HotRamSgaCache, SgaManifestEntry,
    SgaRadixManifest, SgaTier, SgaTierStats, HIRADIX_ALIGN_TOKENS, MAX_HIRADIX_PATHS,
    MAX_HIRADIX_PATH_TOKENS, SGA_RADIX_MANIFEST_FILENAME,
};
pub use snapshot::{
    canonical_scope_tag, checkpoint_fixed_state_bytes, compute_model_fingerprint,
    expected_v2_payload_bytes, hash_tokens_u64, kv_elem_bytes_for_tag, read_v2_header_and_tokens,
    read_v2_streaming_verified, write_v2_streaming_0600, CrcReadSource, CrcWriteSink,
    EnginePrefixCheckpoint, NvmeCheckpointEntry, NvmeCheckpointIndex, PrefixSnapshot,
    SnapshotHeader, SnapshotV2Header, CHECKPOINT_CONV_BYTES, CHECKPOINT_FIXED_STATE_BYTES,
    CHECKPOINT_MTP_H_PREV_BYTES, CHECKPOINT_MTP_RING_BYTES, CHECKPOINT_PLE_CONV_BYTES,
    CHECKPOINT_QSA_RING_BYTES, CHECKPOINT_SSM_BYTES, DEFAULT_NVME_CACHE_BYTES, KV_MODE_TAG_F16,
    KV_MODE_TAG_HADAMARD_Q4_0, MAX_EVONSNAP_V2_PAYLOAD_BYTES, MAX_EVONSNAP_V2_TOKENS,
    SNAPSHOT_MAGIC, SNAPSHOT_V2_HEADER_BYTES, SNAPSHOT_VERSION, SNAPSHOT_VERSION_V2,
};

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
