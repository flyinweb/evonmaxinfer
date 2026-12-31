//! Versioned NVMe prefix snapshot binary formats (`EVONSNAP` v1 & v2) with CRC32 integrity
//! verification, symlink rejection, `0o600` atomic write-then-rename persistence, bounded
//! streaming I/O, and a lightweight `20 GiB`-default LRU SSD checkpoint index.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crc32fast::Hasher;

use crate::radix::{
    marconi_utility_score, SgaManifestEntry, SgaRadixManifest, SgaTier, SgaTierStats,
};
use crate::{KvError, PAGE_TOKENS};

/// Binary magic header (`"EVONSNAP"`).
pub const SNAPSHOT_MAGIC: &[u8; 8] = b"EVONSNAP";

/// Legacy v1 format schema version.
pub const SNAPSHOT_VERSION: u32 = 1;

/// Full-engine Qwen4 (`30 GDN + 10 QSA + blk.40 MTP`) v2 checkpoint format version.
pub const SNAPSHOT_VERSION_V2: u32 = 2;

/// Fixed byte length of the v2 header on disk:
/// `magic(8) + version(4) + fingerprint(32) + kv_mode(1) + flags(1) + reserved(2) + n_tokens(4) + payload_len(8) + crc32(4) = 64`.
pub const SNAPSHOT_V2_HEADER_BYTES: u64 = 64;

/// Hard upper bound on v2 checkpoint payload bytes accepted from disk (`1 GiB`).
pub const MAX_EVONSNAP_V2_PAYLOAD_BYTES: u64 = 1024 * 1024 * 1024;

/// Hard upper bound on v2 token count (`262,144` tokens → `1 MiB` token array).
pub const MAX_EVONSNAP_V2_TOKENS: u32 = 262_144;

/// Default NVMe SSD checkpoint pool budget (`20 GiB`).
pub const DEFAULT_NVME_CACHE_BYTES: u64 = 20 * 1024 * 1024 * 1024;

/// `kv_mode_tag` value for uncompressed FP16 KV cache (`512 B/tok/head`).
pub const KV_MODE_TAG_F16: u8 = 0;

/// `kv_mode_tag` value for HyperHadamard-256 + `Q4_0` KV cache (`144 B/tok/head`).
pub const KV_MODE_TAG_HADAMARD_Q4_0: u8 = 1;

/// Number of QSA attention layers in Qwen4-35B-A3B.
pub const QWEN4_N_QSA_LAYERS: u64 = 10;

/// Number of DeltaNet recurrent layers in Qwen4-35B-A3B.
pub const QWEN4_N_GDN_LAYERS: u64 = 30;

/// DeltaNet SSM state bytes (`30 * 32 * 16_384 * 4 = 60 MiB`).
pub const CHECKPOINT_SSM_BYTES: u64 = QWEN4_N_GDN_LAYERS * 32 * 16_384 * 4;

/// Active DeltaNet conv state bytes (`30 * 3 * 8_192 * 4 = 2.8125 MiB`).
pub const CHECKPOINT_CONV_BYTES: u64 = QWEN4_N_GDN_LAYERS * 3 * 8_192 * 4;

/// PLE dilated causal conv state bytes (`9 * 8_192 * 4 = 0.28125 MiB`).
pub const CHECKPOINT_PLE_CONV_BYTES: u64 = 9 * 8_192 * 4;

/// QSA rolling raw indexer K ring bytes (`10 * 4 * 128 * 4 = 20 KiB`).
pub const CHECKPOINT_QSA_RING_BYTES: u64 = QWEN4_N_QSA_LAYERS * 4 * 128 * 4;

/// `blk.40` MTP `h_prev` hidden state bytes (`8_192 * 4 = 32 KiB`).
pub const CHECKPOINT_MTP_H_PREV_BYTES: u64 = 8_192 * 4;

/// `blk.40` MTP rolling raw indexer K ring bytes (`4 * 128 * 4 = 2 KiB`).
pub const CHECKPOINT_MTP_RING_BYTES: u64 = 4 * 128 * 4;

/// Exact fixed recurrent + ring + `h_prev` bytes in a full `has_mtp_kv = true` checkpoint (`66,213,888 B`).
pub const CHECKPOINT_FIXED_STATE_BYTES: u64 = CHECKPOINT_SSM_BYTES
    + CHECKPOINT_CONV_BYTES
    + CHECKPOINT_PLE_CONV_BYTES
    + CHECKPOINT_QSA_RING_BYTES
    + CHECKPOINT_MTP_H_PREV_BYTES
    + CHECKPOINT_MTP_RING_BYTES;

const FLAG_HAS_MTP_KV: u8 = 1 << 0;
const FLAG_PINNED: u8 = 1 << 1;

/// Returns per-head KV element bytes for a validated `kv_mode_tag`.
#[must_use]
pub const fn kv_elem_bytes_for_tag(kv_mode_tag: u8) -> Option<u64> {
    match kv_mode_tag {
        KV_MODE_TAG_F16 => Some(512),
        KV_MODE_TAG_HADAMARD_Q4_0 => Some(144),
        _ => None,
    }
}

/// Returns the exact fixed non-KV bytes for a v2 checkpoint (`has_mtp_kv` toggles `h_prev` + MTP ring).
#[must_use]
pub const fn checkpoint_fixed_state_bytes(has_mtp_kv: bool) -> u64 {
    let base = CHECKPOINT_SSM_BYTES
        + CHECKPOINT_CONV_BYTES
        + CHECKPOINT_PLE_CONV_BYTES
        + CHECKPOINT_QSA_RING_BYTES;
    if has_mtp_kv {
        base + CHECKPOINT_MTP_H_PREV_BYTES + CHECKPOINT_MTP_RING_BYTES
    } else {
        base
    }
}

/// Computes the exact expected payload byte length for a Qwen4 v2 checkpoint.
///
/// Enforces `n_tokens >= 64` and `n_tokens % PAGE_TOKENS == 0`.
pub fn expected_v2_payload_bytes(
    n_tokens: u32,
    kv_mode_tag: u8,
    has_mtp_kv: bool,
) -> Result<u64, KvError> {
    let nt = n_tokens as usize;
    if nt < PAGE_TOKENS || !nt.is_multiple_of(PAGE_TOKENS) || n_tokens > MAX_EVONSNAP_V2_TOKENS {
        return Err(KvError::CorruptSnapshot(format!(
            "invalid v2 n_tokens={n_tokens} (must be multiple of {PAGE_TOKENS} in {PAGE_TOKENS}..={MAX_EVONSNAP_V2_TOKENS})"
        )));
    }
    let elem = kv_elem_bytes_for_tag(kv_mode_tag).ok_or_else(|| {
        KvError::CorruptSnapshot(format!("unsupported kv_mode_tag={kv_mode_tag}"))
    })?;
    let n = n_tokens as u64;
    let qsa_kv_one = QWEN4_N_QSA_LAYERS * 2 * n * elem;
    let qsa_pooled = QWEN4_N_QSA_LAYERS * (n / 4) * 256;
    let mut total = checkpoint_fixed_state_bytes(has_mtp_kv) + qsa_kv_one * 2 + qsa_pooled;
    if has_mtp_kv {
        let mtp_n = n - 1;
        let mtp_kv_one = 2 * mtp_n * elem;
        let mtp_pooled = (mtp_n / 4) * 256;
        total += mtp_kv_one * 2 + mtp_pooled;
    }
    if total > MAX_EVONSNAP_V2_PAYLOAD_BYTES {
        return Err(KvError::CorruptSnapshot(format!(
            "v2 payload_len={total} exceeds cap {MAX_EVONSNAP_V2_PAYLOAD_BYTES}"
        )));
    }
    Ok(total)
}

/// Computes a deterministic 32-byte compatibility fingerprint using four domain-separated FNV-1a lanes.
#[must_use]
pub fn compute_model_fingerprint(fields: &[u64]) -> [u8; 32] {
    let seeds: [u64; 4] = [
        0xcbf2_9ce4_8422_2325,
        0x8422_2325_cbf2_9ce4,
        0x9e37_79b9_7f4a_7c15,
        0x517c_c1b7_2722_0a95,
    ];
    let mut out = [0u8; 32];
    for (lane, &seed) in seeds.iter().enumerate() {
        let mut h = seed ^ (lane as u64).wrapping_mul(0x0100_0000_01b3);
        for &v in fields {
            for b in v.to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            h ^= 0xff;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        out[lane * 8..(lane + 1) * 8].copy_from_slice(&h.to_le_bytes());
    }
    out
}

/// Returns the canonical privacy-preserving scope tag stored in filenames and index entries.
///
/// Using the hashed tag everywhere ensures scoped session checkpoints survive daemon restarts
/// and `NvmeCheckpointIndex::open` directory re-scans with zero plaintext scope leakage.
#[must_use]
pub fn canonical_scope_tag(scope: &str) -> String {
    let sh = hash_tokens_u64(&scope.bytes().map(u32::from).collect::<Vec<_>>());
    format!("scope_{sh:016x}")
}

/// Computes a deterministic 64-bit hash over a token sequence.
#[must_use]
pub fn hash_tokens_u64(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn reject_symlink(path: &Path) -> Result<(), KvError> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(KvError::CorruptSnapshot(format!(
                "refusing symlink snapshot path: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

fn ensure_private_dir(dir: &Path) -> Result<(), KvError> {
    if dir.exists() {
        reject_symlink(dir)?;
        return Ok(());
    }
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn open_private_temp(path: &Path) -> Result<File, KvError> {
    reject_symlink(path)?;
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let f = opts.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        f.set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    Ok(f)
}

fn update_v2_header_crc(
    h: &mut Hasher,
    fingerprint: &[u8; 32],
    kv_mode_tag: u8,
    flags: u8,
    n_tokens: u32,
    payload_len: u64,
) {
    h.update(SNAPSHOT_MAGIC);
    h.update(&SNAPSHOT_VERSION_V2.to_le_bytes());
    h.update(fingerprint);
    h.update(&[kv_mode_tag, flags, 0, 0]);
    h.update(&n_tokens.to_le_bytes());
    h.update(&payload_len.to_le_bytes());
}

fn encode_v2_header(
    fingerprint: &[u8; 32],
    kv_mode_tag: u8,
    flags: u8,
    n_tokens: u32,
    payload_len: u64,
    crc32: u32,
) -> [u8; SNAPSHOT_V2_HEADER_BYTES as usize] {
    let mut buf = [0u8; SNAPSHOT_V2_HEADER_BYTES as usize];
    buf[0..8].copy_from_slice(SNAPSHOT_MAGIC);
    buf[8..12].copy_from_slice(&SNAPSHOT_VERSION_V2.to_le_bytes());
    buf[12..44].copy_from_slice(fingerprint);
    buf[44] = kv_mode_tag;
    buf[45] = flags;
    buf[46] = 0;
    buf[47] = 0;
    buf[48..52].copy_from_slice(&n_tokens.to_le_bytes());
    buf[52..60].copy_from_slice(&payload_len.to_le_bytes());
    buf[60..64].copy_from_slice(&crc32.to_le_bytes());
    buf
}

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Metadata stored in a legacy v1 `EVONSNAP` header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotHeader {
    /// Number of prompt tokens encoded in this snapshot.
    pub n_tokens: u64,
    /// Active KV rotation flag (`true` when HyperHadamard-256 rotated).
    pub kv_hadamard: bool,
    /// Payload length in bytes.
    pub payload_len: u64,
    /// CRC32 checksum computed over header metadata + payload bytes.
    pub crc32: u32,
}

/// Complete legacy v1 prefix snapshot container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixSnapshot {
    /// Parsed/verified snapshot header.
    pub header: SnapshotHeader,
    /// Serialized KV + recurrent DeltaNet state bytes.
    pub payload: Vec<u8>,
}

impl PrefixSnapshot {
    /// Constructs a new v1 snapshot and computes its CRC32 checksum.
    #[must_use]
    pub fn new(n_tokens: u64, kv_hadamard: bool, payload: Vec<u8>) -> Self {
        let crc32 = Self::compute_crc(n_tokens, kv_hadamard, &payload);
        Self {
            header: SnapshotHeader {
                n_tokens,
                kv_hadamard,
                payload_len: payload.len() as u64,
                crc32,
            },
            payload,
        }
    }

    fn compute_crc(n_tokens: u64, kv_hadamard: bool, payload: &[u8]) -> u32 {
        let mut h = Hasher::new();
        h.update(SNAPSHOT_MAGIC);
        h.update(&SNAPSHOT_VERSION.to_le_bytes());
        h.update(&n_tokens.to_le_bytes());
        h.update(&[u8::from(kv_hadamard)]);
        h.update(&(payload.len() as u64).to_le_bytes());
        h.update(payload);
        h.finalize()
    }

    /// Atomically persists the snapshot via temp-file write + `sync_all` + rename (`0o600` on Unix).
    pub fn save_atomic(&self, path: impl AsRef<Path>) -> Result<(), KvError> {
        let target = path.as_ref();
        reject_symlink(target)?;
        let tmp = target.with_extension("evonsnap.tmp");
        {
            let mut f = open_private_temp(&tmp)?;
            f.write_all(SNAPSHOT_MAGIC)?;
            f.write_all(&SNAPSHOT_VERSION.to_le_bytes())?;
            f.write_all(&self.header.n_tokens.to_le_bytes())?;
            f.write_all(&[u8::from(self.header.kv_hadamard)])?;
            f.write_all(&self.header.payload_len.to_le_bytes())?;
            f.write_all(&self.header.crc32.to_le_bytes())?;
            f.write_all(&self.payload)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, target)?;
        Ok(())
    }

    /// Loads and strictly validates magic, version, length, and CRC32 checksum.
    pub fn load_verified(path: impl AsRef<Path>) -> Result<Self, KvError> {
        let target = path.as_ref();
        reject_symlink(target)?;
        let meta = fs::symlink_metadata(target)?;
        let file_len = meta.len();
        const FIXED_LEN: u64 = 8 + 4 + 8 + 1 + 8 + 4;
        if file_len < FIXED_LEN {
            return Err(KvError::CorruptSnapshot("v1 snapshot truncated".into()));
        }
        let mut f = File::open(target)?;
        let mut fixed = [0u8; FIXED_LEN as usize];
        f.read_exact(&mut fixed)?;
        if &fixed[0..8] != SNAPSHOT_MAGIC {
            return Err(KvError::CorruptSnapshot("bad EVONSNAP magic".into()));
        }
        let version = u32::from_le_bytes(fixed[8..12].try_into().unwrap());
        if version != SNAPSHOT_VERSION {
            return Err(KvError::CorruptSnapshot(format!(
                "unsupported version {version}"
            )));
        }
        let n_tokens = u64::from_le_bytes(fixed[12..20].try_into().unwrap());
        let kv_hadamard = fixed[20] != 0;
        let payload_len = u64::from_le_bytes(fixed[21..29].try_into().unwrap());
        let expected_crc = u32::from_le_bytes(fixed[29..33].try_into().unwrap());
        if FIXED_LEN.saturating_add(payload_len) != file_len
            || payload_len > MAX_EVONSNAP_V2_PAYLOAD_BYTES
        {
            return Err(KvError::CorruptSnapshot("payload length mismatch".into()));
        }

        let mut payload = vec![0u8; payload_len as usize];
        f.read_exact(&mut payload)?;
        let actual_crc = Self::compute_crc(n_tokens, kv_hadamard, &payload);
        if actual_crc != expected_crc {
            return Err(KvError::CorruptSnapshot(format!(
                "crc32 mismatch: expected={expected_crc:#x}, got={actual_crc:#x}"
            )));
        }
        Ok(Self {
            header: SnapshotHeader {
                n_tokens,
                kv_hadamard,
                payload_len,
                crc32: expected_crc,
            },
            payload,
        })
    }
}

/// Verified metadata stored in an `EVONSNAP` v2 header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotV2Header {
    /// Deterministic model/tokenizer compatibility fingerprint.
    pub model_fingerprint: [u8; 32],
    /// KV encoding tag (`KV_MODE_TAG_F16` or `KV_MODE_TAG_HADAMARD_Q4_0`).
    pub kv_mode_tag: u8,
    /// `true` when `blk.40` MTP KV + `idx_k_ring` + `h_prev` are included.
    pub has_mtp_kv: bool,
    /// `true` for startup cartridges exempt from LRU eviction.
    pub pinned: bool,
    /// Exact cached prefix length (strictly a multiple of `PAGE_TOKENS = 64`).
    pub n_tokens: u32,
    /// Exact payload length in bytes.
    pub payload_len: u64,
    /// CRC32 checksum over header metadata + tokens + payload.
    pub crc32: u32,
}

/// Full-engine v2 prefix checkpoint container (primarily used in tests and small buffers).
///
/// For zero-heap-spike production persistence, use [`write_v2_streaming_0600`] and
/// [`read_v2_streaming_verified`] directly into unified-memory Metal buffers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnginePrefixCheckpoint {
    /// Parsed/verified v2 header.
    pub header: SnapshotV2Header,
    /// Exact prefix token IDs (`len() == header.n_tokens`).
    pub tokens: Vec<u32>,
    /// Compact serialized section payload (`len() == header.payload_len`).
    pub payload: Vec<u8>,
}

impl EnginePrefixCheckpoint {
    /// Constructs a validated v2 checkpoint container and computes its CRC32 checksum.
    pub fn new(
        model_fingerprint: [u8; 32],
        kv_mode_tag: u8,
        has_mtp_kv: bool,
        pinned: bool,
        tokens: Vec<u32>,
        payload: Vec<u8>,
    ) -> Result<Self, KvError> {
        let n_tokens = u32::try_from(tokens.len())
            .map_err(|_| KvError::CorruptSnapshot("token count overflow".into()))?;
        let expected_len = expected_v2_payload_bytes(n_tokens, kv_mode_tag, has_mtp_kv)?;
        if payload.len() as u64 != expected_len {
            return Err(KvError::CorruptSnapshot(format!(
                "v2 payload length mismatch: expected={expected_len}, got={}",
                payload.len()
            )));
        }
        let flags = (u8::from(has_mtp_kv) * FLAG_HAS_MTP_KV) | (u8::from(pinned) * FLAG_PINNED);
        let mut h = Hasher::new();
        update_v2_header_crc(
            &mut h,
            &model_fingerprint,
            kv_mode_tag,
            flags,
            n_tokens,
            expected_len,
        );
        for &t in &tokens {
            h.update(&t.to_le_bytes());
        }
        h.update(&payload);
        let crc32 = h.finalize();
        Ok(Self {
            header: SnapshotV2Header {
                model_fingerprint,
                kv_mode_tag,
                has_mtp_kv,
                pinned,
                n_tokens,
                payload_len: expected_len,
                crc32,
            },
            tokens,
            payload,
        })
    }

    /// Atomically saves the v2 checkpoint with `0o600` permissions on Unix.
    pub fn save_atomic_0600(&self, path: impl AsRef<Path>) -> Result<(), KvError> {
        let expected = self.header.payload_len;
        write_v2_streaming_0600(
            path.as_ref(),
            self.header.model_fingerprint,
            self.header.kv_mode_tag,
            self.header.has_mtp_kv,
            self.header.pinned,
            &self.tokens,
            expected,
            |sink| sink.write_all(&self.payload),
        )?;
        Ok(())
    }

    /// Loads and strictly validates a v2 checkpoint for the expected model fingerprint and KV mode.
    pub fn load_verified_for_model(
        path: impl AsRef<Path>,
        expected_fingerprint: &[u8; 32],
        expected_kv_mode_tag: u8,
    ) -> Result<Self, KvError> {
        let (header, tokens) =
            read_v2_header_and_tokens(path.as_ref(), expected_fingerprint, expected_kv_mode_tag)?;
        let mut payload = vec![0u8; header.payload_len as usize];
        let mut filled = 0usize;
        let got_hdr = read_v2_streaming_verified(
            path.as_ref(),
            expected_fingerprint,
            expected_kv_mode_tag,
            |r, len| {
                r.read_exact(&mut payload[filled..filled + len])?;
                filled += len;
                Ok(())
            },
        )?;
        debug_assert_eq!(got_hdr.0.crc32, header.crc32);
        Ok(Self {
            header,
            tokens,
            payload,
        })
    }
}

/// Hashing writer passed to [`write_v2_streaming_0600`] so payload bytes never buffer on heap.
pub struct CrcWriteSink<'a> {
    writer: &'a mut BufWriter<File>,
    hasher: &'a mut Hasher,
    written: u64,
}

impl CrcWriteSink<'_> {
    /// Streams raw bytes directly to disk while updating CRC32 and tracking total byte count.
    pub fn write_all(&mut self, bytes: &[u8]) -> Result<(), KvError> {
        self.writer.write_all(bytes)?;
        self.hasher.update(bytes);
        self.written = self.written.saturating_add(bytes.len() as u64);
        Ok(())
    }

    /// Total payload bytes written so far.
    #[must_use]
    pub fn bytes_written(&self) -> u64 {
        self.written
    }
}

/// Streams an `EVONSNAP` v2 file atomically to disk with `0o600` permissions (zero large heap copy).
///
/// Writes a placeholder header, streams tokens + payload while hashing CRC32, seeks back to write
/// the finalized header, `sync_all`s, and atomically renames into place.
#[allow(clippy::too_many_arguments)]
pub fn write_v2_streaming_0600(
    target: &Path,
    model_fingerprint: [u8; 32],
    kv_mode_tag: u8,
    has_mtp_kv: bool,
    pinned: bool,
    tokens: &[u32],
    expected_payload_len: u64,
    write_payload: impl FnOnce(&mut CrcWriteSink<'_>) -> Result<(), KvError>,
) -> Result<(SnapshotV2Header, u64), KvError> {
    reject_symlink(target)?;
    if let Some(parent) = target.parent() {
        ensure_private_dir(parent)?;
    }
    let n_tokens = u32::try_from(tokens.len())
        .map_err(|_| KvError::CorruptSnapshot("token count overflow".into()))?;
    let exact_len = expected_v2_payload_bytes(n_tokens, kv_mode_tag, has_mtp_kv)?;
    if expected_payload_len != exact_len {
        return Err(KvError::CorruptSnapshot(format!(
            "v2 expected_payload_len={expected_payload_len} != exact={exact_len}"
        )));
    }
    let flags = (u8::from(has_mtp_kv) * FLAG_HAS_MTP_KV) | (u8::from(pinned) * FLAG_PINNED);
    let tmp = target.with_extension("evonsnap.tmp");

    let write_res: Result<(SnapshotV2Header, u64), KvError> = (|| {
        let file = open_private_temp(&tmp)?;
        configure_nocache(&file);
        let mut writer = BufWriter::with_capacity(256 * 1024, file);
        let placeholder = [0u8; SNAPSHOT_V2_HEADER_BYTES as usize];
        writer.write_all(&placeholder)?;

        let mut hasher = Hasher::new();
        update_v2_header_crc(
            &mut hasher,
            &model_fingerprint,
            kv_mode_tag,
            flags,
            n_tokens,
            exact_len,
        );
        for &t in tokens {
            let le = t.to_le_bytes();
            writer.write_all(&le)?;
            hasher.update(&le);
        }

        let written = {
            let mut sink = CrcWriteSink {
                writer: &mut writer,
                hasher: &mut hasher,
                written: 0,
            };
            write_payload(&mut sink)?;
            sink.bytes_written()
        };
        if written != exact_len {
            return Err(KvError::CorruptSnapshot(format!(
                "v2 streamed byte mismatch: expected={exact_len}, wrote={written}"
            )));
        }
        let crc32 = hasher.finalize();
        let header_bytes = encode_v2_header(
            &model_fingerprint,
            kv_mode_tag,
            flags,
            n_tokens,
            exact_len,
            crc32,
        );

        writer.flush()?;
        let mut file = writer
            .into_inner()
            .map_err(|e| KvError::Io(e.into_error()))?;
        file.seek(SeekFrom::Start(0))?;
        file.write_all(&header_bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, target)?;

        let file_bytes = SNAPSHOT_V2_HEADER_BYTES + (n_tokens as u64) * 4 + exact_len;
        Ok((
            SnapshotV2Header {
                model_fingerprint,
                kv_mode_tag,
                has_mtp_kv,
                pinned,
                n_tokens,
                payload_len: exact_len,
                crc32,
            },
            file_bytes,
        ))
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

fn configure_nocache(file: &File) {
    #[cfg(target_os = "macos")]
    {
        use std::os::fd::AsRawFd;
        // SAFETY: `file` owns a valid open fd; `F_NOCACHE` disables XNU UBC caching so a 20 GiB
        // NVMe checkpoint pool never evicts GGUF weight pages or triggers swap on 16 GB Macs.
        let _ = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1) };
    }
    #[cfg(not(target_os = "macos"))]
    let _ = file;
}

fn parse_and_validate_v2_header(
    buf: &[u8; SNAPSHOT_V2_HEADER_BYTES as usize],
    file_len: u64,
    expected_fingerprint: &[u8; 32],
    expected_kv_mode_tag: u8,
) -> Result<SnapshotV2Header, KvError> {
    if &buf[0..8] != SNAPSHOT_MAGIC {
        return Err(KvError::CorruptSnapshot("bad EVONSNAP magic".into()));
    }
    let version = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    if version != SNAPSHOT_VERSION_V2 {
        return Err(KvError::CorruptSnapshot(format!(
            "unsupported EVONSNAP version {version} (expected {SNAPSHOT_VERSION_V2})"
        )));
    }
    let mut model_fingerprint = [0u8; 32];
    model_fingerprint.copy_from_slice(&buf[12..44]);
    if &model_fingerprint != expected_fingerprint {
        return Err(KvError::CorruptSnapshot(
            "EVONSNAP v2 model fingerprint mismatch".into(),
        ));
    }
    let kv_mode_tag = buf[44];
    if kv_mode_tag != expected_kv_mode_tag {
        return Err(KvError::CorruptSnapshot(format!(
            "EVONSNAP v2 kv_mode mismatch: file={kv_mode_tag}, expected={expected_kv_mode_tag}"
        )));
    }
    let flags = buf[45];
    let has_mtp_kv = (flags & FLAG_HAS_MTP_KV) != 0;
    let pinned = (flags & FLAG_PINNED) != 0;
    let n_tokens = u32::from_le_bytes(buf[48..52].try_into().unwrap());
    let payload_len = u64::from_le_bytes(buf[52..60].try_into().unwrap());
    let crc32 = u32::from_le_bytes(buf[60..64].try_into().unwrap());

    let exact_len = expected_v2_payload_bytes(n_tokens, kv_mode_tag, has_mtp_kv)?;
    if payload_len != exact_len {
        return Err(KvError::CorruptSnapshot(format!(
            "EVONSNAP v2 payload_len mismatch: header={payload_len}, expected={exact_len}"
        )));
    }
    let expected_file_len = SNAPSHOT_V2_HEADER_BYTES
        .saturating_add((n_tokens as u64) * 4)
        .saturating_add(exact_len);
    if file_len != expected_file_len {
        return Err(KvError::CorruptSnapshot(format!(
            "EVONSNAP v2 file size mismatch: disk={file_len}, expected={expected_file_len}"
        )));
    }
    Ok(SnapshotV2Header {
        model_fingerprint,
        kv_mode_tag,
        has_mtp_kv,
        pinned,
        n_tokens,
        payload_len,
        crc32,
    })
}

/// Reads and validates ONLY the v2 header and token list (without reading the multi-MB payload).
///
/// Safe for fast startup directory indexing of a `20 GiB` NVMe cache pool in `< 10 ms`.
pub fn read_v2_header_and_tokens(
    target: &Path,
    expected_fingerprint: &[u8; 32],
    expected_kv_mode_tag: u8,
) -> Result<(SnapshotV2Header, Vec<u32>), KvError> {
    reject_symlink(target)?;
    let meta = fs::symlink_metadata(target)?;
    if meta.len() < SNAPSHOT_V2_HEADER_BYTES {
        return Err(KvError::CorruptSnapshot("EVONSNAP v2 truncated".into()));
    }
    let mut f = File::open(target)?;
    let mut hbuf = [0u8; SNAPSHOT_V2_HEADER_BYTES as usize];
    f.read_exact(&mut hbuf)?;
    let header = parse_and_validate_v2_header(
        &hbuf,
        meta.len(),
        expected_fingerprint,
        expected_kv_mode_tag,
    )?;
    let mut tbytes = vec![0u8; (header.n_tokens as usize) * 4];
    f.read_exact(&mut tbytes)?;
    let tokens = tbytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    Ok((header, tokens))
}

/// Hashing reader passed to [`read_v2_streaming_verified`].
pub struct CrcReadSource<'a> {
    reader: &'a mut BufReader<File>,
    hasher: &'a mut Hasher,
    read_bytes: u64,
}

impl CrcReadSource<'_> {
    /// Reads exactly `dst.len()` bytes directly into `dst` while updating CRC32.
    pub fn read_exact(&mut self, dst: &mut [u8]) -> Result<(), KvError> {
        self.reader.read_exact(dst)?;
        self.hasher.update(dst);
        self.read_bytes = self.read_bytes.saturating_add(dst.len() as u64);
        Ok(())
    }

    /// Reads and discards exactly `count` trailing bytes while still updating CRC32
    /// (used when a target-only paged slot restores a checkpoint containing optional MTP KV).
    pub fn skip_exact(&mut self, mut count: u64) -> Result<(), KvError> {
        let mut scratch = [0u8; 16 * 1024];
        while count > 0 {
            let chunk = count.min(scratch.len() as u64) as usize;
            self.reader.read_exact(&mut scratch[..chunk])?;
            self.hasher.update(&scratch[..chunk]);
            self.read_bytes = self.read_bytes.saturating_add(chunk as u64);
            count -= chunk as u64;
        }
        Ok(())
    }
}

/// Streams a v2 checkpoint directly from disk into caller-owned buffers while verifying CRC32.
pub fn read_v2_streaming_verified(
    target: &Path,
    expected_fingerprint: &[u8; 32],
    expected_kv_mode_tag: u8,
    read_payload: impl FnOnce(&mut CrcReadSource<'_>, usize) -> Result<(), KvError>,
) -> Result<(SnapshotV2Header, Vec<u32>), KvError> {
    reject_symlink(target)?;
    let meta = fs::symlink_metadata(target)?;
    if meta.len() < SNAPSHOT_V2_HEADER_BYTES {
        return Err(KvError::CorruptSnapshot("EVONSNAP v2 truncated".into()));
    }
    let file = File::open(target)?;
    configure_nocache(&file);
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut hbuf = [0u8; SNAPSHOT_V2_HEADER_BYTES as usize];
    reader.read_exact(&mut hbuf)?;
    let header = parse_and_validate_v2_header(
        &hbuf,
        meta.len(),
        expected_fingerprint,
        expected_kv_mode_tag,
    )?;

    let flags =
        (u8::from(header.has_mtp_kv) * FLAG_HAS_MTP_KV) | (u8::from(header.pinned) * FLAG_PINNED);
    let mut hasher = Hasher::new();
    update_v2_header_crc(
        &mut hasher,
        &header.model_fingerprint,
        header.kv_mode_tag,
        flags,
        header.n_tokens,
        header.payload_len,
    );

    let mut tbytes = vec![0u8; (header.n_tokens as usize) * 4];
    reader.read_exact(&mut tbytes)?;
    hasher.update(&tbytes);
    let tokens: Vec<u32> = tbytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let payload_len_usize = usize::try_from(header.payload_len)
        .map_err(|_| KvError::CorruptSnapshot("payload_len overflow".into()))?;
    let consumed = {
        let mut src = CrcReadSource {
            reader: &mut reader,
            hasher: &mut hasher,
            read_bytes: 0,
        };
        read_payload(&mut src, payload_len_usize)?;
        src.read_bytes
    };
    if consumed != header.payload_len {
        return Err(KvError::CorruptSnapshot(format!(
            "v2 consumed bytes mismatch: expected={}, got={consumed}",
            header.payload_len
        )));
    }
    let actual_crc = hasher.finalize();
    if actual_crc != header.crc32 {
        return Err(KvError::CorruptSnapshot(format!(
            "EVONSNAP v2 crc32 mismatch: expected={:#x}, got={actual_crc:#x}",
            header.crc32
        )));
    }
    Ok((header, tokens))
}

/// Lightweight in-memory metadata entry for one `.evonsnap` v2 file on NVMe SSD.
#[derive(Debug, Clone)]
pub struct NvmeCheckpointEntry {
    /// Absolute or relative file path on NVMe SSD.
    pub path: PathBuf,
    /// Optional tenant isolation scope (`None` = global system/tools cartridge or auto-anchor).
    pub scope: Option<String>,
    /// Friendly label (e.g. `"pi-agent-low"`, `"auto-sys"`, `"session-tail"`).
    pub label: String,
    /// Exact cached prefix tokens (strictly a multiple of `PAGE_TOKENS = 64`).
    pub tokens: Vec<u32>,
    /// `true` if `blk.40` MTP state is persisted inside this file.
    pub has_mtp_kv: bool,
    /// `true` if exempt from LRU eviction.
    pub pinned: bool,
    /// `true` if this entry marks a scope anchor or system auto-anchor.
    pub is_anchor: bool,
    /// Total file size on SSD in bytes.
    pub file_bytes: u64,
    /// Monotonic LRU access counter.
    pub last_access: u64,
    /// Creation timestamp (UNIX epoch ms).
    pub created_ms: u64,
    /// Oracle 4-zone storage tier (`Keep`, `Default`, `Recycle`, `Pga`).
    pub tier: SgaTier,
    /// Optional owning dynamic pack ID (used for `Keep -> Recycle` generation demotion).
    pub pack_id: Option<String>,
    /// Monotonic pack generation counter.
    pub generation: u64,
    /// Cumulative cache hits serving this checkpoint (Marconi utility numerator).
    pub hit_count: u64,
    /// Estimated prefill compute saved per hit in milliseconds (Marconi utility numerator).
    pub saved_compute_ms: f64,
}

/// Bounded NVMe SSD checkpoint index (`20 GiB` default, `< 4 MiB` RAM metadata).
///
/// Only headers and token arrays reside in RAM; multi-MB tensor payloads stream directly between
/// SSD and Metal `StorageModeShared` buffers on demand.
#[derive(Debug)]
pub struct NvmeCheckpointIndex {
    dir: PathBuf,
    max_disk_bytes: u64,
    total_disk_bytes: u64,
    access_clock: u64,
    entries: HashMap<String, NvmeCheckpointEntry>,
}

impl NvmeCheckpointIndex {
    /// Opens (creating with `0o700` if needed) an NVMe checkpoint directory and indexes valid v2 files.
    pub fn open(
        dir: impl Into<PathBuf>,
        max_disk_bytes: u64,
        expected_fingerprint: &[u8; 32],
        expected_kv_mode_tag: u8,
    ) -> Result<Self, KvError> {
        let dir = dir.into();
        ensure_private_dir(&dir)?;
        let mut idx = Self {
            dir,
            max_disk_bytes,
            total_disk_bytes: 0,
            access_clock: 0,
            entries: HashMap::new(),
        };
        idx.scan_existing(expected_fingerprint, expected_kv_mode_tag)?;
        Ok(idx)
    }

    fn scan_existing(
        &mut self,
        expected_fingerprint: &[u8; 32],
        expected_kv_mode_tag: u8,
    ) -> Result<(), KvError> {
        let manifest = SgaRadixManifest::load_or_default(&self.dir);
        let rd = match fs::read_dir(&self.dir) {
            Ok(r) => r,
            Err(_) => return Ok(()),
        };
        for item in rd.flatten() {
            let path = item.path();
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if !name.ends_with(".evonsnap") {
                continue;
            }
            // Skip symlinks or incompatible/stale snapshots cleanly without crashing startup.
            let Ok((hdr, tokens)) =
                read_v2_header_and_tokens(&path, expected_fingerprint, expected_kv_mode_tag)
            else {
                continue;
            };
            let file_bytes = fs::symlink_metadata(&path).map(|m| m.len()).unwrap_or(0);
            let (scope, label, is_anchor) = parse_entry_filename(name);
            let meta = manifest.entries.get(name);
            let default_tier = if hdr.pinned {
                SgaTier::Keep
            } else if scope.is_some() {
                SgaTier::Pga
            } else {
                SgaTier::Default
            };
            let tier = meta.map_or(default_tier, |m| m.tier);
            let pinned = tier == SgaTier::Keep || (hdr.pinned && meta.is_none());
            let last_access = match meta {
                None => {
                    self.access_clock += 1;
                    self.access_clock
                }
                Some(m) => {
                    if m.last_access > self.access_clock {
                        self.access_clock = m.last_access;
                    }
                    m.last_access
                }
            };
            self.total_disk_bytes = self.total_disk_bytes.saturating_add(file_bytes);
            self.entries.insert(
                name.to_string(),
                NvmeCheckpointEntry {
                    path,
                    scope,
                    label,
                    tokens,
                    has_mtp_kv: hdr.has_mtp_kv,
                    pinned,
                    is_anchor,
                    file_bytes,
                    last_access,
                    created_ms: now_unix_ms(),
                    tier,
                    pack_id: meta.and_then(|m| m.pack_id.clone()),
                    generation: meta.map_or(0, |m| m.generation),
                    hit_count: meta.map_or(0, |m| m.hit_count),
                    saved_compute_ms: meta.map_or(0.0, |m| m.saved_compute_ms),
                },
            );
        }
        Ok(())
    }

    /// Persists Oracle SGA / Marconi metadata atomically to `sga_radix_manifest.json` (`0o600`).
    pub fn persist_manifest(&self) {
        let mut entries = std::collections::BTreeMap::new();
        for (name, e) in &self.entries {
            entries.insert(
                name.clone(),
                SgaManifestEntry {
                    tier: e.tier,
                    pack_id: e.pack_id.clone(),
                    generation: e.generation,
                    hit_count: e.hit_count,
                    saved_compute_ms: e.saved_compute_ms,
                    last_access: e.last_access,
                },
            );
        }
        let mf = SgaRadixManifest {
            version: 1,
            entries,
        };
        let _ = mf.save_atomic_0600(&self.dir);
    }

    /// Backing directory path.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Configured SSD byte ceiling.
    #[must_use]
    pub fn max_disk_bytes(&self) -> u64 {
        self.max_disk_bytes
    }

    /// Current total bytes occupied by indexed `.evonsnap` files.
    #[must_use]
    pub fn total_disk_bytes(&self) -> u64 {
        self.total_disk_bytes
    }

    /// Number of indexed checkpoints on SSD.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when zero checkpoints are indexed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of pinned startup cartridges (`SGA_KEEP` or pinned).
    #[must_use]
    pub fn pinned_count(&self) -> usize {
        self.entries
            .values()
            .filter(|e| e.pinned || e.tier == SgaTier::Keep)
            .count()
    }

    /// Returns aggregated counts and SSD bytes across all 4 Oracle SGA/PGA zones.
    #[must_use]
    pub fn tier_stats(&self) -> SgaTierStats {
        let mut st = SgaTierStats::default();
        for e in self.entries.values() {
            match e.tier {
                SgaTier::Keep => {
                    st.keep_entries += 1;
                    st.keep_bytes = st.keep_bytes.saturating_add(e.file_bytes);
                }
                SgaTier::Default => {
                    st.default_entries += 1;
                    st.default_bytes = st.default_bytes.saturating_add(e.file_bytes);
                }
                SgaTier::Recycle => {
                    st.recycle_entries += 1;
                    st.recycle_bytes = st.recycle_bytes.saturating_add(e.file_bytes);
                }
                SgaTier::Pga => {
                    st.pga_entries += 1;
                    st.pga_bytes = st.pga_bytes.saturating_add(e.file_bytes);
                }
            }
        }
        st
    }

    /// Records a cache hit and estimated saved prefill milliseconds for Marconi utility scoring.
    pub fn record_hit(&mut self, path: &Path, saved_compute_ms: f64) {
        if let Some(e) = self.entries.values_mut().find(|e| e.path == path) {
            self.access_clock += 1;
            e.last_access = self.access_clock;
            e.hit_count = e.hit_count.saturating_add(1);
            if saved_compute_ms > 0.0 {
                e.saved_compute_ms = saved_compute_ms;
            }
        }
    }

    /// Demotes prior generations of `pack_id` from `SGA_KEEP -> SGA_RECYCLE` (enabling `0 ms`
    /// instant rollback while marking them eligible for eviction under SSD pressure).
    pub fn demote_pack_to_recycle(&mut self, pack_id: &str, keep_generation: u64) -> usize {
        let mut demoted = 0usize;
        for e in self.entries.values_mut() {
            if e.pack_id.as_deref() == Some(pack_id)
                && e.generation < keep_generation
                && e.tier == SgaTier::Keep
            {
                e.tier = SgaTier::Recycle;
                e.pinned = false;
                demoted += 1;
            }
        }
        if demoted > 0 {
            self.persist_manifest();
        }
        demoted
    }

    /// Promotes an exact matching `SGA_RECYCLE` or `SGA_DEFAULT` checkpoint to `SGA_KEEP`
    /// (`< 1 ms`, `0` GPU recompute).
    pub fn promote_recycle_if_exact(
        &mut self,
        tokens: &[u32],
        scope: Option<&str>,
        require_mtp: bool,
        pack_id: &str,
        generation: u64,
    ) -> Option<NvmeCheckpointEntry> {
        let want_scope = scope.map(canonical_scope_tag);
        let key = self
            .entries
            .iter()
            .find(|(_, e)| {
                e.tokens == tokens
                    && (!require_mtp || e.has_mtp_kv)
                    && (e.scope.is_none() || e.scope.as_deref() == want_scope.as_deref())
                    && matches!(e.tier, SgaTier::Recycle | SgaTier::Default | SgaTier::Keep)
            })
            .map(|(k, _)| k.clone())?;
        self.access_clock += 1;
        let clk = self.access_clock;
        let ent = {
            let e = self.entries.get_mut(&key)?;
            e.tier = SgaTier::Keep;
            e.pinned = true;
            e.pack_id = Some(pack_id.to_string());
            e.generation = generation;
            e.last_access = clk;
            e.clone()
        };
        self.persist_manifest();
        Some(ent)
    }

    /// Removes or demotes all entries owned by `pack_id`.
    pub fn remove_pack(&mut self, pack_id: &str, purge_disk: bool) -> usize {
        if !purge_disk {
            return self.demote_pack_to_recycle(pack_id, u64::MAX);
        }
        let keys: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, e)| e.pack_id.as_deref() == Some(pack_id))
            .map(|(k, _)| k.clone())
            .collect();
        let count = keys.len();
        for k in keys {
            if let Some(e) = self.entries.remove(&k) {
                let _ = fs::remove_file(&e.path);
                self.total_disk_bytes = self.total_disk_bytes.saturating_sub(e.file_bytes);
            }
        }
        if count > 0 {
            self.persist_manifest();
        }
        count
    }

    /// Iterates over indexed metadata entries.
    pub fn entries(&self) -> impl Iterator<Item = &NvmeCheckpointEntry> {
        self.entries.values()
    }

    /// Computes a safe canonical filename inside `self.dir`.
    #[must_use]
    pub fn filename_for(
        &self,
        scope: Option<&str>,
        label: &str,
        tokens: &[u32],
        is_anchor: bool,
    ) -> String {
        let th = hash_tokens_u64(tokens);
        let safe_label: String = label
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .take(32)
            .collect();
        let kind = if is_anchor { "a" } else { "t" };
        match scope {
            Some(s) => {
                let sh = hash_tokens_u64(&s.bytes().map(u32::from).collect::<Vec<_>>());
                format!("s_{sh:016x}_{kind}_{safe_label}_{th:016x}.evonsnap")
            }
            None => format!("g_{kind}_{safe_label}_{th:016x}.evonsnap"),
        }
    }

    /// Returns the full safe path for a filename returned by [`Self::filename_for`].
    #[must_use]
    pub fn path_for(&self, filename: &str) -> PathBuf {
        self.dir.join(filename)
    }

    /// Looks up an entry matching an exact token sequence (either global or within `scope`).
    #[must_use]
    pub fn find_exact(
        &self,
        tokens: &[u32],
        scope: Option<&str>,
        require_mtp: bool,
    ) -> Option<&NvmeCheckpointEntry> {
        let want_scope = scope.map(canonical_scope_tag);
        self.entries.values().find(|e| {
            e.tokens == tokens
                && (!require_mtp || e.has_mtp_kv)
                && (e.scope.is_none() || e.scope.as_deref() == want_scope.as_deref())
        })
    }

    /// Finds the longest strictly-matching prefix checkpoint (`len < tokens.len()`) accessible
    /// to `scope` (checks `scope`-private checkpoints, auto-learned global anchors, and pinned
    /// startup cartridges).
    #[must_use]
    pub fn find_lcp_key(
        &mut self,
        tokens: &[u32],
        scope: Option<&str>,
        require_mtp: bool,
        allow_pinned: bool,
    ) -> Option<NvmeCheckpointEntry> {
        let want_scope = scope.map(canonical_scope_tag);
        let mut best_key: Option<String> = None;
        let mut best_len = 0usize;
        for (k, e) in &self.entries {
            if e.tier == SgaTier::Recycle {
                continue;
            }
            if (e.pinned || e.tier == SgaTier::Keep) && !allow_pinned {
                continue;
            }
            if require_mtp && !e.has_mtp_kv {
                continue;
            }
            let visible = match (&e.scope, want_scope.as_deref()) {
                (None, _) => true,
                (Some(es), Some(rs)) => es == rs,
                (Some(_), None) => false,
            };
            if !visible {
                continue;
            }
            let elen = e.tokens.len();
            if elen >= tokens.len() || elen <= best_len {
                continue;
            }
            if tokens[..elen] == e.tokens[..] {
                best_len = elen;
                best_key = Some(k.clone());
            }
        }
        let key = best_key?;
        self.access_clock += 1;
        let clk = self.access_clock;
        let entry = self.entries.get_mut(&key)?;
        entry.last_access = clk;
        Some(entry.clone())
    }

    /// Evicts entries using Oracle 4-zone ordering (`PGA` non-anchors -> `PGA` anchors ->
    /// `SGA_RECYCLE` -> `SGA_DEFAULT` ascending Marconi FLOP-per-byte score; never `SGA_KEEP`).
    pub fn evict_for_bytes(&mut self, needed_bytes: u64) -> usize {
        let mut evicted = 0usize;
        while self.total_disk_bytes.saturating_add(needed_bytes) > self.max_disk_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(_, e)| !e.pinned && e.tier != SgaTier::Keep)
                .min_by(|(_, a), (_, b)| {
                    let rank = |e: &NvmeCheckpointEntry| -> u8 {
                        match e.tier {
                            SgaTier::Pga if !e.is_anchor => 0,
                            SgaTier::Pga => 1,
                            SgaTier::Recycle => 2,
                            SgaTier::Default => 3,
                            SgaTier::Keep => 4,
                        }
                    };
                    rank(a).cmp(&rank(b)).then_with(|| {
                        if a.tier == SgaTier::Default {
                            marconi_utility_score(a)
                                .total_cmp(&marconi_utility_score(b))
                                .then_with(|| a.last_access.cmp(&b.last_access))
                        } else {
                            a.last_access.cmp(&b.last_access)
                        }
                    })
                })
                .map(|(k, _)| k.clone());
            let Some(k) = victim else {
                break;
            };
            if let Some(e) = self.entries.remove(&k) {
                let _ = fs::remove_file(&e.path);
                self.total_disk_bytes = self.total_disk_bytes.saturating_sub(e.file_bytes);
                evicted += 1;
            }
        }
        if evicted > 0 {
            self.persist_manifest();
        }
        evicted
    }

    /// Inserts or replaces an indexed entry after it has been atomically written to SSD.
    ///
    /// For scoped non-anchor rolling tails, retains at most 1 rolling tail per scope when
    /// advancing `<= 1,024` tokens, keeping `Anchor` and `Interior` checkpoints intact.
    pub fn register(&mut self, filename: String, mut entry: NvmeCheckpointEntry) {
        if let Some(old) = self.entries.remove(&filename) {
            self.total_disk_bytes = self.total_disk_bytes.saturating_sub(old.file_bytes);
        }
        // Keep per-scope unpinned entries bounded to avoid churn (1 anchor + 1 interior + 1 tail).
        if let Some(ref sc) = entry.scope {
            if !entry.pinned && !entry.is_anchor {
                let new_len = entry.tokens.len();
                let stale_tails: Vec<String> = self
                    .entries
                    .iter()
                    .filter(|(k, e)| {
                        *k != &filename
                            && !e.pinned
                            && !e.is_anchor
                            && e.scope.as_deref() == Some(sc.as_str())
                            && new_len.abs_diff(e.tokens.len()) <= 1024
                    })
                    .map(|(k, _)| k.clone())
                    .collect();
                for sk in stale_tails {
                    if let Some(old) = self.entries.remove(&sk) {
                        let _ = fs::remove_file(&old.path);
                        self.total_disk_bytes =
                            self.total_disk_bytes.saturating_sub(old.file_bytes);
                    }
                }
            }
        }
        self.access_clock += 1;
        entry.last_access = self.access_clock;
        self.total_disk_bytes = self.total_disk_bytes.saturating_add(entry.file_bytes);
        let should_persist =
            matches!(entry.tier, SgaTier::Keep | SgaTier::Recycle) || entry.pack_id.is_some();
        self.entries.insert(filename, entry);
        if should_persist {
            self.persist_manifest();
        }
    }

    /// Removes a corrupt or missing entry from both index and disk.
    pub fn remove_by_path(&mut self, path: &Path) {
        let key = self
            .entries
            .iter()
            .find(|(_, e)| e.path == path)
            .map(|(k, _)| k.clone());
        if let Some(k) = key {
            if let Some(e) = self.entries.remove(&k) {
                let _ = fs::remove_file(&e.path);
                self.total_disk_bytes = self.total_disk_bytes.saturating_sub(e.file_bytes);
            }
        }
    }

    /// Clears unpinned (or all, when `include_pinned`) indexed entries from RAM index and SSD.
    pub fn clear(&mut self, include_pinned: bool) {
        let keys: Vec<String> = self
            .entries
            .iter()
            .filter(|(_, e)| include_pinned || !e.pinned)
            .map(|(k, _)| k.clone())
            .collect();
        for k in keys {
            if let Some(e) = self.entries.remove(&k) {
                let _ = fs::remove_file(&e.path);
                self.total_disk_bytes = self.total_disk_bytes.saturating_sub(e.file_bytes);
            }
        }
    }
}

fn parse_entry_filename(name: &str) -> (Option<String>, String, bool) {
    let stem = name.strip_suffix(".evonsnap").unwrap_or(name);
    if let Some(rest) = stem.strip_prefix("s_") {
        let mut parts = rest.splitn(3, '_');
        let sh = parts.next().unwrap_or("0");
        let kind = parts.next().unwrap_or("t");
        let label = parts.next().unwrap_or("session").to_string();
        return (Some(format!("scope_{sh}")), label, kind == "a");
    }
    if let Some(rest) = stem.strip_prefix("g_") {
        let mut parts = rest.splitn(2, '_');
        let kind = parts.next().unwrap_or("a");
        let label = parts.next().unwrap_or("global").to_string();
        return (None, label, kind == "a");
    }
    (None, stem.to_string(), false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_corruption_detection() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("prefix_64k.evonsnap");
        let snap = PrefixSnapshot::new(64_620, true, vec![0xAB; 4096]);
        snap.save_atomic(&path).unwrap();

        let loaded = PrefixSnapshot::load_verified(&path).unwrap();
        assert_eq!(loaded, snap);

        // Flip one payload byte -> CRC32 must reject
        let mut raw = fs::read(&path).unwrap();
        raw[40] ^= 0x01;
        fs::write(&path, raw).unwrap();
        assert!(PrefixSnapshot::load_verified(&path).is_err());
    }

    #[test]
    fn v2_streaming_roundtrip_permissions_and_guards() {
        let dir = tempfile::tempdir().unwrap();
        let fp = compute_model_fingerprint(&[10_131_267_680, 40, 2048, 248_320]);
        let tokens: Vec<u32> = (0..64u32).map(|i| i + 100).collect();
        let plen = expected_v2_payload_bytes(64, KV_MODE_TAG_HADAMARD_Q4_0, true).unwrap();
        assert_eq!(
            plen,
            CHECKPOINT_FIXED_STATE_BYTES
                + 10 * 4 * 64 * 144
                + 10 * 16 * 256
                + 2 * 63 * 144 * 2
                + 15 * 256
        );

        let path = dir.path().join("g_a_pi_64.evonsnap");
        // Write deterministic pattern without holding 66 MB twice.
        let chunk = vec![0x5Au8; 64 * 1024];
        write_v2_streaming_0600(
            &path,
            fp,
            KV_MODE_TAG_HADAMARD_Q4_0,
            true,
            true,
            &tokens,
            plen,
            |sink| {
                let mut rem = plen as usize;
                while rem > 0 {
                    let take = rem.min(chunk.len());
                    sink.write_all(&chunk[..take])?;
                    rem -= take;
                }
                Ok(())
            },
        )
        .unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::symlink_metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "v2 snapshot must be 0o600");
        }

        let (hdr, got_tokens) =
            read_v2_header_and_tokens(&path, &fp, KV_MODE_TAG_HADAMARD_Q4_0).unwrap();
        assert_eq!(hdr.n_tokens, 64);
        assert!(hdr.has_mtp_kv);
        assert!(hdr.pinned);
        assert_eq!(got_tokens, tokens);

        // Wrong fingerprint / KV mode must reject.
        let bad_fp = compute_model_fingerprint(&[999]);
        assert!(read_v2_header_and_tokens(&path, &bad_fp, KV_MODE_TAG_HADAMARD_Q4_0).is_err());
        assert!(read_v2_header_and_tokens(&path, &fp, KV_MODE_TAG_F16).is_err());

        // Non-64-aligned token count must reject.
        assert!(expected_v2_payload_bytes(63, KV_MODE_TAG_HADAMARD_Q4_0, true).is_err());
        assert!(expected_v2_payload_bytes(96, KV_MODE_TAG_HADAMARD_Q4_0, true).is_err());

        // Symlink rejection.
        #[cfg(unix)]
        {
            let link = dir.path().join("evil_link.evonsnap");
            std::os::unix::fs::symlink(&path, &link).unwrap();
            assert!(read_v2_header_and_tokens(&link, &fp, KV_MODE_TAG_HADAMARD_Q4_0).is_err());
        }

        // Flip 1 byte in payload -> streaming CRC must reject.
        {
            use std::io::Write as _;
            let mut f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&path)
                .unwrap();
            f.seek(SeekFrom::Start(SNAPSHOT_V2_HEADER_BYTES + 256 + 128))
                .unwrap();
            f.write_all(&[0xFF]).unwrap();
        }
        let err = read_v2_streaming_verified(&path, &fp, KV_MODE_TAG_HADAMARD_Q4_0, |src, len| {
            let mut buf = vec![0u8; 64 * 1024];
            let mut rem = len;
            while rem > 0 {
                let take = rem.min(buf.len());
                src.read_exact(&mut buf[..take])?;
                rem -= take;
            }
            Ok(())
        });
        assert!(err.is_err());
    }

    #[test]
    fn nvme_index_lru_eviction_and_scope_isolation() {
        let dir = tempfile::tempdir().unwrap();
        let fp = compute_model_fingerprint(&[1, 2, 3]);
        let mut idx =
            NvmeCheckpointIndex::open(dir.path(), 200, &fp, KV_MODE_TAG_HADAMARD_Q4_0).unwrap();

        let mk = |name: &str,
                  scope: Option<&str>,
                  toks: Vec<u32>,
                  pinned: bool,
                  is_anchor: bool,
                  bytes: u64| {
            let p = dir.path().join(name);
            fs::write(&p, vec![0u8; bytes as usize]).unwrap();
            NvmeCheckpointEntry {
                path: p,
                scope: scope.map(canonical_scope_tag),
                label: name.to_string(),
                tokens: toks,
                has_mtp_kv: true,
                pinned,
                is_anchor,
                file_bytes: bytes,
                last_access: 0,
                created_ms: 0,
                tier: if pinned {
                    SgaTier::Keep
                } else if scope.is_some() {
                    SgaTier::Pga
                } else {
                    SgaTier::Default
                },
                pack_id: None,
                generation: 0,
                hit_count: 0,
                saved_compute_ms: 0.0,
            }
        };

        let p_fn = idx.filename_for(None, "pi", &(0..64).collect::<Vec<_>>(), true);
        let p_ent = mk(&p_fn, None, (0..64).collect(), true, true, 80);
        idx.register(p_fn, p_ent);

        let a_fn = idx.filename_for(Some("A"), "tail", &(0..128).collect::<Vec<_>>(), false);
        let a_ent = mk(&a_fn, Some("A"), (0..128).collect(), false, false, 80);
        idx.register(a_fn, a_ent);

        // Scope B must see pinned global (64), NOT Scope A's private session (128).
        let q: Vec<u32> = (0..192).collect();
        let hit_b = idx.find_lcp_key(&q, Some("B"), true, true).unwrap();
        assert_eq!(hit_b.tokens.len(), 64);
        let hit_a = idx.find_lcp_key(&q, Some("A"), true, true).unwrap();
        assert_eq!(hit_a.tokens.len(), 128);

        // Simulate daemon restart: write valid EVONSNAP v2 header for scoped entry and re-open.
        let dir2 = tempfile::tempdir().unwrap();
        let idx2 = NvmeCheckpointIndex::open(
            dir2.path(),
            1024 * 1024 * 1024,
            &fp,
            KV_MODE_TAG_HADAMARD_Q4_0,
        )
        .unwrap();
        let s_toks: Vec<u32> = (0..64u32).collect();
        let s_fn = idx2.filename_for(Some("evonwork:4k"), "anchor", &s_toks, true);
        let s_path = idx2.path_for(&s_fn);
        let s_plen = expected_v2_payload_bytes(64, KV_MODE_TAG_HADAMARD_Q4_0, true).unwrap();
        let zeros = vec![0u8; 64 * 1024];
        write_v2_streaming_0600(
            &s_path,
            fp,
            KV_MODE_TAG_HADAMARD_Q4_0,
            true,
            false,
            &s_toks,
            s_plen,
            |sink| {
                let mut left = s_plen as usize;
                while left > 0 {
                    let take = left.min(zeros.len());
                    sink.write_all(&zeros[..take])?;
                    left -= take;
                }
                Ok(())
            },
        )
        .unwrap();
        let mut reopened = NvmeCheckpointIndex::open(
            dir2.path(),
            1024 * 1024 * 1024,
            &fp,
            KV_MODE_TAG_HADAMARD_Q4_0,
        )
        .unwrap();
        let q2: Vec<u32> = (0..128u32).collect();
        assert_eq!(
            reopened
                .find_lcp_key(&q2, Some("evonwork:4k"), true, true)
                .map(|e| e.tokens.len()),
            Some(64)
        );
        assert!(reopened
            .find_lcp_key(&q2, Some("other-tenant"), true, true)
            .is_none());

        // Evict for 80 bytes -> removes unpinned A, preserves pinned global!
        assert_eq!(idx.evict_for_bytes(80), 1);
        assert_eq!(idx.pinned_count(), 1);
        assert_eq!(idx.total_disk_bytes(), 80);
        assert!(idx.find_lcp_key(&q, Some("A"), true, true).unwrap().pinned);

        // Verify Oracle 4-zone eviction order: PGA -> Recycle -> Default (Marconi score) -> never Keep.
        let d3 = tempfile::tempdir().unwrap();
        let mut z =
            NvmeCheckpointIndex::open(d3.path(), 300, &fp, KV_MODE_TAG_HADAMARD_Q4_0).unwrap();
        let mk_z = |name: &str,
                    scope: Option<&str>,
                    tier: SgaTier,
                    pinned: bool,
                    is_anchor: bool,
                    bytes: u64,
                    hits: u64,
                    pack: Option<&str>,
                    gen: u64| {
            let p = d3.path().join(name);
            fs::write(&p, vec![0u8; bytes as usize]).unwrap();
            NvmeCheckpointEntry {
                path: p,
                scope: scope.map(canonical_scope_tag),
                label: name.to_string(),
                tokens: (0..64).collect(),
                has_mtp_kv: true,
                pinned,
                is_anchor,
                file_bytes: bytes,
                last_access: 0,
                created_ms: 0,
                tier,
                pack_id: pack.map(str::to_string),
                generation: gen,
                hit_count: hits,
                saved_compute_ms: 100.0,
            }
        };
        z.register(
            "keep.evonsnap".into(),
            mk_z(
                "keep.evonsnap",
                None,
                SgaTier::Keep,
                true,
                true,
                100,
                0,
                Some("p1"),
                2,
            ),
        );
        z.register(
            "def_hot.evonsnap".into(),
            mk_z(
                "def_hot.evonsnap",
                None,
                SgaTier::Default,
                false,
                true,
                100,
                50,
                None,
                0,
            ),
        );
        z.register(
            "def_cold.evonsnap".into(),
            mk_z(
                "def_cold.evonsnap",
                None,
                SgaTier::Default,
                false,
                true,
                100,
                0,
                None,
                0,
            ),
        );
        z.register(
            "rec.evonsnap".into(),
            mk_z(
                "rec.evonsnap",
                None,
                SgaTier::Recycle,
                false,
                true,
                100,
                99,
                Some("p1"),
                1,
            ),
        );
        z.register(
            "pga.evonsnap".into(),
            mk_z(
                "pga.evonsnap",
                Some("u1"),
                SgaTier::Pga,
                false,
                false,
                100,
                99,
                None,
                0,
            ),
        );
        // Need 200 bytes free -> total 500 -> must evict pga, rec, def_cold, def_hot? 500+200=700>300 evicts 4 leaving keep!
        assert_eq!(z.evict_for_bytes(200), 4);
        assert_eq!(z.tier_stats().keep_entries, 1);
    }
}
