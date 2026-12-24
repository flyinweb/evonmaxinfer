//! Versioned NVMe prefix snapshot binary format (`EVONSNAP`) with CRC32 integrity verification
//! and atomic write-then-rename persistence.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;

use crc32fast::Hasher;

use crate::KvError;

/// Binary magic header (`"EVONSNAP"`).
pub const SNAPSHOT_MAGIC: &[u8; 8] = b"EVONSNAP";

/// Format schema version.
pub const SNAPSHOT_VERSION: u32 = 1;

/// Metadata stored in an `EVONSNAP` header.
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

/// Complete prefix snapshot container.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixSnapshot {
    /// Parsed/verified snapshot header.
    pub header: SnapshotHeader,
    /// Serialized KV + recurrent DeltaNet state bytes.
    pub payload: Vec<u8>,
}

impl PrefixSnapshot {
    /// Constructs a new snapshot and computes its CRC32 checksum.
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

    /// Atomically persists the snapshot via temp-file write + `sync_all` + rename.
    pub fn save_atomic(&self, path: impl AsRef<Path>) -> Result<(), KvError> {
        let target = path.as_ref();
        let tmp = target.with_extension("evonsnap.tmp");
        {
            let mut f = File::create(&tmp)?;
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
        let mut f = File::open(path)?;
        let mut fixed = [0u8; 8 + 4 + 8 + 1 + 8 + 4];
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

        let mut payload = Vec::with_capacity(usize::try_from(payload_len).unwrap_or(0));
        f.read_to_end(&mut payload)?;
        if payload.len() as u64 != payload_len {
            return Err(KvError::CorruptSnapshot("payload length mismatch".into()));
        }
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
}
