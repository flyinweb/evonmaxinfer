//! Authoritative machine-readable weights manifest (`iq1-research-v1` / `MemoryLake-Agent-IQ1`).
//!
//! Enables offline reuse, mixed-revision rejection, and LTS update shard reuse without
//! bundling the 20.16 GiB GGUF weights into the binary release tarball.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::auth::sha256_hex;

/// Embedded authoritative `weights-manifest.json` matching the root release file byte-for-byte.
pub const EMBEDDED_WEIGHTS_MANIFEST_JSON: &str = include_str!("../data/weights_manifest.json");

/// Single GGUF shard or optional delta descriptor inside [`WeightsManifest`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WeightFileEntry {
    /// Expected filename inside the model directory.
    pub filename: String,
    /// Exact byte length.
    pub bytes: u64,
    /// Lowercase SHA-256 hex digest.
    pub sha256: String,
}

/// Machine-readable weights package manifest published beside every LTS binary.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WeightsManifest {
    /// Manifest format version (`1`).
    pub schema_version: u32,
    /// Stable weights package identifier (`"iq1-research-v1"`).
    pub package_id: String,
    /// Human-readable display name (`"MemoryLake-Agent-IQ1"`).
    pub display_name: String,
    /// Required native reader format (`"iq1-ple-v1"`).
    pub reader: String,
    /// Package license (`"Apache-2.0"`).
    pub license: String,
    /// Primary Hugging Face / GitHub repository.
    pub repository: String,
    /// Mirror repository.
    pub mirror_repository: String,
    /// Pinned immutable commit SHA.
    pub revision: String,
    /// Sum of required shard byte lengths.
    pub total_shard_bytes: u64,
    /// Required GGUF shards.
    pub shards: Vec<WeightFileEntry>,
    /// Optional binary delta files.
    #[serde(default)]
    pub optional_deltas: Vec<WeightFileEntry>,
}

/// Result of checking a local model directory against [`WeightsManifest`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WeightsVerificationReport {
    /// Overall pass/fail status.
    pub ok: bool,
    /// Verified package ID.
    pub package_id: String,
    /// Expected pinned revision.
    pub expected_revision: String,
    /// Revision found in local `evon-iq1.json`, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub local_revision: Option<String>,
    /// Whether full SHA-256 digests were computed (`false` = fast metadata + size check).
    pub sha256_checked: bool,
    /// Per-shard verification outcomes.
    pub shards: Vec<ShardCheckResult>,
    /// Human-readable error list when `ok == false`.
    pub errors: Vec<String>,
}

/// Individual shard verification outcome.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ShardCheckResult {
    /// Shard filename.
    pub filename: String,
    /// Expected byte length.
    pub expected_bytes: u64,
    /// Actual byte length on disk, if present.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_bytes: Option<u64>,
    /// Computed SHA-256 digest when `sha256_checked == true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual_sha256: Option<String>,
    /// Whether this shard passed checks.
    pub ok: bool,
}

impl WeightsManifest {
    /// Parses the embedded authoritative manifest.
    #[must_use]
    pub fn embedded() -> Self {
        serde_json::from_str(EMBEDDED_WEIGHTS_MANIFEST_JSON)
            .expect("embedded weights_manifest.json is valid")
    }

    /// SHA-256 hex digest of the canonical embedded manifest bytes.
    #[must_use]
    pub fn embedded_sha256() -> String {
        sha256_hex(EMBEDDED_WEIGHTS_MANIFEST_JSON.as_bytes())
    }

    /// Verifies a local `model_dir` against this manifest (supports clean install checks,
    /// offline reuse, mixed-revision rejection, and LTS update shard reuse).
    #[must_use]
    pub fn verify_model_dir(
        &self,
        model_dir: &Path,
        verify_sha256: bool,
    ) -> WeightsVerificationReport {
        let mut errors = Vec::new();
        let mut local_revision = None;

        let meta_path = model_dir.join("evon-iq1.json");
        if meta_path.is_file() {
            match std::fs::read_to_string(&meta_path)
                .ok()
                .and_then(|s| serde_json::from_str::<Value>(&s).ok())
            {
                Some(meta) => {
                    if let Some(pkg) = meta
                        .get("package_id")
                        .or_else(|| meta.get("id"))
                        .and_then(Value::as_str)
                    {
                        if pkg != self.package_id {
                            errors.push(format!(
                                "package_id mismatch: expected '{}', got '{pkg}'",
                                self.package_id
                            ));
                        }
                    }
                    if let Some(rev) = meta
                        .get("revision")
                        .or_else(|| meta.get("source_revision"))
                        .and_then(Value::as_str)
                    {
                        local_revision = Some(rev.to_string());
                        if rev != self.revision {
                            errors.push(format!(
                                "mixed revision rejected: expected '{}', got '{rev}'",
                                self.revision
                            ));
                        }
                    }
                    if let Some(reader) = meta.get("reader").and_then(Value::as_str) {
                        if reader != self.reader {
                            errors.push(format!(
                                "reader mismatch: expected '{}', got '{reader}'",
                                self.reader
                            ));
                        }
                    }
                }
                None => {
                    errors.push(format!(
                        "invalid JSON in local metadata file {}",
                        meta_path.display()
                    ));
                }
            }
        }

        let mut shard_results = Vec::with_capacity(self.shards.len());
        for shard in &self.shards {
            let path = model_dir.join(&shard.filename);
            let meta = std::fs::metadata(&path);
            let Ok(meta) = meta else {
                errors.push(format!("missing shard '{}'", shard.filename));
                shard_results.push(ShardCheckResult {
                    filename: shard.filename.clone(),
                    expected_bytes: shard.bytes,
                    actual_bytes: None,
                    actual_sha256: None,
                    ok: false,
                });
                continue;
            };
            let actual_bytes = meta.len();
            let mut ok = true;
            if actual_bytes != shard.bytes {
                errors.push(format!(
                    "size mismatch for '{}': expected {} bytes, got {} bytes",
                    shard.filename, shard.bytes, actual_bytes
                ));
                ok = false;
            }
            let actual_sha256 = if verify_sha256 && ok {
                match sha256_file_hex(&path) {
                    Ok(digest) => {
                        if digest != shard.sha256 {
                            errors.push(format!(
                                "sha256 mismatch for '{}': expected {}, got {digest}",
                                shard.filename, shard.sha256
                            ));
                            ok = false;
                        }
                        Some(digest)
                    }
                    Err(e) => {
                        errors.push(format!("failed to hash '{}': {e}", shard.filename));
                        ok = false;
                        None
                    }
                }
            } else {
                None
            };
            shard_results.push(ShardCheckResult {
                filename: shard.filename.clone(),
                expected_bytes: shard.bytes,
                actual_bytes: Some(actual_bytes),
                actual_sha256,
                ok,
            });
        }

        WeightsVerificationReport {
            ok: errors.is_empty(),
            package_id: self.package_id.clone(),
            expected_revision: self.revision.clone(),
            local_revision,
            sha256_checked: verify_sha256,
            shards: shard_results,
            errors,
        }
    }
}

fn sha256_file_hex(path: &Path) -> std::io::Result<String> {
    // Stream in 4 MiB chunks to stay well under the 12 GiB memory ceiling.
    let mut file = File::open(path)?;
    let mut hasher = StreamingSha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
}

/// Pure-Rust streaming FIPS 180-4 SHA-256 (zero extra crate dependencies).
struct StreamingSha256 {
    state: [u32; 8],
    bit_len: u64,
    buf: [u8; 64],
    buf_len: usize,
}

const SHA256_K: [u32; 64] = [
    0x428a_2f98,
    0x7137_4491,
    0xb5c0_fbcf,
    0xe9b5_dba5,
    0x3956_c25b,
    0x59f1_11f1,
    0x923f_82a4,
    0xab1c_5ed5,
    0xd807_aa98,
    0x1283_5b01,
    0x2431_85be,
    0x550c_7dc3,
    0x72be_5d74,
    0x80de_b1fe,
    0x9bdc_06a7,
    0xc19b_f174,
    0xe49b_69c1,
    0xefbe_4786,
    0x0fc1_9dc6,
    0x240c_a1cc,
    0x2de9_2c6f,
    0x4a74_84aa,
    0x5cb0_a9dc,
    0x76f9_88da,
    0x983e_5152,
    0xa831_c66d,
    0xb003_27c8,
    0xbf59_7fc7,
    0xc6e0_0bf3,
    0xd5a7_9147,
    0x06ca_6351,
    0x1429_2967,
    0x27b7_0a85,
    0x2e1b_2138,
    0x4d2c_6dfc,
    0x5338_0d13,
    0x650a_7354,
    0x766a_0abb,
    0x81c2_c92e,
    0x9272_2c85,
    0xa2bf_e8a1,
    0xa81a_664b,
    0xc24b_8b70,
    0xc76c_51a3,
    0xd192_e819,
    0xd699_0624,
    0xf40e_3585,
    0x106a_a070,
    0x19a4_c116,
    0x1e37_6c08,
    0x2748_774c,
    0x34b0_bcb5,
    0x391c_0cb3,
    0x4ed8_aa4a,
    0x5b9c_ca4f,
    0x682e_6ff3,
    0x748f_82ee,
    0x78a5_636f,
    0x84c8_7814,
    0x8cc7_0208,
    0x90be_fffa,
    0xa450_6ceb,
    0xbef9_a3f7,
    0xc671_78f2,
];

impl StreamingSha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09_e667,
                0xbb67_ae85,
                0x3c6e_f372,
                0xa54f_f53a,
                0x510e_527f,
                0x9b05_688c,
                0x1f83_d9ab,
                0x5be0_cd19,
            ],
            bit_len: 0,
            buf: [0u8; 64],
            buf_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, delta) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(delta);
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.bit_len = self.bit_len.wrapping_add((data.len() as u64) * 8);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize_hex(mut self) -> String {
        let len_bits = self.bit_len;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let blk = self.buf;
            self.compress(&blk);
            self.buf = [0u8; 64];
        } else {
            for b in &mut self.buf[self.buf_len..56] {
                *b = 0;
            }
        }
        self.buf[56..64].copy_from_slice(&len_bits.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut hex = String::with_capacity(64);
        for word in self.state {
            for byte in word.to_be_bytes() {
                hex.push_str(&format!("{byte:02x}"));
            }
        }
        hex
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_manifest_matches_root_file_and_sha256_vector() {
        let manifest = WeightsManifest::embedded();
        assert_eq!(manifest.schema_version, 1);
        assert_eq!(manifest.package_id, "iq1-research-v1");
        assert_eq!(manifest.display_name, "MemoryLake-Agent-IQ1");
        assert_eq!(manifest.reader, "iq1-ple-v1");
        assert_eq!(manifest.license, "Apache-2.0");
        assert_eq!(
            manifest.revision,
            "6b9bcef569dab934c21786cc4ac90adbb8a5062a"
        );
        assert_eq!(manifest.shards.len(), 2);
        assert_eq!(
            manifest.shards.iter().map(|s| s.bytes).sum::<u64>(),
            manifest.total_shard_bytes
        );

        let root_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../weights-manifest.json");
        let root_bytes = std::fs::read_to_string(root_path).expect("root weights-manifest.json");
        assert_eq!(
            root_bytes, EMBEDDED_WEIGHTS_MANIFEST_JSON,
            "root weights-manifest.json and crates/evon-server/data/weights_manifest.json must stay identical"
        );

        let mut h = StreamingSha256::new();
        h.update(b"abc");
        assert_eq!(
            h.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn verify_model_dir_handles_clean_reuse_mixed_revision_and_sha256() {
        let dir = tempfile::tempdir().unwrap();
        let clean = WeightsManifest::embedded().verify_model_dir(dir.path(), false);
        assert!(!clean.ok);
        assert_eq!(clean.errors.len(), 2);

        let small_manifest = WeightsManifest {
            schema_version: 1,
            package_id: "iq1-research-v1".into(),
            display_name: "MemoryLake-Agent-IQ1".into(),
            reader: "iq1-ple-v1".into(),
            license: "Apache-2.0".into(),
            repository: "flyinweb/evoninfer-weights".into(),
            mirror_repository: "memorylake-ai/evoninfer-weights".into(),
            revision: "6b9bcef569dab934c21786cc4ac90adbb8a5062a".into(),
            total_shard_bytes: 5,
            shards: vec![WeightFileEntry {
                filename: "shard.gguf".into(),
                bytes: 5,
                sha256: sha256_hex(b"hello"),
            }],
            optional_deltas: Vec::new(),
        };
        std::fs::write(dir.path().join("shard.gguf"), b"hello").unwrap();
        std::fs::write(
            dir.path().join("evon-iq1.json"),
            r#"{"package_id":"iq1-research-v1","reader":"iq1-ple-v1","revision":"6b9bcef569dab934c21786cc4ac90adbb8a5062a"}"#,
        )
        .unwrap();
        let ok_rep = small_manifest.verify_model_dir(dir.path(), true);
        assert!(ok_rep.ok, "{ok_rep:?}");

        // Mixed revision must be rejected immediately.
        std::fs::write(
            dir.path().join("evon-iq1.json"),
            r#"{"package_id":"iq1-research-v1","reader":"iq1-ple-v1","revision":"0000000000000000000000000000000000000000"}"#,
        )
        .unwrap();
        let bad_rev = small_manifest.verify_model_dir(dir.path(), false);
        assert!(!bad_rev.ok);
        assert!(bad_rev.errors.iter().any(|e| e.contains("mixed revision")));

        // Corrupted shard bytes must fail SHA-256 verification.
        std::fs::write(
            dir.path().join("evon-iq1.json"),
            r#"{"package_id":"iq1-research-v1","reader":"iq1-ple-v1","revision":"6b9bcef569dab934c21786cc4ac90adbb8a5062a"}"#,
        )
        .unwrap();
        std::fs::write(dir.path().join("shard.gguf"), b"hxllo").unwrap();
        let bad_sha = small_manifest.verify_model_dir(dir.path(), true);
        assert!(!bad_sha.ok);
        assert!(bad_sha.errors.iter().any(|e| e.contains("sha256 mismatch")));
    }
}
