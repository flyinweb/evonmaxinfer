//! Zero-copy `memmap2` GGUF v3 header, metadata, and tensor table reader.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use evon_core::DType;
use memmap2::Mmap;

use crate::GgufError;

/// Magic bytes `"GGUF"` in little-endian (`0x46554747`).
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";

/// Supported GGUF v3 tensor metadata entry.
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    /// Tensor name (e.g., `blk.0.attn_qkv.weight`).
    pub name: String,
    /// Dimensions in GGML order (`ne[0]` fastest).
    pub dims: Vec<u64>,
    /// Element storage type.
    pub dtype: DType,
    /// Byte offset relative to start of the tensor data section.
    pub data_offset: u64,
}

/// Subset of GGUF metadata values parsed directly from the file header.
#[derive(Debug, Clone)]
pub enum GgufMetadataValue {
    /// Unsigned integer scalar (widened to `u64`).
    Uint(u64),
    /// Signed integer scalar (widened to `i64`).
    Int(i64),
    /// Floating-point scalar (widened to `f64`).
    Float(f64),
    /// Boolean scalar.
    Bool(bool),
    /// UTF-8 string scalar.
    String(String),
    /// Array summary (element type ID and count) for zero-bloat header parsing.
    ArraySummary {
        /// GGUF element type tag.
        elem_type: u32,
        /// Number of elements.
        len: u64,
    },
}

/// Memory-mapped GGUF v3 shard.
pub struct GgufFile {
    mmap: Mmap,
    /// GGUF format version (`3`).
    pub version: u32,
    /// Parsed header KV metadata.
    pub metadata: HashMap<String, GgufMetadataValue>,
    /// Tensor descriptors indexed by position.
    pub tensors: Vec<GgufTensorInfo>,
    /// Byte offset of the aligned tensor data section from file start.
    pub data_section_offset: u64,
}

struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| GgufError::Format("offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(GgufError::Format(format!(
                "unexpected EOF at {} (need {n}, len={})",
                self.pos,
                self.bytes.len()
            )));
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = usize::try_from(self.u64()?)
            .map_err(|_| GgufError::Format("string len overflow".into()))?;
        let raw = self.take(len)?;
        std::str::from_utf8(raw)
            .map(ToOwned::to_owned)
            .map_err(|_| GgufError::Format("invalid UTF-8 string in GGUF".into()))
    }

    fn skip_scalar(&mut self, vtype: u32) -> Result<(), GgufError> {
        let sz = match vtype {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                let len = usize::try_from(self.u64()?)
                    .map_err(|_| GgufError::Format("array string overflow".into()))?;
                let _ = self.take(len)?;
                return Ok(());
            }
            other => {
                return Err(GgufError::Format(format!(
                    "unsupported GGUF array element type {other}"
                )));
            }
        };
        let _ = self.take(sz)?;
        Ok(())
    }

    fn value(&mut self, vtype: u32) -> Result<GgufMetadataValue, GgufError> {
        match vtype {
            0 => Ok(GgufMetadataValue::Uint(u64::from(self.u8()?))),
            1 => Ok(GgufMetadataValue::Int(i64::from(self.u8()? as i8))),
            2 => Ok(GgufMetadataValue::Uint(u64::from(u16::from_le_bytes(
                self.take(2)?.try_into().unwrap(),
            )))),
            3 => Ok(GgufMetadataValue::Int(i64::from(i16::from_le_bytes(
                self.take(2)?.try_into().unwrap(),
            )))),
            4 => Ok(GgufMetadataValue::Uint(u64::from(self.u32()?))),
            5 => Ok(GgufMetadataValue::Int(i64::from(self.u32()? as i32))),
            6 => Ok(GgufMetadataValue::Float(f64::from(self.f32()?))),
            7 => Ok(GgufMetadataValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufMetadataValue::String(self.string()?)),
            9 => {
                let elem_type = self.u32()?;
                let len = self.u64()?;
                for _ in 0..len {
                    self.skip_scalar(elem_type)?;
                }
                Ok(GgufMetadataValue::ArraySummary { elem_type, len })
            }
            10 => Ok(GgufMetadataValue::Uint(self.u64()?)),
            11 => Ok(GgufMetadataValue::Int(self.i64()?)),
            12 => Ok(GgufMetadataValue::Float(self.f64()?)),
            other => Err(GgufError::Format(format!(
                "unsupported GGUF metadata type {other}"
            ))),
        }
    }
}

impl GgufFile {
    /// Opens and memory-maps a GGUF v3 file in read-only mode.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        // SAFETY: Read-only mapping of an immutable model shard. Callers never mutate the file.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut cur = Cursor::new(&mmap);

        if cur.take(4)? != GGUF_MAGIC {
            return Err(GgufError::Format("bad GGUF magic".into()));
        }
        let version = cur.u32()?;
        if version != 3 && version != 2 {
            return Err(GgufError::Format(format!(
                "unsupported GGUF version {version}"
            )));
        }
        let n_tensors = cur.u64()?;
        let n_kv = cur.u64()?;

        let mut metadata = HashMap::with_capacity(usize::try_from(n_kv.min(4096)).unwrap_or(0));
        for _ in 0..n_kv {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype)?;
            metadata.insert(key, val);
        }

        let align = match metadata.get("general.alignment") {
            Some(GgufMetadataValue::Uint(a)) if *a > 0 => *a,
            _ => 32,
        };

        let mut tensors = Vec::with_capacity(usize::try_from(n_tensors.min(16_384)).unwrap_or(0));
        for _ in 0..n_tensors {
            let name = cur.string()?;
            let n_dims = cur.u32()?;
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(cur.u64()?);
            }
            let dtype = DType::from(cur.u32()?);
            let data_offset = cur.u64()?;
            tensors.push(GgufTensorInfo {
                name,
                dims,
                dtype,
                data_offset,
            });
        }

        let pos = cur.pos as u64;
        let rem = pos % align;
        let data_section_offset = if rem == 0 { pos } else { pos + (align - rem) };

        Ok(Self {
            mmap,
            version,
            metadata,
            tensors,
            data_section_offset,
        })
    }

    /// Finds a tensor descriptor by exact name.
    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&GgufTensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Returns a zero-copy byte slice covering `tensor`'s raw payload bytes.
    pub fn tensor_bytes(&self, tensor: &GgufTensorInfo, len: usize) -> Result<&[u8], GgufError> {
        let start = self.tensor_file_offset(tensor)? as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| GgufError::Format("tensor len overflow".into()))?;
        if end > self.mmap.len() {
            return Err(GgufError::Format(format!(
                "tensor {} exceeds file bounds ({end} > {})",
                tensor.name,
                self.mmap.len()
            )));
        }
        Ok(&self.mmap[start..end])
    }

    /// Returns the absolute file offset of `tensor`'s payload bytes inside the mapped shard.
    pub fn tensor_file_offset(&self, tensor: &GgufTensorInfo) -> Result<u64, GgufError> {
        let off = self
            .data_section_offset
            .checked_add(tensor.data_offset)
            .ok_or_else(|| GgufError::Format("tensor offset overflow".into()))?;
        if off as usize > self.mmap.len() {
            return Err(GgufError::Format(format!(
                "tensor {} offset exceeds file bounds ({off} > {})",
                tensor.name,
                self.mmap.len()
            )));
        }
        Ok(off)
    }

    /// Returns the exact encoded payload length in bytes for `tensor`.
    pub fn tensor_byte_len(&self, tensor: &GgufTensorInfo) -> Result<usize, GgufError> {
        tensor.dtype.tensor_nbytes(&tensor.dims).ok_or_else(|| {
            GgufError::Format(format!(
                "cannot compute byte length for {} (dtype={:?}, dims={:?})",
                tensor.name, tensor.dtype, tensor.dims
            ))
        })
    }

    /// Returns a zero-copy slice covering exactly `tensor`'s encoded payload bytes.
    pub fn tensor_exact_bytes(&self, tensor: &GgufTensorInfo) -> Result<&[u8], GgufError> {
        let len = self.tensor_byte_len(tensor)?;
        self.tensor_bytes(tensor, len)
    }

    /// Returns the full read-only memory-mapped file backing slice for zero-copy GPU wrapping.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Total mapped file length in bytes.
    #[must_use]
    pub fn file_len(&self) -> usize {
        self.mmap.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    fn write_synthetic_gguf(path: &Path) {
        let mut f = File::create(path).unwrap();
        f.write_all(GGUF_MAGIC).unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap(); // version
        f.write_all(&1u64.to_le_bytes()).unwrap(); // n_tensors
        f.write_all(&1u64.to_le_bytes()).unwrap(); // n_kv

        let key = b"general.architecture";
        f.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
        f.write_all(key).unwrap();
        f.write_all(&8u32.to_le_bytes()).unwrap(); // string
        let val = b"qwen4exp";
        f.write_all(&(val.len() as u64).to_le_bytes()).unwrap();
        f.write_all(val).unwrap();

        let tname = b"blk.0.attn_q.weight";
        f.write_all(&(tname.len() as u64).to_le_bytes()).unwrap();
        f.write_all(tname).unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap(); // n_dims
        f.write_all(&4u64.to_le_bytes()).unwrap(); // ne[0]=4
        f.write_all(&0u32.to_le_bytes()).unwrap(); // F32
        f.write_all(&0u64.to_le_bytes()).unwrap(); // offset 0

        // pad to 32-byte alignment
        let pos = f.metadata().unwrap().len() as usize;
        let pad = (32 - (pos % 32)) % 32;
        f.write_all(&vec![0u8; pad]).unwrap();

        for v in [1.0f32, 2.0, 3.0, 4.0] {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
    }

    #[test]
    fn parses_synthetic_gguf_v3() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("synth.gguf");
        write_synthetic_gguf(&path);

        let g = GgufFile::open(&path).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.tensors.len(), 1);
        let t = g.tensor("blk.0.attn_q.weight").unwrap();
        assert_eq!(t.dtype, DType::F32);
        let bytes = g.tensor_bytes(t, 16).unwrap();
        assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_le_bytes(bytes[12..16].try_into().unwrap()), 4.0);
        assert_eq!(g.tensor_byte_len(t).unwrap(), 16);
        assert_eq!(g.tensor_exact_bytes(t).unwrap(), bytes);
        let off = g.tensor_file_offset(t).unwrap();
        assert_eq!(&g.as_bytes()[off as usize..off as usize + 16], bytes);
    }

    #[test]
    #[ignore = "requires local EVON_MODEL_DIR pointing to real Qwen4-35B-A3B GGUF shards"]
    fn parses_real_qwen4_shards_read_only() {
        let dir = PathBuf::from(std::env::var("EVON_MODEL_DIR").expect("set EVON_MODEL_DIR"));
        let s1 = GgufFile::open(dir.join("evon-00001-of-00002.gguf")).unwrap();
        let s2 = GgufFile::open(dir.join("evon-00002-of-00002.gguf")).unwrap();
        assert!(s1.tensors.len() > 200);
        assert!(!s2.tensors.is_empty());
    }
}
