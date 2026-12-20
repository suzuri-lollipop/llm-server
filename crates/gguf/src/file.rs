//! GGUF container reader (version 3, little-endian).
//!
//! Layout: `GGUF` magic, `u32` version, `u64` tensor_count, `u64` kv_count,
//! key/value pairs, tensor infos, then the aligned tensor data section.

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use bytes::Bytes;
use engine_core::{EngineError, QuantType, WeightData};
use memmap2::Mmap;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;

/// GGUF metadata value types.
#[derive(Clone, Debug, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgufValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl GgufValueType {
    pub fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => GgufValueType::U8,
            1 => GgufValueType::I8,
            2 => GgufValueType::U16,
            3 => GgufValueType::I16,
            4 => GgufValueType::U32,
            5 => GgufValueType::I32,
            6 => GgufValueType::F32,
            7 => GgufValueType::Bool,
            8 => GgufValueType::String,
            9 => GgufValueType::Array,
            10 => GgufValueType::U64,
            11 => GgufValueType::I64,
            12 => GgufValueType::F64,
            _ => return None,
        })
    }

    pub fn to_u32(self) -> u32 {
        self as u32
    }

    fn size_of(self) -> Option<usize> {
        Some(match self {
            GgufValueType::U8 | GgufValueType::I8 | GgufValueType::Bool => 1,
            GgufValueType::U16 | GgufValueType::I16 => 2,
            GgufValueType::U32 | GgufValueType::I32 | GgufValueType::F32 => 4,
            GgufValueType::U64 | GgufValueType::I64 | GgufValueType::F64 => 8,
            _ => return None,
        })
    }
}

/// ggml tensor type ids as stored in the `type` field of a tensor info.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Mxfp4,
    Nvfp4,
    E4M3,
    Other(u32),
}

impl GgmlType {
    pub const fn from_u32(v: u32) -> Self {
        match v {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            9 => GgmlType::Q8_1,
            10 => GgmlType::Q2K,
            11 => GgmlType::Q3K,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            15 => GgmlType::Q8K,
            16 => GgmlType::Iq2Xxs,
            17 => GgmlType::Iq2Xs,
            18 => GgmlType::Iq3Xxs,
            19 => GgmlType::Iq1S,
            20 => GgmlType::Iq4Nl,
            21 => GgmlType::Iq3S,
            22 => GgmlType::Iq2S,
            24 => GgmlType::I8,
            25 => GgmlType::I16,
            26 => GgmlType::I32,
            27 => GgmlType::I64,
            28 => GgmlType::F64,
            29 => GgmlType::Iq1M,
            30 => GgmlType::Bf16,
            39 => GgmlType::Mxfp4,
            40 => GgmlType::Nvfp4,
            43 => GgmlType::E4M3,
            other => GgmlType::Other(other),
        }
    }

    pub const fn to_u32(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q5_0 => 6,
            GgmlType::Q5_1 => 7,
            GgmlType::Q8_0 => 8,
            GgmlType::Q8_1 => 9,
            GgmlType::Q2K => 10,
            GgmlType::Q3K => 11,
            GgmlType::Q4K => 12,
            GgmlType::Q5K => 13,
            GgmlType::Q6K => 14,
            GgmlType::Q8K => 15,
            GgmlType::Iq2Xxs => 16,
            GgmlType::Iq2Xs => 17,
            GgmlType::Iq3Xxs => 18,
            GgmlType::Iq1S => 19,
            GgmlType::Iq4Nl => 20,
            GgmlType::Iq3S => 21,
            GgmlType::Iq2S => 22,
            GgmlType::I8 => 24,
            GgmlType::I16 => 25,
            GgmlType::I32 => 26,
            GgmlType::I64 => 27,
            GgmlType::F64 => 28,
            GgmlType::Iq1M => 29,
            GgmlType::Bf16 => 30,
            GgmlType::Mxfp4 => 39,
            GgmlType::Nvfp4 => 40,
            GgmlType::E4M3 => 43,
            GgmlType::Other(v) => v,
        }
    }

    pub fn quant_type(self) -> Option<QuantType> {
        Some(match self {
            GgmlType::F32 => QuantType::F32,
            GgmlType::F16 => QuantType::Fp16,
            GgmlType::Bf16 => QuantType::Bf16,
            GgmlType::Q4_0 => QuantType::Q4_0,
            GgmlType::Q4_1 => QuantType::Q4_1,
            GgmlType::Q5_0 => QuantType::Q5_0,
            GgmlType::Q5_1 => QuantType::Q5_1,
            GgmlType::Q8_0 => QuantType::Q8_0,
            GgmlType::Q2K => QuantType::Q2K,
            GgmlType::Q3K => QuantType::Q3K,
            GgmlType::Q4K => QuantType::Q4K,
            GgmlType::Q5K => QuantType::Q5K,
            GgmlType::Q6K => QuantType::Q6K,
            GgmlType::Iq2Xxs => QuantType::Iq2Xxs,
            GgmlType::Iq2Xs => QuantType::Iq2Xs,
            GgmlType::Iq3Xxs => QuantType::Iq3Xxs,
            GgmlType::Iq1S => QuantType::Iq1S,
            GgmlType::Iq4Nl => QuantType::Iq4Nl,
            GgmlType::Iq3S => QuantType::Iq3S,
            GgmlType::Iq2S => QuantType::Iq2S,
            GgmlType::Iq1M => QuantType::Iq1M,
            GgmlType::Mxfp4 => QuantType::Mxfp4,
            GgmlType::Nvfp4 => QuantType::Nvfp4,
            GgmlType::E4M3 => QuantType::E4M3,
            _ => return None,
        })
    }

    pub fn name(self) -> String {
        match self {
            GgmlType::Other(v) => format!("type_{v}"),
            other => format!("{other:?}")
                .to_uppercase()
                .replace("Q2K", "Q2_K")
                .replace("Q3K", "Q3_K")
                .replace("Q4K", "Q4_K")
                .replace("Q5K", "Q5_K")
                .replace("Q6K", "Q6_K")
                .replace("Q8K", "Q8_K"),
        }
    }
}

/// One tensor directory entry.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions in file order (`dims[0]` is the fastest-varying axis).
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Byte offset of the tensor data relative to the data section.
    pub offset: u64,
}

impl TensorInfo {
    /// Logical shape: file dimensions reversed, i.e. `[rows, cols]` for a
    /// matrix with `cols` being the contiguous (input) axis.
    pub fn logical_shape(&self) -> Vec<usize> {
        self.dims.iter().rev().map(|&d| d as usize).collect()
    }

    pub fn numel(&self) -> usize {
        self.dims.iter().map(|&d| d as usize).product()
    }

    pub fn checked_numel(&self) -> Option<usize> {
        self.dims
            .iter()
            .try_fold(1usize, |acc, &d| usize::try_from(d).ok()?.checked_mul(acc))
    }

    pub fn quant_type(&self) -> Option<QuantType> {
        self.ggml_type.quant_type()
    }
}

/// `stem-NNNNN-of-NNNNN.gguf` -> `(stem, number)`. The file number is
/// 1-based; the `split.no` key of that shard is `number - 1`.
pub fn split_stem_and_no(path: &Path) -> Option<(String, u64)> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let (left, count) = stem.split_once("-of-")?;
    let count: u64 = count.parse().ok()?;
    let (stem, no) = left.rsplit_once('-')?;
    let no: u64 = no.parse().ok()?;
    if no == 0 || no > count || count < 2 {
        return None;
    }
    Some((stem.to_string(), no))
}

/// Open every shard of a (possibly split) GGUF, ordered by `split.no`.
///
/// A split file `stem-NNNNN-of-NNNNN.gguf` repeats the metadata in every
/// shard and spreads the tensors over them; any shard may be passed. Shard 0
/// is authoritative for the model header (the tokenizer arrays are only
/// written there). The returned vector has one entry for an unsplit file.
pub fn open_shards(path: impl AsRef<Path>) -> Result<Vec<GgufFile>, EngineError> {
    let path = path.as_ref().to_path_buf();
    let first = GgufFile::open(&path)?;
    let count = first.get_u64("split.count").unwrap_or(1);
    if count <= 1 {
        return Ok(vec![first]);
    }
    let arch = first.arch().map(str::to_string);
    let (stem, _) = split_stem_and_no(&path).ok_or_else(|| {
        EngineError::Format(format!(
            "{}: split into {count} shards but not named stem-NNNNN-of-NNNNN.gguf",
            path.display()
        ))
    })?;
    let mut shards = Vec::with_capacity(count as usize);
    for no in 0..count {
        // files are numbered from 1, `split.no` from 0
        let p = path.with_file_name(format!("{stem}-{:05}-of-{count:05}.gguf", no + 1));
        let f = GgufFile::open(&p)?;
        let (f_no, f_count) = f.split();
        if f_no != no || f_count != count {
            return Err(EngineError::Format(format!(
                "{}: shard {f_no} of {f_count}, expected {no} of {count}",
                p.display()
            )));
        }
        // later shards may carry only the split keys; a declared
        // architecture must still agree with shard 0
        if let Some(a) = f.arch() {
            if arch.as_deref() != Some(a) {
                return Err(EngineError::Format(format!(
                    "{}: architecture {a:?} differs from shard 0 ({arch:?})",
                    p.display()
                )));
            }
        }
        shards.push(f);
    }
    Ok(shards)
}

/// A memory-mapped or in-memory zero-copy (`Bytes`) GGUF container.
///
/// # Safety
/// Like every mmap-based loader, when opened from a file via [`GgufFile::open`],
/// the file must not be truncated while the file (or any `WeightData` derived
/// from it) is alive.
#[derive(Debug)]
pub struct GgufFile {
    pub path: PathBuf,
    pub version: u32,
    pub metadata: HashMap<String, GgufValue>,
    /// Insertion-ordered metadata keys (GGUF allows duplicates; the last one wins).
    pub metadata_order: Vec<String>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub data_offset: u64,
    map: Bytes,
}

impl GgufFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, EngineError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let len = file.metadata()?.len();
        if len < 24 {
            return Err(EngineError::Format(format!(
                "{}: too small for a GGUF header",
                path.display()
            )));
        }
        // SAFETY: we never mutate the file while mapped; the caller owns it.
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_bytes(path, Bytes::from_owner(mmap))
    }

    /// Parse a GGUF v2/v3 container from an existing zero-copy shared [`Bytes`]
    /// buffer (e.g. an embedded `dspark/gguf` or `vision/mmproj` section inside
    /// a `.basalt` pack).
    pub fn from_bytes(label: impl Into<PathBuf>, map: Bytes) -> Result<Self, EngineError> {
        let path = label.into();
        let len = map.len() as u64;
        if len < 24 {
            return Err(EngineError::Format(format!(
                "{}: too small for a GGUF header",
                path.display()
            )));
        }
        let bytes: &[u8] = &map;
        let mut r = Reader { b: bytes, pos: 0 };
        if &bytes[0..4] != GGUF_MAGIC {
            return Err(EngineError::Format(format!(
                "{}: not a GGUF file",
                path.display()
            )));
        }
        r.pos = 4;
        let version = r.u32()?;
        if !(2..=GGUF_VERSION).contains(&version) {
            return Err(EngineError::Format(format!(
                "unsupported GGUF version {version}"
            )));
        }
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;
        const MAX_GGUF_KV_COUNT: u64 = 1_000_000;
        const MAX_GGUF_TENSOR_COUNT: u64 = 1_000_000;
        let body_bytes = len - 24;
        if kv_count > MAX_GGUF_KV_COUNT || kv_count > body_bytes / 13 {
            return Err(EngineError::Format(format!(
                "{}: excessive GGUF kv_count {kv_count}",
                path.display()
            )));
        }
        if tensor_count > MAX_GGUF_TENSOR_COUNT || tensor_count > body_bytes / 32 {
            return Err(EngineError::Format(format!(
                "{}: excessive GGUF tensor_count {tensor_count}",
                path.display()
            )));
        }
        let mut metadata = HashMap::new();
        let mut order = Vec::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = r.string()?;
            let vt = GgufValueType::from_u32(r.u32()?)
                .ok_or_else(|| EngineError::Format(format!("bad value type for key {key}")))?;
            let value = r.value(vt)?;
            if !metadata.contains_key(&key) {
                order.push(key.clone());
            }
            metadata.insert(key, value);
        }
        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            if n_dims == 0 || n_dims > 4 {
                return Err(EngineError::Format(format!(
                    "tensor {name}: bad dim count {n_dims}"
                )));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ggml_type = GgmlType::from_u32(r.u32()?);
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }
        let alignment = metadata
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .unwrap_or(32)
            .max(1);
        let data_offset = (r.pos as u64)
            .div_ceil(alignment)
            .checked_mul(alignment)
            .ok_or_else(|| {
                EngineError::Format(format!("{}: GGUF data_offset overflow", path.display()))
            })?;
        if data_offset > len {
            return Err(EngineError::Format(format!(
                "{}: header exceeds file size",
                path.display()
            )));
        }
        Ok(Self {
            path,
            version,
            metadata,
            metadata_order: order,
            tensors,
            alignment,
            data_offset,
            map,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// `split.no` / `split.count` of a split GGUF (`(0, 1)` when unsplit).
    pub fn split(&self) -> (u64, u64) {
        (
            self.get_u64("split.no").unwrap_or(0),
            self.get_u64("split.count").unwrap_or(1),
        )
    }

    fn tensor_span(&self, info: &TensorInfo) -> Result<(QuantType, usize, usize), EngineError> {
        let qt = info.quant_type().ok_or_else(|| {
            EngineError::Format(format!(
                "{}: unsupported tensor type {}",
                info.name,
                info.ggml_type.name()
            ))
        })?;
        let n = info
            .checked_numel()
            .ok_or_else(|| EngineError::Format(format!("{}: tensor shape overflow", info.name)))?;
        let bs = qt.block_size();
        if !n.is_multiple_of(bs) {
            return Err(EngineError::Format(format!(
                "{}: {n} elements not divisible by block size {bs}",
                info.name
            )));
        }
        let bpb = qt
            .bytes_per_block()
            .ok_or_else(|| EngineError::Format(format!("{qt} unsupported")))?;
        let nbytes = (n / bs).checked_mul(bpb).ok_or_else(|| {
            EngineError::Format(format!("{}: tensor byte size overflow", info.name))
        })?;
        let start_u64 = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| EngineError::Format(format!("{}: tensor offset overflow", info.name)))?;
        let start = usize::try_from(start_u64).map_err(|_| {
            EngineError::Format(format!(
                "{}: tensor offset exceeds addressable memory",
                info.name
            ))
        })?;
        let end = start.checked_add(nbytes).ok_or_else(|| {
            EngineError::Format(format!("{}: tensor end offset overflow", info.name))
        })?;
        if end > self.map.len() {
            return Err(EngineError::Format(format!(
                "{}: tensor data exceeds file size",
                info.name
            )));
        }
        Ok((qt, start, end))
    }

    /// Raw bytes of a tensor.
    pub fn tensor_bytes(&self, info: &TensorInfo) -> Result<&[u8], EngineError> {
        let (_, start, end) = self.tensor_span(info)?;
        Ok(&self.map[start..end])
    }

    /// Zero-copy `WeightData` for a tensor (logical shape, GGUF dtype).
    pub fn weight(&self, info: &TensorInfo) -> Result<WeightData, EngineError> {
        let (dtype, start, end) = self.tensor_span(info)?;
        let data = self.map.slice(start..end);
        WeightData::new(info.logical_shape(), dtype, data)
    }

    /// Zero-copy raw byte slice from the tensor data section starting at `rel_offset`.
    pub fn raw_slice(&self, rel_offset: u64, byte_len: usize) -> Result<Bytes, EngineError> {
        let start_u64 = self
            .data_offset
            .checked_add(rel_offset)
            .ok_or_else(|| EngineError::Format("raw_slice offset overflow".into()))?;
        let start = usize::try_from(start_u64).map_err(|_| {
            EngineError::Format("raw_slice offset exceeds addressable memory".into())
        })?;
        let end = start
            .checked_add(byte_len)
            .ok_or_else(|| EngineError::Format("raw_slice end overflow".into()))?;
        if end > self.map.len() {
            return Err(EngineError::Format(format!(
                "raw_slice [{start}, {end}) exceeds file size ({})",
                self.map.len()
            )));
        }
        Ok(self.map.slice(start..end))
    }

    /// Iterate over all tensors as `(name, WeightData)`.
    pub fn weights(&self) -> impl Iterator<Item = Result<(String, WeightData), EngineError>> + '_ {
        self.tensors
            .iter()
            .map(|t| Ok((t.name.clone(), self.weight(t)?)))
    }

    // ------------------------------------------------------------ metadata
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.metadata.get(key)
    }

    pub fn arch(&self) -> Option<&str> {
        self.get("general.architecture").and_then(GgufValue::as_str)
    }

    /// Look up `{arch}.{name}` with the architecture prefix.
    pub fn arch_key(&self, name: &str) -> Option<&GgufValue> {
        let arch = self.arch()?;
        self.get(&format!("{arch}.{name}"))
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.get(key).and_then(GgufValue::as_f32)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(GgufValue::as_str)
    }
}

impl GgufValue {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match self {
            GgufValue::U8(v) => *v as u64,
            GgufValue::I8(v) => u64::try_from(*v).ok()?,
            GgufValue::U16(v) => *v as u64,
            GgufValue::I16(v) => u64::try_from(*v).ok()?,
            GgufValue::U32(v) => *v as u64,
            GgufValue::I32(v) => u64::try_from(*v).ok()?,
            GgufValue::U64(v) => *v,
            GgufValue::I64(v) => u64::try_from(*v).ok()?,
            GgufValue::Bool(v) => *v as u64,
            _ => return None,
        })
    }

    pub fn as_f32(&self) -> Option<f32> {
        Some(match self {
            GgufValue::F32(v) => *v,
            GgufValue::F64(v) => *v as f32,
            GgufValue::I32(v) => *v as f32,
            GgufValue::I64(v) => *v as f32,
            GgufValue::U64(v) => *v as f32,
            GgufValue::U32(v) => *v as f32,
            _ => return None,
        })
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::String(s) => Some(s),
            _ => None,
        }
    }

    /// A boolean (or an integer 0 / 1).
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(b) => Some(*b),
            GgufValue::U8(v) => Some(*v != 0),
            GgufValue::U32(v) => Some(*v != 0),
            other => other.as_u64().map(|v| v != 0),
        }
    }

    /// A signed integer of any width.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GgufValue::I8(v) => Some(*v as i64),
            GgufValue::I16(v) => Some(*v as i64),
            GgufValue::I32(v) => Some(*v as i64),
            GgufValue::I64(v) => Some(*v),
            other => other.as_u64().map(|v| v as i64),
        }
    }

    pub fn as_array(&self) -> Option<&[GgufValue]> {
        match self {
            GgufValue::Array(v) => Some(v),
            _ => None,
        }
    }

    pub fn type_of(&self) -> GgufValueType {
        match self {
            GgufValue::U8(_) => GgufValueType::U8,
            GgufValue::I8(_) => GgufValueType::I8,
            GgufValue::U16(_) => GgufValueType::U16,
            GgufValue::I16(_) => GgufValueType::I16,
            GgufValue::U32(_) => GgufValueType::U32,
            GgufValue::I32(_) => GgufValueType::I32,
            GgufValue::F32(_) => GgufValueType::F32,
            GgufValue::Bool(_) => GgufValueType::Bool,
            GgufValue::String(_) => GgufValueType::String,
            GgufValue::Array(_) => GgufValueType::Array,
            GgufValue::U64(_) => GgufValueType::U64,
            GgufValue::I64(_) => GgufValueType::I64,
            GgufValue::F64(_) => GgufValueType::F64,
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], EngineError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| EngineError::Format("truncated GGUF".into()))?;
        if end > self.b.len() {
            return Err(EngineError::Format("truncated GGUF".into()));
        }
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32, EngineError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, EngineError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String, EngineError> {
        let n = self.u64()? as usize;
        if n > self.b.len() {
            return Err(EngineError::Format("string length exceeds file".into()));
        }
        let s = self.take(n)?;
        String::from_utf8(s.to_vec())
            .map_err(|e| EngineError::Format(format!("invalid utf-8 string: {e}")))
    }

    fn value(&mut self, vt: GgufValueType) -> Result<GgufValue, EngineError> {
        self.value_depth(vt, 0)
    }

    fn value_depth(&mut self, vt: GgufValueType, depth: usize) -> Result<GgufValue, EngineError> {
        const MAX_ARRAY_DEPTH: usize = 4;
        Ok(match vt {
            GgufValueType::U8 => GgufValue::U8(self.take(1)?[0]),
            GgufValueType::I8 => GgufValue::I8(self.take(1)?[0] as i8),
            GgufValueType::U16 => {
                GgufValue::U16(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
            }
            GgufValueType::I16 => {
                GgufValue::I16(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
            }
            GgufValueType::U32 => GgufValue::U32(self.u32()?),
            GgufValueType::I32 => GgufValue::I32(self.u32()? as i32),
            GgufValueType::F32 => {
                GgufValue::F32(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
            }
            GgufValueType::Bool => GgufValue::Bool(self.take(1)?[0] != 0),
            GgufValueType::String => GgufValue::String(self.string()?),
            GgufValueType::Array => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(EngineError::Format(
                        "nested GGUF array exceeds maximum depth".into(),
                    ));
                }
                let et = GgufValueType::from_u32(self.u32()?)
                    .ok_or_else(|| EngineError::Format("bad array element type".into()))?;
                let n_u64 = self.u64()?;
                let rem = self.b.len().saturating_sub(self.pos) as u64;
                if n_u64 > rem {
                    return Err(EngineError::Format("array length exceeds file".into()));
                }
                let n = usize::try_from(n_u64)
                    .map_err(|_| EngineError::Format("array length overflow".into()))?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value_depth(et, depth + 1)?);
                }
                GgufValue::Array(v)
            }
            GgufValueType::U64 => GgufValue::U64(self.u64()?),
            GgufValueType::I64 => GgufValue::I64(self.u64()? as i64),
            GgufValueType::F64 => {
                GgufValue::F64(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
        })
    }
}

#[allow(dead_code)]
fn _assert_value_type_sizes(vt: GgufValueType) -> Option<usize> {
    vt.size_of()
}
