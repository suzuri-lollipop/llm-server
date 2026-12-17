//! Reader for the `.basalt` model-file container (format version 2).
//!
//! One file holds everything an engine loads: a 64 KiB header with a table
//! of up to 511 named sections (2 MiB aligned, each with a SHA-256), then the
//! sections themselves. The layout is `include/basalt/core/model_format.hpp`
//! of the Basalt project; this reader is written from that header and from
//! the files themselves.
//!
//! Sections a Hy4-flash pack carries (other packs carry a subset):
//!
//! * `meta` - JSON: the source GGUF metadata (`gguf_kv`), the type, shape and
//!   offset of every source tensor (`tensors`), the `geometry`, the `engram`
//!   hash constants and the `rope` sections.
//! * `tokenizer/<file>` - the tokenizer's files (vocabulary, merges, token
//!   types, chat template).
//! * `dense` + `dense.index` - the pool of float tensors and their table
//!   (text, `# dense index v3`).
//! * `experts` + `experts.layout` - the routed experts' blobs, one per
//!   expert, `[gate | up | down]` in a quantized type, and the per-layer
//!   table (text, `# experts v6`).
//! * `gguf` - every other tensor of the source GGUF, raw bytes at the offsets
//!   of `meta.tensors`.
//! * `engram` - the Engram table: rows of `row_values` E4M3 values.
//! * `vision/mmproj`, `dfly` - the vision projector and the drafter, whole.
//!
//! Weights are never copied: the file is mapped once and every tensor is a
//! zero-copy slice ([`WeightData`] with a shared [`Bytes`]).

use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use bytes::Bytes;
use engine_core::{EngineConfig, EngineError, QuantType, Result, WeightData};
use memmap2::Mmap;
use serde_json::Value;

pub mod config;
pub mod load;
pub mod vision;

pub use config::pack_config;
pub use load::load_pack;
pub use vision::{EncodedImage, Hy4VisionEncoder, Hy4VisionTokenConfig};

/// Magic of every `.basalt` file.
pub const MAGIC: &[u8; 8] = b"BASALTMF";
/// The reader's (and the current writers') version.
pub const VERSION: u32 = 2;
/// Every section starts at a multiple of this, so it can be mapped.
pub const SECTION_ALIGN: u64 = 2 << 20;
/// Size of the header including the section table.
pub const HEADER_BYTES: u64 = 64 << 10;
const FILE_HEADER_BYTES: u64 = 64;
const SECTION_ENTRY_BYTES: u64 = 128;

/// One section of the file table.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Section {
    pub name: String,
    /// From the start of the file; a multiple of [`SECTION_ALIGN`].
    pub offset: u64,
    pub bytes: u64,
    pub sha256: [u8; 32],
}

/// The container: header and section table, plus the mapping.
pub struct BasaltFile {
    path: PathBuf,
    file_bytes: u64,
    sections: Vec<Section>,
    /// The whole file, mapped once and shared by every weight slice.
    map: Bytes,
}

impl std::fmt::Debug for BasaltFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BasaltFile")
            .field("path", &self.path)
            .field("file_bytes", &self.file_bytes)
            .field("sections", &self.sections.len())
            .finish()
    }
}

impl BasaltFile {
    /// Open and validate the container: magic, version, size and the bounds
    /// and alignment of every section. The whole file is mapped read-only.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_bytes = file.metadata()?.len();
        let map: Bytes = Bytes::from_owner(unsafe { Mmap::map(&file) }?);
        if map.len() as u64 != file_bytes || file_bytes < HEADER_BYTES {
            return Err(EngineError::Format(format!(
                "{}: {} bytes, too short for a .basalt header",
                path.display(),
                file_bytes
            )));
        }
        if &map[0..8] != MAGIC {
            return Err(EngineError::Format(format!(
                "{}: not a .basalt file (magic {:?})",
                path.display(),
                &map[0..8]
            )));
        }
        let version = u32::from_le_bytes(map[8..12].try_into().unwrap());
        if version != VERSION {
            return Err(EngineError::Format(format!(
                "{}: .basalt version {version}, this reader reads version {VERSION}",
                path.display()
            )));
        }
        let n_sections = u32::from_le_bytes(map[12..16].try_into().unwrap()) as u64;
        let declared = u64::from_le_bytes(map[16..24].try_into().unwrap());
        if declared != file_bytes {
            return Err(EngineError::Format(format!(
                "{}: header says {declared} bytes, the file has {file_bytes} (truncated?)",
                path.display()
            )));
        }
        if FILE_HEADER_BYTES + n_sections * SECTION_ENTRY_BYTES > HEADER_BYTES {
            return Err(EngineError::Format(format!(
                "{}: {n_sections} sections exceed the header",
                path.display()
            )));
        }
        let mut sections = Vec::with_capacity(n_sections as usize);
        for i in 0..n_sections {
            let at = (FILE_HEADER_BYTES + i * SECTION_ENTRY_BYTES) as usize;
            let entry = &map[at..at + SECTION_ENTRY_BYTES as usize];
            let name = String::from_utf8_lossy(&entry[..64])
                .trim_end_matches('\0')
                .to_string();
            let offset = u64::from_le_bytes(entry[64..72].try_into().unwrap());
            let bytes = u64::from_le_bytes(entry[72..80].try_into().unwrap());
            let sha256: [u8; 32] = entry[80..112].try_into().unwrap();
            if name.is_empty() {
                return Err(EngineError::Format(format!(
                    "{}: section {i} has no name",
                    path.display()
                )));
            }
            if offset % SECTION_ALIGN != 0
                || offset.checked_add(bytes).is_none_or(|end| end > file_bytes)
            {
                return Err(EngineError::Format(format!(
                    "{}: section {name} [{offset}, {offset}+{bytes}) is outside the file or misaligned",
                    path.display()
                )));
            }
            sections.push(Section {
                name,
                offset,
                bytes,
                sha256,
            });
        }
        Ok(Self {
            path,
            file_bytes,
            sections,
            map,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn file_bytes(&self) -> u64 {
        self.file_bytes
    }

    pub fn sections(&self) -> &[Section] {
        &self.sections
    }

    pub fn section(&self, name: &str) -> Option<&Section> {
        self.sections.iter().find(|s| s.name == name)
    }

    /// The section's bytes, zero-copy.
    pub fn section_bytes(&self, name: &str) -> Result<&[u8]> {
        let s = self.section(name).ok_or_else(|| {
            EngineError::Format(format!("{}: no section {name}", self.path.display()))
        })?;
        let at = s.offset as usize;
        Ok(&self.map[at..at + s.bytes as usize])
    }

    /// A reference-counted zero-copy slice of the section (for weights that
    /// outlive the reader); the mapping lives as long as any slice of it.
    pub fn section_slice(&self, name: &str) -> Result<Bytes> {
        let s = self.section(name).ok_or_else(|| {
            EngineError::Format(format!("{}: no section {name}", self.path.display()))
        })?;
        let at = s.offset as usize;
        Ok(self.map.slice(at..at + s.bytes as usize))
    }

    /// The whole mapped file as a shared buffer.
    pub fn mapped(&self) -> Bytes {
        self.map.clone()
    }

    /// Hash a section with SHA-256 and compare it with the table.
    pub fn verify_section(&self, name: &str) -> Result<bool> {
        use sha2::{Digest, Sha256};
        let bytes = self.section_bytes(name)?;
        let s = self.section(name).unwrap();
        let mut h = Sha256::new();
        // feed in chunks so a 60 GiB section never needs a second copy
        for chunk in bytes.chunks(64 << 20) {
            h.update(chunk);
        }
        Ok(h.finalize().as_slice() == s.sha256)
    }

    /// Read the `meta` section as JSON.
    pub fn meta(&self) -> Result<Value> {
        let bytes = self.section_bytes("meta")?;
        serde_json::from_slice(bytes)
            .map_err(|e| EngineError::Format(format!("{}: meta: {e}", self.path.display())))
    }
}

// Mmap is Send + Sync and derefs to [u8], so `Bytes::from_owner` keeps the
// mapping alive as long as any weight slice references it.

/// A tensor of the source GGUF as `meta.tensors` lists it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRef {
    pub name: String,
    /// ggml type id.
    pub type_id: u32,
    /// In GGUF order (innermost dimension first).
    pub shape: Vec<u64>,
    /// Relative to the `gguf` section.
    pub offset: u64,
    pub bytes: u64,
    /// A tensor that lives in another section (`engram`).
    pub section: Option<String>,
}

impl TensorRef {
    pub fn quant_type(&self) -> Option<QuantType> {
        ggml_type_to_quant(self.type_id)
    }

    /// Shape as `[outer .. inner]` (row-major, as the engine stores weights).
    pub fn row_major_shape(&self) -> Vec<usize> {
        self.shape.iter().rev().map(|&d| d as usize).collect()
    }
}

/// ggml type id -> [`QuantType`] for the types a pack stores.
pub fn ggml_type_to_quant(id: u32) -> Option<QuantType> {
    Some(match id {
        0 => QuantType::F32,
        1 => QuantType::Fp16,
        8 => QuantType::Q8_0,
        30 => QuantType::Bf16,
        40 => QuantType::Nvfp4,
        43 => QuantType::E4M3,
        _ => return None,
    })
}

/// One line of `dense.index` (v3): a float tensor of the `dense` pool or a
/// tensor served from the `gguf` section.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DenseIndexRow {
    pub name: String,
    /// 2: F32 widened into the pool; 3: F32 narrowed to F16 by the loader;
    /// 5: F16/BF16 values; 0: a quantized tensor served from the source.
    pub kind: u32,
    /// Offset inside the `dense` pool (zero for served tensors).
    pub pool_offset: u64,
    pub bytes: u64,
    pub ne0: u64,
    /// Product of the remaining dimensions.
    pub ne1: u64,
    /// ggml type id of a served tensor.
    pub type_id: u32,
}

/// One line of `experts.layout` (v6).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertLayer {
    pub layer: usize,
    /// Gate/up and down ggml type ids.
    pub gu_type: u32,
    pub d_type: u32,
    /// Inside the `experts` section.
    pub offset: u64,
    pub blob_bytes: u64,
}

/// The Engram table and its hash constants.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngramMeta {
    pub section: String,
    /// Absolute file offset of row 0.
    pub offset: u64,
    pub rows: u64,
    pub row_values: usize,
    pub row_bytes: usize,
}

/// A pack: the container plus everything the loaders need from `meta`.
pub struct Pack {
    pub file: BasaltFile,
    /// The experts section copied into anonymous host memory (see
    /// [`Pack::stage_experts_in_ram`]), when staged.
    pub experts_ram: Option<Bytes>,
    /// The Engram table copied into anonymous host memory: its rows are read
    /// at random, which through the file mapping is a disk read per page.
    pub engram_ram: Option<Bytes>,
    pub meta: Value,
    pub tensors: HashMap<String, TensorRef>,
    pub dense_index: HashMap<String, DenseIndexRow>,
    pub experts_layout: Vec<ExpertLayer>,
    pub engram: Option<EngramMeta>,
}

impl std::fmt::Debug for Pack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Pack")
            .field("file", &self.file)
            .field("tensors", &self.tensors.len())
            .field("experts", &self.experts_layout.len())
            .field("engram", &self.gram_debug())
            .finish()
    }
}

impl Pack {
    /// Open a pack: the container, `meta`, `dense.index` and `experts.layout`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = BasaltFile::open(path)?;
        let meta = file.meta()?;
        let arch = meta.get("arch").and_then(Value::as_str).unwrap_or("");
        if arch != "hy4flash" {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "{}: arch {arch:?}; this reader runs hy4flash packs",
                file.path().display()
            )));
        }
        let mut tensors = HashMap::new();
        if let Some(map) = meta.get("tensors").and_then(Value::as_object) {
            for (name, t) in map {
                let shape: Vec<u64> = t
                    .get("shape")
                    .and_then(Value::as_array)
                    .map(|a| a.iter().filter_map(Value::as_u64).collect())
                    .ok_or_else(|| {
                        EngineError::Format(format!("meta.tensors[{name}]: no shape"))
                    })?;
                tensors.insert(
                    name.clone(),
                    TensorRef {
                        name: name.clone(),
                        type_id: t.get("type_id").and_then(Value::as_u64).unwrap_or(0) as u32,
                        shape,
                        offset: t.get("offset").and_then(Value::as_u64).unwrap_or(0),
                        bytes: t.get("bytes").and_then(Value::as_u64).unwrap_or(0),
                        section: t.get("section").and_then(Value::as_str).map(String::from),
                    },
                );
            }
        }
        let dense_index = if file.section("dense.index").is_some() {
            parse_dense_index(file.section_bytes("dense.index")?)?
        } else {
            HashMap::new()
        };
        let experts_layout = if file.section("experts.layout").is_some() {
            parse_experts_layout(file.section_bytes("experts.layout")?)?
        } else {
            Vec::new()
        };
        let engram = meta.get("engram").and_then(|e| {
            let section = e.get("section")?.as_str()?;
            let s = file.section(section)?;
            Some(EngramMeta {
                section: section.to_string(),
                offset: s.offset,
                rows: e.get("rows")?.as_u64()?,
                row_values: e.get("row_values")?.as_u64()? as usize,
                row_bytes: e.get("row_bytes")?.as_u64()? as usize,
            })
        });
        Ok(Self {
            file,
            experts_ram: None,
            engram_ram: None,
            meta,
            tensors,
            dense_index,
            experts_layout,
            engram,
        })
    }

    fn gram_debug(&self) -> Option<(u64, usize)> {
        self.engram.as_ref().map(|e| (e.rows, e.row_values))
    }

    /// `meta.gguf_kv[key]`.
    pub fn kv(&self, key: &str) -> Option<&Value> {
        self.meta.get("gguf_kv")?.get(key)
    }

    pub fn name(&self) -> &str {
        self.meta.get("name").and_then(Value::as_str).unwrap_or("")
    }

    /// The zero-copy bytes of tensor `name` wherever the index puts it.
    pub fn tensor_bytes(&self, name: &str) -> Result<Bytes> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingWeight(name.to_string()))?;
        if let Some(ram) = self.engram_ram.clone() {
            if name == "per_layer_token_embd.weight" {
                return Ok(ram.slice(t.offset as usize..(t.offset + t.bytes) as usize));
            }
        }
        let (section, offset, bytes) = if let Some(s) = &t.section {
            (s.as_str(), t.offset, t.bytes)
        } else if let Some(row) = self.dense_index.get(name) {
            if row.kind == 0 {
                ("gguf", t.offset, t.bytes)
            } else {
                ("dense", row.pool_offset, row.bytes)
            }
        } else {
            ("gguf", t.offset, t.bytes)
        };
        let sec = self
            .file
            .section(section)
            .ok_or_else(|| EngineError::Format(format!("tensor {name}: no section {section}")))?;
        let at = (sec.offset + offset) as usize;
        let end = at + bytes as usize;
        if end > (sec.offset + sec.bytes) as usize {
            return Err(EngineError::Format(format!(
                "tensor {name}: [{offset}, +{bytes}) leaves section {section}"
            )));
        }
        self.file
            .section_slice(section)
            .map(|s| s.slice((offset as usize)..(offset + bytes) as usize))
    }

    /// The tensor as a [`WeightData`] in the engine's layout: shape is
    /// `[rows, cols]` with the innermost GGUF dimension as `cols` (for
    /// 3-D tensors, `cols` is the product of the remaining dimensions,
    /// matching the dense index row).
    pub fn tensor(&self, name: &str) -> Result<WeightData> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| EngineError::MissingWeight(name.to_string()))?;
        let dtype = t.quant_type().ok_or_else(|| {
            EngineError::UnsupportedArchitecture(format!(
                "{name}: ggml type {} is not supported",
                t.type_id
            ))
        })?;
        // a 2-D weight is [rows = outer dimension, cols = innermost (ne0)]
        let shape = if let Some(row) = self.dense_index.get(name) {
            if row.ne1 > 0 {
                vec![row.ne1 as usize, row.ne0 as usize]
            } else {
                vec![row.ne0 as usize]
            }
        } else if t.shape.len() >= 2 {
            let rm = t.row_major_shape();
            vec![rm[0], rm[1..].iter().product::<usize>()]
        } else {
            t.row_major_shape()
        };
        // F32 tensors widened into the dense pool are stored as F32 even when
        // the source type says F16/BF16 (index kinds 2 and 5 keep their type)
        let dtype = if let Some(row) = self.dense_index.get(name) {
            match row.kind {
                2 => QuantType::F32,
                _ => dtype,
            }
        } else {
            dtype
        };
        WeightData::new(shape, dtype, self.tensor_bytes(name)?)
    }

    /// The layer's expert table.
    pub fn expert_layer(&self, layer: usize) -> Option<&ExpertLayer> {
        self.experts_layout.iter().find(|e| e.layer == layer)
    }

    /// Expert `e` of `layer`: the blob `[gate | up | down]` and the FP32
    /// tail `{s_gate, s_up, s_down, 0}` (ones when the type has no tail).
    pub fn expert_blob(&self, layer: usize, expert: usize) -> Result<(Bytes, [f32; 4])> {
        let l = self
            .expert_layer(layer)
            .ok_or_else(|| EngineError::MissingWeight(format!("experts of layer {layer}")))?;
        let sec = self
            .file
            .section("experts")
            .ok_or_else(|| EngineError::Format("no experts section".to_string()))?;
        let has_tail = l.gu_type == 40;
        let body = l.blob_bytes - if has_tail { 16 } else { 0 };
        let at = (sec.offset + l.offset) as usize + expert * l.blob_bytes as usize;
        let all = self.file.section_slice("experts")?;
        let rel = at - sec.offset as usize;
        let blob = all.slice(rel..rel + body as usize);
        let mut scales = [1.0f32; 4];
        if has_tail {
            let tail = &all[rel + body as usize..rel + body as usize + 16];
            for (i, s) in scales.iter_mut().enumerate() {
                *s = f32::from_le_bytes(tail[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        Ok((blob, scales))
    }

    /// Copy Engram rows out of the table.
    pub fn engram_rows(&self, rows: &[u32]) -> Result<Vec<u8>> {
        let e = self.engram.as_ref().ok_or_else(|| {
            EngineError::UnsupportedArchitecture("the pack has no Engram table".into())
        })?;
        let bytes: &[u8] = if let Some(ram) = self.engram_ram.as_ref() {
            ram.as_ref()
        } else {
            self.file.section_bytes(&e.section)?
        };
        let mut out = vec![0u8; rows.len() * e.row_bytes];
        for (i, &r) in rows.iter().enumerate() {
            if r as u64 >= e.rows {
                return Err(EngineError::InvalidArgument(format!(
                    "engram row {r} outside the table ({} rows)",
                    e.rows
                )));
            }
            let at = r as usize * e.row_bytes;
            out[i * e.row_bytes..(i + 1) * e.row_bytes]
                .copy_from_slice(&bytes[at..at + e.row_bytes]);
        }
        Ok(out)
    }

    /// A tokenizer file's bytes.
    pub fn tokenizer_file(&self, name: &str) -> Result<&[u8]> {
        self.file.section_bytes(&format!("tokenizer/{name}"))
    }

    /// The engine configuration of the pack.
    pub fn config(&self) -> Result<EngineConfig> {
        pack_config(self)
    }

    /// True when this `.basalt` pack embeds a `vision/mmproj` projector section.
    pub fn has_vision(&self) -> bool {
        self.file.section("vision/mmproj").is_some()
    }

    /// Extract Hy4-flash multimodal special token IDs and M-RoPE sections from pack metadata.
    pub fn vision_token_config(&self) -> Hy4VisionTokenConfig {
        let mut tokens = Hy4VisionTokenConfig::default();
        if let Some(hf) = self.meta.get("hf_config") {
            if let Some(id) = hf.get("image_start_token_id").and_then(Value::as_u64) {
                tokens.image_start_token_id = id as u32;
            }
            if let Some(id) = hf.get("image_end_token_id").and_then(Value::as_u64) {
                tokens.image_end_token_id = id as u32;
            }
            if let Some(id) = hf.get("image_token_id").and_then(Value::as_u64) {
                tokens.image_token_id = id as u32;
            }
            if let Some(id) = hf.get("image_newline_token_id").and_then(Value::as_u64) {
                tokens.image_newline_token_id = id as u32;
            }
        }
        if let Some(sec) = self
            .meta
            .get("rope")
            .and_then(|r| r.get("mrope_section"))
            .and_then(Value::as_array)
        {
            if sec.len() >= 3 {
                if let (Some(a), Some(b), Some(c)) =
                    (sec[0].as_u64(), sec[1].as_u64(), sec[2].as_u64())
                {
                    tokens.mrope_sections = [a as usize, b as usize, c as usize];
                }
            }
        }
        tokens
    }

    /// Load the embedded `vision/mmproj` encoder zero-copy from the mapped pack
    /// (returns `Ok(None)` when the pack carries no vision section).
    pub fn load_vision_encoder(&self) -> Result<Option<Hy4VisionEncoder>> {
        if !self.has_vision() {
            return Ok(None);
        }
        let slice = self.file.section_slice("vision/mmproj")?;
        let gguf = gguf::GgufFile::from_bytes(
            self.file.path().with_extension("vision-mmproj.gguf"),
            slice,
        )?;
        let tokens = self.vision_token_config();
        let enc = Hy4VisionEncoder::from_gguf(&gguf, tokens)?;
        Ok(Some(enc))
    }
}

/// Parse `dense.index` (text).
pub fn parse_dense_index(text: &[u8]) -> Result<HashMap<String, DenseIndexRow>> {
    let text = std::str::from_utf8(text)
        .map_err(|_| EngineError::Format("dense.index is not UTF-8".into()))?;
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("");
    if first.trim_end() != "# dense index v3" {
        return Err(EngineError::Format(format!(
            "dense.index: {first:?}, expected \"# dense index v3\""
        )));
    }
    let mut out = HashMap::new();
    for (n, line) in lines.enumerate() {
        let line = line.trim_end();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 12 {
            return Err(EngineError::Format(format!(
                "dense.index line {}: {} fields",
                n + 2,
                f.len()
            )));
        }
        let num = |i: usize| f[i].parse::<u64>();
        let row = DenseIndexRow {
            name: f[0].to_string(),
            kind: num(2)
                .map_err(|e| EngineError::Format(format!("dense.index {}: kind {e}", f[0])))?
                as u32,
            pool_offset: num(5)
                .map_err(|e| EngineError::Format(format!("dense.index {}: offset {e}", f[0])))?,
            bytes: num(6)
                .map_err(|e| EngineError::Format(format!("dense.index {}: bytes {e}", f[0])))?,
            ne0: num(7)
                .map_err(|e| EngineError::Format(format!("dense.index {}: ne0 {e}", f[0])))?,
            ne1: num(8)
                .map_err(|e| EngineError::Format(format!("dense.index {}: ne1 {e}", f[0])))?,
            type_id: num(9)
                .map_err(|e| EngineError::Format(format!("dense.index {}: type {e}", f[0])))?
                as u32,
        };
        out.insert(row.name.clone(), row);
    }
    Ok(out)
}

/// Parse `experts.layout` (text).
pub fn parse_experts_layout(text: &[u8]) -> Result<Vec<ExpertLayer>> {
    let text = std::str::from_utf8(text)
        .map_err(|_| EngineError::Format("experts.layout is not UTF-8".into()))?;
    let mut lines = text.lines();
    let first = lines.next().unwrap_or("");
    if !first.starts_with("# experts v") {
        return Err(EngineError::Format(format!(
            "experts.layout: {first:?}, expected \"# experts vN\""
        )));
    }
    let mut out = Vec::new();
    for (n, line) in lines.enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 5 {
            return Err(EngineError::Format(format!(
                "experts.layout line {n}: {line:?}"
            )));
        }
        let v = |i: usize| {
            f[i].parse::<u64>()
                .map_err(|e| EngineError::Format(format!("experts.layout line {n}: {e}")))
        };
        out.push(ExpertLayer {
            layer: v(0)? as usize,
            gu_type: v(1)? as u32,
            d_type: v(2)? as u32,
            offset: v(3)?,
            blob_bytes: v(4)?,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_index_parses() {
        let text = b"# dense index v3\n# align 64 pool 384 tensors 2\nblk.3.attn_output.weight 0 0 0 0 0 0 16384 3072 8 0 32 0 0 0 0 0 0 0\nblk.7.attn_kv_a_norm.weight 0 2 1038707840 2048 1038707840 2048 512 0 0 1 0 0 0 0 0 0 0\n";
        let idx = parse_dense_index(text).unwrap();
        assert_eq!(idx.len(), 2);
        let q = &idx["blk.3.attn_output.weight"];
        assert_eq!((q.kind, q.type_id, q.ne0, q.ne1), (0, 8, 16384, 3072));
        let f = &idx["blk.7.attn_kv_a_norm.weight"];
        assert_eq!(
            (f.kind, f.pool_offset, f.bytes, f.ne0, f.ne1),
            (2, 1038707840, 2048, 512, 0)
        );
    }

    #[test]
    fn experts_layout_parses() {
        let text = b"# experts v6: layer gu_type d_type offset blob_bytes\n1 40 40 0 3981328\n2 40 40 2038439936 3981328\n";
        let l = parse_experts_layout(text).unwrap();
        assert_eq!(l.len(), 2);
        assert_eq!(
            (l[1].layer, l[1].offset, l[1].blob_bytes),
            (2, 2038439936, 3981328)
        );
    }

    #[test]
    fn rejects_non_pack_files() {
        let dir = std::env::temp_dir().join("basalt_test");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("bad.basalt");
        std::fs::write(
            &p,
            b"BASALTMF\x02\0\0\0\x01\0\0\0\xff\xff\xff\xff\xff\xff\xff\xff",
        )
        .unwrap();
        assert!(BasaltFile::open(&p).is_err());
        std::fs::write(&p, b"GGUFxxxx").unwrap();
        assert!(BasaltFile::open(&p).is_err());
    }

    /// The published pack, when it is on this machine.
    fn real_pack() -> Option<Pack> {
        for p in [
            "/home/suzuri/projects/llm-launcher/module/basalt/models/Hy4-flash-NVFP4.basalt",
            "models/Hy4-flash-NVFP4.basalt",
        ] {
            if Path::new(p).exists() {
                return Pack::open(p).ok();
            }
        }
        None
    }

    #[test]
    fn real_pack_opens() {
        let Some(p) = real_pack() else {
            eprintln!("skipping: no Hy4-flash pack on this machine");
            return;
        };
        assert_eq!(p.name(), "Hy4-flash NVFP4");
        assert_eq!(p.experts_layout.len(), 41);
        assert_eq!(p.tensors.len(), 1257);
        let e = p.engram.as_ref().unwrap();
        assert_eq!((e.rows, e.row_values, e.row_bytes), (660_006_416, 96, 96));
        // small sections verify against their SHA-256
        for s in [
            "meta",
            "dense.index",
            "experts.layout",
            "tokenizer/vocab.json",
        ] {
            assert!(p.file.verify_section(s).unwrap(), "{s}");
        }
        // a served Q8_0 tensor and a pooled F32 one resolve to the right bytes
        let w = p.tensor("blk.3.attn_output.weight").unwrap();
        // [out = n_embd, in = heads * v_dim] in ggml order {16384, 3072}
        assert_eq!(
            (w.dtype, w.shape.clone()),
            (QuantType::Q8_0, vec![3072, 16384])
        );
        assert_eq!(w.data.len(), 16384 * 3072 / 32 * 34);
        let f = p.tensor("blk.8.hc_attn_fn.weight").unwrap();
        assert_eq!((f.dtype, f.shape.clone()), (QuantType::F32, vec![8, 12288]));
        let n = p.tensor("blk.7.attn_kv_a_norm.weight").unwrap();
        assert_eq!((n.dtype, n.shape.clone()), (QuantType::F32, vec![512]));
        let head = p.tensor("output.weight").unwrap();
        // the head is [out = vocab, in = n_embd]
        assert_eq!(
            (head.dtype, head.shape.clone()),
            (QuantType::Bf16, vec![120832, 3072])
        );
        // expert blobs: NVFP4 body plus the FP32 tail
        let (blob, scales) = p.expert_blob(1, 5).unwrap();
        assert_eq!(blob.len(), 3 * 1536 * 1536 / 64 * 36);
        assert!(scales.iter().all(|s| s.is_finite()));
        // Engram rows are 96 E4M3 values
        let rows = p.engram_rows(&[0, 659_999_999]).unwrap();
        assert_eq!(rows.len(), 192);
        // every tensor resolves inside its section
        for name in p.tensors.keys() {
            p.tensor(name).unwrap();
        }
        let table = p.tensor("per_layer_token_embd.weight").unwrap();
        assert_eq!(
            (table.dtype, table.shape.clone()),
            (QuantType::E4M3, vec![660_006_416, 96])
        );
        let cfg = p.config().unwrap();
        assert_eq!(cfg.model.architecture, "hy4flash");
        assert_eq!(cfg.model.num_layers, 42);
    }
}
