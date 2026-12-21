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
use std::sync::Arc;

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
/// Supported `.basalt` container format versions (v2 single-file and v3 multi-part-capable).
pub const VERSION: u32 = 2;
pub const MAX_VERSION: u32 = 3;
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
    version: u32,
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
        if !(VERSION..=MAX_VERSION).contains(&version) {
            return Err(EngineError::Format(format!(
                "{}: .basalt version {version}, this reader reads versions {VERSION}..={MAX_VERSION}",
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
            version,
            file_bytes,
            sections,
            map,
        })
    }

    pub fn version(&self) -> u32 {
        self.version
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
/// Note: type 43 is `E4M3` in `hy4flash` packs and `MXFP8` in `deepseek41` Engram tables;
/// use [`ggml_type_to_quant_for_tensor`] when architecture/tensor context is known.
pub fn ggml_type_to_quant(id: u32) -> Option<QuantType> {
    Some(match id {
        0 => QuantType::F32,
        1 => QuantType::Fp16,
        2 => QuantType::Q4_0,
        3 => QuantType::Q4_1,
        8 => QuantType::Q8_0,
        10 => QuantType::Q2K,
        11 => QuantType::Q3K,
        12 => QuantType::Q4K,
        13 => QuantType::Q5K,
        14 => QuantType::Q6K,
        16 => QuantType::Iq2Xxs,
        17 => QuantType::Iq2Xs,
        18 => QuantType::Iq3Xxs,
        19 => QuantType::Iq1S,
        20 => QuantType::Iq4Nl,
        21 => QuantType::Iq3S,
        22 => QuantType::Iq2S,
        29 => QuantType::Iq1M,
        30 => QuantType::Bf16,
        39 => QuantType::Mxfp4,
        40 => QuantType::Nvfp4,
        43 => QuantType::E4M3,
        192..=212 => QuantType::StqPair1((24 + 2 * (id - 192)) as u8),
        _ => return None,
    })
}

/// Architecture- and tensor-aware type mapping (`deepseek41` Engram type 43 = `MXFP8`).
pub fn ggml_type_to_quant_for_tensor(id: u32, arch: &str, name: &str) -> Option<QuantType> {
    if arch == "deepseek41" && id == 43 && name == "per_layer_token_embd.weight" {
        return Some(QuantType::Mxfp8);
    }
    ggml_type_to_quant(id)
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

/// Per-expert layout entry in `experts.layout` v8 (variable per-expert rates/sizes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertEntry {
    pub gu_type: u32,
    pub up_type: u32,
    pub d_type: u32,
    /// Relative offset inside the layer's byte range in the `experts` section.
    pub rel_offset: u64,
    pub blob_bytes: u64,
}

/// One layer entry of `experts.layout` (v5 / v6 / v7 / v8).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertLayer {
    pub layer: usize,
    /// Gate, up, and down ggml/STQ type ids (for uniform layers, or max/default in v8).
    pub gu_type: u32,
    pub up_type: u32,
    pub d_type: u32,
    /// Inside the `experts` section.
    pub offset: u64,
    /// Uniform blob size (v5/v6/v7) or widest expert blob size in the layer (v8).
    pub blob_bytes: u64,
    /// Non-empty for v8 layers carrying per-expert variable rates/sizes.
    pub per_expert: Vec<ExpertEntry>,
}

impl ExpertLayer {
    /// Resolve `(rel_offset_from_layer_start, blob_bytes, gu_type, up_type, d_type)` for expert `e`.
    pub fn expert_spec(&self, e: usize) -> (u64, u64, u32, u32, u32) {
        if let Some(ent) = self.per_expert.get(e) {
            (
                ent.rel_offset,
                ent.blob_bytes,
                ent.gu_type,
                ent.up_type,
                ent.d_type,
            )
        } else {
            (
                (e as u64) * self.blob_bytes,
                self.blob_bytes,
                self.gu_type,
                self.up_type,
                self.d_type,
            )
        }
    }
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

/// I/O mode for host-resident Engram / PLE tables (`--ple-io auto|mmap|direct`, `S-4`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PleIoMode {
    /// Automatically choose `Direct` when `engram + experts` would exceed host RAM headroom, else `Mmap`.
    Auto,
    /// Zero-copy `mmap` pages backed by the OS page cache.
    #[default]
    Mmap,
    /// Positioned `pread` reads (`FileExt::read_exact_at`) bypassing `mmap` page-fault
    /// cache pollution so large Engram / PLE tables do not evict anonymous Tier-2 expert RAM.
    Direct,
}

impl PleIoMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "mmap" => Ok(Self::Mmap),
            "auto" => Ok(Self::Auto),
            "direct" | "pread" => Ok(Self::Direct),
            other => Err(EngineError::InvalidArgument(format!(
                "invalid --ple-io mode {other:?}; expected \"auto\", \"mmap\", or \"direct\""
            ))),
        }
    }
}

/// A pack: the container plus everything the loaders need from `meta`.
pub struct Pack {
    pub file: BasaltFile,
    /// Architecture string from `meta.arch` (or `meta.gguf_kv["general.architecture"]`:
    /// `"hy4flash"`, `"deepseek41"`, or `"qwen4exp"`).
    pub arch: String,
    /// Optional expert count declared in `experts.layout` header (`(n_expert N)`).
    pub n_expert_hint: Option<usize>,
    /// The experts section copied into anonymous host memory (see
    /// [`Pack::stage_experts_in_ram`]), when staged.
    pub experts_ram: Option<Bytes>,
    /// Per-layer, per-expert byte offsets into [`Self::experts_ram`] when staged
    /// (`staged_expert_offsets[layer_idx][expert]`). Supports both uniform and
    /// variable-width `# experts v8` packs without padding to `max_blob_bytes`.
    pub staged_expert_offsets: Vec<Vec<usize>>,
    /// The Engram / PLE table copied into anonymous host memory: its rows are read
    /// at random, which through the file mapping is a disk read per page.
    pub engram_ram: Option<Bytes>,
    /// Offset of `engram_ram[0]` relative to the section holding `per_layer_token_embd.weight`
    /// (`0` when backed by a dedicated `"engram"` section; `t.offset` when staged from `"gguf"`).
    pub engram_ram_offset: u64,
    /// Active Engram / PLE read mode (`Mmap` or `Direct`).
    pub ple_io: PleIoMode,
    /// Open read-only handle used for `pread` reads when `ple_io == PleIoMode::Direct`.
    direct_file: Option<Arc<File>>,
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
        let arch = meta
            .get("arch")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                meta.get("gguf_kv")
                    .and_then(|kv| kv.get("general.architecture"))
                    .and_then(Value::as_str)
            })
            .unwrap_or("");
        if arch != "hy4flash" && arch != "deepseek41" && arch != "qwen4exp" {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "{}: arch {arch:?}; supported .basalt architectures are hy4flash, deepseek41, and qwen4exp",
                file.path().display()
            )));
        }
        let multi_part = file.version() >= 3
            && (meta
                .get("parts")
                .and_then(Value::as_array)
                .is_some_and(|a| a.len() > 1)
                || meta
                    .get("shards")
                    .and_then(Value::as_array)
                    .is_some_and(|a| a.len() > 1)
                || meta
                    .get("num_parts")
                    .and_then(Value::as_u64)
                    .is_some_and(|n| n > 1)
                || meta
                    .get("num_shards")
                    .and_then(Value::as_u64)
                    .is_some_and(|n| n > 1));
        if multi_part {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "{}: multi-part .basalt v3 external shards are not supported yet",
                file.path().display()
            )));
        }
        let mut tensors = HashMap::new();
        if let Some(map) = meta.get("tensors").and_then(Value::as_object) {
            for (name, t) in map {
                if file.version() >= 3
                    && (t.get("part").and_then(Value::as_u64).is_some_and(|p| p > 0)
                        || t.get("shard").is_some_and(|v| {
                            v.as_u64().is_some_and(|s| s > 0)
                                || v.as_str().is_some_and(|s| !s.is_empty())
                        }))
                {
                    return Err(EngineError::UnsupportedArchitecture(format!(
                        "{}: tensor {name} references an external .basalt v3 shard (unsupported)",
                        file.path().display()
                    )));
                }
                let shape_arr = t.get("shape").and_then(Value::as_array).ok_or_else(|| {
                    EngineError::Format(format!("meta.tensors[{name}]: no shape"))
                })?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                for dim in shape_arr {
                    let v = dim.as_u64().ok_or_else(|| {
                        EngineError::Format(format!(
                            "meta.tensors[{name}]: invalid shape element {dim}"
                        ))
                    })?;
                    shape.push(v);
                }
                let opt_u64 = |key: &str| -> Result<u64> {
                    match t.get(key) {
                        None => Ok(0),
                        Some(v) => v.as_u64().ok_or_else(|| {
                            EngineError::Format(format!("meta.tensors[{name}]: invalid {key} {v}"))
                        }),
                    }
                };
                let type_id = u32::try_from(opt_u64("type_id")?).map_err(|_| {
                    EngineError::Format(format!("meta.tensors[{name}]: type_id out of range"))
                })?;
                let offset = opt_u64("offset")?;
                let bytes = opt_u64("bytes")?;
                tensors.insert(
                    name.clone(),
                    TensorRef {
                        name: name.clone(),
                        type_id,
                        shape,
                        offset,
                        bytes,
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
        let (experts_layout, n_expert_hint) = if file.section("experts.layout").is_some() {
            parse_experts_layout_full(file.section_bytes("experts.layout")?)?
        } else {
            (Vec::new(), None)
        };
        let engram = match meta.get("engram").filter(|v| !v.is_null()) {
            None => None,
            Some(e) => {
                let section = e.get("section").and_then(Value::as_str).ok_or_else(|| {
                    EngineError::Format("meta.engram: missing or invalid section".into())
                })?;
                let s = file.section(section).ok_or_else(|| {
                    EngineError::Format(format!("meta.engram: missing section {section}"))
                })?;
                let rows = e.get("rows").and_then(Value::as_u64).ok_or_else(|| {
                    EngineError::Format("meta.engram: missing or invalid rows".into())
                })?;
                let row_values_u64 =
                    e.get("row_values").and_then(Value::as_u64).ok_or_else(|| {
                        EngineError::Format("meta.engram: missing or invalid row_values".into())
                    })?;
                let row_bytes_u64 =
                    e.get("row_bytes").and_then(Value::as_u64).ok_or_else(|| {
                        EngineError::Format("meta.engram: missing or invalid row_bytes".into())
                    })?;
                let row_values = usize::try_from(row_values_u64).map_err(|_| {
                    EngineError::Format(format!(
                        "meta.engram: row_values {row_values_u64} out of range"
                    ))
                })?;
                let row_bytes = usize::try_from(row_bytes_u64).map_err(|_| {
                    EngineError::Format(format!(
                        "meta.engram: row_bytes {row_bytes_u64} out of range"
                    ))
                })?;
                let need_bytes = rows.checked_mul(row_bytes_u64).ok_or_else(|| {
                    EngineError::Format("meta.engram: rows * row_bytes overflow".into())
                })?;
                if need_bytes > s.bytes {
                    return Err(EngineError::Format(format!(
                        "meta.engram: {rows} * {row_bytes_u64} = {need_bytes} bytes exceeds section {section} ({})",
                        s.bytes
                    )));
                }
                Some(EngramMeta {
                    section: section.to_string(),
                    offset: s.offset,
                    rows,
                    row_values,
                    row_bytes,
                })
            }
        };
        let ple_io = match std::env::var("LK_PLE_IO") {
            Ok(v) if !v.trim().is_empty() => PleIoMode::parse(&v)?,
            _ => PleIoMode::Mmap,
        };
        let direct_file = if ple_io == PleIoMode::Direct {
            Some(Arc::new(File::open(file.path())?))
        } else {
            None
        };
        Ok(Self {
            file,
            arch: arch.to_string(),
            n_expert_hint,
            experts_ram: None,
            staged_expert_offsets: Vec::new(),
            engram_ram: None,
            engram_ram_offset: 0,
            ple_io,
            direct_file,
            meta,
            tensors,
            dense_index,
            experts_layout,
            engram,
        })
    }

    /// Set the Engram / PLE I/O mode (`Mmap` vs `Direct` `pread`).
    pub fn set_ple_io(&mut self, mode: PleIoMode) -> Result<()> {
        if mode == PleIoMode::Direct && self.direct_file.is_none() {
            self.direct_file = Some(Arc::new(File::open(self.file.path())?));
        } else if mode != PleIoMode::Direct {
            self.advise_engram_random();
        }
        self.ple_io = mode;
        Ok(())
    }

    pub fn ple_io(&self) -> PleIoMode {
        self.ple_io
    }

    /// Return `(file, abs_file_offset)` for direct `pread` access to the pack's
    /// Engram / PLE table when `ple_io == PleIoMode::Direct` and not staged in RAM.
    pub fn engram_direct_reader(&self) -> Option<(Arc<File>, u64)> {
        if self.ple_io != PleIoMode::Direct || self.engram_ram.is_some() {
            return None;
        }
        let file = self.direct_file.as_ref()?;
        if let Some(e) = &self.engram {
            return Some((Arc::clone(file), e.offset));
        }
        if let Some(t) = self.tensors.get("per_layer_token_embd.weight") {
            let sec_name = t.section.as_deref().unwrap_or("gguf");
            if let Some(sec) = self.file.section(sec_name) {
                return Some((Arc::clone(file), sec.offset + t.offset));
            }
        }
        None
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

    /// Construct a [`WeightData`] directly from a non-served (`kind != 0`) `dense.index` row.
    pub fn dense_row_tensor(&self, row: &DenseIndexRow) -> Result<WeightData> {
        let dtype = match row.kind {
            2 => QuantType::F32,
            3 | 5 => QuantType::Fp16,
            4 => QuantType::Bf16,
            other => {
                return Err(EngineError::Format(format!(
                    "dense.index {}: unsupported pool kind {other}",
                    row.name
                )));
            }
        };
        let shape = if row.ne1 > 0 {
            vec![row.ne1 as usize, row.ne0 as usize]
        } else {
            vec![row.ne0 as usize]
        };
        let sec = self
            .file
            .section("dense")
            .ok_or_else(|| EngineError::Format(format!("tensor {}: no section dense", row.name)))?;
        let end = row
            .pool_offset
            .checked_add(row.bytes)
            .ok_or_else(|| EngineError::Format(format!("tensor {}: offset overflow", row.name)))?;
        if end > sec.bytes {
            return Err(EngineError::Format(format!(
                "tensor {}: [{}, +{}) leaves section dense ({})",
                row.name, row.pool_offset, row.bytes, sec.bytes
            )));
        }
        let data = self
            .file
            .section_slice("dense")?
            .slice(row.pool_offset as usize..end as usize);
        WeightData::new(shape, dtype, data)
    }

    /// Unflattened row-major shape declared in `meta.tensors` or `dense.index`.
    pub fn raw_tensor_shape(&self, name: &str) -> Result<Vec<usize>> {
        if let Some(t) = self.tensors.get(name) {
            return Ok(t.row_major_shape());
        }
        if let Some(row) = self.dense_index.get(name) {
            return Ok(if row.ne1 > 0 {
                vec![row.ne1 as usize, row.ne0 as usize]
            } else {
                vec![row.ne0 as usize]
            });
        }
        Err(EngineError::MissingWeight(name.to_string()))
    }

    /// Resolve whether tensor `name` is served from `dense.index` (`kind != 0`),
    /// an explicit `TensorRef::section`, or `"gguf"`.
    fn resolve_dense_row(&self, name: &str) -> Option<&DenseIndexRow> {
        let row = self.dense_index.get(name)?;
        if row.kind == 0 {
            return None;
        }
        if self
            .tensors
            .get(name)
            .and_then(|t| t.section.as_deref())
            .is_some()
        {
            return None;
        }
        Some(row)
    }

    /// The zero-copy bytes of tensor `name` wherever the index puts it.
    pub fn tensor_bytes(&self, name: &str) -> Result<Bytes> {
        if let Some(row) = self.resolve_dense_row(name) {
            let sec = self
                .file
                .section("dense")
                .ok_or_else(|| EngineError::Format(format!("tensor {name}: no section dense")))?;
            let end = row
                .pool_offset
                .checked_add(row.bytes)
                .ok_or_else(|| EngineError::Format(format!("tensor {name}: offset overflow")))?;
            if end > sec.bytes {
                return Err(EngineError::Format(format!(
                    "tensor {name}: [{}, +{}) leaves section dense ({})",
                    row.pool_offset, row.bytes, sec.bytes
                )));
            }
            let start_us = usize::try_from(row.pool_offset)
                .map_err(|_| EngineError::Format(format!("tensor {name}: offset overflow")))?;
            let end_us = usize::try_from(end)
                .map_err(|_| EngineError::Format(format!("tensor {name}: end overflow")))?;
            return self
                .file
                .section_slice("dense")
                .map(|s| s.slice(start_us..end_us));
        }
        let Some(t) = self.tensors.get(name) else {
            return Err(EngineError::MissingWeight(name.to_string()));
        };
        if let Some(ram) = self.engram_ram.clone() {
            if name == "per_layer_token_embd.weight" {
                let rel_u64 = t
                    .offset
                    .checked_sub(self.engram_ram_offset)
                    .ok_or_else(|| {
                        EngineError::Format(format!(
                            "tensor {name}: offset {} < engram_ram_offset {}",
                            t.offset, self.engram_ram_offset
                        ))
                    })?;
                let rel = usize::try_from(rel_u64)
                    .map_err(|_| EngineError::Format(format!("tensor {name}: offset overflow")))?;
                let len = usize::try_from(t.bytes)
                    .map_err(|_| EngineError::Format(format!("tensor {name}: length overflow")))?;
                let end = rel
                    .checked_add(len)
                    .ok_or_else(|| EngineError::Format(format!("tensor {name}: end overflow")))?;
                if end > ram.len() {
                    return Err(EngineError::Format(format!(
                        "tensor {name}: staged [{rel}, +{}) leaves engram_ram ({})",
                        t.bytes,
                        ram.len()
                    )));
                }
                return Ok(ram.slice(rel..end));
            }
        }
        let section = t.section.as_deref().unwrap_or("gguf");
        let sec = self
            .file
            .section(section)
            .ok_or_else(|| EngineError::Format(format!("tensor {name}: no section {section}")))?;
        let end = t
            .offset
            .checked_add(t.bytes)
            .ok_or_else(|| EngineError::Format(format!("tensor {name}: offset overflow")))?;
        if end > sec.bytes {
            return Err(EngineError::Format(format!(
                "tensor {name}: [{}, +{}) leaves section {section} ({})",
                t.offset, t.bytes, sec.bytes
            )));
        }
        let start_us = usize::try_from(t.offset)
            .map_err(|_| EngineError::Format(format!("tensor {name}: offset overflow")))?;
        let end_us = usize::try_from(end)
            .map_err(|_| EngineError::Format(format!("tensor {name}: end overflow")))?;
        self.file
            .section_slice(section)
            .map(|s| s.slice(start_us..end_us))
    }

    /// The tensor as a [`WeightData`] in the engine's layout: shape is
    /// `[rows, cols]` with the innermost GGUF dimension as `cols` (for
    /// 3-D tensors, `cols` is the product of the remaining dimensions,
    /// matching the dense index row).
    pub fn tensor(&self, name: &str) -> Result<WeightData> {
        if let Some(row) = self.resolve_dense_row(name) {
            return self.dense_row_tensor(row);
        }
        let Some(t) = self.tensors.get(name) else {
            return Err(EngineError::MissingWeight(name.to_string()));
        };
        let dtype =
            ggml_type_to_quant_for_tensor(t.type_id, &self.arch, name).ok_or_else(|| {
                EngineError::UnsupportedArchitecture(format!(
                    "{name}: ggml type {} is not supported",
                    t.type_id
                ))
            })?;
        // a 2-D weight is [rows = outer dimension, cols = innermost (ne0)]
        let shape = if t.shape.len() >= 2 {
            let rm = t.row_major_shape();
            vec![rm[0], rm[1..].iter().product::<usize>()]
        } else if let Some(row) = self.dense_index.get(name) {
            if row.ne1 > 0 {
                vec![row.ne1 as usize, row.ne0 as usize]
            } else {
                vec![row.ne0 as usize]
            }
        } else {
            t.row_major_shape()
        };
        WeightData::new(shape, dtype, self.tensor_bytes(name)?)
    }

    /// The layer's expert table.
    pub fn expert_layer(&self, layer: usize) -> Option<&ExpertLayer> {
        self.experts_layout.iter().find(|e| e.layer == layer)
    }

    /// Maximum expert blob byte size across all layers (needed to size VRAM/RAM
    /// tier slots safely for v8 variable-width STQ-Trellis packs).
    pub fn max_expert_blob_bytes(&self) -> usize {
        self.experts_layout
            .iter()
            .map(|l| {
                if l.per_expert.is_empty() {
                    l.blob_bytes
                        .saturating_sub(if l.gu_type == 40 { 16 } else { 0 })
                        as usize
                } else {
                    l.per_expert
                        .iter()
                        .map(|e| {
                            e.blob_bytes
                                .saturating_sub(if e.gu_type == 40 { 16 } else { 0 })
                        })
                        .max()
                        .unwrap_or(0) as usize
                }
            })
            .max()
            .unwrap_or(0)
    }

    /// Minimum expert blob byte size across all layers (used to detect variable-width
    /// v8 STQ-Trellis packs that benefit from 256B-aligned tight VRAM packing).
    pub fn min_expert_blob_bytes(&self) -> usize {
        self.experts_layout
            .iter()
            .filter_map(|l| {
                if l.per_expert.is_empty() {
                    Some(
                        l.blob_bytes
                            .saturating_sub(if l.gu_type == 40 { 16 } else { 0 })
                            as usize,
                    )
                } else {
                    l.per_expert
                        .iter()
                        .map(|e| {
                            e.blob_bytes
                                .saturating_sub(if e.gu_type == 40 { 16 } else { 0 })
                                as usize
                        })
                        .min()
                }
            })
            .min()
            .unwrap_or(0)
    }

    /// Expert `e` of `layer`: the blob `[gate | up | down | optional STQ tail]` and
    /// the FP32 scales `{s_gate, s_up, s_down, 0}` (ones when the type has no NVFP4 tail).
    pub fn expert_blob(&self, layer: usize, expert: usize) -> Result<(Bytes, [f32; 4])> {
        let l = self
            .expert_layer(layer)
            .ok_or_else(|| EngineError::MissingWeight(format!("experts of layer {layer}")))?;
        let sec = self
            .file
            .section("experts")
            .ok_or_else(|| EngineError::Format("no experts section".to_string()))?;
        if !l.per_expert.is_empty() && expert >= l.per_expert.len() {
            return Err(EngineError::MissingWeight(format!(
                "layer {layer} expert {expert} out of range ({})",
                l.per_expert.len()
            )));
        }
        let (rel_in_layer, blob_bytes, gu_type, _, _) = l.expert_spec(expert);
        let has_tail = gu_type == 40;
        let body = blob_bytes
            .checked_sub(if has_tail { 16 } else { 0 })
            .ok_or_else(|| {
                EngineError::Format(format!(
                    "layer {layer} expert {expert}: NVFP4 blob_bytes {blob_bytes} < 16"
                ))
            })?;
        let blob_us = usize::try_from(blob_bytes).map_err(|_| {
            EngineError::Format(format!("layer {layer} expert {expert}: blob overflow"))
        })?;
        let body_us = usize::try_from(body).map_err(|_| {
            EngineError::Format(format!("layer {layer} expert {expert}: body overflow"))
        })?;
        let (all, rel) = if let Some(ram) = self.experts_ram.as_ref() {
            let li = self
                .experts_layout
                .iter()
                .position(|x| x.layer == layer)
                .ok_or_else(|| EngineError::MissingWeight(format!("experts of layer {layer}")))?;
            let off = self
                .staged_expert_offsets
                .get(li)
                .and_then(|v| v.get(expert))
                .copied()
                .ok_or_else(|| {
                    EngineError::Format(format!(
                        "layer {layer} expert {expert}: missing staged_expert_offsets entry"
                    ))
                })?;
            let end = off.checked_add(blob_us).ok_or_else(|| {
                EngineError::Format(format!(
                    "layer {layer} expert {expert}: staged offset overflow"
                ))
            })?;
            if end > ram.len() {
                return Err(EngineError::Format(format!(
                    "layer {layer} expert {expert}: staged [{off}, +{blob_bytes}) leaves staged RAM ({})",
                    ram.len()
                )));
            }
            (ram.clone(), off)
        } else {
            let rel_u64 = l.offset.checked_add(rel_in_layer).ok_or_else(|| {
                EngineError::Format(format!("layer {layer} expert {expert}: offset overflow"))
            })?;
            let end_u64 = rel_u64.checked_add(blob_bytes).ok_or_else(|| {
                EngineError::Format(format!("layer {layer} expert {expert}: end overflow"))
            })?;
            if end_u64 > sec.bytes {
                return Err(EngineError::Format(format!(
                    "layer {layer} expert {expert}: [{rel_u64}, +{blob_bytes}) leaves experts section ({})",
                    sec.bytes
                )));
            }
            let rel = usize::try_from(rel_u64).map_err(|_| {
                EngineError::Format(format!("layer {layer} expert {expert}: offset overflow"))
            })?;
            (self.file.section_slice("experts")?, rel)
        };
        let blob = all.slice(rel..rel + body_us);
        let mut scales = [1.0f32; 4];
        if has_tail {
            let tail = &all[rel + body_us..rel + body_us + 16];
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
        let out_bytes = rows
            .len()
            .checked_mul(e.row_bytes)
            .ok_or_else(|| EngineError::Format("engram_rows: output buffer overflow".into()))?;
        let mut out = vec![0u8; out_bytes];
        #[cfg(unix)]
        if self.engram_ram.is_none() && self.ple_io == PleIoMode::Direct {
            if let Some(ref f) = self.direct_file {
                use std::os::unix::fs::FileExt as _;
                for (i, &r) in rows.iter().enumerate() {
                    if r as u64 >= e.rows {
                        return Err(EngineError::InvalidArgument(format!(
                            "engram row {r} outside the table ({} rows)",
                            e.rows
                        )));
                    }
                    let file_off = e
                        .offset
                        .checked_add(r as u64 * e.row_bytes as u64)
                        .ok_or_else(|| {
                            EngineError::Format("engram_rows: offset overflow".into())
                        })?;
                    f.read_exact_at(&mut out[i * e.row_bytes..(i + 1) * e.row_bytes], file_off)?;
                }
                return Ok(out);
            }
        }
        let bytes: &[u8] = if let Some(ram) = self.engram_ram.as_ref() {
            ram.as_ref()
        } else {
            self.file.section_bytes(&e.section)?
        };
        for (i, &r) in rows.iter().enumerate() {
            if r as u64 >= e.rows {
                return Err(EngineError::InvalidArgument(format!(
                    "engram row {r} outside the table ({} rows)",
                    e.rows
                )));
            }
            let at = usize::try_from(r as u64 * e.row_bytes as u64)
                .map_err(|_| EngineError::Format("engram_rows: offset overflow".into()))?;
            let src_end = at
                .checked_add(e.row_bytes)
                .ok_or_else(|| EngineError::Format("engram_rows: offset overflow".into()))?;
            if src_end > bytes.len() {
                return Err(EngineError::Format(format!(
                    "engram row {r}: [{at}, +{}) leaves section ({})",
                    e.row_bytes,
                    bytes.len()
                )));
            }
            out[i * e.row_bytes..(i + 1) * e.row_bytes].copy_from_slice(&bytes[at..src_end]);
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

/// Parse `experts.layout` (v5 / v6 / v7 / v8).
pub fn parse_experts_layout(text: &[u8]) -> Result<Vec<ExpertLayer>> {
    Ok(parse_experts_layout_full(text)?.0)
}

/// Parse `experts.layout` (v5 / v6 / v7 / v8), returning `(layers, n_expert_hint)`.
/// Fails closed if the layout version exceeds `8`.
pub fn parse_experts_layout_full(text: &[u8]) -> Result<(Vec<ExpertLayer>, Option<usize>)> {
    let text = std::str::from_utf8(text)
        .map_err(|_| EngineError::Format("experts.layout is not UTF-8".into()))?;
    let mut version: u32 = 0;
    let mut n_expert_hint: Option<usize> = None;
    let mut out: Vec<ExpertLayer> = Vec::new();
    let mut elines: Vec<(usize, usize, u32, u32, u32, u64)> = Vec::new();

    for (n, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            if let Some(rest) = line.strip_prefix("# experts v") {
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                version = digits.parse::<u32>().map_err(|_| {
                    EngineError::Format(format!("experts.layout: bad header {line:?}"))
                })?;
                if version > 8 {
                    return Err(EngineError::UnsupportedArchitecture(format!(
                        "experts.layout version v{version} is unsupported (max v8)"
                    )));
                }
            }
            if let Some(pos) = line.find("(n_expert ") {
                let rest = &line[pos + 10..];
                let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
                if let Ok(ne) = digits.parse::<usize>() {
                    n_expert_hint = Some(ne);
                }
            }
            continue;
        }
        if version == 0 {
            return Err(EngineError::Format(
                "experts.layout: missing \"# experts vN\" header".into(),
            ));
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        // v8 per-expert line: `e <layer> <expert> <gu_type> <d_type> <up_type> <blob_bytes>`
        if version >= 8 && f.first().copied() == Some("e") {
            if f.len() < 7 {
                return Err(EngineError::Format(format!(
                    "experts.layout v8 line {n}: malformed per-expert entry {line:?}"
                )));
            }
            let p = |i: usize| {
                f[i].parse::<u64>()
                    .map_err(|e| EngineError::Format(format!("experts.layout line {n}: {e}")))
            };
            elines.push((
                p(1)? as usize,
                p(2)? as usize,
                p(3)? as u32,
                p(4)? as u32,
                p(5)? as u32,
                p(6)?,
            ));
            continue;
        }
        let min_cols = if version >= 7 { 6 } else { 5 };
        if f.len() < min_cols {
            return Err(EngineError::Format(format!(
                "experts.layout line {n}: {line:?}"
            )));
        }
        let v = |i: usize| {
            f[i].parse::<u64>()
                .map_err(|e| EngineError::Format(format!("experts.layout line {n}: {e}")))
        };
        let gu_type = v(1)? as u32;
        let d_type = v(2)? as u32;
        let offset = v(3)?;
        let blob_bytes = v(4)?;
        let up_type = if version >= 7 { v(5)? as u32 } else { gu_type };
        out.push(ExpertLayer {
            layer: v(0)? as usize,
            gu_type,
            up_type,
            d_type,
            offset,
            blob_bytes,
            per_expert: Vec::new(),
        });
    }
    if version == 0 {
        return Err(EngineError::Format(
            "experts.layout: missing \"# experts vN\" header".into(),
        ));
    }

    // Attach v8 per-expert entries with cumulative tight offsets inside each layer
    if !elines.is_empty() {
        type RawExpertLine = (usize, u32, u32, u32, u64);
        let mut by_layer: HashMap<usize, Vec<RawExpertLine>> = HashMap::new();
        for (l, e, gu, d, up, blob) in elines {
            by_layer.entry(l).or_default().push((e, gu, d, up, blob));
        }
        for layer in &mut out {
            let Some(mut entries) = by_layer.remove(&layer.layer) else {
                continue;
            };
            entries.sort_unstable_by_key(|&(e, _, _, _, _)| e);
            let expected_ne = n_expert_hint.unwrap_or(entries.len());
            if entries.len() != expected_ne {
                return Err(EngineError::Format(format!(
                    "experts.layout v8 layer {}: got {} expert lines, expected {expected_ne}",
                    layer.layer,
                    entries.len()
                )));
            }
            let mut cur_off = 0u64;
            let mut per = Vec::with_capacity(entries.len());
            for (idx, (e, gu, d, up, blob)) in entries.into_iter().enumerate() {
                if e != idx {
                    return Err(EngineError::Format(format!(
                        "experts.layout v8 layer {}: missing or duplicate expert {idx} (saw {e})",
                        layer.layer
                    )));
                }
                if blob > layer.blob_bytes {
                    return Err(EngineError::Format(format!(
                        "experts.layout v8 layer {} expert {e}: blob {blob} > layer max {}",
                        layer.layer, layer.blob_bytes
                    )));
                }
                per.push(ExpertEntry {
                    gu_type: gu,
                    up_type: up,
                    d_type: d,
                    rel_offset: cur_off,
                    blob_bytes: blob,
                });
                cur_off = cur_off.checked_add(blob).ok_or_else(|| {
                    EngineError::Format("experts.layout v8: offset overflow".into())
                })?;
            }
            layer.per_expert = per;
        }
    }
    Ok((out, n_expert_hint))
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
    fn experts_layout_v8_and_fail_closed_v9() {
        let v8 = b"# experts v8: layer gu d off max_blob up (n_expert 3)\n\
                   0 200 200 0 9000 200\n\
                   e 0 0 192 196 194 7000\n\
                   e 0 1 200 204 202 9000\n\
                   e 0 2 196 196 196 8000\n";
        let (layers, ne) = parse_experts_layout_full(v8).unwrap();
        assert_eq!(ne, Some(3));
        assert_eq!(layers.len(), 1);
        assert_eq!(layers[0].per_expert.len(), 3);
        assert_eq!(layers[0].expert_spec(0), (0, 7000, 192, 194, 196));
        assert_eq!(layers[0].expert_spec(1), (7000, 9000, 200, 202, 204));
        assert_eq!(layers[0].expert_spec(2), (16000, 8000, 196, 196, 196));

        // Fail closed on unknown future version v9
        let v9 = b"# experts v9: future\n0 40 40 0 100 40\n";
        assert!(parse_experts_layout_full(v9).is_err());

        // Type 43 maps to MXFP8 for deepseek41 Engram and E4M3 for hy4flash
        assert_eq!(
            ggml_type_to_quant_for_tensor(43, "deepseek41", "per_layer_token_embd.weight"),
            Some(QuantType::Mxfp8)
        );
        assert_eq!(
            ggml_type_to_quant_for_tensor(43, "hy4flash", "per_layer_token_embd.weight"),
            Some(QuantType::E4M3)
        );
        assert_eq!(ggml_type_to_quant(192), Some(QuantType::StqPair1(24)));
        assert_eq!(ggml_type_to_quant(212), Some(QuantType::StqPair1(64)));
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

    #[test]
    fn ple_io_direct_matches_mmap() {
        assert_eq!(PleIoMode::parse("mmap").unwrap(), PleIoMode::Mmap);
        assert_eq!(PleIoMode::parse("direct").unwrap(), PleIoMode::Direct);
        assert!(PleIoMode::parse("unknown_mode").is_err());

        // Construct a minimal synthetic .basalt v2 pack with meta + engram sections.
        let dir = std::env::temp_dir().join("basalt_ple_direct_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("engram_direct.basalt");
        let meta_json = br#"{"arch":"hy4flash","engram":{"section":"engram","rows":8,"row_values":16,"row_bytes":16},"tensors":{}}"#;
        let mut engram_data = vec![0u8; 8 * 16];
        for (i, b) in engram_data.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xff) as u8;
        }
        let sec0_off = SECTION_ALIGN;
        let sec1_off = SECTION_ALIGN * 2;
        let total_size = sec1_off + SECTION_ALIGN;
        let mut buf = vec![0u8; total_size as usize];
        buf[0..8].copy_from_slice(MAGIC);
        buf[8..12].copy_from_slice(&VERSION.to_le_bytes());
        buf[12..16].copy_from_slice(&2u32.to_le_bytes());
        buf[16..24].copy_from_slice(&total_size.to_le_bytes());
        let write_sec = |b: &mut [u8], idx: usize, name: &str, off: u64, len: u64| {
            let at = (FILE_HEADER_BYTES as usize) + idx * (SECTION_ENTRY_BYTES as usize);
            b[at..at + name.len()].copy_from_slice(name.as_bytes());
            b[at + 64..at + 72].copy_from_slice(&off.to_le_bytes());
            b[at + 72..at + 80].copy_from_slice(&len.to_le_bytes());
        };
        write_sec(&mut buf, 0, "meta", sec0_off, meta_json.len() as u64);
        write_sec(&mut buf, 1, "engram", sec1_off, engram_data.len() as u64);
        buf[sec0_off as usize..sec0_off as usize + meta_json.len()].copy_from_slice(meta_json);
        buf[sec1_off as usize..sec1_off as usize + engram_data.len()].copy_from_slice(&engram_data);
        std::fs::write(&path, &buf).unwrap();

        let mut pack = Pack::open(&path).unwrap();
        pack.set_ple_io(PleIoMode::Mmap).unwrap();
        let ids = [0u32, 7, 3, 5, 1];
        let mmap_rows = pack.engram_rows(&ids).unwrap();
        pack.set_ple_io(PleIoMode::Direct).unwrap();
        assert!(pack.engram_direct_reader().is_some());
        let direct_rows = pack.engram_rows(&ids).unwrap();
        assert_eq!(mmap_rows, direct_rows);
        assert!(pack.engram_rows(&[8]).is_err());
        let _ = std::fs::remove_file(&path);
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
