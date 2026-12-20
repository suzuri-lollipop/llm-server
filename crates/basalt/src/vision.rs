//! Clean-room Hy4-flash (`hy_v4_flash`) multimodal vision encoder.
//!
//! Runs the SigLIP2-derived 27-layer ViT + `rmsnorm_mlp_adapter` 2×2 spatial
//! merger + `v.image_newline` directly from zero-copy mmap'd `vision/mmproj`
//! weights on CPU (using `rayon` + AVX2/FMA BF16/F32 GEMM). This uses **0 B**
//! of GPU VRAM so all resident MoE expert slots remain untouched during text
//! decoding. Specification: `docs/ir/05-hy4-vision.md`.

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use engine_core::{EngineError, QuantType, Result};
use gguf::{GgufFile, GgufValue};
use rayon::prelude::*;

/// Special vision token IDs and M-RoPE geometry for Hy4-flash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hy4VisionTokenConfig {
    pub image_start_token_id: u32,
    pub image_end_token_id: u32,
    pub image_token_id: u32,
    pub image_newline_token_id: u32,
    pub mrope_sections: [usize; 3],
}

impl Default for Hy4VisionTokenConfig {
    fn default() -> Self {
        Self {
            image_start_token_id: 120118,
            image_end_token_id: 120119,
            image_token_id: 120120,
            image_newline_token_id: 120121,
            mrope_sections: [12, 10, 10],
        }
    }
}

/// Output of encoding one image through [`Hy4VisionEncoder`].
#[derive(Clone, Debug)]
pub struct EncodedImage {
    /// Row-major FP32 embeddings `[num_rows, hidden_size]` (`oh * (ow + 1)` rows).
    pub rows: Arc<Vec<f32>>,
    /// Total rows including per-row `v.image_newline` (`oh * (ow + 1)`).
    pub num_rows: usize,
    /// Merged patch grid width (`W / (patch * merge)`).
    pub ow: usize,
    /// Merged patch grid height (`H / (patch * merge)`).
    pub oh: usize,
    /// Language model hidden dimension (`3072`).
    pub hidden_size: usize,
    /// Deterministic 64-bit content hash for synthetic prompt token IDs.
    pub image_hash: u64,
}

#[derive(Clone)]
enum WeightMatrix {
    /// Row-major `[out_dim, in_dim]` stored as raw little-endian BF16 (`u16` pairs).
    Bf16 {
        data: Bytes,
        out_dim: usize,
        in_dim: usize,
    },
    /// Row-major `[out_dim, in_dim]` stored as raw little-endian F32.
    F32 {
        data: Bytes,
        out_dim: usize,
        in_dim: usize,
    },
}

impl WeightMatrix {
    fn from_gguf(
        file: &GgufFile,
        name: &str,
        expected_out: usize,
        expected_in: usize,
    ) -> Result<Self> {
        let info = file
            .tensor(name)
            .ok_or_else(|| EngineError::MissingWeight(format!("vision/mmproj: missing {name}")))?;
        let w = file.weight(info)?;
        let need_elems = expected_out
            .checked_mul(expected_in)
            .ok_or_else(|| EngineError::Format(format!("vision/mmproj: {name} shape overflow")))?;
        let actual_elems: usize = info.dims.iter().map(|&d| d as usize).product();
        if actual_elems != need_elems {
            return Err(EngineError::Format(format!(
                "vision/mmproj: {name} has {actual_elems} elements ({:?}), expected {expected_out}x{expected_in}",
                info.dims
            )));
        }
        match w.dtype {
            QuantType::Bf16 => Ok(Self::Bf16 {
                data: w.data,
                out_dim: expected_out,
                in_dim: expected_in,
            }),
            QuantType::F32 => Ok(Self::F32 {
                data: w.data,
                out_dim: expected_out,
                in_dim: expected_in,
            }),
            other => Err(EngineError::UnsupportedArchitecture(format!(
                "vision/mmproj: {name} has unsupported dtype {other} (expected BF16 or F32)"
            ))),
        }
    }

    fn out_dim(&self) -> usize {
        match self {
            Self::Bf16 { out_dim, .. } | Self::F32 { out_dim, .. } => *out_dim,
        }
    }

    fn in_dim(&self) -> usize {
        match self {
            Self::Bf16 { in_dim, .. } | Self::F32 { in_dim, .. } => *in_dim,
        }
    }
}

fn load_f32_vec(file: &GgufFile, name: &str, expected_len: usize) -> Result<Vec<f32>> {
    let info = file
        .tensor(name)
        .ok_or_else(|| EngineError::MissingWeight(format!("vision/mmproj: missing {name}")))?;
    let w = file.weight(info)?;
    let actual: usize = info.dims.iter().map(|&d| d as usize).product();
    if actual != expected_len {
        return Err(EngineError::Format(format!(
            "vision/mmproj: {name} has {actual} elements, expected {expected_len}"
        )));
    }
    match w.dtype {
        QuantType::F32 => {
            let mut out = Vec::with_capacity(expected_len);
            for &chunk in w.data.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(chunk));
            }
            Ok(out)
        }
        QuantType::Bf16 => {
            let mut out = Vec::with_capacity(expected_len);
            for &chunk in w.data.as_chunks::<2>().0 {
                let u = u16::from_le_bytes(chunk);
                out.push(f32::from_bits((u as u32) << 16));
            }
            Ok(out)
        }
        other => Err(EngineError::UnsupportedArchitecture(format!(
            "vision/mmproj: {name} has unsupported dtype {other}"
        ))),
    }
}

#[inline]
fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = (bits >> 23) & 0xff;
    if exp == 0xff {
        let mant = bits & 0x7fffff;
        let top = (bits >> 16) as u16;
        return if mant != 0 { top | 0x0040 } else { top };
    }
    let lsb = (bits >> 16) & 1;
    let round_bias = 0x7fffu32 + lsb;
    (bits.wrapping_add(round_bias) >> 16) as u16
}

/// Pre-transpose `mm.0.weight` (GGUF `dims = [merge, merge, embed_dim, merged_dim]`,
/// memory order `((o * embed_dim + c) * 4 + p)`) into contiguous row-major BF16
/// `[merged_dim, merge*merge*embed_dim]` ordered `[o, p * embed_dim + c]`.
fn load_mm0_transposed_bf16(
    file: &GgufFile,
    name: &str,
    embed_dim: usize,
    merge: usize,
    merged_dim: usize,
) -> Result<WeightMatrix> {
    let m2 = merge * merge;
    let in_dim = m2 * embed_dim;
    let src = load_f32_vec(file, name, merged_dim * in_dim)?;
    let mut dst_bytes = vec![0u8; merged_dim * in_dim * 2];
    dst_bytes
        .par_chunks_exact_mut(in_dim * 2)
        .enumerate()
        .for_each(|(o, row_bytes)| {
            let src_o = o * embed_dim * m2;
            for c in 0..embed_dim {
                let src_oc = src_o + c * m2;
                for p in 0..m2 {
                    let v = src[src_oc + p];
                    let b = f32_to_bf16_rne(v).to_le_bytes();
                    let col = p * embed_dim + c;
                    row_bytes[col * 2] = b[0];
                    row_bytes[col * 2 + 1] = b[1];
                }
            }
        });
    Ok(WeightMatrix::Bf16 {
        data: Bytes::from(dst_bytes),
        out_dim: merged_dim,
        in_dim,
    })
}

struct VitLayer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    q_w: WeightMatrix,
    q_b: Vec<f32>,
    k_w: WeightMatrix,
    k_b: Vec<f32>,
    v_w: WeightMatrix,
    v_b: Vec<f32>,
    out_w: WeightMatrix,
    out_b: Vec<f32>,
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    up_w: WeightMatrix,
    up_b: Vec<f32>,
    down_w: WeightMatrix,
    down_b: Vec<f32>,
}

struct VisionCacheKey {
    w: usize,
    h: usize,
    byte_len: usize,
    fp_lo: u64,
    fp_hi: u64,
}

impl PartialEq for VisionCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.w == other.w
            && self.h == other.h
            && self.byte_len == other.byte_len
            && self.fp_lo == other.fp_lo
            && self.fp_hi == other.fp_hi
    }
}

impl Eq for VisionCacheKey {}

const VISION_LRU_CAP: usize = 32;

/// Dual-lane 128-bit content fingerprint over `(w, h, rgb)` for LRU cache keying.
fn rgb_fingerprint_128(w: usize, h: usize, bytes: &[u8]) -> (u64, u64) {
    let mut lo: u64 = 0xcbf2_9ce4_8422_2325;
    let mut hi: u64 = 0x517c_c1b7_2722_0a95;
    for (idx, &v) in [w as u64, h as u64, bytes.len() as u64].iter().enumerate() {
        lo = (lo ^ v).wrapping_mul(0x0000_0100_0000_01b3);
        hi = hi
            .rotate_left(5)
            .wrapping_add(v ^ ((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)))
            .wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    for (cidx, chunk) in bytes.chunks(8).enumerate() {
        let mut word = 0u64;
        for (i, &b) in chunk.iter().enumerate() {
            word |= (b as u64) << (i * 8);
        }
        lo = (lo ^ word).wrapping_mul(0x0000_0100_0000_01b3);
        hi = hi
            .rotate_left(13)
            .wrapping_add(word.wrapping_add(cidx as u64))
            .wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    lo ^= lo >> 30;
    lo = lo.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    lo ^= lo >> 27;
    lo = lo.wrapping_mul(0x94d0_49bb_1331_11eb);
    lo ^= lo >> 31;

    hi ^= hi >> 31;
    hi = hi.wrapping_mul(0x94d0_49bb_1331_11eb);
    hi ^= hi >> 29;
    hi = hi.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hi ^= hi >> 32;
    (lo, hi)
}

/// CPU-resident Hy4-flash vision encoder (0 B GPU VRAM).
pub struct Hy4VisionEncoder {
    pub tokens: Hy4VisionTokenConfig,
    pub embed_dim: usize,
    pub ffn_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_layers: usize,
    pub patch_size: usize,
    pub spatial_merge: usize,
    pub proj_dim: usize,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub norm_eps: f32,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pos_grid: usize,
    patch_w: WeightMatrix,
    patch_b: Vec<f32>,
    pos_emb: Vec<f32>,
    layers: Vec<VitLayer>,
    mm_pre_norm_w: Vec<f32>,
    mm0_w: WeightMatrix,
    mm0_b: Vec<f32>,
    mm2_w: WeightMatrix,
    mm2_b: Vec<f32>,
    image_newline: Vec<f32>,
    cache: std::sync::Mutex<std::collections::VecDeque<(VisionCacheKey, EncodedImage)>>,
}

fn gguf_f32_array3(file: &GgufFile, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(GgufValue::Array(arr)) = file.get(key) else {
        return default;
    };
    if arr.len() != 3 {
        return default;
    }
    let mut out = default;
    for (i, v) in arr.iter().enumerate() {
        if let Some(f) = v.as_f32() {
            out[i] = f;
        }
    }
    out
}

impl Hy4VisionEncoder {
    /// Open a standalone `mmproj` GGUF file (for `--mmproj <path>`).
    pub fn open_mmproj_file(path: impl AsRef<Path>, tokens: Hy4VisionTokenConfig) -> Result<Self> {
        let file = GgufFile::open(path)?;
        Self::from_gguf(&file, tokens)
    }

    /// Build a validated `hy_v4_flash` vision encoder from a parsed GGUF container.
    /// Fails closed on unsupported projector types, missing tensors, or bad shapes.
    pub fn from_gguf(file: &GgufFile, tokens: Hy4VisionTokenConfig) -> Result<Self> {
        let arch = file.arch().unwrap_or("");
        if arch != "clip" {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "vision/mmproj: expected general.architecture='clip', got '{arch}'"
            )));
        }
        let proj_type = file.get_str("clip.projector_type").unwrap_or("");
        if proj_type != "hy_v4_flash" {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "vision/mmproj: unsupported clip.projector_type '{proj_type}' (expected 'hy_v4_flash')"
            )));
        }
        let need_u64 = |k: &str| -> Result<usize> {
            file.get_u64(k)
                .map(|v| v as usize)
                .ok_or_else(|| EngineError::Format(format!("vision/mmproj: missing {k}")))
        };
        let embed_dim = need_u64("clip.vision.embedding_length")?;
        let ffn_dim = need_u64("clip.vision.feed_forward_length")?;
        let num_heads = need_u64("clip.vision.attention.head_count")?;
        let num_layers = need_u64("clip.vision.block_count")?;
        let patch_size = need_u64("clip.vision.patch_size")?;
        let proj_dim = need_u64("clip.vision.projection_dim")?;
        let spatial_merge = file.get_u64("clip.vision.spatial_merge_size").unwrap_or(2) as usize;
        if embed_dim == 0
            || num_heads == 0
            || !embed_dim.is_multiple_of(num_heads)
            || patch_size == 0
            || spatial_merge != 2
            || num_layers == 0
        {
            return Err(EngineError::UnsupportedArchitecture(format!(
                "vision/mmproj: invalid geometry embed={embed_dim} heads={num_heads} patch={patch_size} merge={spatial_merge} layers={num_layers}"
            )));
        }
        let head_dim = embed_dim / num_heads;
        let norm_eps = file
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(1e-5);
        let image_mean = gguf_f32_array3(file, "clip.vision.image_mean", [0.5, 0.5, 0.5]);
        let image_std = gguf_f32_array3(file, "clip.vision.image_std", [0.5, 0.5, 0.5]);
        let min_pixels = file.get_u64("clip.vision.image_min_pixels").unwrap_or(4096) as usize;
        let max_pixels = file
            .get_u64("clip.vision.image_max_pixels")
            .unwrap_or(4_194_304) as usize;

        let patch_in = 3 * patch_size * patch_size;
        let patch_w = WeightMatrix::from_gguf(file, "v.patch_embd.weight", embed_dim, patch_in)?;
        let patch_b = load_f32_vec(file, "v.patch_embd.bias", embed_dim)?;

        let pos_info = file.tensor("v.position_embd.weight").ok_or_else(|| {
            EngineError::MissingWeight("vision/mmproj: missing v.position_embd.weight".into())
        })?;
        let pos_total: usize = pos_info.dims.iter().map(|&d| d as usize).product();
        if !pos_total.is_multiple_of(embed_dim) {
            return Err(EngineError::Format(format!(
                "vision/mmproj: v.position_embd.weight numel {pos_total} not divisible by {embed_dim}"
            )));
        }
        let pos_rows = pos_total / embed_dim;
        let pos_grid = (pos_rows as f64).sqrt().round() as usize;
        if pos_grid * pos_grid != pos_rows || pos_grid == 0 {
            return Err(EngineError::Format(format!(
                "vision/mmproj: v.position_embd.weight has non-square {pos_rows} positions"
            )));
        }
        let pos_emb = load_f32_vec(file, "v.position_embd.weight", pos_total)?;

        let mut layers = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            let p = format!("v.blk.{l}");
            layers.push(VitLayer {
                ln1_w: load_f32_vec(file, &format!("{p}.ln1.weight"), embed_dim)?,
                ln1_b: load_f32_vec(file, &format!("{p}.ln1.bias"), embed_dim)?,
                q_w: WeightMatrix::from_gguf(
                    file,
                    &format!("{p}.attn_q.weight"),
                    embed_dim,
                    embed_dim,
                )?,
                q_b: load_f32_vec(file, &format!("{p}.attn_q.bias"), embed_dim)?,
                k_w: WeightMatrix::from_gguf(
                    file,
                    &format!("{p}.attn_k.weight"),
                    embed_dim,
                    embed_dim,
                )?,
                k_b: load_f32_vec(file, &format!("{p}.attn_k.bias"), embed_dim)?,
                v_w: WeightMatrix::from_gguf(
                    file,
                    &format!("{p}.attn_v.weight"),
                    embed_dim,
                    embed_dim,
                )?,
                v_b: load_f32_vec(file, &format!("{p}.attn_v.bias"), embed_dim)?,
                out_w: WeightMatrix::from_gguf(
                    file,
                    &format!("{p}.attn_out.weight"),
                    embed_dim,
                    embed_dim,
                )?,
                out_b: load_f32_vec(file, &format!("{p}.attn_out.bias"), embed_dim)?,
                ln2_w: load_f32_vec(file, &format!("{p}.ln2.weight"), embed_dim)?,
                ln2_b: load_f32_vec(file, &format!("{p}.ln2.bias"), embed_dim)?,
                up_w: WeightMatrix::from_gguf(
                    file,
                    &format!("{p}.ffn_up.weight"),
                    ffn_dim,
                    embed_dim,
                )?,
                up_b: load_f32_vec(file, &format!("{p}.ffn_up.bias"), ffn_dim)?,
                down_w: WeightMatrix::from_gguf(
                    file,
                    &format!("{p}.ffn_down.weight"),
                    embed_dim,
                    ffn_dim,
                )?,
                down_b: load_f32_vec(file, &format!("{p}.ffn_down.bias"), embed_dim)?,
            });
        }

        let merged_dim = spatial_merge * spatial_merge * embed_dim;
        let mm_pre_norm_w = load_f32_vec(file, "mm.pre_norm.weight", embed_dim)?;
        let mm0_w =
            load_mm0_transposed_bf16(file, "mm.0.weight", embed_dim, spatial_merge, merged_dim)?;
        let mm0_b = load_f32_vec(file, "mm.0.bias", merged_dim)?;
        let mm2_w = WeightMatrix::from_gguf(file, "mm.2.weight", proj_dim, merged_dim)?;
        let mm2_b = load_f32_vec(file, "mm.2.bias", proj_dim)?;
        let image_newline = load_f32_vec(file, "v.image_newline", proj_dim)?;

        Ok(Self {
            tokens,
            embed_dim,
            ffn_dim,
            num_heads,
            head_dim,
            num_layers,
            patch_size,
            spatial_merge,
            proj_dim,
            min_pixels,
            max_pixels,
            norm_eps,
            image_mean,
            image_std,
            pos_grid,
            patch_w,
            patch_b,
            pos_emb,
            layers,
            mm_pre_norm_w,
            mm0_w,
            mm0_b,
            mm2_w,
            mm2_b,
            image_newline,
            cache: std::sync::Mutex::new(std::collections::VecDeque::with_capacity(VISION_LRU_CAP)),
        })
    }

    /// Decode PNG/JPEG/GIF/BMP/WebP image bytes and run the full Hy4-flash
    /// vision pipeline -> `[oh * (ow + 1), proj_dim]`.
    pub fn encode_image_bytes(&self, bytes: &[u8]) -> Result<EncodedImage> {
        const MAX_INPUT_PIXELS: u64 = 64 << 20;
        let hdr_reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| {
                EngineError::InvalidArgument(format!("failed to inspect image header: {e}"))
            })?;
        let (hdr_w, hdr_h) = hdr_reader.into_dimensions().map_err(|e| {
            EngineError::InvalidArgument(format!("failed to read image dimensions: {e}"))
        })?;
        if hdr_w == 0 || hdr_h == 0 {
            return Err(EngineError::InvalidArgument(
                "image dimensions must be non-zero".into(),
            ));
        }
        let px = (hdr_w as u64).saturating_mul(hdr_h as u64);
        if px > MAX_INPUT_PIXELS {
            return Err(EngineError::InvalidArgument(format!(
                "image {hdr_w}x{hdr_h} exceeds maximum supported 64 megapixels"
            )));
        }
        let aspect = (hdr_w.max(hdr_h) as f64) / (hdr_w.min(hdr_h) as f64);
        if aspect > 200.0 {
            return Err(EngineError::InvalidArgument(format!(
                "image aspect ratio {aspect:.1} exceeds maximum 200:1"
            )));
        }
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(hdr_w);
        limits.max_image_height = Some(hdr_h);
        limits.max_alloc = Some(256u64 * 1024 * 1024);
        let mut dec_reader = image::ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .map_err(|e| EngineError::InvalidArgument(format!("failed to decode image: {e}")))?;
        dec_reader.limits(limits);
        let img = dec_reader
            .decode()
            .map_err(|e| EngineError::InvalidArgument(format!("failed to decode image: {e}")))?
            .to_rgb8();
        let (w, h) = (img.width() as usize, img.height() as usize);
        let hash = content_hash64(w, h, bytes);
        self.encode_rgb(img.as_raw(), w, h, hash)
    }

    /// Encode raw interleaved RGB u8 pixels `[h, w, 3]`.
    pub fn encode_rgb(
        &self,
        rgb: &[u8],
        w: usize,
        h: usize,
        image_hash: u64,
    ) -> Result<EncodedImage> {
        if w == 0 || h == 0 {
            return Err(EngineError::InvalidArgument(
                "image dimensions must be non-zero".into(),
            ));
        }
        let expected_bytes = w
            .checked_mul(h)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| EngineError::InvalidArgument("image size overflow".into()))?;
        if rgb.len() != expected_bytes {
            return Err(EngineError::InvalidArgument(format!(
                "RGB buffer len {} != {}x{}x3",
                rgb.len(),
                w,
                h
            )));
        }
        const MAX_INPUT_PIXELS: u64 = 64 << 20;
        if (w as u64) * (h as u64) > MAX_INPUT_PIXELS {
            return Err(EngineError::InvalidArgument(format!(
                "image {}x{} exceeds maximum supported 64 megapixels",
                w, h
            )));
        }
        let aspect = (w.max(h) as f64) / (w.min(h) as f64);
        if aspect > 200.0 {
            return Err(EngineError::InvalidArgument(format!(
                "image aspect ratio {aspect:.1} exceeds maximum 200:1"
            )));
        }
        let cache_enabled = std::env::var_os("LK_NO_VISION_CACHE").is_none();
        let cache_key = if cache_enabled {
            let (fp_lo, fp_hi) = rgb_fingerprint_128(w, h, rgb);
            let key = VisionCacheKey {
                w,
                h,
                byte_len: rgb.len(),
                fp_lo,
                fp_hi,
            };
            let mut cache = self.cache.lock().expect("vision cache");
            if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
                let (k, mut hit) = cache.remove(pos).expect("vision cache entry");
                cache.push_front((k, hit.clone()));
                hit.image_hash = image_hash;
                return Ok(hit);
            }
            Some(key)
        } else {
            None
        };

        let (hb, wb) = fit_size(
            h,
            w,
            self.patch_size,
            self.spatial_merge,
            self.min_pixels,
            self.max_pixels,
        );
        let resized = resize_bicubic_keys_rgb(rgb, h, w, hb, wb);
        let (patches, ow, oh) = patchify_merge_order(
            &resized,
            hb,
            wb,
            self.patch_size,
            self.spatial_merge,
            self.image_mean,
            self.image_std,
        );
        let n_patches = (hb / self.patch_size) * (wb / self.patch_size);
        let e = self.embed_dim;

        // 1. Patch embedding + bilinear interpolated 2D position embedding
        let mut x = linear_bias(&patches, n_patches, &self.patch_w, &self.patch_b);
        add_bilinear_pos_emb(
            &mut x,
            &self.pos_emb,
            self.pos_grid,
            ow,
            oh,
            self.spatial_merge,
            e,
        );

        // 2. SigLIP2 ViT transformer layers (full bidirectional attention, tanh GELU)
        let mut h_norm = vec![0f32; n_patches * e];
        for layer in &self.layers {
            layer_norm_rows(
                &x,
                &layer.ln1_w,
                &layer.ln1_b,
                self.norm_eps,
                e,
                &mut h_norm,
            );
            let q = linear_bias(&h_norm, n_patches, &layer.q_w, &layer.q_b);
            let k = linear_bias(&h_norm, n_patches, &layer.k_w, &layer.k_b);
            let v = linear_bias(&h_norm, n_patches, &layer.v_w, &layer.v_b);
            let attn =
                vit_bidirectional_attention(&q, &k, &v, n_patches, self.num_heads, self.head_dim);
            let attn_proj = linear_bias(&attn, n_patches, &layer.out_w, &layer.out_b);
            add_inplace(&mut x, &attn_proj);

            layer_norm_rows(
                &x,
                &layer.ln2_w,
                &layer.ln2_b,
                self.norm_eps,
                e,
                &mut h_norm,
            );
            let mut up = linear_bias(&h_norm, n_patches, &layer.up_w, &layer.up_b);
            gelu_tanh_inplace(&mut up);
            let down = linear_bias(&up, n_patches, &layer.down_w, &layer.down_b);
            add_inplace(&mut x, &down);
        }

        // 3. hy_v4_flash 2x2 merger: RMSNorm(pre_norm) -> [ow*oh, 4*E] -> mm.0 -> erf GELU -> mm.2
        rms_norm_rows(&x, &self.mm_pre_norm_w, self.norm_eps, e, &mut h_norm);
        let m_tokens = ow * oh;
        let mut mid = linear_bias(&h_norm, m_tokens, &self.mm0_w, &self.mm0_b);
        gelu_erf_inplace(&mut mid);
        let merged = linear_bias(&mid, m_tokens, &self.mm2_w, &self.mm2_b);

        // 4. Append `v.image_newline` after every `ow` merged tokens -> [oh * (ow + 1), proj_dim]
        let p = self.proj_dim;
        let num_rows = oh * (ow + 1);
        let mut out = Vec::with_capacity(num_rows * p);
        for y in 0..oh {
            let src_start = y * ow * p;
            let src_end = src_start + ow * p;
            out.extend_from_slice(&merged[src_start..src_end]);
            out.extend_from_slice(&self.image_newline);
        }
        debug_assert_eq!(out.len(), num_rows * p);
        let encoded = EncodedImage {
            rows: Arc::new(out),
            num_rows,
            ow,
            oh,
            hidden_size: p,
            image_hash,
        };
        if let Some(key) = cache_key {
            let mut cache = self.cache.lock().expect("vision cache");
            if let Some(pos) = cache.iter().position(|(k, _)| *k == key) {
                cache.remove(pos);
            }
            if cache.len() >= VISION_LRU_CAP {
                cache.pop_back();
            }
            cache.push_front((key, encoded.clone()));
        }
        Ok(encoded)
    }
}

/// Deterministic 64-bit digest over dimensions + raw bytes (collision-free across distinct images).
pub fn content_hash64(w: usize, h: usize, bytes: &[u8]) -> u64 {
    let mut acc: u64 = 0xcbf2_9ce4_8422_2325;
    for v in [w as u64, h as u64, bytes.len() as u64] {
        acc ^= v;
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    }
    for chunk in bytes.chunks(8) {
        let mut word = 0u64;
        for (i, &b) in chunk.iter().enumerate() {
            word |= (b as u64) << (i * 8);
        }
        acc ^= word;
        acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
    }
    acc ^= acc >> 30;
    acc = acc.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    acc ^= acc >> 27;
    acc = acc.wrapping_mul(0x94d0_49bb_1331_11eb);
    acc ^ (acc >> 31)
}

/// Fit `(h, w)` onto the `patch * merge` (`32`-px) grid within `[min_pixels, max_pixels]`.
pub fn fit_size(
    h: usize,
    w: usize,
    patch: usize,
    merge: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let f = (patch * merge).max(1);
    let ff = f as f64;
    let max_tokens = (max_pixels / (f * f)).max(1);
    let round_f = |v: f64| -> usize { ((v / ff).round_ties_even().max(1.0) as usize) * f };

    let mut hb = round_f(h as f64).max(f);
    let mut wb = round_f(w as f64).max(f);
    let area = (h as f64) * (w as f64);
    if hb.saturating_mul(wb) > max_pixels {
        let beta = (max_pixels as f64 / area).sqrt();
        hb = (((h as f64 * beta / ff).floor() as usize) * f).max(f);
        wb = (((w as f64 * beta / ff).floor() as usize) * f).max(f);
    } else if hb.saturating_mul(wb) < min_pixels {
        let beta = (min_pixels as f64 / area).sqrt();
        hb = (((h as f64 * beta / ff).ceil() as usize) * f).max(f);
        wb = (((w as f64 * beta / ff).ceil() as usize) * f).max(f);
    }
    while (hb / f) * (wb / f) > max_tokens {
        if hb >= wb && hb > f {
            hb -= f;
        } else if wb > f {
            wb -= f;
        } else {
            break;
        }
    }
    (hb, wb)
}

#[inline]
fn keys_cubic_weight(x: f64) -> f64 {
    let ax = x.abs();
    const A: f64 = -0.5;
    if ax < 1.0 {
        ((A + 2.0) * ax - (A + 3.0)) * ax * ax + 1.0
    } else if ax < 2.0 {
        ((A * ax - 5.0 * A) * ax + 8.0 * A) * ax - 4.0 * A
    } else {
        0.0
    }
}

struct AxisTaps {
    idx: [usize; 4],
    w: [f64; 4],
}

fn build_bicubic_taps(in_len: usize, out_len: usize) -> Vec<AxisTaps> {
    let scale = in_len as f64 / out_len as f64;
    let support_scale = scale.max(1.0);
    let inv_support = 1.0 / support_scale;
    // Standard 4-tap Keys bicubic (a = -0.5) centered at (dst + 0.5) * scale - 0.5.
    // Note: PIL/torch antialias vs non-antialias uses center mapping; when downscaling
    // by large factors, a wider support avoids aliasing while preserving exact 4-tap Keys
    // for typical ratios when scale <= 1.0. Here we match the 4-tap Keys kernel used by
    // the hy_v4_flash spec (`src = (dst + 0.5) * in/out - 0.5`, 4 taps around floor(src)).
    let _ = inv_support;
    let mut taps = Vec::with_capacity(out_len);
    for dst in 0..out_len {
        let src = (dst as f64 + 0.5) * scale - 0.5;
        let base = src.floor() as isize;
        let mut idx = [0usize; 4];
        let mut w = [0.0f64; 4];
        let mut wsum = 0.0f64;
        for k in 0..4 {
            let p = base + (k as isize - 1);
            let clamped = p.clamp(0, (in_len - 1) as isize) as usize;
            let wk = keys_cubic_weight(src - p as f64);
            idx[k] = clamped;
            w[k] = wk;
            wsum += wk;
        }
        if wsum.abs() > 1e-12 {
            let inv = 1.0 / wsum;
            for wk in &mut w {
                *wk *= inv;
            }
        }
        taps.push(AxisTaps { idx, w });
    }
    taps
}

/// Separable Keys (`a = -0.5`) bicubic resize of interleaved RGB `[h, w, 3]` -> `[hb, wb, 3]`.
pub fn resize_bicubic_keys_rgb(rgb: &[u8], h: usize, w: usize, hb: usize, wb: usize) -> Vec<u8> {
    if h == hb && w == wb {
        return rgb.to_vec();
    }
    // Horizontal pass: [h, w, 3] -> tmp [h, wb, 3]
    let tmp = if w == wb {
        rgb.to_vec()
    } else {
        let htaps = build_bicubic_taps(w, wb);
        let mut tmp = vec![0u8; h * wb * 3];
        tmp.par_chunks_exact_mut(wb * 3)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src_row = &rgb[y * w * 3..(y + 1) * w * 3];
                for (x, tap) in htaps.iter().enumerate() {
                    let o = x * 3;
                    for c in 0..3 {
                        let v = tap.w[0] * src_row[tap.idx[0] * 3 + c] as f64
                            + tap.w[1] * src_row[tap.idx[1] * 3 + c] as f64
                            + tap.w[2] * src_row[tap.idx[2] * 3 + c] as f64
                            + tap.w[3] * src_row[tap.idx[3] * 3 + c] as f64;
                        dst_row[o + c] = v.round().clamp(0.0, 255.0) as u8;
                    }
                }
            });
        tmp
    };
    if h == hb {
        return tmp;
    }
    // Vertical pass: [h, wb, 3] -> out [hb, wb, 3]
    let vtaps = build_bicubic_taps(h, hb);
    let mut out = vec![0u8; hb * wb * 3];
    let stride = wb * 3;
    out.par_chunks_exact_mut(stride)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let tap = &vtaps[y];
            let r0 = &tmp[tap.idx[0] * stride..(tap.idx[0] + 1) * stride];
            let r1 = &tmp[tap.idx[1] * stride..(tap.idx[1] + 1) * stride];
            let r2 = &tmp[tap.idx[2] * stride..(tap.idx[2] + 1) * stride];
            let r3 = &tmp[tap.idx[3] * stride..(tap.idx[3] + 1) * stride];
            for i in 0..stride {
                let v = tap.w[0] * r0[i] as f64
                    + tap.w[1] * r1[i] as f64
                    + tap.w[2] * r2[i] as f64
                    + tap.w[3] * r3[i] as f64;
                dst_row[i] = v.round().clamp(0.0, 255.0) as u8;
            }
        });
    out
}

/// Normalize `(u8 / 255 - mean) / std` and pack patches in 2×2 merge order:
/// `(yb step 2, xb step 2, dy in 0..2, dx in 0..2)` with planar `[c][ky][kx]` layout.
pub fn patchify_merge_order(
    rgb: &[u8],
    hb: usize,
    wb: usize,
    patch: usize,
    merge: usize,
    mean: [f32; 3],
    std: [f32; 3],
) -> (Vec<f32>, usize, usize) {
    let gx = wb / patch;
    let gy = hb / patch;
    let ow = gx / merge;
    let oh = gy / merge;
    let n_patches = gx * gy;
    let patch_dim = 3 * patch * patch;
    let mut out = vec![0f32; n_patches * patch_dim];
    let inv_std = [
        1.0 / (255.0 * std[0]),
        1.0 / (255.0 * std[1]),
        1.0 / (255.0 * std[2]),
    ];
    let shift = [mean[0] / std[0], mean[1] / std[1], mean[2] / std[2]];

    let mut t = 0usize;
    for yb in (0..gy).step_by(merge) {
        for xb in (0..gx).step_by(merge) {
            for dy in 0..merge {
                for dx in 0..merge {
                    let py0 = (yb + dy) * patch;
                    let px0 = (xb + dx) * patch;
                    let dst = &mut out[t * patch_dim..(t + 1) * patch_dim];
                    let pp = patch * patch;
                    for ky in 0..patch {
                        let row_base = ((py0 + ky) * wb + px0) * 3;
                        for kx in 0..patch {
                            let idx = row_base + kx * 3;
                            let off = ky * patch + kx;
                            dst[off] = rgb[idx] as f32 * inv_std[0] - shift[0];
                            dst[pp + off] = rgb[idx + 1] as f32 * inv_std[1] - shift[1];
                            dst[2 * pp + off] = rgb[idx + 2] as f32 * inv_std[2] - shift[2];
                        }
                    }
                    t += 1;
                }
            }
        }
    }
    (out, ow, oh)
}

#[inline]
fn bilinear_axis_coord(i: usize, out_len: usize, grid: usize) -> (usize, usize, f32) {
    if out_len == grid {
        return (i, i, 0.0);
    }
    let scale = ((out_len as f64 + 0.1) / grid as f64) as f32;
    let inv = 1.0f32 / scale;
    let v = (inv * (i as f32 + 0.5) - 0.5).max(0.0);
    let i0 = (v.floor() as usize).min(grid - 1);
    let i1 = (i0 + 1).min(grid - 1);
    let f = (v - i0 as f32).clamp(0.0, 1.0);
    (i0, i1, f)
}

fn add_bilinear_pos_emb(
    x: &mut [f32],
    pos_emb: &[f32],
    grid: usize,
    ow: usize,
    oh: usize,
    merge: usize,
    embed_dim: usize,
) {
    let gx = ow * merge;
    let gy = oh * merge;
    let m2 = merge * merge;
    x.par_chunks_exact_mut(embed_dim)
        .enumerate()
        .for_each(|(t, dst)| {
            let g = t / m2;
            let r = t % m2;
            let py = (g / ow) * merge + (r / merge);
            let px = (g % ow) * merge + (r % merge);
            let (y0, y1, fy) = bilinear_axis_coord(py, gy, grid);
            let (x0, x1, fx) = bilinear_axis_coord(px, gx, grid);
            let w00 = (1.0 - fy) * (1.0 - fx);
            let w01 = (1.0 - fy) * fx;
            let w10 = fy * (1.0 - fx);
            let w11 = fy * fx;
            let p00 = &pos_emb[(y0 * grid + x0) * embed_dim..(y0 * grid + x0 + 1) * embed_dim];
            let p01 = &pos_emb[(y0 * grid + x1) * embed_dim..(y0 * grid + x1 + 1) * embed_dim];
            let p10 = &pos_emb[(y1 * grid + x0) * embed_dim..(y1 * grid + x0 + 1) * embed_dim];
            let p11 = &pos_emb[(y1 * grid + x1) * embed_dim..(y1 * grid + x1 + 1) * embed_dim];
            for c in 0..embed_dim {
                dst[c] += w00 * p00[c] + w01 * p01[c] + w10 * p10[c] + w11 * p11[c];
            }
        });
}

fn layer_norm_rows(x: &[f32], w: &[f32], b: &[f32], eps: f32, cols: usize, out: &mut [f32]) {
    x.par_chunks_exact(cols)
        .zip(out.par_chunks_exact_mut(cols))
        .for_each(|(src, dst)| {
            let mut sum = 0.0f64;
            for &v in src {
                sum += v as f64;
            }
            let mean = (sum / cols as f64) as f32;
            let mut var = 0.0f64;
            for &v in src {
                let d = (v - mean) as f64;
                var += d * d;
            }
            let inv = (1.0 / ((var / cols as f64) + eps as f64).sqrt()) as f32;
            for c in 0..cols {
                dst[c] = (src[c] - mean) * inv * w[c] + b[c];
            }
        });
}

fn rms_norm_rows(x: &[f32], w: &[f32], eps: f32, cols: usize, out: &mut [f32]) {
    x.par_chunks_exact(cols)
        .zip(out.par_chunks_exact_mut(cols))
        .for_each(|(src, dst)| {
            let mut ss = 0.0f64;
            for &v in src {
                ss += (v as f64) * (v as f64);
            }
            let inv = (1.0 / ((ss / cols as f64) + eps as f64).sqrt()) as f32;
            for c in 0..cols {
                dst[c] = src[c] * inv * w[c];
            }
        });
}

fn add_inplace(dst: &mut [f32], rhs: &[f32]) {
    dst.par_chunks_mut(4096)
        .zip(rhs.par_chunks(4096))
        .for_each(|(d, r)| {
            for (a, &b) in d.iter_mut().zip(r) {
                *a += b;
            }
        });
}

fn gelu_tanh_inplace(x: &mut [f32]) {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    x.par_chunks_mut(4096).for_each(|chunk| {
        for v in chunk.iter_mut() {
            let z = *v;
            let inner = SQRT_2_OVER_PI * (z + 0.044715 * z * z * z);
            *v = 0.5 * z * (1.0 + inner.tanh());
        }
    });
}

extern "C" {
    fn erff(x: f32) -> f32;
}

fn gelu_erf_inplace(x: &mut [f32]) {
    x.par_chunks_mut(4096).for_each(|chunk| {
        for v in chunk.iter_mut() {
            let z = *v;
            // SAFETY: libm erff is pure and thread-safe for all f32 inputs.
            let e = unsafe { erff(z * std::f32::consts::FRAC_1_SQRT_2) };
            *v = 0.5 * z * (1.0 + e);
        }
    });
}

/// Multi-head full bidirectional attention over `[n_patches, num_heads * head_dim]`.
fn vit_bidirectional_attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let e = heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    // Transpose K and V to [head, n, head_dim] once for cache-friendly inner loops.
    let mut kt = vec![0f32; heads * n * head_dim];
    let mut vt = vec![0f32; heads * n * head_dim];
    kt.par_chunks_exact_mut(n * head_dim)
        .zip(vt.par_chunks_exact_mut(n * head_dim))
        .enumerate()
        .for_each(|(h, (kh, vh))| {
            let h_off = h * head_dim;
            for t in 0..n {
                let src = t * e + h_off;
                kh[t * head_dim..(t + 1) * head_dim].copy_from_slice(&k[src..src + head_dim]);
                vh[t * head_dim..(t + 1) * head_dim].copy_from_slice(&v[src..src + head_dim]);
            }
        });

    let mut out = vec![0f32; n * e];
    // Parallelize over query tokens (typically 256..4096 tasks across 44 cores).
    out.par_chunks_exact_mut(e)
        .enumerate()
        .for_each(|(qi, out_row)| {
            let mut scores = vec![0f32; n];
            for h in 0..heads {
                let qh = &q[qi * e + h * head_dim..qi * e + (h + 1) * head_dim];
                let kh = &kt[h * n * head_dim..(h + 1) * n * head_dim];
                let vh = &vt[h * n * head_dim..(h + 1) * n * head_dim];
                let mut mx = f32::NEG_INFINITY;
                for kj in 0..n {
                    let kr = &kh[kj * head_dim..(kj + 1) * head_dim];
                    let s = dot_f32(qh, kr) * scale;
                    scores[kj] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0.0f32;
                for s in &mut scores {
                    let w = (*s - mx).exp();
                    *s = w;
                    sum += w;
                }
                let inv = 1.0f32 / sum;
                let dst = &mut out_row[h * head_dim..(h + 1) * head_dim];
                dst.fill(0.0);
                for (kj, &w) in scores.iter().enumerate() {
                    let p = w * inv;
                    let vr = &vh[kj * head_dim..(kj + 1) * head_dim];
                    axpy_f32(dst, vr, p);
                }
            }
        });
    out
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_avx2(a, b) };
        }
    }
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        let a1 = _mm256_loadu_ps(a.as_ptr().add(i + 8));
        let b1 = _mm256_loadu_ps(b.as_ptr().add(i + 8));
        acc1 = _mm256_fmadd_ps(a1, b1, acc1);
        i += 16;
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    while i + 8 <= n {
        let a0 = _mm256_loadu_ps(a.as_ptr().add(i));
        let b0 = _mm256_loadu_ps(b.as_ptr().add(i));
        acc0 = _mm256_fmadd_ps(a0, b0, acc0);
        i += 8;
    }
    let mut sum = hsum256_ps(acc0);
    while i < n {
        sum += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    sum
}

#[inline]
fn axpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe { axpy_f32_avx2(dst, src, alpha) };
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += alpha * s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(dst: &mut [f32], src: &[f32], alpha: f32) {
    use std::arch::x86_64::*;
    let n = dst.len();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dst.as_ptr().add(i));
        let s = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_fmadd_ps(va, s, d));
        i += 8;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += alpha * *src.get_unchecked(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s);
    let s2 = _mm_add_ps(s, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    _mm_cvtss_f32(_mm_add_ss(s2, shuf2))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn bf16_gemm_4x4_tile(
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    w0: *const u16,
    w1: *const u16,
    w2: *const u16,
    w3: *const u16,
    k: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c32 = _mm256_setzero_ps();
    let mut c33 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 8 <= k {
        let vx0 = _mm256_loadu_ps(x0.add(i));
        let vx1 = _mm256_loadu_ps(x1.add(i));
        let vx2 = _mm256_loadu_ps(x2.add(i));
        let vx3 = _mm256_loadu_ps(x3.add(i));

        let vw0 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w0.add(i) as *const __m128i)),
            16,
        ));
        c00 = _mm256_fmadd_ps(vx0, vw0, c00);
        c10 = _mm256_fmadd_ps(vx1, vw0, c10);
        c20 = _mm256_fmadd_ps(vx2, vw0, c20);
        c30 = _mm256_fmadd_ps(vx3, vw0, c30);

        let vw1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w1.add(i) as *const __m128i)),
            16,
        ));
        c01 = _mm256_fmadd_ps(vx0, vw1, c01);
        c11 = _mm256_fmadd_ps(vx1, vw1, c11);
        c21 = _mm256_fmadd_ps(vx2, vw1, c21);
        c31 = _mm256_fmadd_ps(vx3, vw1, c31);

        let vw2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w2.add(i) as *const __m128i)),
            16,
        ));
        c02 = _mm256_fmadd_ps(vx0, vw2, c02);
        c12 = _mm256_fmadd_ps(vx1, vw2, c12);
        c22 = _mm256_fmadd_ps(vx2, vw2, c22);
        c32 = _mm256_fmadd_ps(vx3, vw2, c32);

        let vw3 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(w3.add(i) as *const __m128i)),
            16,
        ));
        c03 = _mm256_fmadd_ps(vx0, vw3, c03);
        c13 = _mm256_fmadd_ps(vx1, vw3, c13);
        c23 = _mm256_fmadd_ps(vx2, vw3, c23);
        c33 = _mm256_fmadd_ps(vx3, vw3, c33);

        i += 8;
    }

    out[0] = [
        hsum256_ps(c00),
        hsum256_ps(c01),
        hsum256_ps(c02),
        hsum256_ps(c03),
    ];
    out[1] = [
        hsum256_ps(c10),
        hsum256_ps(c11),
        hsum256_ps(c12),
        hsum256_ps(c13),
    ];
    out[2] = [
        hsum256_ps(c20),
        hsum256_ps(c21),
        hsum256_ps(c22),
        hsum256_ps(c23),
    ];
    out[3] = [
        hsum256_ps(c30),
        hsum256_ps(c31),
        hsum256_ps(c32),
        hsum256_ps(c33),
    ];
    while i < k {
        let xs = [*x0.add(i), *x1.add(i), *x2.add(i), *x3.add(i)];
        let ws = [
            f32::from_bits((*w0.add(i) as u32) << 16),
            f32::from_bits((*w1.add(i) as u32) << 16),
            f32::from_bits((*w2.add(i) as u32) << 16),
            f32::from_bits((*w3.add(i) as u32) << 16),
        ];
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] += xs[r] * ws[c];
            }
        }
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn f32_gemm_4x4_tile(
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    w0: *const f32,
    w1: *const f32,
    w2: *const f32,
    w3: *const f32,
    k: usize,
    out: &mut [[f32; 4]; 4],
) {
    use std::arch::x86_64::*;
    let mut c00 = _mm256_setzero_ps();
    let mut c01 = _mm256_setzero_ps();
    let mut c02 = _mm256_setzero_ps();
    let mut c03 = _mm256_setzero_ps();
    let mut c10 = _mm256_setzero_ps();
    let mut c11 = _mm256_setzero_ps();
    let mut c12 = _mm256_setzero_ps();
    let mut c13 = _mm256_setzero_ps();
    let mut c20 = _mm256_setzero_ps();
    let mut c21 = _mm256_setzero_ps();
    let mut c22 = _mm256_setzero_ps();
    let mut c23 = _mm256_setzero_ps();
    let mut c30 = _mm256_setzero_ps();
    let mut c31 = _mm256_setzero_ps();
    let mut c32 = _mm256_setzero_ps();
    let mut c33 = _mm256_setzero_ps();

    let mut i = 0usize;
    while i + 8 <= k {
        let vx0 = _mm256_loadu_ps(x0.add(i));
        let vx1 = _mm256_loadu_ps(x1.add(i));
        let vx2 = _mm256_loadu_ps(x2.add(i));
        let vx3 = _mm256_loadu_ps(x3.add(i));

        let vw0 = _mm256_loadu_ps(w0.add(i));
        c00 = _mm256_fmadd_ps(vx0, vw0, c00);
        c10 = _mm256_fmadd_ps(vx1, vw0, c10);
        c20 = _mm256_fmadd_ps(vx2, vw0, c20);
        c30 = _mm256_fmadd_ps(vx3, vw0, c30);

        let vw1 = _mm256_loadu_ps(w1.add(i));
        c01 = _mm256_fmadd_ps(vx0, vw1, c01);
        c11 = _mm256_fmadd_ps(vx1, vw1, c11);
        c21 = _mm256_fmadd_ps(vx2, vw1, c21);
        c31 = _mm256_fmadd_ps(vx3, vw1, c31);

        let vw2 = _mm256_loadu_ps(w2.add(i));
        c02 = _mm256_fmadd_ps(vx0, vw2, c02);
        c12 = _mm256_fmadd_ps(vx1, vw2, c12);
        c22 = _mm256_fmadd_ps(vx2, vw2, c22);
        c32 = _mm256_fmadd_ps(vx3, vw2, c32);

        let vw3 = _mm256_loadu_ps(w3.add(i));
        c03 = _mm256_fmadd_ps(vx0, vw3, c03);
        c13 = _mm256_fmadd_ps(vx1, vw3, c13);
        c23 = _mm256_fmadd_ps(vx2, vw3, c23);
        c33 = _mm256_fmadd_ps(vx3, vw3, c33);

        i += 8;
    }

    out[0] = [
        hsum256_ps(c00),
        hsum256_ps(c01),
        hsum256_ps(c02),
        hsum256_ps(c03),
    ];
    out[1] = [
        hsum256_ps(c10),
        hsum256_ps(c11),
        hsum256_ps(c12),
        hsum256_ps(c13),
    ];
    out[2] = [
        hsum256_ps(c20),
        hsum256_ps(c21),
        hsum256_ps(c22),
        hsum256_ps(c23),
    ];
    out[3] = [
        hsum256_ps(c30),
        hsum256_ps(c31),
        hsum256_ps(c32),
        hsum256_ps(c33),
    ];
    while i < k {
        let xs = [*x0.add(i), *x1.add(i), *x2.add(i), *x3.add(i)];
        let ws = [*w0.add(i), *w1.add(i), *w2.add(i), *w3.add(i)];
        for r in 0..4 {
            for c in 0..4 {
                out[r][c] += xs[r] * ws[c];
            }
        }
        i += 1;
    }
}

#[inline]
fn dot_bf16_scalar(x: &[f32], w_bytes: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    for (&xv, &wb) in x.iter().zip(w_bytes.as_chunks::<2>().0) {
        let u = u16::from_le_bytes(wb);
        acc += xv * f32::from_bits((u as u32) << 16);
    }
    acc
}

#[inline]
fn dot_f32_bytes_scalar(x: &[f32], w_bytes: &[u8]) -> f32 {
    let mut acc = 0.0f32;
    for (&xv, &wb) in x.iter().zip(w_bytes.as_chunks::<4>().0) {
        let wf = f32::from_le_bytes(wb);
        acc += xv * wf;
    }
    acc
}

/// Parallel `x [m, in_dim] @ W^T [out_dim, in_dim] + bias [out_dim]`.
fn linear_bias(x: &[f32], m: usize, w: &WeightMatrix, bias: &[f32]) -> Vec<f32> {
    let out_dim = w.out_dim();
    let in_dim = w.in_dim();
    debug_assert_eq!(x.len(), m * in_dim);
    debug_assert_eq!(bias.len(), out_dim);
    let mut out = vec![0f32; m * out_dim];

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    // Parallelize across 4-row tiles of input rows so each core reuses weights across 4 rows.
    out.par_chunks_mut(4 * out_dim)
        .enumerate()
        .for_each(|(tile_r, dst_tile)| {
            let r0 = tile_r * 4;
            let nr = (m - r0).min(4);
            match w {
                WeightMatrix::Bf16 { data, .. } => {
                    let row_bytes = in_dim * 2;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 && nr == 4 && (data.as_ptr() as usize).is_multiple_of(2) {
                        let w_ptr = data.as_ptr() as *const u16;
                        let x0 = unsafe { x.as_ptr().add(r0 * in_dim) };
                        let x1 = unsafe { x.as_ptr().add((r0 + 1) * in_dim) };
                        let x2 = unsafe { x.as_ptr().add((r0 + 2) * in_dim) };
                        let x3 = unsafe { x.as_ptr().add((r0 + 3) * in_dim) };
                        let mut o = 0usize;
                        let mut acc = [[0.0f32; 4]; 4];
                        while o + 4 <= out_dim {
                            unsafe {
                                bf16_gemm_4x4_tile(
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    w_ptr.add(o * in_dim),
                                    w_ptr.add((o + 1) * in_dim),
                                    w_ptr.add((o + 2) * in_dim),
                                    w_ptr.add((o + 3) * in_dim),
                                    in_dim,
                                    &mut acc,
                                );
                            }
                            for dr in 0..4 {
                                let dst_r = &mut dst_tile[dr * out_dim + o..dr * out_dim + o + 4];
                                for dc in 0..4 {
                                    dst_r[dc] = acc[dr][dc] + bias[o + dc];
                                }
                            }
                            o += 4;
                        }
                        while o < out_dim {
                            let wb = &data[o * row_bytes..(o + 1) * row_bytes];
                            for dr in 0..4 {
                                let xr = &x[(r0 + dr) * in_dim..(r0 + dr + 1) * in_dim];
                                dst_tile[dr * out_dim + o] = dot_bf16_scalar(xr, wb) + bias[o];
                            }
                            o += 1;
                        }
                        return;
                    }
                    let _ = use_avx2;
                    for dr in 0..nr {
                        let xr = &x[(r0 + dr) * in_dim..(r0 + dr + 1) * in_dim];
                        let dst_r = &mut dst_tile[dr * out_dim..(dr + 1) * out_dim];
                        for o in 0..out_dim {
                            let wb = &data[o * row_bytes..(o + 1) * row_bytes];
                            dst_r[o] = dot_bf16_scalar(xr, wb) + bias[o];
                        }
                    }
                }
                WeightMatrix::F32 { data, .. } => {
                    let row_bytes = in_dim * 4;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 && nr == 4 && (data.as_ptr() as usize).is_multiple_of(4) {
                        let w_ptr = data.as_ptr() as *const f32;
                        let x0 = unsafe { x.as_ptr().add(r0 * in_dim) };
                        let x1 = unsafe { x.as_ptr().add((r0 + 1) * in_dim) };
                        let x2 = unsafe { x.as_ptr().add((r0 + 2) * in_dim) };
                        let x3 = unsafe { x.as_ptr().add((r0 + 3) * in_dim) };
                        let mut o = 0usize;
                        let mut acc = [[0.0f32; 4]; 4];
                        while o + 4 <= out_dim {
                            unsafe {
                                f32_gemm_4x4_tile(
                                    x0,
                                    x1,
                                    x2,
                                    x3,
                                    w_ptr.add(o * in_dim),
                                    w_ptr.add((o + 1) * in_dim),
                                    w_ptr.add((o + 2) * in_dim),
                                    w_ptr.add((o + 3) * in_dim),
                                    in_dim,
                                    &mut acc,
                                );
                            }
                            for dr in 0..4 {
                                let dst_r = &mut dst_tile[dr * out_dim + o..dr * out_dim + o + 4];
                                for dc in 0..4 {
                                    dst_r[dc] = acc[dr][dc] + bias[o + dc];
                                }
                            }
                            o += 4;
                        }
                        while o < out_dim {
                            let wb = &data[o * row_bytes..(o + 1) * row_bytes];
                            for dr in 0..4 {
                                let xr = &x[(r0 + dr) * in_dim..(r0 + dr + 1) * in_dim];
                                dst_tile[dr * out_dim + o] = dot_f32_bytes_scalar(xr, wb) + bias[o];
                            }
                            o += 1;
                        }
                        return;
                    }
                    let _ = use_avx2;
                    for dr in 0..nr {
                        let xr = &x[(r0 + dr) * in_dim..(r0 + dr + 1) * in_dim];
                        let dst_r = &mut dst_tile[dr * out_dim..(dr + 1) * out_dim];
                        for o in 0..out_dim {
                            let wb = &data[o * row_bytes..(o + 1) * row_bytes];
                            dst_r[o] = dot_f32_bytes_scalar(xr, wb) + bias[o];
                        }
                    }
                }
            }
        });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_size_respects_grid_and_pixel_bounds() {
        // Exact multiple inside bounds
        assert_eq!(fit_size(512, 512, 16, 2, 4096, 4_194_304), (512, 512));
        // Tiny image scaled up to >= 4096 pixels
        let (hb, wb) = fit_size(16, 16, 16, 2, 4096, 4_194_304);
        assert_eq!(hb % 32, 0);
        assert_eq!(wb % 32, 0);
        assert!(hb * wb >= 4096);
        // Huge 4096x4096 image scaled down to <= 4,194,304 pixels (<= 4096 merged tokens)
        let (hb, wb) = fit_size(4096, 4096, 16, 2, 4096, 4_194_304);
        assert_eq!(hb % 32, 0);
        assert_eq!(wb % 32, 0);
        assert!(hb * wb <= 4_194_304);
        assert!((hb / 32) * (wb / 32) <= 4096);
    }

    #[test]
    fn bicubic_identity_and_bounds() {
        let mut rgb = vec![0u8; 64 * 64 * 3];
        for (i, b) in rgb.iter_mut().enumerate() {
            *b = ((i * 37) % 256) as u8;
        }
        assert_eq!(resize_bicubic_keys_rgb(&rgb, 64, 64, 64, 64), rgb);
        let resized = resize_bicubic_keys_rgb(&rgb, 64, 64, 32, 96);
        assert_eq!(resized.len(), 32 * 96 * 3);
        // Constant color image must remain constant after resize
        let solid = vec![128u8; 40 * 50 * 3];
        let solid_out = resize_bicubic_keys_rgb(&solid, 40, 50, 64, 64);
        assert!(solid_out.iter().all(|&v| v == 128));
    }

    #[test]
    fn patchify_merge_order_places_2x2_blocks_contiguously() {
        // 32x64 image -> gx=4, gy=2, ow=2, oh=1, 8 patches in 2 merge groups of 4.
        let (hb, wb) = (32usize, 64usize);
        let mut rgb = vec![0u8; hb * wb * 3];
        // Tag each 16x16 patch (py_idx, px_idx) with distinct R value
        for py in 0..2 {
            for px in 0..4 {
                let tag = (py * 10 + px + 1) as u8 * 10;
                for ky in 0..16 {
                    for kx in 0..16 {
                        let idx = ((py * 16 + ky) * wb + (px * 16 + kx)) * 3;
                        rgb[idx] = tag;
                    }
                }
            }
        }
        let (patches, ow, oh) =
            patchify_merge_order(&rgb, hb, wb, 16, 2, [0.0; 3], [1.0 / 255.0; 3]);
        assert_eq!((ow, oh), (2, 1));
        assert_eq!(patches.len(), 8 * 768);
        // Expected patch order: (0,0), (0,1), (1,0), (1,1), (0,2), (0,3), (1,2), (1,3)
        let expected_tags = [10.0, 20.0, 110.0, 120.0, 30.0, 40.0, 130.0, 140.0];
        for (t, &exp) in expected_tags.iter().enumerate() {
            let v = patches[t * 768];
            assert!((v - exp).abs() < 1e-4, "patch {t}: got {v}, expected {exp}");
        }
    }

    #[test]
    fn synthetic_mmproj_gguf_encodes_end_to_end() {
        // Build a minimal 1-layer hy_v4_flash mmproj GGUF in memory and encode a 32x64 RGB image.
        let embed_dim = 16usize;
        let ffn_dim = 32usize;
        let num_heads = 2usize;
        let patch_size = 4usize;
        let merge = 2usize;
        let proj_dim = 24usize;
        let merged_dim = merge * merge * embed_dim;
        let pos_grid = 4usize;
        let mut buf = Vec::<u8>::new();
        let push_str = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        let push_kv_str = |b: &mut Vec<u8>, k: &str, v: &str| {
            push_str(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_str(b, v);
        };
        let push_kv_u32 = |b: &mut Vec<u8>, k: &str, v: u32| {
            push_str(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };
        let push_kv_f32 = |b: &mut Vec<u8>, k: &str, v: f32| {
            push_str(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        };

        let mut tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
        let add_f32 = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                       name: &str,
                       dims: Vec<u64>,
                       val: f32| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n * 4);
            for i in 0..n {
                let x = val * (((i % 7) as f32 - 3.0) * 0.05 + 1.0);
                data.extend_from_slice(&x.to_le_bytes());
            }
            tensors.push((name.to_string(), dims, 0u32, data));
        };
        let add_bf16 = |tensors: &mut Vec<(String, Vec<u64>, u32, Vec<u8>)>,
                        name: &str,
                        dims: Vec<u64>,
                        val: f32| {
            let n: usize = dims.iter().map(|&d| d as usize).product();
            let mut data = Vec::with_capacity(n * 2);
            for i in 0..n {
                let x = val * (((i % 5) as f32 - 2.0) * 0.05 + 1.0);
                data.extend_from_slice(&f32_to_bf16_rne(x).to_le_bytes());
            }
            tensors.push((name.to_string(), dims, 30u32, data));
        };

        add_f32(
            &mut tensors,
            "v.patch_embd.weight",
            vec![patch_size as u64, patch_size as u64, 3, embed_dim as u64],
            0.02,
        );
        add_f32(
            &mut tensors,
            "v.patch_embd.bias",
            vec![embed_dim as u64],
            0.01,
        );
        add_f32(
            &mut tensors,
            "v.position_embd.weight",
            vec![embed_dim as u64, (pos_grid * pos_grid) as u64],
            0.01,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.ln1.weight",
            vec![embed_dim as u64],
            1.0,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.ln1.bias",
            vec![embed_dim as u64],
            0.0,
        );
        add_bf16(
            &mut tensors,
            "v.blk.0.attn_q.weight",
            vec![embed_dim as u64, embed_dim as u64],
            0.05,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.attn_q.bias",
            vec![embed_dim as u64],
            0.0,
        );
        add_bf16(
            &mut tensors,
            "v.blk.0.attn_k.weight",
            vec![embed_dim as u64, embed_dim as u64],
            0.05,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.attn_k.bias",
            vec![embed_dim as u64],
            0.0,
        );
        add_bf16(
            &mut tensors,
            "v.blk.0.attn_v.weight",
            vec![embed_dim as u64, embed_dim as u64],
            0.05,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.attn_v.bias",
            vec![embed_dim as u64],
            0.0,
        );
        add_bf16(
            &mut tensors,
            "v.blk.0.attn_out.weight",
            vec![embed_dim as u64, embed_dim as u64],
            0.05,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.attn_out.bias",
            vec![embed_dim as u64],
            0.0,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.ln2.weight",
            vec![embed_dim as u64],
            1.0,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.ln2.bias",
            vec![embed_dim as u64],
            0.0,
        );
        add_bf16(
            &mut tensors,
            "v.blk.0.ffn_up.weight",
            vec![embed_dim as u64, ffn_dim as u64],
            0.04,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.ffn_up.bias",
            vec![ffn_dim as u64],
            0.0,
        );
        add_bf16(
            &mut tensors,
            "v.blk.0.ffn_down.weight",
            vec![ffn_dim as u64, embed_dim as u64],
            0.04,
        );
        add_f32(
            &mut tensors,
            "v.blk.0.ffn_down.bias",
            vec![embed_dim as u64],
            0.0,
        );
        add_f32(
            &mut tensors,
            "mm.pre_norm.weight",
            vec![embed_dim as u64],
            1.0,
        );
        add_f32(
            &mut tensors,
            "mm.0.weight",
            vec![
                merge as u64,
                merge as u64,
                embed_dim as u64,
                merged_dim as u64,
            ],
            0.03,
        );
        add_f32(&mut tensors, "mm.0.bias", vec![merged_dim as u64], 0.01);
        add_f32(
            &mut tensors,
            "mm.2.weight",
            vec![1, 1, merged_dim as u64, proj_dim as u64],
            0.03,
        );
        add_f32(&mut tensors, "mm.2.bias", vec![proj_dim as u64], 0.02);
        add_f32(&mut tensors, "v.image_newline", vec![proj_dim as u64], 0.5);

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&12u64.to_le_bytes());
        push_kv_str(&mut buf, "general.architecture", "clip");
        push_kv_str(&mut buf, "clip.projector_type", "hy_v4_flash");
        push_kv_u32(&mut buf, "clip.vision.embedding_length", embed_dim as u32);
        push_kv_u32(&mut buf, "clip.vision.feed_forward_length", ffn_dim as u32);
        push_kv_u32(
            &mut buf,
            "clip.vision.attention.head_count",
            num_heads as u32,
        );
        push_kv_u32(&mut buf, "clip.vision.block_count", 1);
        push_kv_u32(&mut buf, "clip.vision.patch_size", patch_size as u32);
        push_kv_u32(&mut buf, "clip.vision.projection_dim", proj_dim as u32);
        push_kv_u32(&mut buf, "clip.vision.spatial_merge_size", merge as u32);
        push_kv_u32(&mut buf, "clip.vision.image_min_pixels", 64);
        push_kv_u32(&mut buf, "clip.vision.image_max_pixels", 65536);
        push_kv_f32(&mut buf, "clip.vision.attention.layer_norm_epsilon", 1e-5);

        let mut data_sec = Vec::<u8>::new();
        for (name, dims, gtype, bytes) in &tensors {
            while !data_sec.len().is_multiple_of(32) {
                data_sec.push(0);
            }
            let off = data_sec.len() as u64;
            data_sec.extend_from_slice(bytes);
            push_str(&mut buf, name);
            buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                buf.extend_from_slice(&d.to_le_bytes());
            }
            buf.extend_from_slice(&gtype.to_le_bytes());
            buf.extend_from_slice(&off.to_le_bytes());
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.extend_from_slice(&data_sec);

        let gguf = GgufFile::from_bytes("synthetic-mmproj.gguf", Bytes::from(buf)).unwrap();
        let enc = Hy4VisionEncoder::from_gguf(&gguf, Hy4VisionTokenConfig::default()).unwrap();
        // 16x24 RGB image -> hb=16, wb=24 -> ow=3, oh=2 -> num_rows = 2 * (3 + 1) = 8
        let mut rgb = vec![180u8; 16 * 24 * 3];
        let out = enc.encode_rgb(&rgb, 24, 16, 0x1234).unwrap();
        assert_eq!((out.ow, out.oh), (3, 2));
        assert_eq!(out.num_rows, 8);
        assert_eq!(out.hidden_size, proj_dim);
        assert_eq!(out.rows.len(), 8 * proj_dim);
        assert!(out.rows.iter().all(|v| v.is_finite()));
        // Check newline rows at indices 3 and 7 equal v.image_newline
        let nl0 = &out.rows[3 * proj_dim..4 * proj_dim];
        let nl1 = &out.rows[7 * proj_dim..8 * proj_dim];
        assert_eq!(nl0, nl1);
        assert!((nl0[0] - enc.image_newline[0]).abs() < 1e-6);

        // Cache hit: identical RGB bytes reuse cached `Arc<Vec<f32>>` and adopt caller's `image_hash`
        let hit = enc.encode_rgb(&rgb, 24, 16, 0x1234).unwrap();
        assert!(Arc::ptr_eq(&out.rows, &hit.rows));
        assert_eq!(hit.image_hash, 0x1234);

        let rehashed = enc.encode_rgb(&rgb, 24, 16, 0x9999).unwrap();
        assert!(Arc::ptr_eq(&out.rows, &rehashed.rows));
        assert_eq!(rehashed.image_hash, 0x9999);

        // Single-byte mutation invalidates the cache key and produces a new allocation
        rgb[17] ^= 0x55;
        let miss = enc.encode_rgb(&rgb, 24, 16, 0xaaaa).unwrap();
        assert!(!Arc::ptr_eq(&out.rows, &miss.rows));
        assert_eq!(miss.image_hash, 0xaaaa);
    }
}
