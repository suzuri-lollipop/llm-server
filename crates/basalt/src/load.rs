//! Loading a pack's weights into a [`ComputeBackend`] and describing its
//! tokenizer.
//!
//! Weight names follow the pack's tensor names without the `.weight` /
//! `.bias` suffix: `blk.3.attn_output`, `output_norm`, `token_embd`. The
//! two 3-D MLA projections are split into one 2-D weight per head
//! (`blk.3.attn_k_b.h7` is `[kv_lora, key_nope]`, `blk.3.attn_v_b.h7` is
//! `[value_dim, kv_lora]`), so the absorbed attention runs with plain
//! projections. Every routed expert is three matrices plus its FP32 scales:
//! `blk.5.experts.31.gate`, `.up`, `.down` (NVFP4, zero-copy) and
//! `blk.5.experts.31.scales` (`[s_gate, s_up, s_down, 0]`).

use std::collections::HashMap;
use std::sync::Arc;

use bytes::Bytes;
use engine_core::{ComputeBackend, QuantType, Result, WeightData};

use crate::Pack;

/// Weights the loader skipped (the vision tower and the drafter live in
/// their own sections and are not engine weights).
pub struct LoadReport {
    pub tensors: usize,
    pub expert_matrices: usize,
    pub bytes_mapped: u64,
}

impl Pack {
    /// Copy the routed experts (78 GiB) from the file mapping into anonymous
    /// memory, which a GPU backend can page-lock for zero-copy reads. The
    /// mapping stays for everything else. Returns the bytes staged.
    pub fn stage_experts_in_ram(&mut self) -> Result<usize> {
        let src = self.file.section_bytes("experts")?;
        let mut v = vec![0u8; src.len()];
        v.copy_from_slice(src);
        let n = v.len();
        self.experts_ram = Some(bytes::Bytes::from(v));
        Ok(n)
    }

    /// Copy the Engram table (59 GiB) into anonymous memory: its rows are
    /// read at random, which through the file mapping is a disk read per
    /// page. Returns the bytes staged.
    pub fn stage_engram_in_ram(&mut self) -> Result<usize> {
        let src = self.file.section_bytes("engram")?;
        let mut v = vec![0u8; src.len()];
        v.copy_from_slice(src);
        let n = v.len();
        self.engram_ram = Some(bytes::Bytes::from(v));
        Ok(n)
    }

    /// The staged experts as a shared buffer (to page-lock before loading).
    pub fn experts_ram(&self) -> Option<bytes::Bytes> {
        self.experts_ram.clone()
    }

    /// Load every engine weight of the pack into `backend`.
    pub fn load_weights(&self, backend: &dyn ComputeBackend) -> Result<LoadReport> {
        let mut report = LoadReport {
            tensors: 0,
            expert_matrices: 0,
            bytes_mapped: 0,
        };
        let mut names: Vec<&String> = self.tensors.keys().collect();
        names.sort();
        for name in names {
            let t = &self.tensors[name];
            let (stem, kind) = split_suffix(name);
            if name == "per_layer_token_embd.weight" {
                // the Engram table: [rows, row_values] of E4M3, mapped not copied
                let w = self.tensor(name)?;
                backend.load_weight("per_layer_token_embd", w)?;
                report.tensors += 1;
                continue;
            }
            if t.shape.len() == 3 {
                // [innermost, middle, heads]: one contiguous [middle, innermost] block per head
                let (d0, d1, n_head) = (
                    t.shape[0] as usize,
                    t.shape[1] as usize,
                    t.shape[2] as usize,
                );
                let base = self.tensor_bytes(name)?;
                let dtype = t.quant_type().ok_or_else(|| {
                    engine_core::EngineError::UnsupportedArchitecture(format!(
                        "{name}: type {}",
                        t.type_id
                    ))
                })?;
                let bpb = dtype.bytes_per_block().unwrap() * (d0 / dtype.block_size());
                let block = d1 * bpb;
                // the whole tensor as [heads * middle, innermost] rows (fused kernels)
                backend.load_weight(
                    &stem,
                    WeightData::new(vec![n_head * d1, d0], dtype, base.clone())?,
                )?;
                for h in 0..n_head {
                    let data = base.slice(h * block..(h + 1) * block);
                    let w = WeightData::new(vec![d1, d0], dtype, data)?;
                    backend.load_weight(&format!("{stem}.h{h}"), w)?;
                    report.tensors += 1;
                }
                continue;
            }
            let w = self.tensor(name)?;
            report.bytes_mapped += w.data.len() as u64;
            backend.load_weight(&stem, w.clone())?;
            report.tensors += 1;
            // the hyper-connection mixer bases are one vector for both gates
            // ([pre | post]); hand each gate its half
            if kind == "hc_attn_base" || kind == "hc_ffn_base" {
                let hc = w.shape[0] / 2;
                let half = hc * 4;
                let pre = WeightData::new(vec![hc], w.dtype, w.data.slice(0..half))?;
                let post = WeightData::new(vec![hc], w.dtype, w.data.slice(half..2 * half))?;
                backend.load_weight(&format!("{stem}.pre"), pre)?;
                backend.load_weight(&format!("{stem}.post"), post)?;
                report.tensors += 2;
            }
        }
        // experts
        if self.file.section("experts").is_some() {
            let n_expert = self
                .kv("hy_v4_flash.expert_count")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(512) as usize;
            let all = match self.experts_ram.clone() {
                Some(b) => b,
                None => self.file.section_slice("experts")?,
            };
            let gu_type = self.experts_layout.first().map(|l| l.gu_type).unwrap_or(40);
            let dtype = crate::ggml_type_to_quant(gu_type).ok_or_else(|| {
                engine_core::EngineError::UnsupportedArchitecture(format!(
                    "experts of type {gu_type}"
                ))
            })?;
            let n_ff = self
                .kv("hy_v4_flash.expert_feed_forward_length")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1536) as usize;
            let n_in = self
                .kv("hy_v4_flash.expert_latent_length")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(1536) as usize;
            let row = |n: usize| n / dtype.block_size() * dtype.bytes_per_block().unwrap();
            let matrix = |rows: usize, cols: usize| rows * row(cols);
            let gu_rows = matrix(n_ff, n_in);
            let d_rows = matrix(n_in, n_ff);
            let has_tail = gu_type == 40;
            for layer in &self.experts_layout {
                let layer_rel = layer.offset as usize;
                for e in 0..n_expert {
                    let at = layer_rel + e * layer.blob_bytes as usize;
                    let prefix = format!("blk.{}.experts.{e}", layer.layer);
                    let g = all.slice(at..at + gu_rows);
                    let u = all.slice(at + gu_rows..at + 2 * gu_rows);
                    let d = all.slice(at + 2 * gu_rows..at + 2 * gu_rows + d_rows);
                    backend.load_weight(
                        &format!("{prefix}.gate"),
                        WeightData::new(vec![n_ff, n_in], dtype, g)?,
                    )?;
                    backend.load_weight(
                        &format!("{prefix}.up"),
                        WeightData::new(vec![n_ff, n_in], dtype, u)?,
                    )?;
                    backend.load_weight(
                        &format!("{prefix}.down"),
                        WeightData::new(vec![n_in, n_ff], dtype, d)?,
                    )?;
                    // the three matrices as one upload (a fused kernel reads the blob)
                    backend.load_weight(
                        &format!("{prefix}.blob"),
                        WeightData::new(
                            vec![1, 2 * gu_rows + d_rows],
                            QuantType::E4M3,
                            all.slice(at..at + 2 * gu_rows + d_rows),
                        )?,
                    )?;
                    let mut scales = [1.0f32; 4];
                    if has_tail {
                        let tail = &all[at + 2 * gu_rows + d_rows..at + 2 * gu_rows + d_rows + 16];
                        for (i, s) in scales.iter_mut().enumerate() {
                            *s = f32::from_le_bytes(tail[4 * i..4 * i + 4].try_into().unwrap());
                        }
                    }
                    let sb: Vec<u8> = scales.iter().flat_map(|s| s.to_le_bytes()).collect();
                    backend.load_weight(
                        &format!("{prefix}.scales"),
                        WeightData::new(vec![4], engine_core::QuantType::F32, Bytes::from(sb))?,
                    )?;
                    report.expert_matrices += 3;
                }
            }
        }
        backend.finish_loading()?;
        Ok(report)
    }

    /// The tokenizer as the GGUF metadata describes it.
    pub fn tokenizer_meta(&self) -> Result<gguf::TokenizerMeta> {
        let kv = |k: &str| self.kv(k);
        let strings = |v: Option<&serde_json::Value>| -> Option<Vec<String>> {
            v?.as_array()?
                .iter()
                .map(|s| s.as_str().map(String::from))
                .collect()
        };
        let ints = |v: Option<&serde_json::Value>| -> Option<Vec<i32>> {
            v?.as_array()?
                .iter()
                .map(|s| s.as_i64().map(|x| x as i32))
                .collect()
        };
        let chat_template = self
            .file
            .section("tokenizer/chat_template.jinja")
            .and_then(|_| self.tokenizer_file("chat_template.jinja").ok())
            .and_then(|b| String::from_utf8(b.to_vec()).ok())
            .or_else(|| kv("tokenizer.chat_template").and_then(|v| v.as_str().map(String::from)));
        Ok(gguf::TokenizerMeta {
            model: kv("tokenizer.ggml.model")
                .and_then(|v| v.as_str())
                .unwrap_or("gpt2")
                .to_string(),
            tokens: strings(kv("tokenizer.ggml.tokens")).unwrap_or_default(),
            scores: Vec::new(),
            token_types: ints(kv("tokenizer.ggml.token_type")).unwrap_or_default(),
            merges: strings(kv("tokenizer.ggml.merges")).unwrap_or_default(),
            pre: kv("tokenizer.ggml.pre").and_then(|v| v.as_str().map(String::from)),
            bos_token_id: kv("tokenizer.ggml.bos_token_id")
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as u32),
            eos_token_id: kv("tokenizer.ggml.eos_token_id")
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as u32),
            pad_token_id: kv("tokenizer.ggml.padding_token_id")
                .and_then(serde_json::Value::as_u64)
                .map(|v| v as u32),
            add_bos: kv("tokenizer.ggml.add_bos_token")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            add_eos: kv("tokenizer.ggml.add_eos_token")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false),
            chat_template,
        })
    }
}

/// `blk.3.attn_output.weight` -> (`blk.3.attn_output`, `attn_output`): the
/// engine weight name and the tensor's own name inside its block.
fn split_suffix(name: &str) -> (String, String) {
    let stem = name
        .strip_suffix(".weight")
        .or_else(|| name.strip_suffix(".bias"))
        .unwrap_or(name);
    let kind = stem.rsplit('.').next().unwrap_or(stem).to_string();
    (stem.to_string(), kind)
}

/// Open a pack and hand its configuration back together with the pack.
pub fn open(path: impl AsRef<std::path::Path>) -> Result<(Arc<Pack>, engine_core::EngineConfig)> {
    let pack = Arc::new(Pack::open(path)?);
    let config = pack.config()?;
    Ok((pack, config))
}

/// Load a pack into a backend: weights and the model built from the registry.
pub fn load_pack(
    pack: &Pack,
    backend: &dyn ComputeBackend,
) -> Result<(std::sync::Arc<dyn engine_core::CausalLM>, LoadReport)> {
    let config = pack.config()?;
    let report = pack.load_weights(backend)?;
    let model = engine_core::registry::build_global(&config, "")?;
    Ok((model, report))
}

/// Map every pack tensor name to the engine weight name(s) it loads as.
pub fn weight_names(pack: &Pack) -> HashMap<String, Vec<String>> {
    let mut out = HashMap::new();
    for name in pack.tensors.keys() {
        if name == "per_layer_token_embd.weight" {
            out.insert(name.clone(), vec!["per_layer_token_embd".to_string()]);
        } else if pack.tensors[name].shape.len() == 3 {
            let (stem, _) = split_suffix(name);
            let n = pack.tensors[name].shape[2] as usize;
            out.insert(
                name.clone(),
                (0..n).map(|h| format!("{stem}.h{h}")).collect(),
            );
        } else {
            let (stem, _) = split_suffix(name);
            out.insert(name.clone(), vec![stem]);
        }
    }
    out
}
