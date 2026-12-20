//! Minimal GGUF writer.
//!
//! Used by the test-suite to synthesize dense/MoE models with deterministic
//! weights, and by `verify` to produce inputs for reference tools.

use std::io;
use std::path::Path;

use engine_core::QuantType;

use crate::file::{GgmlType, GgufValue, GgufValueType, GGUF_MAGIC, GGUF_VERSION};

pub struct GgufWriter {
    metadata: Vec<(String, GgufValue)>,
    tensors: Vec<(String, Vec<u64>, GgmlType, Vec<u8>)>,
    alignment: u64,
}

impl Default for GgufWriter {
    fn default() -> Self {
        Self::new()
    }
}

impl GgufWriter {
    pub fn new() -> Self {
        Self {
            metadata: Vec::new(),
            tensors: Vec::new(),
            alignment: 32,
        }
    }

    pub fn set_alignment(&mut self, alignment: u64) -> &mut Self {
        self.alignment = alignment.max(1);
        self
    }

    pub fn add_metadata(&mut self, key: impl Into<String>, value: GgufValue) -> &mut Self {
        let key = key.into();
        self.metadata.retain(|(k, _)| k != &key);
        self.metadata.push((key, value));
        self
    }

    pub fn add_str(&mut self, key: impl Into<String>, value: impl Into<String>) -> &mut Self {
        self.add_metadata(key, GgufValue::String(value.into()))
    }

    pub fn add_u32(&mut self, key: impl Into<String>, value: u32) -> &mut Self {
        self.add_metadata(key, GgufValue::U32(value))
    }

    pub fn add_f32(&mut self, key: impl Into<String>, value: f32) -> &mut Self {
        self.add_metadata(key, GgufValue::F32(value))
    }

    pub fn add_bool(&mut self, key: impl Into<String>, value: bool) -> &mut Self {
        self.add_metadata(key, GgufValue::Bool(value))
    }

    pub fn add_strings(&mut self, key: impl Into<String>, values: &[String]) -> &mut Self {
        self.add_metadata(
            key,
            GgufValue::Array(
                values
                    .iter()
                    .map(|s| GgufValue::String(s.clone()))
                    .collect(),
            ),
        )
    }

    /// Add a tensor. `dims` is in file order (dims[0] = fastest axis).
    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dims: Vec<u64>,
        ty: GgmlType,
        data: Vec<u8>,
    ) -> &mut Self {
        self.tensors.push((name.into(), dims, ty, data));
        self
    }

    /// Serialize to an in-memory buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut header = Vec::new();
        header.extend_from_slice(GGUF_MAGIC);
        header.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        header.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        header.extend_from_slice(&(self.metadata.len() as u64).to_le_bytes());
        for (k, v) in &self.metadata {
            write_string(&mut header, k);
            header.extend_from_slice(&v.type_of().to_u32().to_le_bytes());
            write_value(&mut header, v);
        }
        // Compute offsets with alignment between consecutive tensors.
        let mut offset: u64 = 0;
        let mut infos = Vec::new();
        for (name, dims, ty, data) in &self.tensors {
            let start = offset.div_ceil(self.alignment) * self.alignment;
            infos.push((name, dims, *ty, start));
            offset = start + data.len() as u64;
        }
        for (name, dims, ty, start) in &infos {
            write_string(&mut header, name);
            header.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims.iter() {
                header.extend_from_slice(&d.to_le_bytes());
            }
            header.extend_from_slice(&ty.to_u32().to_le_bytes());
            header.extend_from_slice(&start.to_le_bytes());
        }
        let data_start = (header.len() as u64).div_ceil(self.alignment) * self.alignment;
        header.resize(data_start as usize, 0);
        let mut out = header;
        // positions below are relative to the data section
        let mut pos: u64 = 0;
        for ((_, _, _, start), (_, _, _, data)) in infos.iter().zip(&self.tensors) {
            while pos < *start {
                out.push(0);
                pos += 1;
            }
            out.extend_from_slice(data);
            pos += data.len() as u64;
        }
        out
    }

    pub fn write_to(&self, path: impl AsRef<Path>) -> io::Result<()> {
        std::fs::write(path, self.to_bytes())
    }
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn write_value(out: &mut Vec<u8>, v: &GgufValue) {
    match v {
        GgufValue::U8(x) => out.push(*x),
        GgufValue::I8(x) => out.push(*x as u8),
        GgufValue::U16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I16(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::U32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F32(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::Bool(x) => out.push(*x as u8),
        GgufValue::String(s) => write_string(out, s),
        GgufValue::Array(items) => {
            let et = items
                .first()
                .map(|i| i.type_of())
                .unwrap_or(GgufValueType::U8);
            out.extend_from_slice(&et.to_u32().to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for i in items {
                write_value(out, i);
            }
        }
        GgufValue::U64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::I64(x) => out.extend_from_slice(&x.to_le_bytes()),
        GgufValue::F64(x) => out.extend_from_slice(&x.to_le_bytes()),
    }
}

/// Quantize a row-major `[rows, cols]` f32 matrix into GGUF block layout for
/// the supported "legacy" types. K-quants need the reference quantizer; the
/// verification harness uses `llama-quantize` for those.
pub fn quantize_matrix(data: &[f32], ty: QuantType) -> Result<Vec<u8>, engine_core::EngineError> {
    let mut out = Vec::new();
    match ty {
        QuantType::F32 => out.extend_from_slice(&bytemuck_f32(data)),
        QuantType::Fp16 => {
            for &v in data {
                out.extend_from_slice(&crate::dequant::f32_to_f16(v).to_le_bytes());
            }
        }
        QuantType::Bf16 => {
            for &v in data {
                out.extend_from_slice(&crate::dequant::f32_to_bf16(v).to_le_bytes());
            }
        }
        QuantType::Q8_0 => crate::dequant::quantize_row_q8_0(data, &mut out),
        QuantType::Q4_0 => crate::dequant::quantize_row_q4_0(data, &mut out),
        QuantType::Q4_1 => crate::dequant::quantize_row_q4_1(data, &mut out),
        QuantType::Mxfp4 => crate::dequant::quantize_row_mxfp4(data, &mut out),
        other => {
            return Err(engine_core::EngineError::Format(format!(
                "{other}: quantization not implemented (use llama-quantize for K-quants)"
            )));
        }
    }
    Ok(out)
}

fn bytemuck_f32(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() * 4);
    for v in data {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}
