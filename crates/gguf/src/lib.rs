//! Pure Rust GGUF support: reader, writer, dequantization and loader glue.
//!
//! This is a clean-room implementation of the public GGUF/ggml-quant
//! *specification* (see `docs/ir/01-gguf-and-quantization.md`).

pub mod deepseek41;
pub mod dequant;
pub mod dspark;
pub mod file;
pub mod hy4;
pub mod iq_grids;
pub mod loader;
pub mod stq;
pub mod writer;

pub use file::{
    GgmlType, GgufFile, GgufValue, GgufValueType, TensorInfo, GGUF_MAGIC, GGUF_VERSION,
};
pub use loader::{
    default_scheduler_config, map_tensor_name, read_model_config, read_model_config_shards,
    read_tokenizer_meta, GgufLoader, GgufModelInfo, MappedTensor, TokenizerMeta,
};
pub use writer::GgufWriter;

#[cfg(test)]
mod tests {
    use super::*;
    use engine_core::QuantType;

    fn build_sample() -> Vec<u8> {
        let mut w = GgufWriter::new();
        w.add_str("general.architecture", "llama");
        w.add_u32("llama.block_count", 1);
        w.add_metadata("llama.attn_head_count", GgufValue::U32(2));
        w.add_strings(
            "tokenizer.ggml.tokens",
            &["<unk>".to_string(), "<s>".into(), "</s>".into()],
        );
        w.add_tensor("token_embd", vec![4, 2], GgmlType::F32, vec![0u8; 32]);
        w.add_tensor("output_norm", vec![4], GgmlType::F32, vec![0u8; 16]);
        w.add_tensor(
            "blk.0.attn_q",
            vec![32, 4],
            GgmlType::Q4_0,
            vec![7u8; 4 * 18],
        );
        w.to_bytes()
    }

    #[test]
    fn writer_reader_roundtrip() {
        let bytes = build_sample();
        let dir = std::env::temp_dir().join(format!("gguf-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("sample.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let f = GgufFile::open(&path).unwrap();
        assert_eq!(f.version, 3);
        assert_eq!(f.arch(), Some("llama"));
        assert_eq!(f.tensors.len(), 3);
        assert_eq!(f.metadata_order.len(), 4);
        assert_eq!(f.get_u64("llama.block_count"), Some(1));
        let q = f.tensor("blk.0.attn_q").unwrap();
        assert_eq!(q.quant_type(), Some(QuantType::Q4_0));
        assert_eq!(q.logical_shape(), vec![4, 32]);
        let w = f.weight(q).unwrap();
        assert_eq!(
            &w.data[..],
            &bytes[(f.data_offset as usize + q.offset as usize)..][..72]
        );
        assert_eq!(f.data_offset % 32, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn name_mapping() {
        assert_eq!(
            map_tensor_name("llama", "token_embd", 0),
            Some(MappedTensor::Simple("model.embed_tokens".into()))
        );
        assert_eq!(
            map_tensor_name("llama", "blk.3.ffn_norm", 0),
            Some(MappedTensor::Simple(
                "model.layers.3.post_attention_layernorm".into()
            ))
        );
        assert_eq!(
            map_tensor_name("qwen3moe", "blk.1.ffn_up_exps", 8),
            Some(MappedTensor::Experts {
                layer: 1,
                proj: "up_proj",
                num_experts: 8
            })
        );
        assert_eq!(map_tensor_name("llama", "rope_freqs", 0), None);
        assert_eq!(
            map_tensor_name("llama", "token_embd.weight", 0),
            Some(MappedTensor::Simple("model.embed_tokens".into()))
        );
        assert_eq!(
            map_tensor_name("llama", "blk.0.attn_q.weight", 0),
            Some(MappedTensor::Simple(
                "model.layers.0.self_attn.q_proj".into()
            ))
        );
    }

    #[test]
    fn rope_type_table() {
        assert_eq!(
            loader::rope_type_for_arch("llama"),
            engine_core::RopeType::Norm
        );
        assert_eq!(
            loader::rope_type_for_arch("qwen3"),
            engine_core::RopeType::NeoX
        );
        assert_eq!(
            loader::rope_type_for_arch("qwen3moe"),
            engine_core::RopeType::NeoX
        );
    }
}
