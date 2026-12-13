//! Tokenization and chat templates.
//!
//! Two sources are supported: an HF `tokenizer.json` directory (exact) or the
//! vocabulary stored inside a GGUF file (BPE "gpt2" and unigram "llama"
//! models). Chat templates are the Jinja templates from the model config,
//! rendered with minijinja.

use std::path::Path;

use tokenizers::models::bpe::BPE;
use tokenizers::models::unigram::Unigram;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{
    DecoderWrapper, ModelWrapper, PreTokenizerWrapper, SplitDelimiterBehavior,
    Tokenizer as HfTokenizer,
};

#[derive(Debug, thiserror::Error)]
pub enum TokenizerError {
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("tokenizer: {0}")]
    Tokenizer(#[from] tokenizers::Error),
    #[error("invalid tokenizer metadata: {0}")]
    Format(String),
    #[error("template: {0}")]
    Template(String),
}

pub struct Tokenizer {
    pub inner: HfTokenizer,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub add_bos: bool,
    pub chat_template: Option<String>,
    pub model_name: String,
}

/// A chat message in the OpenAI / Anthropic sense.
#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: serde_json::Value,
}

impl Tokenizer {
    /// Load an HF `tokenizer.json` (optionally `tokenizer_config.json` beside it).
    pub fn from_hf_dir(dir: impl AsRef<Path>) -> Result<Self, TokenizerError> {
        let dir = dir.as_ref();
        let inner = HfTokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(TokenizerError::Tokenizer)?;
        let mut bos = None;
        let mut eos = None;
        let mut pad = None;
        let mut chat_template = None;
        let cfg = dir.join("tokenizer_config.json");
        if let Ok(text) = std::fs::read_to_string(&cfg) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                bos = v.get("bos_token").and_then(|t| id_of(&inner, t));
                eos = v.get("eos_token").and_then(|t| id_of(&inner, t));
                pad = v.get("pad_token").and_then(|t| id_of(&inner, t));
                chat_template = v.get("chat_template").and_then(|t| match t {
                    serde_json::Value::String(s) => Some(s.clone()),
                    serde_json::Value::Array(a) => a
                        .first()
                        .and_then(|x| x.get("template"))
                        .and_then(|t| t.as_str())
                        .map(str::to_string),
                    _ => None,
                });
            }
        }
        if eos.is_none() {
            let vocab = inner.get_vocab(true);
            eos = vocab
                .get("</s>")
                .or_else(|| vocab.get("<|endoftext|>"))
                .copied();
        }
        Ok(Self {
            inner,
            bos_token_id: bos,
            eos_token_id: eos,
            pad_token_id: pad,
            add_bos: false,
            chat_template,
            model_name: dir
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| "model".into()),
        })
    }

    /// Build from the vocabulary stored in a GGUF file.
    pub fn from_gguf(meta: &gguf::TokenizerMeta, model_name: &str) -> Result<Self, TokenizerError> {
        if meta.tokens.is_empty() {
            return Err(TokenizerError::Format(
                "no tokenizer.ggml.tokens in the file".into(),
            ));
        }
        let mut inner = match meta.model.as_str() {
            "gpt2" => {
                let mut vocab = ahash::AHashMap::new();
                for (i, t) in meta.tokens.iter().enumerate() {
                    vocab.insert(t.clone(), i as u32);
                }
                let merges: Vec<(String, String)> = meta
                    .merges
                    .iter()
                    .filter_map(|m| {
                        m.split_once(' ')
                            .map(|(a, b)| (a.to_string(), b.to_string()))
                    })
                    .collect();
                let bpe = BPE::builder()
                    .vocab_and_merges(vocab, merges)
                    .unk_token(meta.tokens.first().cloned().unwrap_or_default())
                    .build()
                    .map_err(TokenizerError::Tokenizer)?;
                let pattern = pre_regex(meta.pre.as_deref()).ok_or_else(|| {
                    TokenizerError::Format(format!("unknown pre-tokenizer {:?}", meta.pre))
                })?;
                let split = Split::new(
                    SplitPattern::Regex(pattern.to_string()),
                    SplitDelimiterBehavior::Isolated,
                    false,
                )
                .map_err(|e| TokenizerError::Format(e.to_string()))?;
                let pre = Sequence::new(vec![
                    PreTokenizerWrapper::Split(split),
                    PreTokenizerWrapper::ByteLevel(ByteLevel::new(false, true, false)),
                ]);
                HfTokenizer::new(ModelWrapper::BPE(bpe))
                    .with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(pre)))
                    .with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::new(
                        false, true, false,
                    ))))
                    .clone()
            }
            "llama" | "spm" => {
                let vocab: Vec<(String, f64)> = meta
                    .tokens
                    .iter()
                    .zip(&meta.scores)
                    .map(|(t, s)| (t.clone(), *s as f64))
                    .collect();
                if vocab.len() != meta.tokens.len() || meta.scores.is_empty() {
                    return Err(TokenizerError::Format(
                        "llama tokenizer needs scores".into(),
                    ));
                }
                let unk = meta.tokens.iter().position(|t| t == "<unk>").unwrap_or(0);
                let unigram =
                    Unigram::from(vocab, Some(unk), true).map_err(TokenizerError::Tokenizer)?;
                let metaspace = Metaspace::new('▁', PrependScheme::Always, true);
                HfTokenizer::new(ModelWrapper::Unigram(unigram))
                    .with_pre_tokenizer(Some(PreTokenizerWrapper::Metaspace(metaspace.clone())))
                    .with_decoder(Some(DecoderWrapper::Metaspace(metaspace)))
                    .clone()
            }
            other => {
                return Err(TokenizerError::Format(format!(
                    "tokenizer.ggml.model '{other}' is not supported"
                )))
            }
        };
        inner.with_padding(None);
        Ok(Self {
            inner: inner.into(),
            bos_token_id: meta.bos_token_id,
            eos_token_id: meta.eos_token_id,
            pad_token_id: meta.pad_token_id,
            add_bos: meta.add_bos,
            chat_template: meta.chat_template.clone(),
            model_name: model_name.to_string(),
        })
    }

    /// Tokenize text for the engine (optionally adding BOS).
    pub fn encode(&self, text: &str, add_bos: bool) -> Result<Vec<u32>, TokenizerError> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(TokenizerError::Tokenizer)?;
        let mut ids: Vec<u32> = enc.get_ids().to_vec();
        if let Some(bos) = self.bos_token_id {
            if add_bos && ids.first() != Some(&bos) {
                ids.insert(0, bos);
            }
        }
        Ok(ids)
    }

    /// Decode token ids to text.
    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, skip_special)
            .map_err(TokenizerError::Tokenizer)
    }

    /// Apply the chat template to a list of messages.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String, TokenizerError> {
        let Some(tpl) = &self.chat_template else {
            // minimal fallback that works for most chat models
            let mut out = String::new();
            for m in messages {
                out.push_str(&format!(
                    "<|im_start|>{}\n{}<|im_end|>\n",
                    m.role,
                    m.content.as_str().unwrap_or("")
                ));
            }
            if add_generation_prompt {
                out.push_str("<|im_start|>assistant\n");
            }
            return Ok(out);
        };
        let mut env = minijinja::Environment::new();
        env.add_template("chat", tpl)
            .map_err(|e| TokenizerError::Template(e.to_string()))?;
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    msg,
                ))
            },
        );
        env.add_function("strftime_now", |fmt: String| -> String {
            let now = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            let _ = fmt;
            now.to_string()
        });
        let messages: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect();
        let ctx = serde_json::json!({
            "messages": messages,
            "add_generation_prompt": add_generation_prompt,
            "bos_token": self.bos_token_id.map(|t| self.token_text(t)).unwrap_or_default(),
            "eos_token": self.eos_token_id.map(|_| self.token_text(self.eos_token_id.unwrap())).unwrap_or_default(),
            "pad_token": self.pad_token_id.map(|_| self.token_text(self.pad_token_id.unwrap())).unwrap_or_default(),
        });
        let tmpl = env
            .get_template("chat")
            .map_err(|e| TokenizerError::Template(e.to_string()))?;
        tmpl.render(&ctx)
            .map_err(|e| TokenizerError::Template(e.to_string()))
    }

    fn token_text(&self, id: u32) -> String {
        self.decode(&[id], false).unwrap_or_default()
    }
}

fn id_of(tok: &HfTokenizer, t: &serde_json::Value) -> Option<u32> {
    let s = t
        .as_str()
        .or_else(|| t.get("content").and_then(|c| c.as_str()))?;
    tok.token_to_id(s)
}

/// Pre-tokenizer regex for the known `tokenizer.ggml.pre` values.
fn pre_regex(pre: Option<&str>) -> Option<&'static str> {
    Some(match pre? {
        "qwen2" | "qwen" => {
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        }
        "gpt-2" | "default" => {
            r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?'\S)|\s+"
        }
        "llama-bpe" | "deepseek-llama" => {
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stories() -> Option<Tokenizer> {
        let p = "/tmp/stories260K.gguf";
        if !Path::new(p).exists() {
            return None;
        }
        let f = gguf::GgufFile::open(p).ok()?;
        let meta = gguf::read_tokenizer_meta(&f);
        Tokenizer::from_gguf(&meta, "stories").ok()
    }

    #[test]
    fn spm_roundtrip() {
        let Some(t) = stories() else { return };
        let ids = t
            .encode("Once upon a time, there was a little girl.", true)
            .unwrap();
        assert_eq!(ids.first(), t.bos_token_id.as_ref());
        let text = t.decode(&ids, true).unwrap();
        assert!(text.contains("Once upon a time"), "{text}");
        assert!(text.contains("little girl"), "{text}");
    }
}
