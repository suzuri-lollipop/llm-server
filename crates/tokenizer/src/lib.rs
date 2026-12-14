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
    AddedToken, DecoderWrapper, ModelWrapper, PreTokenizerWrapper, SplitDelimiterBehavior,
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
                let patterns = pre_regexes(meta.pre.as_deref()).ok_or_else(|| {
                    TokenizerError::Format(format!("unknown pre-tokenizer {:?}", meta.pre))
                })?;
                // several regexes split in turn (llama.cpp's gpt2 pre-tokenizer
                // with more than one expression); each keeps its matches
                let mut steps: Vec<PreTokenizerWrapper> = Vec::with_capacity(patterns.len() + 1);
                for pattern in patterns {
                    let split = Split::new(
                        SplitPattern::Regex(pattern.to_string()),
                        SplitDelimiterBehavior::Isolated,
                        false,
                    )
                    .map_err(|e| TokenizerError::Format(e.to_string()))?;
                    steps.push(PreTokenizerWrapper::Split(split));
                }
                steps.push(PreTokenizerWrapper::ByteLevel(ByteLevel::new(
                    false, true, false,
                )));
                let pre = Sequence::new(steps);
                let mut tok = HfTokenizer::new(ModelWrapper::BPE(bpe))
                    .with_pre_tokenizer(Some(PreTokenizerWrapper::Sequence(pre)))
                    .with_decoder(Some(DecoderWrapper::ByteLevel(ByteLevel::new(
                        false, true, false,
                    ))))
                    .clone();
                // control / user-defined tokens (`<|im_start|>`, `<|im_end|>`,
                // ...) are single ids even inside plain text, as in the
                // reference tokenizer; otherwise the model never sees them
                let special: Vec<AddedToken> = meta
                    .tokens
                    .iter()
                    .zip(&meta.token_types)
                    .filter(|(_, ty)| matches!(ty, 3 | 4))
                    .map(|(t, _)| AddedToken::from(t.clone(), true))
                    .collect();
                if !special.is_empty() {
                    tok.add_special_tokens(&special);
                }
                tok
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
        let tpl = rewrite_format_calls(&rewrite_get_calls(&rewrite_generation_tags(tpl)));
        env.add_template("chat", &tpl)
            .map_err(|e| TokenizerError::Template(e.to_string()))?;
        // `map.get(key[, default])` of HF templates, rewritten to a call
        env.add_function(
            "get",
            |v: minijinja::Value, k: minijinja::Value, default: Option<minijinja::Value>| {
                let found = k
                    .as_str()
                    .and_then(|name| v.get_attr(name).ok())
                    .filter(|x| !x.is_undefined())
                    .or_else(|| v.get_item(&k).ok().filter(|x| !x.is_undefined()));
                found
                    .or(default)
                    .unwrap_or_else(|| minijinja::Value::from(()))
            },
        );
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

/// Rewrite `expr.get(a, b)` into `get(expr, a, b)`: minijinja maps have no
/// `get` method while HF templates rely on it. The receiver is scanned back
/// over postfix tokens (names, `.name`, `[...]`, `(...)`); anything else ends
/// it, so `a.b.c.get(x)` and `(a + b).get(x)` both rewrite.
fn rewrite_get_calls(tpl: &str) -> String {
    let b = tpl.as_bytes();
    let mut out = String::with_capacity(tpl.len());
    let mut i = 0;
    while let Some(p) = tpl[i..].find(".get(") {
        let at = i + p;
        let Some(start) = postfix_start(b, at) else {
            out.push_str(&tpl[i..at + 5]);
            i = at + 5;
            continue;
        };
        out.push_str(&tpl[i..start]);
        out.push_str("get(");
        out.push_str(&tpl[start..at]);
        out.push(',');
        i = at + 5;
    }
    out.push_str(&tpl[i..]);
    out
}

/// `'a{}b'.format(X)` -> `'a' ~ X ~ 'b'` (Hunyuan's templates build their
/// special tokens with Python's `str.format`; minijinja has no method
/// `format`). Literals are in single quotes and hold exactly one `{}`.
fn rewrite_format_calls(tpl: &str) -> String {
    let mut out = String::with_capacity(tpl.len());
    let mut rest = tpl;
    while let Some(i) = rest.find(".format(") {
        let head = &rest[..i];
        // the literal closes right before `.format(`; find both quotes
        let Some(close_q) = head.rfind('\'') else {
            break;
        };
        let Some(open) = head[..close_q].rfind('\'') else {
            break;
        };
        let inner = &head[open + 1..close_q];
        if inner.contains('\'') || !inner.contains("{}") {
            out.push_str(&rest[..i + ".format(".len()]);
            rest = &rest[i + ".format(".len()..];
            continue;
        }
        let after = &rest[i + ".format(".len()..];
        let Some(close) = after.find(')') else {
            break;
        };
        let arg = after[..close].trim();
        if arg.is_empty()
            || !arg
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        {
            out.push_str(&rest[..i + ".format(".len()]);
            rest = &rest[i + ".format(".len()..];
            continue;
        }
        let (a, b) = inner.split_once("{}").unwrap_or((inner, ""));
        out.push_str(&rest[..open]);
        out.push('\'');
        out.push_str(a);
        out.push_str("' ~ ");
        out.push_str(arg);
        out.push_str(" ~ '");
        out.push_str(b);
        out.push('\'');
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    out
}

/// Start index of the postfix expression that ends at `end` (exclusive).
fn postfix_start(b: &[u8], mut end: usize) -> Option<usize> {
    loop {
        while end > 0 && b[end - 1].is_ascii_whitespace() {
            end -= 1;
        }
        match b.get(end.wrapping_sub(1)) {
            Some(b')') | Some(b']') => {
                let (open, close) = if b[end - 1] == b')' {
                    (b'(', b')')
                } else {
                    (b'[', b']')
                };
                let mut depth = 0usize;
                let mut j = end;
                while j > 0 {
                    j -= 1;
                    if b[j] == close {
                        depth += 1;
                    } else if b[j] == open {
                        depth -= 1;
                        if depth == 0 {
                            end = j;
                            break;
                        }
                    }
                }
                if depth != 0 {
                    return None;
                }
                // a name directly before the bracket is a call/index on it
                if end > 0 && (b[end - 1].is_ascii_alphanumeric() || b[end - 1] == b'_') {
                    end -= 1;
                    while end > 0 && (b[end - 1].is_ascii_alphanumeric() || b[end - 1] == b'_') {
                        end -= 1;
                    }
                }
            }
            Some(c) if c.is_ascii_alphanumeric() || *c == b'_' => {
                end -= 1;
                while end > 0 && (b[end - 1].is_ascii_alphanumeric() || b[end - 1] == b'_') {
                    end -= 1;
                }
            }
            _ => return Some(end),
        }
        // a `.` continues the chain; anything else terminates (the receiver
        // keeps its own leading whitespace)
        let mut probe = end;
        while probe > 0 && b[probe - 1].is_ascii_whitespace() {
            probe -= 1;
        }
        if probe > 0 && b[probe - 1] == b'.' {
            end = probe - 1;
            continue;
        }
        return Some(end);
    }
}

/// HF chat templates mark the assistant span with `{% generation %}` /
/// `{% endgeneration %}`, a `tokenizers` extension for training masks. The
/// span is exactly what a prompt renderer emits, so the tags become
/// `if true` / `endif` with the same whitespace-control dashes.
fn rewrite_generation_tags(tpl: &str) -> String {
    let mut out = String::with_capacity(tpl.len());
    let mut rest = tpl;
    while let Some(i) = rest.find("{%") {
        out.push_str(&rest[..i]);
        let after = &rest[i + 2..];
        let Some(j) = after.find("%}") else {
            break;
        };
        let tag = &after[..j];
        let statement = tag.trim_matches(|c: char| c == '-' || c.is_whitespace());
        let replacement = match statement {
            "generation" => Some("if true"),
            "endgeneration" => Some("endif"),
            _ => None,
        };
        match replacement {
            Some(new) => {
                let trimmed = tag.trim();
                out.push_str("{%");
                if trimmed.starts_with('-') {
                    out.push('-');
                }
                out.push(' ');
                out.push_str(new);
                out.push(' ');
                if trimmed.ends_with('-') {
                    out.push('-');
                }
                out.push_str("%}");
            }
            None => out.push_str(&rest[i..i + 2 + j + 2]),
        }
        rest = &after[j + 2..];
    }
    out.push_str(rest);
    out
}

fn id_of(tok: &HfTokenizer, t: &serde_json::Value) -> Option<u32> {
    let s = t
        .as_str()
        .or_else(|| t.get("content").and_then(|c| c.as_str()))?;
    tok.token_to_id(s)
}

/// Pre-tokenizer regex for the known `tokenizer.ggml.pre` values.
/// The regexes of a pre-tokenizer, applied to the pieces in turn.
fn pre_regexes(pre: Option<&str>) -> Option<&'static [&'static str]> {
    Some(match pre? {
        "qwen2" | "qwen" => &[
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        // Qwen3.5 / Qwen4: letters cover combining marks, contractions are
        // case-insensitive; the GGUF merges list carries one split per token
        "qwen35" | "qwen4" => &[
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        "gpt-2" | "default" => {
            &[r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?'\S)|\s+"]
        }
        "llama-bpe" | "deepseek-llama" => &[
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        // Hunyuan Hy4 (llama.cpp LLAMA_VOCAB_PRE_TYPE_HY_V4): numbers up to
        // three digits, CJK runs, then the DeepSeek-V3 pattern
        "hy_v4" => {
            return Some(&[
                r"\p{N}{1,3}",
                r"[一-龥぀-ゟ゠-ヿ]+",
                r##"[!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+|[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+| ?[\p{P}\p{S}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"##,
            ])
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
    fn get_calls_become_functions() {
        assert_eq!(
            rewrite_get_calls("{{ message.get('role') }}"),
            "{{ get(message,'role') }}"
        );
        assert_eq!(
            rewrite_get_calls("{%- if a.b.c.get('x', '') == 'y' -%}"),
            "{%- if get(a.b.c,'x', '') == 'y' -%}"
        );
        assert_eq!(
            rewrite_get_calls("{{ (a + b).get(k) }} {{ items[i].get(0) }}"),
            "{{ get((a + b),k) }} {{ get(items[i],0) }}"
        );
        assert_eq!(rewrite_get_calls("{{ x.widget(1) }}"), "{{ x.widget(1) }}");
        assert_eq!(
            rewrite_get_calls("{%- if order.pending | sort(attribute='position') -%}"),
            "{%- if order.pending | sort(attribute='position') -%}"
        );
    }

    #[test]
    fn generation_tags_become_blocks() {
        assert_eq!(
            rewrite_generation_tags("a{%- generation -%}b{%- endgeneration -%}c"),
            "a{%- if true -%}b{%- endif -%}c"
        );
        assert_eq!(
            rewrite_generation_tags("x{% generation %}y{% endgeneration %}z"),
            "x{% if true %}y{% endif %}z"
        );
        assert_eq!(
            rewrite_generation_tags("{% if x %}{% generation %}{{ v }}"),
            "{% if x %}{% if true %}{{ v }}"
        );
        assert_eq!(
            rewrite_generation_tags("no tags {%- if a -%}"),
            "no tags {%- if a -%}"
        );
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

#[cfg(test)]
mod format_rewrite_tests {
    use super::*;

    #[test]
    fn format_calls_become_concatenation() {
        let tpl = "{%- set a = '<｜hy_start{}｜>'.format(HYTK) %}\n{%- set b = 'x{}'.format(HYTK) -%}\nplain .format( text\n";
        let out = rewrite_format_calls(tpl);
        assert_eq!(
            out,
            "{%- set a = '<｜hy_start' ~ HYTK ~ '｜>' %}\n{%- set b = 'x' ~ HYTK ~ '' -%}\nplain .format( text\n"
        );
    }
}
