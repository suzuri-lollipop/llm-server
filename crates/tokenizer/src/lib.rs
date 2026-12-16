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
    pub reasoning_content: Option<String>,
}

/// Optional controls forwarded into chat templates that support thinking /
/// reasoning modes (e.g. Qwen `enable_thinking`, Hy4 `reasoning_effort`).
#[derive(Clone, Debug, Default)]
pub struct ChatTemplateOptions {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
}

/// Known special `(open, close)` think-tag pairs across reasoning models.
const THINK_TAG_PAIRS: &[(&str, &str)] = &[
    ("<think:opensource>", "</think:opensource>"),
    ("<think>", "</think>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
    ("<|channel>thought", "<channel|>"),
    ("<|content_thinking|>", "<|end_message|>"),
    ("<|begin_of_thought|>", "<|end_of_thought|>"),
];

fn is_hy4_reasoning_template(tpl: &str) -> bool {
    tpl.contains("reasoning_effort") && tpl.contains("no_think")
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

    /// If the vocabulary defines a known special `(open, close)` think-tag pair,
    /// return their token IDs. Used to separate reasoning tokens from visible
    /// content before `skip_special_tokens` strips control tokens.
    pub fn think_token_ids(&self) -> Option<(u32, u32)> {
        for &(open, close) in THINK_TAG_PAIRS {
            if let (Some(o), Some(c)) =
                (self.inner.token_to_id(open), self.inner.token_to_id(close))
            {
                return Some((o, c));
            }
        }
        None
    }

    /// Returns true when the tokenized generation prompt leaves a think block
    /// open at the end (e.g. Hy4's `<think:opensource>` or Qwen's `<think>\n`).
    /// Only trailing whitespace tokens after the open tag are skipped so a user
    /// message mentioning the literal tag cannot false-trigger thinking mode.
    pub fn prompt_starts_in_thinking(&self, prompt_tokens: &[u32]) -> bool {
        let Some((open_id, close_id)) = self.think_token_ids() else {
            return false;
        };
        for &id in prompt_tokens.iter().rev() {
            if id == open_id {
                return true;
            }
            if id == close_id {
                return false;
            }
            let piece = self.decode(&[id], false).unwrap_or_default();
            if piece.is_empty() || !piece.chars().all(char::is_whitespace) {
                return false;
            }
        }
        false
    }

    /// Advertised reasoning effort levels (OpenAI / launcher vocabulary) when
    /// the model's chat template supports explicit effort tiers.
    pub fn supported_reasoning_efforts(&self) -> Option<&'static [&'static str]> {
        let tpl = self.chat_template.as_deref()?;
        if is_hy4_reasoning_template(tpl) {
            Some(&["none", "high", "max"])
        } else {
            None
        }
    }

    /// Apply the chat template to a list of messages with default options.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String, TokenizerError> {
        self.apply_chat_template_with_options(
            messages,
            add_generation_prompt,
            &ChatTemplateOptions::default(),
        )
    }

    /// Apply the chat template to a list of messages with optional thinking controls.
    pub fn apply_chat_template_with_options(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
        opts: &ChatTemplateOptions,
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
        let hy4_tpl = is_hy4_reasoning_template(tpl);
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
            .map(|m| {
                let mut obj = serde_json::Map::new();
                obj.insert("role".into(), serde_json::Value::String(m.role.clone()));
                obj.insert("content".into(), m.content.clone());
                if let Some(r) = &m.reasoning_content {
                    if !r.is_empty() {
                        obj.insert(
                            "reasoning_content".into(),
                            serde_json::Value::String(r.clone()),
                        );
                    }
                }
                serde_json::Value::Object(obj)
            })
            .collect();
        let mut ctx = serde_json::Map::new();
        ctx.insert("messages".into(), serde_json::Value::Array(messages));
        ctx.insert(
            "add_generation_prompt".into(),
            serde_json::Value::Bool(add_generation_prompt),
        );
        ctx.insert(
            "bos_token".into(),
            serde_json::Value::String(
                self.bos_token_id
                    .map(|t| self.token_text(t))
                    .unwrap_or_default(),
            ),
        );
        ctx.insert(
            "eos_token".into(),
            serde_json::Value::String(
                self.eos_token_id
                    .map(|t| self.token_text(t))
                    .unwrap_or_default(),
            ),
        );
        ctx.insert(
            "pad_token".into(),
            serde_json::Value::String(
                self.pad_token_id
                    .map(|t| self.token_text(t))
                    .unwrap_or_default(),
            ),
        );
        if hy4_tpl {
            let mapped: Option<String> = if opts.enable_thinking == Some(false) {
                Some("no_think".to_string())
            } else if let Some(eff) = opts.reasoning_effort.as_deref() {
                let norm = eff.trim().to_ascii_lowercase();
                Some(match norm.as_str() {
                    "none" | "off" | "no_think" | "disabled" | "false" => "no_think".to_string(),
                    "max" | "xhigh" => "max".to_string(),
                    "high" | "medium" | "low" | "minimal" | "on" | "enabled" | "true" => {
                        "high".to_string()
                    }
                    _ => eff.to_string(),
                })
            } else if opts.enable_thinking == Some(true) {
                Some("high".to_string())
            } else {
                None
            };
            if let Some(val) = mapped {
                ctx.insert("reasoning_effort".into(), serde_json::Value::String(val));
            }
        } else {
            if let Some(et) = opts.enable_thinking {
                ctx.insert("enable_thinking".into(), serde_json::Value::Bool(et));
            } else if let Some(eff) = opts.reasoning_effort.as_deref() {
                if matches!(
                    eff.trim().to_ascii_lowercase().as_str(),
                    "none" | "off" | "no_think" | "disabled"
                ) {
                    ctx.insert("enable_thinking".into(), serde_json::Value::Bool(false));
                }
            }
            if let Some(eff) = &opts.reasoning_effort {
                ctx.insert(
                    "reasoning_effort".into(),
                    serde_json::Value::String(eff.clone()),
                );
            }
        }
        let ctx = serde_json::Value::Object(ctx);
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

    fn synthetic_bpe_tokenizer(extra_special: &[&str], chat_template: Option<&str>) -> Tokenizer {
        let mut tokens: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
        let mut token_types: Vec<i32> = vec![2, 3, 3];
        // Add single-byte tokens for ASCII + newlines so simple strings encode cleanly.
        for b in [
            "a", "b", "c", "h", "i", "o", "u", "s", "e", "r", "t", "n", " ", "Ċ", "H", ":",
        ] {
            tokens.push(b.into());
            token_types.push(1);
        }
        for &sp in extra_special {
            tokens.push(sp.into());
            token_types.push(4);
        }
        let meta = gguf::TokenizerMeta {
            model: "gpt2".into(),
            tokens,
            scores: Vec::new(),
            token_types,
            merges: Vec::new(),
            pre: Some("hy_v4".into()),
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            pad_token_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: chat_template.map(str::to_string),
        };
        Tokenizer::from_gguf(&meta, "synthetic").unwrap()
    }

    #[test]
    fn hy4_think_tokens_and_template_options() {
        let tpl = concat!(
            "{%- set HYTK = ':opensource' -%}",
            "{%- set think_begin = '<think{}>'.format(HYTK) -%}",
            "{%- set think_end = '</think{}>'.format(HYTK) -%}",
            "{%- if not reasoning_effort is defined -%}{%- set reasoning_effort = 'high' -%}",
            "{%- elif reasoning_effort not in ['max', 'high', 'no_think'] -%}",
            "{{- raise_exception('bad effort: ' ~ reasoning_effort) -}}{%- endif -%}",
            "mode:{{ reasoning_effort }}|",
            "{%- for m in messages -%}{{ m.role }}:{{ m.content }}",
            "{%- if m.reasoning_content is defined -%}[R:{{ m.reasoning_content }}]{%- endif -%}|",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}",
            "{%- if reasoning_effort == 'no_think' -%}{{ think_begin }}{{ think_end }}",
            "{%- else -%}{{ think_begin }}{%- endif -%}",
            "{%- endif -%}",
        );
        let tok =
            synthetic_bpe_tokenizer(&["<think:opensource>", "</think:opensource>"], Some(tpl));
        let (open_id, close_id) = tok.think_token_ids().expect("Hy4 think pair detected");
        assert_ne!(open_id, close_id);
        assert_eq!(
            tok.supported_reasoning_efforts(),
            Some(&["none", "high", "max"][..])
        );

        let msgs = [ChatMessage {
            role: "user".into(),
            content: serde_json::Value::String("hi".into()),
            reasoning_content: None,
        }];

        // Default -> high -> ends with open <think:opensource>
        let p_def = tok.apply_chat_template(&msgs, true).unwrap();
        assert!(p_def.starts_with("mode:high|"), "{p_def}");
        assert!(p_def.ends_with("<think:opensource>"), "{p_def}");
        let ids_def = tok.encode(&p_def, false).unwrap();
        assert!(tok.prompt_starts_in_thinking(&ids_def));

        // Playground "off" sends enable_thinking=false + reasoning_effort="none"
        let p_off = tok
            .apply_chat_template_with_options(
                &msgs,
                true,
                &ChatTemplateOptions {
                    enable_thinking: Some(false),
                    reasoning_effort: Some("none".into()),
                },
            )
            .unwrap();
        assert!(p_off.starts_with("mode:no_think|"), "{p_off}");
        assert!(
            p_off.ends_with("<think:opensource></think:opensource>"),
            "{p_off}"
        );
        let ids_off = tok.encode(&p_off, false).unwrap();
        assert!(!tok.prompt_starts_in_thinking(&ids_off));

        // Playground "max" sends enable_thinking=true + reasoning_effort="max"
        let p_max = tok
            .apply_chat_template_with_options(
                &msgs,
                true,
                &ChatTemplateOptions {
                    enable_thinking: Some(true),
                    reasoning_effort: Some("max".into()),
                },
            )
            .unwrap();
        assert!(p_max.starts_with("mode:max|"), "{p_max}");
        assert!(p_max.ends_with("<think:opensource>"), "{p_max}");

        // Invalid effort fails closed via raise_exception
        let err = tok.apply_chat_template_with_options(
            &msgs,
            true,
            &ChatTemplateOptions {
                enable_thinking: None,
                reasoning_effort: Some("invalid_level".into()),
            },
        );
        assert!(err.is_err());

        // Assistant reasoning_content propagates into template context
        let multi = [
            ChatMessage {
                role: "user".into(),
                content: serde_json::Value::String("hi".into()),
                reasoning_content: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: serde_json::Value::String("a".into()),
                reasoning_content: Some("b".into()),
            },
        ];
        let p_hist = tok.apply_chat_template(&multi, false).unwrap();
        assert!(p_hist.contains("assistant:a[R:b]|"), "{p_hist}");
    }

    #[test]
    fn qwen_think_prompt_whitespace_and_user_mention_guard() {
        let tpl = concat!(
            "{%- for m in messages -%}{{ m.role }}:{{ m.content }}\n{%- endfor -%}",
            "{%- if add_generation_prompt -%}assistant:\n",
            "{%- if enable_thinking is defined and not enable_thinking -%}",
            "<think>\n</think>\n",
            "{%- else -%}<think>\n{%- endif -%}{%- endif -%}",
        );
        let tok = synthetic_bpe_tokenizer(&["<think>", "</think>"], Some(tpl));
        assert!(tok.think_token_ids().is_some());
        assert_eq!(tok.supported_reasoning_efforts(), None);

        let msgs = [ChatMessage {
            role: "user".into(),
            content: serde_json::Value::String("hi".into()),
            reasoning_content: None,
        }];
        let p_on = tok
            .apply_chat_template_with_options(
                &msgs,
                true,
                &ChatTemplateOptions {
                    enable_thinking: Some(true),
                    reasoning_effort: None,
                },
            )
            .unwrap();
        assert!(tok.prompt_starts_in_thinking(&tok.encode(&p_on, false).unwrap()));

        let p_off = tok
            .apply_chat_template_with_options(
                &msgs,
                true,
                &ChatTemplateOptions {
                    enable_thinking: Some(false),
                    reasoning_effort: None,
                },
            )
            .unwrap();
        assert!(!tok.prompt_starts_in_thinking(&tok.encode(&p_off, false).unwrap()));

        // A user mentioning `<think>` followed by a non-thinking assistant prefix must NOT start in thinking.
        let ids_user_mention = tok.encode("user:<think> assistant:", false).unwrap();
        assert!(!tok.prompt_starts_in_thinking(&ids_user_mention));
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
