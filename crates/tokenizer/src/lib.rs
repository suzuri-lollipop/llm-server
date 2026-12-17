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
    compiled_chat: Option<(
        String,
        std::result::Result<minijinja::Environment<'static>, String>,
    )>,
}

/// A chat message in the OpenAI / Anthropic sense.
#[derive(Clone, Debug)]
pub struct ChatMessage {
    pub role: String,
    pub content: serde_json::Value,
}

/// Optional chat-template rendering inputs (tools, thinking mode, extra kwargs).
#[derive(Clone, Debug, Default)]
pub struct ChatTemplateOptions {
    pub add_generation_prompt: bool,
    pub tools: Option<Vec<serde_json::Value>>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<String>,
    pub preserved_thinking: Option<bool>,
    pub extra_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
}

/// Structural tag dialect detected from the model's chat template.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ChatDialect {
    /// Tencent Hy4-flash (`<think{suffix}>`, `</think{suffix}>`, `<tool_calls{suffix}>`, ...).
    Hy4Flash { suffix: String },
    /// Standard `<think>`/`</think>` and `<tool_call>`/`</tool_call>` (Qwen4/Qwen3/DeepSeek/generic).
    Standard,
}

impl ChatDialect {
    pub fn think_open(&self) -> String {
        match self {
            ChatDialect::Hy4Flash { suffix } => format!("<think{suffix}>"),
            ChatDialect::Standard => "<think>".into(),
        }
    }

    pub fn think_close(&self) -> String {
        match self {
            ChatDialect::Hy4Flash { suffix } => format!("</think{suffix}>"),
            ChatDialect::Standard => "</think>".into(),
        }
    }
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
        let compiled_chat = chat_template
            .as_deref()
            .map(|tpl| (tpl.to_string(), compile_chat_env(tpl)));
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
            compiled_chat,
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
        let compiled_chat = meta
            .chat_template
            .as_deref()
            .map(|tpl| (tpl.to_string(), compile_chat_env(tpl)));
        Ok(Self {
            inner: inner.into(),
            bos_token_id: meta.bos_token_id,
            eos_token_id: meta.eos_token_id,
            pad_token_id: meta.pad_token_id,
            add_bos: meta.add_bos,
            chat_template: meta.chat_template.clone(),
            model_name: model_name.to_string(),
            compiled_chat,
        })
    }

    /// Replace the chat template and precompile its Jinja environment.
    pub fn set_chat_template(&mut self, tpl: Option<String>) {
        self.compiled_chat = tpl.as_deref().map(|s| (s.to_string(), compile_chat_env(s)));
        self.chat_template = tpl;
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

    /// Detect the structural tag dialect from the model's chat template.
    pub fn chat_dialect(&self) -> ChatDialect {
        let Some(tpl) = &self.chat_template else {
            return ChatDialect::Standard;
        };
        if let Some(suffix) = extract_hy4_suffix(tpl) {
            return ChatDialect::Hy4Flash { suffix };
        }
        if tpl.contains("<｜hy_start") || tpl.contains("<think:opensource>") {
            return ChatDialect::Hy4Flash {
                suffix: ":opensource".into(),
            };
        }
        ChatDialect::Standard
    }

    /// Supported `reasoning_effort` values advertised by `/v1/models` when the
    /// chat template accepts effort tiers.
    pub fn supported_reasoning_efforts(&self) -> Option<&'static [&'static str]> {
        let tpl = self.chat_template.as_deref()?;
        if matches!(self.chat_dialect(), ChatDialect::Hy4Flash { .. })
            || (tpl.contains("reasoning_effort") && tpl.contains("no_think"))
        {
            return Some(&["none", "high", "max"]);
        }
        if tpl.contains("'xhigh'") && tpl.contains("'off'") {
            return Some(&["off", "low", "medium", "high", "xhigh"]);
        }
        None
    }

    /// True when the rendered prompt ends with an open thinking tag (so model
    /// generation begins inside reasoning rather than final content).
    pub fn prompt_opens_thinking(&self, rendered_prompt: &str) -> bool {
        let trimmed = rendered_prompt.trim_end();
        let dialect = self.chat_dialect();
        if trimmed.ends_with(&dialect.think_open()) {
            return true;
        }
        if matches!(dialect, ChatDialect::Standard) {
            const EXTRA_OPEN_TAGS: &[&str] = &[
                "<thought>",
                "<|thought|>",
                "<|channel>thought",
                "<|content_thinking|>",
                "<|begin_of_thought|>",
            ];
            return EXTRA_OPEN_TAGS.iter().any(|tag| trimmed.ends_with(tag));
        }
        false
    }

    /// Apply the chat template to a list of messages.
    pub fn apply_chat_template(
        &self,
        messages: &[ChatMessage],
        add_generation_prompt: bool,
    ) -> Result<String, TokenizerError> {
        let raw: Vec<serde_json::Value> = messages
            .iter()
            .map(|m| serde_json::json!({ "role": m.role, "content": m.content }))
            .collect();
        self.apply_chat_template_with_options(
            &raw,
            &ChatTemplateOptions {
                add_generation_prompt,
                ..Default::default()
            },
        )
    }

    /// Apply the chat template with full OpenAI/Anthropic message JSON objects
    /// (including `tool_calls`, `tool_call_id`, `reasoning_content`), `tools`,
    /// `reasoning_effort`, `enable_thinking`, and extra template kwargs.
    pub fn apply_chat_template_with_options(
        &self,
        messages: &[serde_json::Value],
        options: &ChatTemplateOptions,
    ) -> Result<String, TokenizerError> {
        let Some(tpl) = &self.chat_template else {
            // minimal fallback that works for most chat models
            let mut out = String::new();
            for m in messages {
                let role = m.get("role").and_then(|v| v.as_str()).unwrap_or("user");
                let content = m.get("content").and_then(|v| v.as_str()).unwrap_or("");
                out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
            }
            if options.add_generation_prompt {
                out.push_str("<|im_start|>assistant\n");
            }
            return Ok(out);
        };
        let fallback_env;
        let env: &minijinja::Environment<'static> = match &self.compiled_chat {
            Some((src, Ok(e))) if src == tpl => e,
            Some((src, Err(err))) if src == tpl => {
                return Err(TokenizerError::Template(err.clone()));
            }
            _ => {
                fallback_env = compile_chat_env(tpl).map_err(TokenizerError::Template)?;
                &fallback_env
            }
        };

        let normalized_messages: Vec<serde_json::Value> =
            messages.iter().map(normalize_template_message).collect();
        let mut ctx_map = serde_json::Map::new();
        ctx_map.insert(
            "messages".into(),
            serde_json::Value::Array(normalized_messages),
        );
        ctx_map.insert(
            "add_generation_prompt".into(),
            serde_json::Value::Bool(options.add_generation_prompt),
        );
        ctx_map.insert(
            "bos_token".into(),
            serde_json::Value::String(
                self.bos_token_id
                    .map(|t| self.token_text(t))
                    .unwrap_or_default(),
            ),
        );
        ctx_map.insert(
            "eos_token".into(),
            serde_json::Value::String(
                self.eos_token_id
                    .map(|t| self.token_text(t))
                    .unwrap_or_default(),
            ),
        );
        ctx_map.insert(
            "pad_token".into(),
            serde_json::Value::String(
                self.pad_token_id
                    .map(|t| self.token_text(t))
                    .unwrap_or_default(),
            ),
        );
        if let Some(tools) = &options.tools {
            if !tools.is_empty() {
                ctx_map.insert("tools".into(), serde_json::Value::Array(tools.clone()));
            }
        }

        let dialect = self.chat_dialect();
        let extra_enable_thinking = options
            .extra_kwargs
            .as_ref()
            .and_then(|m| m.get("enable_thinking"))
            .and_then(|v| v.as_bool());
        let extra_reasoning_effort = options
            .extra_kwargs
            .as_ref()
            .and_then(|m| m.get("reasoning_effort"))
            .and_then(|v| v.as_str());
        let eff_enable_thinking = options.enable_thinking.or(extra_enable_thinking);
        let eff_reasoning_effort = options
            .reasoning_effort
            .as_deref()
            .or(extra_reasoning_effort);
        let mut normalized_effort_from_extra = false;
        let mut normalized_thinking_from_extra = false;

        match dialect {
            ChatDialect::Hy4Flash { .. } => {
                // Hy4-flash expects `reasoning_effort` in {"no_think", "high", "max"}
                // and `preserved_thinking` (bool). Explicit `enable_thinking: false`
                // takes precedence over `reasoning_effort` so Playground "off" always
                // maps cleanly to `no_think`.
                let eff = if eff_enable_thinking == Some(false) {
                    Some("no_think".to_string())
                } else if let Some(e) = eff_reasoning_effort {
                    let trimmed = e.trim();
                    Some(match trimmed.to_ascii_lowercase().as_str() {
                        "none" | "off" | "no_think" | "disabled" | "false" => {
                            "no_think".to_string()
                        }
                        "max" | "xhigh" => "max".to_string(),
                        "low" | "medium" | "high" | "minimal" | "on" | "enabled" | "true" => {
                            "high".to_string()
                        }
                        _ => trimmed.to_string(),
                    })
                } else if eff_enable_thinking == Some(true) {
                    Some("high".to_string())
                } else {
                    None
                };
                if let Some(e) = eff {
                    ctx_map.insert("reasoning_effort".into(), serde_json::Value::String(e));
                }
                normalized_effort_from_extra = true;
                normalized_thinking_from_extra = true;
                if let Some(p) = options.preserved_thinking {
                    ctx_map.insert("preserved_thinking".into(), serde_json::Value::Bool(p));
                }
            }
            ChatDialect::Standard => {
                let qwen4_efforts = tpl.contains("'xhigh'") && tpl.contains("'off'");
                let dsv41_efforts = tpl.contains("｜DSML｜") && tpl.contains("effort_map");
                if let Some(en) = eff_enable_thinking {
                    ctx_map.insert("enable_thinking".into(), serde_json::Value::Bool(en));
                    normalized_thinking_from_extra = true;
                }
                if let Some(e) = eff_reasoning_effort {
                    let trimmed = e.trim();
                    let lower = trimmed.to_ascii_lowercase();
                    let is_off = matches!(
                        lower.as_str(),
                        "none" | "off" | "no_think" | "disabled" | "false"
                    );
                    if !qwen4_efforts && eff_enable_thinking.is_none() && is_off {
                        ctx_map.insert("enable_thinking".into(), serde_json::Value::Bool(false));
                    }
                    let mapped = if qwen4_efforts {
                        match lower.as_str() {
                            "none" | "off" | "no_think" | "disabled" | "false" => "off".to_string(),
                            "max" | "xhigh" => "xhigh".to_string(),
                            "low" | "minimal" => "low".to_string(),
                            "medium" | "high" | "on" | "enabled" | "true" => "high".to_string(),
                            _ => trimmed.to_string(),
                        }
                    } else if dsv41_efforts {
                        match lower.as_str() {
                            "none" | "off" | "no_think" | "disabled" | "false" => {
                                "none".to_string()
                            }
                            "on" | "enabled" | "true" => "high".to_string(),
                            _ => lower,
                        }
                    } else {
                        trimmed.to_string()
                    };
                    // Avoid conflicting settings when enable_thinking=false
                    if eff_enable_thinking != Some(false) || mapped == "off" {
                        ctx_map
                            .insert("reasoning_effort".into(), serde_json::Value::String(mapped));
                    }
                    normalized_effort_from_extra = true;
                }
                if let Some(p) = options.preserved_thinking {
                    ctx_map.insert("preserve_thinking".into(), serde_json::Value::Bool(p));
                    ctx_map.insert("preserved_thinking".into(), serde_json::Value::Bool(p));
                }
            }
        }
        // Apply remaining caller-supplied `chat_template_kwargs` without clobbering
        // already dialect-normalized `enable_thinking` / `reasoning_effort` keys.
        if let Some(extra) = &options.extra_kwargs {
            for (k, v) in extra {
                if k == "enable_thinking" && normalized_thinking_from_extra && v.is_boolean() {
                    continue;
                }
                if k == "reasoning_effort" && normalized_effort_from_extra && v.is_string() {
                    continue;
                }
                ctx_map.insert(k.clone(), v.clone());
            }
        }
        let ctx = serde_json::Value::Object(ctx_map);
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

fn compile_chat_env(tpl: &str) -> std::result::Result<minijinja::Environment<'static>, String> {
    let mut env = minijinja::Environment::new();
    let tpl_rewritten = rewrite_dict_unpack(&rewrite_format_calls(&rewrite_get_calls(
        &rewrite_generation_tags(tpl),
    )));
    env.add_template_owned("chat".to_string(), tpl_rewritten)
        .map_err(|e| e.to_string())?;
    // Python-compatible `dict([base, extra_map, ...], **kwargs)` for HF templates
    // (e.g. DeepSeek-V4.1 `dict(prev, content_blocks=...)` and `dict(d, **{k: v})`).
    env.add_function(
        "dict",
        |args: minijinja::value::Rest<minijinja::Value>| -> minijinja::Value {
            let mut map = std::collections::BTreeMap::<String, minijinja::Value>::new();
            for arg in args.0 {
                if let Ok(iter) = arg.try_iter() {
                    for k in iter {
                        if let Some(ks) = k.as_str() {
                            if let Ok(v) = arg.get_item(&k) {
                                map.insert(ks.to_string(), v);
                            }
                        }
                    }
                }
            }
            minijinja::Value::from(map)
        },
    );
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
    // Override `tojson` so HF templates using `tojson(ensure_ascii=False)` or
    // `tojson(indent=2)` render cleanly instead of failing on unknown kwargs.
    env.add_filter(
        "tojson",
        |val: minijinja::Value,
         kwargs: minijinja::value::Kwargs|
         -> Result<String, minijinja::Error> {
            let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii").ok().flatten();
            let indent: Option<minijinja::Value> = kwargs.get("indent").ok().flatten();
            let json_val = serde_json::to_value(&val).map_err(|e| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
            })?;
            let pretty = match indent {
                Some(v) if v.is_true() => true,
                Some(v) if v.as_i64().is_some_and(|n| n > 0) => true,
                _ => false,
            };
            let mut s = if pretty {
                serde_json::to_string_pretty(&json_val)
            } else {
                serde_json::to_string(&json_val)
            }
            .map_err(|e| {
                minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, e.to_string())
            })?;
            if ensure_ascii == Some(true) {
                s = escape_json_non_ascii(&s);
            }
            Ok(s)
        },
    );
    // Python dict & string method compatibility for Jinja2 HF templates.
    env.set_unknown_method_callback(|_state, value, method, args| {
        use minijinja::{Error, ErrorKind, Value};
        match value.kind() {
            minijinja::value::ValueKind::Map => match method {
                "items" => {
                    let mut out = Vec::new();
                    if let Ok(iter) = value.try_iter() {
                        for k in iter {
                            let v = value.get_item(&k).unwrap_or(Value::UNDEFINED);
                            out.push(Value::from(vec![k, v]));
                        }
                    }
                    Ok(Value::from(out))
                }
                "keys" => {
                    let out: Vec<Value> =
                        value.try_iter().map(|it| it.collect()).unwrap_or_default();
                    Ok(Value::from(out))
                }
                "values" => {
                    let mut out = Vec::new();
                    if let Ok(iter) = value.try_iter() {
                        for k in iter {
                            out.push(value.get_item(&k).unwrap_or(Value::UNDEFINED));
                        }
                    }
                    Ok(Value::from(out))
                }
                "get" => {
                    let k = args.first().cloned().unwrap_or(Value::UNDEFINED);
                    let default = args.get(1).cloned().unwrap_or_else(|| Value::from(()));
                    let found = k
                        .as_str()
                        .and_then(|name| value.get_attr(name).ok())
                        .filter(|x| !x.is_undefined())
                        .or_else(|| value.get_item(&k).ok().filter(|x| !x.is_undefined()));
                    Ok(found.unwrap_or(default))
                }
                _ => Err(Error::from(ErrorKind::UnknownMethod)),
            },
            minijinja::value::ValueKind::String => {
                let s = value.as_str().unwrap_or("");
                match method {
                    "strip" => {
                        let res = match args.first().and_then(|a| a.as_str()) {
                            Some(chars) => s.trim_matches(|c| chars.contains(c)),
                            None => s.trim(),
                        };
                        Ok(Value::from(res))
                    }
                    "lstrip" => {
                        let res = match args.first().and_then(|a| a.as_str()) {
                            Some(chars) => s.trim_start_matches(|c| chars.contains(c)),
                            None => s.trim_start(),
                        };
                        Ok(Value::from(res))
                    }
                    "rstrip" => {
                        let res = match args.first().and_then(|a| a.as_str()) {
                            Some(chars) => s.trim_end_matches(|c| chars.contains(c)),
                            None => s.trim_end(),
                        };
                        Ok(Value::from(res))
                    }
                    "startswith" => {
                        let pat = args.first().cloned().unwrap_or(Value::UNDEFINED);
                        let matched = if let Some(p) = pat.as_str() {
                            s.starts_with(p)
                        } else if let Ok(iter) = pat.try_iter() {
                            iter.filter_map(|x| x.as_str().map(str::to_string))
                                .any(|p| s.starts_with(&p))
                        } else {
                            false
                        };
                        Ok(Value::from(matched))
                    }
                    "endswith" => {
                        let pat = args.first().cloned().unwrap_or(Value::UNDEFINED);
                        let matched = if let Some(p) = pat.as_str() {
                            s.ends_with(p)
                        } else if let Ok(iter) = pat.try_iter() {
                            iter.filter_map(|x| x.as_str().map(str::to_string))
                                .any(|p| s.ends_with(&p))
                        } else {
                            false
                        };
                        Ok(Value::from(matched))
                    }
                    "split" => {
                        let maxsplit = args.get(1).and_then(|a| a.as_i64());
                        let parts: Vec<String> = match args.first().and_then(|a| a.as_str()) {
                            Some(sep) => match maxsplit {
                                Some(n) if n >= 0 => {
                                    s.splitn(n as usize + 1, sep).map(str::to_string).collect()
                                }
                                _ => s.split(sep).map(str::to_string).collect(),
                            },
                            None => s.split_whitespace().map(str::to_string).collect(),
                        };
                        Ok(Value::from(parts))
                    }
                    "replace" => {
                        let from = args.first().and_then(|a| a.as_str()).unwrap_or("");
                        let to = args.get(1).and_then(|a| a.as_str()).unwrap_or("");
                        Ok(Value::from(s.replace(from, to)))
                    }
                    "lower" => Ok(Value::from(s.to_lowercase())),
                    "upper" => Ok(Value::from(s.to_uppercase())),
                    "format" => {
                        let mut out = String::with_capacity(s.len());
                        let mut rest = s;
                        let mut idx = 0usize;
                        while let Some(pos) = rest.find("{}") {
                            out.push_str(&rest[..pos]);
                            if let Some(arg) = args.get(idx) {
                                out.push_str(&arg.to_string());
                            }
                            idx += 1;
                            rest = &rest[pos + 2..];
                        }
                        out.push_str(rest);
                        Ok(Value::from(out))
                    }
                    _ => Err(Error::from(ErrorKind::UnknownMethod)),
                }
            }
            _ => Err(Error::from(ErrorKind::UnknownMethod)),
        }
    });
    Ok(env)
}

/// Extract Hy4-flash's `HYTK` token suffix from `{%- set HYTK = ':opensource' %}`.
fn extract_hy4_suffix(tpl: &str) -> Option<String> {
    let idx = tpl.find("set HYTK")?;
    let after = &tpl[idx + "set HYTK".len()..];
    let eq = after.find('=')?;
    let val = after[eq + 1..].trim_start();
    let quote = val.chars().next()?;
    if quote != '\'' && quote != '"' {
        return None;
    }
    let rest = &val[1..];
    let end = rest.find(quote)?;
    Some(rest[..end].to_string())
}

/// Normalize a chat message before passing it into HF/Hy4/Qwen4 Jinja templates:
/// OpenAI passes `tool_calls[].function.arguments` as a JSON string, whereas
/// Jinja templates iterate `arguments.items()` expecting a JSON object.
fn normalize_template_message(msg: &serde_json::Value) -> serde_json::Value {
    let Some(obj) = msg.as_object() else {
        return msg.clone();
    };
    let mut out = obj.clone();
    // Accept OpenAI-compatible `reasoning` alias when `reasoning_content` is omitted.
    if !out.contains_key("reasoning_content") {
        if let Some(r) = out.get("reasoning").and_then(|v| v.as_str()) {
            out.insert(
                "reasoning_content".into(),
                serde_json::Value::String(r.to_string()),
            );
        }
    }
    if let Some(tcs) = out.get_mut("tool_calls").and_then(|v| v.as_array_mut()) {
        for tc in tcs {
            if let Some(tc_obj) = tc.as_object_mut() {
                if let Some(func) = tc_obj.get_mut("function").and_then(|v| v.as_object_mut()) {
                    if let Some(serde_json::Value::String(s)) = func.get("arguments") {
                        if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s) {
                            if parsed.is_object() {
                                func.insert("arguments".into(), parsed);
                            }
                        } else if s.trim().is_empty() {
                            func.insert(
                                "arguments".into(),
                                serde_json::Value::Object(serde_json::Map::new()),
                            );
                        }
                    }
                } else if let Some(serde_json::Value::String(s)) = tc_obj.get("arguments") {
                    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(s) {
                        if parsed.is_object() {
                            tc_obj.insert("arguments".into(), parsed);
                        }
                    }
                }
            }
        }
    }
    serde_json::Value::Object(out)
}

/// Escape non-ASCII characters in a JSON string as `\uXXXX` (for `tojson(ensure_ascii=True)`).
fn escape_json_non_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch.is_ascii() {
            out.push(ch);
        } else {
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf) {
                out.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    out
}

/// Rewrite `expr.get(a, b)` into `get(expr, a, b)`: minijinja maps have no
/// `get` method while HF templates rely on it. The receiver is scanned back
/// over postfix tokens (names, `.name`, `[...]`, `(...)`); anything else ends
/// it, so `a.b.c.get(x)`, `(a + b).get(x)`, and chained `a.get(x).get(y)` all
/// rewrite cleanly without panicking.
fn rewrite_get_calls(tpl: &str) -> String {
    let mut cur = tpl.to_string();
    let mut search_from = 0usize;
    while let Some(p) = cur[search_from..].find(".get(") {
        let at = search_from + p;
        let Some(start) = postfix_start(cur.as_bytes(), at) else {
            search_from = at + 5;
            continue;
        };
        let recv = cur[start..at].to_string();
        let replacement = format!("get({recv},");
        cur.replace_range(start..at + 5, &replacement);
        search_from = start + replacement.len();
    }
    cur
}

/// Rewrite Python `dict(base, **{expr})` kwargs-unpacking into `dict(base, {expr})`
/// since minijinja's Jinja2 parser does not accept `**` splats in call arguments,
/// and our `dict(...)` function merges all positional mapping arguments left-to-right.
fn rewrite_dict_unpack(tpl: &str) -> String {
    tpl.replace(", **", ", ")
}

/// `'a{}b'.format(X)` -> `'a' ~ X ~ 'b'` (Hunyuan's templates build their
/// special tokens with Python's `str.format`; minijinja has no method
/// `format`). Literals are in single quotes and hold exactly one `{}`.
fn rewrite_format_calls(tpl: &str) -> String {
    let mut out = String::with_capacity(tpl.len());
    let mut rest = tpl;
    while let Some(i) = rest.find(".format(") {
        let head = &rest[..i];
        // the literal closes right before `.format(`; verify adjacency before finding open quote
        let trimmed_head = head.trim_end_matches(|c: char| c.is_ascii_whitespace());
        if !trimmed_head.ends_with('\'') {
            out.push_str(&rest[..i + ".format(".len()]);
            rest = &rest[i + ".format(".len()..];
            continue;
        }
        let close_q = trimmed_head.len() - 1;
        let Some(open) = head[..close_q].rfind('\'') else {
            out.push_str(&rest[..i + ".format(".len()]);
            rest = &rest[i + ".format(".len()..];
            continue;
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
    Some(match pre.unwrap_or("default") {
        "qwen2" | "qwen" => &[
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        // Qwen3.5 / Qwen4: letters cover combining marks, contractions are
        // case-insensitive; the GGUF merges list carries one split per token
        "qwen35" | "qwen4" => &[
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        "gpt-2" | "gpt2" | "default" => {
            &[r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"]
        }
        "llama-bpe" | "deepseek-llama" => &[
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
        ],
        // Hunyuan Hy4 (LLAMA_VOCAB_PRE_TYPE_HY_V4) & DeepSeek-V4.1 (LLAMA_VOCAB_PRE_TYPE_JOYAI_LLM):
        // numbers up to three digits, CJK runs, then the DeepSeek-V3 pattern
        "hy_v4" | "joyai-llm" | "deepseek-v3" => {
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

    fn dummy_tokenizer(chat_template: Option<String>) -> Tokenizer {
        let mut vocab = ahash::AHashMap::new();
        vocab.insert("<unk>".to_string(), 0u32);
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .unk_token("<unk>".into())
            .build()
            .unwrap();
        let mut tok = Tokenizer {
            inner: HfTokenizer::new(ModelWrapper::BPE(bpe)),
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
            add_bos: false,
            chat_template: None,
            model_name: "test".into(),
            compiled_chat: None,
        };
        tok.set_chat_template(chat_template);
        tok
    }

    #[test]
    fn hy4_template_tools_and_reasoning_modes() {
        let tpl = r#"{%- set HYTK = ':opensource' %}
{%- set think_begin = '<think{}>'.format(HYTK) %}
{%- set think_end = '</think{}>'.format(HYTK) %}
{%- if not reasoning_effort is defined %}{%- set reasoning_effort = 'high' %}{%- endif %}
{%- macro tool_to_json(tool) -%}{{- '{' -}}{%- for k, v in tool.items() -%}{%- if not loop.first %}, {% endif -%}{{- '"' ~ k ~ '": ' ~ (v | tojson(ensure_ascii=False)) -}}{%- endfor -%}{{- '}' -}}{%- endmacro -%}
{%- if tools -%}<tools>{%- for t in tools -%}{{- tool_to_json(t['function']) -}}{%- endfor -%}</tools>{%- endif -%}
{%- for m in messages -%}
{%- if m['role'] == 'assistant' and m['tool_calls'] is defined and m['tool_calls'] -%}
{%- for tc in m['tool_calls'] -%}{{- tc['function']['name'] -}}{%- for k, v in tc['function']['arguments'].items() -%}|{{ k }}={{ v }}{%- endfor -%}{%- endfor -%}
{%- else -%}[{{ m['role'] }}:{{ m['content'] }}]{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
{%- if reasoning_effort == 'no_think' -%}{{- think_begin ~ think_end -}}{%- else -%}{{- think_begin -}}{%- endif -%}
{%- endif -%}"#;
        let tok = dummy_tokenizer(Some(tpl.to_string()));
        assert_eq!(
            tok.chat_dialect(),
            ChatDialect::Hy4Flash {
                suffix: ":opensource".into()
            }
        );

        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "東京の天気",
                "parameters": {"type": "object"}
            }
        })];
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "hi"}),
            serde_json::json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\": \"Tokyo\"}"}
                }]
            }),
            serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "sunny"}),
        ];

        // Default thinking on: opens <think:opensource>, renders Japanese tool description cleanly,
        // and parses stringified JSON tool_call arguments into a map for `.items()`.
        let rendered = tok
            .apply_chat_template_with_options(
                &msgs,
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    tools: Some(tools.clone()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(rendered.contains("東京の天気"), "{rendered}");
        assert!(rendered.contains("get_weather|city=Tokyo"), "{rendered}");
        assert!(tok.prompt_opens_thinking(&rendered), "{rendered}");

        // enable_thinking = false translates to reasoning_effort = "no_think" -> closes think tag
        let no_think = tok
            .apply_chat_template_with_options(
                &msgs,
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    tools: Some(tools),
                    enable_thinking: Some(false),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(
            no_think.ends_with("<think:opensource></think:opensource>"),
            "{no_think}"
        );
        assert!(!tok.prompt_opens_thinking(&no_think), "{no_think}");
    }

    #[test]
    fn real_hy4_and_qwen4_templates_render_with_tools_and_reasoning() {
        // 1) Test against real Hy4-flash chat_template.jinja from .basalt pack if present.
        let basalt_paths = [
            "/home/suzuri/projects/llm-launcher/module/basalt/models/Hy4-flash-NVFP4.basalt",
            "models/Hy4-flash-NVFP4.basalt",
        ];
        if let Some(p) = basalt_paths.iter().find(|p| Path::new(p).exists()) {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = std::fs::File::open(p).unwrap();
            let mut hdr = vec![0u8; 65536];
            f.read_exact(&mut hdr).unwrap();
            let n_sec = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
            let mut tpl_str = None;
            for i in 0..n_sec {
                let at = 64 + i * 128;
                let name = std::str::from_utf8(&hdr[at..at + 64])
                    .unwrap_or("")
                    .trim_end_matches('\0');
                if name == "tokenizer/chat_template.jinja" {
                    let off = u64::from_le_bytes(hdr[at + 64..at + 72].try_into().unwrap());
                    let sz = u64::from_le_bytes(hdr[at + 72..at + 80].try_into().unwrap()) as usize;
                    f.seek(SeekFrom::Start(off)).unwrap();
                    let mut buf = vec![0u8; sz];
                    f.read_exact(&mut buf).unwrap();
                    tpl_str = Some(String::from_utf8(buf).unwrap());
                    break;
                }
            }
            if let Some(tpl) = tpl_str {
                let tok = dummy_tokenizer(Some(tpl));
                assert_eq!(
                    tok.chat_dialect(),
                    ChatDialect::Hy4Flash {
                        suffix: ":opensource".into()
                    }
                );
                let tools = vec![serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "天気を取得する",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"]
                        }
                    }
                })];
                let msgs = vec![
                    serde_json::json!({"role": "system", "content": "Be helpful."}),
                    serde_json::json!({"role": "user", "content": "Tokyo weather?"}),
                    serde_json::json!({
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "Need weather tool",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": "{\"city\": \"Tokyo\"}"}
                        }]
                    }),
                    serde_json::json!({"role": "tool", "tool_call_id": "call_1", "content": "22C sunny"}),
                ];
                let rendered = tok
                    .apply_chat_template_with_options(
                        &msgs,
                        &ChatTemplateOptions {
                            add_generation_prompt: true,
                            tools: Some(tools.clone()),
                            ..Default::default()
                        },
                    )
                    .expect("real hy4 template render with tools");
                assert!(
                    rendered.contains("<｜hy_start:opensource｜>system"),
                    "{rendered}"
                );
                assert!(rendered.contains("天気を取得する"), "{rendered}");
                assert!(
                    rendered.contains("<tool_call:opensource>get_weather"),
                    "{rendered}"
                );
                assert!(
                    rendered.contains("<arg_key:opensource>city</arg_key:opensource>"),
                    "{rendered}"
                );
                assert!(
                    rendered.contains("<arg_value:opensource>Tokyo</arg_value:opensource>"),
                    "{rendered}"
                );
                assert!(
                    rendered
                        .contains("<tool_response:opensource>22C sunny</tool_response:opensource>"),
                    "{rendered}"
                );
                assert!(tok.prompt_opens_thinking(&rendered), "{rendered}");

                let no_think = tok
                    .apply_chat_template_with_options(
                        &msgs,
                        &ChatTemplateOptions {
                            add_generation_prompt: true,
                            tools: Some(tools),
                            enable_thinking: Some(false),
                            ..Default::default()
                        },
                    )
                    .expect("real hy4 template render no_think");
                assert!(no_think.contains("reasoning_effort:no_think"), "{no_think}");
                assert!(!tok.prompt_opens_thinking(&no_think), "{no_think}");
            }
        }
        // 2) Test against real Qwen4 chat_template.jinja if present.
        let qwen_tpl_path = Path::new("../../models/inspect/chat_template.jinja");
        if qwen_tpl_path.exists() {
            let tpl = std::fs::read_to_string(qwen_tpl_path).unwrap();
            let tok = dummy_tokenizer(Some(tpl));
            assert_eq!(tok.chat_dialect(), ChatDialect::Standard);
            let tools = vec![serde_json::json!({
                "type": "function",
                "function": {"name": "calc", "parameters": {"type": "object"}}
            })];
            let msgs = vec![
                serde_json::json!({"role": "user", "content": "1+1"}),
                serde_json::json!({
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "easy",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "calc", "arguments": "{\"expr\": \"1+1\"}"}
                    }]
                }),
                serde_json::json!({"role": "tool", "tool_call_id": "c1", "content": "2"}),
            ];
            let rendered = tok
                .apply_chat_template_with_options(
                    &msgs,
                    &ChatTemplateOptions {
                        add_generation_prompt: true,
                        tools: Some(tools),
                        ..Default::default()
                    },
                )
                .expect("real qwen4 template render");
            assert!(rendered.contains("<function=calc>"), "{rendered}");
            assert!(tok.prompt_opens_thinking(&rendered), "{rendered}");
        }
    }

    #[test]
    fn effort_precedence_extra_kwargs_and_standard_guards() {
        let hy4_tpl = concat!(
            "{%- set HYTK = ':opensource' -%}",
            "{%- set eff = reasoning_effort if reasoning_effort is defined else 'high' -%}",
            "{%- if eff not in ['no_think', 'high', 'max'] -%}",
            "{{ raise_exception('bad effort: ' ~ eff) }}",
            "{%- endif -%}",
            "mode:{{ eff }}|",
            "{%- for m in messages -%}{{ m.role }}:{{ m.content }}",
            "{%- if m.reasoning_content is defined -%}[R:{{ m.reasoning_content }}]{%- endif -%}|",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}",
            "{%- if eff == 'no_think' -%}<think:opensource></think:opensource>",
            "{%- else -%}<think:opensource>{%- endif -%}{%- endif -%}",
        );
        let tok = dummy_tokenizer(Some(hy4_tpl.into()));
        assert_eq!(
            tok.supported_reasoning_efforts(),
            Some(&["none", "high", "max"][..])
        );
        let msgs = vec![
            serde_json::json!({"role": "user", "content": "hi"}),
            serde_json::json!({"role": "assistant", "content": "ok", "reasoning": "plan"}),
        ];
        // enable_thinking=false wins over reasoning_effort="high"
        let off = tok
            .apply_chat_template_with_options(
                &msgs,
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(false),
                    reasoning_effort: Some("high".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(off.starts_with("mode:no_think|"), "{off}");
        assert!(off.contains("assistant:ok[R:plan]|"), "{off}");
        assert!(!tok.prompt_opens_thinking(&off));

        // extra_kwargs reasoning_effort="none" is dialect-normalized rather than triggering raise_exception
        let mut extra = serde_json::Map::new();
        extra.insert("reasoning_effort".into(), serde_json::json!(" none "));
        let off2 = tok
            .apply_chat_template_with_options(
                &msgs,
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    extra_kwargs: Some(extra),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(off2.starts_with("mode:no_think|"), "{off2}");

        // Invalid effort fails closed via raise_exception
        let bad = tok.apply_chat_template_with_options(
            &msgs,
            &ChatTemplateOptions {
                add_generation_prompt: true,
                reasoning_effort: Some("invalid_level".into()),
                ..Default::default()
            },
        );
        assert!(bad.is_err());

        // Non-Qwen4 Standard template: reasoning_effort="none" sets enable_thinking=false,
        // and user literal `<think>` does not trigger prompt_opens_thinking.
        let std_tpl = concat!(
            "{%- for m in messages -%}{{ m.role }}:{{ m.content }}\n{%- endfor -%}",
            "{%- if add_generation_prompt -%}assistant:\n",
            "{%- if enable_thinking is defined and not enable_thinking -%}",
            "<think>\n</think>\n",
            "{%- else -%}<think>\n{%- endif -%}{%- endif -%}",
        );
        let std_tok = dummy_tokenizer(Some(std_tpl.into()));
        assert_eq!(std_tok.supported_reasoning_efforts(), None);
        let p_on = std_tok
            .apply_chat_template_with_options(
                &[serde_json::json!({"role": "user", "content": "hi"})],
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    enable_thinking: Some(true),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(std_tok.prompt_opens_thinking(&p_on));
        let p_off = std_tok
            .apply_chat_template_with_options(
                &[serde_json::json!({"role": "user", "content": "hi"})],
                &ChatTemplateOptions {
                    add_generation_prompt: true,
                    reasoning_effort: Some("none".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(!std_tok.prompt_opens_thinking(&p_off));
        assert!(!std_tok.prompt_opens_thinking("user:<think> assistant:"));
    }

    #[test]
    fn gpt2_and_default_pretokenizer_keep_trailing_space_and_format_rewrite_checks_adjacency() {
        use tokenizers::{NormalizedString, PreTokenizedString, PreTokenizer};
        let pats_gpt2 = pre_regexes(Some("gpt-2")).expect("gpt-2 regexes");
        let pats_none = pre_regexes(None).expect("default regexes");
        assert_eq!(pats_gpt2, pats_none);
        assert!(pats_gpt2[0].contains(r"\s+(?!\S)"), "{pats_gpt2:?}");
        let split = Split::new(
            SplitPattern::Regex(pats_gpt2[0].to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .expect("compile gpt-2 Split");
        let mut pts = PreTokenizedString::from(NormalizedString::from("hello  world "));
        split.pre_tokenize(&mut pts).expect("pre_tokenize");
        let pieces: Vec<&str> = pts
            .get_splits(
                tokenizers::OffsetReferential::Original,
                tokenizers::OffsetType::Byte,
            )
            .into_iter()
            .map(|(s, _, _)| s)
            .collect();
        assert_eq!(pieces, vec!["hello", " ", " world", " "]);

        // `rewrite_format_calls` must NOT rewrite `.format(` when not directly
        // preceded by a single-quoted literal, and must keep scanning later valid calls.
        let tpl = "{{ 'ignored' + x.format(y) }} {{ '<tag{}>'.format(HYTK) }}";
        let rewritten = rewrite_format_calls(tpl);
        assert!(
            rewritten.contains("'ignored' + x.format(y)"),
            "corrupted non-literal receiver: {rewritten}"
        );
        assert!(
            rewritten.contains("'<tag' ~ HYTK ~ '>'"),
            "missed later valid literal format call: {rewritten}"
        );
    }
}
