//! HTTP layer: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`)
//! and Anthropic (`/v1/messages`) compatible endpoints with SSE streaming,
//! chat-template options (tools, thinking/reasoning_effort), and incremental
//! reasoning + tool-call output parsing.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::engine_thread::{EngineHandle, GenerationRequest, StreamEvent};
use crate::output_parser::{extract_tool_schemas, OutputEvent, OutputParser, ParsedToolCall};
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use engine_core::{SamplingParams, StopReason};
use llm_tokenizer::ChatTemplateOptions;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

pub struct AppState {
    pub engine: EngineHandle,
    pub tokenizer: Arc<llm_tokenizer::Tokenizer>,
    pub model_id: String,
    pub next_id: AtomicU64,
}

pub fn serve(state: Arc<AppState>, host: &str, port: u16) -> anyhow::Result<()> {
    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/metrics", get(metrics))
        .with_state(state.clone());
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let listener = tokio::net::TcpListener::bind((host, port)).await?;
        tracing::info!("listening on http://{host}:{port}");
        axum::serve(listener, app).await?;
        Ok(())
    })
}

async fn health(State(s): State<Arc<AppState>>) -> impl IntoResponse {
    if s.engine.is_alive() {
        (StatusCode::OK, Json(serde_json::json!({ "status": "ok" })))
    } else {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            Json(serde_json::json!({ "status": "error", "error": "engine thread stopped" })),
        )
    }
}

async fn metrics(State(s): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let m = &s.engine.config.scheduler;
    Json(serde_json::json!({
        "max_num_batched_tokens": m.max_num_batched_tokens,
        "max_prefill_tokens": m.max_prefill_tokens,
        "per_request_chunk_cap": m.per_request_chunk_cap,
        "decode_prefill_tokens": m.decode_prefill_tokens,
        "decode_prefill_interval": m.decode_prefill_interval,
        "block_size": m.block_size,
        "num_kv_blocks": m.num_kv_blocks,
        "model": s.model_id,
    }))
}

#[allow(dead_code)]
async fn list_models(State(s): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mut entry = serde_json::json!({
        "id": s.model_id,
        "object": "model",
        "owned_by": "llm-server",
        "context_length": s.engine.config.scheduler.context_len,
    });
    if let Some(efforts) = s.tokenizer.supported_reasoning_efforts() {
        entry["supported_reasoning_efforts"] = serde_json::json!(efforts);
    }
    Json(serde_json::json!({
        "object": "list",
        "data": [entry]
    }))
}

// ------------------------------------------------------------ OpenAI types

#[derive(Deserialize)]
#[allow(dead_code)]
struct ChatRequest {
    model: Option<String>,
    messages: Vec<serde_json::Value>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    enable_thinking: Option<bool>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    /// Number of responses requested (only n=1 is served per call).
    #[serde(default, rename = "n")]
    n: Option<usize>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopField {
    One(String),
    Many(Vec<String>),
}

#[derive(Serialize, Clone)]
struct Usage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize, Clone)]
struct ChatChunk {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<Usage>,
}

#[derive(Serialize, Clone)]
struct ChatChoice {
    index: usize,
    /// Final response; streamed chunks carry `delta` instead.
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<ChatMessageOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    delta: Option<ChatMessageOut>,
    #[serde(skip_serializing_if = "Option::is_none")]
    finish_reason: Option<String>,
}

#[derive(Serialize, Clone)]
struct ToolCallFunctionOut {
    name: String,
    arguments: String,
}

#[derive(Serialize, Clone)]
struct ToolCallOut {
    #[serde(skip_serializing_if = "Option::is_none")]
    index: Option<usize>,
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: ToolCallFunctionOut,
}

#[derive(Serialize, Clone, Default)]
struct ChatMessageOut {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_calls: Option<Vec<ToolCallOut>>,
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn finish_reason(r: StopReason, has_tool_calls: bool) -> String {
    match r {
        StopReason::EosToken | StopReason::StopString => {
            if has_tool_calls {
                "tool_calls".into()
            } else {
                "stop".into()
            }
        }
        StopReason::Length => "length".into(),
        StopReason::Cancelled => "cancelled".into(),
    }
}

fn sampling(req: &ChatRequest) -> SamplingParams {
    SamplingParams {
        max_tokens: req.max_tokens.or(req.max_completion_tokens).unwrap_or(0),
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        seed: req.seed,
        stop: req
            .stop
            .as_ref()
            .map(|s| match s {
                StopField::One(x) => vec![x.clone()],
                StopField::Many(v) => v.clone(),
            })
            .unwrap_or_default(),
        ..SamplingParams::default()
    }
}

fn validate_prompt_len(state: &AppState, n_tokens: usize) -> Result<(), (StatusCode, String)> {
    if n_tokens == 0 {
        return Err((StatusCode::BAD_REQUEST, "prompt produced no tokens".into()));
    }
    let ctx = state.engine.config.scheduler.context_len;
    if n_tokens >= ctx {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("prompt ({n_tokens} tokens) exceeds context length ({ctx})"),
        ));
    }
    let cap =
        state.engine.config.scheduler.num_kv_blocks * state.engine.config.scheduler.block_size;
    if n_tokens >= cap {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("prompt ({n_tokens} tokens) exceeds KV cache capacity ({cap} tokens)"),
        ));
    }
    Ok(())
}

const STREAM_CHANNEL_CAP: usize = 4096;

/// Start a generation and return the event stream.
fn start(
    state: &AppState,
    prompt_tokens: Vec<u32>,
    params: SamplingParams,
    preserve_special: bool,
) -> anyhow::Result<mpsc::Receiver<StreamEvent>> {
    if prompt_tokens.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
    state.engine.submit(GenerationRequest {
        prompt_tokens,
        params,
        preserve_special,
        reply: tx,
    })?;
    Ok(rx)
}

pub(crate) fn normalize_openai_messages(
    raw: &[serde_json::Value],
) -> Result<Vec<serde_json::Value>, (StatusCode, String)> {
    let mut out = Vec::with_capacity(raw.len());
    for msg in raw {
        let Some(obj) = msg.as_object() else {
            return Err((
                StatusCode::BAD_REQUEST,
                "each message must be a JSON object".into(),
            ));
        };
        let mut copy = obj.clone();
        match obj.get("content") {
            None | Some(serde_json::Value::Null) => {
                copy.insert("content".into(), serde_json::Value::String(String::new()));
            }
            Some(serde_json::Value::String(_)) => {}
            Some(serde_json::Value::Array(parts)) => {
                let mut joined = String::new();
                for part in parts {
                    let Some(pobj) = part.as_object() else {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            "content array items must be JSON objects".into(),
                        ));
                    };
                    let kind = pobj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if kind == "text" {
                        let Some(txt) = pobj.get("text").and_then(|v| v.as_str()) else {
                            return Err((
                                StatusCode::BAD_REQUEST,
                                "text content part missing string 'text' field".into(),
                            ));
                        };
                        joined.push_str(txt);
                    } else {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            format!(
                                "unsupported content part type '{kind}': multimodal inputs are not supported"
                            ),
                        ));
                    }
                }
                copy.insert("content".into(), serde_json::Value::String(joined));
            }
            Some(_) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "message content must be a string, array of text parts, or null".into(),
                ));
            }
        }
        out.push(serde_json::Value::Object(copy));
    }
    Ok(out)
}

fn to_openai_tool_call(tc: ParsedToolCall, index: Option<usize>) -> ToolCallOut {
    ToolCallOut {
        index,
        id: tc.id,
        kind: "function",
        function: ToolCallFunctionOut {
            name: tc.name,
            arguments: serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
        },
    }
}

/// Server-Sent Events body for OpenAI `/v1/chat/completions` with incremental
/// reasoning + tool-call separation.
fn openai_chat_sse(
    rx: mpsc::Receiver<StreamEvent>,
    id: String,
    model: String,
    parser: OutputParser,
) -> Response {
    struct SseState {
        rx: mpsc::Receiver<StreamEvent>,
        parser: OutputParser,
        sent_role: bool,
        tool_call_count: usize,
        done: bool,
    }
    let (id, model) = (Arc::new(id), Arc::new(model));
    let init = SseState {
        rx,
        parser,
        sent_role: false,
        tool_call_count: 0,
        done: false,
    };
    let stream = futures::stream::unfold(init, move |mut st| {
        let (id, model) = (Arc::clone(&id), Arc::clone(&model));
        async move {
            if st.done {
                return None;
            }
            loop {
                match st.rx.recv().await {
                    Some(StreamEvent::Delta(raw)) => {
                        let events = st.parser.feed(&raw);
                        if events.is_empty() {
                            continue;
                        }
                        let mut payload = String::new();
                        for ev in events {
                            let role = if !st.sent_role {
                                st.sent_role = true;
                                Some("assistant")
                            } else {
                                None
                            };
                            let delta = match ev {
                                OutputEvent::Reasoning(r) => ChatMessageOut {
                                    role,
                                    reasoning_content: Some(r),
                                    ..Default::default()
                                },
                                OutputEvent::Content(c) => ChatMessageOut {
                                    role,
                                    content: Some(c),
                                    ..Default::default()
                                },
                                OutputEvent::ToolCall(tc) => {
                                    let idx = st.tool_call_count;
                                    st.tool_call_count += 1;
                                    ChatMessageOut {
                                        role,
                                        tool_calls: Some(vec![to_openai_tool_call(tc, Some(idx))]),
                                        ..Default::default()
                                    }
                                }
                            };
                            let chunk = ChatChunk {
                                id: (*id).clone(),
                                object: "chat.completion.chunk",
                                created: now(),
                                model: (*model).clone(),
                                choices: vec![ChatChoice {
                                    index: 0,
                                    message: None,
                                    delta: Some(delta),
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            payload.push_str("data: ");
                            payload.push_str(&serde_json::to_string(&chunk).unwrap());
                            payload.push_str("\n\n");
                        }
                        return Some((Ok::<_, Infallible>(bytes::Bytes::from(payload)), st));
                    }
                    Some(StreamEvent::Done {
                        reason,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    }) => {
                        st.done = true;
                        let mut payload = String::new();
                        for ev in st.parser.finish() {
                            let role = if !st.sent_role {
                                st.sent_role = true;
                                Some("assistant")
                            } else {
                                None
                            };
                            let delta = match ev {
                                OutputEvent::Reasoning(r) => ChatMessageOut {
                                    role,
                                    reasoning_content: Some(r),
                                    ..Default::default()
                                },
                                OutputEvent::Content(c) => ChatMessageOut {
                                    role,
                                    content: Some(c),
                                    ..Default::default()
                                },
                                OutputEvent::ToolCall(tc) => {
                                    let idx = st.tool_call_count;
                                    st.tool_call_count += 1;
                                    ChatMessageOut {
                                        role,
                                        tool_calls: Some(vec![to_openai_tool_call(tc, Some(idx))]),
                                        ..Default::default()
                                    }
                                }
                            };
                            let chunk = ChatChunk {
                                id: (*id).clone(),
                                object: "chat.completion.chunk",
                                created: now(),
                                model: (*model).clone(),
                                choices: vec![ChatChoice {
                                    index: 0,
                                    message: None,
                                    delta: Some(delta),
                                    finish_reason: None,
                                }],
                                usage: None,
                            };
                            payload.push_str("data: ");
                            payload.push_str(&serde_json::to_string(&chunk).unwrap());
                            payload.push_str("\n\n");
                        }
                        let final_chunk = ChatChunk {
                            id: (*id).clone(),
                            object: "chat.completion.chunk",
                            created: now(),
                            model: (*model).clone(),
                            choices: vec![ChatChoice {
                                index: 0,
                                message: None,
                                delta: Some(ChatMessageOut::default()),
                                finish_reason: Some(finish_reason(reason, st.tool_call_count > 0)),
                            }],
                            usage: Some(Usage {
                                prompt_tokens,
                                completion_tokens,
                                total_tokens: prompt_tokens + completion_tokens,
                            }),
                        };
                        payload.push_str("data: ");
                        payload.push_str(&serde_json::to_string(&final_chunk).unwrap());
                        payload.push_str("\n\ndata: [DONE]\n\n");
                        return Some((Ok::<_, Infallible>(bytes::Bytes::from(payload)), st));
                    }
                    None => return None,
                }
            }
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

/// Raw SSE body for `/v1/completions` (text completion, no chat parsing).
fn raw_completion_sse(rx: mpsc::Receiver<StreamEvent>, id: String, model: String) -> Response {
    let (id, model) = (Arc::new(id), Arc::new(model));
    let stream = futures::stream::unfold(rx, move |mut rx| {
        let (id, model) = (Arc::clone(&id), Arc::clone(&model));
        async move {
            match rx.recv().await {
                Some(StreamEvent::Delta(text)) => {
                    let chunk = serde_json::json!({
                        "id": id.as_ref(),
                        "object": "text_completion",
                        "created": now(),
                        "model": model.as_ref(),
                        "choices": [{ "index": 0, "text": text, "finish_reason": serde_json::Value::Null }]
                    });
                    let data = serde_json::to_string(&chunk).unwrap();
                    Some((
                        Ok::<_, Infallible>(bytes::Bytes::from(format!("data: {data}\n\n"))),
                        rx,
                    ))
                }
                Some(StreamEvent::Done {
                    reason,
                    prompt_tokens,
                    completion_tokens,
                    ..
                }) => {
                    let chunk = serde_json::json!({
                        "id": id.as_ref(),
                        "object": "text_completion",
                        "created": now(),
                        "model": model.as_ref(),
                        "choices": [{ "index": 0, "text": "", "finish_reason": finish_reason(reason, false) }],
                        "usage": Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                        }
                    });
                    let data = serde_json::to_string(&chunk).unwrap();
                    Some((
                        Ok::<_, Infallible>(bytes::Bytes::from(format!(
                            "data: {data}\n\ndata: [DONE]\n\n"
                        ))),
                        rx,
                    ))
                }
                None => None,
            }
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

#[allow(clippy::never_loop)]
async fn chat_completions(
    State(s): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Response {
    if let Some(n) = req.n {
        if n != 1 {
            return (
                StatusCode::BAD_REQUEST,
                format!("only n=1 is supported (got n={n})"),
            )
                .into_response();
        }
    }
    let normalized_messages = match normalize_openai_messages(&req.messages) {
        Ok(m) => m,
        Err((code, msg)) => return (code, msg).into_response(),
    };
    let tool_choice_none = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.as_str())
        .is_some_and(|s| s == "none");
    let effective_tools = if tool_choice_none {
        None
    } else {
        req.tools.clone()
    };
    let tpl_opts = ChatTemplateOptions {
        add_generation_prompt: true,
        tools: effective_tools.clone(),
        enable_thinking: req.enable_thinking,
        reasoning_effort: req.reasoning_effort.clone(),
        preserved_thinking: None,
        extra_kwargs: req.chat_template_kwargs.clone(),
    };
    let prompt = match s
        .tokenizer
        .apply_chat_template_with_options(&normalized_messages, &tpl_opts)
    {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let starts_in_thinking = s.tokenizer.prompt_opens_thinking(&prompt);
    let dialect = s.tokenizer.chat_dialect();
    let schemas = effective_tools
        .as_deref()
        .map(extract_tool_schemas)
        .unwrap_or_default();
    let ids = match s.tokenizer.encode(&prompt, s.tokenizer.add_bos) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    if let Err((code, msg)) = validate_prompt_len(&s, ids.len()) {
        return (code, msg).into_response();
    }
    let params = sampling(&req);
    let seq_num = s.next_id.fetch_add(1, Ordering::Relaxed);
    let id = format!("chatcmpl-{seq_num}");
    let mut rx = match start(&s, ids, params, true) {
        Ok(rx) => rx,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let mut parser = OutputParser::new(dialect, starts_in_thinking, schemas, seq_num.to_string());
    if req.stream {
        return openai_chat_sse(rx, id, s.model_id.clone(), parser);
    }
    // Non-streaming: await completion directly before sending HTTP status headers
    // so admission/forward errors return proper 4xx/5xx status codes.
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_calls: Vec<ToolCallOut> = Vec::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta(d) => {
                for ev in parser.feed(&d) {
                    match ev {
                        OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                        OutputEvent::Content(c) => content.push_str(&c),
                        OutputEvent::ToolCall(tc) => {
                            tool_calls.push(to_openai_tool_call(tc, None));
                        }
                    }
                }
            }
            StreamEvent::Done {
                reason,
                error,
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                if let Some((code, msg)) = error {
                    let status =
                        StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    return (status, msg).into_response();
                }
                for ev in parser.finish() {
                    match ev {
                        OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                        OutputEvent::Content(c) => content.push_str(&c),
                        OutputEvent::ToolCall(tc) => {
                            tool_calls.push(to_openai_tool_call(tc, None));
                        }
                    }
                }
                let has_tools = !tool_calls.is_empty();
                let msg = ChatMessageOut {
                    role: Some("assistant"),
                    content: if !content.is_empty() || !has_tools {
                        Some(content)
                    } else {
                        None
                    },
                    reasoning_content: (!reasoning.is_empty()).then_some(reasoning),
                    tool_calls: has_tools.then_some(tool_calls),
                };
                let out = ChatChunk {
                    id,
                    object: "chat.completion",
                    created: now(),
                    model: s.model_id.clone(),
                    choices: vec![ChatChoice {
                        index: 0,
                        message: Some(msg),
                        delta: None,
                        finish_reason: Some(finish_reason(reason, has_tools)),
                    }],
                    usage: Some(Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                    }),
                };
                return (StatusCode::OK, Json(out)).into_response();
            }
        }
    }
    (StatusCode::SERVICE_UNAVAILABLE, "engine thread stopped").into_response()
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct CompletionRequest {
    #[serde(default)]
    model: Option<String>,
    prompt: serde_json::Value,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default, rename = "n")]
    n: Option<usize>,
}

#[derive(Serialize, Clone)]
struct TextChoice {
    index: usize,
    text: String,
    finish_reason: String,
}

#[derive(Serialize, Clone)]
struct CompletionResponse {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<TextChoice>,
    usage: Usage,
}

#[allow(clippy::never_loop)]
async fn completions(
    State(s): State<Arc<AppState>>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    if let Some(n) = req.n {
        if n != 1 {
            return (
                StatusCode::BAD_REQUEST,
                format!("only n=1 is supported (got n={n})"),
            )
                .into_response();
        }
    }
    let texts: Vec<String> = match &req.prompt {
        serde_json::Value::String(t) => vec![t.clone()],
        serde_json::Value::Array(a) => a
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => vec![String::new()],
    };
    let prompt = texts.join("");
    let ids = match s.tokenizer.encode(&prompt, false) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    if let Err((code, msg)) = validate_prompt_len(&s, ids.len()) {
        return (code, msg).into_response();
    }
    let params = SamplingParams {
        max_tokens: req.max_tokens.unwrap_or(0),
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        seed: req.seed,
        stop: req
            .stop
            .as_ref()
            .map(|s| match s {
                StopField::One(x) => vec![x.clone()],
                StopField::Many(v) => v.clone(),
            })
            .unwrap_or_default(),
        ..SamplingParams::default()
    };
    let id = format!("cmpl-{}", s.next_id.fetch_add(1, Ordering::Relaxed));
    let mut rx = match start(&s, ids, params, false) {
        Ok(rx) => rx,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    if req.stream {
        return raw_completion_sse(rx, id, s.model_id.clone());
    }
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Delta(_) => {}
            StreamEvent::Done {
                reason,
                error,
                text,
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                if let Some((code, msg)) = error {
                    let status =
                        StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                    return (status, msg).into_response();
                }
                let out = CompletionResponse {
                    id,
                    object: "text_completion",
                    created: now(),
                    model: s.model_id.clone(),
                    choices: vec![TextChoice {
                        index: 0,
                        text,
                        finish_reason: finish_reason(reason, false),
                    }],
                    usage: Usage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens + completion_tokens,
                    },
                };
                return (StatusCode::OK, Json(out)).into_response();
            }
        }
    }
    (StatusCode::SERVICE_UNAVAILABLE, "engine thread stopped").into_response()
}

// ------------------------------------------------------------ Anthropic types

#[derive(Deserialize)]
#[allow(dead_code)]
struct AnthropicRequest {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    system: Option<serde_json::Value>,
    messages: Vec<AnthropicMessage>,
    max_tokens: usize,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    tools: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    #[serde(default)]
    thinking: Option<serde_json::Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
struct AnthropicMessage {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
}

fn anthropic_event(event: &str, data: serde_json::Value) -> String {
    format!("event: {event}\ndata: {data}\n\n")
}

fn convert_anthropic_tools(tools: &[serde_json::Value]) -> Vec<serde_json::Value> {
    tools
        .iter()
        .filter_map(|t| {
            let name = t.get("name")?.as_str()?;
            let mut func = serde_json::Map::new();
            func.insert("name".into(), serde_json::Value::String(name.to_string()));
            if let Some(desc) = t.get("description") {
                func.insert("description".into(), desc.clone());
            }
            if let Some(schema) = t.get("input_schema").or_else(|| t.get("parameters")) {
                func.insert("parameters".into(), schema.clone());
            }
            Some(serde_json::json!({
                "type": "function",
                "function": serde_json::Value::Object(func)
            }))
        })
        .collect()
}

fn convert_anthropic_messages(
    req: &AnthropicRequest,
) -> Result<Vec<serde_json::Value>, (StatusCode, String)> {
    let mut messages: Vec<serde_json::Value> = Vec::new();
    if let Some(sys) = &req.system {
        let text = match sys {
            serde_json::Value::String(t) => t.clone(),
            serde_json::Value::Array(a) => a
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if !text.is_empty() {
            messages.push(serde_json::json!({ "role": "system", "content": text }));
        }
    }
    for m in &req.messages {
        match &m.content {
            serde_json::Value::String(t) => {
                messages.push(serde_json::json!({ "role": m.role, "content": t }));
            }
            serde_json::Value::Array(blocks) => {
                if m.role == "assistant" {
                    let mut text_parts = Vec::new();
                    let mut thinking_parts = Vec::new();
                    let mut tool_calls = Vec::new();
                    for b in blocks {
                        let kind = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        match kind {
                            "text" => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    text_parts.push(t);
                                }
                            }
                            "thinking" => {
                                if let Some(t) = b.get("thinking").and_then(|v| v.as_str()) {
                                    thinking_parts.push(t);
                                }
                            }
                            "redacted_thinking" => {}
                            "tool_use" => {
                                let cid = b.get("id").and_then(|v| v.as_str()).unwrap_or("");
                                let name = b.get("name").and_then(|v| v.as_str()).unwrap_or("");
                                let input = b
                                    .get("input")
                                    .cloned()
                                    .unwrap_or_else(|| serde_json::json!({}));
                                tool_calls.push(serde_json::json!({
                                    "id": cid,
                                    "type": "function",
                                    "function": { "name": name, "arguments": input }
                                }));
                            }
                            other => {
                                return Err((
                                    StatusCode::BAD_REQUEST,
                                    format!("unsupported assistant content block type '{other}'"),
                                ));
                            }
                        }
                    }
                    let mut obj = serde_json::Map::new();
                    obj.insert("role".into(), serde_json::Value::String("assistant".into()));
                    obj.insert(
                        "content".into(),
                        serde_json::Value::String(text_parts.join("")),
                    );
                    if !thinking_parts.is_empty() {
                        obj.insert(
                            "reasoning_content".into(),
                            serde_json::Value::String(thinking_parts.join("")),
                        );
                    }
                    if !tool_calls.is_empty() {
                        obj.insert("tool_calls".into(), serde_json::Value::Array(tool_calls));
                    }
                    messages.push(serde_json::Value::Object(obj));
                } else {
                    let mut user_text = Vec::new();
                    for b in blocks {
                        let kind = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        match kind {
                            "tool_result" => {
                                let cid =
                                    b.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("");
                                let content = match b.get("content") {
                                    Some(serde_json::Value::String(s)) => s.clone(),
                                    Some(serde_json::Value::Array(arr)) => arr
                                        .iter()
                                        .filter_map(|x| x.get("text").and_then(|t| t.as_str()))
                                        .collect::<Vec<_>>()
                                        .join("\n"),
                                    Some(other) => other.to_string(),
                                    None => String::new(),
                                };
                                messages.push(serde_json::json!({
                                    "role": "tool",
                                    "tool_call_id": cid,
                                    "content": content
                                }));
                            }
                            "text" => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    user_text.push(t);
                                }
                            }
                            other => {
                                return Err((
                                    StatusCode::BAD_REQUEST,
                                    format!(
                                        "unsupported content block type '{other}': multimodal inputs are not supported"
                                    ),
                                ));
                            }
                        }
                    }
                    if !user_text.is_empty() {
                        messages.push(serde_json::json!({
                            "role": m.role,
                            "content": user_text.join("")
                        }));
                    }
                }
            }
            _ => {
                messages.push(serde_json::json!({ "role": m.role, "content": "" }));
            }
        }
    }
    Ok(messages)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnthropicOpenBlock {
    Thinking(usize),
    Text(usize),
}

#[allow(clippy::never_loop)]
async fn anthropic_messages(
    State(s): State<Arc<AppState>>,
    Json(req): Json<AnthropicRequest>,
) -> Response {
    if req.max_tokens == 0 {
        return (StatusCode::BAD_REQUEST, "max_tokens must be >= 1").into_response();
    }
    let messages = match convert_anthropic_messages(&req) {
        Ok(m) => m,
        Err((code, msg)) => return (code, msg).into_response(),
    };
    let tool_choice_none = req
        .tool_choice
        .as_ref()
        .and_then(|v| v.get("type").and_then(|t| t.as_str()))
        .is_some_and(|t| t == "none");
    let effective_tools = if tool_choice_none {
        None
    } else {
        req.tools.as_deref().map(convert_anthropic_tools)
    };
    let enable_thinking =
        req.thinking
            .as_ref()
            .and_then(|th| match th.get("type").and_then(|v| v.as_str()) {
                Some("disabled") => Some(false),
                Some("enabled") | Some("adaptive") => Some(true),
                _ => None,
            });
    let tpl_opts = ChatTemplateOptions {
        add_generation_prompt: true,
        tools: effective_tools.clone(),
        enable_thinking,
        reasoning_effort: req.reasoning_effort.clone(),
        preserved_thinking: None,
        extra_kwargs: None,
    };
    let prompt = match s
        .tokenizer
        .apply_chat_template_with_options(&messages, &tpl_opts)
    {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let starts_in_thinking = s.tokenizer.prompt_opens_thinking(&prompt);
    let dialect = s.tokenizer.chat_dialect();
    let schemas = effective_tools
        .as_deref()
        .map(extract_tool_schemas)
        .unwrap_or_default();
    let ids = match s.tokenizer.encode(&prompt, s.tokenizer.add_bos) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    if let Err((code, msg)) = validate_prompt_len(&s, ids.len()) {
        return (code, msg).into_response();
    }
    let prompt_tok_count = ids.len();
    let params = SamplingParams {
        max_tokens: req.max_tokens,
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        stop: req.stop_sequences.clone().unwrap_or_default(),
        ..SamplingParams::default()
    };
    let seq_num = s.next_id.fetch_add(1, Ordering::Relaxed);
    let id = format!("msg_{seq_num}");
    let mut rx = match start(&s, ids, params, true) {
        Ok(rx) => rx,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let mut parser = OutputParser::new(dialect, starts_in_thinking, schemas, seq_num.to_string());
    if !req.stream {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Delta(d) => {
                    for ev in parser.feed(&d) {
                        match ev {
                            OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                            OutputEvent::Content(c) => content.push_str(&c),
                            OutputEvent::ToolCall(tc) => tool_calls.push(tc),
                        }
                    }
                }
                StreamEvent::Done {
                    reason,
                    stop_sequence,
                    error,
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => {
                    if let Some((code, msg)) = error {
                        let status =
                            StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
                        return (status, msg).into_response();
                    }
                    for ev in parser.finish() {
                        match ev {
                            OutputEvent::Reasoning(r) => reasoning.push_str(&r),
                            OutputEvent::Content(c) => content.push_str(&c),
                            OutputEvent::ToolCall(tc) => tool_calls.push(tc),
                        }
                    }
                    let mut blocks = Vec::new();
                    if !reasoning.is_empty() {
                        blocks.push(serde_json::json!({
                            "type": "thinking",
                            "thinking": reasoning
                        }));
                    }
                    if !content.is_empty() || (blocks.is_empty() && tool_calls.is_empty()) {
                        blocks.push(serde_json::json!({
                            "type": "text",
                            "text": content
                        }));
                    }
                    let has_tools = !tool_calls.is_empty();
                    for tc in tool_calls {
                        blocks.push(serde_json::json!({
                            "type": "tool_use",
                            "id": tc.id,
                            "name": tc.name,
                            "input": tc.arguments
                        }));
                    }
                    let (stop_reason, stop_seq_val) = match reason {
                        StopReason::StopString => (
                            "stop_sequence",
                            stop_sequence
                                .map(serde_json::Value::String)
                                .unwrap_or(serde_json::Value::Null),
                        ),
                        StopReason::Length => ("max_tokens", serde_json::Value::Null),
                        _ if has_tools => ("tool_use", serde_json::Value::Null),
                        _ => ("end_turn", serde_json::Value::Null),
                    };
                    let out = serde_json::json!({
                        "id": id,
                        "type": "message",
                        "role": "assistant",
                        "model": s.model_id,
                        "content": blocks,
                        "stop_reason": stop_reason,
                        "stop_sequence": stop_seq_val,
                        "usage": {
                            "input_tokens": prompt_tokens,
                            "output_tokens": completion_tokens
                        }
                    });
                    return (StatusCode::OK, Json(out)).into_response();
                }
            }
        }
        return (StatusCode::SERVICE_UNAVAILABLE, "engine thread stopped").into_response();
    }
    let model = Arc::new(s.model_id.clone());
    let id = Arc::new(id);

    struct AnthropicStreamState {
        rx: mpsc::Receiver<StreamEvent>,
        parser: OutputParser,
        started: bool,
        open_block: Option<AnthropicOpenBlock>,
        next_index: usize,
        saw_tool_calls: bool,
        done: bool,
    }
    let init = AnthropicStreamState {
        rx,
        parser,
        started: false,
        open_block: None,
        next_index: 0,
        saw_tool_calls: false,
        done: false,
    };
    let stream = futures::stream::unfold(init, move |mut st| {
        let id = Arc::clone(&id);
        let model = Arc::clone(&model);
        async move {
            if st.done {
                return None;
            }
            let emit_events = |st: &mut AnthropicStreamState,
                               events: Vec<OutputEvent>,
                               out: &mut String,
                               input_tokens: usize| {
                for ev in events {
                    if !st.started {
                        st.started = true;
                        out.push_str(&anthropic_event(
                            "message_start",
                            serde_json::json!({
                                "type": "message_start",
                                "message": {
                                    "id": id.as_ref(),
                                    "type": "message",
                                    "role": "assistant",
                                    "model": model.as_ref(),
                                    "content": [],
                                    "stop_reason": serde_json::Value::Null,
                                    "usage": { "input_tokens": input_tokens, "output_tokens": 0 }
                                }
                            }),
                        ));
                    }
                    match ev {
                        OutputEvent::Reasoning(r) => {
                            let idx = match st.open_block {
                                Some(AnthropicOpenBlock::Thinking(i)) => i,
                                other => {
                                    if let Some(AnthropicOpenBlock::Text(prev)) = other {
                                        out.push_str(&anthropic_event(
                                            "content_block_stop",
                                            serde_json::json!({ "type": "content_block_stop", "index": prev }),
                                        ));
                                    }
                                    let i = st.next_index;
                                    st.next_index += 1;
                                    st.open_block = Some(AnthropicOpenBlock::Thinking(i));
                                    out.push_str(&anthropic_event(
                                        "content_block_start",
                                        serde_json::json!({
                                            "type": "content_block_start",
                                            "index": i,
                                            "content_block": { "type": "thinking", "thinking": "" }
                                        }),
                                    ));
                                    i
                                }
                            };
                            out.push_str(&anthropic_event(
                                "content_block_delta",
                                serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": { "type": "thinking_delta", "thinking": r }
                                }),
                            ));
                        }
                        OutputEvent::Content(c) => {
                            let idx = match st.open_block {
                                Some(AnthropicOpenBlock::Text(i)) => i,
                                other => {
                                    if let Some(AnthropicOpenBlock::Thinking(prev)) = other {
                                        out.push_str(&anthropic_event(
                                            "content_block_stop",
                                            serde_json::json!({ "type": "content_block_stop", "index": prev }),
                                        ));
                                    }
                                    let i = st.next_index;
                                    st.next_index += 1;
                                    st.open_block = Some(AnthropicOpenBlock::Text(i));
                                    out.push_str(&anthropic_event(
                                        "content_block_start",
                                        serde_json::json!({
                                            "type": "content_block_start",
                                            "index": i,
                                            "content_block": { "type": "text", "text": "" }
                                        }),
                                    ));
                                    i
                                }
                            };
                            out.push_str(&anthropic_event(
                                "content_block_delta",
                                serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": idx,
                                    "delta": { "type": "text_delta", "text": c }
                                }),
                            ));
                        }
                        OutputEvent::ToolCall(tc) => {
                            if let Some(
                                AnthropicOpenBlock::Thinking(prev) | AnthropicOpenBlock::Text(prev),
                            ) = st.open_block.take()
                            {
                                out.push_str(&anthropic_event(
                                    "content_block_stop",
                                    serde_json::json!({ "type": "content_block_stop", "index": prev }),
                                ));
                            }
                            let i = st.next_index;
                            st.next_index += 1;
                            st.saw_tool_calls = true;
                            let partial_json = serde_json::to_string(&tc.arguments)
                                .unwrap_or_else(|_| "{}".into());
                            out.push_str(&anthropic_event(
                                "content_block_start",
                                serde_json::json!({
                                    "type": "content_block_start",
                                    "index": i,
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": tc.id,
                                        "name": tc.name,
                                        "input": {}
                                    }
                                }),
                            ));
                            out.push_str(&anthropic_event(
                                "content_block_delta",
                                serde_json::json!({
                                    "type": "content_block_delta",
                                    "index": i,
                                    "delta": { "type": "input_json_delta", "partial_json": partial_json }
                                }),
                            ));
                            out.push_str(&anthropic_event(
                                "content_block_stop",
                                serde_json::json!({ "type": "content_block_stop", "index": i }),
                            ));
                        }
                    }
                }
            };
            loop {
                match st.rx.recv().await {
                    Some(StreamEvent::Delta(raw)) => {
                        let events = st.parser.feed(&raw);
                        if events.is_empty() {
                            continue;
                        }
                        let mut out = String::new();
                        emit_events(&mut st, events, &mut out, prompt_tok_count);
                        return Some((Ok::<_, Infallible>(bytes::Bytes::from(out)), st));
                    }
                    Some(StreamEvent::Done {
                        reason,
                        stop_sequence,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    }) => {
                        st.done = true;
                        let mut out = String::new();
                        let tail = st.parser.finish();
                        emit_events(&mut st, tail, &mut out, prompt_tokens);
                        if !st.started {
                            st.started = true;
                            out.push_str(&anthropic_event(
                                "message_start",
                                serde_json::json!({
                                    "type": "message_start",
                                    "message": {
                                        "id": id.as_ref(),
                                        "type": "message",
                                        "role": "assistant",
                                        "model": model.as_ref(),
                                        "content": [],
                                        "stop_reason": serde_json::Value::Null,
                                        "usage": { "input_tokens": prompt_tokens, "output_tokens": 0 }
                                    }
                                }),
                            ));
                        }
                        if let Some(
                            AnthropicOpenBlock::Thinking(prev) | AnthropicOpenBlock::Text(prev),
                        ) = st.open_block.take()
                        {
                            out.push_str(&anthropic_event(
                                "content_block_stop",
                                serde_json::json!({ "type": "content_block_stop", "index": prev }),
                            ));
                        }
                        let (stop_reason, stop_seq_val) = match reason {
                            StopReason::StopString => (
                                "stop_sequence",
                                stop_sequence
                                    .map(serde_json::Value::String)
                                    .unwrap_or(serde_json::Value::Null),
                            ),
                            StopReason::Length => ("max_tokens", serde_json::Value::Null),
                            _ if st.saw_tool_calls => ("tool_use", serde_json::Value::Null),
                            _ => ("end_turn", serde_json::Value::Null),
                        };
                        out.push_str(&anthropic_event(
                            "message_delta",
                            serde_json::json!({
                                "type": "message_delta",
                                "delta": {
                                    "stop_reason": stop_reason,
                                    "stop_sequence": stop_seq_val
                                },
                                "usage": { "output_tokens": completion_tokens }
                            }),
                        ));
                        out.push_str(&anthropic_event(
                            "message_stop",
                            serde_json::json!({ "type": "message_stop" }),
                        ));
                        return Some((Ok::<_, Infallible>(bytes::Bytes::from(out)), st));
                    }
                    None => return None,
                }
            }
        }
    });
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

#[allow(dead_code)]
fn _unused(_: Path<String>) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_openai_messages_handles_text_arrays_and_rejects_images() {
        let msgs = vec![
            serde_json::json!({
                "role": "user",
                "content": [
                    {"type": "text", "text": "Hello, "},
                    {"type": "text", "text": "world!"}
                ]
            }),
            serde_json::json!({"role": "assistant", "content": null}),
        ];
        let norm = normalize_openai_messages(&msgs).expect("text array should normalize");
        assert_eq!(norm[0]["content"], serde_json::json!("Hello, world!"));
        assert_eq!(norm[1]["content"], serde_json::json!(""));

        let bad = vec![serde_json::json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
        })];
        let err = normalize_openai_messages(&bad).unwrap_err();
        assert_eq!(err.0, StatusCode::BAD_REQUEST);
    }
}
