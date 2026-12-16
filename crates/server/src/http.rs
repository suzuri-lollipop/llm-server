//! HTTP layer: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`)
//! and Anthropic (`/v1/messages`) compatible endpoints with SSE streaming.

use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::engine_thread::{EngineHandle, GenerationRequest, StreamEvent};
use axum::body::Body;
use axum::extract::{Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use engine_core::{SamplingParams, StopReason};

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
            Json(serde_json::json!({
                "status": "error",
                "error": "engine thread stopped"
            })),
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
    messages: Vec<ChatMessageIn>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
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
    enable_thinking: Option<bool>,
    #[serde(default)]
    reasoning_effort: Option<String>,
    #[serde(default)]
    chat_template_kwargs: Option<serde_json::Value>,
    /// Set the number of responses (only n=1 is served per call; the engine
    /// batches across calls).
    #[serde(default)]
    _n: Option<usize>,
}

#[derive(Deserialize, Serialize)]
struct ChatMessageIn {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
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
struct ChatMessageOut {
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
}

fn chat_template_options(req: &ChatRequest) -> llm_tokenizer::ChatTemplateOptions {
    let ctk = req
        .chat_template_kwargs
        .as_ref()
        .and_then(|v| v.as_object());
    let enable_thinking = req.enable_thinking.or_else(|| {
        ctk.and_then(|m| m.get("enable_thinking"))
            .and_then(|v| v.as_bool())
    });
    let reasoning_effort = req.reasoning_effort.clone().or_else(|| {
        ctk.and_then(|m| m.get("reasoning_effort"))
            .and_then(|v| v.as_str())
            .map(str::to_string)
    });
    llm_tokenizer::ChatTemplateOptions {
        enable_thinking,
        reasoning_effort,
    }
}

fn now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn finish_reason(r: StopReason) -> String {
    match r {
        StopReason::EosToken | StopReason::StopString => "stop".into(),
        StopReason::Length => "length".into(),
        StopReason::Cancelled => "cancelled".into(),
    }
}

fn sampling(req: &ChatRequest) -> SamplingParams {
    SamplingParams {
        max_tokens: req.max_tokens.or(req.max_completion_tokens).unwrap_or(0),
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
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

/// Start a generation and return the event stream.
fn start(
    state: &AppState,
    prompt_tokens: Vec<u32>,
    params: SamplingParams,
    parse_thinking: bool,
    starts_in_thinking: bool,
) -> anyhow::Result<mpsc::Receiver<StreamEvent>> {
    if prompt_tokens.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    let (tx, rx) = mpsc::channel(64);
    state.engine.submit(GenerationRequest {
        prompt_tokens,
        params,
        parse_thinking,
        starts_in_thinking,
        reply: tx,
    })?;
    Ok(rx)
}

/// Server-Sent Events body from engine events.
fn sse(rx: mpsc::Receiver<StreamEvent>, id: String, model: String) -> Response {
    let stream = tokio_stream_to_body(rx, id, model);
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap()
}

fn tokio_stream_to_body(
    rx: mpsc::Receiver<StreamEvent>,
    id: String,
    model: String,
) -> impl futures::Stream<Item = Result<bytes::Bytes, Infallible>> + Send + 'static {
    let (id, model) = (Arc::new(id), Arc::new(model));
    futures::stream::unfold(rx, move |mut rx| {
        let (id, model) = (Arc::clone(&id), Arc::clone(&model));
        async move {
            match rx.recv().await {
                Some(StreamEvent::ReasoningDelta(reasoning)) => {
                    let chunk = ChatChunk {
                        id: (*id).clone(),
                        object: "chat.completion.chunk",
                        created: now(),
                        model: (*model).clone(),
                        choices: vec![ChatChoice {
                            index: 0,
                            message: None,
                            delta: Some(ChatMessageOut {
                                role: None,
                                content: None,
                                reasoning_content: Some(reasoning),
                            }),
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    let data = serde_json::to_string(&chunk).unwrap();
                    Some((
                        Ok::<_, Infallible>(bytes::Bytes::from(format!("data: {data}\n\n"))),
                        rx,
                    ))
                }
                Some(StreamEvent::Delta(text)) => {
                    let chunk = ChatChunk {
                        id: (*id).clone(),
                        object: "chat.completion.chunk",
                        created: now(),
                        model: (*model).clone(),
                        choices: vec![ChatChoice {
                            index: 0,
                            message: None,
                            delta: Some(ChatMessageOut {
                                role: None,
                                content: Some(text),
                                reasoning_content: None,
                            }),
                            finish_reason: None,
                        }],
                        usage: None,
                    };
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
                    let chunk = ChatChunk {
                        id: (*id).clone(),
                        object: "chat.completion.chunk",
                        created: now(),
                        model: (*model).clone(),
                        choices: vec![ChatChoice {
                            index: 0,
                            message: None,
                            delta: Some(ChatMessageOut {
                                role: None,
                                content: None,
                                reasoning_content: None,
                            }),
                            finish_reason: Some(finish_reason(reason)),
                        }],
                        usage: Some(Usage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens + completion_tokens,
                        }),
                    };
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
    })
}

#[allow(clippy::never_loop)]
async fn chat_completions(
    State(s): State<Arc<AppState>>,
    Json(req): Json<ChatRequest>,
) -> Response {
    let messages: Vec<llm_tokenizer::ChatMessage> = req
        .messages
        .iter()
        .map(|m| llm_tokenizer::ChatMessage {
            role: m.role.clone(),
            content: m.content.clone(),
            reasoning_content: m.reasoning_content.clone().or_else(|| m.reasoning.clone()),
        })
        .collect();
    let tpl_opts = chat_template_options(&req);
    let prompt = match s
        .tokenizer
        .apply_chat_template_with_options(&messages, true, &tpl_opts)
    {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let ids = match s.tokenizer.encode(&prompt, s.tokenizer.add_bos) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let parse_thinking = s.tokenizer.think_token_ids().is_some();
    let starts_in_thinking = parse_thinking && s.tokenizer.prompt_starts_in_thinking(&ids);
    let params = sampling(&req);
    let id = format!("chatcmpl-{}", s.next_id.fetch_add(1, Ordering::Relaxed));
    let rx = match start(&s, ids, params.clone(), parse_thinking, starts_in_thinking) {
        Ok(rx) => rx,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    if req.stream {
        return sse(rx, id, s.model_id.clone());
    }
    // non-streaming: collect
    let model = Arc::new(s.model_id.clone());
    let id = Arc::new(id);
    let body = Body::from_stream(futures::stream::unfold(rx, move |mut rx| {
        let (id, model) = (Arc::clone(&id), Arc::clone(&model));
        async move {
            loop {
                match rx.recv().await {
                    Some(StreamEvent::Delta(_)) | Some(StreamEvent::ReasoningDelta(_)) => {}
                    Some(StreamEvent::Done {
                        reason,
                        text: final_text,
                        reasoning: final_reasoning,
                        prompt_tokens,
                        completion_tokens,
                    }) => {
                        let out = ChatChunk {
                            id: (*id).clone(),
                            object: "chat.completion",
                            created: now(),
                            model: (*model).clone(),
                            choices: vec![ChatChoice {
                                index: 0,
                                message: Some(ChatMessageOut {
                                    role: Some("assistant"),
                                    content: Some(final_text),
                                    reasoning_content: (!final_reasoning.is_empty())
                                        .then_some(final_reasoning),
                                }),
                                delta: None,
                                finish_reason: Some(finish_reason(reason)),
                            }],
                            usage: Some(Usage {
                                prompt_tokens,
                                completion_tokens,
                                total_tokens: prompt_tokens + completion_tokens,
                            }),
                        };
                        return Some((
                            Ok::<_, Infallible>(bytes::Bytes::from(
                                serde_json::to_vec(&out).unwrap(),
                            )),
                            rx,
                        ));
                    }
                    None => return None,
                }
            }
        }
    }));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .unwrap()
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
    max_tokens: Option<usize>,
    #[serde(default)]
    stop: Option<StopField>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    seed: Option<u64>,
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
    let params = SamplingParams {
        max_tokens: req.max_tokens.unwrap_or(0),
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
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
    let rx = match start(&s, ids, params, false, false) {
        Ok(rx) => rx,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    if req.stream {
        return sse(rx, id, s.model_id.clone());
    }
    let model = Arc::new(s.model_id.clone());
    let id = Arc::new(id);
    let body = Body::from_stream(futures::stream::unfold(rx, move |mut rx| {
        let (id, model) = (Arc::clone(&id), Arc::clone(&model));
        async move {
            loop {
                match rx.recv().await {
                    Some(StreamEvent::Delta(_)) | Some(StreamEvent::ReasoningDelta(_)) => {}
                    Some(StreamEvent::Done {
                        reason,
                        text,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    }) => {
                        let out = CompletionResponse {
                            id: (*id).clone(),
                            object: "text_completion",
                            created: now(),
                            model: (*model).clone(),
                            choices: vec![TextChoice {
                                index: 0,
                                text,
                                finish_reason: finish_reason(reason),
                            }],
                            usage: Usage {
                                prompt_tokens,
                                completion_tokens,
                                total_tokens: prompt_tokens + completion_tokens,
                            },
                        };
                        return Some((
                            Ok::<_, Infallible>(bytes::Bytes::from(
                                serde_json::to_vec(&out).unwrap(),
                            )),
                            rx,
                        ));
                    }
                    None => return None,
                }
            }
        }
    }));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/json")
        .body(body)
        .unwrap()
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
    stop_sequences: Option<Vec<String>>,
    #[serde(default)]
    stream: bool,
    #[serde(default)]
    thinking: Option<serde_json::Value>,
    #[serde(default)]
    reasoning_effort: Option<String>,
}

#[derive(Deserialize)]
struct AnthropicMessage {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
}

fn anthropic_template_options(req: &AnthropicRequest) -> llm_tokenizer::ChatTemplateOptions {
    let enable_thinking = req
        .thinking
        .as_ref()
        .and_then(|v| v.get("type"))
        .and_then(|t| t.as_str())
        .and_then(|ty| match ty {
            "disabled" => Some(false),
            "enabled" | "adaptive" => Some(true),
            _ => None,
        });
    llm_tokenizer::ChatTemplateOptions {
        enable_thinking,
        reasoning_effort: req.reasoning_effort.clone(),
    }
}

fn anthropic_event(event: &str, data: serde_json::Value) -> String {
    format!("event: {event}\ndata: {}\n\n", data)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnthropicBlock {
    None,
    Thinking,
    Text,
}

struct AnthropicStreamState {
    rx: mpsc::Receiver<StreamEvent>,
    started: bool,
    block: AnthropicBlock,
    next_index: usize,
}

fn anthropic_stream_to_body(
    rx: mpsc::Receiver<StreamEvent>,
    id: Arc<String>,
    model: Arc<String>,
) -> impl futures::Stream<Item = Result<bytes::Bytes, Infallible>> + Send + 'static {
    let init = AnthropicStreamState {
        rx,
        started: false,
        block: AnthropicBlock::None,
        next_index: 0,
    };
    futures::stream::unfold(init, move |mut st| {
        let id = Arc::clone(&id);
        let model = Arc::clone(&model);
        async move {
            match st.rx.recv().await {
                Some(StreamEvent::ReasoningDelta(thinking)) => {
                    let mut out = String::new();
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
                                    "usage": { "input_tokens": 0, "output_tokens": 0 }
                                }
                            }),
                        ));
                    }
                    if st.block != AnthropicBlock::Thinking {
                        if st.block != AnthropicBlock::None {
                            out.push_str(&anthropic_event(
                                "content_block_stop",
                                serde_json::json!({
                                    "type": "content_block_stop",
                                    "index": st.next_index - 1
                                }),
                            ));
                        }
                        let idx = st.next_index;
                        st.next_index += 1;
                        st.block = AnthropicBlock::Thinking;
                        out.push_str(&anthropic_event(
                            "content_block_start",
                            serde_json::json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": { "type": "thinking", "thinking": "" }
                            }),
                        ));
                    }
                    out.push_str(&anthropic_event(
                        "content_block_delta",
                        serde_json::json!({
                            "type": "content_block_delta",
                            "index": st.next_index - 1,
                            "delta": { "type": "thinking_delta", "thinking": thinking }
                        }),
                    ));
                    Some((Ok::<_, Infallible>(bytes::Bytes::from(out)), st))
                }
                Some(StreamEvent::Delta(text)) => {
                    let mut out = String::new();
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
                                    "usage": { "input_tokens": 0, "output_tokens": 0 }
                                }
                            }),
                        ));
                    }
                    if st.block != AnthropicBlock::Text {
                        if st.block != AnthropicBlock::None {
                            out.push_str(&anthropic_event(
                                "content_block_stop",
                                serde_json::json!({
                                    "type": "content_block_stop",
                                    "index": st.next_index - 1
                                }),
                            ));
                        }
                        let idx = st.next_index;
                        st.next_index += 1;
                        st.block = AnthropicBlock::Text;
                        out.push_str(&anthropic_event(
                            "content_block_start",
                            serde_json::json!({
                                "type": "content_block_start",
                                "index": idx,
                                "content_block": { "type": "text", "text": "" }
                            }),
                        ));
                    }
                    out.push_str(&anthropic_event(
                        "content_block_delta",
                        serde_json::json!({
                            "type": "content_block_delta",
                            "index": st.next_index - 1,
                            "delta": { "type": "text_delta", "text": text }
                        }),
                    ));
                    Some((Ok::<_, Infallible>(bytes::Bytes::from(out)), st))
                }
                Some(StreamEvent::Done {
                    reason,
                    prompt_tokens,
                    completion_tokens,
                    ..
                }) => {
                    let stop_reason = match reason {
                        StopReason::Length => "max_tokens",
                        _ => "end_turn",
                    };
                    let mut out = String::new();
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
                        out.push_str(&anthropic_event(
                            "content_block_start",
                            serde_json::json!({
                                "type": "content_block_start",
                                "index": 0,
                                "content_block": { "type": "text", "text": "" }
                            }),
                        ));
                        st.next_index = 1;
                        st.block = AnthropicBlock::Text;
                    }
                    if st.block != AnthropicBlock::None {
                        out.push_str(&anthropic_event(
                            "content_block_stop",
                            serde_json::json!({
                                "type": "content_block_stop",
                                "index": st.next_index - 1
                            }),
                        ));
                        st.block = AnthropicBlock::None;
                    }
                    out.push_str(&anthropic_event(
                        "message_delta",
                        serde_json::json!({
                            "type": "message_delta",
                            "delta": { "stop_reason": stop_reason, "stop_sequence": serde_json::Value::Null },
                            "usage": { "output_tokens": completion_tokens }
                        }),
                    ));
                    out.push_str(&anthropic_event(
                        "message_stop",
                        serde_json::json!({ "type": "message_stop" }),
                    ));
                    Some((Ok::<_, Infallible>(bytes::Bytes::from(out)), st))
                }
                None => None,
            }
        }
    })
}

#[allow(clippy::never_loop)]
async fn anthropic_messages(
    State(s): State<Arc<AppState>>,
    Json(req): Json<AnthropicRequest>,
) -> Response {
    let mut messages: Vec<llm_tokenizer::ChatMessage> = Vec::new();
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
            messages.push(llm_tokenizer::ChatMessage {
                role: "system".into(),
                content: serde_json::Value::String(text),
                reasoning_content: None,
            });
        }
    }
    for m in &req.messages {
        let (text, reasoning_content) = match &m.content {
            serde_json::Value::String(t) => (t.clone(), None),
            serde_json::Value::Array(a) => {
                let txt = a
                    .iter()
                    .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("");
                let rsn = a
                    .iter()
                    .filter(|b| b.get("type").and_then(|t| t.as_str()) == Some("thinking"))
                    .filter_map(|b| b.get("thinking").and_then(|t| t.as_str()))
                    .collect::<Vec<_>>()
                    .join("");
                (txt, (!rsn.is_empty()).then_some(rsn))
            }
            _ => (String::new(), None),
        };
        messages.push(llm_tokenizer::ChatMessage {
            role: m.role.clone(),
            content: serde_json::Value::String(text),
            reasoning_content,
        });
    }
    let tpl_opts = anthropic_template_options(&req);
    let prompt = match s
        .tokenizer
        .apply_chat_template_with_options(&messages, true, &tpl_opts)
    {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let ids = match s.tokenizer.encode(&prompt, s.tokenizer.add_bos) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let parse_thinking = s.tokenizer.think_token_ids().is_some();
    let starts_in_thinking = parse_thinking && s.tokenizer.prompt_starts_in_thinking(&ids);
    let params = SamplingParams {
        max_tokens: req.max_tokens,
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        stop: req.stop_sequences.clone().unwrap_or_default(),
        ..SamplingParams::default()
    };
    let id = format!("msg_{}", s.next_id.fetch_add(1, Ordering::Relaxed));
    let rx = match start(&s, ids, params, parse_thinking, starts_in_thinking) {
        Ok(rx) => rx,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let model = Arc::new(s.model_id.clone());
    let id = Arc::new(id);
    if !req.stream {
        let body = Body::from_stream(futures::stream::unfold(rx, move |mut rx| {
            let (id, model) = (Arc::clone(&id), Arc::clone(&model));
            async move {
                loop {
                    match rx.recv().await {
                        Some(StreamEvent::Delta(_)) | Some(StreamEvent::ReasoningDelta(_)) => {}
                        Some(StreamEvent::Done {
                            reason,
                            text,
                            reasoning,
                            prompt_tokens,
                            completion_tokens,
                        }) => {
                            let stop_reason = match reason {
                                StopReason::EosToken | StopReason::StopString => "end_turn",
                                StopReason::Length => "max_tokens",
                                StopReason::Cancelled => "end_turn",
                            };
                            let mut blocks: Vec<serde_json::Value> = Vec::new();
                            if !reasoning.is_empty() {
                                blocks.push(serde_json::json!({
                                    "type": "thinking",
                                    "thinking": reasoning
                                }));
                            }
                            if !text.is_empty() || blocks.is_empty() {
                                blocks.push(serde_json::json!({
                                    "type": "text",
                                    "text": text
                                }));
                            }
                            let out = serde_json::json!({
                                "id": id.as_ref(), "type": "message", "role": "assistant", "model": model.as_ref(),
                                "content": blocks,
                                "stop_reason": stop_reason, "stop_sequence": serde_json::Value::Null,
                                "usage": { "input_tokens": prompt_tokens, "output_tokens": completion_tokens }
                            });
                            return Some((
                                Ok::<_, Infallible>(bytes::Bytes::from(
                                    serde_json::to_vec(&out).unwrap(),
                                )),
                                rx,
                            ));
                        }
                        None => return None,
                    }
                }
            }
        }));
        return Response::builder()
            .status(StatusCode::OK)
            .header(header::CONTENT_TYPE, "application/json")
            .body(body)
            .unwrap();
    }
    let stream = anthropic_stream_to_body(rx, id, model);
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
    use futures::StreamExt;

    #[test]
    fn openai_sse_separates_reasoning_content_and_content() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        rt.block_on(async {
            let (tx, rx) = mpsc::channel(8);
            tx.send(StreamEvent::ReasoningDelta("思考中".into()))
                .await
                .unwrap();
            tx.send(StreamEvent::Delta("本文です".into()))
                .await
                .unwrap();
            tx.send(StreamEvent::Done {
                reason: StopReason::EosToken,
                text: "本文です".into(),
                reasoning: "思考中".into(),
                prompt_tokens: 10,
                completion_tokens: 5,
            })
            .await
            .unwrap();
            drop(tx);

            let stream = tokio_stream_to_body(rx, "chatcmpl-1".into(), "hy4".into());
            let chunks: Vec<String> = stream
                .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
                .collect()
                .await;
            let joined = chunks.concat();
            let payloads: Vec<serde_json::Value> = joined
                .lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter(|d| *d != "[DONE]")
                .map(|d| serde_json::from_str(d).unwrap())
                .collect();
            assert_eq!(payloads.len(), 3, "{joined}");
            assert_eq!(
                payloads[0]["choices"][0]["delta"]["reasoning_content"],
                "思考中"
            );
            assert!(payloads[0]["choices"][0]["delta"].get("content").is_none());
            assert_eq!(payloads[1]["choices"][0]["delta"]["content"], "本文です");
            assert!(payloads[1]["choices"][0]["delta"]
                .get("reasoning_content")
                .is_none());
            assert_eq!(payloads[2]["choices"][0]["finish_reason"], "stop");
            assert_eq!(payloads[2]["usage"]["completion_tokens"], 5);
            assert!(joined.ends_with("data: [DONE]\n\n"));
        });
    }

    #[test]
    fn anthropic_sse_emits_thinking_block_then_text_block() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        rt.block_on(async {
            let (tx, rx) = mpsc::channel(8);
            tx.send(StreamEvent::ReasoningDelta("計画".into()))
                .await
                .unwrap();
            tx.send(StreamEvent::Delta("回答".into())).await.unwrap();
            tx.send(StreamEvent::Done {
                reason: StopReason::EosToken,
                text: "回答".into(),
                reasoning: "計画".into(),
                prompt_tokens: 8,
                completion_tokens: 4,
            })
            .await
            .unwrap();
            drop(tx);

            let stream =
                anthropic_stream_to_body(rx, Arc::new("msg_1".into()), Arc::new("hy4".into()));
            let raw: String = stream
                .map(|r| String::from_utf8(r.unwrap().to_vec()).unwrap())
                .collect::<Vec<_>>()
                .await
                .concat();
            let events: Vec<(String, serde_json::Value)> = raw
                .split("\n\n")
                .filter(|blk| !blk.trim().is_empty())
                .map(|blk| {
                    let mut ev = String::new();
                    let mut data = String::new();
                    for line in blk.lines() {
                        if let Some(v) = line.strip_prefix("event: ") {
                            ev = v.to_string();
                        } else if let Some(v) = line.strip_prefix("data: ") {
                            data = v.to_string();
                        }
                    }
                    (ev, serde_json::from_str(&data).unwrap())
                })
                .collect();
            let names: Vec<&str> = events.iter().map(|(e, _)| e.as_str()).collect();
            assert_eq!(
                names,
                vec![
                    "message_start",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_stop",
                    "content_block_start",
                    "content_block_delta",
                    "content_block_stop",
                    "message_delta",
                    "message_stop",
                ]
            );
            assert_eq!(events[1].1["index"], 0);
            assert_eq!(events[1].1["content_block"]["type"], "thinking");
            assert_eq!(events[2].1["delta"]["type"], "thinking_delta");
            assert_eq!(events[2].1["delta"]["thinking"], "計画");
            assert_eq!(events[3].1["index"], 0);
            assert_eq!(events[4].1["index"], 1);
            assert_eq!(events[4].1["content_block"]["type"], "text");
            assert_eq!(events[5].1["delta"]["type"], "text_delta");
            assert_eq!(events[5].1["delta"]["text"], "回答");
            assert_eq!(events[6].1["index"], 1);
            assert_eq!(events[7].1["delta"]["stop_reason"], "end_turn");
        });
    }
}
