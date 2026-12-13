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

async fn health() -> Json<serde_json::Value> {
    Json(serde_json::json!({ "status": "ok" }))
}

async fn metrics(State(s): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let m = &s.engine.config.scheduler;
    Json(serde_json::json!({
        "max_num_batched_tokens": m.max_num_batched_tokens,
        "max_prefill_tokens": m.max_prefill_tokens,
        "per_request_chunk_cap": m.per_request_chunk_cap,
        "block_size": m.block_size,
        "num_kv_blocks": m.num_kv_blocks,
        "model": s.model_id,
    }))
}

#[allow(dead_code)]
async fn list_models(State(s): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({
        "object": "list",
        "data": [{ "id": s.model_id, "object": "model", "owned_by": "llm-server" }]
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
) -> anyhow::Result<mpsc::Receiver<StreamEvent>> {
    if prompt_tokens.is_empty() {
        anyhow::bail!("prompt produced no tokens");
    }
    let (tx, rx) = mpsc::channel(64);
    state.engine.submit(GenerationRequest {
        prompt_tokens,
        params,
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
                            }),
                            finish_reason: None,
                        }],
                        usage: None,
                    };
                    let mut data = serde_json::to_string(&chunk).unwrap();
                    data.push('\n');
                    Some((
                        Ok::<_, Infallible>(bytes::Bytes::from(format!("data: {data}\n\n"))),
                        rx,
                    ))
                }
                Some(StreamEvent::Done {
                    reason,
                    text,
                    prompt_tokens,
                    completion_tokens,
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
                                content: if text.is_empty() {
                                    None
                                } else {
                                    Some(String::new())
                                },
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
        })
        .collect();
    let prompt = match s.tokenizer.apply_chat_template(&messages, true) {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let ids = match s.tokenizer.encode(&prompt, s.tokenizer.add_bos) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let params = sampling(&req);
    let id = format!("chatcmpl-{}", s.next_id.fetch_add(1, Ordering::Relaxed));
    let rx = match start(&s, ids, params.clone()) {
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
            let mut text = String::new();
            loop {
                match rx.recv().await {
                    Some(StreamEvent::Delta(d)) => text.push_str(&d),
                    Some(StreamEvent::Done {
                        reason,
                        text: final_text,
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
                        let _ = text;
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
    let rx = match start(&s, ids, params) {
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
                    Some(StreamEvent::Delta(_)) => {}
                    Some(StreamEvent::Done {
                        reason,
                        text,
                        prompt_tokens,
                        completion_tokens,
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
}

#[derive(Deserialize)]
struct AnthropicMessage {
    role: String,
    #[serde(default)]
    content: serde_json::Value,
}

fn anthropic_event(event: &str, data: serde_json::Value) -> String {
    format!("event: {event}\ndata: {}\n\n", data)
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
            });
        }
    }
    for m in &req.messages {
        let text = match &m.content {
            serde_json::Value::String(t) => t.clone(),
            serde_json::Value::Array(a) => a
                .iter()
                .filter_map(|b| b.get("text").and_then(|t| t.as_str()))
                .collect::<Vec<_>>()
                .join(""),
            _ => String::new(),
        };
        messages.push(llm_tokenizer::ChatMessage {
            role: m.role.clone(),
            content: serde_json::Value::String(text),
        });
    }
    let prompt = match s.tokenizer.apply_chat_template(&messages, true) {
        Ok(p) => p,
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };
    let ids = match s.tokenizer.encode(&prompt, s.tokenizer.add_bos) {
        Ok(ids) => ids,
        Err(e) => return (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response(),
    };
    let params = SamplingParams {
        max_tokens: req.max_tokens,
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        stop: req.stop_sequences.clone().unwrap_or_default(),
        ..SamplingParams::default()
    };
    let id = format!("msg_{}", s.next_id.fetch_add(1, Ordering::Relaxed));
    let rx = match start(&s, ids, params) {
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
                        Some(StreamEvent::Delta(_)) => {}
                        Some(StreamEvent::Done {
                            reason,
                            text,
                            prompt_tokens,
                            completion_tokens,
                        }) => {
                            let stop_reason = match reason {
                                StopReason::EosToken | StopReason::StopString => "end_turn",
                                StopReason::Length => "max_tokens",
                                StopReason::Cancelled => "end_turn",
                            };
                            let out = serde_json::json!({
                                "id": id.as_ref(), "type": "message", "role": "assistant", "model": model.as_ref(),
                                "content": [{ "type": "text", "text": text }],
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
    let stream = futures::stream::unfold(
        (rx, false, 0usize),
        move |(mut rx, mut started, mut index): (mpsc::Receiver<StreamEvent>, bool, usize)| {
            let id = Arc::clone(&id);
            let model = Arc::clone(&model);
            async move {
                loop {
                    match rx.recv().await {
                        Some(StreamEvent::Delta(text)) => {
                            let mut out = String::new();
                            if !started {
                                started = true;
                                out.push_str(&anthropic_event("message_start", serde_json::json!({ "type": "message_start", "message": { "id": id.as_ref(), "type": "message", "role": "assistant", "model": model.as_ref(), "content": [], "stop_reason": serde_json::Value::Null, "usage": { "input_tokens": 0, "output_tokens": 0 } } })));
                                out.push_str(&anthropic_event("content_block_start", serde_json::json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } })));
                                index = 0;
                            }
                            out.push_str(&anthropic_event("content_block_delta", serde_json::json!({ "type": "content_block_delta", "index": 0, "delta": { "type": "text_delta", "text": text } })));
                            return Some((
                                Ok::<_, Infallible>(bytes::Bytes::from(out)),
                                (rx, started, index),
                            ));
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
                            if !started {
                                out.push_str(&anthropic_event("message_start", serde_json::json!({ "type": "message_start", "message": { "id": id.as_ref(), "type": "message", "role": "assistant", "model": model.as_ref(), "content": [], "stop_reason": serde_json::Value::Null, "usage": { "input_tokens": prompt_tokens, "output_tokens": 0 } } })));
                                out.push_str(&anthropic_event("content_block_start", serde_json::json!({ "type": "content_block_start", "index": 0, "content_block": { "type": "text", "text": "" } })));
                            }
                            out.push_str(&anthropic_event(
                                "content_block_stop",
                                serde_json::json!({ "type": "content_block_stop", "index": 0 }),
                            ));
                            out.push_str(&anthropic_event("message_delta", serde_json::json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason, "stop_sequence": serde_json::Value::Null }, "usage": { "output_tokens": completion_tokens } })));
                            out.push_str(&anthropic_event(
                                "message_stop",
                                serde_json::json!({ "type": "message_stop" }),
                            ));
                            return Some((
                                Ok::<_, Infallible>(bytes::Bytes::from(out)),
                                (rx, started, index),
                            ));
                        }
                        None => return None,
                    }
                }
            }
        },
    );
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(stream))
        .unwrap()
}

#[allow(dead_code)]
fn _unused(_: Path<String>) {}
