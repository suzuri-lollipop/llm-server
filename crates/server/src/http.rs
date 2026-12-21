//! HTTP layer: OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`)
//! and Anthropic (`/v1/messages`) compatible endpoints with SSE streaming,
//! chat-template options (tools, thinking/reasoning_effort), and incremental
//! reasoning + tool-call output parsing.

use std::convert::Infallible;
use std::io::Read as _;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::engine_thread::{EngineHandle, GenerationRequest, StreamEvent};
use crate::output_parser::{extract_tool_schemas, OutputEvent, OutputParser, ParsedToolCall};
use crate::telemetry::{MemReporter, ServerTelemetry};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use base64::Engine as _;
use engine_core::{ImageEmbeddingSpan, SamplingParams, StopReason};
use llm_tokenizer::ChatTemplateOptions;

use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

const MAX_HTTP_BODY_BYTES: usize = 64 * 1024 * 1024;
const MAX_IMAGES_PER_REQUEST: usize = 32;
const MAX_IMAGE_BYTES: usize = 32 * 1024 * 1024;
const MAX_STOP_SEQUENCES: usize = 16;
const MAX_STOP_SEQUENCE_BYTES: usize = 256;

pub struct AppState {
    pub engine: EngineHandle,
    pub tokenizer: Arc<llm_tokenizer::Tokenizer>,
    pub model_id: String,
    pub next_id: AtomicU64,
    pub vision: Option<Arc<basalt::Hy4VisionEncoder>>,
    pub allow_remote_image_urls: bool,
    pub vision_sem: Arc<tokio::sync::Semaphore>,
    pub telemetry: Arc<ServerTelemetry>,
    pub mem_reporter: Arc<MemReporter>,
}

pub fn build_router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(completions))
        .route("/v1/messages", post(anthropic_messages))
        .route("/metrics", get(metrics))
        .route("/slots", get(slots))
        .route("/v1/meminfo", get(meminfo))
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
        .with_state(state)
}

pub fn serve(state: Arc<AppState>, host: &str, port: u16) -> anyhow::Result<()> {
    let app = build_router(state);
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

async fn render_and_encode_chat(
    tokenizer: Arc<llm_tokenizer::Tokenizer>,
    messages: Vec<serde_json::Value>,
    tpl_opts: ChatTemplateOptions,
) -> Result<(Vec<u32>, bool, llm_tokenizer::ChatDialect), (StatusCode, String)> {
    tokio::task::spawn_blocking(move || {
        let prompt = tokenizer
            .apply_chat_template_with_options(&messages, &tpl_opts)
            .map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
        let starts_in_thinking = tokenizer.prompt_opens_thinking(&prompt);
        let dialect = tokenizer.chat_dialect();
        let ids = tokenizer
            .encode(&prompt, tokenizer.add_bos)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
        Ok((ids, starts_in_thinking, dialect))
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("prompt tokenization task failed: {e}"),
        )
    })?
}

async fn encode_prompt_blocking(
    tokenizer: Arc<llm_tokenizer::Tokenizer>,
    prompt: String,
    add_bos: bool,
) -> Result<Vec<u32>, (StatusCode, String)> {
    tokio::task::spawn_blocking(move || {
        tokenizer
            .encode(&prompt, add_bos)
            .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("prompt tokenization task failed: {e}"),
        )
    })?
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
    Json(s.telemetry.metrics_json(s.vision.is_some()))
}

async fn slots(State(s): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(s.telemetry.slots_json())
}

async fn meminfo(
    State(s): State<Arc<AppState>>,
) -> Result<Json<serde_json::Value>, (StatusCode, String)> {
    let rep = Arc::clone(&s.mem_reporter);
    let doc = tokio::task::spawn_blocking(move || rep.meminfo_json())
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("meminfo worker failed: {e}"),
            )
        })?;
    Ok(Json(doc))
}

#[allow(dead_code)]
async fn list_models(State(s): State<Arc<AppState>>) -> Json<serde_json::Value> {
    let mut entry = serde_json::json!({
        "id": s.model_id,
        "object": "model",
        "owned_by": "llm-server",
        "context_length": s.engine.config.scheduler.context_len,
        "vision": s.vision.is_some(),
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
    min_p: Option<f32>,
    #[serde(default, alias = "min_tokens_to_keep")]
    min_k: Option<usize>,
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

fn validate_chat_role(role: &str) -> Result<(), (StatusCode, String)> {
    if matches!(role, "system" | "developer" | "user" | "assistant" | "tool") {
        Ok(())
    } else {
        Err((
            StatusCode::BAD_REQUEST,
            format!("unsupported message role '{role}'"),
        ))
    }
}

fn validate_stop_sequences(stops: &[String]) -> Result<(), (StatusCode, String)> {
    if stops.len() > MAX_STOP_SEQUENCES {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("too many stop sequences (max {MAX_STOP_SEQUENCES})"),
        ));
    }
    for s in stops {
        if s.len() > MAX_STOP_SEQUENCE_BYTES {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("stop sequence exceeds max {MAX_STOP_SEQUENCE_BYTES} bytes"),
            ));
        }
    }
    Ok(())
}

fn sanitize_normalized_messages(
    tokenizer: &llm_tokenizer::Tokenizer,
    messages: &mut [serde_json::Value],
) {
    for msg in messages {
        let Some(obj) = msg.as_object_mut() else {
            continue;
        };
        if let Some(serde_json::Value::String(r)) = obj.get_mut("reasoning_content") {
            *r = tokenizer.sanitize_untrusted_text(r);
        }
        match obj.get_mut("content") {
            Some(serde_json::Value::String(s)) => {
                *s = tokenizer.sanitize_untrusted_text(s);
            }
            Some(serde_json::Value::Array(parts)) => {
                for p in parts {
                    let Some(pobj) = p.as_object_mut() else {
                        continue;
                    };
                    let is_text = pobj
                        .get("type")
                        .and_then(|v| v.as_str())
                        .is_none_or(|t| t == "text" || t == "input_text");
                    if is_text {
                        if let Some(serde_json::Value::String(t)) = pobj.get_mut("text") {
                            *t = tokenizer.sanitize_untrusted_text(t);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

fn is_public_unicast_ipv4(ip: Ipv4Addr) -> bool {
    let o = ip.octets();
    if ip.is_unspecified()
        || o[0] == 0
        || ip.is_loopback()
        || ip.is_private()
        || ip.is_link_local()
        || ip.is_broadcast()
        || ip.is_documentation()
        || ip.is_multicast()
        // CGNAT 100.64.0.0/10
        || (o[0] == 100 && (o[1] & 0xc0) == 64)
        // IETF protocol assignments 192.0.0.0/24
        || (o[0] == 192 && o[1] == 0 && o[2] == 0)
        // Benchmarking 198.18.0.0/15
        || (o[0] == 198 && (o[1] & 0xfe) == 18)
        // Reserved 240.0.0.0/4
        || o[0] >= 240
    {
        return false;
    }
    true
}

fn is_public_unicast_ipv6(ip: Ipv6Addr) -> bool {
    if let Some(v4) = ip.to_ipv4_mapped() {
        return is_public_unicast_ipv4(v4);
    }
    let seg = ip.segments();
    // IPv4-compatible / reserved ::/96
    if seg[..6] == [0, 0, 0, 0, 0, 0] {
        return false;
    }
    if ip.is_unspecified()
        || ip.is_loopback()
        || ip.is_multicast()
        || ip.is_unique_local()
        || ip.is_unicast_link_local()
        // Deprecated site-local fec0::/10
        || (seg[0] & 0xffc0) == 0xfec0
        // Documentation 2001:db8::/32
        || (seg[0] == 0x2001 && seg[1] == 0x0db8)
    {
        return false;
    }
    true
}

pub(crate) fn is_public_unicast_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_public_unicast_ipv4(v4),
        IpAddr::V6(v6) => is_public_unicast_ipv6(v6),
    }
}

pub(crate) fn validate_remote_image_url(raw: &str) -> Result<String, (StatusCode, String)> {
    let trimmed = raw.trim();
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid characters in remote image URL".into(),
        ));
    }
    let (default_port, rest) = if let Some(r) = trimmed.strip_prefix("http://") {
        (80u16, r)
    } else if let Some(r) = trimmed.strip_prefix("https://") {
        (443u16, r)
    } else {
        return Err((
            StatusCode::BAD_REQUEST,
            "remote image URL must start with http:// or https://".into(),
        ));
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() || authority.contains('@') {
        return Err((
            StatusCode::BAD_REQUEST,
            "invalid authority in remote image URL".into(),
        ));
    }
    let (host, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some(close) = after_open.find(']') else {
            return Err((
                StatusCode::BAD_REQUEST,
                "malformed IPv6 host in image URL".into(),
            ));
        };
        let host = &after_open[..close];
        let port_tail = &after_open[close + 1..];
        let port = if port_tail.is_empty() {
            default_port
        } else if let Some(p_str) = port_tail.strip_prefix(':') {
            p_str.parse::<u16>().map_err(|_| {
                (
                    StatusCode::BAD_REQUEST,
                    "invalid port in remote image URL".into(),
                )
            })?
        } else {
            return Err((
                StatusCode::BAD_REQUEST,
                "invalid host/port syntax in image URL".into(),
            ));
        };
        (host, port)
    } else if let Some((h, p_str)) = authority.rsplit_once(':') {
        if h.contains(':') {
            return Err((
                StatusCode::BAD_REQUEST,
                "invalid host/port syntax in image URL".into(),
            ));
        }
        let port = p_str.parse::<u16>().map_err(|_| {
            (
                StatusCode::BAD_REQUEST,
                "invalid port in remote image URL".into(),
            )
        })?;
        (h, port)
    } else {
        (authority, default_port)
    };
    if host.is_empty() {
        return Err((
            StatusCode::BAD_REQUEST,
            "empty host in remote image URL".into(),
        ));
    }
    let host_lower = host.trim_end_matches('.').to_ascii_lowercase();
    if host_lower == "localhost"
        || host_lower.ends_with(".localhost")
        || host_lower.ends_with(".local")
        || host_lower.ends_with(".internal")
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "remote image URL points to a blocked local host".into(),
        ));
    }
    if let Ok(ip) = host.parse::<IpAddr>() {
        if !is_public_unicast_ip(ip) {
            return Err((
                StatusCode::BAD_REQUEST,
                "remote image URL points to a non-public IP address".into(),
            ));
        }
        return Ok(trimmed.to_string());
    }
    let addrs = (host, port).to_socket_addrs().map_err(|_| {
        (
            StatusCode::BAD_REQUEST,
            "failed to resolve remote image host".into(),
        )
    })?;
    let mut resolved_any = false;
    for sa in addrs {
        resolved_any = true;
        if !is_public_unicast_ip(sa.ip()) {
            return Err((
                StatusCode::BAD_REQUEST,
                "remote image host resolved to a non-public IP address".into(),
            ));
        }
    }
    if !resolved_any {
        return Err((
            StatusCode::BAD_REQUEST,
            "remote image host returned no addresses".into(),
        ));
    }
    Ok(trimmed.to_string())
}

fn sampling(req: &ChatRequest) -> SamplingParams {
    SamplingParams {
        max_tokens: req.max_tokens.or(req.max_completion_tokens).unwrap_or(0),
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        min_p: req.min_p.unwrap_or(0.0),
        min_k: req.min_k.unwrap_or(1),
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

fn validate_sampling_params(p: &SamplingParams) -> Result<(), (StatusCode, String)> {
    if !p.temperature.is_finite() || p.temperature < 0.0 {
        return Err((
            StatusCode::BAD_REQUEST,
            "temperature must be finite and >= 0.0".into(),
        ));
    }
    if !p.top_p.is_finite() || p.top_p <= 0.0 || p.top_p > 1.0 {
        return Err((
            StatusCode::BAD_REQUEST,
            "top_p must be finite and in (0.0, 1.0]".into(),
        ));
    }
    if !p.min_p.is_finite() || !(0.0..=1.0).contains(&p.min_p) {
        return Err((
            StatusCode::BAD_REQUEST,
            "min_p must be finite and in [0.0, 1.0]".into(),
        ));
    }
    Ok(())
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
async fn start(
    state: &AppState,
    prompt_tokens: Vec<u32>,
    params: SamplingParams,
    preserve_special: bool,
) -> Result<mpsc::Receiver<StreamEvent>, (StatusCode, String)> {
    start_with_vision(
        state,
        prompt_tokens,
        Vec::new(),
        None,
        0,
        params,
        preserve_special,
    )
    .await
}

async fn start_with_vision(
    state: &AppState,
    prompt_tokens: Vec<u32>,
    vision_embeds: Vec<ImageEmbeddingSpan>,
    prompt_mrope: Option<Arc<Vec<[u32; 3]>>>,
    rope_delta: i32,
    params: SamplingParams,
    preserve_special: bool,
) -> Result<mpsc::Receiver<StreamEvent>, (StatusCode, String)> {
    if prompt_tokens.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "prompt produced no tokens".into()));
    }
    let (tx, rx) = mpsc::channel(STREAM_CHANNEL_CAP);
    let (admitted_tx, admitted_rx) = tokio::sync::oneshot::channel();
    if let Err(err) = state.engine.submit(GenerationRequest {
        prompt_tokens,
        vision_embeds,
        prompt_mrope,
        rope_delta,
        params,
        preserve_special,
        reply: tx,
        admitted: Some(admitted_tx),
    }) {
        let status = match err {
            crate::engine_thread::SubmitError::QueueFull => StatusCode::TOO_MANY_REQUESTS,
            crate::engine_thread::SubmitError::Stopped => StatusCode::SERVICE_UNAVAILABLE,
        };
        return Err((status, err.to_string()));
    }
    match admitted_rx.await {
        Ok(Ok(())) => Ok(rx),
        Ok(Err((code, msg))) => Err((
            StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            msg,
        )),
        Err(_) => Err((
            StatusCode::SERVICE_UNAVAILABLE,
            "engine thread stopped before admitting request".into(),
        )),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ImageSource {
    Bytes(Vec<u8>),
    Url(String),
}

fn decode_base64_image(raw: &str) -> Result<Vec<u8>, (StatusCode, String)> {
    let clean: String = raw.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if clean.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty base64 image payload".into()));
    }
    if (clean.len() / 4).saturating_mul(3) > MAX_IMAGE_BYTES + 3 {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("image payload exceeds maximum size ({MAX_IMAGE_BYTES} bytes)"),
        ));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(&clean)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&clean))
        .map_err(|e| {
            (
                StatusCode::BAD_REQUEST,
                format!("invalid base64 image: {e}"),
            )
        })?;
    if bytes.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "empty image payload".into()));
    }
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "image payload ({} bytes) exceeds maximum ({MAX_IMAGE_BYTES})",
                bytes.len()
            ),
        ));
    }
    Ok(bytes)
}

fn parse_image_url_or_data(raw: &str) -> Result<ImageSource, (StatusCode, String)> {
    let s = raw.trim();
    if let Some(rest) = s.strip_prefix("data:").or_else(|| {
        if s.len() >= 5 && s[..5].eq_ignore_ascii_case("data:") {
            Some(&s[5..])
        } else {
            None
        }
    }) {
        let Some((header, payload)) = rest.split_once(',') else {
            return Err((
                StatusCode::BAD_REQUEST,
                "malformed data URI: missing comma separator".into(),
            ));
        };
        let header_lower = header.to_ascii_lowercase();
        if !header_lower.starts_with("image/") || !header_lower.contains(";base64") {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("unsupported data URI header '{header}': expected image/*;base64"),
            ));
        }
        return decode_base64_image(payload).map(ImageSource::Bytes);
    }
    if s.starts_with("http://") || s.starts_with("https://") {
        return Ok(ImageSource::Url(s.to_string()));
    }
    Err((
        StatusCode::BAD_REQUEST,
        "unsupported image URL: expected data:image/...;base64,... or http(s)://...".into(),
    ))
}

fn extract_openai_image_str<'a>(
    pobj: &'a serde_json::Map<String, serde_json::Value>,
    kind: &str,
) -> Option<&'a str> {
    let field = match kind {
        "image_url" => pobj.get("image_url"),
        "input_image" => pobj.get("image_url").or_else(|| pobj.get("url")),
        _ => pobj
            .get("image")
            .or_else(|| pobj.get("image_url"))
            .or_else(|| pobj.get("url")),
    }?;
    match field {
        serde_json::Value::String(s) => Some(s.as_str()),
        serde_json::Value::Object(m) => m.get("url").and_then(|v| v.as_str()),
        _ => None,
    }
}

#[inline]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[allow(clippy::type_complexity)]
async fn prepare_multimodal_prompt(
    state: &Arc<AppState>,
    ids: Vec<u32>,
    images: Vec<ImageSource>,
) -> Result<
    (
        Vec<u32>,
        Vec<ImageEmbeddingSpan>,
        Option<Arc<Vec<[u32; 3]>>>,
        i32,
    ),
    (StatusCode, String),
> {
    if images.is_empty() {
        return Ok((ids, Vec::new(), None, 0));
    }
    let Some(vision) = state.vision.as_ref().map(Arc::clone) else {
        return Err((
            StatusCode::BAD_REQUEST,
            "multimodal image inputs are not supported by this model (no vision/mmproj loaded)"
                .into(),
        ));
    };
    let image_token_id = vision.tokens.image_token_id;
    let placeholder_count = ids.iter().filter(|&&t| t == image_token_id).count();
    if placeholder_count != images.len() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "chat template produced {placeholder_count} image placeholder(s), but request attached {} image(s)",
                images.len()
            ),
        ));
    }

    if !state.allow_remote_image_urls && images.iter().any(|img| matches!(img, ImageSource::Url(_)))
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "remote image URLs are disabled; use data: base64 URIs or pass --allow-remote-image-urls"
                .into(),
        ));
    }

    let _vision_permit = state
        .vision_sem
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "vision worker semaphore closed".into(),
            )
        })?;
    let encoded = tokio::task::spawn_blocking(move || -> Result<Vec<basalt::EncodedImage>, (StatusCode, String)> {
        let mut agent: Option<ureq::Agent> = None;
        let mut out = Vec::with_capacity(images.len());
        for src in images {
            let bytes = match src {
                ImageSource::Bytes(b) => b,
                ImageSource::Url(url) => {
                    let safe_url = validate_remote_image_url(&url)?;
                    let ag = agent.get_or_insert_with(|| {
                        ureq::AgentBuilder::new()
                            .redirects(0)
                            .timeout_connect(Duration::from_secs(10))
                            .timeout_read(Duration::from_secs(15))
                            .timeout(Duration::from_secs(20))
                            .build()
                    });
                    let resp = ag.get(&safe_url).call().map_err(|e| {
                        tracing::warn!(url = %safe_url, error = %e, "remote image fetch failed");
                        (
                            StatusCode::BAD_REQUEST,
                            "failed to fetch remote image URL".into(),
                        )
                    })?;
                    if !(200..300).contains(&resp.status()) {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            format!(
                                "remote image URL returned HTTP status {} (redirects disabled)",
                                resp.status()
                            ),
                        ));
                    }
                    let mut buf = Vec::new();
                    resp.into_reader()
                        .take((MAX_IMAGE_BYTES + 1) as u64)
                        .read_to_end(&mut buf)
                        .map_err(|e| {
                            tracing::warn!(url = %safe_url, error = %e, "remote image read failed");
                            (
                                StatusCode::BAD_REQUEST,
                                "failed to read remote image URL".into(),
                            )
                        })?;
                    if buf.is_empty() {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            "remote image URL returned an empty body".into(),
                        ));
                    }
                    if buf.len() > MAX_IMAGE_BYTES {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            format!(
                                "remote image exceeds maximum supported size ({MAX_IMAGE_BYTES} bytes)"
                            ),
                        ));
                    }
                    buf
                }
            };
            let img = vision
                .encode_image_bytes(&bytes)
                .map_err(|e| (StatusCode::BAD_REQUEST, format!("image encoding failed: {e}")))?;
            out.push(img);
        }
        Ok(out)
    })
    .await
    .map_err(|e| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("vision worker panicked: {e}"),
        )
    })??;

    let total_vision_tokens: usize = encoded.iter().map(|e| e.num_rows).sum();
    let total_len = ids.len() - encoded.len() + total_vision_tokens;
    let mut expanded_ids = Vec::with_capacity(total_len);
    let mut mrope: Vec<[u32; 3]> = Vec::with_capacity(total_len);
    let mut vision_embeds: Vec<ImageEmbeddingSpan> = Vec::with_capacity(encoded.len());
    let mut cursor: u32 = 0;
    let mut img_idx = 0usize;

    for tok in ids {
        if tok == image_token_id {
            let img = &encoded[img_idx];
            img_idx += 1;
            let start_offset = expanded_ids.len();
            let s = cursor;
            let nx = (img.ow + 1) as u32;
            let ny = img.oh as u32;
            for j in 0..img.num_rows {
                let h = mix64(img.image_hash ^ (j as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                let syn_id = 0x8000_0000u32 | ((h as u32) & 0x7fff_ffff);
                expanded_ids.push(syn_id);
                let ju = j as u32;
                mrope.push([s, s + ju / nx, s + ju % nx]);
            }
            cursor = s + ny.max(nx);
            vision_embeds.push(ImageEmbeddingSpan {
                start_token_idx: start_offset,
                num_rows: img.num_rows,
                hidden_size: img.hidden_size,
                data: Arc::clone(&img.rows),
            });
        } else {
            expanded_ids.push(tok);
            mrope.push([cursor, cursor, cursor]);
            cursor += 1;
        }
    }
    let rope_delta = cursor as i32 - expanded_ids.len() as i32;
    Ok((
        expanded_ids,
        vision_embeds,
        Some(Arc::new(mrope)),
        rope_delta,
    ))
}

#[allow(dead_code)]
pub(crate) fn normalize_openai_messages(
    raw: &[serde_json::Value],
) -> Result<Vec<serde_json::Value>, (StatusCode, String)> {
    normalize_openai_messages_with_vision(raw, false).map(|(m, _)| m)
}

pub(crate) fn normalize_openai_messages_with_vision(
    raw: &[serde_json::Value],
    allow_vision: bool,
) -> Result<(Vec<serde_json::Value>, Vec<ImageSource>), (StatusCode, String)> {
    let mut out = Vec::with_capacity(raw.len());
    let mut images: Vec<ImageSource> = Vec::new();
    for msg in raw {
        let Some(obj) = msg.as_object() else {
            return Err((
                StatusCode::BAD_REQUEST,
                "each message must be a JSON object".into(),
            ));
        };
        let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("");
        validate_chat_role(role)?;
        let mut copy = obj.clone();
        match obj.get("content") {
            None | Some(serde_json::Value::Null) => {
                copy.insert("content".into(), serde_json::Value::String(String::new()));
            }
            Some(serde_json::Value::String(_)) => {}
            Some(serde_json::Value::Array(parts)) => {
                let mut joined = String::new();
                let mut parts_out: Vec<serde_json::Value> = Vec::with_capacity(parts.len());
                let mut has_image = false;
                for part in parts {
                    let Some(pobj) = part.as_object() else {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            "content array items must be JSON objects".into(),
                        ));
                    };
                    let kind = pobj.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    if kind == "text" || kind == "input_text" {
                        let Some(txt) = pobj.get("text").and_then(|v| v.as_str()) else {
                            return Err((
                                StatusCode::BAD_REQUEST,
                                "text content part missing string 'text' field".into(),
                            ));
                        };
                        joined.push_str(txt);
                        parts_out.push(serde_json::json!({ "type": "text", "text": txt }));
                    } else if matches!(kind, "image_url" | "image" | "input_image") {
                        if !allow_vision {
                            return Err((
                                StatusCode::BAD_REQUEST,
                                format!(
                                    "unsupported content part type '{kind}': multimodal inputs are not supported"
                                ),
                            ));
                        }
                        if role == "system" || role == "assistant" {
                            return Err((
                                StatusCode::BAD_REQUEST,
                                format!("{role} message cannot contain images"),
                            ));
                        }
                        if images.len() >= MAX_IMAGES_PER_REQUEST {
                            return Err((
                                StatusCode::BAD_REQUEST,
                                format!(
                                    "too many images in request (max {MAX_IMAGES_PER_REQUEST})"
                                ),
                            ));
                        }
                        let Some(raw_url) = extract_openai_image_str(pobj, kind) else {
                            return Err((
                                StatusCode::BAD_REQUEST,
                                format!("image content part '{kind}' missing URL string"),
                            ));
                        };
                        images.push(parse_image_url_or_data(raw_url)?);
                        has_image = true;
                        parts_out.push(serde_json::json!({ "type": "image" }));
                    } else {
                        return Err((
                            StatusCode::BAD_REQUEST,
                            format!(
                                "unsupported content part type '{kind}': multimodal inputs are not supported"
                            ),
                        ));
                    }
                }
                if has_image {
                    copy.insert("content".into(), serde_json::Value::Array(parts_out));
                } else {
                    copy.insert("content".into(), serde_json::Value::String(joined));
                }
            }
            Some(_) => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "message content must be a string, array of content parts, or null".into(),
                ));
            }
        }
        out.push(serde_json::Value::Object(copy));
    }
    Ok((out, images))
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
                        error,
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
                        if let Some((code, msg)) = error {
                            let err_json = serde_json::json!({
                                "error": { "message": msg, "type": "server_error", "code": code }
                            });
                            payload.push_str("event: error\ndata: ");
                            payload.push_str(&serde_json::to_string(&err_json).unwrap());
                            payload.push_str("\n\n");
                            return Some((Ok::<_, Infallible>(bytes::Bytes::from(payload)), st));
                        }
                        if reason == StopReason::Cancelled {
                            let err_json = serde_json::json!({
                                "error": { "message": "generation cancelled", "type": "server_error", "code": 500 }
                            });
                            payload.push_str("event: error\ndata: ");
                            payload.push_str(&serde_json::to_string(&err_json).unwrap());
                            payload.push_str("\n\n");
                            return Some((Ok::<_, Infallible>(bytes::Bytes::from(payload)), st));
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
    let stream = futures::stream::unfold((rx, false), move |(mut rx, done)| {
        let (id, model) = (Arc::clone(&id), Arc::clone(&model));
        async move {
            if done {
                return None;
            }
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
                        (rx, false),
                    ))
                }
                Some(StreamEvent::Done {
                    reason,
                    error,
                    prompt_tokens,
                    completion_tokens,
                    ..
                }) => {
                    if let Some((code, msg)) = error {
                        let ev = serde_json::json!({
                            "error": { "message": msg, "type": "server_error", "code": code }
                        });
                        return Some((
                            Ok::<_, Infallible>(bytes::Bytes::from(format!(
                                "event: error\ndata: {ev}\n\n"
                            ))),
                            (rx, true),
                        ));
                    }
                    if reason == StopReason::Cancelled {
                        let ev = serde_json::json!({
                            "error": { "message": "generation cancelled", "type": "server_error", "code": 500 }
                        });
                        return Some((
                            Ok::<_, Infallible>(bytes::Bytes::from(format!(
                                "event: error\ndata: {ev}\n\n"
                            ))),
                            (rx, true),
                        ));
                    }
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
                        (rx, true),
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
    if req.max_tokens == Some(0) || req.max_completion_tokens == Some(0) {
        return (StatusCode::BAD_REQUEST, "max_tokens must be >= 1").into_response();
    }
    let params = sampling(&req);
    if let Err((code, msg)) = validate_sampling_params(&params) {
        return (code, msg).into_response();
    }
    if let Err((code, msg)) = validate_stop_sequences(&params.stop) {
        return (code, msg).into_response();
    }
    let (mut normalized_messages, images) =
        match normalize_openai_messages_with_vision(&req.messages, s.vision.is_some()) {
            Ok(v) => v,
            Err((code, msg)) => return (code, msg).into_response(),
        };
    sanitize_normalized_messages(&s.tokenizer, &mut normalized_messages);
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
    let schemas = effective_tools
        .as_deref()
        .map(extract_tool_schemas)
        .unwrap_or_default();
    let (ids, starts_in_thinking, dialect) =
        match render_and_encode_chat(Arc::clone(&s.tokenizer), normalized_messages, tpl_opts).await
        {
            Ok(v) => v,
            Err((code, msg)) => return (code, msg).into_response(),
        };
    let (ids, vision_embeds, prompt_mrope, rope_delta) =
        match prepare_multimodal_prompt(&s, ids, images).await {
            Ok(v) => v,
            Err((code, msg)) => return (code, msg).into_response(),
        };
    if let Err((code, msg)) = validate_prompt_len(&s, ids.len()) {
        return (code, msg).into_response();
    }
    let seq_num = s.next_id.fetch_add(1, Ordering::Relaxed);
    let id = format!("chatcmpl-{seq_num}");
    let mut rx = match start_with_vision(
        &s,
        ids,
        vision_embeds,
        prompt_mrope,
        rope_delta,
        params,
        true,
    )
    .await
    {
        Ok(rx) => rx,
        Err((code, msg)) => return (code, msg).into_response(),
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
    min_p: Option<f32>,
    #[serde(default, alias = "min_tokens_to_keep")]
    min_k: Option<usize>,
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
    if req.max_tokens == Some(0) {
        return (StatusCode::BAD_REQUEST, "max_tokens must be >= 1").into_response();
    }
    let params = SamplingParams {
        max_tokens: req.max_tokens.unwrap_or(0),
        temperature: req.temperature.unwrap_or(0.0),
        top_p: req.top_p.unwrap_or(1.0),
        top_k: req.top_k.unwrap_or(0),
        min_p: req.min_p.unwrap_or(0.0),
        min_k: req.min_k.unwrap_or(1),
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
    if let Err((code, msg)) = validate_sampling_params(&params) {
        return (code, msg).into_response();
    }
    if let Err((code, msg)) = validate_stop_sequences(&params.stop) {
        return (code, msg).into_response();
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
    let ids = match encode_prompt_blocking(Arc::clone(&s.tokenizer), prompt, false).await {
        Ok(ids) => ids,
        Err((code, msg)) => return (code, msg).into_response(),
    };
    if let Err((code, msg)) = validate_prompt_len(&s, ids.len()) {
        return (code, msg).into_response();
    }
    let id = format!("cmpl-{}", s.next_id.fetch_add(1, Ordering::Relaxed));
    let mut rx = match start(&s, ids, params, false).await {
        Ok(rx) => rx,
        Err((code, msg)) => return (code, msg).into_response(),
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
    min_p: Option<f32>,
    #[serde(default, alias = "min_tokens_to_keep")]
    min_k: Option<usize>,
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

fn parse_anthropic_image_block(b: &serde_json::Value) -> Result<ImageSource, (StatusCode, String)> {
    let Some(src) = b.get("source").and_then(|v| v.as_object()) else {
        return Err((
            StatusCode::BAD_REQUEST,
            "Anthropic image block missing 'source' object".into(),
        ));
    };
    let stype = src.get("type").and_then(|v| v.as_str()).unwrap_or("");
    match stype {
        "base64" => {
            let Some(data) = src.get("data").and_then(|v| v.as_str()) else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "Anthropic base64 image source missing 'data' string".into(),
                ));
            };
            decode_base64_image(data).map(ImageSource::Bytes)
        }
        "url" => {
            let Some(url) = src.get("url").and_then(|v| v.as_str()) else {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "Anthropic url image source missing 'url' string".into(),
                ));
            };
            let trimmed = url.trim();
            if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
                Ok(ImageSource::Url(trimmed.to_string()))
            } else {
                Err((
                    StatusCode::BAD_REQUEST,
                    "Anthropic url image source must start with http:// or https://".into(),
                ))
            }
        }
        other => Err((
            StatusCode::BAD_REQUEST,
            format!("unsupported Anthropic image source type '{other}'"),
        )),
    }
}

#[allow(dead_code)]
fn convert_anthropic_messages(
    req: &AnthropicRequest,
) -> Result<Vec<serde_json::Value>, (StatusCode, String)> {
    convert_anthropic_messages_with_vision(req, false).map(|(m, _)| m)
}

fn convert_anthropic_messages_with_vision(
    req: &AnthropicRequest,
    allow_vision: bool,
) -> Result<(Vec<serde_json::Value>, Vec<ImageSource>), (StatusCode, String)> {
    let mut messages: Vec<serde_json::Value> = Vec::new();
    let mut images: Vec<ImageSource> = Vec::new();
    if let Some(sys) = &req.system {
        if let serde_json::Value::Array(a) = sys {
            if a.iter()
                .any(|b| b.get("type").and_then(|v| v.as_str()) == Some("image"))
            {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "system message cannot contain images".into(),
                ));
            }
        }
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
        validate_chat_role(&m.role)?;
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
                    let mut user_text: Vec<&str> = Vec::new();
                    let mut user_parts: Vec<serde_json::Value> = Vec::new();
                    let mut has_image = false;
                    for b in blocks {
                        let kind = b.get("type").and_then(|v| v.as_str()).unwrap_or("");
                        match kind {
                            "tool_result" => {
                                if has_image {
                                    messages.push(serde_json::json!({
                                        "role": m.role,
                                        "content": std::mem::take(&mut user_parts)
                                    }));
                                    user_text.clear();
                                    has_image = false;
                                } else if !user_text.is_empty() {
                                    messages.push(serde_json::json!({
                                        "role": m.role,
                                        "content": user_text.join("")
                                    }));
                                    user_text.clear();
                                    user_parts.clear();
                                }
                                let cid =
                                    b.get("tool_use_id").and_then(|v| v.as_str()).unwrap_or("");
                                let content_val = match b.get("content") {
                                    Some(serde_json::Value::String(s)) => {
                                        serde_json::Value::String(s.clone())
                                    }
                                    Some(serde_json::Value::Array(arr)) => {
                                        let mut tparts: Vec<serde_json::Value> = Vec::new();
                                        let mut ttexts: Vec<&str> = Vec::new();
                                        let mut t_has_img = false;
                                        for x in arr {
                                            match x
                                                .get("type")
                                                .and_then(|v| v.as_str())
                                                .unwrap_or("")
                                            {
                                                "text" => {
                                                    if let Some(t) =
                                                        x.get("text").and_then(|v| v.as_str())
                                                    {
                                                        ttexts.push(t);
                                                        tparts.push(serde_json::json!({
                                                            "type": "text",
                                                            "text": t
                                                        }));
                                                    }
                                                }
                                                "image" if allow_vision => {
                                                    if images.len() >= MAX_IMAGES_PER_REQUEST {
                                                        return Err((
                                                            StatusCode::BAD_REQUEST,
                                                            format!("too many images in request (max {MAX_IMAGES_PER_REQUEST})"),
                                                        ));
                                                    }
                                                    images.push(parse_anthropic_image_block(x)?);
                                                    t_has_img = true;
                                                    tparts.push(
                                                        serde_json::json!({ "type": "image" }),
                                                    );
                                                }
                                                "image" => {
                                                    return Err((
                                                        StatusCode::BAD_REQUEST,
                                                        "unsupported content block type 'image': multimodal inputs are not supported".into(),
                                                    ));
                                                }
                                                _ => {
                                                    if let Some(t) =
                                                        x.get("text").and_then(|v| v.as_str())
                                                    {
                                                        ttexts.push(t);
                                                        tparts.push(serde_json::json!({
                                                            "type": "text",
                                                            "text": t
                                                        }));
                                                    }
                                                }
                                            }
                                        }
                                        if t_has_img {
                                            serde_json::Value::Array(tparts)
                                        } else {
                                            serde_json::Value::String(ttexts.join("\n"))
                                        }
                                    }
                                    Some(other) => serde_json::Value::String(other.to_string()),
                                    None => serde_json::Value::String(String::new()),
                                };
                                messages.push(serde_json::json!({
                                    "role": "tool",
                                    "tool_call_id": cid,
                                    "content": content_val
                                }));
                            }
                            "text" => {
                                if let Some(t) = b.get("text").and_then(|v| v.as_str()) {
                                    user_text.push(t);
                                    user_parts
                                        .push(serde_json::json!({ "type": "text", "text": t }));
                                }
                            }
                            "image" => {
                                if !allow_vision {
                                    return Err((
                                        StatusCode::BAD_REQUEST,
                                        "unsupported content block type 'image': multimodal inputs are not supported".into(),
                                    ));
                                }
                                if m.role == "system" {
                                    return Err((
                                        StatusCode::BAD_REQUEST,
                                        "system message cannot contain images".into(),
                                    ));
                                }
                                if images.len() >= MAX_IMAGES_PER_REQUEST {
                                    return Err((
                                        StatusCode::BAD_REQUEST,
                                        format!(
                                            "too many images in request (max {MAX_IMAGES_PER_REQUEST})"
                                        ),
                                    ));
                                }
                                images.push(parse_anthropic_image_block(b)?);
                                has_image = true;
                                user_parts.push(serde_json::json!({ "type": "image" }));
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
                    if has_image {
                        messages.push(serde_json::json!({
                            "role": m.role,
                            "content": user_parts
                        }));
                    } else if !user_text.is_empty() {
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
    Ok((messages, images))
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
    let stop_seqs = req.stop_sequences.clone().unwrap_or_default();
    if let Err((code, msg)) = validate_stop_sequences(&stop_seqs) {
        return (code, msg).into_response();
    }
    let (mut messages, images) =
        match convert_anthropic_messages_with_vision(&req, s.vision.is_some()) {
            Ok(v) => v,
            Err((code, msg)) => return (code, msg).into_response(),
        };
    sanitize_normalized_messages(&s.tokenizer, &mut messages);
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
    let schemas = effective_tools
        .as_deref()
        .map(extract_tool_schemas)
        .unwrap_or_default();
    let (ids, starts_in_thinking, dialect) =
        match render_and_encode_chat(Arc::clone(&s.tokenizer), messages, tpl_opts).await {
            Ok(v) => v,
            Err((code, msg)) => return (code, msg).into_response(),
        };
    let (ids, vision_embeds, prompt_mrope, rope_delta) =
        match prepare_multimodal_prompt(&s, ids, images).await {
            Ok(v) => v,
            Err((code, msg)) => return (code, msg).into_response(),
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
        min_p: req.min_p.unwrap_or(0.0),
        min_k: req.min_k.unwrap_or(1),
        stop: stop_seqs,
        ..SamplingParams::default()
    };
    if let Err((code, msg)) = validate_sampling_params(&params) {
        return (code, msg).into_response();
    }
    let seq_num = s.next_id.fetch_add(1, Ordering::Relaxed);
    let id = format!("msg_{seq_num}");
    let mut rx = match start_with_vision(
        &s,
        ids,
        vision_embeds,
        prompt_mrope,
        rope_delta,
        params,
        true,
    )
    .await
    {
        Ok(rx) => rx,
        Err((code, msg)) => return (code, msg).into_response(),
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
                            "thinking": reasoning,
                            "signature": ""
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
                    if reason == StopReason::Cancelled {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(serde_json::json!({
                                "type": "error",
                                "error": {
                                    "type": "api_error",
                                    "message": "generation cancelled"
                                }
                            })),
                        )
                            .into_response();
                    }
                    let (stop_reason, stop_seq_val) = match reason {
                        StopReason::StopString => (
                            "stop_sequence",
                            stop_sequence
                                .map(serde_json::Value::String)
                                .unwrap_or(serde_json::Value::Null),
                        ),
                        StopReason::Length => ("max_tokens", serde_json::Value::Null),
                        StopReason::EosToken | StopReason::Cancelled if has_tools => {
                            ("tool_use", serde_json::Value::Null)
                        }
                        StopReason::EosToken | StopReason::Cancelled => {
                            ("end_turn", serde_json::Value::Null)
                        }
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
                                            "content_block": { "type": "thinking", "thinking": "", "signature": "" }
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
                        error,
                        prompt_tokens,
                        completion_tokens,
                        ..
                    }) => {
                        st.done = true;
                        let mut out = String::new();
                        let tail = st.parser.finish();
                        emit_events(&mut st, tail, &mut out, prompt_tokens);
                        if error.is_some() || reason == StopReason::Cancelled {
                            if st.started {
                                if let Some(
                                    AnthropicOpenBlock::Thinking(prev)
                                    | AnthropicOpenBlock::Text(prev),
                                ) = st.open_block.take()
                                {
                                    out.push_str(&anthropic_event(
                                        "content_block_stop",
                                        serde_json::json!({ "type": "content_block_stop", "index": prev }),
                                    ));
                                }
                            }
                            let (code, msg) =
                                error.unwrap_or_else(|| (500, "generation cancelled".to_string()));
                            out.push_str(&anthropic_event(
                                "error",
                                serde_json::json!({
                                    "type": "error",
                                    "error": {
                                        "type": "api_error",
                                        "code": code,
                                        "message": msg
                                    }
                                }),
                            ));
                            return Some((Ok::<_, Infallible>(bytes::Bytes::from(out)), st));
                        }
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
                            StopReason::EosToken | StopReason::Cancelled if st.saw_tool_calls => {
                                ("tool_use", serde_json::Value::Null)
                            }
                            StopReason::EosToken | StopReason::Cancelled => {
                                ("end_turn", serde_json::Value::Null)
                            }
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

    #[test]
    fn multimodal_openai_and_anthropic_message_parsing_tests() {
        let tiny_b64 = base64::engine::general_purpose::STANDARD.encode(b"\x89PNG\r\n\x1a\ntest");
        let data_uri = format!("data:image/png;base64,{tiny_b64}");

        // OpenAI: vision enabled accepts data URI + https URL and preserves array parts
        let openai_msgs = vec![serde_json::json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Describe:"},
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "image_url", "image_url": {"url": "https://example.com/img.jpg"}}
            ]
        })];
        let (norm, imgs) =
            normalize_openai_messages_with_vision(&openai_msgs, true).expect("vision ok");
        assert_eq!(imgs.len(), 2);
        assert!(matches!(imgs[0], ImageSource::Bytes(_)));
        assert_eq!(
            imgs[1],
            ImageSource::Url("https://example.com/img.jpg".into())
        );
        assert_eq!(
            norm[0]["content"],
            serde_json::json!([
                {"type": "text", "text": "Describe:"},
                {"type": "image"},
                {"type": "image"}
            ])
        );

        // OpenAI: file:// scheme rejected
        let file_uri = vec![serde_json::json!({
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}]
        })];
        assert_eq!(
            normalize_openai_messages_with_vision(&file_uri, true)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );

        // OpenAI: system message cannot contain images
        let sys_img = vec![serde_json::json!({
            "role": "system",
            "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
        })];
        assert_eq!(
            normalize_openai_messages_with_vision(&sys_img, true)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );

        // Anthropic: base64 + url when vision enabled, rejected when disabled
        let anth_req = AnthropicRequest {
            model: None,
            system: None,
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: serde_json::json!([
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": tiny_b64}},
                    {"type": "image", "source": {"type": "url", "url": "https://example.com/b.png"}},
                    {"type": "text", "text": "What is this?"}
                ]),
            }],
            max_tokens: 32,
            temperature: None,
            top_p: None,
            top_k: None,
            min_p: None,
            min_k: None,
            stop_sequences: None,
            tools: None,
            tool_choice: None,
            thinking: None,
            reasoning_effort: None,
            stream: false,
        };
        assert_eq!(
            convert_anthropic_messages_with_vision(&anth_req, false)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
        let (a_msgs, a_imgs) =
            convert_anthropic_messages_with_vision(&anth_req, true).expect("anthropic vision ok");
        assert_eq!(a_imgs.len(), 2);
        assert!(matches!(a_imgs[0], ImageSource::Bytes(_)));
        assert_eq!(
            a_imgs[1],
            ImageSource::Url("https://example.com/b.png".into())
        );
        assert_eq!(
            a_msgs[0]["content"],
            serde_json::json!([
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": "What is this?"}
            ])
        );

        // Anthropic: file:// url rejected
        let anth_bad_url = AnthropicRequest {
            messages: vec![AnthropicMessage {
                role: "user".into(),
                content: serde_json::json!([
                    {"type": "image", "source": {"type": "url", "url": "file:///tmp/x.png"}}
                ]),
            }],
            ..anth_req
        };
        assert_eq!(
            convert_anthropic_messages_with_vision(&anth_bad_url, true)
                .unwrap_err()
                .0,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn http_metrics_slots_meminfo_integration() {
        let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/stories260K-f32.gguf");
        if !model_path.exists() {
            return;
        }
        models::install_global();
        let cpu = Arc::new(backend_cpu::CpuBackend::default());
        let backend: Arc<dyn engine_core::ComputeBackend> = cpu.clone();
        let loader = gguf::GgufLoader::new(&model_path);
        let info = loader.inspect().expect("inspect gguf");
        let mut config = info.config.clone();
        config.scheduler.num_kv_blocks = 32;
        config.scheduler.context_len = 256;
        let model = engine_core::registry::build_global(&config, "").expect("build model");
        loader.load(&info, backend.as_ref()).expect("load weights");
        let tokenizer = Arc::new(
            llm_tokenizer::Tokenizer::from_gguf(&info.tokenizer, model_path.to_str().unwrap())
                .expect("tokenizer"),
        );
        let mut engine =
            engines::HighThroughputEngine::new(config.clone(), model, backend).expect("engine");
        engine.scheduler_mut().eos_token_id = tokenizer.eos_token_id;
        let telemetry = Arc::new(ServerTelemetry::new(
            model_path.display().to_string(),
            engine.config().scheduler.clone(),
            engine.config().kv_cache_dtype.clone(),
            engine.spec_k(),
            Some(2),
        ));
        let mem_reporter = Arc::new(MemReporter::new(
            model_path.display().to_string(),
            crate::telemetry::MemStartupFacts::default(),
            Some(cpu),
            #[cfg(feature = "cuda")]
            None,
        ));
        let handle =
            EngineHandle::spawn(engine, Arc::clone(&tokenizer), None, Arc::clone(&telemetry))
                .expect("spawn engine");
        let state = Arc::new(AppState {
            engine: handle,
            tokenizer,
            model_id: model_path.display().to_string(),
            next_id: AtomicU64::new(1),
            vision: None,
            allow_remote_image_urls: false,
            vision_sem: Arc::new(tokio::sync::Semaphore::new(4)),
            telemetry: Arc::clone(&telemetry),
            mem_reporter,
        });

        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("rt");
        let addr = rt.block_on(async {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
                .await
                .expect("bind");
            let addr = listener.local_addr().expect("local addr");
            let app = build_router(Arc::clone(&state));
            tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            addr
        });
        let base = format!("http://{addr}");

        // Keep runtime driving the axum server on a helper thread while ureq calls it.
        let (done_tx, done_rx) = tokio::sync::oneshot::channel::<()>();
        let srv_thread = std::thread::spawn(move || {
            let _ = rt.block_on(done_rx);
        });

        let get_json = |url: &str| -> serde_json::Value {
            let body = ureq::get(url)
                .call()
                .unwrap_or_else(|e| panic!("GET {url} failed: {e}"))
                .into_string()
                .expect("read body");
            serde_json::from_str(&body).expect("parse json")
        };

        // 1) Idle checks
        let idle_m = get_json(&format!("{base}/metrics"));
        assert_eq!(idle_m["live"]["state"], "idle");
        assert_eq!(idle_m["live"]["slots"]["total"], 2);
        assert!(idle_m["max_num_batched_tokens"].is_u64());

        let idle_slots = get_json(&format!("{base}/slots"));
        assert_eq!(idle_slots.as_array().unwrap().len(), 2);

        let mi = get_json(&format!("{base}/v1/meminfo"));
        assert_eq!(mi["tp_size"], 0);
        let hr = &mi["host_ram"];
        assert!(hr["parts"]["weights"].as_u64().unwrap() > 0);
        assert!(hr["parts"]["kv"].as_u64().unwrap() > 0);

        // 2) Run a real generation request
        let req_body = serde_json::to_string(&serde_json::json!({
            "prompt": "Once upon a time in a land far away",
            "max_tokens": 12,
            "temperature": 0.0
        }))
        .unwrap();
        let comp_str = ureq::post(&format!("{base}/v1/completions"))
            .set("Content-Type", "application/json")
            .send_string(&req_body)
            .expect("POST /v1/completions")
            .into_string()
            .expect("read comp body");
        let comp: serde_json::Value = serde_json::from_str(&comp_str).expect("parse comp json");
        assert!(comp["usage"]["completion_tokens"].as_u64().unwrap() >= 1);

        // Trigger a 1 Hz sample and verify history + requests populated
        telemetry.tick_1hz(std::time::Instant::now());
        let after_m = get_json(&format!("{base}/metrics"));
        assert_eq!(after_m["requests"].as_array().unwrap().len(), 1);
        assert!(after_m["requests"][0]["prompt_tokens"].as_u64().unwrap() > 0);
        assert_eq!(after_m["history"]["tok_s"].as_array().unwrap().len(), 1);
        assert_eq!(
            after_m["history"]["prefill_tok_s"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        // 3) Reject invalid parameters (max_tokens: 0, invalid role, >16 stops) with 400
        let bad_max = ureq::post(&format!("{base}/v1/chat/completions"))
            .set("Content-Type", "application/json")
            .send_string(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#);
        assert!(matches!(bad_max, Err(ureq::Error::Status(400, _))));

        let bad_role = ureq::post(&format!("{base}/v1/chat/completions"))
            .set("Content-Type", "application/json")
            .send_string(r#"{"messages":[{"role":"hacker","content":"hi"}]}"#);
        assert!(matches!(bad_role, Err(ureq::Error::Status(400, _))));

        let many_stops: Vec<String> = (0..17).map(|i| format!("stop{i}")).collect();
        let bad_stops = ureq::post(&format!("{base}/v1/completions"))
            .set("Content-Type", "application/json")
            .send_string(&serde_json::json!({"prompt":"hi","stop":many_stops}).to_string());
        assert!(matches!(bad_stops, Err(ureq::Error::Status(400, _))));

        // 4) Remote image URLs must be rejected by default
        let bad_img = ureq::post(&format!("{base}/v1/chat/completions"))
            .set("Content-Type", "application/json")
            .send_string(r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}"#);
        assert!(matches!(bad_img, Err(ureq::Error::Status(400, _))));

        // 5) Anthropic messages returns thinking signature="" when thinking occurs & rejects max_tokens=0
        let bad_anth = ureq::post(&format!("{base}/v1/messages"))
            .set("Content-Type", "application/json")
            .send_string(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":0}"#);
        assert!(matches!(bad_anth, Err(ureq::Error::Status(400, _))));

        let _ = done_tx.send(());
        let _ = srv_thread.join();
    }

    #[test]
    fn ssrf_url_validation_and_sse_error_event_tests() {
        for bad in [
            "http://127.0.0.1/a.png",
            "https://169.254.169.254/latest/meta-data/",
            "http://10.0.0.1:8080/x.png",
            "http://[::1]/a.png",
            "http://[::ffff:127.0.0.1]/a.png",
            "http://localhost/a.png",
            "http://user:pass@example.com/a.png",
            "file:///etc/passwd",
        ] {
            assert_eq!(
                validate_remote_image_url(bad).unwrap_err().0,
                StatusCode::BAD_REQUEST,
                "expected SSRF block for {bad}"
            );
        }
        assert!(validate_remote_image_url("https://93.184.216.34/image.png").is_ok());

        // Verify SSE error frames emit `event: error` on Done { error: Some(...) }
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async {
            let (tx, rx) = mpsc::channel(4);
            tx.send(StreamEvent::Done {
                reason: StopReason::Cancelled,
                stop_sequence: None,
                error: Some((500, "kv overflow".into())),
                text: String::new(),
                prompt_tokens: 10,
                completion_tokens: 0,
            })
            .await
            .unwrap();
            let resp = openai_chat_sse(
                rx,
                "chatcmpl-1".into(),
                "m".into(),
                OutputParser::new(
                    llm_tokenizer::ChatDialect::Standard,
                    false,
                    std::collections::HashMap::new(),
                    "1".into(),
                ),
            );
            assert_eq!(resp.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(resp.into_body(), 64 * 1024)
                .await
                .unwrap();
            let body = String::from_utf8(bytes.to_vec()).unwrap();
            assert!(
                body.contains("event: error"),
                "body missing event: error: {body}"
            );
            assert!(body.contains("kv overflow"), "body missing msg: {body}");
            assert!(
                !body.contains("[DONE]"),
                "error stream must not look cleanly finished: {body}"
            );

            let (tx2, rx2) = mpsc::channel(4);
            tx2.send(StreamEvent::Done {
                reason: StopReason::Cancelled,
                stop_sequence: None,
                error: Some((400, "request exceeds KV cache capacity".into())),
                text: String::new(),
                prompt_tokens: 10,
                completion_tokens: 0,
            })
            .await
            .unwrap();
            let resp2 = raw_completion_sse(rx2, "cmpl-1".into(), "m".into());
            let bytes2 = axum::body::to_bytes(resp2.into_body(), 64 * 1024)
                .await
                .unwrap();
            let body2 = String::from_utf8(bytes2.to_vec()).unwrap();
            assert!(body2.contains("event: error"), "{body2}");
            assert!(!body2.contains("finish_reason"), "{body2}");
        });
    }
}
