//! Engine thread: owns the high-throughput engine and the forward stream.
//!
//! HTTP handlers hand over [`GenerationRequest`]s; the loop below admits
//! them, steps the engine and pushes incremental text to each request's
//! channel. Detokenization of step N-1 overlaps the forward of step N.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::Duration;

use engine_core::{EngineConfig, ImageEmbeddingSpan, SamplingParams, SequenceRequest, StopReason};
use engines::HighThroughputEngine;
use scheduler::StepOutput;
use tokio::sync::mpsc;

/// What the HTTP layer wants generated.
pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub vision_embeds: Vec<ImageEmbeddingSpan>,
    pub prompt_mrope: Option<Arc<Vec<[u32; 3]>>>,
    pub rope_delta: i32,
    pub params: SamplingParams,
    /// Preserve non-EOS special tokens (e.g. `</think:opensource>`,
    /// `<tool_calls:opensource>`) in decoded text so chat output parsers can
    /// separate reasoning, answer content, and tool calls.
    pub preserve_special: bool,
    pub reply: mpsc::Sender<StreamEvent>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Done {
        reason: StopReason,
        stop_sequence: Option<String>,
        error: Option<(u16, String)>,
        text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
}

struct Active {
    ids: Vec<u32>,
    generated_tokens: usize,
    text: String,
    /// Byte offset into `self.text` already emitted via `StreamEvent::Delta`
    /// (suffix `self.text[emitted_offset..]` is held back while it matches a
    /// stop-string prefix).
    emitted_offset: usize,
    /// Rolling window cursors + cached prefix decode for O(1) incremental
    /// detokenization (~1 `Tokenizer::decode` call per token instead of 2).
    prefix_offset: usize,
    read_offset: usize,
    prefix_text: Option<String>,
    dirty: bool,
    prompt_len: usize,
    preserve_special: bool,
    params: SamplingParams,
    reply: mpsc::Sender<StreamEvent>,
}

impl Active {
    /// Decode only the newly appended tokens using a small rolling context window.
    /// Returns `true` if `self.text` grew.
    fn decode_incremental(&mut self, tokenizer: &llm_tokenizer::Tokenizer, flush: bool) -> bool {
        if self.read_offset >= self.ids.len() {
            return false;
        }
        let skip_special = !self.preserve_special;
        let prefix_text = match self.prefix_text.take() {
            Some(s) => s,
            None => {
                if self.read_offset > self.prefix_offset {
                    tokenizer
                        .decode(
                            &self.ids[self.prefix_offset..self.read_offset],
                            skip_special,
                        )
                        .unwrap_or_default()
                } else {
                    String::new()
                }
            }
        };
        let new_text = tokenizer
            .decode(&self.ids[self.prefix_offset..], skip_special)
            .unwrap_or_default();
        if !flush && new_text.ends_with('\u{FFFD}') {
            self.prefix_text = Some(prefix_text);
            return false;
        }
        let prefix_len = prefix_text.len();
        if new_text.len() > prefix_len && new_text.is_char_boundary(prefix_len) {
            self.text.push_str(&new_text[prefix_len..]);
            self.read_offset = self.ids.len();
            if self.read_offset - self.prefix_offset >= 16 {
                self.prefix_offset = self.read_offset - 6;
                self.prefix_text = None;
            } else {
                self.prefix_text = Some(new_text);
            }
            true
        } else if flush {
            self.read_offset = self.ids.len();
            self.prefix_text = Some(new_text);
            false
        } else {
            self.prefix_text = Some(prefix_text);
            false
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EmitOutcome {
    Continue,
    StoppedEarly,
    Disconnected,
}

fn try_emit(id: u64, reply: &mpsc::Sender<StreamEvent>, ev: StreamEvent) -> bool {
    match reply.try_send(ev) {
        Ok(()) => true,
        Err(mpsc::error::TrySendError::Closed(_)) => false,
        Err(mpsc::error::TrySendError::Full(_)) => {
            tracing::warn!(req = id, "client stream backlogged; aborting request");
            false
        }
    }
}

/// Length in bytes of the longest suffix of `s` that is a proper prefix of any
/// non-empty stop string in `stops`.
pub(crate) fn stop_hold_back(s: &str, stops: &[String]) -> usize {
    if stops.is_empty() || s.is_empty() {
        return 0;
    }
    let max_stop = stops.iter().map(|st| st.len()).max().unwrap_or(0);
    if max_stop <= 1 {
        return 0;
    }
    let mut start = s.len().saturating_sub(max_stop - 1);
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    let mut idx = start;
    while idx < s.len() {
        let suffix = &s[idx..];
        if stops
            .iter()
            .any(|st| st.len() > suffix.len() && st.starts_with(suffix))
        {
            return suffix.len();
        }
        let ch = suffix.chars().next().unwrap();
        idx += ch.len_utf8();
    }
    0
}

/// Emit safe text from `a.text[a.emitted_offset..]`, holding back potential
/// partial stop-string prefixes when `!flush` and truncating cleanly on match.
fn emit_filtered_delta(id: u64, a: &mut Active, flush: bool) -> EmitOutcome {
    let unemitted = &a.text[a.emitted_offset..];
    if !a.params.stop.is_empty() {
        if let Some((rel, _, matched)) = a
            .params
            .stop
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.is_empty())
            .filter_map(|(i, s)| unemitted.find(s.as_str()).map(|pos| (pos, i, s.as_str())))
            .min_by_key(|&(pos, i, _)| (pos, i))
        {
            let matched_owned = matched.to_string();
            let cut = a.emitted_offset + rel;
            if rel > 0
                && !try_emit(
                    id,
                    &a.reply,
                    StreamEvent::Delta(a.text[a.emitted_offset..cut].to_string()),
                )
            {
                return EmitOutcome::Disconnected;
            }
            a.text.truncate(cut);
            a.emitted_offset = cut;
            let _ = try_emit(
                id,
                &a.reply,
                StreamEvent::Done {
                    reason: StopReason::StopString,
                    stop_sequence: Some(matched_owned),
                    error: None,
                    text: a.text.clone(),
                    prompt_tokens: a.prompt_len,
                    completion_tokens: a.generated_tokens,
                },
            );
            return EmitOutcome::StoppedEarly;
        }
    }
    let safe_end = if flush {
        a.text.len()
    } else {
        let keep = stop_hold_back(unemitted, &a.params.stop);
        a.text.len() - keep
    };
    if safe_end > a.emitted_offset {
        if !try_emit(
            id,
            &a.reply,
            StreamEvent::Delta(a.text[a.emitted_offset..safe_end].to_string()),
        ) {
            return EmitOutcome::Disconnected;
        }
        a.emitted_offset = safe_end;
    }
    EmitOutcome::Continue
}

struct AliveGuard(Arc<AtomicBool>);

impl Drop for AliveGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub struct EngineHandle {
    pub tx: Sender<GenerationRequest>,
    pub config: EngineConfig,
    alive: Arc<AtomicBool>,
    #[allow(dead_code)]
    pub thread: std::thread::JoinHandle<()>,
}

impl EngineHandle {
    pub fn spawn(
        engine: HighThroughputEngine,
        tokenizer: Arc<llm_tokenizer::Tokenizer>,
        record_profile: Option<String>,
    ) -> anyhow::Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<GenerationRequest>();
        let cfg = engine.config().clone();
        let alive = Arc::new(AtomicBool::new(true));
        let alive_bg = Arc::clone(&alive);
        let thread = std::thread::Builder::new()
            .name("engine-core".into())
            .spawn(move || {
                set_thread_tokenizer(tokenizer);
                run(engine, rx, alive_bg, record_profile)
            })?;
        Ok(Self {
            tx,
            config: cfg,
            alive,
            thread,
        })
    }

    pub fn is_alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    pub fn submit(&self, req: GenerationRequest) -> anyhow::Result<()> {
        self.tx
            .send(req)
            .map_err(|_| anyhow::anyhow!("engine thread stopped"))
    }
}

fn run(
    mut engine: HighThroughputEngine,
    rx: Receiver<GenerationRequest>,
    alive: Arc<AtomicBool>,
    record_profile: Option<String>,
) {
    let _alive_guard = AliveGuard(alive);
    if engine.spec_k() > 0 {
        tracing::info!(spec_k = engine.spec_k(), "speculative decoding enabled");
    }
    let model_for_prof = Arc::clone(engine.model());
    let mut prof_recorder = record_profile.and_then(|p| {
        let moe = model_for_prof.as_moe()?;
        tracing::info!(
            path = %p,
            first_moe_layer = moe.first_moe_layer(),
            layers = model_for_prof.num_layers(),
            experts = moe.num_experts(),
            "recording live MoE expert profile"
        );
        Some(engine_core::profile::ExpertProfileRecorder::new(
            std::path::PathBuf::from(p),
            moe.first_moe_layer(),
            model_for_prof.num_layers(),
            moe.num_experts(),
        ))
    });
    let tokenizer = tokio_tokenizer();
    let mut active: HashMap<u64, Active> = HashMap::new();
    let mut pending: VecDeque<GenerationRequest> = VecDeque::new();
    let mut in_flight: Option<engines::StepTicket> = None;
    let mut pending_aborts: Vec<u64> = Vec::new();
    let mut next_id = 1u64;
    let mut idle_ticks = 0u32;
    loop {
        // 1) Collect step N-1 (when a forward was submitted on the previous tick)
        //    so `in_flight` is `None` before mutating scheduler state via abort/enqueue.
        let outputs = match in_flight.take() {
            Some(t) => match engine.collect_step(t) {
                Ok(o) => o,
                Err(err) => {
                    // The batch is lost: fail its requests instead of leaving
                    // clients waiting for tokens that never come.
                    tracing::error!("forward failed: {err}");
                    let ids: Vec<u64> = engine
                        .scheduler()
                        .running
                        .iter()
                        .map(|e| e.seq.request_id)
                        .collect();
                    for id in ids {
                        engine.abort(id);
                        if let Some(a) = active.remove(&id) {
                            let _ = try_emit(
                                id,
                                &a.reply,
                                StreamEvent::Done {
                                    reason: StopReason::Cancelled,
                                    stop_sequence: None,
                                    error: Some((500, format!("forward failed: {err}"))),
                                    text: format!("error: {err}"),
                                    prompt_tokens: a.prompt_len,
                                    completion_tokens: a.generated_tokens,
                                },
                            );
                        }
                    }
                    Vec::new()
                }
            },
            None => Vec::new(),
        };

        // 2) Mutate scheduler safely while `in_flight` is `None`:
        //    drain deferred aborts, abort disconnected HTTP clients, and admit new requests.
        for id in pending_aborts.drain(..) {
            engine.abort(id);
        }
        let disconnected: Vec<u64> = active
            .iter()
            .filter_map(|(&id, a)| a.reply.is_closed().then_some(id))
            .collect();
        for id in disconnected {
            active.remove(&id);
            engine.abort(id);
            tracing::debug!(req = id, "client disconnected; aborted active request");
        }
        while let Ok(req) = rx.try_recv() {
            pending.push_back(req);
        }
        while let Some(mut req) = pending.pop_front() {
            if req.reply.is_closed() {
                continue;
            }
            req.params.stop.retain(|s| !s.is_empty());
            let id = next_id;
            next_id += 1;
            let prompt_len = req.prompt_tokens.len();
            let mut seq = SequenceRequest::new(id, req.prompt_tokens.clone())
                .with_sampling(req.params.clone());
            if !req.vision_embeds.is_empty() || req.prompt_mrope.is_some() || req.rope_delta != 0 {
                seq = seq.with_vision(req.vision_embeds, req.prompt_mrope, req.rope_delta);
            }
            match engine.enqueue(seq) {
                Ok(()) => {
                    active.insert(
                        id,
                        Active {
                            ids: Vec::new(),
                            generated_tokens: 0,
                            text: String::new(),
                            emitted_offset: 0,
                            prefix_offset: 0,
                            read_offset: 0,
                            prefix_text: Some(String::new()),
                            dirty: false,
                            prompt_len,
                            preserve_special: req.preserve_special,
                            params: req.params.clone(),
                            reply: req.reply,
                        },
                    );
                }
                Err(err) => {
                    let status = match &err {
                        engine_core::EngineError::ContextLengthExceeded { .. }
                        | engine_core::EngineError::InvalidArgument(_) => 400,
                        _ => 500,
                    };
                    let _ = try_emit(
                        id,
                        &req.reply,
                        StreamEvent::Done {
                            reason: StopReason::Cancelled,
                            stop_sequence: None,
                            error: Some((status, err.to_string())),
                            text: format!("error: {err}"),
                            prompt_tokens: prompt_len,
                            completion_tokens: 0,
                        },
                    );
                }
            }
        }

        // 3) Submit step N asynchronously onto `ForwardStream` BEFORE host post-processing
        //    of step N-1 so detokenization, stop matching, and SSE enqueue overlap GPU work.
        in_flight = match engine.submit_step() {
            Ok(t) => t,
            Err(err) => {
                tracing::error!("schedule failed: {err}");
                None
            }
        };
        if !outputs.is_empty() {
            if let (Some(rec), Some(moe)) = (prof_recorder.as_mut(), model_for_prof.as_moe()) {
                match rec.record_step_from_model(moe) {
                    Ok(true) => {
                        tracing::info!(
                            path = %rec.path().display(),
                            total_hits = rec.total_hits(),
                            "flushed MoE expert routing profile"
                        );
                    }
                    Ok(false) => {}
                    Err(err) => {
                        tracing::warn!("expert profile flush failed: {err}");
                    }
                }
            }
        }

        // 4) Overlapped host post-processing of step N-1's `outputs`.
        let sched = engine.scheduler();
        if sched.metrics.steps.is_multiple_of(50) && !outputs.is_empty() {
            let stats = engine.backend().stats();
            if !stats.is_empty() {
                let hit = stats
                    .iter()
                    .find(|s| s.0 == "tier_hits")
                    .map(|s| s.1)
                    .unwrap_or(0);
                let miss = stats
                    .iter()
                    .find(|s| s.0 == "tier_misses")
                    .map(|s| s.1)
                    .unwrap_or(0);
                let parts: Vec<String> = stats.iter().map(|(k, v)| format!("{k}={v}")).collect();
                tracing::info!(
                    "tier hit rate {:.1}%  {}",
                    100.0 * hit as f64 / (hit + miss).max(1) as f64,
                    parts.join(" ")
                );
            }
            let spec = engine.spec_metrics();
            if spec.rounds > 0 {
                tracing::info!(
                    rounds = spec.rounds,
                    drafted = spec.drafted,
                    accepted = spec.accepted,
                    mean_committed = format_args!("{:.2}", spec.mean_committed()),
                    accept_pct = format_args!("{:.1}%", 100.0 * spec.accept_rate()),
                    "speculative decoding stats"
                );
            }
            tracing::debug!(
                "step {}: running {} waiting {} cache hit {:.1}%",
                sched.metrics.steps,
                sched.num_running(),
                sched.num_waiting(),
                100.0 * sched.metrics.cache_hit_tokens as f64
                    / (sched.metrics.cache_hit_tokens + sched.metrics.prefill_tokens).max(1) as f64
            );
        }

        for o in &outputs {
            match o {
                StepOutput::Token { request_id, token } => {
                    if let Some(a) = active.get_mut(request_id) {
                        a.ids.push(*token);
                        a.generated_tokens += 1;
                        a.dirty = true;
                    }
                }
                StepOutput::Finished {
                    request_id,
                    reason,
                    token: Some(token),
                } => {
                    if let Some(a) = active.get_mut(request_id) {
                        a.generated_tokens += 1;
                        // Never emit the EOS control token itself into decoded text
                        // (important when preserve_special = true).
                        if *reason != StopReason::EosToken {
                            a.ids.push(*token);
                            a.dirty = true;
                        }
                    }
                }
                StepOutput::Finished {
                    request_id,
                    reason,
                    token: None,
                } => {
                    tracing::warn!(
                        req = *request_id,
                        ?reason,
                        "request finished without emitting any token"
                    );
                }
            }
        }
        let mut stopped_early: Vec<u64> = Vec::new();
        let mut need_abort: Vec<u64> = Vec::new();
        let mut completed_ids: Vec<u64> = Vec::new();
        for (&id, a) in active.iter_mut() {
            if !a.dirty {
                continue;
            }
            a.dirty = false;
            if a.decode_incremental(&tokenizer, false) {
                match emit_filtered_delta(id, a, false) {
                    EmitOutcome::Continue => {}
                    EmitOutcome::StoppedEarly | EmitOutcome::Disconnected => {
                        stopped_early.push(id);
                        need_abort.push(id);
                    }
                }
            }
        }
        for o in &outputs {
            if let StepOutput::Finished {
                request_id, reason, ..
            } = o
            {
                if stopped_early.contains(request_id) {
                    continue;
                }
                if let Some(a) = active.get_mut(request_id) {
                    let _ = a.decode_incremental(&tokenizer, true);
                    match emit_filtered_delta(*request_id, a, true) {
                        EmitOutcome::StoppedEarly | EmitOutcome::Disconnected => {
                            completed_ids.push(*request_id);
                        }
                        EmitOutcome::Continue => {
                            let error =
                                if *reason == StopReason::Cancelled && a.generated_tokens == 0 {
                                    Some((400, "request exceeds KV cache capacity".to_string()))
                                } else {
                                    None
                                };
                            let _ = try_emit(
                                *request_id,
                                &a.reply,
                                StreamEvent::Done {
                                    reason: *reason,
                                    stop_sequence: None,
                                    error,
                                    text: a.text.clone(),
                                    prompt_tokens: a.prompt_len,
                                    completion_tokens: a.generated_tokens,
                                },
                            );
                            completed_ids.push(*request_id);
                        }
                    }
                }
            }
        }
        for id in completed_ids {
            active.remove(&id);
            let spec = engine.spec_metrics();
            if spec.rounds > 0 {
                tracing::info!(
                    req = id,
                    rounds = spec.rounds,
                    drafted = spec.drafted,
                    accepted = spec.accepted,
                    mean_committed = format_args!("{:.2}", spec.mean_committed()),
                    accept_pct = format_args!("{:.1}%", 100.0 * spec.accept_rate()),
                    "speculative decoding stats"
                );
            }
        }
        for id in need_abort {
            active.remove(&id);
            // CRITICAL: never call `engine.abort(id)` while `in_flight.is_some()`
            // because `Scheduler::abort` shifts `running_index` used by `collect_step`.
            if in_flight.is_some() {
                if !pending_aborts.contains(&id) {
                    pending_aborts.push(id);
                }
            } else {
                engine.abort(id);
            }
            let spec = engine.spec_metrics();
            if spec.rounds > 0 {
                tracing::info!(
                    req = id,
                    rounds = spec.rounds,
                    drafted = spec.drafted,
                    accepted = spec.accepted,
                    mean_committed = format_args!("{:.2}", spec.mean_committed()),
                    accept_pct = format_args!("{:.1}%", 100.0 * spec.accept_rate()),
                    "speculative decoding stats"
                );
            }
        }
        // 5) Idle handling (never sleep while a step is in-flight or aborts remain)
        if in_flight.is_none()
            && outputs.is_empty()
            && pending.is_empty()
            && pending_aborts.is_empty()
        {
            idle_ticks += 1;
            if idle_ticks > 2 {
                match rx.recv_timeout(Duration::from_millis(50)) {
                    Ok(req) => pending.push_back(req),
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        } else {
            idle_ticks = 0;
        }
    }
}

thread_local! {
    static TOKENIZER: std::cell::RefCell<Option<Arc<llm_tokenizer::Tokenizer>>> = const { std::cell::RefCell::new(None) };
}

/// Install the tokenizer used for detokenization on the engine thread.
pub fn set_thread_tokenizer(t: Arc<llm_tokenizer::Tokenizer>) {
    TOKENIZER.with(|c| *c.borrow_mut() = Some(t));
}

fn tokio_tokenizer() -> Arc<llm_tokenizer::Tokenizer> {
    TOKENIZER
        .with(|c| c.borrow().clone())
        .expect("tokenizer installed on the engine thread")
}
