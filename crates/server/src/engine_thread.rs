//! Engine thread: owns the high-throughput engine and the forward stream.
//!
//! HTTP handlers hand over [`GenerationRequest`]s; the loop below admits
//! them, steps the engine and pushes incremental text to each request's
//! channel. Detokenization of step N-1 overlaps the forward of step N.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::telemetry::{SchedulerSnap, ServerTelemetry, StepDecodeItem, StepPrefillItem};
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
    pub admitted: Option<tokio::sync::oneshot::Sender<Result<(), (u16, String)>>>,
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
    admitted_at: Instant,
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
            // `prefix_len` did not land strictly inside `new_text` on a char
            // boundary (e.g., byte-level BPE merged across a token boundary or
            // replaced trailing placeholder bytes); emit any non-empty suffix so
            // trailing characters are never dropped at EOS.
            let matched_bytes: usize = prefix_text
                .chars()
                .zip(new_text.chars())
                .take_while(|(a, b)| a == b)
                .map(|(_, b)| b.len_utf8())
                .sum();
            let tail = &new_text[matched_bytes..];
            let appended = if !tail.is_empty() && matched_bytes > 0 {
                self.text.push_str(tail);
                true
            } else {
                let fallback = tokenizer
                    .decode(&self.ids[self.read_offset..], skip_special)
                    .unwrap_or_default();
                if !fallback.is_empty() {
                    self.text.push_str(&fallback);
                    true
                } else {
                    false
                }
            };
            self.read_offset = self.ids.len();
            self.prefix_text = Some(new_text);
            appended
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
            let text = std::mem::take(&mut a.text);
            let _ = try_emit(
                id,
                &a.reply,
                StreamEvent::Done {
                    reason: StopReason::StopString,
                    stop_sequence: Some(matched_owned),
                    error: None,
                    text,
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

const ENGINE_QUEUE_CAP: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitError {
    QueueFull,
    Stopped,
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QueueFull => write!(f, "request queue full (capacity {ENGINE_QUEUE_CAP})"),
            Self::Stopped => write!(f, "engine thread stopped"),
        }
    }
}

impl std::error::Error for SubmitError {}

pub struct EngineHandle {
    pub tx: SyncSender<GenerationRequest>,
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
        telemetry: Arc<ServerTelemetry>,
    ) -> anyhow::Result<Self> {
        let (tx, rx) = std::sync::mpsc::sync_channel::<GenerationRequest>(ENGINE_QUEUE_CAP);
        let cfg = engine.config().clone();
        let alive = Arc::new(AtomicBool::new(true));
        let alive_bg = Arc::clone(&alive);
        let thread = std::thread::Builder::new()
            .name("engine-core".into())
            .spawn(move || {
                set_thread_tokenizer(tokenizer);
                run(engine, rx, alive_bg, record_profile, telemetry)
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

    pub fn alive_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.alive)
    }

    pub fn submit(&self, req: GenerationRequest) -> Result<(), SubmitError> {
        self.tx.try_send(req).map_err(|e| match e {
            TrySendError::Full(_) => SubmitError::QueueFull,
            TrySendError::Disconnected(_) => SubmitError::Stopped,
        })
    }
}

fn snapshot_scheduler(engine: &HighThroughputEngine) -> SchedulerSnap {
    let sched = engine.scheduler();
    let total_blocks = sched.config.num_kv_blocks;
    let used_blocks = total_blocks.saturating_sub(sched.num_free_blocks());
    let cached_blocks = sched.cache.stats().cached_blocks;
    let running_progress = sched
        .running
        .iter()
        .map(|e| {
            (
                e.seq.request_id,
                e.seq.num_computed_tokens,
                e.seq.num_cached_tokens,
            )
        })
        .collect();
    SchedulerSnap {
        running: sched.num_running(),
        waiting: sched.num_waiting(),
        used_blocks,
        total_blocks,
        cached_blocks,
        block_size: sched.config.block_size,
        running_progress,
    }
}

fn run(
    mut engine: HighThroughputEngine,
    rx: Receiver<GenerationRequest>,
    alive: Arc<AtomicBool>,
    record_profile: Option<String>,
    telemetry: Arc<ServerTelemetry>,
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
    let mut in_flight: Option<(engines::StepTicket, Instant)> = None;
    let mut next_in_flight: Option<(engines::LookaheadTicket, Instant)> = None;
    let mut pending_aborts: Vec<u64> = Vec::new();
    let mut next_id = 1u64;
    let mut idle_ticks = 0u32;
    telemetry.update_scheduler_snap(snapshot_scheduler(&engine));
    loop {
        // 1) Collect step N-1 (when a forward was submitted on the previous tick)
        //    so `in_flight` is `None` before mutating scheduler state via abort/enqueue.
        let outputs = match in_flight.take() {
            Some((t, submitted_at)) => {
                let sched_items: Vec<(u64, bool, usize, usize)> = t
                    .scheduled()
                    .iter()
                    .map(|s| {
                        (
                            s.request_id,
                            s.is_decode,
                            s.num_new_tokens,
                            s.spec_drafts.len(),
                        )
                    })
                    .collect();
                match engine.collect_step(t) {
                    Ok(o) => {
                        let collect_now = Instant::now();
                        let step_dt_s = collect_now
                            .saturating_duration_since(submitted_at)
                            .as_secs_f64();
                        let mut emitted_by_req: HashMap<u64, usize> = HashMap::new();
                        for ev in &o {
                            match ev {
                                StepOutput::Token { request_id, .. }
                                | StepOutput::Finished {
                                    request_id,
                                    token: Some(_),
                                    ..
                                } => {
                                    *emitted_by_req.entry(*request_id).or_insert(0) += 1;
                                }
                                StepOutput::Finished { token: None, .. } => {}
                            }
                        }
                        let mut pre_items = Vec::new();
                        let mut dec_items = Vec::new();
                        for (req_id, is_decode, num_new_tokens, drafts_offered) in sched_items {
                            let emitted = emitted_by_req.get(&req_id).copied().unwrap_or(0);
                            if is_decode {
                                let accepted = emitted.saturating_sub(1).min(drafts_offered);
                                dec_items.push(StepDecodeItem {
                                    request_id: req_id,
                                    emitted,
                                    drafts_offered,
                                    drafts_accepted: accepted,
                                });
                            } else {
                                pre_items.push(StepPrefillItem {
                                    request_id: req_id,
                                    prefill_tokens: num_new_tokens,
                                    emitted,
                                });
                            }
                        }
                        telemetry.on_step_collected(
                            step_dt_s,
                            &pre_items,
                            &dec_items,
                            snapshot_scheduler(&engine),
                            collect_now,
                        );
                        o
                    }
                    Err(err) => {
                        if let Some((la, _)) = next_in_flight.take() {
                            engine.discard_lookahead(la);
                        }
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
                            telemetry.on_abort(id);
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
                        telemetry.on_step_submitted(0, false);
                        telemetry.update_scheduler_snap(snapshot_scheduler(&engine));
                        Vec::new()
                    }
                }
            }
            None => Vec::new(),
        };

        // 2) Mutate scheduler safely while `in_flight` is `None`:
        //    drain deferred aborts, abort disconnected HTTP clients, and admit new requests.
        //    Note: telemetry was already recorded when each id was queued onto `pending_aborts`.
        let mut sched_dirty = false;
        for id in pending_aborts.drain(..) {
            engine.abort(id);
            sched_dirty = true;
        }
        let disconnected: Vec<u64> = active
            .iter()
            .filter_map(|(&id, a)| a.reply.is_closed().then_some(id))
            .collect();
        for id in disconnected {
            active.remove(&id);
            engine.abort(id);
            telemetry.on_abort(id);
            sched_dirty = true;
            tracing::debug!(req = id, "client disconnected; aborted active request");
        }
        while let Ok(req) = rx.try_recv() {
            pending.push_back(req);
        }
        while let Some(mut req) = pending.pop_front() {
            if req.reply.is_closed() {
                if let Some(tx) = req.admitted {
                    let _ = tx.send(Err((499, "client disconnected".into())));
                }
                continue;
            }
            req.params.stop.retain(|s| !s.is_empty());
            let id = next_id;
            next_id += 1;
            let prompt_len = req.prompt_tokens.len();
            let mut seq =
                SequenceRequest::new(id, req.prompt_tokens).with_sampling(req.params.clone());
            if !req.vision_embeds.is_empty() || req.prompt_mrope.is_some() || req.rope_delta != 0 {
                seq = seq.with_vision(req.vision_embeds, req.prompt_mrope, req.rope_delta);
            }
            match engine.enqueue(seq) {
                Ok(()) => {
                    let now = Instant::now();
                    if let Some(tx) = req.admitted {
                        let _ = tx.send(Ok(()));
                    }
                    telemetry.on_admit(id, prompt_len, 0, now);
                    sched_dirty = true;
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
                            admitted_at: now,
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
                    let err_msg = err.to_string();
                    if let Some(tx) = req.admitted {
                        let _ = tx.send(Err((status, err_msg)));
                    } else {
                        let _ = try_emit(
                            id,
                            &req.reply,
                            StreamEvent::Done {
                                reason: StopReason::Cancelled,
                                stop_sequence: None,
                                error: Some((status, err_msg)),
                                text: format!("error: {err}"),
                                prompt_tokens: prompt_len,
                                completion_tokens: 0,
                            },
                        );
                    }
                }
            }
        }
        // 2b) When a neural drafter (DFly2/MTP) is active, `submit_step` runs
        //     synchronous GPU drafting (~4-10 ms) before returning. Flush step N-1's
        //     SSE deltas and early stop-string aborts first so clients see tokens
        //     immediately and early-stopped requests don't waste a draft+verify round.
        let flushed_before_submit = engine.is_neural_spec_active() && !outputs.is_empty();
        if flushed_before_submit {
            let aborted_any = process_step_outputs(
                &outputs,
                &mut engine,
                &tokenizer,
                &mut active,
                &telemetry,
                false,
                &mut pending_aborts,
            );
            if aborted_any {
                sched_dirty = true;
            }
        }
        if sched_dirty {
            telemetry.update_scheduler_snap(snapshot_scheduler(&engine));
        }

        // 3) Submit step N asynchronously onto `ForwardStream` BEFORE host post-processing
        //    of step N-1 so detokenization, stop matching, and SSE enqueue overlap GPU work.
        let any_finished = outputs
            .iter()
            .any(|ev| matches!(ev, StepOutput::Finished { .. }));
        let adopted = if let Some((la, la_at)) = next_in_flight.take() {
            if !sched_dirty && !any_finished {
                match engine.adopt_lookahead(la) {
                    Ok(Some(t)) => Some((t, la_at)),
                    Ok(None) => None,
                    Err(err) => {
                        tracing::error!("adopt lookahead failed: {err}");
                        None
                    }
                }
            } else {
                engine.discard_lookahead(la);
                None
            }
        } else {
            None
        };
        let submit_at = Instant::now();
        in_flight = match adopted {
            Some((t, started_at)) => {
                let prefill_toks: usize = t
                    .scheduled()
                    .iter()
                    .filter(|s| !s.is_decode)
                    .map(|s| s.num_new_tokens)
                    .sum();
                let has_decode = t.scheduled().iter().any(|s| s.is_decode);
                telemetry.on_step_submitted(prefill_toks, has_decode);
                telemetry.update_scheduler_snap(snapshot_scheduler(&engine));
                Some((t, started_at))
            }
            None => match engine.submit_step() {
                Ok(Some(t)) => {
                    let prefill_toks: usize = t
                        .scheduled()
                        .iter()
                        .filter(|s| !s.is_decode)
                        .map(|s| s.num_new_tokens)
                        .sum();
                    let has_decode = t.scheduled().iter().any(|s| s.is_decode);
                    telemetry.on_step_submitted(prefill_toks, has_decode);
                    telemetry.update_scheduler_snap(snapshot_scheduler(&engine));
                    Some((t, submit_at))
                }
                Ok(None) => None,
                Err(err) => {
                    tracing::error!("schedule failed: {err}");
                    None
                }
            },
        };
        if let Some((ref t, _)) = in_flight {
            if next_in_flight.is_none() && pending.is_empty() && pending_aborts.is_empty() {
                if let Ok(Some(la)) = engine.try_submit_lookahead(t) {
                    next_in_flight = Some((la, Instant::now()));
                }
            }
        }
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

        // 4) Overlapped host post-processing of step N-1's `outputs` (skipped if
        //    already flushed before neural drafting in step 2b).
        if !flushed_before_submit {
            let _ = process_step_outputs(
                &outputs,
                &mut engine,
                &tokenizer,
                &mut active,
                &telemetry,
                in_flight.is_some(),
                &mut pending_aborts,
            );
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

/// Detokenize and emit SSE deltas/completions for `outputs`, returning `true`
/// if any active request was aborted synchronously in `engine`.
fn process_step_outputs(
    outputs: &[StepOutput],
    engine: &mut HighThroughputEngine,
    tokenizer: &llm_tokenizer::Tokenizer,
    active: &mut HashMap<u64, Active>,
    telemetry: &ServerTelemetry,
    has_in_flight: bool,
    pending_aborts: &mut Vec<u64>,
) -> bool {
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

    let mut stopped_early: Vec<u64> = Vec::new();
    let mut disconnected_ids: Vec<u64> = Vec::new();
    let mut completed_ids: Vec<u64> = Vec::new();
    let mut engine_cancel_ids: Vec<u64> = Vec::new();

    for o in outputs {
        match o {
            StepOutput::Token { request_id, token } => {
                if stopped_early.contains(request_id) || disconnected_ids.contains(request_id) {
                    continue;
                }
                if let Some(a) = active.get_mut(request_id) {
                    a.ids.push(*token);
                    a.generated_tokens += 1;
                    // When stop strings are configured, check incrementally per token so
                    // multi-token speculative rounds never over-count `generated_tokens`
                    // past the exact token that completed the stop string.
                    if !a.params.stop.is_empty() {
                        if a.decode_incremental(tokenizer, false) {
                            match emit_filtered_delta(*request_id, a, false) {
                                EmitOutcome::Continue => {}
                                EmitOutcome::StoppedEarly => {
                                    stopped_early.push(*request_id);
                                    completed_ids.push(*request_id);
                                    engine_cancel_ids.push(*request_id);
                                }
                                EmitOutcome::Disconnected => {
                                    disconnected_ids.push(*request_id);
                                    engine_cancel_ids.push(*request_id);
                                }
                            }
                        }
                    } else {
                        a.dirty = true;
                    }
                }
            }
            StepOutput::Finished {
                request_id,
                reason,
                token: Some(token),
            } => {
                if stopped_early.contains(request_id) || disconnected_ids.contains(request_id) {
                    continue;
                }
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
    for (&id, a) in active.iter_mut() {
        if !a.dirty || stopped_early.contains(&id) || disconnected_ids.contains(&id) {
            continue;
        }
        a.dirty = false;
        if a.decode_incremental(tokenizer, false) {
            match emit_filtered_delta(id, a, false) {
                EmitOutcome::Continue => {}
                EmitOutcome::StoppedEarly => {
                    stopped_early.push(id);
                    completed_ids.push(id);
                    engine_cancel_ids.push(id);
                }
                EmitOutcome::Disconnected => {
                    disconnected_ids.push(id);
                    engine_cancel_ids.push(id);
                }
            }
        }
    }
    for o in outputs {
        if let StepOutput::Finished {
            request_id, reason, ..
        } = o
        {
            if stopped_early.contains(request_id) || disconnected_ids.contains(request_id) {
                // Already finished/cancelled inside this step; no extra `engine.abort` needed
                // because the scheduler already finished the request!
                engine_cancel_ids.retain(|&cid| cid != *request_id);
                continue;
            }
            if let Some(a) = active.get_mut(request_id) {
                let _ = a.decode_incremental(tokenizer, true);
                match emit_filtered_delta(*request_id, a, true) {
                    EmitOutcome::StoppedEarly => {
                        completed_ids.push(*request_id);
                    }
                    EmitOutcome::Disconnected => {
                        disconnected_ids.push(*request_id);
                    }
                    EmitOutcome::Continue => {
                        let error = if *reason == StopReason::Cancelled && a.generated_tokens == 0 {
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
                                text: std::mem::take(&mut a.text),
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
        let finished = active.remove(&id);
        telemetry.on_finish(id, Instant::now());
        if let Some(a) = finished {
            let elapsed_s = a.admitted_at.elapsed().as_secs_f64();
            let tok_s = if elapsed_s > 1e-4 {
                a.generated_tokens as f64 / elapsed_s
            } else {
                0.0
            };
            tracing::debug!(
                req = id,
                prompt_tokens = a.prompt_len,
                completion_tokens = a.generated_tokens,
                elapsed_ms = format_args!("{:.1}", elapsed_s * 1000.0),
                tok_s = format_args!("{:.1}", tok_s),
                "request finished"
            );
        }
    }
    for id in disconnected_ids {
        let aborted = active.remove(&id);
        telemetry.on_abort(id);
        if let Some(a) = aborted {
            let elapsed_ms = a.admitted_at.elapsed().as_secs_f64() * 1000.0;
            tracing::debug!(
                req = id,
                prompt_tokens = a.prompt_len,
                completion_tokens = a.generated_tokens,
                elapsed_ms = format_args!("{:.1}", elapsed_ms),
                "request aborted"
            );
        }
    }
    let mut aborted_sync = false;
    for id in engine_cancel_ids {
        // CRITICAL: never call `engine.abort(id)` while `has_in_flight`
        // because `Scheduler::abort` shifts `running_index` used by `collect_step`.
        if has_in_flight {
            if !pending_aborts.contains(&id) {
                pending_aborts.push(id);
            }
        } else {
            engine.abort(id);
            aborted_sync = true;
        }
    }
    if aborted_sync {
        telemetry.update_scheduler_snap(snapshot_scheduler(engine));
    }
    aborted_sync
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_incremental_flush_preserves_multibyte_tail_on_boundary_mismatch() {
        let meta = gguf::TokenizerMeta {
            model: "llama".into(),
            pre: None,
            tokens: vec![
                "<unk>".into(),
                "a".into(),
                "b".into(),
                "c".into(),
                "é".into(),
            ],
            scores: vec![0.0, -1.0, -1.0, -1.0, -1.0],
            merges: vec![],
            token_types: vec![3, 1, 1, 1, 1],
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
            add_bos: false,
            add_eos: false,
            chat_template: None,
        };
        let tok = llm_tokenizer::Tokenizer::from_gguf(&meta, "test").expect("tok");
        let (tx, _rx) = mpsc::channel(4);
        let mut active = Active {
            ids: vec![1, 2, 4],
            generated_tokens: 3,
            text: "ab".into(),
            emitted_offset: 0,
            prefix_offset: 0,
            read_offset: 2,
            // Synthetic cached prefix longer than the newly decoded UTF-8 string
            // ("ab\u{FFFD}" is 5 bytes vs "▁abé" or similar boundary mismatch).
            prefix_text: Some("ab\u{FFFD}x".into()),
            dirty: true,
            admitted_at: Instant::now(),
            prompt_len: 1,
            preserve_special: false,
            params: SamplingParams::default(),
            reply: tx,
        };
        assert!(active.decode_incremental(&tok, true));
        assert!(
            active.text.ends_with('é'),
            "expected trailing 'é' to be emitted on flush, got {:?}",
            active.text
        );
    }
}
