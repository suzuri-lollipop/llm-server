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

use engine_core::{EngineConfig, SamplingParams, SequenceRequest, StopReason};
use engines::HighThroughputEngine;
use scheduler::StepOutput;
use tokio::sync::mpsc;

/// What the HTTP layer wants generated.
pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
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
        text: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
}

struct Active {
    ids: Vec<u32>,
    generated_tokens: usize,
    text: String,
    /// Rolling window cursors for O(1) incremental detokenization (avoids O(L^2)
    /// full-sequence re-decode on every step while preserving BPE/UTF-8 context).
    prefix_offset: usize,
    read_offset: usize,
    dirty: bool,
    prompt_len: usize,
    preserve_special: bool,
    params: SamplingParams,
    reply: mpsc::Sender<StreamEvent>,
}

impl Active {
    /// Decode only the newly appended tokens using a small rolling context window.
    /// Returns the newly produced UTF-8 delta (empty if incomplete multi-byte char).
    fn decode_incremental(
        &mut self,
        tokenizer: &llm_tokenizer::Tokenizer,
        flush: bool,
    ) -> Option<String> {
        if self.read_offset >= self.ids.len() {
            return None;
        }
        let skip_special = !self.preserve_special;
        let prefix_text = if self.read_offset > self.prefix_offset {
            tokenizer
                .decode(
                    &self.ids[self.prefix_offset..self.read_offset],
                    skip_special,
                )
                .unwrap_or_default()
        } else {
            String::new()
        };
        let new_text = tokenizer
            .decode(&self.ids[self.prefix_offset..], skip_special)
            .unwrap_or_default();
        if !flush && new_text.ends_with('\u{FFFD}') {
            return None;
        }
        if new_text.len() > prefix_text.len() && new_text.is_char_boundary(prefix_text.len()) {
            let delta = new_text[prefix_text.len()..].to_string();
            self.text.push_str(&delta);
            // Keep up to 6 prior tokens as prefix context for BPE spacing rules.
            self.prefix_offset = self.read_offset.saturating_sub(5);
            self.read_offset = self.ids.len();
            Some(delta)
        } else if flush {
            self.read_offset = self.ids.len();
            None
        } else {
            None
        }
    }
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
    let mut next_id = 1u64;
    let mut idle_ticks = 0u32;
    loop {
        // 1) admit new requests
        while let Ok(req) = rx.try_recv() {
            pending.push_back(req);
        }
        while let Some(req) = pending.pop_front() {
            let id = next_id;
            next_id += 1;
            let prompt_len = req.prompt_tokens.len();
            let seq = SequenceRequest::new(id, req.prompt_tokens.clone())
                .with_sampling(req.params.clone());
            match engine.enqueue(seq) {
                Ok(()) => {
                    active.insert(
                        id,
                        Active {
                            ids: Vec::new(),
                            generated_tokens: 0,
                            text: String::new(),
                            prefix_offset: 0,
                            read_offset: 0,
                            dirty: false,
                            prompt_len,
                            preserve_special: req.preserve_special,
                            params: req.params.clone(),
                            reply: req.reply,
                        },
                    );
                }
                Err(err) => {
                    let _ = req.reply.blocking_send(StreamEvent::Done {
                        reason: StopReason::Cancelled,
                        text: format!("error: {err}"),
                        prompt_tokens: prompt_len,
                        completion_tokens: 0,
                    });
                }
            }
        }
        // 2) step the engine (forward on the stream, post-processing overlapped)
        let ticket = match engine.submit_step() {
            Ok(Some(t)) => Some(t),
            Ok(None) => None,
            Err(err) => {
                tracing::error!("schedule failed: {err}");
                None
            }
        };
        let outputs = match ticket {
            Some(t) => match engine.collect_step(t) {
                Ok(o) => o,
                Err(err) => {
                    // the batch is lost: fail its requests instead of leaving
                    // clients waiting for tokens that never come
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
                            let _ = a.reply.blocking_send(StreamEvent::Done {
                                reason: StopReason::Cancelled,
                                text: format!("error: {err}"),
                                prompt_tokens: a.prompt_len,
                                completion_tokens: a.generated_tokens,
                            });
                        }
                    }
                    Vec::new()
                }
            },
            None => Vec::new(),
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
        // 3) process outputs: detokenize incrementally (O(1) per dirty request), stream, handle stops
        let mut finished: Vec<u64> = Vec::new();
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
                    token: None,
                    ..
                } => {
                    finished.push(*request_id);
                }
            }
        }
        let mut stopped_early: Vec<u64> = Vec::new();
        for (id, a) in active.iter_mut() {
            if !a.dirty {
                continue;
            }
            a.dirty = false;
            if let Some(delta) = a.decode_incremental(&tokenizer, false) {
                let delta_len = delta.len();
                let _ = a.reply.blocking_send(StreamEvent::Delta(delta));
                // Check stop strings only over the newly touched tail.
                if !a.params.stop.is_empty() {
                    let max_stop = a.params.stop.iter().map(|s| s.len()).max().unwrap_or(0);
                    let mut scan_from = a.text.len().saturating_sub(delta_len + max_stop);
                    while scan_from > 0 && !a.text.is_char_boundary(scan_from) {
                        scan_from -= 1;
                    }
                    let tail = &a.text[scan_from..];
                    if let Some(rel) = a
                        .params
                        .stop
                        .iter()
                        .filter_map(|s| tail.find(s.as_str()))
                        .min()
                    {
                        a.text.truncate(scan_from + rel);
                        let _ = a.reply.blocking_send(StreamEvent::Done {
                            reason: StopReason::StopString,
                            text: a.text.clone(),
                            prompt_tokens: a.prompt_len,
                            completion_tokens: a.generated_tokens,
                        });
                        stopped_early.push(*id);
                        finished.push(*id);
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
                    if let Some(delta) = a.decode_incremental(&tokenizer, true) {
                        let _ = a.reply.blocking_send(StreamEvent::Delta(delta));
                    }
                    let _ = a.reply.blocking_send(StreamEvent::Done {
                        reason: *reason,
                        text: a.text.clone(),
                        prompt_tokens: a.prompt_len,
                        completion_tokens: a.generated_tokens,
                    });
                    finished.push(*request_id);
                }
            }
        }
        for id in finished {
            if active.remove(&id).is_some() {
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
        // 4) idle handling
        if outputs.is_empty() && pending.is_empty() {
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
