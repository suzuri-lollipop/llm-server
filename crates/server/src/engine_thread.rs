//! Engine thread: owns the high-throughput engine and the forward stream.
//!
//! HTTP handlers hand over [`GenerationRequest`]s; the loop below admits
//! them, steps the engine and pushes incremental text to each request's
//! channel. Detokenization of step N-1 overlaps the forward of step N.

use std::collections::{HashMap, VecDeque};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::Duration;

use engine_core::{EngineConfig, SamplingParams, SequenceRequest, StopReason};
use engines::{ForwardStream, HighThroughputEngine};
use scheduler::StepOutput;
use tokio::sync::mpsc;

/// What the HTTP layer wants generated.
pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub params: SamplingParams,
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
    text: String,
    prompt_len: usize,
    params: SamplingParams,
    reply: mpsc::Sender<StreamEvent>,
}

pub struct EngineHandle {
    pub tx: Sender<GenerationRequest>,
    pub config: EngineConfig,
    #[allow(dead_code)]
    pub thread: std::thread::JoinHandle<()>,
}

impl EngineHandle {
    pub fn spawn(
        config: EngineConfig,
        model: Arc<dyn engine_core::CausalLM>,
        backend: Arc<dyn engine_core::ComputeBackend>,
        eos_token_id: Option<u32>,
        use_stream: bool,
        tokenizer: Arc<llm_tokenizer::Tokenizer>,
    ) -> anyhow::Result<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<GenerationRequest>();
        let cfg = config.clone();
        let thread = std::thread::Builder::new()
            .name("engine-core".into())
            .spawn(move || {
                set_thread_tokenizer(tokenizer);
                run(config, model, backend, eos_token_id, use_stream, rx)
            })?;
        Ok(Self {
            tx,
            config: cfg,
            thread,
        })
    }

    pub fn submit(&self, req: GenerationRequest) -> anyhow::Result<()> {
        self.tx
            .send(req)
            .map_err(|_| anyhow::anyhow!("engine thread stopped"))
    }
}

fn run(
    config: EngineConfig,
    model: Arc<dyn engine_core::CausalLM>,
    backend: Arc<dyn engine_core::ComputeBackend>,
    eos: Option<u32>,
    use_stream: bool,
    rx: Receiver<GenerationRequest>,
) {
    let mut engine = match HighThroughputEngine::new(config.clone(), model, backend.clone()) {
        Ok(e) => e,
        Err(err) => {
            tracing::error!("engine init failed: {err}");
            return;
        }
    };
    if use_stream {
        let stream = Arc::new(ForwardStream::new(Arc::clone(&backend)));
        engine = engine.with_stream(stream);
    }
    engine.scheduler_mut().eos_token_id = eos;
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
                            text: String::new(),
                            prompt_len,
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
                        engine.scheduler_mut().abort(id);
                        if let Some(a) = active.remove(&id) {
                            let _ = a.reply.blocking_send(StreamEvent::Done {
                                reason: StopReason::Cancelled,
                                text: format!("error: {err}"),
                                prompt_tokens: a.prompt_len,
                                completion_tokens: a.ids.len(),
                            });
                        }
                    }
                    Vec::new()
                }
            },
            None => Vec::new(),
        };
        let sched = engine.scheduler();
        if sched.metrics.steps % 50 == 0 && !outputs.is_empty() {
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
            tracing::debug!(
                "step {}: running {} waiting {} cache hit {:.1}%",
                sched.metrics.steps,
                sched.num_running(),
                sched.num_waiting(),
                100.0 * sched.metrics.cache_hit_tokens as f64
                    / (sched.metrics.cache_hit_tokens + sched.metrics.prefill_tokens).max(1) as f64
            );
        }
        // 3) process outputs: detokenize incrementally, stream, handle stops
        let mut finished: Vec<u64> = Vec::new();
        for o in &outputs {
            match o {
                StepOutput::Token { request_id, token }
                | StepOutput::Finished {
                    request_id,
                    token: Some(token),
                    ..
                } => {
                    if let Some(a) = active.get_mut(request_id) {
                        a.ids.push(*token);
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
        for (id, a) in active.iter_mut() {
            if a.ids.is_empty() {
                continue;
            }
            let full = tokenizer.decode(&a.ids, true).unwrap_or_default();
            if full.len() > a.text.len() {
                let delta = full[a.text.len()..].to_string();
                a.text = full;
                let _ = a.reply.blocking_send(StreamEvent::Delta(delta));
            }
            // stop strings
            if let Some(pos) = a
                .params
                .stop
                .iter()
                .filter_map(|s| a.text.find(s.as_str()))
                .min()
            {
                a.text.truncate(pos);
                let _ = a.reply.blocking_send(StreamEvent::Done {
                    reason: StopReason::StopString,
                    text: a.text.clone(),
                    prompt_tokens: a.prompt_len,
                    completion_tokens: a.ids.len(),
                });
                finished.push(*id);
            }
        }
        for o in &outputs {
            if let StepOutput::Finished {
                request_id, reason, ..
            } = o
            {
                if let Some(a) = active.get_mut(request_id) {
                    let full = tokenizer.decode(&a.ids, true).unwrap_or_default();
                    if full.len() > a.text.len() {
                        let _ = a
                            .reply
                            .blocking_send(StreamEvent::Delta(full[a.text.len()..].to_string()));
                        a.text = full;
                    }
                    let _ = a.reply.blocking_send(StreamEvent::Done {
                        reason: *reason,
                        text: a.text.clone(),
                        prompt_tokens: a.prompt_len,
                        completion_tokens: a.ids.len(),
                    });
                    finished.push(*request_id);
                }
            }
        }
        for id in finished {
            if active.remove(&id).is_some() {
                engine.scheduler_mut().abort(id);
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
