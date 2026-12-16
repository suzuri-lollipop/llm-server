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
use engines::{ForwardStream, HighThroughputEngine};
use scheduler::StepOutput;
use tokio::sync::mpsc;

/// What the HTTP layer wants generated.
pub struct GenerationRequest {
    pub prompt_tokens: Vec<u32>,
    pub params: SamplingParams,
    /// When true, special think open/close tokens separate generated output
    /// into [`StreamEvent::ReasoningDelta`] vs [`StreamEvent::Delta`].
    pub parse_thinking: bool,
    /// True when the prompt itself ended with an unclosed think open token.
    pub starts_in_thinking: bool,
    pub reply: mpsc::Sender<StreamEvent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    ReasoningDelta(String),
    Delta(String),
    Done {
        reason: StopReason,
        text: String,
        reasoning: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    },
}

#[derive(Default)]
struct DecStream {
    ids: Vec<u32>,
    text: String,
    /// Rolling window cursors for O(1) incremental detokenization (avoids O(L^2)
    /// full-sequence re-decode on every step while preserving BPE/UTF-8 context).
    prefix_offset: usize,
    read_offset: usize,
    dirty: bool,
}

impl DecStream {
    fn push(&mut self, token: u32) {
        self.ids.push(token);
        self.dirty = true;
    }

    /// Decode only the newly appended tokens using a small rolling context window.
    /// Returns the newly produced UTF-8 delta (empty if incomplete multi-byte char).
    fn decode_incremental(
        &mut self,
        tokenizer: &llm_tokenizer::Tokenizer,
        flush: bool,
    ) -> Option<String> {
        self.dirty = false;
        if self.read_offset >= self.ids.len() {
            if flush {
                self.prefix_offset = self.ids.len();
            }
            return None;
        }
        let prefix_text = if self.read_offset > self.prefix_offset {
            tokenizer
                .decode(&self.ids[self.prefix_offset..self.read_offset], true)
                .unwrap_or_default()
        } else {
            String::new()
        };
        let new_text = tokenizer
            .decode(&self.ids[self.prefix_offset..], true)
            .unwrap_or_default();
        if !flush && new_text.ends_with('\u{FFFD}') {
            return None;
        }
        if new_text.len() > prefix_text.len() && new_text.is_char_boundary(prefix_text.len()) {
            let delta = new_text[prefix_text.len()..].to_string();
            self.text.push_str(&delta);
            // Keep up to 6 prior tokens as prefix context for BPE spacing rules;
            // reset context on a hard boundary flush (think switch or completion).
            self.prefix_offset = if flush {
                self.ids.len()
            } else {
                self.read_offset.saturating_sub(5)
            };
            self.read_offset = self.ids.len();
            Some(delta)
        } else if flush {
            self.read_offset = self.ids.len();
            self.prefix_offset = self.ids.len();
            None
        } else {
            None
        }
    }
}

/// Token-ID-driven two-channel incremental decoder that separates reasoning
/// tokens (inside `<think...>` .. `</think...>`) from visible answer content
/// before `skip_special_tokens` strips special control tokens.
struct ThinkDecoder {
    content: DecStream,
    reasoning: DecStream,
    in_thinking: bool,
    think_open: Option<u32>,
    think_close: Option<u32>,
    total_tokens: usize,
}

impl ThinkDecoder {
    fn new(think_tags: Option<(u32, u32)>, starts_in_thinking: bool) -> Self {
        let (think_open, think_close) = match think_tags {
            Some((o, c)) => (Some(o), Some(c)),
            None => (None, None),
        };
        Self {
            content: DecStream::default(),
            reasoning: DecStream::default(),
            in_thinking: think_open.is_some() && starts_in_thinking,
            think_open,
            think_close,
            total_tokens: 0,
        }
    }

    fn push_token(
        &mut self,
        token: u32,
        tokenizer: &llm_tokenizer::Tokenizer,
        out: &mut Vec<StreamEvent>,
    ) {
        self.total_tokens += 1;
        if Some(token) == self.think_open {
            if !self.in_thinking {
                if let Some(delta) = self.content.decode_incremental(tokenizer, true) {
                    out.push(StreamEvent::Delta(delta));
                }
                self.in_thinking = true;
            }
            return;
        }
        if Some(token) == self.think_close {
            if self.in_thinking {
                if let Some(delta) = self.reasoning.decode_incremental(tokenizer, true) {
                    out.push(StreamEvent::ReasoningDelta(delta));
                }
                self.in_thinking = false;
            }
            return;
        }
        if self.in_thinking {
            self.reasoning.push(token);
        } else {
            self.content.push(token);
        }
    }

    fn flush(
        &mut self,
        tokenizer: &llm_tokenizer::Tokenizer,
        final_flush: bool,
        out: &mut Vec<StreamEvent>,
    ) {
        if self.reasoning.dirty || final_flush {
            if let Some(delta) = self.reasoning.decode_incremental(tokenizer, final_flush) {
                out.push(StreamEvent::ReasoningDelta(delta));
            }
        }
        if self.content.dirty || final_flush {
            if let Some(delta) = self.content.decode_incremental(tokenizer, final_flush) {
                out.push(StreamEvent::Delta(delta));
            }
        }
    }
}

struct Active {
    dec: ThinkDecoder,
    pending_events: Vec<StreamEvent>,
    prompt_len: usize,
    params: SamplingParams,
    reply: mpsc::Sender<StreamEvent>,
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
        mut engine: HighThroughputEngine,
        eos_token_id: Option<u32>,
        use_stream: bool,
        spec_k: usize,
        tokenizer: Arc<llm_tokenizer::Tokenizer>,
        record_profile: Option<String>,
    ) -> anyhow::Result<Self> {
        if use_stream {
            let stream = Arc::new(ForwardStream::new(Arc::clone(engine.backend())));
            engine = engine.with_stream(stream);
        }
        if spec_k > 0 {
            engine = engine.with_spec_k(spec_k);
            if engine.spec_k() > 0 {
                tracing::info!(
                    spec_k = engine.spec_k(),
                    "DFly2 speculative decoding enabled"
                );
            }
        }
        engine.scheduler_mut().eos_token_id = eos_token_id;
        let (tx, rx) = std::sync::mpsc::channel::<GenerationRequest>();
        let cfg = engine.config().clone();
        let alive = Arc::new(AtomicBool::new(true));
        let alive_thread = Arc::clone(&alive);
        let thread = std::thread::Builder::new()
            .name("engine-core".into())
            .spawn(move || {
                set_thread_tokenizer(tokenizer);
                run(engine, rx, alive_thread, record_profile)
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
    let _guard = AliveGuard(alive);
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
    let think_tags = tokenizer.think_token_ids();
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
                    let tags = if req.parse_thinking { think_tags } else { None };
                    active.insert(
                        id,
                        Active {
                            dec: ThinkDecoder::new(tags, req.starts_in_thinking),
                            pending_events: Vec::new(),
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
                        reasoning: String::new(),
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
                                reasoning: a.dec.reasoning.text,
                                prompt_tokens: a.prompt_len,
                                completion_tokens: a.dec.total_tokens,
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
                StepOutput::Token { request_id, token }
                | StepOutput::Finished {
                    request_id,
                    token: Some(token),
                    ..
                } => {
                    if let Some(a) = active.get_mut(request_id) {
                        a.dec.push_token(*token, &tokenizer, &mut a.pending_events);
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
            a.dec.flush(&tokenizer, false, &mut a.pending_events);
            if a.pending_events.is_empty() {
                continue;
            }
            let mut content_delta_bytes = 0usize;
            for ev in a.pending_events.drain(..) {
                if let StreamEvent::Delta(ref d) = ev {
                    content_delta_bytes += d.len();
                }
                let _ = a.reply.blocking_send(ev);
            }
            // Check stop strings only over the newly touched visible content tail.
            if content_delta_bytes > 0 && !a.params.stop.is_empty() {
                let max_stop = a.params.stop.iter().map(|s| s.len()).max().unwrap_or(0);
                let mut scan_from = a
                    .dec
                    .content
                    .text
                    .len()
                    .saturating_sub(content_delta_bytes + max_stop);
                while scan_from > 0 && !a.dec.content.text.is_char_boundary(scan_from) {
                    scan_from -= 1;
                }
                let tail = &a.dec.content.text[scan_from..];
                if let Some(rel) = a
                    .params
                    .stop
                    .iter()
                    .filter_map(|s| tail.find(s.as_str()))
                    .min()
                {
                    a.dec.content.text.truncate(scan_from + rel);
                    let _ = a.reply.blocking_send(StreamEvent::Done {
                        reason: StopReason::StopString,
                        text: a.dec.content.text.clone(),
                        reasoning: a.dec.reasoning.text.clone(),
                        prompt_tokens: a.prompt_len,
                        completion_tokens: a.dec.total_tokens,
                    });
                    stopped_early.push(*id);
                    finished.push(*id);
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
                    a.dec.flush(&tokenizer, true, &mut a.pending_events);
                    for ev in a.pending_events.drain(..) {
                        let _ = a.reply.blocking_send(ev);
                    }
                    let _ = a.reply.blocking_send(StreamEvent::Done {
                        reason: *reason,
                        text: a.dec.content.text.clone(),
                        reasoning: a.dec.reasoning.text.clone(),
                        prompt_tokens: a.prompt_len,
                        completion_tokens: a.dec.total_tokens,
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a small byte-level GPT-2 BPE tokenizer that handles arbitrary
    /// UTF-8 (including multi-byte Japanese characters split across byte tokens)
    /// plus Hy4 `<think:opensource>` / `</think:opensource>` special tokens.
    fn hy4_byte_tokenizer() -> llm_tokenizer::Tokenizer {
        // GPT-2 byte-to-unicode mapping (256 single-byte tokens)
        let mut bs: Vec<u8> = (b'!'..=b'~')
            .chain(0xA1u8..=0xACu8)
            .chain(0xAEu8..=0xFFu8)
            .collect();
        let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
        let mut n = 0u32;
        for b in 0u8..=255u8 {
            if !bs.contains(&b) {
                bs.push(b);
                cs.push(256 + n);
                n += 1;
            }
        }
        let mut byte_tokens = vec![String::new(); 256];
        for (b, c) in bs.into_iter().zip(cs) {
            byte_tokens[b as usize] = char::from_u32(c).unwrap().to_string();
        }
        let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        let mut token_types = vec![2, 3, 3];
        for t in byte_tokens {
            tokens.push(t);
            token_types.push(1);
        }
        tokens.push("<think:opensource>".into());
        token_types.push(4);
        tokens.push("</think:opensource>".into());
        token_types.push(4);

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
            chat_template: None,
        };
        llm_tokenizer::Tokenizer::from_gguf(&meta, "test-hy4").unwrap()
    }

    #[test]
    fn splits_hy4_thinking_and_utf8_content_across_speculative_batch() {
        let tok = hy4_byte_tokenizer();
        let tags = tok.think_token_ids().expect("Hy4 think tags");
        let (open_id, close_id) = tags;

        let reason_ids = tok.encode("思考中：朝の描写。", false).unwrap();
        let content_ids = tok.encode("朝の光は、いつも少し遅れて。", false).unwrap();

        // Simulate Hy4 default prompt: starts inside `<think:opensource>`,
        // emits reasoning tokens, then `</think:opensource>`, then Japanese content.
        // Feed in chunks of 3 tokens (like speculative decoding batches).
        let mut all_ids = Vec::new();
        all_ids.extend_from_slice(&reason_ids);
        all_ids.push(close_id);
        all_ids.extend_from_slice(&content_ids);

        let mut dec = ThinkDecoder::new(Some(tags), true);
        let mut events = Vec::new();
        for chunk in all_ids.chunks(3) {
            for &id in chunk {
                dec.push_token(id, &tok, &mut events);
            }
            dec.flush(&tok, false, &mut events);
        }
        dec.flush(&tok, true, &mut events);

        let mut got_reason = String::new();
        let mut got_content = String::new();
        let mut saw_content = false;
        for ev in &events {
            match ev {
                StreamEvent::ReasoningDelta(s) => {
                    assert!(
                        !saw_content,
                        "reasoning delta arrived after content delta: {events:?}"
                    );
                    got_reason.push_str(s);
                }
                StreamEvent::Delta(s) => {
                    saw_content = true;
                    got_content.push_str(s);
                }
                StreamEvent::Done { .. } => unreachable!(),
            }
        }
        assert_eq!(got_reason, "思考中：朝の描写。");
        assert_eq!(got_content, "朝の光は、いつも少し遅れて。");
        assert_eq!(dec.reasoning.text, "思考中：朝の描写。");
        assert_eq!(dec.content.text, "朝の光は、いつも少し遅れて。");
        assert_eq!(dec.total_tokens, all_ids.len());
        assert_ne!(open_id, close_id);
    }

    #[test]
    fn handles_explicit_open_tag_and_empty_or_truncated_thinking() {
        let tok = hy4_byte_tokenizer();
        let tags = tok.think_token_ids().unwrap();
        let (open_id, close_id) = tags;

        // 1) Starts outside thinking, model emits `<think:opensource>計画</think:opensource>本文`
        let mut seq = vec![open_id];
        seq.extend(tok.encode("計画", false).unwrap());
        seq.push(close_id);
        seq.extend(tok.encode("本文", false).unwrap());

        let mut dec = ThinkDecoder::new(Some(tags), false);
        let mut events = Vec::new();
        for &id in &seq {
            dec.push_token(id, &tok, &mut events);
            dec.flush(&tok, false, &mut events);
        }
        dec.flush(&tok, true, &mut events);
        assert_eq!(dec.reasoning.text, "計画");
        assert_eq!(dec.content.text, "本文");

        // 2) Starts inside thinking, immediately closes -> empty reasoning, only content
        let mut dec2 = ThinkDecoder::new(Some(tags), true);
        let mut ev2 = Vec::new();
        dec2.push_token(close_id, &tok, &mut ev2);
        for id in tok.encode("回答", false).unwrap() {
            dec2.push_token(id, &tok, &mut ev2);
        }
        dec2.flush(&tok, true, &mut ev2);
        assert!(dec2.reasoning.text.is_empty());
        assert_eq!(dec2.content.text, "回答");
        assert!(ev2.iter().all(|e| matches!(e, StreamEvent::Delta(_))));

        // 3) Truncated mid-thinking (e.g. max_tokens reached before close tag)
        let mut dec3 = ThinkDecoder::new(Some(tags), true);
        let mut ev3 = Vec::new();
        for id in tok.encode("途中まで思考", false).unwrap() {
            dec3.push_token(id, &tok, &mut ev3);
            dec3.flush(&tok, false, &mut ev3);
        }
        dec3.flush(&tok, true, &mut ev3);
        assert_eq!(dec3.reasoning.text, "途中まで思考");
        assert!(dec3.content.text.is_empty());
        assert!(ev3
            .iter()
            .all(|e| matches!(e, StreamEvent::ReasoningDelta(_))));
    }

    /// Smoke-test against the real `Hy4-flash-NVFP4.basalt` tokenizer metadata
    /// when present locally (header/meta mmap only; does not load weights).
    #[test]
    fn real_hy4_basalt_pack_think_separation_and_template() {
        let candidates = [
            std::env::var("HY4_BASALT_PACK").ok(),
            Some("models/Hy4-flash-NVFP4.basalt".to_string()),
            Some("/home/suzuri/projects/llm-launcher/data/hf/hub/models--jesdga--Hy4-flash-Basalt/snapshots/598f2ceedba9e1e5821dcb1c83e8530707069928/Hy4-flash-NVFP4.basalt".to_string()),
        ];
        let Some(path) = candidates
            .into_iter()
            .flatten()
            .find(|p| std::path::Path::new(p).exists())
        else {
            return;
        };
        let pack = basalt::Pack::open(&path).expect("open basalt header");
        let meta = pack.tokenizer_meta().expect("read tokenizer meta");
        let tok = llm_tokenizer::Tokenizer::from_gguf(&meta, "Hy4-flash").expect("build tokenizer");

        let tags = tok.think_token_ids().expect("Hy4 think tags present");
        assert_eq!(tags, (120029, 120030));
        assert_eq!(
            tok.supported_reasoning_efforts(),
            Some(&["none", "high", "max"][..])
        );

        let msgs = [llm_tokenizer::ChatMessage {
            role: "user".into(),
            content: serde_json::Value::String("長い文章を作成して".into()),
            reasoning_content: None,
        }];
        let p_def = tok.apply_chat_template(&msgs, true).expect("default tpl");
        assert!(p_def.contains("reasoning_effort:high"), "{p_def}");
        assert!(p_def.ends_with("<think:opensource>"), "{p_def}");
        let ids_def = tok.encode(&p_def, tok.add_bos).unwrap();
        assert!(tok.prompt_starts_in_thinking(&ids_def));

        let p_off = tok
            .apply_chat_template_with_options(
                &msgs,
                true,
                &llm_tokenizer::ChatTemplateOptions {
                    enable_thinking: Some(false),
                    reasoning_effort: Some("none".into()),
                },
            )
            .expect("no_think tpl");
        assert!(p_off.contains("reasoning_effort:no_think"), "{p_off}");
        assert!(
            p_off.ends_with("<think:opensource></think:opensource>"),
            "{p_off}"
        );
        let ids_off = tok.encode(&p_off, tok.add_bos).unwrap();
        assert!(!tok.prompt_starts_in_thinking(&ids_off));

        let p_max = tok
            .apply_chat_template_with_options(
                &msgs,
                true,
                &llm_tokenizer::ChatTemplateOptions {
                    enable_thinking: Some(true),
                    reasoning_effort: Some("max".into()),
                },
            )
            .expect("max tpl");
        assert!(p_max.contains("reasoning_effort:max"), "{p_max}");
        assert!(tok.prompt_starts_in_thinking(&tok.encode(&p_max, tok.add_bos).unwrap()));

        // Verify ThinkDecoder splits the exact failure pattern reported by the user.
        let mut gen_ids = tok
            .encode(
                "ユーザーは「長い文章を作成して」とだけ言っている。では出力作成へ。",
                false,
            )
            .unwrap();
        gen_ids.push(tags.1); // </think:opensource>
        gen_ids.extend(
            tok.encode("朝の光は、いつも少し遅れてこの部屋に入ってくる。", false)
                .unwrap(),
        );
        let mut dec = ThinkDecoder::new(Some(tags), true);
        let mut events = Vec::new();
        for chunk in gen_ids.chunks(4) {
            for &id in chunk {
                dec.push_token(id, &tok, &mut events);
            }
            dec.flush(&tok, false, &mut events);
        }
        dec.flush(&tok, true, &mut events);
        assert_eq!(
            dec.reasoning.text,
            "ユーザーは「長い文章を作成して」とだけ言っている。では出力作成へ。"
        );
        assert_eq!(
            dec.content.text,
            "朝の光は、いつも少し遅れてこの部屋に入ってくる。"
        );
    }
}
