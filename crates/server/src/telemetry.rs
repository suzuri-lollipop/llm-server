//! Live throughput/slot telemetry (`GET /metrics`, `GET /slots`) and
//! per-GPU VRAM + Host RAM breakdown reporting (`GET /v1/meminfo`).

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use engine_core::SchedulerConfig;

const HISTORY_LEN: usize = 60;
const REQUEST_RING_LEN: usize = 128;
const DECODE_WINDOW_S: f64 = 3.0;
const MIN_DECODE_SPAN_S: f64 = 0.20;
const LIVE_LOOKBACK_S: f64 = 1.25;
const PREFILL_STEPS_WINDOW_S: f64 = 3.0;
const MAX_DISPLAY_SLOTS: usize = 32;

fn unix_now_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

/// Snapshot of live scheduler state captured on the engine thread.
#[derive(Clone, Debug, Default)]
pub struct SchedulerSnap {
    pub running: usize,
    pub waiting: usize,
    pub used_blocks: usize,
    pub total_blocks: usize,
    pub cached_blocks: usize,
    pub block_size: usize,
    /// Per-running-request `(request_id, num_computed_tokens, num_cached_tokens)`.
    pub running_progress: Vec<(u64, usize, usize)>,
}

/// Per-request decode contribution in a collected step.
#[derive(Clone, Copy, Debug)]
pub struct StepDecodeItem {
    pub request_id: u64,
    pub emitted: usize,
    pub drafts_offered: usize,
    pub drafts_accepted: usize,
}

/// Per-request prefill contribution in a collected step.
#[derive(Clone, Copy, Debug)]
pub struct StepPrefillItem {
    pub request_id: u64,
    pub prefill_tokens: usize,
    pub emitted: usize,
}

#[derive(Clone, Debug, Default)]
struct SlotLast {
    ctx_used: usize,
    drafts_offered: u64,
    drafts_accepted: u64,
}

struct TrackedReq {
    slot: Option<usize>,
    arrival_unix_s: f64,
    admitted_at: Instant,
    first_token_at: Option<Instant>,
    prompt_tokens: usize,
    cached_tokens: usize,
    prefill_done: usize,
    generated: usize,
    drafts_offered: u64,
    drafts_accepted: u64,
    prefill_steps_tokens: usize,
    prefill_steps_s: f64,
    prefill_tok_s: Option<f64>,
    decode_window: VecDeque<(Instant, usize)>,
}

impl TrackedReq {
    fn decode_tok_s(&self, now: Instant) -> f64 {
        let mut total = 0usize;
        let mut oldest: Option<Instant> = None;
        for &(t, n) in &self.decode_window {
            if now.saturating_duration_since(t).as_secs_f64() <= DECODE_WINDOW_S {
                if oldest.is_none() {
                    oldest = Some(t);
                }
                total += n;
            }
        }
        if total == 0 {
            return 0.0;
        }
        let anchor = match self.first_token_at {
            Some(ft) => {
                let win_start = now
                    .checked_sub(Duration::from_secs_f64(DECODE_WINDOW_S))
                    .unwrap_or(ft);
                if ft > win_start {
                    ft
                } else {
                    win_start
                }
            }
            None => oldest.unwrap_or(now),
        };
        let span = now
            .saturating_duration_since(anchor)
            .as_secs_f64()
            .max(MIN_DECODE_SPAN_S);
        total as f64 / span
    }

    fn state_str(&self) -> &'static str {
        if self.first_token_at.is_some() || self.generated > 0 {
            "decoding"
        } else {
            "prefill"
        }
    }
}

#[derive(Clone, Debug)]
struct FinishedRequest {
    time: f64,
    prompt_ms: f64,
    first_engine_token_s: f64,
    prompt_tokens: usize,
    reused: usize,
    output_tokens: usize,
    prefill_tok_s: Option<f64>,
    decode_tok_s: Option<f64>,
}

struct TelemetryInner {
    max_slots: usize,
    slot_total: usize,
    slot_owners: Vec<Option<u64>>,
    slot_last: Vec<SlotLast>,
    reqs: HashMap<u64, TrackedReq>,
    in_flight_prefill: bool,
    in_flight_decode: bool,
    /// Completed prefill steps: `(when, prefill_tokens, step_dt_s)`.
    prefill_steps: VecDeque<(Instant, usize, f64)>,
    /// Completed decode steps: `(when, slot, emitted_tokens, step_dt_s)`.
    decode_steps: VecDeque<(Instant, usize, usize, f64)>,
    /// Batch-level decode steps (pushed once per step, NOT once per slot):
    /// `(when, total_emitted_tokens, step_dt_s)`.
    decode_batch_steps: VecDeque<(Instant, usize, f64)>,
    /// Last completed prefill burst: `(tok_s, prompt_tokens, cached_tokens)`.
    last_prefill: Option<(f64, usize, usize)>,
    sched_snap: SchedulerSnap,
    history_tok_s: VecDeque<f64>,
    history_prefill_tok_s: VecDeque<f64>,
    history_slot_tok_s: Vec<VecDeque<f64>>,
    requests: VecDeque<FinishedRequest>,
}

impl TelemetryInner {
    fn ensure_slot(&mut self) -> Option<usize> {
        if let Some(idx) = self.slot_owners.iter().position(|o| o.is_none()) {
            return Some(idx);
        }
        if self.slot_total < self.max_slots {
            let idx = self.slot_total;
            self.slot_total += 1;
            self.slot_owners.push(None);
            self.slot_last.push(SlotLast::default());
            let pad = self.history_tok_s.len();
            let mut hist = VecDeque::with_capacity(HISTORY_LEN);
            for _ in 0..pad {
                hist.push_back(0.0);
            }
            self.history_slot_tok_s.push(hist);
            return Some(idx);
        }
        // Leave excess queued requests unslotted instead of aliasing onto the last slot.
        None
    }

    fn prune_steps(&mut self, now: Instant) {
        while let Some(&(t, _, _)) = self.prefill_steps.front() {
            if now.saturating_duration_since(t).as_secs_f64() > PREFILL_STEPS_WINDOW_S {
                self.prefill_steps.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(t, _, _, _)) = self.decode_steps.front() {
            if now.saturating_duration_since(t).as_secs_f64() > DECODE_WINDOW_S {
                self.decode_steps.pop_front();
            } else {
                break;
            }
        }
        while let Some(&(t, _, _)) = self.decode_batch_steps.front() {
            if now.saturating_duration_since(t).as_secs_f64() > DECODE_WINDOW_S {
                self.decode_batch_steps.pop_front();
            } else {
                break;
            }
        }
    }

    fn prefill_rate_window(&self, now: Instant, window_s: f64) -> Option<f64> {
        let mut sum_tok = 0usize;
        let mut sum_dt = 0.0f64;
        for &(t, tok, dt) in self.prefill_steps.iter().rev() {
            if now.saturating_duration_since(t).as_secs_f64() <= window_s {
                sum_tok += tok;
                sum_dt += dt;
            } else {
                break;
            }
        }
        if sum_tok > 0 && sum_dt >= 1e-4 {
            Some(sum_tok as f64 / sum_dt)
        } else {
            None
        }
    }

    fn live_prefill_tok_s(&self, now: Instant) -> f64 {
        if let Some(rate) = self.prefill_rate_window(now, LIVE_LOOKBACK_S) {
            return rate;
        }
        if self.in_flight_prefill {
            if let Some(&(_, tok, dt)) = self.prefill_steps.back() {
                if dt >= 1e-4 {
                    return tok as f64 / dt;
                }
            }
        }
        0.0
    }

    fn batch_decode_rate_window(&self, now: Instant, window_s: f64) -> Option<f64> {
        let mut sum_tok = 0usize;
        let mut sum_dt = 0.0f64;
        for &(t, tok, dt) in self.decode_batch_steps.iter().rev() {
            if now.saturating_duration_since(t).as_secs_f64() <= window_s {
                sum_tok += tok;
                sum_dt += dt;
            } else {
                break;
            }
        }
        if sum_tok > 0 && sum_dt >= 1e-4 {
            Some(sum_tok as f64 / sum_dt)
        } else {
            None
        }
    }

    fn decode_rates(&self, now: Instant) -> (f64, Vec<f64>) {
        let mut slot_rates = vec![0.0f64; self.slot_total];
        let mut active_sum = 0.0f64;
        for (slot_idx, owner) in self.slot_owners.iter().enumerate() {
            if let Some(req_id) = owner {
                if let Some(req) = self.reqs.get(req_id) {
                    let r = req.decode_tok_s(now);
                    slot_rates[slot_idx] = r;
                    active_sum += r;
                }
            }
        }
        if active_sum > 0.0 || !self.reqs.is_empty() {
            return (active_sum, slot_rates);
        }
        // Preserve sub-second burst visibility for 1.25s after a fast request finishes.
        let mut per_slot: HashMap<usize, (usize, f64)> = HashMap::new();
        for &(t, slot, tok, dt) in self.decode_steps.iter().rev() {
            if now.saturating_duration_since(t).as_secs_f64() <= LIVE_LOOKBACK_S {
                let e = per_slot.entry(slot).or_insert((0, 0.0));
                e.0 += tok;
                e.1 += dt;
            } else {
                break;
            }
        }
        for (slot, (tok, dt)) in per_slot {
            if slot < slot_rates.len() && dt >= 1e-4 {
                slot_rates[slot] = tok as f64 / dt;
            }
        }
        let agg = self
            .batch_decode_rate_window(now, LIVE_LOOKBACK_S)
            .unwrap_or(0.0);
        (agg, slot_rates)
    }

    fn sample_1hz(&mut self, now: Instant) {
        self.prune_steps(now);
        let prefill_1s = self.prefill_rate_window(now, 1.05).unwrap_or(0.0);
        let (decode_agg, slot_rates) = if !self.reqs.is_empty() {
            self.decode_rates(now)
        } else {
            let mut per_slot = vec![0.0f64; self.slot_total];
            let mut per_slot_acc: HashMap<usize, (usize, f64)> = HashMap::new();
            for &(t, slot, tok, dt) in self.decode_steps.iter().rev() {
                if now.saturating_duration_since(t).as_secs_f64() <= 1.05 {
                    let e = per_slot_acc.entry(slot).or_insert((0, 0.0));
                    e.0 += tok;
                    e.1 += dt;
                } else {
                    break;
                }
            }
            for (slot, (tok, dt)) in per_slot_acc {
                if slot < per_slot.len() && dt >= 1e-4 {
                    per_slot[slot] = tok as f64 / dt;
                }
            }
            let agg = self.batch_decode_rate_window(now, 1.05).unwrap_or(0.0);
            (agg, per_slot)
        };

        if self.history_tok_s.len() >= HISTORY_LEN {
            self.history_tok_s.pop_front();
        }
        self.history_tok_s.push_back(round1(decode_agg));

        if self.history_prefill_tok_s.len() >= HISTORY_LEN {
            self.history_prefill_tok_s.pop_front();
        }
        self.history_prefill_tok_s.push_back(round1(prefill_1s));

        for (i, hist) in self.history_slot_tok_s.iter_mut().enumerate() {
            if hist.len() >= HISTORY_LEN {
                hist.pop_front();
            }
            let r = slot_rates.get(i).copied().unwrap_or(0.0);
            hist.push_back(round1(r));
        }
    }
}

pub struct ServerTelemetry {
    model_id: String,
    model_label: String,
    scheduler_cfg: SchedulerConfig,
    kv_cache_dtype: String,
    spec_k: usize,
    inner: Mutex<TelemetryInner>,
}

impl ServerTelemetry {
    pub fn new(
        model_id: String,
        scheduler_cfg: SchedulerConfig,
        kv_cache_dtype: String,
        spec_k: usize,
        explicit_max_seqs: Option<usize>,
    ) -> Self {
        let model_label = Path::new(&model_id)
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(&model_id)
            .to_string();
        let max_slots = scheduler_cfg.max_num_seqs.clamp(1, MAX_DISPLAY_SLOTS);
        let initial_slots = explicit_max_seqs
            .unwrap_or(4)
            .clamp(1, MAX_DISPLAY_SLOTS)
            .min(max_slots);
        let sched_snap = SchedulerSnap {
            running: 0,
            waiting: 0,
            used_blocks: 0,
            total_blocks: scheduler_cfg.num_kv_blocks,
            cached_blocks: 0,
            block_size: scheduler_cfg.block_size,
            running_progress: Vec::new(),
        };
        let history_slot_tok_s = (0..initial_slots)
            .map(|_| VecDeque::with_capacity(HISTORY_LEN))
            .collect();
        Self {
            model_id,
            model_label,
            scheduler_cfg,
            kv_cache_dtype,
            spec_k,
            inner: Mutex::new(TelemetryInner {
                max_slots,
                slot_total: initial_slots,
                slot_owners: vec![None; initial_slots],
                slot_last: vec![SlotLast::default(); initial_slots],
                reqs: HashMap::new(),
                in_flight_prefill: false,
                in_flight_decode: false,
                prefill_steps: VecDeque::new(),
                decode_steps: VecDeque::new(),
                decode_batch_steps: VecDeque::new(),
                last_prefill: None,
                sched_snap,
                history_tok_s: VecDeque::with_capacity(HISTORY_LEN),
                history_prefill_tok_s: VecDeque::with_capacity(HISTORY_LEN),
                history_slot_tok_s,
                requests: VecDeque::with_capacity(REQUEST_RING_LEN),
            }),
        }
    }

    pub fn spawn_sampler(self: &Arc<Self>, alive: Arc<AtomicBool>) -> std::thread::JoinHandle<()> {
        let this = Arc::clone(self);
        std::thread::Builder::new()
            .name("telemetry-1hz".into())
            .spawn(move || {
                while alive.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_secs(1));
                    if !alive.load(Ordering::Acquire) {
                        break;
                    }
                    this.tick_1hz(Instant::now());
                }
            })
            .expect("spawn telemetry-1hz thread")
    }

    pub fn tick_1hz(&self, now: Instant) {
        if let Ok(mut g) = self.inner.lock() {
            g.sample_1hz(now);
        }
    }

    pub fn on_admit(&self, req_id: u64, prompt_tokens: usize, cached_tokens: usize, now: Instant) {
        if let Ok(mut g) = self.inner.lock() {
            let slot = g.ensure_slot();
            if let Some(s) = slot {
                if g.slot_owners[s].is_none() {
                    g.slot_owners[s] = Some(req_id);
                }
            }
            g.reqs.insert(
                req_id,
                TrackedReq {
                    slot,
                    arrival_unix_s: unix_now_s(),
                    admitted_at: now,
                    first_token_at: None,
                    prompt_tokens,
                    cached_tokens,
                    prefill_done: cached_tokens.min(prompt_tokens),
                    generated: 0,
                    drafts_offered: 0,
                    drafts_accepted: 0,
                    prefill_steps_tokens: 0,
                    prefill_steps_s: 0.0,
                    prefill_tok_s: None,
                    decode_window: VecDeque::new(),
                },
            );
        }
    }

    pub fn on_step_submitted(&self, in_flight_prefill_tokens: usize, has_decode: bool) {
        if let Ok(mut g) = self.inner.lock() {
            g.in_flight_prefill = in_flight_prefill_tokens > 0;
            g.in_flight_decode = has_decode;
        }
    }

    pub fn update_scheduler_snap(&self, snap: SchedulerSnap) {
        if let Ok(mut g) = self.inner.lock() {
            for &(req_id, computed, cached) in &snap.running_progress {
                if let Some(req) = g.reqs.get_mut(&req_id) {
                    if req.first_token_at.is_none() && req.prefill_steps_tokens == 0 {
                        req.cached_tokens = req.cached_tokens.max(cached).min(req.prompt_tokens);
                    }
                    req.prefill_done = computed.min(req.prompt_tokens);
                }
            }
            g.sched_snap = snap;
        }
    }

    pub fn on_step_collected(
        &self,
        step_dt_s: f64,
        per_req_prefill: &[StepPrefillItem],
        per_req_decode: &[StepDecodeItem],
        sched_snap: SchedulerSnap,
        now: Instant,
    ) {
        if let Ok(mut g) = self.inner.lock() {
            g.in_flight_prefill = false;
            g.in_flight_decode = false;
            g.prune_steps(now);

            for &(req_id, computed, cached) in &sched_snap.running_progress {
                if let Some(req) = g.reqs.get_mut(&req_id) {
                    if req.first_token_at.is_none() && req.prefill_steps_tokens == 0 {
                        req.cached_tokens = req.cached_tokens.max(cached).min(req.prompt_tokens);
                    }
                    req.prefill_done = computed.min(req.prompt_tokens);
                }
            }
            g.sched_snap = sched_snap;

            let total_prefill_tokens: usize =
                per_req_prefill.iter().map(|p| p.prefill_tokens).sum();
            let mut last_prompt_tokens = 0usize;
            let mut last_cached_tokens = 0usize;

            for item in per_req_prefill {
                if let Some(req) = g.reqs.get_mut(&item.request_id) {
                    req.prefill_steps_tokens += item.prefill_tokens;
                    req.prefill_steps_s += step_dt_s;
                    if req.prefill_steps_tokens > 0 && req.prefill_steps_s >= 1e-4 {
                        req.prefill_tok_s =
                            Some(req.prefill_steps_tokens as f64 / req.prefill_steps_s);
                    }
                    if item.emitted > 0 {
                        req.prefill_done = req.prompt_tokens;
                        if req.first_token_at.is_none() {
                            req.first_token_at = Some(now);
                        }
                        req.generated += item.emitted;
                    } else {
                        req.prefill_done = req
                            .prefill_done
                            .max(req.cached_tokens + req.prefill_steps_tokens)
                            .min(req.prompt_tokens);
                    }
                    last_prompt_tokens = req.prompt_tokens;
                    last_cached_tokens = req.cached_tokens;
                }
            }

            if total_prefill_tokens > 0 && step_dt_s >= 1e-4 {
                let rate = total_prefill_tokens as f64 / step_dt_s;
                g.prefill_steps
                    .push_back((now, total_prefill_tokens, step_dt_s));
                g.last_prefill = Some((rate, last_prompt_tokens, last_cached_tokens));
            }

            let mut batch_decode_emitted = 0usize;
            for item in per_req_decode {
                batch_decode_emitted += item.emitted;
                let mut slot_for_step = None;
                if let Some(req) = g.reqs.get_mut(&item.request_id) {
                    slot_for_step = req.slot;
                    req.prefill_done = req.prompt_tokens;
                    if item.emitted > 0 {
                        if req.first_token_at.is_none() {
                            req.first_token_at = Some(now);
                        }
                        req.generated += item.emitted;
                        req.decode_window.push_back((now, item.emitted));
                        while let Some(&(t, _)) = req.decode_window.front() {
                            if now.saturating_duration_since(t).as_secs_f64() > DECODE_WINDOW_S {
                                req.decode_window.pop_front();
                            } else {
                                break;
                            }
                        }
                    }
                    req.drafts_offered += item.drafts_offered as u64;
                    req.drafts_accepted += item.drafts_accepted as u64;
                }
                if item.emitted > 0 && step_dt_s >= 1e-4 {
                    if let Some(slot) = slot_for_step {
                        g.decode_steps
                            .push_back((now, slot, item.emitted, step_dt_s));
                    }
                }
            }
            if batch_decode_emitted > 0 && step_dt_s >= 1e-4 {
                g.decode_batch_steps
                    .push_back((now, batch_decode_emitted, step_dt_s));
            }
        }
    }

    pub fn on_finish(&self, req_id: u64, now: Instant) {
        if let Ok(mut g) = self.inner.lock() {
            let Some(req) = g.reqs.remove(&req_id) else {
                return;
            };
            if let Some(slot) = req.slot {
                if slot < g.slot_owners.len() && g.slot_owners[slot] == Some(req_id) {
                    g.slot_owners[slot] = None;
                }
                if slot < g.slot_last.len() {
                    g.slot_last[slot] = SlotLast {
                        ctx_used: req.prompt_tokens + req.generated,
                        drafts_offered: req.drafts_offered,
                        drafts_accepted: req.drafts_accepted,
                    };
                }
            }
            let ttft_s = req
                .first_token_at
                .map(|t| t.saturating_duration_since(req.admitted_at).as_secs_f64())
                .unwrap_or_else(|| now.saturating_duration_since(req.admitted_at).as_secs_f64());
            let prompt_ms = if req.prefill_steps_s > 0.0 {
                req.prefill_steps_s * 1000.0
            } else {
                ttft_s * 1000.0
            };
            let decode_tok_s = req.first_token_at.and_then(|ft| {
                let gen_after_first = req.generated.saturating_sub(1);
                let dt = now.saturating_duration_since(ft).as_secs_f64();
                if gen_after_first > 0 && dt >= 1e-4 {
                    Some(round1(gen_after_first as f64 / dt))
                } else {
                    None
                }
            });
            let prefill_tok_s = req.prefill_tok_s.map(round1);
            if let Some(p_rate) = prefill_tok_s {
                g.last_prefill = Some((p_rate, req.prompt_tokens, req.cached_tokens));
            }
            if g.requests.len() >= REQUEST_RING_LEN {
                g.requests.pop_front();
            }
            g.requests.push_back(FinishedRequest {
                time: round3(req.arrival_unix_s),
                prompt_ms: round3(prompt_ms),
                first_engine_token_s: round3(ttft_s),
                prompt_tokens: req.prompt_tokens,
                reused: req.cached_tokens,
                output_tokens: req.generated,
                prefill_tok_s,
                decode_tok_s,
            });
        }
    }

    pub fn on_abort(&self, req_id: u64) {
        if let Ok(mut g) = self.inner.lock() {
            if let Some(req) = g.reqs.remove(&req_id) {
                if let Some(slot) = req.slot {
                    if slot < g.slot_owners.len() && g.slot_owners[slot] == Some(req_id) {
                        g.slot_owners[slot] = None;
                    }
                    if slot < g.slot_last.len() {
                        g.slot_last[slot] = SlotLast {
                            ctx_used: req.prompt_tokens + req.generated,
                            drafts_offered: req.drafts_offered,
                            drafts_accepted: req.drafts_accepted,
                        };
                    }
                }
            }
        }
    }

    pub fn slots_json(&self) -> serde_json::Value {
        let now = Instant::now();
        let g = self.inner.lock().expect("telemetry poisoned");
        let n_ctx = self.scheduler_cfg.context_len;
        let mut rows = Vec::with_capacity(g.slot_total);
        for slot_idx in 0..g.slot_total {
            if let Some(req_id) = g.slot_owners[slot_idx] {
                if let Some(req) = g.reqs.get(&req_id) {
                    let state = req.state_str();
                    let tok_s = round1(req.decode_tok_s(now));
                    let ttft_s = req.first_token_at.map(|t| {
                        round3(t.saturating_duration_since(req.admitted_at).as_secs_f64())
                    });
                    rows.push(serde_json::json!({
                        "id": slot_idx,
                        "n_ctx": n_ctx,
                        "is_processing": true,
                        "state": state,
                        "tok_s": tok_s,
                        "generated": req.generated,
                        "prompt_tokens": req.prompt_tokens,
                        "prefill_done": req.prefill_done,
                        "ctx_used": req.prefill_done + req.generated,
                        "reused": req.cached_tokens,
                        "ttft_s": ttft_s,
                        "prefill_tok_s": req.prefill_tok_s.map(round1),
                        "drafts_offered": req.drafts_offered,
                        "drafts_accepted": req.drafts_accepted,
                    }));
                    continue;
                }
            }
            let last = &g.slot_last[slot_idx];
            rows.push(serde_json::json!({
                "id": slot_idx,
                "n_ctx": n_ctx,
                "is_processing": false,
                "state": "idle",
                "tok_s": 0.0,
                "generated": 0,
                "prompt_tokens": 0,
                "prefill_done": 0,
                "ctx_used": last.ctx_used,
                "reused": 0,
                "ttft_s": serde_json::Value::Null,
                "prefill_tok_s": serde_json::Value::Null,
                "drafts_offered": last.drafts_offered,
                "drafts_accepted": last.drafts_accepted,
            }));
        }
        serde_json::Value::Array(rows)
    }

    pub fn metrics_json(&self, vision: bool) -> serde_json::Value {
        let now = Instant::now();
        let g = self.inner.lock().expect("telemetry poisoned");
        let m = &self.scheduler_cfg;

        let (live_decode, _) = g.decode_rates(now);
        let live_prefill = g.live_prefill_tok_s(now);
        let active_reqs = g.reqs.len();
        let any_decoding =
            g.in_flight_decode || g.reqs.values().any(|r| r.state_str() == "decoding");
        let any_reading =
            g.in_flight_prefill || g.reqs.values().any(|r| r.state_str() == "prefill");
        let state = if any_decoding {
            "generating"
        } else if any_reading {
            "reading"
        } else {
            "idle"
        };

        let running = g.sched_snap.running.max(active_reqs);
        let waiting = g.sched_snap.waiting;
        let active_slots = g.slot_owners.iter().filter(|o| o.is_some()).count();

        let (last_prefill_tok_s, last_prefill_tokens, last_prefill_cached) = match g.last_prefill {
            Some((rate, pt, ct)) => (
                serde_json::json!(round1(rate)),
                serde_json::json!(pt),
                serde_json::json!(ct),
            ),
            None => (
                serde_json::Value::Null,
                serde_json::Value::Null,
                serde_json::Value::Null,
            ),
        };

        let hist_tok_s: Vec<f64> = g.history_tok_s.iter().copied().collect();
        let hist_prefill: Vec<f64> = g.history_prefill_tok_s.iter().copied().collect();
        let hist_slots: Vec<Vec<f64>> = g
            .history_slot_tok_s
            .iter()
            .map(|q| q.iter().copied().collect())
            .collect();

        let mut prefill_sum = 0.0f64;
        let mut prefill_cnt = 0usize;
        for r in &g.requests {
            if let Some(p) = r.prefill_tok_s {
                prefill_sum += p;
                prefill_cnt += 1;
            }
        }
        let prefill_tok_s_mean = if prefill_cnt > 0 {
            round1(prefill_sum / prefill_cnt as f64)
        } else {
            round1(live_prefill)
        };

        let reqs_json: Vec<serde_json::Value> = g
            .requests
            .iter()
            .map(|r| {
                serde_json::json!({
                    "time": r.time,
                    "prompt_ms": r.prompt_ms,
                    "first_engine_token_s": r.first_engine_token_s,
                    "prompt_tokens": r.prompt_tokens,
                    "reused": r.reused,
                    "output_tokens": r.output_tokens,
                    "prefill_tok_s": r.prefill_tok_s,
                    "decode_tok_s": r.decode_tok_s,
                })
            })
            .collect();

        serde_json::json!({
            // Existing static scheduler keys (kept verbatim for backwards compatibility)
            "max_num_batched_tokens": m.max_num_batched_tokens,
            "max_prefill_tokens": m.max_prefill_tokens,
            "per_request_chunk_cap": m.per_request_chunk_cap,
            "decode_prefill_tokens": m.decode_prefill_tokens,
            "decode_prefill_interval": m.decode_prefill_interval,
            "block_size": m.block_size,
            "num_kv_blocks": m.num_kv_blocks,
            "model": self.model_id,
            "vision": vision,
            // Live Basalt/FreeToken-compatible telemetry
            "time": round3(unix_now_s()),
            "engine": {
                "model": self.model_id,
                "model_label": self.model_label,
                "max_context": m.context_len,
                "kv_cache_dtype": self.kv_cache_dtype,
                "spec_k": self.spec_k,
            },
            "live": {
                "state": state,
                "tok_s": round1(live_decode),
                "prefill_tok_s": round1(live_prefill),
                "prefill_tok_s_mean": prefill_tok_s_mean,
                "last_prefill_tok_s": last_prefill_tok_s,
                "last_prefill_tokens": last_prefill_tokens,
                "last_prefill_cached": last_prefill_cached,
                "parallel": g.slot_total,
                "running": running,
                "active": active_slots,
                "waiting": waiting,
                "queued": waiting,
                "slots": {
                    "total": g.slot_total,
                    "active": active_slots,
                    "queue_depth": waiting,
                },
                "kv": {
                    "used_blocks": g.sched_snap.used_blocks,
                    "total_blocks": g.sched_snap.total_blocks,
                    "cached_blocks": g.sched_snap.cached_blocks,
                    "block_size": g.sched_snap.block_size,
                },
            },
            "history": {
                "tok_s": hist_tok_s,
                "prefill_tok_s": hist_prefill,
                "slot_tok_s": hist_slots,
            },
            "requests": reqs_json,
        })
    }
}

/// Static memory facts captured during model startup.
#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct MemStartupFacts {
    pub staged_experts_bytes: u64,
    pub staged_engram_bytes: u64,
    pub engram_disk_bytes: u64,
    pub vision_disk_bytes: u64,
    pub total_routed_experts: usize,
    pub experts_all_vram: bool,
}

pub struct MemReporter {
    model_id: String,
    startup: MemStartupFacts,
    cpu: Option<Arc<backend_cpu::CpuBackend>>,
    #[cfg(feature = "cuda")]
    cuda: Option<Arc<backend_cuda::CudaBackend>>,
}

#[derive(Default)]
struct ProcMemInfo {
    mem_total: u64,
    mem_avail: u64,
    vm_rss: u64,
    rss_anon: u64,
    rss_file: u64,
}

fn parse_proc_kb(txt: &str, prefix: &str) -> u64 {
    txt.lines()
        .find(|l| l.starts_with(prefix))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<u64>().ok())
        .map(|kb| kb.saturating_mul(1024))
        .unwrap_or(0)
}

fn read_proc_mem() -> ProcMemInfo {
    #[cfg(target_os = "linux")]
    {
        let mut out = ProcMemInfo::default();
        if let Ok(mi) = std::fs::read_to_string("/proc/meminfo") {
            out.mem_total = parse_proc_kb(&mi, "MemTotal:");
            out.mem_avail = parse_proc_kb(&mi, "MemAvailable:");
        }
        if let Ok(st) = std::fs::read_to_string("/proc/self/status") {
            out.vm_rss = parse_proc_kb(&st, "VmRSS:");
            out.rss_anon = parse_proc_kb(&st, "RssAnon:");
            out.rss_file = parse_proc_kb(&st, "RssFile:");
        }
        out
    }
    #[cfg(not(target_os = "linux"))]
    {
        ProcMemInfo::default()
    }
}

impl MemReporter {
    pub fn new(
        model_id: String,
        startup: MemStartupFacts,
        cpu: Option<Arc<backend_cpu::CpuBackend>>,
        #[cfg(feature = "cuda")] cuda: Option<Arc<backend_cuda::CudaBackend>>,
    ) -> Self {
        Self {
            model_id,
            startup,
            cpu,
            #[cfg(feature = "cuda")]
            cuda,
        }
    }

    #[allow(unused_mut)]
    pub fn meminfo_json(&self) -> serde_json::Value {
        let proc_mem = read_proc_mem();
        let mem_total = proc_mem.mem_total;
        let mem_used = mem_total.saturating_sub(proc_mem.mem_avail);
        let rss = proc_mem.vm_rss;
        let rss_file = proc_mem.rss_file;
        let _ = proc_mem.rss_anon;

        let mut ranks: Vec<serde_json::Value> = Vec::new();
        let mut tot_dev = 0u64;
        let mut tot_weights = 0u64;
        let mut tot_overhead = 0u64;
        let mut tot_residual = 0u64;
        let mut tot_live = 0u64;
        let mut tot_live_any = false;
        let mut tot_kv = 0u64;
        let mut tot_swa = 0u64;
        let mut tot_drafter = 0u64;
        let mut tot_moe = 0u64;
        let mut tot_mamba = 0u64;

        let mut raw_host_weights = 0u64;
        let mut raw_host_kv = 0u64;
        let mut raw_host_moe = 0u64;
        let mut raw_host_engram = 0u64;

        let total_experts = self.startup.total_routed_experts;
        let mut vram_experts = 0usize;
        let mut ram_experts = 0usize;
        let mut hit_rate_pct: Option<f64> = None;
        let mut ram_hit_rate_pct: Option<f64> = None;
        let mut ssd_reads = 0u64;
        let mut engram_disk_bytes = self.startup.engram_disk_bytes;

        #[cfg(feature = "cuda")]
        if let Some(ref cuda) = self.cuda {
            let snap = cuda.memory_snapshot();
            for (rank_idx, g) in snap.gpus.iter().enumerate() {
                tot_dev = tot_dev.saturating_add(g.device_total_bytes);
                tot_weights = tot_weights.saturating_add(g.weights_bytes);
                tot_overhead = tot_overhead.saturating_add(g.nonpool_overhead_bytes);
                tot_residual = tot_residual.saturating_add(g.residual_bytes);
                if let Some(lv) = g.live_bytes {
                    tot_live = tot_live.saturating_add(lv);
                    tot_live_any = true;
                }
                tot_kv = tot_kv.saturating_add(g.kv_bytes);
                tot_swa = tot_swa.saturating_add(g.swa_bytes);
                tot_drafter = tot_drafter.saturating_add(g.drafter_bytes);
                tot_moe = tot_moe.saturating_add(g.moe_bytes);
                tot_mamba = tot_mamba.saturating_add(g.mamba_bytes);

                ranks.push(serde_json::json!({
                    "rank": rank_idx,
                    "gpus": [{
                        "index": g.device,
                        "name": g.name,
                        "uuid": g.uuid,
                        "total_bytes": g.device_total_bytes,
                    }],
                    "device_total_bytes": g.device_total_bytes,
                    "weights_bytes": g.weights_bytes,
                    "nonpool_overhead_bytes": g.nonpool_overhead_bytes,
                    "residual_bytes": g.residual_bytes,
                    "live_bytes": g.live_bytes,
                    "pools": {
                        "kv": g.kv_bytes,
                        "swa": g.swa_bytes,
                        "drafter": g.drafter_bytes,
                        "moe": g.moe_bytes,
                        "mamba": g.mamba_bytes,
                    },
                }));
            }

            raw_host_weights = snap.host_weights_bytes;
            raw_host_moe = snap
                .host_moe_allocated_bytes
                .max(self.startup.staged_experts_bytes);
            if engram_disk_bytes == 0 && snap.host_engram_bytes > 0 {
                engram_disk_bytes = snap.host_engram_bytes;
            }
            raw_host_engram = if self.startup.staged_engram_bytes > 0 {
                self.startup.staged_engram_bytes
            } else if snap.host_engram_bytes > 0 {
                snap.host_engram_bytes
                    .min(if rss_file > 0 { rss_file } else { rss })
            } else {
                0
            };

            vram_experts = if self.startup.experts_all_vram && snap.vram_experts == 0 {
                total_experts
            } else {
                snap.vram_experts
            };
            ram_experts = if snap.ram_experts > 0 {
                snap.ram_experts
            } else if self.startup.staged_experts_bytes > 0 {
                total_experts.saturating_sub(vram_experts)
            } else {
                0
            };
            let tier_total = snap.tier_hits.saturating_add(snap.tier_misses);
            if tier_total > 0 {
                hit_rate_pct = Some(round1(100.0 * snap.tier_hits as f64 / tier_total as f64));
            }
            let ram_total = snap.ram_hits.saturating_add(snap.ram_misses);
            if ram_total > 0 {
                ram_hit_rate_pct = Some(round1(100.0 * snap.ram_hits as f64 / ram_total as f64));
            }
            ssd_reads = snap.ssd_reads;
        }

        if let Some(ref cpu) = self.cpu {
            let b = cpu.memory_breakdown();
            raw_host_weights = b.weights_bytes.saturating_add(b.drafter_bytes);
            raw_host_kv = b.kv_bytes;
            raw_host_moe = b.moe_bytes;
            if engram_disk_bytes == 0 && b.engram_bytes > 0 {
                engram_disk_bytes = b.engram_bytes;
            }
            raw_host_engram = if rss_file > 0 {
                b.engram_bytes.min(rss_file)
            } else {
                b.engram_bytes
            };
            ram_experts = total_experts;
        }

        let ssd_experts = total_experts.saturating_sub(vram_experts.saturating_add(ram_experts));

        // Normalize Host RAM parts so every entry is non-negative and sums strictly to `mem_total`.
        let (h_weights, h_kv, h_moe, h_engram, h_overhead, h_other, h_free) = if mem_total > 0 {
            let proc_total = rss.min(mem_total);
            let engram = raw_host_engram.min(proc_total);
            let rem = proc_total.saturating_sub(engram);
            let moe = raw_host_moe.min(rem);
            let rem = rem.saturating_sub(moe);
            let kv = raw_host_kv.min(rem);
            let rem = rem.saturating_sub(kv);
            let weights = raw_host_weights.min(rem);
            let overhead = rem.saturating_sub(weights);
            let other = mem_used.saturating_sub(proc_total);
            let free = mem_total.saturating_sub(proc_total.saturating_add(other));
            (weights, kv, moe, engram, overhead, other, free)
        } else {
            (
                raw_host_weights,
                raw_host_kv,
                raw_host_moe,
                raw_host_engram,
                0,
                0,
                0,
            )
        };

        let mut totals = serde_json::json!({
            "device_total_bytes": tot_dev,
            "weights_bytes": tot_weights,
            "nonpool_overhead_bytes": tot_overhead,
            "residual_bytes": tot_residual,
            "pools": {
                "kv": tot_kv,
                "swa": tot_swa,
                "drafter": tot_drafter,
                "moe": tot_moe,
                "mamba": tot_mamba,
            },
        });
        if tot_live_any {
            totals["live_bytes"] = serde_json::json!(tot_live);
        }

        serde_json::json!({
            "model": self.model_id,
            "tp_size": ranks.len(),
            "ranks": ranks,
            "totals": totals,
            "host_ram": {
                "total_bytes": mem_total,
                "rss_bytes": rss,
                "parts": {
                    "weights": h_weights,
                    "kv": h_kv,
                    "moe": h_moe,
                    "engram": h_engram,
                    "overhead": h_overhead,
                    "other": h_other,
                    "free": h_free,
                },
                "tiers": {
                    "vram_experts": vram_experts,
                    "ram_experts": ram_experts,
                    "ssd_experts": ssd_experts,
                    "total_experts": total_experts,
                    "hit_rate_pct": hit_rate_pct,
                    "ram_hit_rate_pct": ram_hit_rate_pct,
                    "ssd_reads": ssd_reads,
                    "engram_disk_bytes": engram_disk_bytes,
                },
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telemetry_tracks_prefill_decode_slots_and_history() {
        let cfg = SchedulerConfig {
            max_num_seqs: 8,
            num_kv_blocks: 64,
            block_size: 16,
            context_len: 1024,
            ..SchedulerConfig::local_default(1024)
        };
        let expected_batched = cfg.max_num_batched_tokens;
        let tel = ServerTelemetry::new("/models/demo.gguf".into(), cfg, "auto".into(), 0, None);

        // Idle snapshot
        let idle = tel.metrics_json(false);
        assert_eq!(idle["live"]["state"], "idle");
        assert_eq!(idle["live"]["tok_s"], 0.0);
        assert_eq!(idle["live"]["prefill_tok_s"], 0.0);
        assert_eq!(idle["live"]["slots"]["total"], 4);
        assert_eq!(idle["max_num_batched_tokens"], expected_batched);
        let slots = tel.slots_json();
        assert_eq!(slots.as_array().unwrap().len(), 4);

        // Admit + prefill step (256 tokens in 0.05s => 5120 tok/s)
        let t0 = Instant::now();
        tel.on_admit(1, 256, 0, t0);
        tel.on_step_submitted(256, false);
        let mid = tel.metrics_json(false);
        assert_eq!(mid["live"]["state"], "reading");

        let t1 = t0 + Duration::from_millis(50);
        tel.on_step_collected(
            0.05,
            &[StepPrefillItem {
                request_id: 1,
                prefill_tokens: 256,
                emitted: 1,
            }],
            &[],
            SchedulerSnap {
                running: 1,
                waiting: 0,
                used_blocks: 16,
                total_blocks: 64,
                cached_blocks: 0,
                block_size: 16,
                running_progress: vec![(1, 256, 0)],
            },
            t1,
        );
        let after_pre = tel.metrics_json(false);
        assert_eq!(after_pre["live"]["state"], "generating");
        assert!(after_pre["live"]["prefill_tok_s"].as_f64().unwrap() > 4000.0);
        assert!(after_pre["live"]["last_prefill_tok_s"].as_f64().unwrap() > 4000.0);

        // Decode step (10 steps over 0.25s, 2 tokens/step with spec drafts)
        let t2 = t1 + Duration::from_millis(250);
        tel.on_step_collected(
            0.025,
            &[],
            &[StepDecodeItem {
                request_id: 1,
                emitted: 3,
                drafts_offered: 4,
                drafts_accepted: 2,
            }],
            SchedulerSnap {
                running: 1,
                waiting: 0,
                used_blocks: 17,
                total_blocks: 64,
                cached_blocks: 0,
                block_size: 16,
                running_progress: vec![(1, 259, 0)],
            },
            t2,
        );
        tel.tick_1hz(t2);
        let after_dec = tel.metrics_json(false);
        assert!(after_dec["live"]["tok_s"].as_f64().unwrap() > 0.0);
        assert_eq!(after_dec["history"]["tok_s"].as_array().unwrap().len(), 1);
        assert_eq!(
            after_dec["history"]["prefill_tok_s"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        let slots_busy = tel.slots_json();
        assert_eq!(slots_busy[0]["state"], "decoding");
        assert_eq!(slots_busy[0]["generated"], 4);
        assert_eq!(slots_busy[0]["drafts_offered"], 4);
        assert_eq!(slots_busy[0]["drafts_accepted"], 2);

        tel.on_finish(1, t2 + Duration::from_millis(10));
        let done = tel.metrics_json(false);
        assert_eq!(done["requests"].as_array().unwrap().len(), 1);
        assert_eq!(done["requests"][0]["prompt_tokens"], 256);
        assert_eq!(done["requests"][0]["output_tokens"], 4);
    }

    #[test]
    fn mem_reporter_cpu_host_ram_parts_sum_to_total() {
        let cpu = Arc::new(backend_cpu::CpuBackend::default());
        let rep = MemReporter::new(
            "demo.gguf".into(),
            MemStartupFacts::default(),
            Some(cpu),
            #[cfg(feature = "cuda")]
            None,
        );
        let doc = rep.meminfo_json();
        assert_eq!(doc["tp_size"], 0);
        assert!(doc["ranks"].as_array().unwrap().is_empty());
        let total = doc["host_ram"]["total_bytes"].as_u64().unwrap();
        let parts = doc["host_ram"]["parts"].as_object().unwrap();
        let sum: u64 = parts.values().map(|v| v.as_u64().unwrap()).sum();
        if total > 0 {
            assert_eq!(sum, total);
        }
    }

    #[test]
    fn batched_decode_rate_not_divided_by_batch_and_excess_slots_do_not_alias() {
        let mut cfg = SchedulerConfig::local_default(1024);
        cfg.max_num_seqs = 2;
        let tel = ServerTelemetry::new("demo.gguf".into(), cfg, "auto".into(), 0, Some(2));
        let now = Instant::now();
        // Admit 4 requests when max_slots == 2: excess requests must NOT clobber slot 1's owner.
        for id in 1..=4 {
            tel.on_admit(id, 16, 0, now);
        }
        {
            let g = tel.inner.lock().unwrap();
            assert_eq!(g.slot_owners, vec![Some(1), Some(2)]);
            assert_eq!(g.reqs.get(&1).unwrap().slot, Some(0));
            assert_eq!(g.reqs.get(&2).unwrap().slot, Some(1));
            assert_eq!(g.reqs.get(&3).unwrap().slot, None);
            assert_eq!(g.reqs.get(&4).unwrap().slot, None);
        }
        let step_t = now + Duration::from_millis(50);
        // 4 requests each emit 1 token in a single 0.05s step => aggregate 80 tok/s (NOT 20 tok/s).
        let dec: Vec<StepDecodeItem> = (1..=4)
            .map(|id| StepDecodeItem {
                request_id: id,
                emitted: 1,
                drafts_offered: 0,
                drafts_accepted: 0,
            })
            .collect();
        tel.on_step_collected(
            0.05,
            &[],
            &dec,
            SchedulerSnap {
                running: 2,
                waiting: 0,
                used_blocks: 2,
                total_blocks: 64,
                cached_blocks: 0,
                block_size: 16,
                running_progress: Vec::new(),
            },
            step_t,
        );
        for id in 1..=4 {
            tel.on_finish(id, step_t);
        }
        let m = tel.metrics_json(false);
        let live_tok_s = m["live"]["tok_s"].as_f64().unwrap();
        assert!(
            (live_tok_s - 80.0).abs() < 0.5,
            "expected ~80.0 tok/s aggregate, got {live_tok_s}"
        );
        tel.tick_1hz(step_t);
        let m2 = tel.metrics_json(false);
        assert!(
            (m2["history"]["tok_s"].as_array().unwrap()[0]
                .as_f64()
                .unwrap()
                - 80.0)
                .abs()
                < 0.5
        );
    }
}
