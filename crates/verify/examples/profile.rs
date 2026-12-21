//! Per-op time breakdown of one forward path: wraps the CPU backend in a
//! `ComputeBackend` that accumulates the wall time of every call by method
//! name. `cargo run --release -p verify --example profile -- <model.gguf>
//! [prompt-tokens] [decode-tokens]`

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use engine_core::*;

type Totals = BTreeMap<&'static str, (Duration, usize)>;

/// Device time of whole forward steps (between the first op and lm_head).
static DEVICE_MS: std::sync::Mutex<f64> = std::sync::Mutex::new(0.0);
static DEVICE_STEPS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[derive(Default)]
struct Timer(Mutex<Totals>);

impl Timer {
    fn add(&self, name: &'static str, d: Duration) {
        let mut t = self.0.lock().unwrap();
        let e = t.entry(name).or_default();
        e.0 += d;
        e.1 += 1;
    }
    fn report(&self, total: Duration) {
        let t = self.0.lock().unwrap();
        let mut rows: Vec<_> = t.iter().map(|(k, v)| (*k, v.0, v.1)).collect();
        rows.sort_by_key(|a| std::cmp::Reverse(a.1));
        println!("{:<22} {:>10} {:>7} {:>7}", "op", "ms", "calls", "us/call");
        let mut accounted = Duration::ZERO;
        for (k, d, n) in &rows {
            accounted += *d;
            println!(
                "{k:<22} {:10.1} {n:7} {:7.1}",
                d.as_secs_f64() * 1e3,
                d.as_secs_f64() * 1e6 / *n as f64
            );
        }
        println!(
            "accounted {:.1} ms of {:.1} ms wall; other (model glue, hashing, host math) {:.1} ms",
            accounted.as_secs_f64() * 1e3,
            total.as_secs_f64() * 1e3,
            (total - accounted).as_secs_f64() * 1e3
        );
    }
}

struct Timed {
    inner: Arc<dyn ComputeBackend>,
    timer: Arc<Timer>,
}

macro_rules! timed {
    ($self:ident, $name:expr, $($a:ident),* => $body:expr) => {{
        let t0 = Instant::now();
        let r = $body;
        $self.timer.add($name, t0.elapsed());
        r
    }};
}

impl ComputeBackend for Timed {
    fn name(&self) -> &'static str {
        "timed"
    }
    fn device_description(&self) -> String {
        format!("{} + timers", self.inner.device_description())
    }
    fn load_weight(&self, p: &str, w: WeightData) -> Result<()> {
        self.inner.load_weight(p, w)
    }
    fn has_weight(&self, p: &str) -> bool {
        self.inner.has_weight(p)
    }
    fn weight_shape(&self, p: &str) -> Option<Vec<usize>> {
        self.inner.weight_shape(p)
    }
    fn finish_loading(&self) -> Result<()> {
        self.inner.finish_loading()
    }
    fn embedding(&self, ids: &[u32], p: &str) -> Result<TensorHandle> {
        if p.ends_with("embed_tokens") {
            if let Some(b) = cuda_ref(&self.inner) {
                b.timer_start();
            }
        }
        timed!(self, "embedding", ids, p => self.inner.embedding(ids, p))
    }
    fn overwrite_rows_host(
        &self,
        x: &TensorHandle,
        slices: &[BatchVisionSlice],
    ) -> Result<TensorHandle> {
        timed!(self, "overwrite_rows", x => self.inner.overwrite_rows_host(x, slices))
    }
    fn rope_tail_mrope(
        &self,
        x: &TensorHandle,
        mrope_pos: &[[u32; 3]],
        sections: [usize; 3],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
    ) -> Result<TensorHandle> {
        timed!(self, "rope_tail_mrope", x => self.inner.rope_tail_mrope(x, mrope_pos, sections, heads, head_dim, rot_dim, theta))
    }
    fn hy4_kv_norm_mrope(
        &self,
        kv_pe: &TensorHandle,
        norm_prefix: &str,
        mrope_pos: &[[u32; 3]],
        sections: [usize; 3],
        kv_lora: usize,
        rope_dim: usize,
        theta: f32,
        eps: f32,
    ) -> Result<TensorHandle> {
        timed!(self, "hy4_kv_norm_mrope", kv_pe => self.inner.hy4_kv_norm_mrope(kv_pe, norm_prefix, mrope_pos, sections, kv_lora, rope_dim, theta, eps))
    }
    fn linear(
        &self,
        x: &TensorHandle,
        p: &str,
        prof: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        // bucket by the weight's role (last path component before _proj / .down / ...)
        let role = p.rsplit('.').next().unwrap_or(p);
        let name: &'static str = match role {
            r if r.ends_with("qkv_proj") => "lin:qkv",
            r if r.ends_with("gate_proj") => "lin:gate(z)",
            r if r.ends_with("out_proj") => "lin:out",
            r if r.ends_with("q_proj") => "lin:q",
            r if r.ends_with("o_proj") => "lin:o",
            r if r.ends_with("k_proj") || r.ends_with("v_proj") => "lin:k/v",
            r if r.ends_with("beta_proj") || r.ends_with("alpha_proj") => "lin:beta/alpha",
            r if r.ends_with(".down") => "lin:hc.down",
            r if r.ends_with(".up") => "lin:hc.up",
            r if r.ends_with(".inject") => "lin:hc.inject",
            r if r.contains("shared_expert") => "lin:shared",
            r if r.ends_with("mlp.gate") => "lin:router",
            r if r.contains("ple") => "lin:ple",
            _ => "lin:other",
        };
        timed!(self, name, x, p => self.inner.linear(x, p, prof))
    }
    fn lm_head(&self, x: &TensorHandle, prof: KernelDispatchProfile) -> Result<TensorHandle> {
        let out = timed!(self, "lm_head", x => self.inner.lm_head(x, prof));
        if let Some(b) = cuda_ref(&self.inner) {
            let ms = b.timer_stop_ms();
            *DEVICE_MS.lock().unwrap() += ms as f64;
            DEVICE_STEPS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        out
    }
    fn rmsnorm(&self, x: &TensorHandle, p: &str, eps: f32) -> Result<TensorHandle> {
        timed!(self, "rmsnorm", x, p => self.inner.rmsnorm(x, p, eps))
    }
    fn rmsnorm_plain(&self, x: &TensorHandle, e: f32) -> Result<TensorHandle> {
        self.inner.rmsnorm_plain(x, e)
    }
    fn concat_cols(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        self.inner.concat_cols(a, b)
    }
    fn host_tensor(&self, rows: usize, cols: usize, data: Vec<f32>) -> Result<TensorHandle> {
        self.inner.host_tensor(rows, cols, data)
    }
    fn moe_blob(
        &self,
        input: &TensorHandle,
        prefix: &str,
        ids: &[u32],
        weights: &[f32],
        limit: f32,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        self.inner
            .moe_blob(input, prefix, ids, weights, limit, profile)
    }
    fn kv_write_rows(&self, layer_prefix: &str, rows: &TensorHandle, slots: &[i32]) -> Result<()> {
        self.inner.kv_write_rows(layer_prefix, rows, slots)
    }
    fn kv_read_rows(&self, layer_prefix: &str, slots: &[i32]) -> Result<TensorHandle> {
        self.inner.kv_read_rows(layer_prefix, slots)
    }
    fn rope(
        &self,
        x: &TensorHandle,
        pos: &[u32],
        theta: f32,
        rt: RopeType,
        hd: usize,
        rd: usize,
    ) -> Result<TensorHandle> {
        timed!(self, "rope", x, pos => self.inner.rope(x, pos, theta, rt, hd, rd))
    }
    fn rmsnorm_per_head(
        &self,
        x: &TensorHandle,
        p: &str,
        eps: f32,
        hd: usize,
    ) -> Result<TensorHandle> {
        timed!(self, "rmsnorm_per_head", x, p => self.inner.rmsnorm_per_head(x, p, eps, hd))
    }
    fn add(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        timed!(self, "add", a, b => self.inner.add(a, b))
    }
    fn gather_rows(&self, x: &TensorHandle, rows: &[u32]) -> Result<TensorHandle> {
        timed!(self, "gather_rows", x, rows => self.inner.gather_rows(x, rows))
    }
    fn silu(&self, x: &TensorHandle) -> Result<TensorHandle> {
        timed!(self, "silu", x => self.inner.silu(x))
    }
    fn mul(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        timed!(self, "mul", a, b => self.inner.mul(a, b))
    }
    fn sigmoid(&self, x: &TensorHandle) -> Result<TensorHandle> {
        timed!(self, "sigmoid", x => self.inner.sigmoid(x))
    }
    fn mul_rows(&self, x: &TensorHandle, s: &TensorHandle) -> Result<TensorHandle> {
        timed!(self, "mul_rows", x, s => self.inner.mul_rows(x, s))
    }
    fn scale(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
        timed!(self, "scale", x => self.inner.scale(x, s))
    }
    fn gdn_log_decay(
        &self,
        a: &TensorHandle,
        d: &TensorHandle,
        l: &TensorHandle,
    ) -> Result<TensorHandle> {
        timed!(self, "gdn_log_decay", a => self.inner.gdn_log_decay(a, d, l))
    }
    fn silu_mul(&self, g: &TensorHandle, u: &TensorHandle) -> Result<TensorHandle> {
        timed!(self, "silu_mul", g, u => self.inner.silu_mul(g, u))
    }
    fn attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        p: &str,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        timed!(self, "attention", q, k, v, p => self.inner.attention(q, k, v, p, ctx))
    }
    fn topk_softmax(&self, r: &TensorHandle, k: usize, n: bool) -> Result<(Vec<u32>, Vec<f32>)> {
        timed!(self, "topk_softmax", r => self.inner.topk_softmax(r, k, n))
    }
    fn moe(
        &self,
        x: &TensorHandle,
        p: &str,
        ids: &[u32],
        w: &[f32],
        prof: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        timed!(self, "moe", x, p => self.inner.moe(x, p, ids, w, prof))
    }
    fn moe_routed(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        let t0 = Instant::now();
        let r = self
            .inner
            .moe_routed(input, router_logits, prefix, k, normalize, profile);
        self.timer.add("moe_routed", t0.elapsed());
        r
    }
    fn argmax(&self, l: &TensorHandle) -> Result<Vec<u32>> {
        timed!(self, "argmax", l => self.inner.argmax(l))
    }
    fn sample_next_tokens(
        &self,
        l: &TensorHandle,
        n: usize,
        p: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        timed!(self, "sample", l => self.inner.sample_next_tokens(l, n, p))
    }
    fn verify_speculative_tokens(
        &self,
        l: &TensorHandle,
        specs: &[SpecVerifyRowSpec],
    ) -> Result<Vec<SpecVerifyRowOut>> {
        timed!(self, "verify_spec", l => self.inner.verify_speculative_tokens(l, specs))
    }
    fn sample_linear_screened(
        &self,
        x: &TensorHandle,
        p: &str,
        params: &[SamplingParams],
        seeds: &[u64],
        prof: KernelDispatchProfile,
    ) -> Result<(Vec<u32>, Vec<DraftSparseDist>)> {
        timed!(self, "sample_lin_scr", x => self.inner.sample_linear_screened(x, p, params, seeds, prof))
    }
    fn dfly_conf_and_sample(
        &self,
        c: &TensorHandle,
        cp: &str,
        cb: &str,
        hp: &str,
        params: &[SamplingParams],
        seeds: &[u64],
        prof: KernelDispatchProfile,
    ) -> Result<Option<(Vec<f32>, Vec<u32>, Vec<DraftSparseDist>)>> {
        timed!(self, "dfly_conf_samp", c => self.inner.dfly_conf_and_sample(c, cp, cb, hp, params, seeds, prof))
    }
    fn dfly_head_n_steps_sampled(
        &self,
        st: &TensorHandle,
        se: &TensorHandle,
        bsz: usize,
        w: usize,
        n_steps: usize,
        eps: f32,
        ep: &str,
        hp: &str,
        params: &[SamplingParams],
        step_seeds: &[Vec<u64>],
        prof: KernelDispatchProfile,
    ) -> Result<Option<(Vec<Vec<f32>>, Vec<Vec<u32>>, Vec<Vec<DraftSparseDist>>)>> {
        timed!(self, "dfly_nstep_samp", st => self.inner.dfly_head_n_steps_sampled(st, se, bsz, w, n_steps, eps, ep, hp, params, step_seeds, prof))
    }
    fn alloc_uninit_matrix(&self, rows: usize, cols: usize) -> Result<TensorHandle> {
        self.inner.alloc_uninit_matrix(rows, cols)
    }
    fn copy_rows_into(
        &self,
        dst: TensorHandle,
        dst_row_offset: usize,
        src: &TensorHandle,
    ) -> Result<TensorHandle> {
        timed!(self, "copy_rows_into", dst, src => self.inner.copy_rows_into(dst, dst_row_offset, src))
    }
    #[allow(clippy::too_many_arguments)]
    fn hy4_engram_kv_apply_slice_inplace(
        &self,
        x: TensorHandle,
        row_offset: usize,
        kv: &TensorHandle,
        kv_b_prefix: &str,
        engram_gate_prefix: &str,
        pre_gamma_prefix: &str,
        hc_scale_prefix: &str,
        valid: Option<&TensorHandle>,
        hc: usize,
        eps: f32,
    ) -> Result<(TensorHandle, bool)> {
        timed!(self, "engram_kv_ip", kv => self.inner.hy4_engram_kv_apply_slice_inplace(
            x, row_offset, kv, kv_b_prefix, engram_gate_prefix, pre_gamma_prefix, hc_scale_prefix, valid, hc, eps
        ))
    }
    fn hy4_add_rmsnorm_hc_post_inplace(
        &self,
        a: &TensorHandle,
        b: Option<&TensorHandle>,
        norm_weight: &str,
        eps: f32,
        x: TensorHandle,
        post: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        timed!(self, "hc_post_ip", a => self.inner.hy4_add_rmsnorm_hc_post_inplace(a, b, norm_weight, eps, x, post, hc))
    }
    fn reshape(&self, x: &TensorHandle, r: usize, c: usize) -> Result<TensorHandle> {
        self.inner.reshape(x, r, c)
    }
    fn split_cols(&self, x: &TensorHandle, a: usize) -> Result<(TensorHandle, TensorHandle)> {
        timed!(self, "split_cols", x => self.inner.split_cols(x, a))
    }
    fn repeat_groups(&self, x: &TensorHandle, g: usize) -> Result<TensorHandle> {
        timed!(self, "repeat_groups", x => self.inner.repeat_groups(x, g))
    }
    fn l2norm_groups(&self, x: &TensorHandle, g: usize, eps: f32) -> Result<TensorHandle> {
        timed!(self, "l2norm_groups", x => self.inner.l2norm_groups(x, g, eps))
    }
    fn mul_group_scale(
        &self,
        x: &TensorHandle,
        s: &TensorHandle,
        g: usize,
    ) -> Result<TensorHandle> {
        timed!(self, "mul_group_scale", x => self.inner.mul_group_scale(x, s, g))
    }
    fn ple_gate(&self, a: &TensorHandle, b: &TensorHandle, g: usize) -> Result<TensorHandle> {
        timed!(self, "ple_gate", a, b => self.inner.ple_gate(a, b, g))
    }
    fn rmsnorm_groups(
        &self,
        x: &TensorHandle,
        p: &str,
        g: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        timed!(self, "rmsnorm_groups", x, p => self.inner.rmsnorm_groups(x, p, g, eps))
    }
    fn group_mean(&self, x: &TensorHandle, g: usize) -> Result<TensorHandle> {
        timed!(self, "group_mean", x => self.inner.group_mean(x, g))
    }
    fn add_grouped_scale(
        &self,
        r: &TensorHandle,
        b: &TensorHandle,
        w: &TensorHandle,
        g: usize,
    ) -> Result<TensorHandle> {
        timed!(self, "add_grouped_scale", r, b => self.inner.add_grouped_scale(r, b, w, g))
    }
    fn allocate_recurrent_state(
        &self,
        p: &str,
        c: usize,
        h: usize,
        sh: usize,
        sd: usize,
    ) -> Result<()> {
        self.inner.allocate_recurrent_state(p, c, h, sh, sd)
    }
    fn reset_recurrent_state(&self, id: u64) {
        self.inner.reset_recurrent_state(id)
    }
    fn depthwise_conv1d(
        &self,
        lp: &str,
        x: &TensorHandle,
        wp: &str,
        d: usize,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        timed!(self, "depthwise_conv1d", x, lp => self.inner.depthwise_conv1d(lp, x, wp, d, ctx))
    }
    fn gated_delta_net(
        &self,
        lp: &str,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        g: &TensorHandle,
        b: &TensorHandle,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        timed!(self, "gated_delta_net", q, k, v => self.inner.gated_delta_net(lp, q, k, v, g, b, ctx))
    }
    fn set_kv_cache_dtype(&self, dtype: engine_core::KvDtype) -> Result<()> {
        self.inner.set_kv_cache_dtype(dtype)
    }
    fn allocate_kv_cache(
        &self,
        p: &str,
        nb: usize,
        bs: usize,
        kvh: usize,
        hd: usize,
    ) -> Result<()> {
        self.inner.allocate_kv_cache(p, nb, bs, kvh, hd)
    }
    fn allocate_kv_cache_window(
        &self,
        p: &str,
        nb: usize,
        bs: usize,
        kvh: usize,
        hd: usize,
        w: usize,
        rc: usize,
    ) -> Result<()> {
        self.inner
            .allocate_kv_cache_window(p, nb, bs, kvh, hd, w, rc)
    }
    fn allocate_dsv41_comp_cache(
        &self,
        p: &str,
        nb: usize,
        comp_bs: usize,
        d_h: usize,
        d_idx: usize,
    ) -> Result<()> {
        self.inner
            .allocate_dsv41_comp_cache(p, nb, comp_bs, d_h, d_idx)
    }
    fn allocate_dsv41_pending_cache(
        &self,
        p: &str,
        nb: usize,
        bs: usize,
        d_h: usize,
    ) -> Result<()> {
        self.inner.allocate_dsv41_pending_cache(p, nb, bs, d_h)
    }
    fn dsv41_attn_output_a_prefixed(
        &self,
        attn: &TensorHandle,
        weight_prefix: &str,
        g_cnt: usize,
        d_g: usize,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        self.inner
            .dsv41_attn_output_a_prefixed(attn, weight_prefix, g_cnt, d_g, profile)
    }
    fn allocate_dspark_kv_cache(
        &self,
        stage_prefix: &str,
        max_seqs: usize,
        window: usize,
        head_dim: usize,
    ) -> Result<()> {
        self.inner
            .allocate_dspark_kv_cache(stage_prefix, max_seqs, window, head_dim)
    }
    fn dspark_write_kv(
        &self,
        stage_prefix: &str,
        kv: &TensorHandle,
        seq_ids: &[u64],
        positions: &[u32],
    ) -> Result<()> {
        self.inner
            .dspark_write_kv(stage_prefix, kv, seq_ids, positions)
    }
    fn dspark_block_attention(
        &self,
        stage_prefix: &str,
        q: &TensorHandle,
        k_block: &TensorHandle,
        sinks_weight: &str,
        seq_ids: &[u64],
        anchor_positions: &[u32],
        block_width: usize,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<TensorHandle> {
        self.inner.dspark_block_attention(
            stage_prefix,
            q,
            k_block,
            sinks_weight,
            seq_ids,
            anchor_positions,
            block_width,
            num_heads,
            head_dim,
        )
    }
    fn has_swa_ring(&self) -> bool {
        self.inner.has_swa_ring()
    }
    fn save_swa_snapshot(&self, id: u64, key: u128, pt: usize) -> Result<()> {
        self.inner.save_swa_snapshot(id, key, pt)
    }
    fn restore_swa_snapshot(&self, id: u64, key: u128, pt: usize) -> Result<bool> {
        self.inner.restore_swa_snapshot(id, key, pt)
    }
    fn dsv41_pool_and_stage_ratio2(
        &self,
        pend_prefix: &str,
        state_kv: &TensorHandle,
        state_score: &TensorHandle,
        tok_seq_pos: &[(usize, usize)],
        ctx: &ForwardContext,
        head_dim: usize,
    ) -> Result<Option<TensorHandle>> {
        self.inner.dsv41_pool_and_stage_ratio2(
            pend_prefix,
            state_kv,
            state_score,
            tok_seq_pos,
            ctx,
            head_dim,
        )
    }
    fn dsv41_round_indexer_q(&self, iq: &TensorHandle, d_idx: usize) -> Result<TensorHandle> {
        self.inner.dsv41_round_indexer_q(iq, d_idx)
    }
    fn kv_num_blocks(&self, p: &str) -> Option<usize> {
        self.inner.kv_num_blocks(p)
    }
    fn kv_copy_blocks(&self, s: &[i32], d: &[i32]) -> Result<()> {
        self.inner.kv_copy_blocks(s, d)
    }
    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>> {
        timed!(self, "get_floats", t => self.inner.get_floats(t))
    }
    fn synchronize(&self) {
        self.inner.synchronize()
    }
}

/// The concrete CUDA backend when profiling on the GPU.
#[cfg(feature = "cuda")]
static CUDA: std::sync::OnceLock<Arc<backend_cuda::CudaBackend>> = std::sync::OnceLock::new();
#[cfg(feature = "cuda")]
fn cuda_ref(_: &Arc<dyn ComputeBackend>) -> Option<&'static Arc<backend_cuda::CudaBackend>> {
    CUDA.get()
}
/// No device timer without the CUDA feature.
#[cfg(not(feature = "cuda"))]
pub struct NoTimer;
#[cfg(not(feature = "cuda"))]
impl NoTimer {
    pub fn timer_start(&self) {}
    pub fn timer_stop_ms(&self) -> f32 {
        0.0
    }
}
#[cfg(not(feature = "cuda"))]
fn cuda_ref(_: &Arc<dyn ComputeBackend>) -> Option<&'static NoTimer> {
    None
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let positional: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();
    let model = positional
        .first()
        .expect("usage: profile [--cuda] [--host-experts] <model.gguf> [prompt] [decode]");
    let prompt: Vec<u32> = (0..positional.get(1).and_then(|s| s.parse().ok()).unwrap_or(8))
        .map(|i| 1000 + i as u32 * 7)
        .collect();
    let decode: usize = positional.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);

    let inner: Arc<dyn ComputeBackend> = if args.iter().any(|a| a == "--cuda") {
        #[cfg(feature = "cuda")]
        {
            let b = Arc::new(
                backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                    host_experts: args.iter().any(|a| a == "--host-experts"),
                    ..backend_cuda::CudaOptions::default()
                })
                .expect("cuda"),
            );
            let _ = CUDA.set(Arc::clone(&b));
            b
        }
        #[cfg(not(feature = "cuda"))]
        {
            panic!("build with --features cuda")
        }
    } else {
        verify::cpu_backend()
    };
    let timer = Arc::new(Timer::default());
    let timed = Arc::new(Timed {
        inner: inner.clone(),
        timer: timer.clone(),
    });
    let loaded = verify::load_model(model, inner).expect("load");
    // warm up: page in the touched weights and the expert set
    let t0 = Instant::now();
    let _ = verify::low_latency_logits_with(&loaded, timed.clone(), &prompt, 1, |_| {})
        .expect("warmup");
    println!(
        "warmup (prefill {} tokens + 1 decode): {:.1} ms",
        prompt.len(),
        t0.elapsed().as_secs_f64() * 1e3
    );
    timer.0.lock().unwrap().clear();

    let t0 = Instant::now();
    let rows = verify::low_latency_logits_with(&loaded, timed.clone(), &prompt, decode, |_| {})
        .expect("run");
    let wall = t0.elapsed();
    println!(
        "\nprefill {} tokens + {} decode tokens: {:.1} ms  ({:.1} ms per decode step incl. prefill)",
        prompt.len(),
        rows.len() - 1,
        wall.as_secs_f64() * 1e3,
        wall.as_secs_f64() * 1e3 / decode as f64
    );
    timer.report(wall);
    let steps = DEVICE_STEPS.load(std::sync::atomic::Ordering::Relaxed);
    if steps > 0 {
        let dev = *DEVICE_MS.lock().unwrap();
        println!(
            "device time: {dev:.1} ms over {steps} forward steps = {:.2} ms/step (wall {:.2} ms/step)",
            dev / steps as f64,
            wall.as_secs_f64() * 1e3 / steps as f64
        );
    }
}
