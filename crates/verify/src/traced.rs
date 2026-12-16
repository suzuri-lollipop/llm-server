//! Op-level output recorder wrapped around any backend (CPU vs CUDA diffs).
use std::sync::{Arc, Mutex};

use engine_core::*;

#[derive(Default)]
pub struct Recorder {
    pub calls: Mutex<Vec<(String, Vec<f32>)>>,
}

pub struct Traced {
    pub inner: Arc<dyn ComputeBackend>,
    pub rec: Arc<Recorder>,
}

macro_rules! tr {
    ($self:ident, $name:literal, $($a:ident),* => $body:expr) => {{
        let out = $body?;
        let v = $self.inner.get_floats(&out)?;
        $self.rec.calls.lock().unwrap().push(($name.to_string(), v));
        Ok(out)
    }};
}

impl ComputeBackend for Traced {
    fn name(&self) -> &'static str {
        "traced"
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
    fn load_expert_group(&self, p: &str, j: &'static str, w: &WeightData) -> Result<bool> {
        self.inner.load_expert_group(p, j, w)
    }
    fn finish_loading(&self) -> Result<()> {
        self.inner.finish_loading()
    }
    fn embedding(&self, ids: &[u32], p: &str) -> Result<TensorHandle> {
        tr!(self, "embedding", ids, p => self.inner.embedding(ids, p))
    }
    fn linear(&self, x: &TensorHandle, p: &str, pr: KernelDispatchProfile) -> Result<TensorHandle> {
        tr!(self, "linear", x, p => self.inner.linear(x, p, pr))
    }
    fn lm_head(&self, x: &TensorHandle, pr: KernelDispatchProfile) -> Result<TensorHandle> {
        tr!(self, "lm_head", x => self.inner.lm_head(x, pr))
    }
    fn rmsnorm(&self, x: &TensorHandle, p: &str, e: f32) -> Result<TensorHandle> {
        tr!(self, "rmsnorm", x, p => self.inner.rmsnorm(x, p, e))
    }
    fn rope(
        &self,
        x: &TensorHandle,
        pos: &[u32],
        t: f32,
        rt: RopeType,
        hd: usize,
        rd: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "rope", x, pos => self.inner.rope(x, pos, t, rt, hd, rd))
    }
    fn rmsnorm_per_head(
        &self,
        x: &TensorHandle,
        p: &str,
        e: f32,
        hd: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "rmsnorm_per_head", x, p => self.inner.rmsnorm_per_head(x, p, e, hd))
    }
    fn add(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        tr!(self, "add", a, b => self.inner.add(a, b))
    }
    fn gather_rows(&self, x: &TensorHandle, rows: &[u32]) -> Result<TensorHandle> {
        tr!(self, "gather_rows", x, rows => self.inner.gather_rows(x, rows))
    }
    fn silu(&self, x: &TensorHandle) -> Result<TensorHandle> {
        tr!(self, "silu", x => self.inner.silu(x))
    }
    fn mul(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        tr!(self, "mul", a, b => self.inner.mul(a, b))
    }
    fn sigmoid(&self, x: &TensorHandle) -> Result<TensorHandle> {
        tr!(self, "sigmoid", x => self.inner.sigmoid(x))
    }
    fn mul_rows(&self, x: &TensorHandle, s: &TensorHandle) -> Result<TensorHandle> {
        tr!(self, "mul_rows", x, s => self.inner.mul_rows(x, s))
    }
    fn scale(&self, x: &TensorHandle, s: f32) -> Result<TensorHandle> {
        tr!(self, "scale", x => self.inner.scale(x, s))
    }
    fn gdn_log_decay(
        &self,
        a: &TensorHandle,
        d: &TensorHandle,
        l: &TensorHandle,
    ) -> Result<TensorHandle> {
        tr!(self, "gdn_log_decay", a, d, l => self.inner.gdn_log_decay(a, d, l))
    }
    fn silu_mul(&self, g: &TensorHandle, u: &TensorHandle) -> Result<TensorHandle> {
        tr!(self, "silu_mul", g, u => self.inner.silu_mul(g, u))
    }
    fn rmsnorm_plain(&self, x: &TensorHandle, e: f32) -> Result<TensorHandle> {
        tr!(self, "rmsnorm_plain", x => self.inner.rmsnorm_plain(x, e))
    }
    fn concat_cols(&self, a: &TensorHandle, b: &TensorHandle) -> Result<TensorHandle> {
        self.inner.concat_cols(a, b)
    }
    fn host_tensor(&self, rows: usize, cols: usize, data: Vec<f32>) -> Result<TensorHandle> {
        self.inner.host_tensor(rows, cols, data)
    }
    fn add_bias(&self, x: &TensorHandle, p: &str) -> Result<TensorHandle> {
        tr!(self, "add_bias", x, p => self.inner.add_bias(x, p))
    }
    fn silu_mul_clamped(
        &self,
        g: &TensorHandle,
        u: &TensorHandle,
        limit: f32,
    ) -> Result<TensorHandle> {
        tr!(self, "silu_mul_clamped", g, u => self.inner.silu_mul_clamped(g, u, limit))
    }
    #[allow(clippy::too_many_arguments)]
    fn mla_attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        layer_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
    ) -> Result<TensorHandle> {
        tr!(self, "mla_attention", q, k, layer_prefix => self.inner.mla_attention(q, k, layer_prefix, ctx, kv_lora, scale_dim, sinks_prefix, window, selected))
    }
    fn moe_blob(
        &self,
        input: &TensorHandle,
        prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        limit: f32,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        tr!(self, "moe_blob", input, prefix => self.inner.moe_blob(input, prefix, topk_ids, topk_weights, limit, profile))
    }
    fn kv_write_rows(&self, layer_prefix: &str, rows: &TensorHandle, slots: &[i32]) -> Result<()> {
        self.inner.kv_write_rows(layer_prefix, rows, slots)
    }
    fn kv_read_rows(&self, layer_prefix: &str, slots: &[i32]) -> Result<TensorHandle> {
        self.inner.kv_read_rows(layer_prefix, slots)
    }
    fn attention(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        p: &str,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        tr!(self, "attention", q, k, v, p => self.inner.attention(q, k, v, p, ctx))
    }
    fn topk_softmax(&self, r: &TensorHandle, k: usize, n: bool) -> Result<(Vec<u32>, Vec<f32>)> {
        let out = self.inner.topk_softmax(r, k, n)?;
        let mut v: Vec<f32> = out.1.clone();
        v.extend(out.0.iter().map(|&i| i as f32));
        self.rec
            .calls
            .lock()
            .unwrap()
            .push(("topk_softmax".into(), v));
        Ok(out)
    }
    fn moe(
        &self,
        x: &TensorHandle,
        p: &str,
        ids: &[u32],
        w: &[f32],
        pr: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        tr!(self, "moe", x, p => self.inner.moe(x, p, ids, w, pr))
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
        match self
            .inner
            .moe_routed(input, router_logits, prefix, k, normalize, profile)
        {
            Ok(out) => {
                let v = self.inner.get_floats(&out)?;
                self.rec
                    .calls
                    .lock()
                    .unwrap()
                    .push(("moe_routed".into(), v));
                Ok(out)
            }
            Err(e) => Err(e),
        }
    }
    fn argmax(&self, l: &TensorHandle) -> Result<Vec<u32>> {
        self.inner.argmax(l)
    }
    fn sample_next_tokens(
        &self,
        l: &TensorHandle,
        n: usize,
        p: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        self.inner.sample_next_tokens(l, n, p)
    }
    fn verify_stochastic_rows(
        &self,
        l: &TensorHandle,
        draft_ids: &[i32],
        p: &[SamplingParams],
        seeds: &[u64],
    ) -> Result<Option<Vec<(f32, u32, u32)>>> {
        self.inner.verify_stochastic_rows(l, draft_ids, p, seeds)
    }
    fn reshape(&self, x: &TensorHandle, r: usize, c: usize) -> Result<TensorHandle> {
        self.inner.reshape(x, r, c)
    }
    fn split_cols(&self, x: &TensorHandle, a: usize) -> Result<(TensorHandle, TensorHandle)> {
        self.inner.split_cols(x, a)
    }
    fn repeat_groups(&self, x: &TensorHandle, g: usize) -> Result<TensorHandle> {
        tr!(self, "repeat_groups", x, g => self.inner.repeat_groups(x, g))
    }
    fn l2norm_groups(&self, x: &TensorHandle, g: usize, e: f32) -> Result<TensorHandle> {
        tr!(self, "l2norm_groups", x, g => self.inner.l2norm_groups(x, g, e))
    }
    fn mul_group_scale(
        &self,
        x: &TensorHandle,
        s: &TensorHandle,
        g: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "mul_group_scale", x, s, g => self.inner.mul_group_scale(x, s, g))
    }
    fn ple_gate(&self, a: &TensorHandle, b: &TensorHandle, g: usize) -> Result<TensorHandle> {
        tr!(self, "ple_gate", a, b, g => self.inner.ple_gate(a, b, g))
    }
    fn rmsnorm_groups(&self, x: &TensorHandle, p: &str, g: usize, e: f32) -> Result<TensorHandle> {
        tr!(self, "rmsnorm_groups", x, p, g => self.inner.rmsnorm_groups(x, p, g, e))
    }
    fn group_mean(&self, x: &TensorHandle, g: usize) -> Result<TensorHandle> {
        tr!(self, "group_mean", x, g => self.inner.group_mean(x, g))
    }
    fn add_grouped_scale(
        &self,
        r: &TensorHandle,
        b: &TensorHandle,
        w: &TensorHandle,
        g: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "add_grouped_scale", r, b, w, g => self.inner.add_grouped_scale(r, b, w, g))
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
        tr!(self, "depthwise_conv1d", x, lp => self.inner.depthwise_conv1d(lp, x, wp, d, ctx))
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
        tr!(self, "gated_delta_net", q, k, v, lp => self.inner.gated_delta_net(lp, q, k, v, g, b, ctx))
    }
    fn rope_tail(
        &self,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        theta: f32,
    ) -> Result<TensorHandle> {
        tr!(self, "rope_tail", x, heads, head_dim, rot_dim =>
            self.inner.rope_tail(x, positions, heads, head_dim, rot_dim, theta))
    }
    fn rope_tail_yarn(
        &self,
        x: &TensorHandle,
        positions: &[u32],
        heads: usize,
        head_dim: usize,
        rot_dim: usize,
        freq_base: f32,
        freq_scale: f32,
        ext_factor: f32,
        beta_fast: f32,
        beta_slow: f32,
        n_ctx_orig: usize,
        inverse: bool,
    ) -> Result<TensorHandle> {
        tr!(self, "rope_tail_yarn", x, heads, head_dim, rot_dim, inverse =>
        self.inner.rope_tail_yarn(
            x, positions, heads, head_dim, rot_dim,
            freq_base, freq_scale, ext_factor, beta_fast, beta_slow, n_ctx_orig, inverse,
        ))
    }
    fn dsv41_hc_mixes(
        &self,
        mixes: &TensorHandle,
        scale_prefix: &str,
        base_prefix: &str,
        hc: usize,
        eps: f32,
        sinkhorn_iters: usize,
    ) -> Result<(TensorHandle, TensorHandle, TensorHandle)> {
        self.inner
            .dsv41_hc_mixes(mixes, scale_prefix, base_prefix, hc, eps, sinkhorn_iters)
    }
    fn dsv41_hc_post(
        &self,
        x: &TensorHandle,
        residual: &TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_hc_post", x, residual, post, comb, hc =>
            self.inner.dsv41_hc_post(x, residual, post, comb, hc))
    }
    fn dsv41_single_kv_attention(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected: Option<&[Vec<i32>]>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_single_kv_attention", q, k_raw, raw_layer_prefix =>
        self.inner.dsv41_single_kv_attention(
            q, k_raw, raw_layer_prefix, sinks_prefix, window, comp_prefix, comp_selected, ctx,
        ))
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
    fn allocate_swa_kv_cache(
        &self,
        p: &str,
        nb: usize,
        bs: usize,
        ms: usize,
        rc: usize,
        win: usize,
        kvh: usize,
        hd: usize,
    ) -> Result<bool> {
        self.inner
            .allocate_swa_kv_cache(p, nb, bs, ms, rc, win, kvh, hd)
    }
    fn save_swa_snapshot(&self, id: u64, key: u128, pt: usize) -> Result<()> {
        self.inner.save_swa_snapshot(id, key, pt)
    }
    fn restore_swa_snapshot(&self, id: u64, key: u128, pt: usize) -> Result<bool> {
        self.inner.restore_swa_snapshot(id, key, pt)
    }
    fn kv_num_blocks(&self, p: &str) -> Option<usize> {
        self.inner.kv_num_blocks(p)
    }
    fn kv_copy_blocks(&self, s: &[i32], d: &[i32]) -> Result<()> {
        self.inner.kv_copy_blocks(s, d)
    }
    fn get_floats(&self, t: &TensorHandle) -> Result<Vec<f32>> {
        self.inner.get_floats(t)
    }
    fn synchronize(&self) {
        self.inner.synchronize()
    }
}

/// Serialize the recorded ops: (name len, name, len, f32 values)...
pub fn dump(rec: &Recorder, path: &std::path::Path) -> engine_core::Result<()> {
    let calls = rec.calls.lock().unwrap();
    let mut buf = Vec::new();
    for (name, v) in calls.iter() {
        buf.extend_from_slice(&(name.len() as u32).to_le_bytes());
        buf.extend_from_slice(name.as_bytes());
        buf.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for x in v {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    std::fs::write(path, buf)
        .map_err(|e| engine_core::EngineError::Backend(format!("trace dump: {e}")))?;
    Ok(())
}
