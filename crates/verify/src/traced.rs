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
    fn overwrite_rows_host(
        &self,
        x: &TensorHandle,
        slices: &[BatchVisionSlice],
    ) -> Result<TensorHandle> {
        tr!(self, "overwrite_rows_host", x => self.inner.overwrite_rows_host(x, slices))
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
        tr!(self, "rope_tail_mrope", x => self.inner.rope_tail_mrope(x, mrope_pos, sections, heads, head_dim, rot_dim, theta))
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
        tr!(self, "hy4_kv_norm_mrope", kv_pe => self.inner.hy4_kv_norm_mrope(kv_pe, norm_prefix, mrope_pos, sections, kv_lora, rope_dim, theta, eps))
    }
    fn linear(&self, x: &TensorHandle, p: &str, pr: KernelDispatchProfile) -> Result<TensorHandle> {
        tr!(self, "linear", x, p => self.inner.linear(x, p, pr))
    }
    fn linears(
        &self,
        input: &TensorHandle,
        prefixes: &[&str],
        profile: KernelDispatchProfile,
    ) -> Result<Vec<TensorHandle>> {
        let outs = self.inner.linears(input, prefixes, profile)?;
        let mut calls = self.rec.calls.lock().unwrap();
        for (i, (p, out)) in prefixes.iter().zip(&outs).enumerate() {
            let v = self.inner.get_floats(out)?;
            calls.push((format!("linears.{i}.{p}"), v));
        }
        Ok(outs)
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
    fn slice_rows(&self, input: &TensorHandle, start: usize, count: usize) -> Result<TensorHandle> {
        tr!(self, "slice_rows", input, start, count => self.inner.slice_rows(input, start, count))
    }
    fn concat_rows(&self, parts: &[&TensorHandle]) -> Result<TensorHandle> {
        tr!(self, "concat_rows", parts => self.inner.concat_rows(parts))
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
    fn mla_block(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        layer_prefix: &str,
        wk_b_prefix: &str,
        wv_b_prefix: &str,
        ctx: &ForwardContext,
        kv_lora: usize,
        key_mla: usize,
        nope: usize,
        value_mla: usize,
        scale_dim: usize,
        sinks_prefix: &str,
        window: usize,
        selected: Option<&[Vec<i32>]>,
    ) -> Result<TensorHandle> {
        tr!(self, "mla_block", q, k, layer_prefix => self.inner.mla_block(
            q, k, layer_prefix, wk_b_prefix, wv_b_prefix, ctx, kv_lora, key_mla, nope,
            value_mla, scale_dim, sinks_prefix, window, selected,
        ))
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
    #[allow(clippy::too_many_arguments)]
    fn moe_blob_with_shared(
        &self,
        x: &TensorHandle,
        experts_prefix: &str,
        topk_ids: &[u32],
        topk_weights: &[f32],
        clamp_routed: f32,
        shared_gate: &str,
        shared_up: &str,
        shared_down: &str,
        clamp_shared: f32,
        profile: KernelDispatchProfile,
    ) -> Result<(TensorHandle, Option<TensorHandle>)> {
        self.inner.moe_blob_with_shared(
            x,
            experts_prefix,
            topk_ids,
            topk_weights,
            clamp_routed,
            shared_gate,
            shared_up,
            shared_down,
            clamp_shared,
            profile,
        )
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
    fn mul_sigmoid(&self, x: &TensorHandle, gate: &TensorHandle) -> Result<TensorHandle> {
        tr!(self, "mul_sigmoid", x, gate => self.inner.mul_sigmoid(x, gate))
    }
    fn hc_combine(
        &self,
        res: &TensorHandle,
        block: &TensorHandle,
        inject: &TensorHandle,
        groups: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "hc_combine", res, block, inject => self.inner.hc_combine(res, block, inject, groups))
    }
    #[allow(clippy::too_many_arguments)]
    fn hc_mix(
        &self,
        res: &TensorHandle,
        norm: &str,
        down_inject: &str,
        up: &str,
        groups: usize,
        eps: f32,
    ) -> Result<Option<(TensorHandle, TensorHandle)>> {
        match self.inner.hc_mix(res, norm, down_inject, up, groups, eps)? {
            Some((mixed, inject)) => {
                let vm = self.inner.get_floats(&mixed)?;
                let vi = self.inner.get_floats(&inject)?;
                let mut calls = self.rec.calls.lock().unwrap();
                calls.push(("hc_mix.mixed".into(), vm));
                calls.push(("hc_mix.inject".into(), vi));
                Ok(Some((mixed, inject)))
            }
            None => Ok(None),
        }
    }
    fn gdn_log_decay_weights(
        &self,
        alpha: &TensorHandle,
        dt_bias_prefix: &str,
        a_log_prefix: &str,
    ) -> Result<TensorHandle> {
        tr!(self, "gdn_log_decay_weights", alpha, dt_bias_prefix => self.inner.gdn_log_decay_weights(alpha, dt_bias_prefix, a_log_prefix))
    }
    fn rmsnorm_rope(
        &self,
        input: &TensorHandle,
        weight_prefix: &str,
        positions: &[u32],
        theta: f32,
        rope_type: RopeType,
        head_dim: usize,
        rot_dim: usize,
        eps: f32,
    ) -> Result<TensorHandle> {
        tr!(self, "rmsnorm_rope", input, weight_prefix => self.inner.rmsnorm_rope(input, weight_prefix, positions, theta, rope_type, head_dim, rot_dim, eps))
    }
    fn attention_qsa(
        &self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        q_idx: &TensorHandle,
        k_raw: &TensorHandle,
        p: &str,
        idx_k_norm: &str,
        positions: &[u32],
        ctx: &ForwardContext,
        kpool: usize,
        top_k: usize,
        rope_theta: f32,
        rope_dim: usize,
        rms_norm_eps: f32,
    ) -> Result<TensorHandle> {
        tr!(self, "attention_qsa", q, k, v, q_idx, k_raw, p => self.inner.attention_qsa(
            q, k, v, q_idx, k_raw, p, idx_k_norm, positions, ctx, kpool, top_k, rope_theta, rope_dim, rms_norm_eps
        ))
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
    #[allow(clippy::too_many_arguments)]
    fn moe_with_shared(
        &self,
        input: &TensorHandle,
        router_logits: &TensorHandle,
        prefix: &str,
        k: usize,
        normalize: bool,
        shared_prefix: &str,
        shared_gate_prefix: &str,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        tr!(self, "moe_with_shared", input, prefix => self.inner.moe_with_shared(
            input, router_logits, prefix, k, normalize, shared_prefix, shared_gate_prefix, profile,
        ))
    }
    fn argmax(&self, l: &TensorHandle) -> Result<Vec<u32>> {
        self.inner.argmax(l)
    }
    fn argmax_linear(
        &self,
        input: &TensorHandle,
        prefix: &str,
        profile: KernelDispatchProfile,
    ) -> Result<Vec<u32>> {
        let out = self.inner.argmax_linear(input, prefix, profile)?;
        self.rec.calls.lock().unwrap().push((
            "argmax_linear".into(),
            out.iter().map(|&id| id as f32).collect(),
        ));
        Ok(out)
    }
    fn argmax_linear_device(
        &self,
        input: &TensorHandle,
        prefix: &str,
        profile: KernelDispatchProfile,
    ) -> Result<Option<TensorHandle>> {
        let Some(keys) = self.inner.argmax_linear_device(input, prefix, profile)? else {
            return Ok(None);
        };
        let ids = self.inner.read_argmax_keys(&keys)?;
        self.rec.calls.lock().unwrap().push((
            "argmax_linear_device".into(),
            ids.iter().map(|&id| id as f32).collect(),
        ));
        Ok(Some(keys))
    }
    fn read_argmax_keys(&self, keys: &TensorHandle) -> Result<Vec<u32>> {
        self.inner.read_argmax_keys(keys)
    }
    fn sample_next_tokens(
        &self,
        l: &TensorHandle,
        n: usize,
        p: &[SamplingParams],
    ) -> Result<Vec<u32>> {
        self.inner.sample_next_tokens(l, n, p)
    }
    fn verify_speculative_tokens(
        &self,
        l: &TensorHandle,
        specs: &[SpecVerifyRowSpec],
    ) -> Result<Vec<SpecVerifyRowOut>> {
        self.inner.verify_speculative_tokens(l, specs)
    }
    fn sample_linear_screened(
        &self,
        x: &TensorHandle,
        p: &str,
        params: &[SamplingParams],
        seeds: &[u64],
        prof: KernelDispatchProfile,
    ) -> Result<(Vec<u32>, Vec<DraftSparseDist>)> {
        self.inner.sample_linear_screened(x, p, params, seeds, prof)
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
        self.inner
            .dfly_conf_and_sample(c, cp, cb, hp, params, seeds, prof)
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
        self.inner.dfly_head_n_steps_sampled(
            st, se, bsz, w, n_steps, eps, ep, hp, params, step_seeds, prof,
        )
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
        tr!(self, "copy_rows_into", dst, dst_row_offset, src => self.inner.copy_rows_into(dst, dst_row_offset, src))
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
    fn begin_recurrent_spec_verify(&self, id: u64) -> Result<()> {
        self.inner.begin_recurrent_spec_verify(id)
    }
    fn commit_recurrent_spec_verify(&self, id: u64, n_keep: usize, n_total: usize) -> Result<()> {
        self.inner.commit_recurrent_spec_verify(id, n_keep, n_total)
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
    fn dsv41_hc_post_owned(
        &self,
        x: &TensorHandle,
        residual: TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_hc_post", x, residual, post, comb, hc =>
            self.inner.dsv41_hc_post_owned(x, residual, post, comb, hc))
    }
    fn dsv41_hc_post_add_owned(
        &self,
        x1: &TensorHandle,
        x2: &TensorHandle,
        residual: TensorHandle,
        post: &TensorHandle,
        comb: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_hc_post_add", x1, x2, residual, post, comb, hc =>
            self.inner.dsv41_hc_post_add_owned(x1, x2, residual, post, comb, hc))
    }
    fn dsv41_hc_collapse(
        &self,
        x: &TensorHandle,
        pre: &TensorHandle,
        hc: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_hc_collapse", x, pre, hc =>
            self.inner.dsv41_hc_collapse(x, pre, hc))
    }
    fn dsv41_pool_ratio2(
        &self,
        pend_prefix: &str,
        prev_slots: &[i32],
        state_kv: &TensorHandle,
        state_score: &TensorHandle,
        odd_rows: &[u32],
        head_dim: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_pool_ratio2", state_kv, state_score, head_dim =>
            self.inner.dsv41_pool_ratio2(pend_prefix, prev_slots, state_kv, state_score, odd_rows, head_dim))
    }
    fn dsv41_route_topk(
        &self,
        logits: &TensorHandle,
        bias_prefix: Option<&str>,
        layer: usize,
        k: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.inner
            .dsv41_route_topk(logits, bias_prefix, layer, k, normalize, scale)
    }
    fn dsv41_route_topk_with_x(
        &self,
        logits: &TensorHandle,
        x_for_moe: Option<&TensorHandle>,
        bias_prefix: Option<&str>,
        layer: usize,
        k: usize,
        normalize: bool,
        scale: f32,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.inner.dsv41_route_topk_with_x(
            logits,
            x_for_moe,
            bias_prefix,
            layer,
            k,
            normalize,
            scale,
        )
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
    fn dsv41_sparse_indexer(
        &self,
        iq: &TensorHandle,
        iw: &TensorHandle,
        comp_prefix: &str,
        d_h: usize,
        d_idx: usize,
        n_idx_h: usize,
        ratio: usize,
        top_k: usize,
        pick_blk: bool,
        use_blk: bool,
        cand_bs: usize,
        cand_kb: usize,
        prev_cands: Option<&engine_core::Dsv41CandBlocks>,
        ctx: &ForwardContext,
    ) -> Result<
        Option<(
            engine_core::Dsv41Selection,
            Option<engine_core::Dsv41CandBlocks>,
        )>,
    > {
        self.inner.dsv41_sparse_indexer(
            iq,
            iw,
            comp_prefix,
            d_h,
            d_idx,
            n_idx_h,
            ratio,
            top_k,
            pick_blk,
            use_blk,
            cand_bs,
            cand_kb,
            prev_cands,
            ctx,
        )
    }
    fn dsv41_attn_output_a_prefixed(
        &self,
        attn: &TensorHandle,
        weight_prefix: &str,
        g_cnt: usize,
        d_g: usize,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_attn_output_a_prefixed", attn, weight_prefix, g_cnt, d_g =>
            self.inner.dsv41_attn_output_a_prefixed(attn, weight_prefix, g_cnt, d_g, profile))
    }
    fn dsv41_attn_output_a(
        &self,
        attn: &TensorHandle,
        layer: usize,
        g_cnt: usize,
        d_g: usize,
        profile: KernelDispatchProfile,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_attn_output_a", attn, layer, g_cnt, d_g =>
            self.inner.dsv41_attn_output_a(attn, layer, g_cnt, d_g, profile))
    }
    fn dsv41_single_kv_attention_sel(
        &self,
        q: &TensorHandle,
        k_raw: &TensorHandle,
        raw_layer_prefix: &str,
        sinks_prefix: &str,
        window: usize,
        comp_prefix: Option<&str>,
        comp_selected: Option<&engine_core::Dsv41Selection>,
        ctx: &ForwardContext,
    ) -> Result<TensorHandle> {
        tr!(self, "dsv41_single_kv_attention_sel", q, k_raw, raw_layer_prefix =>
        self.inner.dsv41_single_kv_attention_sel(
            q, k_raw, raw_layer_prefix, sinks_prefix, window, comp_prefix, comp_selected, ctx,
        ))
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
    fn gdn_prep(
        &self,
        cp: &str,
        qkv: &TensorHandle,
        cw: &str,
        bp: &TensorHandle,
        alpha: &TensorHandle,
        dt: &str,
        al: &str,
        hk: usize,
        hv: usize,
        d: usize,
        eps: f32,
        ctx: &ForwardContext,
    ) -> Result<(
        TensorHandle,
        TensorHandle,
        TensorHandle,
        TensorHandle,
        TensorHandle,
    )> {
        let (q, k, v, g, beta) = self
            .inner
            .gdn_prep(cp, qkv, cw, bp, alpha, dt, al, hk, hv, d, eps, ctx)?;
        let mut calls = self.rec.calls.lock().unwrap();
        calls.push(("gdn_prep.q".into(), self.inner.get_floats(&q)?));
        calls.push(("gdn_prep.k".into(), self.inner.get_floats(&k)?));
        calls.push(("gdn_prep.v".into(), self.inner.get_floats(&v)?));
        calls.push(("gdn_prep.g".into(), self.inner.get_floats(&g)?));
        calls.push(("gdn_prep.beta".into(), self.inner.get_floats(&beta)?));
        Ok((q, k, v, g, beta))
    }
    fn rmsnorm_per_head_mul_sigmoid(
        &self,
        x: &TensorHandle,
        gate: &TensorHandle,
        wp: &str,
        eps: f32,
        hd: usize,
    ) -> Result<TensorHandle> {
        tr!(self, "rmsnorm_per_head_mul_sigmoid", x, gate, wp => self.inner.rmsnorm_per_head_mul_sigmoid(x, gate, wp, eps, hd))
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
    fn allocate_hy4_indexer_pool(
        &self,
        p: &str,
        nb: usize,
        bs: usize,
        kpool: usize,
        idx_dim: usize,
    ) -> Result<()> {
        self.inner
            .allocate_hy4_indexer_pool(p, nb, bs, kpool, idx_dim)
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
    fn begin_step(&self, request_id: u64, input_ids: &[u32]) {
        self.inner.begin_step(request_id, input_ids);
    }
    fn begin_step_tagged(&self, request_id: u64, tag: u32, input_ids: &[u32]) {
        self.inner.begin_step_tagged(request_id, tag, input_ids);
    }
    fn end_step(&self) -> Result<()> {
        self.inner.end_step()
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
