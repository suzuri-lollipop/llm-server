//! `bench`: TTFT / prefill tok/s / decode tok/s and an estimated decode
//! bandwidth, as single-run numbers or as an interleaved A/B comparison
//! with Welch's t-test (the measurement half of the self-improvement gate).

use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use engine_core::{ComputeBackend, SamplingParams, SequenceRequest};
use engines::{HighThroughputEngine, LowLatencyEngine, SequenceState};
use scheduler::StepOutput;

#[derive(Copy, Clone, Debug, PartialEq, Eq, clap::ValueEnum)]
enum PromptPreset {
    /// Multi-turn assistant coding and systems troubleshooting dialogue.
    Conversation,
    /// Technical and architectural prose passage.
    Prose,
    /// Nested JSON schema, API payload, and typed SQL/Rust records.
    Structured,
}

impl PromptPreset {
    fn text(self) -> &'static str {
        match self {
            Self::Conversation => {
                "User: Our inference server has a spike in tail inter-token latency whenever a 4096-token prefill arrives concurrently with 4 active decode streams. What metrics and scheduler knobs should we inspect first?\n\
Assistant: Check three areas in order: (1) verify that decode steps run strictly before prefill chunks in each scheduler pass, (2) measure whether mixed-step prefill piggybacking is capped via --decode-prefill-tokens and --decode-prefill-interval so heavy chunks wait between decode ticks, and (3) inspect whether host-to-device DMA on the compute stream stalls the next layer's attention kernel. Once those bounds are isolated, compare P95 ITL before and after lowering the decode-time prefill token allowance.\n\
User: The mixed-step cap eliminated the P99 spike, but now long-context single-stream prefill TTFT is still compute-bound on non-MLA attention layers.\n\
Assistant: Switching standard paged attention prefill from per-token scalar dot products to GQA-shared tiled Tensor Core FlashAttention reduces redundant global memory reads by the GQA ratio while saturating matrix units.\n"
            }
            Self::Prose => {
                "Modern autoregressive language model serving balances two fundamentally different hardware regimes within the same continuous batching loop. During the prefill phase, processing hundreds or thousands of input tokens in parallel pushes attention projections, gated linear recurrences, and routed mixture-of-experts blocks toward compute intensity where tensor cores and wide memory tiles dominate execution time. Conversely, the decode phase advances only one token or a compact speculative verification window per sequence, transforming every step into a memory-bandwidth-bound sweep across model weights and paged key-value blocks. Bridging both regimes on workstation PCIe topologies requires careful budget separation, asynchronous copy staging, and bit-exact numerical equivalence against floating-point reference implementations across quantization formats.\n"
            }
            Self::Structured => {
                "{\"schema_version\":\"2.1\",\"service\":\"llm-server\",\"scheduler\":{\"block_size\":16,\"max_num_batched_tokens\":4096,\"decode_prefill_tokens\":64,\"decode_prefill_interval\":2},\"models\":[{\"id\":\"hy4-flash\",\"quant\":\"NVFP4\",\"kv_cache\":\"int8\",\"context_len\":262144,\"speculative\":{\"drafter\":\"dfly2\",\"max_k\":4,\"lossless_stochastic\":true}},{\"id\":\"qwen4-35b-a3b\",\"quant\":\"Q8_0\",\"kv_cache\":\"f16\",\"recurrent_layers\":30,\"full_attention_interval\":4}]}\nSELECT request_id, p95_itl_ms, prefill_tok_s, accept_rate FROM bench_runs WHERE backend = 'cuda' AND max_dlogit < 1e-2 ORDER BY recorded_at DESC LIMIT 20;\n"
            }
        }
    }
}

fn resolve_prompt_text(
    prompt_text: Option<String>,
    prompt_preset: Option<PromptPreset>,
) -> anyhow::Result<Option<String>> {
    match (prompt_text, prompt_preset) {
        (Some(_), Some(_)) => {
            anyhow::bail!("--prompt-text and --prompt-preset cannot be used together")
        }
        (Some(t), None) => Ok(Some(t)),
        (None, Some(p)) => Ok(Some(p.text().to_string())),
        (None, None) => Ok(None),
    }
}

#[derive(Parser)]
#[command(name = "bench", about = "Inference engine benchmarks")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Measure a single configuration.
    Run {
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// CUDA: keep MoE experts and the PLE table in host memory (streamed)
        #[arg(long)]
        host_experts: bool,
        #[arg(long)]
        threads: Option<usize>,
        /// KV cache dtype (`auto`, `fp4`, `fp8`, `int8`, `f16`, `f32`).
        #[arg(long, default_value = "auto")]
        kv: String,
        /// Context window length (also sizes the KV block pool).
        #[arg(long)]
        context_len: Option<usize>,
        /// Checkpoint-native speculative decoding draft length (0 = disabled).
        #[arg(long, default_value_t = 0)]
        spec: usize,
        /// Verify speculative greedy output matches non-speculative greedy bit-for-bit.
        #[arg(long)]
        verify_spec: bool,
        /// Real prompt text to tokenize via the GGUF tokenizer (repeated/truncated to --prompt-tokens).
        #[arg(long)]
        prompt_text: Option<String>,
        /// Built-in prompt domain preset (`conversation`, `prose`, or `structured`).
        #[arg(long, value_enum)]
        prompt_preset: Option<PromptPreset>,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        decode_tokens: usize,
        /// Emit one JSON line (for the self-improvement harness).
        #[arg(long)]
        json: bool,
        #[arg(long)]
        seed: Option<u64>,
        /// Sampling temperature (omit to use the model's official recommended value; `0.0` = greedy).
        #[arg(long)]
        temperature: Option<f32>,
        /// Nucleus sampling threshold (omit to use the model's official recommended value).
        #[arg(long)]
        top_p: Option<f32>,
        /// Min-p probability floor relative to top token (omit to use the model's official recommended value).
        #[arg(long)]
        min_p: Option<f32>,
        /// Top-k sampling (omit to use the model's official recommended value; `0` = disabled).
        #[arg(long)]
        top_k: Option<usize>,
        /// Minimum top candidates preserved by top_k/min_p/top_p (omit to use the model's official recommended value).
        #[arg(long, alias = "min-tokens-to-keep")]
        min_k: Option<usize>,
    },
    /// Interleave two configurations (A = baseline binary, B = candidate) and
    /// report the speedup with a Welch t-test on decode time per token.
    Compare {
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "cpu")]
        backend: String,
        /// Threads for run A (e.g. the default) and B (e.g. the candidate).
        #[arg(long, default_value_t = 0)]
        threads_a: usize,
        #[arg(long, default_value_t = 0)]
        threads_b: usize,
        /// KV cache dtype (`auto`, `fp4`, `fp8`, `int8`, `f16`, `f32`).
        #[arg(long, default_value = "auto")]
        kv: String,
        /// Real prompt text to tokenize via the GGUF tokenizer (repeated/truncated to --prompt-tokens).
        #[arg(long)]
        prompt_text: Option<String>,
        /// Built-in prompt domain preset (`conversation`, `prose`, or `structured`).
        #[arg(long, value_enum)]
        prompt_preset: Option<PromptPreset>,
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 32)]
        decode_tokens: usize,
        #[arg(long, default_value_t = 7)]
        runs: usize,
        /// Sampling temperature (omit to use the model's official recommended value; `0.0` = greedy).
        #[arg(long)]
        temperature: Option<f32>,
        /// Nucleus sampling threshold (omit to use the model's official recommended value).
        #[arg(long)]
        top_p: Option<f32>,
        /// Min-p probability floor relative to top token (omit to use the model's official recommended value).
        #[arg(long)]
        min_p: Option<f32>,
        /// Top-k sampling (omit to use the model's official recommended value; `0` = disabled).
        #[arg(long)]
        top_k: Option<usize>,
        /// Minimum top candidates preserved by top_k/min_p/top_p (omit to use the model's official recommended value).
        #[arg(long, alias = "min-tokens-to-keep")]
        min_k: Option<usize>,
        #[arg(long)]
        seed: Option<u64>,
    },
}

struct Sample {
    ttft: Duration,
    prefill_tokens: usize,
    decode: Duration,
    decode_tokens: usize,
    bytes_per_step: u64,
    spec_rounds: u64,
    spec_drafted: u64,
    spec_accepted: u64,
    spec_committed: u64,
    spec_mismatches: Option<usize>,
    sampling_profile: String,
    sampling: SamplingParams,
}

/// `--host-experts` (CUDA): read by `make_backend` through the measurement helpers.
static HOST_EXPERTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

struct BenchOpts {
    kv: String,
    context_len: Option<usize>,
    spec: usize,
    verify_spec: bool,
    prompt_text: Option<String>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    min_p: Option<f32>,
    top_k: Option<usize>,
    min_k: Option<usize>,
}

impl Default for BenchOpts {
    fn default() -> Self {
        Self {
            kv: "auto".into(),
            context_len: None,
            spec: 0,
            verify_spec: false,
            prompt_text: None,
            temperature: None,
            top_p: None,
            min_p: None,
            top_k: None,
            min_k: None,
        }
    }
}

fn resolve_bench_sampling(
    model: &engine_core::ModelConfig,
    opts: &BenchOpts,
    seed: u64,
) -> (String, SamplingParams) {
    let (rec_name, rec) = model.recommended_sampling();
    let overridden = opts.temperature.is_some()
        || opts.top_p.is_some()
        || opts.min_p.is_some()
        || opts.top_k.is_some()
        || opts.min_k.is_some();
    let label = if overridden {
        format!("{rec_name}+override")
    } else {
        rec_name.to_string()
    };
    let params = SamplingParams {
        temperature: opts.temperature.unwrap_or(rec.temperature),
        top_p: opts.top_p.unwrap_or(rec.top_p),
        top_k: opts.top_k.unwrap_or(rec.top_k),
        min_p: opts.min_p.unwrap_or(rec.min_p),
        min_k: opts.min_k.unwrap_or(rec.min_k),
        seed: Some(seed),
        ignore_eos: true,
        ..Default::default()
    };
    (label, params)
}

fn make_backend(name: &str, threads: usize) -> anyhow::Result<Arc<dyn ComputeBackend>> {
    let _host_experts = HOST_EXPERTS.load(std::sync::atomic::Ordering::Relaxed);
    match name {
        "cpu" => Ok(Arc::new(backend_cpu::CpuBackend::new(
            backend_cpu::CpuBackendOptions {
                threads,
                ..Default::default()
            },
        ))),
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                Ok(Arc::new(backend_cuda::CudaBackend::new(
                    backend_cuda::CudaOptions {
                        host_experts: _host_experts,
                        ..backend_cuda::CudaOptions::default()
                    },
                )?))
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("cuda support not compiled in (build bench with --features cuda)")
            }
        }
        other => anyhow::bail!("unknown backend {other}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn measure_with(
    model: &str,
    backend: &str,
    threads: usize,
    n_prompt: usize,
    n_decode: usize,
    seed: u64,
    opts: &BenchOpts,
    warmup: bool,
) -> anyhow::Result<Sample> {
    let backend = make_backend(backend, threads)?;
    let loaded = verify::load_model(model, backend.clone())?;
    let mut config = loaded.info.config.clone();
    config.kv_cache_dtype = opts.kv.clone();
    if let Some(c) = opts.context_len {
        config.scheduler.context_len = c;
        config.scheduler.num_kv_blocks = c.div_ceil(config.scheduler.block_size);
    } else {
        let need_toks = n_prompt + n_decode + 32;
        if need_toks > config.scheduler.num_kv_blocks * config.scheduler.block_size {
            config.scheduler.num_kv_blocks = need_toks.div_ceil(config.scheduler.block_size);
        }
        config.scheduler.context_len = config.scheduler.context_len.max(need_toks);
    }
    let chunk_max = if config.model.qwen4.is_some() && config.scheduler.context_len >= 65536 {
        256
    } else {
        512
    };
    config.scheduler.max_num_batched_tokens = n_prompt.clamp(1, chunk_max);
    config.scheduler.max_prefill_tokens = n_prompt.clamp(1, chunk_max);
    config.scheduler.per_request_chunk_cap = n_prompt.clamp(1, chunk_max);
    // deterministic pseudo prompt or tokenized real text prompt
    let vocab = loaded.info.config.model.vocab_size.max(1) as u32;
    let base_prompt: Option<Vec<u32>> = if let Some(ref text) = opts.prompt_text {
        let tok = llm_tokenizer::Tokenizer::from_gguf(&loaded.info.tokenizer, model)?;
        let ids = tok.encode(text, true)?;
        if ids.is_empty() {
            None
        } else {
            Some(ids)
        }
    } else {
        None
    };
    let make_prompt = |len: usize, s: u64| -> Vec<u32> {
        if let Some(ref ids) = base_prompt {
            let mut out = Vec::with_capacity(len);
            while out.len() < len {
                let take = (len - out.len()).min(ids.len());
                out.extend_from_slice(&ids[..take]);
            }
            out
        } else {
            (0..len)
                .map(|i| (((i as u64 * 7919 + s) % (vocab as u64 - 1)) + 1) as u32)
                .collect()
        }
    };
    let (sampling_profile, base_sampling) = resolve_bench_sampling(&config.model, opts, seed);
    if opts.verify_spec && !base_sampling.is_greedy() {
        anyhow::bail!(
            "--verify-spec checks greedy token-by-token equivalence and requires --temperature 0.0 (resolved profile={sampling_profile}, temperature={})",
            base_sampling.temperature
        );
    }
    let (
        ttft,
        decode,
        actual_decode,
        spec_rounds,
        spec_drafted,
        spec_accepted,
        spec_committed,
        spec_mismatches,
    ) = if opts.spec > 0 {
        let mut engine =
            HighThroughputEngine::new(config.clone(), loaded.model.clone(), backend.clone())?
                .with_spec_k(opts.spec);
        let run_one = |eng: &mut HighThroughputEngine,
                       req_id: u64,
                       prompt: Vec<u32>,
                       max_toks: usize|
         -> anyhow::Result<(Duration, Duration, Vec<u32>)> {
            let mut req = SequenceRequest::new(req_id, prompt);
            let mut sp = base_sampling.clone();
            sp.max_tokens = max_toks;
            req.sampling = sp;
            eng.enqueue(req)?;
            backend.synchronize();
            let t0 = Instant::now();
            let mut ttft_d = Duration::ZERO;
            let mut t1 = Instant::now();
            let mut got_first = false;
            let mut out_ids = Vec::with_capacity(max_toks);
            while eng.has_work() {
                let outs = eng.step_batched()?;
                for o in outs {
                    match o {
                        StepOutput::Token { token, .. } => {
                            if !got_first {
                                backend.synchronize();
                                ttft_d = t0.elapsed();
                                t1 = Instant::now();
                                got_first = true;
                            }
                            out_ids.push(token);
                        }
                        StepOutput::Finished { token: Some(t), .. } => {
                            if !got_first {
                                backend.synchronize();
                                ttft_d = t0.elapsed();
                                t1 = Instant::now();
                                got_first = true;
                            }
                            out_ids.push(t);
                        }
                        _ => {}
                    }
                }
            }
            backend.synchronize();
            Ok((ttft_d, t1.elapsed(), out_ids))
        };
        if warmup {
            let _ = run_one(&mut engine, 1000, make_prompt(n_prompt.min(64), seed), 12)?;
        }
        let prompt = make_prompt(n_prompt, seed);
        let m0 = engine.spec_metrics().clone();
        let (ttft_d, dec_d, spec_ids) = run_one(&mut engine, 1, prompt.clone(), n_decode + 1)?;
        let m1 = engine.spec_metrics().clone();
        let mismatches = if opts.verify_spec {
            // Compare greedy output against non-speculative greedy token-by-token
            // using the same engine/KV pool (avoids double-allocating 262k KV!).
            engine.set_spec_k(0);
            let (_, _, ref_ids) = run_one(&mut engine, 2, prompt, n_decode + 1)?;
            let mut mm = 0usize;
            for (i, (a, b)) in spec_ids.iter().zip(ref_ids.iter()).enumerate() {
                if a != b {
                    if mm < 5 {
                        eprintln!("SPEC MISMATCH at token {i}: spec={a} vs ref={b}");
                    }
                    mm += 1;
                }
            }
            if spec_ids.len() != ref_ids.len() {
                eprintln!(
                    "SPEC LENGTH MISMATCH: spec={} vs ref={}",
                    spec_ids.len(),
                    ref_ids.len()
                );
                mm += spec_ids.len().abs_diff(ref_ids.len());
            }
            Some(mm)
        } else {
            None
        };
        (
            ttft_d,
            dec_d,
            spec_ids.len().saturating_sub(1).max(1),
            m1.rounds - m0.rounds,
            m1.drafted - m0.drafted,
            m1.accepted - m0.accepted,
            m1.committed - m0.committed,
            mismatches,
        )
    } else {
        let mut engine = LowLatencyEngine::new(config, loaded.model.clone(), backend.clone())?;
        if warmup {
            let mut wreq = SequenceRequest::new(1000, make_prompt(n_prompt.min(64), seed))
                .with_sampling(base_sampling.clone());
            let mut wstate = SequenceState::default();
            engine.start_sequence(&mut wreq, &mut wstate)?;
            while !wreq.is_decoding() {
                engine.step_single(&mut wreq, &mut wstate)?;
            }
            for _ in 0..4 {
                engine.step_single(&mut wreq, &mut wstate)?;
            }
            engine.finish_sequence(&wreq, &mut wstate);
            backend.reset_recurrent_state(1000);
            backend.synchronize();
        }
        let prompt = make_prompt(n_prompt, seed);
        let mut req = SequenceRequest::new(1, prompt).with_sampling(base_sampling.clone());
        let mut state = SequenceState::default();
        engine.start_sequence(&mut req, &mut state)?;
        backend.synchronize();
        let t0 = Instant::now();
        while !req.is_decoding() {
            engine.step_single(&mut req, &mut state)?;
        }
        backend.synchronize();
        let ttft_d = t0.elapsed();
        let t1 = Instant::now();
        for _ in 0..n_decode {
            engine.step_single(&mut req, &mut state)?;
        }
        backend.synchronize();
        (ttft_d, t1.elapsed(), n_decode, 0, 0, 0, 0, None)
    };
    // bytes touched per decode step: every linear weight (MoE: the selected share of experts)
    let c = &loaded.info.config.model;
    let bytes: u64 = loaded
        .info
        .weights
        .iter()
        .filter(|(n, _)| !n.ends_with("embed_tokens"))
        .map(|(n, (_, qt))| {
            let rows_cols = weight_elems(&loaded, n);
            let b = (rows_cols as f32 * qt.bits_per_weight() / 8.0) as u64;
            if n.contains("experts.") {
                (b as f64 * c.num_experts_per_tok.max(1) as f64 / c.num_experts.max(1) as f64)
                    as u64
            } else {
                b
            }
        })
        .sum();
    Ok(Sample {
        ttft,
        prefill_tokens: n_prompt,
        decode,
        decode_tokens: actual_decode,
        bytes_per_step: bytes,
        spec_rounds,
        spec_drafted,
        spec_accepted,
        spec_committed,
        spec_mismatches,
        sampling_profile,
        sampling: base_sampling,
    })
}

fn weight_elems(loaded: &verify::LoadedModel, name: &str) -> usize {
    loaded
        .backend
        .weight_shape(name)
        .map(|s| s.iter().product())
        .unwrap_or(0)
}

fn print_sample(s: &Sample, label: &str, json: bool) -> serde_json::Value {
    let prefill_tps = s.prefill_tokens as f64 / s.ttft.as_secs_f64().max(1e-9);
    let decode_tps = s.decode_tokens as f64 / s.decode.as_secs_f64().max(1e-9);
    let gbps =
        s.bytes_per_step as f64 / (s.decode.as_secs_f64() / s.decode_tokens.max(1) as f64) / 1e9;
    let v = serde_json::json!({
        "label": label,
        "ttft_ms": s.ttft.as_secs_f64() * 1e3,
        "prefill_tok_s": prefill_tps,
        "decode_tok_s": decode_tps,
        "decode_ms_per_token": s.decode.as_secs_f64() * 1e3 / s.decode_tokens.max(1) as f64,
        "weights_mib_per_step": s.bytes_per_step as f64 / (1u64 << 20) as f64,
        "decode_bandwidth_gib_s": gbps,
        "sampling_profile": s.sampling_profile,
        "temperature": s.sampling.temperature,
        "top_p": s.sampling.top_p,
        "min_p": s.sampling.min_p,
        "top_k": s.sampling.top_k,
        "min_k": s.sampling.min_k,
    });
    if json {
        println!("{v}");
    } else {
        println!(
            "[{label}] sampling ({}): temp={} top_p={} min_p={} top_k={} min_k={}",
            s.sampling_profile,
            s.sampling.temperature,
            s.sampling.top_p,
            s.sampling.min_p,
            s.sampling.top_k,
            s.sampling.min_k
        );
        println!(
            "[{label}] prompt {} tokens: TTFT {:.1} ms, prefill {:.0} tok/s",
            s.prefill_tokens,
            s.ttft.as_secs_f64() * 1e3,
            prefill_tps
        );
        println!("[{label}] decode {} tokens: {:.1} ms/token, {:.1} tok/s, ~{:.1} MiB weights/step -> {:.1} GiB/s", s.decode_tokens, s.decode.as_secs_f64() * 1e3 / s.decode_tokens as f64, decode_tps, s.bytes_per_step as f64 / (1u64 << 20) as f64, gbps);
        if s.spec_rounds > 0 {
            let acc = 100.0 * s.spec_accepted as f64 / s.spec_drafted.max(1) as f64;
            let mean = s.spec_committed as f64 / s.spec_rounds as f64;
            println!(
                "[{label}] spec: rounds={} drafted={} accepted={} ({:.1}%) mean_committed={:.2} tok/round",
                s.spec_rounds, s.spec_drafted, s.spec_accepted, acc, mean
            );
        }
        if let Some(mm) = s.spec_mismatches {
            println!(
                "[{label}] spec greedy equivalence: {mm} mismatches ({})",
                if mm == 0 { "PASS" } else { "FAIL" }
            );
        }
    }
    v
}

fn welch(a: &[f64], b: &[f64]) -> (f64, f64) {
    if a.len() < 2 || b.len() < 2 {
        return (0.0, 1.0);
    }
    let (ma, mb) = (
        a.iter().sum::<f64>() / a.len() as f64,
        b.iter().sum::<f64>() / b.len() as f64,
    );
    let va = a.iter().map(|x| (x - ma).powi(2)).sum::<f64>() / (a.len() - 1) as f64;
    let vb = b.iter().map(|x| (x - mb).powi(2)).sum::<f64>() / (b.len() - 1) as f64;
    let se2 = va / a.len() as f64 + vb / b.len() as f64;
    if se2 <= 0.0 || !se2.is_finite() {
        return (0.0, 1.0);
    }
    let t = (ma - mb) / se2.sqrt();
    // Two-sided normal approximation: 2 * 0.5 * (1 + erf(-|t|/sqrt(2))) = 1 + erf(-|t|/sqrt(2)).
    let p = (1.0 + erf(-t.abs() / std::f64::consts::SQRT_2)).clamp(0.0, 1.0);
    (t, p)
}

fn erf(x: f64) -> f64 {
    // Abramowitz-Stegun 7.1.26
    let t = 1.0 / (1.0 + 0.3275911 * x.abs());
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-x * x).exp();
    if x >= 0.0 {
        y
    } else {
        -y
    }
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Run {
            model,
            backend,
            host_experts,
            threads,
            kv,
            context_len,
            spec,
            verify_spec,
            prompt_text,
            prompt_preset,
            prompt_tokens,
            decode_tokens,
            json,
            seed,
            temperature,
            top_p,
            min_p,
            top_k,
            min_k,
        } => {
            let threads = threads.unwrap_or(0);
            HOST_EXPERTS.store(host_experts, std::sync::atomic::Ordering::Relaxed);
            let opts = BenchOpts {
                kv,
                context_len,
                spec,
                verify_spec,
                prompt_text: resolve_prompt_text(prompt_text, prompt_preset)?,
                temperature,
                top_p,
                min_p,
                top_k,
                min_k,
            };
            let s = measure_with(
                &model,
                &backend,
                threads,
                prompt_tokens,
                decode_tokens,
                seed.unwrap_or(42),
                &opts,
                true,
            )?;
            let v = print_sample(&s, &format!("{backend}/{threads}"), json);
            if !json {
                let _ = v;
            }
            if let Some(mm) = s.spec_mismatches {
                if mm > 0 {
                    anyhow::bail!("speculative verification failed: {mm} mismatch(es)");
                }
            }
            Ok(())
        }
        Cmd::Compare {
            model,
            backend,
            threads_a,
            threads_b,
            kv,
            prompt_text,
            prompt_preset,
            prompt_tokens,
            decode_tokens,
            runs,
            temperature,
            top_p,
            min_p,
            top_k,
            min_k,
            seed,
        } => {
            let opts = BenchOpts {
                kv,
                prompt_text: resolve_prompt_text(prompt_text, prompt_preset)?,
                temperature,
                top_p,
                min_p,
                top_k,
                min_k,
                ..BenchOpts::default()
            };
            let s_val = seed.unwrap_or(42);
            measure_with(
                &model,
                &backend,
                threads_a,
                prompt_tokens.min(64),
                4,
                s_val,
                &opts,
                false,
            )?;
            measure_with(
                &model,
                &backend,
                threads_b,
                prompt_tokens.min(64),
                4,
                s_val,
                &opts,
                false,
            )?;
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for i in 0..runs {
                let (sa, sb) = if i % 2 == 0 {
                    let sa = measure_with(
                        &model,
                        &backend,
                        threads_a,
                        prompt_tokens,
                        decode_tokens,
                        s_val,
                        &opts,
                        false,
                    )?;
                    let sb = measure_with(
                        &model,
                        &backend,
                        threads_b,
                        prompt_tokens,
                        decode_tokens,
                        s_val,
                        &opts,
                        false,
                    )?;
                    (sa, sb)
                } else {
                    let sb = measure_with(
                        &model,
                        &backend,
                        threads_b,
                        prompt_tokens,
                        decode_tokens,
                        s_val,
                        &opts,
                        false,
                    )?;
                    let sa = measure_with(
                        &model,
                        &backend,
                        threads_a,
                        prompt_tokens,
                        decode_tokens,
                        s_val,
                        &opts,
                        false,
                    )?;
                    (sa, sb)
                };
                a.push(sa.decode.as_secs_f64() / decode_tokens.max(1) as f64);
                b.push(sb.decode.as_secs_f64() / decode_tokens.max(1) as f64);
            }
            let (t, p) = welch(&a, &b);
            let ma = a.iter().sum::<f64>() / a.len() as f64;
            let mb = b.iter().sum::<f64>() / b.len() as f64;
            println!(
                "A {:.3} ms/token  B {:.3} ms/token  speedup A/B {:.3}  t={:.2} p={:.3}",
                ma * 1e3,
                mb * 1e3,
                ma / mb,
                t,
                p
            );
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_prompt_text_presets_and_mutual_exclusion() {
        assert_eq!(resolve_prompt_text(None, None).unwrap(), None);
        assert_eq!(
            resolve_prompt_text(Some("custom prompt".into()), None).unwrap(),
            Some("custom prompt".into())
        );

        let conv = resolve_prompt_text(None, Some(PromptPreset::Conversation))
            .unwrap()
            .expect("conversation preset");
        let prose = resolve_prompt_text(None, Some(PromptPreset::Prose))
            .unwrap()
            .expect("prose preset");
        let structured = resolve_prompt_text(None, Some(PromptPreset::Structured))
            .unwrap()
            .expect("structured preset");

        assert!(!conv.is_empty() && !prose.is_empty() && !structured.is_empty());
        assert_ne!(conv, prose);
        assert_ne!(conv, structured);
        assert_ne!(prose, structured);

        assert!(
            resolve_prompt_text(Some("custom".into()), Some(PromptPreset::Prose)).is_err(),
            "--prompt-text and --prompt-preset must be mutually exclusive"
        );
    }

    #[test]
    fn welch_edge_cases_and_two_sided_p() {
        assert_eq!(welch(&[1.0], &[2.0]), (0.0, 1.0));
        assert_eq!(welch(&[1.0, 1.0], &[1.0, 1.0]), (0.0, 1.0));
        let (t, p) = welch(&[10.0, 11.0, 10.5, 10.2], &[5.0, 5.5, 5.2, 5.1]);
        assert!(t.is_finite() && t > 0.0);
        assert!(p.is_finite() && (0.0..0.01).contains(&p));
    }

    #[test]
    fn bench_defaults_to_official_recommended_sampling_per_architecture() {
        let mut cfg = engine_core::ModelConfig {
            architecture: "qwen4exp".into(),
            num_layers: 1,
            hidden_size: 64,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            intermediate_size: 128,
            vocab_size: 100,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_type: engine_core::RopeType::NeoX,
            rope_dimension_count: None,
            max_position_embeddings: 256,
            head_dim: 16,
            num_experts: 0,
            num_experts_per_tok: 0,
            shared_expert_intermediate_size: 0,
            normalize_expert_weights: false,
            tie_word_embeddings: false,
            qwen4: None,
            hy4: None,
            deepseek41: None,
        };
        let (name, sp) = resolve_bench_sampling(&cfg, &BenchOpts::default(), 42);
        assert_eq!(name, "qwen4-official-thinking");
        assert_eq!(sp.temperature, 1.0);
        assert_eq!(sp.top_p, 0.95);
        assert_eq!(sp.top_k, 20);
        assert_eq!(sp.min_p, 0.0);
        assert_eq!(sp.min_k, 1);

        cfg.architecture = "hy4flash".into();
        let (name_h, sp_h) = resolve_bench_sampling(&cfg, &BenchOpts::default(), 42);
        assert_eq!(name_h, "hy4-flash-official");
        assert_eq!(sp_h.temperature, 0.9);
        assert_eq!(sp_h.top_p, 1.0);
        assert_eq!(sp_h.top_k, 0);

        cfg.architecture = "deepseek41".into();
        let (name_d, sp_d) = resolve_bench_sampling(&cfg, &BenchOpts::default(), 42);
        assert_eq!(name_d, "deepseek41-official");
        assert_eq!(sp_d.temperature, 1.0);
        assert_eq!(sp_d.top_p, 0.95);
        assert_eq!(sp_d.top_k, 0);
    }
}
