//! `bench`: TTFT / prefill tok/s / decode tok/s and an estimated decode
//! bandwidth, as single-run numbers or as an interleaved A/B comparison
//! with Welch's t-test (the measurement half of the self-improvement gate).

use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use engine_core::{ComputeBackend, SequenceRequest};
use engines::{LowLatencyEngine, SequenceState};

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
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 64)]
        decode_tokens: usize,
        /// Emit one JSON line (for the self-improvement harness).
        #[arg(long)]
        json: bool,
        #[arg(long)]
        seed: Option<u64>,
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
        #[arg(long, default_value_t = 512)]
        prompt_tokens: usize,
        #[arg(long, default_value_t = 32)]
        decode_tokens: usize,
        #[arg(long, default_value_t = 7)]
        runs: usize,
    },
}

struct Sample {
    ttft: Duration,
    prefill_tokens: usize,
    decode: Duration,
    decode_tokens: usize,
    bytes_per_step: u64,
}

/// `--host-experts` (CUDA): read by `make_backend` through the measurement helpers.
static HOST_EXPERTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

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

fn measure(
    model: &str,
    backend: &str,
    threads: usize,
    n_prompt: usize,
    n_decode: usize,
    seed: u64,
) -> anyhow::Result<Sample> {
    let backend = make_backend(backend, threads)?;
    let loaded = verify::load_model(model, backend.clone())?;
    let mut config = loaded.info.config.clone();
    config.scheduler.max_num_batched_tokens = n_prompt.max(1);
    let mut engine = LowLatencyEngine::new(config, loaded.model.clone(), backend.clone())?;
    // deterministic pseudo prompt inside the vocabulary
    let vocab = loaded.info.config.model.vocab_size.max(1) as u32;
    let prompt: Vec<u32> = (0..n_prompt)
        .map(|i| (((i as u64 * 7919 + seed) % (vocab as u64 - 1)) + 1) as u32)
        .collect();
    let mut req = SequenceRequest::new(1, prompt);
    let mut state = SequenceState::default();
    engine.start_sequence(&mut req, &mut state)?;
    backend.synchronize();
    let t0 = Instant::now();
    while !req.is_decoding() {
        engine.step_single(&mut req, &mut state)?;
    }
    let ttft = t0.elapsed();
    let t1 = Instant::now();
    for _ in 0..n_decode {
        engine.step_single(&mut req, &mut state)?;
    }
    let decode = t1.elapsed();
    backend.synchronize();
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
        decode_tokens: n_decode,
        bytes_per_step: bytes,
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
        "label": label, "ttft_ms": s.ttft.as_secs_f64() * 1e3, "prefill_tok_s": prefill_tps,
        "decode_tok_s": decode_tps, "decode_ms_per_token": s.decode.as_secs_f64() * 1e3 / s.decode_tokens.max(1) as f64,
        "weights_mib_per_step": s.bytes_per_step as f64 / (1u64 << 20) as f64, "decode_bandwidth_gib_s": gbps,
    });
    if json {
        println!("{v}");
    } else {
        println!(
            "[{label}] prompt {} tokens: TTFT {:.1} ms, prefill {:.0} tok/s",
            s.prefill_tokens,
            s.ttft.as_secs_f64() * 1e3,
            prefill_tps
        );
        println!("[{label}] decode {} tokens: {:.1} ms/token, {:.1} tok/s, ~{:.1} MiB weights/step -> {:.1} GiB/s", s.decode_tokens, s.decode.as_secs_f64() * 1e3 / s.decode_tokens as f64, decode_tps, s.bytes_per_step as f64 / (1u64 << 20) as f64, gbps);
    }
    v
}

fn welch(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (ma, mb) = (
        a.iter().sum::<f64>() / a.len() as f64,
        b.iter().sum::<f64>() / b.len() as f64,
    );
    let va = a.iter().map(|x| (x - ma).powi(2)).sum::<f64>() / (a.len() - 1) as f64;
    let vb = b.iter().map(|x| (x - mb).powi(2)).sum::<f64>() / (b.len() - 1) as f64;
    let t = (ma - mb) / ((va / a.len() as f64 + vb / b.len() as f64).sqrt());
    // Welch-Satterthwaite degrees of freedom, then a normal approximation for p
    let df = (va / a.len() as f64 + vb / b.len() as f64).powi(2)
        / ((va / a.len() as f64).powi(2) / (a.len() - 1) as f64
            + (vb / b.len() as f64).powi(2) / (b.len() - 1) as f64);
    let _ = df;
    let p = 0.5 * (1.0 + erf(-t.abs() / 2f64.sqrt()));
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
            prompt_tokens,
            decode_tokens,
            json,
            seed,
        } => {
            let threads = threads.unwrap_or(0);
            HOST_EXPERTS.store(host_experts, std::sync::atomic::Ordering::Relaxed);
            // warm-up
            measure(
                &model,
                &backend,
                threads,
                prompt_tokens.min(64),
                4,
                seed.unwrap_or(1),
            )?;
            let s = measure(
                &model,
                &backend,
                threads,
                prompt_tokens,
                decode_tokens,
                seed.unwrap_or(1),
            )?;
            let v = print_sample(&s, &format!("{backend}/{threads}"), json);
            if !json {
                let _ = v;
            }
            Ok(())
        }
        Cmd::Compare {
            model,
            backend,
            threads_a,
            threads_b,
            prompt_tokens,
            decode_tokens,
            runs,
        } => {
            measure(&model, &backend, threads_a, prompt_tokens.min(64), 4, 1)?;
            measure(&model, &backend, threads_b, prompt_tokens.min(64), 4, 1)?;
            let (mut a, mut b) = (Vec::new(), Vec::new());
            for i in 0..runs {
                let sa = measure(&model, &backend, threads_a, prompt_tokens, decode_tokens, 1)?;
                let sb = measure(&model, &backend, threads_b, prompt_tokens, decode_tokens, 1)?;
                if i % 2 == 0 {
                    a.push(sa.decode.as_secs_f64() / decode_tokens as f64);
                    b.push(sb.decode.as_secs_f64() / decode_tokens as f64);
                } else {
                    a.push(sb.decode.as_secs_f64() / decode_tokens as f64);
                    b.push(sa.decode.as_secs_f64() / decode_tokens as f64);
                }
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
