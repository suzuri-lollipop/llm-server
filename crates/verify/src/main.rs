//! `verify` CLI: inspect models and run the logit-equivalence gate.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Parser, Subcommand};
use verify::{
    compare_logits, load_model, low_latency_logits, throughput_logits, Oracle, PACKED_TOLERANCE,
};

#[derive(Parser)]
#[command(
    name = "verify",
    about = "Numerical verification harness for the inference engine"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Print the model configuration and weight inventory.
    Inspect {
        #[arg(long)]
        model: PathBuf,
    },
    /// Compare engine logits with the llama.cpp oracle.
    Check {
        #[arg(long)]
        model: PathBuf,
        /// Comma separated prompt token ids.
        #[arg(long, default_value = "1,2,3,4,5,6,7,8")]
        tokens: String,
        #[arg(long, default_value = "4")]
        steps: usize,
        /// Max allowed |delta logit|.
        #[arg(long, default_value_t = PACKED_TOLERANCE)]
        tolerance: f32,
        /// Directory of the reference build (refs/llama.cpp).
        #[arg(long, default_value = "refs/llama.cpp")]
        oracle_dir: PathBuf,
        /// Keep the C/AVX2 kernels off (pure Rust scalar path).
        #[arg(long)]
        no_c_kernels: bool,
        /// Dequantize everything to FP32 at load time.
        #[arg(long)]
        f32_weights: bool,
        /// Threads for the CPU backend (0 = default).
        #[arg(long, default_value_t = 0)]
        threads: usize,
        /// Backend: cpu or cuda.
        #[arg(long, default_value = "cpu")]
        backend: String,
    },
    /// Check that scheduling never changes logits: single-sequence full
    /// prefill vs. chunked/batched execution must agree.
    Sched {
        #[arg(long)]
        model: PathBuf,
        #[arg(
            long,
            default_value = "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20"
        )]
        prompt: String,
        #[arg(long, default_value = "4")]
        steps: usize,
        #[arg(long, default_value_t = 0.0)]
        tolerance: f32,
    },
    /// Write synthetic dense/MoE test models with random weights.
    Gen {
        #[arg(long, default_value = "models/synthetic")]
        out_dir: PathBuf,
        /// Weight type for the F32 originals (K-quants are made with llama-quantize).
        #[arg(long, default_value = "f32")]
        weight_type: String,
        /// Also run llama-quantize for Q4_K_M, Q5_K_M, Q6_K, Q8_0.
        #[arg(long)]
        quantize: bool,
        /// Override experts per token (e.g. 4 = all experts, routing-independent).
        #[arg(long)]
        experts_per_tok: Option<usize>,
        #[arg(long, default_value = "refs/llama.cpp")]
        llama_cpp: PathBuf,
    },
    /// Kernel gate: CUDA backend vs CPU FP32 reference on the same weights.
    Cross {
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "1,2,3,4,5,6,7,8")]
        tokens: String,
        #[arg(long, default_value = "4")]
        steps: usize,
        #[arg(long, default_value_t = PACKED_TOLERANCE)]
        tolerance: f32,
        /// CUDA: keep MoE experts and the PLE table in host memory (streamed).
        #[arg(long)]
        host_experts: bool,
    },
    /// Build the oracle binary.
    BuildOracle {
        #[arg(long, default_value = "refs/llama.cpp")]
        oracle_dir: PathBuf,
    },
}

fn make_backend(
    name: &str,
    opts: backend_cpu::CpuBackendOptions,
    host_experts: bool,
) -> anyhow::Result<Arc<dyn engine_core::ComputeBackend>> {
    #[cfg(not(feature = "cuda"))]
    let _ = host_experts;
    match name {
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let b = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                    host_experts,
                    ..backend_cuda::CudaOptions::default()
                })?;
                use engine_core::ComputeBackend as _;
                eprintln!("cuda backend: {}", b.device_description());
                Ok(Arc::new(b))
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("cuda support not compiled in (build verify with --features cuda)")
            }
        }
        "cpu" => Ok(Arc::new(backend_cpu::CpuBackend::new(opts))),
        other => anyhow::bail!("unknown backend {other}"),
    }
}

fn parse_tokens(s: &str) -> anyhow::Result<Vec<u32>> {
    let mut out = Vec::new();
    for t in s.split(',') {
        let trimmed = t.trim();
        if trimmed.is_empty() {
            anyhow::bail!("empty token id in token list {s:?}");
        }
        let id = trimmed
            .parse::<u32>()
            .map_err(|e| anyhow::anyhow!("invalid token id {trimmed:?} in {s:?}: {e}"))?;
        out.push(id);
    }
    if out.is_empty() {
        anyhow::bail!("token list must not be empty");
    }
    Ok(out)
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Inspect { model } => {
            let loaded = load_model(&model, verify::cpu_backend())?;
            let c = &loaded.info.config.model;
            println!("architecture      : {}", c.architecture);
            println!("layers / hidden   : {} / {}", c.num_layers, c.hidden_size);
            println!(
                "heads / kv heads  : {} / {}",
                c.num_attention_heads, c.num_key_value_heads
            );
            println!("head_dim          : {}", c.head_dim());
            println!("intermediate      : {}", c.intermediate_size);
            println!("vocab             : {}", c.vocab_size);
            println!(
                "rope              : theta={} {:?}",
                c.rope_theta, c.rope_type
            );
            println!(
                "experts           : {} (top {}), shared {}",
                c.num_experts, c.num_experts_per_tok, c.shared_expert_intermediate_size
            );
            println!("context           : {}", c.max_position_embeddings);
            println!("weights loaded    : {}", loaded.num_weights);
            println!(
                "tokenizer         : {} tokens, model {}",
                loaded.info.tokenizer.tokens.len(),
                loaded.info.tokenizer.model
            );
            let mut types = std::collections::HashMap::new();
            for (_, qt) in loaded.info.weights.values() {
                *types.entry(qt.to_string()).or_insert(0usize) += 1;
            }
            println!("weight types      : {:?}", types);
            println!(
                "backend           : {}",
                loaded.backend.device_description()
            );
            let shared: Vec<&String> = loaded
                .info
                .weights
                .keys()
                .filter(|k| k.contains("shared"))
                .collect();
            println!(
                "shared weights    : {} {:?}",
                shared.len(),
                shared.iter().take(4).collect::<Vec<_>>()
            );
            if model
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("basalt"))
            {
                let pack = basalt::Pack::open(&model)?;
                println!(
                    "basalt sections   : {} (experts layers: {})",
                    pack.file.sections().len(),
                    pack.experts_layout.len()
                );
            } else {
                let f = gguf::GgufFile::open(&model)?;
                println!(
                    "gguf tensors      : {} (first: {:?})",
                    f.tensors.len(),
                    f.tensors
                        .iter()
                        .take(6)
                        .map(|t| format!("{}{:?}", t.name, t.dims))
                        .collect::<Vec<_>>()
                );
            }
            Ok(())
        }
        Cmd::Check {
            model,
            tokens,
            steps,
            tolerance,
            oracle_dir,
            no_c_kernels,
            f32_weights,
            threads,
            backend,
        } => {
            let opts = backend_cpu::CpuBackendOptions {
                use_c_kernels: !no_c_kernels,
                storage: if f32_weights {
                    backend_cpu::WeightStorage::AlwaysF32
                } else {
                    backend_cpu::WeightStorage::Auto
                },
                threads,
            };
            let backend: Arc<dyn engine_core::ComputeBackend> =
                make_backend(&backend, opts, false)?;
            let loaded = load_model(&model, backend)?;
            let tokens = parse_tokens(&tokens)?;
            let t0 = std::time::Instant::now();
            let ours = low_latency_logits(&loaded, &tokens, steps, |_| {})?;
            let dt = t0.elapsed();
            let oracle = Oracle::new(&oracle_dir);
            // Feed the oracle our greedy tokens so later steps compare the
            // same conditionals even when two near-tied argmaxes diverge.
            let ours_greedy: Vec<u32> = ours
                .iter()
                .map(|r| {
                    r.iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap()
                        .0 as u32
                })
                .collect();
            let theirs = oracle.run_forced(
                &model,
                &tokens,
                steps,
                Some(&ours_greedy[..ours_greedy.len().saturating_sub(1)]),
            )?;
            let d = compare_logits(&theirs, &ours);
            for (i, (a, b)) in theirs.iter().zip(&ours).enumerate() {
                let di = compare_logits(std::slice::from_ref(a), std::slice::from_ref(b));
                println!(
                    "  step {i}: max |delta| {:.3e}  argmax {} vs {}",
                    di.max_abs,
                    a.iter()
                        .enumerate()
                        .max_by(|x, y| x.1.total_cmp(y.1))
                        .unwrap()
                        .0,
                    b.iter()
                        .enumerate()
                        .max_by(|x, y| x.1.total_cmp(y.1))
                        .unwrap()
                        .0
                );
            }
            println!(
                "backend           : {}",
                loaded.backend.device_description()
            );
            println!(
                "steps / vocab     : {} / {}",
                ours.len(),
                ours.first().map(|r| r.len()).unwrap_or(0)
            );
            println!("max |delta logit| : {:.3e}", d.max_abs);
            println!("mean |delta|      : {:.3e}", d.mean_abs);
            println!("max relative      : {:.3e}", d.max_rel);
            println!("argmax mismatches : {}", d.argmax_mismatches);
            println!("engine time       : {:.1} ms", dt.as_secs_f64() * 1e3);
            let ok = d.passes(tolerance);
            println!(
                "gate              : {} (tolerance {:.1e})",
                if ok { "PASS" } else { "FAIL" },
                tolerance
            );
            if !ok {
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Sched {
            model,
            prompt,
            steps,
            tolerance,
        } => {
            let loaded = load_model(&model, verify::cpu_backend())?;
            let prompt = parse_tokens(&prompt)?;
            let base = low_latency_logits(&loaded, &prompt, steps, |_| {})?;
            // chunked prefill: one token per step
            let chunked = throughput_logits(&loaded, std::slice::from_ref(&prompt), steps, |c| {
                c.scheduler.per_request_chunk_cap = 1;
                c.scheduler.max_prefill_tokens = 3;
                c.scheduler.max_num_batched_tokens = 5;
                c.scheduler.block_size = 4;
            })?;
            let d1 = compare_logits(&base, &chunked[0]);
            println!(
                "chunked prefill   : max |delta| {:.3e}, argmax mismatches {}",
                d1.max_abs, d1.argmax_mismatches
            );
            // three concurrent sequences with mixed prefixes
            let p2 = prompt[..prompt.len() - 3].to_vec();
            let mixed = throughput_logits(
                &loaded,
                &[prompt.clone(), p2.clone(), prompt.clone()],
                steps,
                |c| {
                    c.scheduler.per_request_chunk_cap = 5;
                    c.scheduler.max_prefill_tokens = 7;
                    c.scheduler.max_num_batched_tokens = 9;
                    c.scheduler.block_size = 8;
                    c.scheduler.num_kv_blocks = 6;
                    c.scheduler.context_len = 64;
                },
            )?;
            // the shorter prompt is a different sequence: compare with its own baseline
            let base2 = low_latency_logits(&loaded, &p2, steps, |_| {})?;
            let d2 = compare_logits(&base, &mixed[0]);
            let d3 = compare_logits(&base2, &mixed[1]);
            let d4 = compare_logits(&base, &mixed[2]);
            println!("batched + preempt : max |delta| {:.3e} (seq 0), {:.3e} (seq 1), {:.3e} (seq 2); argmax mismatches {} / {} / {}", d2.max_abs, d3.max_abs, d4.max_abs, d2.argmax_mismatches, d3.argmax_mismatches, d4.argmax_mismatches);
            let ok = d1.passes(tolerance)
                && d2.passes(tolerance)
                && d3.passes(tolerance)
                && d4.passes(tolerance);
            println!(
                "gate              : {} (tolerance {:.1e})",
                if ok { "PASS" } else { "FAIL" },
                tolerance
            );
            if !ok {
                std::process::exit(1);
            }
            Ok(())
        }
        Cmd::Gen {
            out_dir,
            weight_type,
            quantize,
            experts_per_tok,
            llama_cpp,
        } => {
            std::fs::create_dir_all(&out_dir)?;
            let qt =
                engine_core::QuantType::parse(&weight_type).unwrap_or(engine_core::QuantType::F32);
            let tag = weight_type.to_ascii_lowercase();
            let q4 = out_dir.join(format!("synthetic-qwen4-{tag}.gguf"));
            verify::synthetic::write_qwen4(&q4, qt, 42)?;
            println!("wrote {}", q4.display());
            for (name, spec) in [
                ("dense", verify::synthetic::Spec::dense()),
                ("moe", verify::synthetic::Spec::moe()),
                ("moe-shared", verify::synthetic::Spec::moe_shared()),
            ] {
                let spec = match experts_per_tok {
                    Some(k) => verify::synthetic::Spec {
                        experts_per_tok: k,
                        ..spec
                    },
                    None => spec,
                };
                let base = out_dir.join(format!("synthetic-{name}-{tag}.gguf"));
                verify::synthetic::write_model(&base, &spec, qt, 42)?;
                println!("wrote {}", base.display());
                if quantize {
                    for q in ["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"] {
                        let out = out_dir.join(format!("synthetic-{name}-{q}.gguf"));
                        let st =
                            std::process::Command::new(llama_cpp.join("build/bin/llama-quantize"))
                                .arg("--pure")
                                .arg(&base)
                                .arg(&out)
                                .arg(q)
                                .stdout(std::process::Stdio::null())
                                .stderr(std::process::Stdio::null())
                                .status()?;
                        println!(
                            "  quantize {q}: {}",
                            if st.success() { "ok" } else { "FAILED" }
                        );
                        if !st.success() {
                            anyhow::bail!("llama-quantize failed for {q} (status {st})");
                        }
                    }
                }
            }
            Ok(())
        }
        Cmd::Cross {
            model,
            tokens,
            steps,
            tolerance,
            host_experts,
        } => {
            let _ = host_experts;
            #[cfg(feature = "cuda")]
            {
                let tokens = parse_tokens(&tokens)?;
                let cpu = load_model(&model, verify::cpu_backend())?;
                let base = low_latency_logits(&cpu, &tokens, steps, |_| {})?;
                // LK_TRACE_DIR=<dir>: record every op of both backends for the
                // first step and write <dir>/{cpu,cuda}.bin (compare with
                // models/inspect/cmp_trace.py)
                let trace_dir = std::env::var_os("LK_TRACE_DIR").map(std::path::PathBuf::from);
                let eff_host_experts = host_experts
                    || model
                        .extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("basalt"));
                {
                    let cuda = load_model(
                        &model,
                        Arc::new(backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                            host_experts: eff_host_experts,
                            ..backend_cuda::CudaOptions::default()
                        })?),
                    )?;
                    let t0 = std::time::Instant::now();
                    if let Some(dir) = &trace_dir {
                        let rec = Arc::new(verify::traced::Recorder::default());
                        let traced = Arc::new(verify::traced::Traced {
                            inner: Arc::clone(&cuda.backend),
                            rec: rec.clone(),
                        });
                        let _ = verify::low_latency_logits_with(&cuda, traced, &tokens, 1, |_| {})?;
                        verify::traced::dump(&rec, &dir.join("cuda.bin"))?;
                        let rec = Arc::new(verify::traced::Recorder::default());
                        let traced = Arc::new(verify::traced::Traced {
                            inner: Arc::clone(&cpu.backend),
                            rec: rec.clone(),
                        });
                        let _ = verify::low_latency_logits_with(&cpu, traced, &tokens, 1, |_| {})?;
                        verify::traced::dump(&rec, &dir.join("cpu.bin"))?;
                    }
                    let got = low_latency_logits(&cuda, &tokens, steps, |_| {})?;
                    let dt = t0.elapsed();
                    let d = compare_logits(&base, &got);
                    if std::env::var_os("LK_TRACE_STEPS").is_some() {
                        for (i, (a, b)) in base.iter().zip(&got).enumerate() {
                            let di =
                                compare_logits(std::slice::from_ref(a), std::slice::from_ref(b));
                            eprintln!("step {i}: max |delta| {:.3e}", di.max_abs);
                        }
                    }
                    println!("cuda device       : {}", cuda.backend.device_description());
                    println!("max |delta logit| : {:.3e}", d.max_abs);
                    println!("mean |delta|      : {:.3e}", d.mean_abs);
                    println!("argmax mismatches : {}", d.argmax_mismatches);
                    println!("cuda engine time  : {:.1} ms", dt.as_secs_f64() * 1e3);
                    let ok = d.passes(tolerance);
                    println!(
                        "gate              : {} (tolerance {:.1e})",
                        if ok { "PASS" } else { "FAIL" },
                        tolerance
                    );
                    if !ok {
                        std::process::exit(1);
                    }
                }
                Ok(())
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = (model, tokens, steps, tolerance);
                Err(anyhow::anyhow!(
                    "cuda support not compiled in (build verify with --features cuda)"
                ))
            }
        }
        Cmd::BuildOracle { oracle_dir } => {
            let oracle = Oracle::new(&oracle_dir);
            if !oracle.binary.parent().map(|p| p.exists()).unwrap_or(false) {
                if let Some(p) = Path::new(&oracle_dir).parent() {
                    let _ = std::fs::create_dir_all(p.join("oracle"));
                }
            }
            oracle.build()?;
            println!("built {}", oracle.binary.display());
            Ok(())
        }
    }
}
