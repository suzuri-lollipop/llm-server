//! `llm-server`: OpenAI- and Anthropic-compatible HTTP API over the engine.

mod engine_thread;
mod http;

use std::sync::Arc;

use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "llm-server",
    about = "Next-gen LLM inference engine HTTP server"
)]
struct Args {
    /// GGUF model file.
    #[arg(long)]
    model: String,
    /// HF tokenizer directory (tokenizer.json); defaults to the GGUF vocabulary.
    #[arg(long)]
    tokenizer: Option<String>,
    /// cpu or cuda.
    #[arg(long, default_value = "cpu")]
    backend: String,
    /// CUDA: keep MoE experts and the PLE table in host memory (streamed)
    #[arg(long)]
    host_experts: bool,
    /// CUDA device index.
    #[arg(long, default_value_t = 0)]
    device: i32,
    /// KV blocks (tokens = blocks * block-size).
    #[arg(long)]
    kv_blocks: Option<usize>,
    /// Tokens per KV block.
    #[arg(long)]
    block_size: Option<usize>,
    /// Maximum context length.
    #[arg(long)]
    context_len: Option<usize>,
    /// Max concurrent sequences.
    #[arg(long)]
    max_seqs: Option<usize>,
    /// Total token budget per step (chunked prefill).
    #[arg(long)]
    max_batched_tokens: Option<usize>,
    /// Prefill budget per step.
    #[arg(long)]
    max_prefill_tokens: Option<usize>,
    /// Per-request chunk cap.
    #[arg(long)]
    chunk_cap: Option<usize>,
    /// Rayon threads for the CPU backend.
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Disable the C/AVX2 kernels (CPU).
    #[arg(long)]
    no_c_kernels: bool,
    /// Dequantize all weights to FP32 at load.
    #[arg(long)]
    f32_weights: bool,
    /// Do not copy a pack's experts into page-locked RAM (they are then
    /// uploaded per use).
    #[arg(long)]
    no_stage_experts: bool,
    /// GPU slots for resident experts (default: all that fit above the reserve).
    #[arg(long)]
    expert_slots: Option<usize>,
    /// MiB of GPU memory to leave free when sizing the expert tier.
    #[arg(long, default_value_t = 4096)]
    vram_reserve_mib: usize,
    /// Basalt routing profile (.prof) to warm the expert tier with.
    #[arg(long)]
    expert_profile: Option<String>,
    /// CUDA: the CPU computes the experts that are not GPU-resident (from
    /// page-locked RAM) instead of streaming them over PCIe.
    #[arg(long)]
    cpu_experts: bool,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Override the chat template (Jinja).
    #[arg(long)]
    chat_template: Option<String>,
    /// Run forwards on a dedicated stream thread (overlap scheduler).
    #[arg(long, default_value_t = true)]
    overlap: bool,
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_target(false)
        .init();
    let args = Args::parse();
    models::install_global();
    #[cfg(feature = "cuda")]
    let mut cuda_backend: Option<Arc<backend_cuda::CudaBackend>> = None;
    let backend: Arc<dyn engine_core::ComputeBackend> = match args.backend.as_str() {
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let b = Arc::new(backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                    device: args.device,
                    host_experts: args.host_experts,
                    cpu_experts: args.cpu_experts,
                    ..Default::default()
                })?);
                use engine_core::ComputeBackend as _;
                tracing::info!("backend: {}", b.device_description());
                cuda_backend = Some(b.clone());
                b
            }
            #[cfg(not(feature = "cuda"))]
            {
                anyhow::bail!("cuda support not compiled in (build server with --features cuda)")
            }
        }
        "cpu" => {
            let opts = backend_cpu::CpuBackendOptions {
                threads: args.threads,
                storage: if args.f32_weights {
                    backend_cpu::WeightStorage::AlwaysF32
                } else {
                    backend_cpu::WeightStorage::Auto
                },
                use_c_kernels: !args.no_c_kernels,
            };
            Arc::new(backend_cpu::CpuBackend::new(opts))
        }
        other => anyhow::bail!("unknown backend {other}"),
    };
    let t0 = std::time::Instant::now();
    // a .basalt pack (Hy4-flash) carries its own metadata; GGUF files go
    // through the GGUF loader
    let is_basalt = args.model.ends_with(".basalt");
    let (mut config, model, mut tokenizer) = if is_basalt {
        let mut pack = basalt::Pack::open(&args.model)?;
        let config = pack.config()?;
        // the GPU reads experts directly from page-locked RAM (zero copy)
        if args.backend == "cuda" && !args.no_stage_experts {
            let t = std::time::Instant::now();
            let bytes = pack.stage_experts_in_ram()?;
            if let Some(ram) = pack.experts_ram() {
                backend.register_host_memory(ram.as_ptr(), ram.len())?;
            }
            tracing::info!(
                gib = bytes as f64 / 1073741824.0,
                secs = t.elapsed().as_secs_f64(),
                "experts staged in RAM and page-locked"
            );
            // the Engram table is read by random rows: keep it in RAM too
            let t = std::time::Instant::now();
            let bytes = pack.stage_engram_in_ram()?;
            tracing::info!(
                gib = bytes as f64 / 1073741824.0,
                secs = t.elapsed().as_secs_f64(),
                "engram table staged in RAM"
            );
        }
        let model = engine_core::registry::build_global(&config, "")?;
        let report = pack.load_weights(backend.as_ref())?;
        // the GPU keeps the most routed experts resident (a fixed slot pool)
        #[cfg(feature = "cuda")]
        if let Some(cuda) = cuda_backend.clone() {
            use engine_core::ComputeBackend as _;
            let slot_bytes = cuda
                .weight_shape("blk.1.experts.0.blob")
                .map(|s| s[1])
                .unwrap_or(0);
            if slot_bytes > 0 {
                let (free, total) = cuda.memory_info()?;
                tracing::info!(
                    free_gib = free as f64 / 1073741824.0,
                    total_gib = total as f64 / 1073741824.0,
                    slot_bytes,
                    "gpu memory before the expert tier"
                );
                let slots = cuda.init_expert_tier(
                    slot_bytes,
                    args.expert_slots,
                    args.vram_reserve_mib * 1048576,
                )?;
                tracing::info!(
                    slots,
                    gib = (slots * slot_bytes) as f64 / 1073741824.0,
                    "expert tier on the GPU"
                );
                if let Some(prof) = &args.expert_profile {
                    let w =
                        cuda.warm_expert_tier_from_profile(std::path::Path::new(prof), &|l, e| {
                            let b = cuda.weight_blob(&format!("blk.{}.experts.{e}.blob", l + 1))?;
                            Ok((b.as_ptr(), b.len()))
                        })?;
                    tracing::info!(warmed = w, "expert tier warmed from the routing profile");
                }
            }
        }
        tracing::info!(
            arch = %config.model.architecture,
            tensors = report.tensors,
            expert_matrices = report.expert_matrices,
            "pack opened: {} sections, {} tensors, {} expert layers",
            pack.file.sections().len(),
            pack.tensors.len(),
            pack.experts_layout.len()
        );
        let meta = pack.tokenizer_meta()?;
        let tokenizer = llm_tokenizer::Tokenizer::from_gguf(&meta, &args.model)?;
        (config, model, tokenizer)
    } else {
        let loader = gguf::GgufLoader::new(&args.model);
        let info = loader.inspect()?;
        let model = engine_core::registry::build_global(&info.config, "")?;
        let n = loader.load(&info, backend.as_ref())?;
        tracing::info!(arch = %info.config.model.architecture, weights = n, "model loaded from {}", args.model);
        let tokenizer = match &args.tokenizer {
            Some(dir) => llm_tokenizer::Tokenizer::from_hf_dir(dir)?,
            None => llm_tokenizer::Tokenizer::from_gguf(&info.tokenizer, &args.model)?,
        };
        (info.config.clone(), model, tokenizer)
    };
    let secs = t0.elapsed().as_secs_f64();
    tracing::info!(secs, "model loaded from {}", args.model);
    if let Some(b) = args.kv_blocks {
        config.scheduler.num_kv_blocks = b;
    }
    if let Some(b) = args.block_size {
        config.scheduler.block_size = b;
    }
    if let Some(c) = args.context_len {
        config.scheduler.context_len = c;
    } else if let Some(top_k) = config.model.qwen4.as_ref().and_then(|q| q.qsa_top_k) {
        // the QSA layers attend densely only within the selection budget;
        // cap the default context so longer prompts are refused at admission
        config.scheduler.context_len = config.scheduler.context_len.min(top_k);
    }
    if let Some(m) = args.max_seqs {
        config.scheduler.max_num_seqs = m;
    }
    if let Some(t) = args.max_batched_tokens {
        config.scheduler.max_num_batched_tokens = t;
    }
    if let Some(t) = args.max_prefill_tokens {
        config.scheduler.max_prefill_tokens = t;
    }
    if let Some(t) = args.chunk_cap {
        config.scheduler.per_request_chunk_cap = t;
    }
    if !is_basalt {
        if let Some(dir) = &args.tokenizer {
            tokenizer = llm_tokenizer::Tokenizer::from_hf_dir(dir)?;
        }
    }
    if let Some(t) = &args.chat_template {
        tokenizer.chat_template = Some(t.clone());
    }
    let tokenizer = Arc::new(tokenizer);
    tracing::info!(
        "tokenizer: {} tokens, model {:?}, bos {:?} eos {:?}",
        tokenizer.inner.get_vocab_size(false),
        tokenizer.model_name,
        tokenizer.bos_token_id,
        tokenizer.eos_token_id
    );
    let eos = tokenizer.eos_token_id;
    let handle = engine_thread::EngineHandle::spawn(
        config,
        model,
        backend,
        eos,
        args.overlap,
        Arc::clone(&tokenizer),
    )?;
    let state = Arc::new(http::AppState {
        engine: handle,
        tokenizer,
        model_id: args.model.clone(),
        next_id: std::sync::atomic::AtomicU64::new(1),
    });
    http::serve(state, &args.host, args.port)
}
