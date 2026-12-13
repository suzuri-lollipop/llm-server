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
    let backend: Arc<dyn engine_core::ComputeBackend> = match args.backend.as_str() {
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let b = backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                    device: args.device,
                    host_experts: args.host_experts,
                    ..Default::default()
                })?;
                use engine_core::ComputeBackend as _;
                tracing::info!("backend: {}", b.device_description());
                Arc::new(b)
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
    let loader = gguf::GgufLoader::new(&args.model);
    let info = loader.inspect()?;
    let model = engine_core::registry::build_global(&info.config, "")?;
    let n = loader.load(&info, backend.as_ref())?;
    let secs = t0.elapsed().as_secs_f64();
    tracing::info!(arch = %info.config.model.architecture, weights = n, secs, "model loaded from {}", args.model);
    let mut config = info.config.clone();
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
    let mut tokenizer = match &args.tokenizer {
        Some(dir) => llm_tokenizer::Tokenizer::from_hf_dir(dir)?,
        None => llm_tokenizer::Tokenizer::from_gguf(&info.tokenizer, &args.model)?,
    };
    if let Some(t) = &args.chat_template {
        tokenizer.chat_template = Some(t.clone());
    }
    let tokenizer = Arc::new(tokenizer);
    tracing::info!(
        "tokenizer: {} tokens, model {:?}, bos {:?} eos {:?}",
        tokenizer.inner.get_vocab_size(false),
        info.tokenizer.model,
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
