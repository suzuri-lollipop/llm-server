//! `llm-server`: OpenAI- and Anthropic-compatible HTTP API over the engine.

mod engine_thread;
mod http;
mod output_parser;
mod telemetry;
#[cfg(feature = "cuda")]
mod tier_setup;

use std::sync::Arc;

use anyhow::Context as _;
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
    /// External multimodal vision projector GGUF (`mmproj`). Auto-loaded from
    /// `.basalt` packs that embed `vision/mmproj` when omitted.
    #[arg(long)]
    mmproj: Option<String>,
    /// cpu or cuda.
    #[arg(long, default_value = "cpu")]
    backend: String,
    /// CUDA: keep MoE experts and the PLE table in host memory (streamed)
    #[arg(long)]
    host_experts: bool,
    /// CUDA device index.
    #[arg(long, default_value_t = 0)]
    device: i32,
    /// KV cache storage dtype: auto, fp4 (DeepSeek-V4.1 native MXFP8+NVFP4+MXFP4), fp8 (native E4M3), int8, f16, or f32.
    #[arg(long, alias = "kv-cache-dtype", default_value = "auto")]
    kv: String,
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
    /// Prefill token cap when sharing a step with active decode sequences
    /// (0 = uncapped; defaults to 16 with --host-experts, else 256).
    #[arg(long)]
    decode_prefill_tokens: Option<usize>,
    /// Steps between piggybacked prefill chunks while decode is active
    /// (1 = every step; >= 2 reserves intervening steps for decode + drafter).
    #[arg(long)]
    decode_prefill_interval: Option<usize>,
    /// Rayon threads for the CPU backend.
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// Disable the C/AVX2/ASM host kernels (CPU GEMV, FP32 dot, Engram E4M3, CPU MoE reduction).
    #[arg(long)]
    no_c_kernels: bool,
    /// Dequantize all weights to FP32 at load.
    #[arg(long)]
    f32_weights: bool,
    /// Do not copy a pack's experts into RAM (read from mmap instead).
    #[arg(long)]
    no_stage_experts: bool,
    /// Stage the 59 GiB Engram table into anonymous RAM at startup (default:
    /// off — warms asynchronously into page cache in the background when RAM allows).
    #[arg(long)]
    stage_engram: bool,
    /// Disable background page-cache warming of the 59 GiB Engram table.
    #[arg(long)]
    no_warm_engram: bool,
    /// Page-lock the full 78 GiB experts buffer with cudaHostRegister at
    /// startup (off by default to avoid a ~30s startup stall).
    #[arg(long)]
    pin_experts: bool,
    /// Progressively page-lock the staged experts buffer in 64 MiB chunks on a
    /// background thread after startup so serving begins immediately (`D-5a`).
    #[arg(long)]
    bg_pin_experts: bool,
    /// Engram / PLE table read mode: `auto` (default: `direct` when RAM cannot hold
    /// both experts and Engram, else `mmap`), `mmap` (OS page cache), or `direct`
    /// (`pread` reads avoiding page-cache thrashing on memory-constrained hosts, `S-4`).
    #[arg(long, default_value = "auto")]
    ple_io: String,
    /// GPU slots for resident experts (default: all that fit above the reserve).
    #[arg(long)]
    expert_slots: Option<usize>,
    /// MiB of GPU memory to leave free when sizing the expert tier.
    #[arg(long, default_value_t = 1536)]
    vram_reserve_mib: usize,
    /// MiB of host RAM to leave free when sizing exclusive RAM expert staging
    /// and the 3-tier SSD-backed cold expert cache.
    #[arg(long, default_value_t = 4096)]
    ram_reserve_mib: usize,
    /// Basalt routing profile (.prof) to warm the expert tier with.
    #[arg(long)]
    expert_profile: Option<String>,
    /// Record live MoE expert routing counts into a Basalt-compatible `.prof` file.
    #[arg(long)]
    record_expert_profile: Option<String>,
    /// External DSpark speculative drafter GGUF file (DeepSeek-V4.1-Flash).
    #[arg(long)]
    dspark: Option<String>,
    /// CUDA: the CPU computes the experts that are not GPU-resident (from
    /// NUMA-striped RAM) instead of streaming them over PCIe. Auto-enabled for
    /// `.basalt` models with `--host-experts` unless `--no-cpu-experts` is set.
    #[arg(long)]
    cpu_experts: bool,
    /// CUDA: disable the NUMA CPU expert tier (stream misses over PCIe instead).
    #[arg(long)]
    no_cpu_experts: bool,
    /// CUDA: disable decode-time CPU + dual-GPU PCIe hybrid miss splitting (run
    /// all decode/verify misses on CPU only).
    #[arg(long)]
    no_decode_pcie_split: bool,
    /// CUDA: lossy decode routing (Basalt --route-tail-skip R). Skip a non-resident
    /// expert when every window entry naming it ranks R or lower by router weight
    /// (0-based of top-k). Fewer missed experts -> faster decode, small accuracy
    /// trade. 0 = off; try 8..15 for top-16. Decode windows only.
    #[arg(long, default_value_t = 0)]
    route_tail_skip: usize,
    /// CUDA: lossy decode routing (Basalt --route-prior L). Add L to the selection
    /// score of GPU-resident experts so top-k prefers them (higher tier hit rate);
    /// weights stay the router's own. 0 = off. Decode windows only.
    #[arg(long, default_value_t = 0.0)]
    route_prior: f32,
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Override the chat template (Jinja).
    #[arg(long)]
    chat_template: Option<String>,
    /// Run forwards on a dedicated stream thread (overlap scheduler).
    #[arg(long, overrides_with = "no_overlap")]
    overlap: bool,
    /// Disable the overlap scheduler (run forwards synchronously on the engine thread).
    #[arg(long, overrides_with = "overlap")]
    no_overlap: bool,
    /// Maximum DFly2 / DSpark / in-file MTP speculative draft tokens per round (default: 5
    /// for DFly2 / DSpark, 4 for Qwen4 MTP or standalone DeepSeek41 SuffixDrafter; pass `--spec 0` to disable).
    #[arg(long)]
    spec: Option<usize>,
    /// Disable n-gram SuffixDrafter lookup/hybrid speculative extension.
    #[arg(long)]
    no_suffix_draft: bool,
    /// DSpark drafter experts kept per stage on DeepSeek-V4.1-Flash (default: 32; pass 0 for all 128).
    #[arg(long)]
    draft_experts: Option<usize>,
    /// Optional 3x128 Basalt routing profile (.prof) overriding the built-in DSpark expert ranking.
    #[arg(long)]
    dspark_profile: Option<String>,
    /// Allow fetching remote `http://` / `https://` image URLs (default: off to block SSRF).
    #[arg(long)]
    allow_remote_image_urls: bool,
}

fn apply_scheduler_overrides(
    config: &mut engine_core::EngineConfig,
    args: &Args,
    eff_host_experts: bool,
) -> anyhow::Result<()> {
    config.kv_cache_dtype = args.kv.clone();
    let _ = engine_core::KvDtype::parse(&config.kv_cache_dtype)?;
    if config.model.deepseek41.is_some()
        && (config.kv_cache_dtype.trim().is_empty()
            || config.kv_cache_dtype.eq_ignore_ascii_case("auto"))
    {
        // DeepSeek-V4.1-Flash is trained with native MXFP8 window + NVFP4 compressed KV
        // + MXFP4 sparse indexer rounding (920 B/tok vs 3,200 B/tok FP16); pass `--kv f16`
        // for unrounded FP16 KV.
        config.kv_cache_dtype = "fp4".to_string();
    }
    if let Some(b) = args.block_size {
        if b == 0 {
            anyhow::bail!("--block-size must be greater than 0");
        }
        config.scheduler.block_size = b;
    }
    if let Some(c) = args.context_len {
        if c == 0 {
            anyhow::bail!("--context-len must be greater than 0");
        }
        config.scheduler.context_len = c;
        if args.kv_blocks.is_none() {
            config.scheduler.num_kv_blocks = c.div_ceil(config.scheduler.block_size);
        }
    }
    if let Some(b) = args.kv_blocks {
        if b == 0 {
            anyhow::bail!("--kv-blocks must be greater than 0");
        }
        config.scheduler.num_kv_blocks = b;
    } else if args.context_len.is_none()
        && (config.model.deepseek41.is_some() || config.model.qwen4.is_some())
    {
        // Avoid advertising 1M context_len against 1,024 default KV blocks (16K tokens)
        // when neither --context-len nor --kv-blocks is explicitly specified.
        let default_ctx = 32768usize.min(config.model.max_position_embeddings);
        config.scheduler.context_len = default_ctx;
        config.scheduler.num_kv_blocks = default_ctx.div_ceil(config.scheduler.block_size);
    }
    if let Some(m) = args.max_seqs {
        if m == 0 {
            anyhow::bail!("--max-seqs must be greater than 0");
        }
        config.scheduler.max_num_seqs = m;
    }
    if let Some(t) = args.max_batched_tokens {
        if t == 0 {
            anyhow::bail!("--max-batched-tokens must be greater than 0");
        }
        config.scheduler.max_num_batched_tokens = t;
    }
    if let Some(t) = args.max_prefill_tokens {
        if t == 0 {
            anyhow::bail!("--max-prefill-tokens must be greater than 0");
        }
        config.scheduler.max_prefill_tokens = t;
    }
    if let Some(t) = args.chunk_cap {
        if t == 0 {
            anyhow::bail!("--chunk-cap must be greater than 0");
        }
        config.scheduler.per_request_chunk_cap = t;
    }
    if let Some(t) = args.decode_prefill_tokens {
        config.scheduler.decode_prefill_tokens = t;
    } else if eff_host_experts {
        // Host-offloaded MoE (e.g. Hy4-flash) stalls active decode for 1-2 s
        // under a 256-token piggyback chunk; default to 16 tokens so mixed
        // steps stay responsive while standalone prefill uses large chunks
        // (amortizing the 78 GiB non-resident experts across 2,048 tokens!).
        config.scheduler.decode_prefill_tokens = config.scheduler.decode_prefill_tokens.min(16);
    }
    if config.model.hy4.is_some() && eff_host_experts {
        // Sub-chunked `engram`, `attention`, Layer-0 dense FFN, and MoE `shared_out`
        // plus in-place `hc_post` bound peak GPU0 activations to ~1.34 GiB at T=17,664,
        // letting solo `--max-seqs 1 --pin-experts` prefill scan all 512 routed experts
        // ONCE across a 16k prompt instead of 4-5 times (mirroring DeepSeek-V4.1 below).
        let hy4_multi_chunk = if args.pin_experts || args.bg_pin_experts {
            4096
        } else {
            2048
        };
        let solo_chunk = if args.max_seqs == Some(1) && (args.pin_experts || args.bg_pin_experts) {
            17664
        } else if args.max_seqs == Some(1) {
            8192
        } else {
            hy4_multi_chunk
        };
        if args.max_prefill_tokens.is_none() {
            config.scheduler.max_prefill_tokens =
                config.scheduler.max_prefill_tokens.max(solo_chunk);
        }
        if args.chunk_cap.is_none() {
            config.scheduler.per_request_chunk_cap =
                config.scheduler.per_request_chunk_cap.max(solo_chunk);
        }
        if args.max_batched_tokens.is_none() {
            config.scheduler.max_num_batched_tokens =
                config.scheduler.max_num_batched_tokens.max(solo_chunk);
        }
    }
    if config.model.deepseek41.is_some() && eff_host_experts {
        // Sub-chunked `attention()` and `hc_fn_subchunked()` bound wide `[T, 32768]` and
        // `[T, 20480]` activations to 1024 rows, letting a 17,664-token solo prefill chunk
        // scan all 384 experts once on 16k prompts (matching Basalt split single-pass I/O).
        let dsv_solo_chunk = 17664usize;
        let dsv_multi_chunk = 4352usize;
        if args.max_prefill_tokens.is_none() {
            config.scheduler.max_prefill_tokens = if args.max_seqs == Some(1) {
                config.scheduler.max_prefill_tokens.max(dsv_solo_chunk)
            } else {
                config.scheduler.max_prefill_tokens.max(dsv_multi_chunk)
            };
        }
        if args.chunk_cap.is_none() {
            config.scheduler.per_request_chunk_cap = if args.max_seqs == Some(1) {
                config.scheduler.per_request_chunk_cap.max(dsv_solo_chunk)
            } else {
                config.scheduler.per_request_chunk_cap.max(dsv_multi_chunk)
            };
        }
        if args.max_batched_tokens.is_none() {
            config.scheduler.max_num_batched_tokens = if args.max_seqs == Some(1) {
                config.scheduler.max_num_batched_tokens.max(dsv_solo_chunk)
            } else {
                config.scheduler.max_num_batched_tokens.max(dsv_multi_chunk)
            };
        }
    }
    if let Some(iv) = args.decode_prefill_interval {
        config.scheduler.decode_prefill_interval = iv.max(1);
    }
    // At 64k–262k context on single-GPU Qwen4 with in-file MTP + 2-bit head screen,
    // keep default prefill chunks <= 256 tokens so peak scratch fits comfortably in 24 GB.
    if config.model.qwen4.is_some() && config.scheduler.context_len >= 65536 {
        if args.max_prefill_tokens.is_none() {
            config.scheduler.max_prefill_tokens = config.scheduler.max_prefill_tokens.min(256);
        }
        if args.chunk_cap.is_none() {
            config.scheduler.per_request_chunk_cap =
                config.scheduler.per_request_chunk_cap.min(256);
        }
        if args.max_batched_tokens.is_none() {
            config.scheduler.max_num_batched_tokens =
                config.scheduler.max_num_batched_tokens.min(256);
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn host_mem_total_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|txt| {
                txt.lines()
                    .find(|l| l.starts_with("MemTotal:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|kb| kb.parse::<u64>().ok())
                    .map(|kb| kb.saturating_mul(1024))
            })
            .unwrap_or(0)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

#[cfg(feature = "cuda")]
fn estimate_model_kv_bytes(config: &engine_core::EngineConfig) -> u64 {
    let pool_tokens = (config.scheduler.num_kv_blocks * config.scheduler.block_size) as u64;
    if let Some(hy4) = &config.model.hy4 {
        let sparse_layers = hy4.is_swa.iter().filter(|&&swa| !swa).count() as u64;
        // Per sparse-layer token: MLA KV row + FP16 pooled sparse indexer entry (64 B/tok).
        let row_bytes: u64 = match engine_core::KvDtype::parse(&config.kv_cache_dtype)
            .unwrap_or(engine_core::KvDtype::Auto)
        {
            engine_core::KvDtype::Fp8 => 720,
            engine_core::KvDtype::Int8 | engine_core::KvDtype::Fp4 => 736,
            engine_core::KvDtype::F32 => 2368,
            engine_core::KvDtype::F16 | engine_core::KvDtype::Auto => 1216,
        };
        return sparse_layers
            .saturating_mul(pool_tokens)
            .saturating_mul(row_bytes)
            .saturating_add(256 << 20);
    }
    if let Some(d41) = &config.model.deepseek41 {
        let kv_low = config.kv_cache_dtype.to_ascii_lowercase();
        let comp_row_b: u64 = match kv_low.as_str() {
            "f32" | "fp32" | "float32" => ((d41.head_dim + d41.indexer_key_length) * 4) as u64,
            "f16" | "fp16" | "float16" => ((d41.head_dim + d41.indexer_key_length) * 2) as u64,
            // Native FP4 compressed KV (NVFP4 comp + MXFP4 k_idx, 16B aligned = 368 B for 512+128)
            _ => {
                let d_h = d41.head_dim;
                let d_idx = d41.indexer_key_length;
                ((d_h / 16).div_ceil(16) * 16
                    + (d_h / 2).div_ceil(16) * 16
                    + (d_idx / 32).div_ceil(16) * 16
                    + (d_idx / 2).div_ceil(16) * 16) as u64
            }
        };
        let bs = config.scheduler.block_size.max(1) as u64;
        let num_blocks = config.scheduler.num_kv_blocks as u64;
        let mut comp_total = 0u64;
        for l in 0..config.model.num_layers {
            let ratio = d41.compress_ratio(l) as u64;
            if ratio > 0 && d41.kv_source(l) == Some(l) {
                let comp_bs = if ratio > 1 && bs.is_multiple_of(ratio) {
                    bs / ratio
                } else {
                    bs
                };
                comp_total = comp_total.saturating_add(num_blocks * comp_bs * comp_row_b);
            }
        }
        // Compact SWA-128 per-sequence rings (40 layers ~25-47 MiB) + 192 KiB comp_pending
        // + 256 MiB workspace headroom.
        return comp_total.saturating_add(320 << 20);
    }
    if let Some(q4) = &config.model.qwen4 {
        let full_layers = (0..config.model.num_layers)
            .filter(|&l| !q4.is_recurrent(l))
            .count() as u64;
        let kv_dim = (config.model.num_key_value_heads * config.model.head_dim()) as u64;
        let kv_elem_bytes: u64 = match config.kv_cache_dtype.to_ascii_lowercase().as_str() {
            "int8" | "fp8" | "f8" => 1,
            "f32" | "fp32" | "float32" => 4,
            _ => 2,
        };
        let qsa_extra: u64 = if q4.qsa_idx_dim > 0 {
            let ratio = q4
                .qsa_compress_ratios
                .iter()
                .copied()
                .find(|&r| r > 0)
                .unwrap_or(0);
            (q4.qsa_idx_dim * 2).checked_div(ratio).unwrap_or(0) as u64
        } else {
            0
        };
        let row_bytes = 2 * kv_dim * kv_elem_bytes + qsa_extra + 32;
        return full_layers
            .saturating_mul(pool_tokens)
            .saturating_mul(row_bytes)
            .saturating_add(160 << 20);
    }
    0
}

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .with_target(false)
        .init();
    let args = Args::parse();
    if args.no_c_kernels {
        kernels_c::set_c_kernels_disabled(true);
    }
    // Lossy decode routing and hybrid-split knobs read by the CUDA backend.
    if args.route_tail_skip > 0 {
        std::env::set_var("LK_ROUTE_TAIL_SKIP", args.route_tail_skip.to_string());
    }
    if args.route_prior > 0.0 {
        std::env::set_var("LK_ROUTE_PRIOR", args.route_prior.to_string());
    }
    if args.no_decode_pcie_split {
        std::env::set_var("LK_NO_DECODE_PCIE_SPLIT", "1");
    }
    if args.no_suffix_draft {
        std::env::set_var("LK_NO_SUFFIX_DRAFT", "1");
    }

    if args.cpu_experts && args.no_cpu_experts {
        anyhow::bail!("--cpu-experts and --no-cpu-experts cannot both be set");
    }
    let ple_mode = basalt::PleIoMode::parse(&args.ple_io)?;
    if args.pin_experts && args.bg_pin_experts {
        anyhow::bail!("--pin-experts and --bg-pin-experts cannot both be set");
    }
    if args.no_stage_experts && (args.pin_experts || args.bg_pin_experts) {
        anyhow::bail!("--no-stage-experts and --pin-experts/--bg-pin-experts cannot both be set");
    }
    if args.stage_engram && args.no_warm_engram {
        anyhow::bail!("--stage-engram and --no-warm-engram cannot both be set");
    }
    models::install_global();
    let is_basalt = std::path::Path::new(&args.model)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("basalt"));
    let eff_host_experts = args.host_experts || is_basalt;
    #[cfg(feature = "cuda")]
    let mut cuda_backend: Option<Arc<backend_cuda::CudaBackend>> = None;
    #[allow(unused_assignments)]
    let mut cpu_backend: Option<Arc<backend_cpu::CpuBackend>> = None;
    let backend: Arc<dyn engine_core::ComputeBackend> = match args.backend.as_str() {
        "cuda" => {
            #[cfg(feature = "cuda")]
            {
                let use_cpu_experts =
                    !args.no_cpu_experts && (args.cpu_experts || (eff_host_experts && is_basalt));
                let b = Arc::new(backend_cuda::CudaBackend::new(backend_cuda::CudaOptions {
                    device: args.device,
                    host_experts: eff_host_experts,
                    cpu_experts: use_cpu_experts,
                    ..Default::default()
                })?);
                use engine_core::ComputeBackend as _;
                tracing::info!(
                    cpu_experts = use_cpu_experts,
                    "backend: {}",
                    b.device_description()
                );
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
            let b = Arc::new(backend_cpu::CpuBackend::new(opts));
            cpu_backend = Some(Arc::clone(&b));
            b
        }
        other => anyhow::bail!("unknown backend {other}"),
    };
    let t0 = std::time::Instant::now();
    // a .basalt pack (Hy4-flash / DeepSeek-V4.1 / Qwen4) carries its own metadata;
    // GGUF files go through the GGUF loader
    let mut staged_experts_bytes = 0u64;
    let mut staged_engram_bytes = 0u64;
    let mut engram_disk_bytes = 0u64;
    let mut vision_disk_bytes = 0u64;
    let mut eff_ple_mode = ple_mode;
    let (config, model, mut tokenizer, basalt_pack, _experts_staged) = if is_basalt {
        let mut pack = basalt::Pack::open(&args.model)?;
        let experts_bytes_init = pack.experts_section_bytes() as u64;
        let engram_bytes_init = pack.engram_or_ple_bytes();
        #[cfg(feature = "cuda")]
        if eff_ple_mode == basalt::PleIoMode::Auto {
            let mem_total = host_mem_total_bytes();
            let auto_direct = engram_bytes_init > 0
                && !args.stage_engram
                && mem_total > 0
                && experts_bytes_init
                    .saturating_add(engram_bytes_init)
                    .saturating_add(24 << 30)
                    > mem_total;
            eff_ple_mode = if auto_direct {
                basalt::PleIoMode::Direct
            } else {
                basalt::PleIoMode::Mmap
            };
            tracing::info!(
                mode = ?eff_ple_mode,
                experts_gib = experts_bytes_init as f64 / 1073741824.0,
                engram_gib = engram_bytes_init as f64 / 1073741824.0,
                mem_total_gib = mem_total as f64 / 1073741824.0,
                "auto-resolved --ple-io mode"
            );
        }
        #[cfg(not(feature = "cuda"))]
        if eff_ple_mode == basalt::PleIoMode::Auto {
            let _ = (experts_bytes_init, engram_bytes_init);
            eff_ple_mode = basalt::PleIoMode::Mmap;
        }
        pack.set_ple_io(eff_ple_mode)?;
        if eff_ple_mode == basalt::PleIoMode::Direct && !args.stage_engram {
            pack.advise_engram_dontneed();
            #[cfg(feature = "cuda")]
            if let (Some(cuda), Some((f, off))) = (&cuda_backend, pack.engram_direct_reader()) {
                cuda.set_ple_direct_file(f, off);
            }
        }
        engram_disk_bytes = pack.engram_or_ple_bytes();
        vision_disk_bytes = pack
            .section_len("vision/mmproj")
            .max(pack.section_len("vision"));
        let mut config = pack.config()?;
        apply_scheduler_overrides(&mut config, &args, eff_host_experts)?;
        let experts_bytes = pack.experts_section_bytes();
        let skip_stage_experts = {
            #[cfg(feature = "cuda")]
            {
                let mut skip = args.no_stage_experts;
                let engram_bytes = pack.engram_or_ple_bytes();
                // Non-NVFP4 packs (e.g. DeepSeek-V4.1 STQ PAIR1 / MXFP4 / IQ*) benefit
                // strictly from exclusive VRAM + tightly-packed Tier-2 HostExpertCache
                // placement rather than duplicating ~35 GiB of VRAM-resident experts in RAM.
                if !skip
                    && experts_bytes > 0
                    && !pack.has_nvfp4_experts()
                    && std::env::var_os("LK_FORCE_STAGE_EXPERTS").is_none()
                {
                    skip = true;
                    tracing::info!(
                        experts_gib = experts_bytes as f64 / 1073741824.0,
                        engram_gib = engram_bytes as f64 / 1073741824.0,
                        "non-NVFP4 .basalt pack: preferring exclusive VRAM + tight Tier-2 RAM placement over full expert duplication"
                    );
                }
                // Check host RAM budget above --ram-reserve-mib + Engram/PLE page-cache floor:
                // if the full experts section doesn't comfortably fit, fall back to exclusive VRAM/RAM + 3-tier SSD offload.
                if !skip && experts_bytes > 0 {
                    let avail = backend_cuda::host_cache::mem_available_bytes();
                    let reserve = args.ram_reserve_mib.saturating_mul(1048576);
                    let engram_floor = if engram_bytes > 0 && !args.stage_engram {
                        ((engram_bytes / 4) as usize)
                            .clamp(16 << 30, 32 << 30)
                            .min(engram_bytes as usize)
                    } else {
                        0
                    };
                    let budget = avail.saturating_sub(reserve.saturating_add(engram_floor));
                    if avail > 0 && budget < experts_bytes {
                        skip = true;
                    }
                }
                if let Some(cuda) = &cuda_backend {
                    let experts_bytes_u64 = experts_bytes as u64;
                    let (free_vram, _total_vram) = cuda.memory_info()?;
                    let est_kv = estimate_model_kv_bytes(&config);
                    let dense_reserve = if config.model.qwen4.is_some() {
                        3u64 << 30
                    } else {
                        9u64 << 30
                    };
                    let vram_for_experts =
                        (free_vram as u64).saturating_sub(est_kv.saturating_add(dense_reserve));
                    let all_experts_fit_vram =
                        experts_bytes_u64 > 0 && vram_for_experts >= experts_bytes_u64;
                    let mostly_fits_vram =
                        experts_bytes_u64 > 0 && vram_for_experts >= (experts_bytes_u64 * 17) / 20;
                    if !skip
                        && !args.pin_experts
                        && std::env::var_os("LK_FORCE_STAGE_EXPERTS").is_none()
                        && mostly_fits_vram
                    {
                        let mem_total = host_mem_total_bytes();
                        if mem_total > 0
                            && mem_total
                                < experts_bytes_u64
                                    .saturating_add(engram_bytes)
                                    .saturating_add(32 << 30)
                        {
                            skip = true;
                            tracing::info!(
                                free_vram_gib = free_vram as f64 / 1073741824.0,
                                mem_total_gib = mem_total as f64 / 1073741824.0,
                                experts_gib = experts_bytes_u64 as f64 / 1073741824.0,
                                engram_gib = engram_bytes as f64 / 1073741824.0,
                                all_fit_vram = all_experts_fit_vram,
                                "most/all experts fit in GPU VRAM and host RAM cannot hold both staged experts and engram; skipping RAM expert staging"
                            );
                        }
                    }
                }
                skip
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = experts_bytes;
                args.no_stage_experts
            }
        };
        let mut staged = false;
        // Stage routed experts into NUMA-striped anonymous RAM in parallel.
        if args.backend == "cuda" && !skip_stage_experts {
            // Drop any stale file page cache from prior runs before allocating
            // and page-locking 78 GiB of anonymous expert RAM.
            pack.advise_experts_dontneed();
            if !args.stage_engram {
                pack.advise_engram_dontneed();
            }
            let t = std::time::Instant::now();
            let bytes = pack.stage_experts_in_ram()?;
            if args.pin_experts {
                if let Some(ram) = pack.experts_ram() {
                    backend.register_host_memory(ram.as_ptr(), ram.len())?;
                }
            } else if args.bg_pin_experts {
                if let Some(ram) = pack.experts_ram() {
                    backend.register_host_memory_async(ram.as_ptr(), ram.len())?;
                }
            }
            tracing::info!(
                gib = bytes as f64 / 1073741824.0,
                secs = t.elapsed().as_secs_f64(),
                pinned = args.pin_experts,
                bg_pinned = args.bg_pin_experts,
                "experts staged in NUMA-striped RAM"
            );
            staged_experts_bytes = bytes as u64;
            staged = true;
        }
        // Decouple `--stage-engram` from expert staging so `--no-stage-experts --stage-engram`
        // still binds `per_layer_token_embd` to staged RAM before `load_weights`.
        if args.backend == "cuda" && args.stage_engram {
            let t = std::time::Instant::now();
            let bytes = pack.stage_engram_in_ram()?;
            staged_engram_bytes = bytes as u64;
            tracing::info!(
                gib = bytes as f64 / 1073741824.0,
                secs = t.elapsed().as_secs_f64(),
                "engram table staged in RAM"
            );
        }
        let dspark_profile_resolved = args.dspark_profile.clone().or_else(|| {
            if config.model.deepseek41.is_some() {
                discover_default_profile("deepseek41-dspark-3x128.prof")
            } else {
                None
            }
        });
        let dspark_rank_override: Option<Vec<(usize, usize)>> =
            if let Some(ref prof_path) = dspark_profile_resolved {
                Some(
                    engine_core::profile::parse_expert_profile(std::path::Path::new(prof_path), 0)?
                        .ranked,
                )
            } else {
                None
            };
        let want_dspark = args.spec != Some(0) && config.model.deepseek41.is_some();
        if args.dspark.is_some() && config.model.deepseek41.is_none() {
            anyhow::bail!("--dspark is only supported for deepseek41 models");
        }
        let ext_dspark = if want_dspark {
            if let Some(ref dspark_path) = args.dspark {
                if !std::path::Path::new(dspark_path).exists() {
                    anyhow::bail!("--dspark file not found: {dspark_path}");
                }
                let gf = gguf::GgufFile::open(dspark_path)?;
                let dcfg = gguf::dspark::read_dspark_config(&gf)?;
                if let Some(d41) = config.model.deepseek41.as_mut() {
                    d41.dspark = Some(dcfg.clone());
                }
                Some((gf, dcfg))
            } else {
                None
            }
        } else {
            None
        };
        let model = engine_core::registry::build_global(&config, "")?;
        let report = pack.load_weights(backend.as_ref())?;
        let want_spec = args
            .spec
            .unwrap_or_else(|| if pack.has_dfly() { 5 } else { 0 });
        if want_spec > 0 && pack.has_dfly() {
            let td = std::time::Instant::now();
            let (dtensors, dbytes) = pack.load_dfly_weights(backend.as_ref())?;
            tracing::info!(
                tensors = dtensors,
                gib = dbytes as f64 / 1073741824.0,
                secs = td.elapsed().as_secs_f64(),
                max_draft = want_spec,
                "DFly2 speculative drafter loaded (Q8_0/Q4_0 projections)"
            );
        }
        if want_dspark {
            let draft_exp = args.draft_experts.unwrap_or(32);
            if let Some((ref gf, ref dcfg)) = ext_dspark {
                let td = std::time::Instant::now();
                let (dtensors, dbytes) = gguf::dspark::load_dspark_weights(
                    gf,
                    dcfg,
                    backend.as_ref(),
                    draft_exp,
                    dspark_rank_override.as_deref(),
                )?;
                tracing::info!(
                    tensors = dtensors,
                    gib = dbytes as f64 / 1073741824.0,
                    secs = td.elapsed().as_secs_f64(),
                    draft_experts = draft_exp,
                    "external DSpark 3-stage speculative drafter loaded"
                );
            } else if pack.has_dspark() {
                let td = std::time::Instant::now();
                let (dtensors, dbytes) = pack.load_dspark_weights(
                    backend.as_ref(),
                    draft_exp,
                    dspark_rank_override.as_deref(),
                )?;
                tracing::info!(
                    tensors = dtensors,
                    gib = dbytes as f64 / 1073741824.0,
                    secs = td.elapsed().as_secs_f64(),
                    draft_experts = draft_exp,
                    "embedded DSpark 3-stage speculative drafter loaded"
                );
            }
        } else if pack.has_dspark() {
            let dlen = pack.dspark_gguf_bytes().map(|b| b.len()).unwrap_or(0);
            tracing::info!(
                gib = dlen as f64 / 1073741824.0,
                "embedded dspark/gguf drafter section skipped (--spec 0)"
            );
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
        let tokenizer = match &args.tokenizer {
            Some(dir) => {
                let mut t = llm_tokenizer::Tokenizer::from_hf_dir(dir)?;
                if t.chat_template.is_none() {
                    if let Ok(meta) = pack.tokenizer_meta() {
                        if let Some(tpl) = meta.chat_template {
                            t.set_chat_template(Some(tpl));
                        }
                    }
                }
                t
            }
            None => {
                let meta = pack.tokenizer_meta()?;
                llm_tokenizer::Tokenizer::from_gguf(&meta, &args.model)?
            }
        };
        (config, model, tokenizer, Some(pack), staged)
    } else {
        let loader = gguf::GgufLoader::new(&args.model);
        let info = loader.inspect()?;
        let mut config = info.config.clone();
        apply_scheduler_overrides(&mut config, &args, eff_host_experts)?;
        if args.dspark.is_some() && config.model.deepseek41.is_none() {
            anyhow::bail!("--dspark is only supported for deepseek41 models");
        }
        let dspark_profile_resolved = args.dspark_profile.clone().or_else(|| {
            if config.model.deepseek41.is_some() {
                discover_default_profile("deepseek41-dspark-3x128.prof")
            } else {
                None
            }
        });
        let dspark_rank_override: Option<Vec<(usize, usize)>> =
            if let Some(ref prof_path) = dspark_profile_resolved {
                Some(
                    engine_core::profile::parse_expert_profile(std::path::Path::new(prof_path), 0)?
                        .ranked,
                )
            } else {
                None
            };
        let ext_dspark = if args.spec != Some(0) && config.model.deepseek41.is_some() {
            if let Some(ref dspark_path) = args.dspark {
                if !std::path::Path::new(dspark_path).exists() {
                    anyhow::bail!("--dspark file not found: {dspark_path}");
                }
                let gf = gguf::GgufFile::open(dspark_path)?;
                let dcfg = gguf::dspark::read_dspark_config(&gf)?;
                if let Some(d41) = config.model.deepseek41.as_mut() {
                    d41.dspark = Some(dcfg.clone());
                }
                Some((gf, dcfg))
            } else {
                None
            }
        } else {
            None
        };
        let model = engine_core::registry::build_global(&config, "")?;
        let n = loader.load(&info, backend.as_ref())?;
        if let Some((ref gf, ref dcfg)) = ext_dspark {
            let draft_exp = args.draft_experts.unwrap_or(32);
            let td = std::time::Instant::now();
            let (dtensors, dbytes) = gguf::dspark::load_dspark_weights(
                gf,
                dcfg,
                backend.as_ref(),
                draft_exp,
                dspark_rank_override.as_deref(),
            )?;
            tracing::info!(
                tensors = dtensors,
                gib = dbytes as f64 / 1073741824.0,
                secs = td.elapsed().as_secs_f64(),
                draft_experts = draft_exp,
                "external DSpark 3-stage speculative drafter loaded"
            );
        }
        tracing::info!(arch = %config.model.architecture, weights = n, "model loaded from {}", args.model);
        // Warm Qwen4 host-resident PLE table (20.7 GiB) into the OS page cache in
        // the background so cold-boot decode does not stall on NVMe major faults.
        if config.model.qwen4.is_some()
            && !args.no_warm_engram
            && ple_mode != basalt::PleIoMode::Direct
        {
            let shards = info.shard_paths.clone();
            let _ = std::thread::Builder::new()
                .name("ple-warm".into())
                .spawn(move || {
                    use std::io::Read as _;
                    let mut buf = vec![0u8; 4 << 20];
                    for p in shards {
                        if let Ok(mut f) = std::fs::File::open(&p) {
                            while let Ok(r) = f.read(&mut buf) {
                                if r == 0 {
                                    break;
                                }
                            }
                        }
                    }
                });
        }
        let tokenizer = match &args.tokenizer {
            Some(dir) => llm_tokenizer::Tokenizer::from_hf_dir(dir)?,
            None => llm_tokenizer::Tokenizer::from_gguf(&info.tokenizer, &args.model)?,
        };
        (config, model, tokenizer, None, false)
    };
    let secs = t0.elapsed().as_secs_f64();
    tracing::info!(secs, "model loaded from {}", args.model);
    if let Some(t) = &args.chat_template {
        tokenizer.set_chat_template(Some(t.clone()));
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
    let spec_k = args.spec.unwrap_or_else(|| {
        if model.supports_dfly2(backend.as_ref()) {
            model.dfly2_max_draft_tokens().min(5)
        } else if model.supports_mtp(backend.as_ref())
            || ((config.model.deepseek41.is_some() || config.model.qwen4.is_some())
                && !args.no_suffix_draft)
        {
            4
        } else {
            0
        }
    });
    if let Some(dspark_path) = &args.dspark {
        if !std::path::Path::new(dspark_path).exists() {
            anyhow::bail!("--dspark file not found: {dspark_path}");
        }
    }
    // Build the engine synchronously BEFORE sizing the expert tier and BEFORE
    // binding HTTP so all main KV, SWA rings, Hy4 FP16 indexer pools, DeepSeek41
    // compressed KV caches, DSpark KV rings, and MTP KV caches are already allocated
    // in VRAM (fail-closed on KV OOM, exact post-KV headroom for the expert tier).
    let mut engine = engines::HighThroughputEngine::new(
        config.clone(),
        Arc::clone(&model),
        Arc::clone(&backend),
    )
    .context("failed to initialize engine (KV cache allocation)")?;
    engine.set_retain_last_logits(false);
    let use_overlap = args.overlap || !args.no_overlap;
    if use_overlap {
        let stream = Arc::new(engines::ForwardStream::new(Arc::clone(&backend)));
        engine = engine.with_stream(stream);
    }
    engine = engine.with_suffix_draft(!args.no_suffix_draft);
    if spec_k > 0 {
        engine = engine.with_spec_k(spec_k);
    }
    engine.scheduler_mut().eos_token_id = eos;

    // Now that all KV caches are resident, fill the remaining GPU VRAM above
    // `vram_reserve_mib` with the resident expert tier (and when full RAM
    // staging did not fit or for GGUF MoE with --host-experts, also populate
    // the exclusive Tier-2 RAM cache with Tier-3 SSD fallback).
    #[cfg(feature = "cuda")]
    if let Some(cuda) = cuda_backend.clone() {
        let expert_profile_resolved = args.expert_profile.clone().or_else(|| {
            if config.model.deepseek41.is_some() {
                discover_default_profile("deepseek41-40x384.prof")
            } else if config.model.hy4.is_some() {
                discover_default_profile("hy4flash-42x512.prof")
            } else {
                None
            }
        });
        let tier_opts = tier_setup::TierSetupOpts {
            host_experts: eff_host_experts,
            no_stage_experts: args.no_stage_experts,
            stage_engram: args.stage_engram,
            ple_direct: eff_ple_mode == basalt::PleIoMode::Direct,
            pin_experts: args.pin_experts,
            bg_pin_experts: args.bg_pin_experts,
            expert_slots: args.expert_slots,
            vram_reserve_mib: args.vram_reserve_mib,
            ram_reserve_mib: args.ram_reserve_mib,
            expert_profile: expert_profile_resolved.as_deref(),
            experts_staged: _experts_staged,
        };
        tier_setup::init_cuda_expert_tiers(
            &cuda,
            &mut engine,
            &config,
            basalt_pack.as_ref(),
            &tier_opts,
        )?;
    }

    let vision = load_vision_encoder(&args, basalt_pack.as_ref())?;
    if vision.is_none() {
        vision_disk_bytes = 0;
    }

    let total_routed_experts = basalt_pack
        .as_ref()
        .map(|p| p.total_routed_experts())
        .unwrap_or_else(|| {
            model
                .as_moe()
                .map(|m| {
                    config
                        .model
                        .num_layers
                        .saturating_sub(m.first_moe_layer())
                        .saturating_mul(m.num_experts())
                })
                .unwrap_or(0)
        });
    let experts_all_vram = args.backend == "cuda"
        && total_routed_experts > 0
        && (!eff_host_experts || engine.all_experts_gpu_resident());
    let startup_facts = telemetry::MemStartupFacts {
        staged_experts_bytes,
        staged_engram_bytes,
        engram_disk_bytes,
        vision_disk_bytes,
        total_routed_experts,
        experts_all_vram,
    };

    if let Some(pack) = basalt_pack.as_ref() {
        if args.backend == "cuda"
            && !args.stage_engram
            && !args.no_warm_engram
            && eff_ple_mode != basalt::PleIoMode::Direct
        {
            pack.spawn_engram_warmer();
        }
    }
    drop(basalt_pack);

    let telemetry = Arc::new(telemetry::ServerTelemetry::new(
        args.model.clone(),
        engine.config().scheduler.clone(),
        engine.config().kv_cache_dtype.clone(),
        engine.spec_k(),
        args.max_seqs,
    ));
    let mem_reporter = Arc::new(telemetry::MemReporter::new(
        args.model.clone(),
        startup_facts,
        cpu_backend,
        #[cfg(feature = "cuda")]
        cuda_backend,
    ));

    let handle = engine_thread::EngineHandle::spawn(
        engine,
        Arc::clone(&tokenizer),
        args.record_expert_profile.clone(),
        Arc::clone(&telemetry),
    )?;
    let _sampler = telemetry.spawn_sampler(handle.alive_flag());
    let state = Arc::new(http::AppState {
        engine: handle,
        tokenizer,
        model_id: args.model.clone(),
        next_id: std::sync::atomic::AtomicU64::new(1),
        vision,
        allow_remote_image_urls: args.allow_remote_image_urls,
        vision_sem: Arc::new(tokio::sync::Semaphore::new(4)),
        telemetry,
        mem_reporter,
    });
    http::serve(state, &args.host, args.port)
}

fn discover_default_profile(filename: &str) -> Option<String> {
    let candidates = [
        format!("refs/basalt/data/profiles/{filename}"),
        format!("../basalt/data/profiles/{filename}"),
    ];
    for c in candidates {
        if std::path::Path::new(&c).is_file() {
            tracing::info!(profile = %c, "auto-discovered default routing profile");
            return Some(c);
        }
    }
    None
}

fn load_vision_encoder(
    args: &Args,
    basalt_pack: Option<&basalt::Pack>,
) -> anyhow::Result<Option<Arc<basalt::Hy4VisionEncoder>>> {
    if let Some(path) = &args.mmproj {
        let tok_cfg = basalt_pack
            .map(|p| p.vision_token_config())
            .unwrap_or_default();
        let tv = std::time::Instant::now();
        let enc = basalt::Hy4VisionEncoder::open_mmproj_file(path, tok_cfg)
            .with_context(|| format!("failed to load vision mmproj from {path}"))?;
        tracing::info!(
            path = %path,
            secs = tv.elapsed().as_secs_f64(),
            "vision encoder loaded (CPU AVX2, 0 B VRAM)"
        );
        return Ok(Some(Arc::new(enc)));
    }
    if let Some(pack) = basalt_pack {
        if pack.has_vision() {
            let tv = std::time::Instant::now();
            match pack.load_vision_encoder() {
                Ok(Some(enc)) => {
                    tracing::info!(
                        secs = tv.elapsed().as_secs_f64(),
                        "embedded vision/mmproj encoder loaded (CPU AVX2, 0 B VRAM)"
                    );
                    return Ok(Some(Arc::new(enc)));
                }
                Ok(None) => {}
                Err(engine_core::EngineError::UnsupportedArchitecture(msg)) => {
                    tracing::info!(
                        reason = %msg,
                        "skipping unsupported embedded vision/mmproj encoder (text-only serving)"
                    );
                }
                Err(e) => return Err(e.into()),
            }
        }
    }
    Ok(None)
}
