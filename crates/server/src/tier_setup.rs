//! CUDA 3-tier MoE expert placement setup (`VRAM Tier 1 -> RAM Tier 2 -> SSD Tier 3`)
//! for both `.basalt` packs and GGUF MoE checkpoints.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use backend_cuda::host_cache::{self, ExpertBackingSource, FileRangeHint, HostExpertCache};
use backend_cuda::CudaBackend;
use engine_core::EngineConfig;
use engines::HighThroughputEngine;

pub(crate) struct TierSetupOpts<'a> {
    pub(crate) host_experts: bool,
    pub(crate) no_stage_experts: bool,
    pub(crate) stage_engram: bool,
    pub(crate) ple_direct: bool,
    pub(crate) pin_experts: bool,
    pub(crate) bg_pin_experts: bool,
    pub(crate) expert_slots: Option<usize>,
    pub(crate) vram_reserve_mib: usize,
    pub(crate) ram_reserve_mib: usize,
    pub(crate) expert_profile: Option<&'a str>,
    pub(crate) experts_staged: bool,
}

/// Fill remaining GPU VRAM above `vram_reserve_mib` with the resident expert tier
/// and (when full RAM staging was skipped or for GGUF `--host-experts`) initialize
/// the exclusive Tier-2 RAM cache with Tier-3 SSD fallback.
pub(crate) fn init_cuda_expert_tiers(
    cuda: &Arc<CudaBackend>,
    engine: &mut HighThroughputEngine,
    config: &EngineConfig,
    basalt_pack: Option<&basalt::Pack>,
    opts: &TierSetupOpts<'_>,
) -> anyhow::Result<()> {
    if let Some(pack) = basalt_pack {
        init_basalt_expert_tiers(cuda, engine, config, pack, opts)
    } else if opts.host_experts {
        init_gguf_expert_tiers(cuda, engine, opts)
    } else {
        Ok(())
    }
}

fn init_basalt_expert_tiers(
    cuda: &Arc<CudaBackend>,
    engine: &mut HighThroughputEngine,
    config: &EngineConfig,
    pack: &basalt::Pack,
    opts: &TierSetupOpts<'_>,
) -> anyhow::Result<()> {
    let model_cfg = &engine.config().model;
    let num_layers = model_cfg.num_layers;
    let num_experts = model_cfg.num_experts;
    let first_moe = engine
        .model()
        .as_moe()
        .map(|m| m.first_moe_layer())
        .unwrap_or(0);
    let slot_bytes = pack
        .max_expert_blob_bytes()
        .max(cuda.expert_slot_bytes(first_moe));
    if slot_bytes == 0 {
        return Ok(());
    }

    let min_reserve_mib = if config.model.deepseek41.is_some() {
        4224usize
    } else if config.model.hy4.is_some() {
        if config.scheduler.max_prefill_tokens > 4096 {
            1664usize
        } else if config.scheduler.max_prefill_tokens >= 2048 {
            1536usize
        } else {
            960usize
        }
    } else {
        960usize
    };
    let reserve_bytes = opts.vram_reserve_mib.max(min_reserve_mib) * 1048576;
    let (free, total) = cuda.memory_info()?;
    tracing::info!(
        free_gib = free as f64 / 1073741824.0,
        total_gib = total as f64 / 1073741824.0,
        reserve_gib = reserve_bytes as f64 / 1073741824.0,
        kv = %config.kv_cache_dtype,
        swa_ring = engine.has_swa_ring(),
        slot_bytes,
        first_moe_layer = first_moe,
        "gpu memory after KV allocation, before expert tier"
    );
    if free < reserve_bytes {
        tracing::warn!(
            free_mib = free / 1048576,
            reserve_mib = reserve_bytes / 1048576,
            "free VRAM after KV allocation is below vram-reserve-mib; expert tier will have 0 local slots"
        );
    }

    let total_routed_experts = pack.total_routed_experts();
    let min_blob = pack.min_expert_blob_bytes();
    let use_packed_vram = min_blob > 0 && min_blob < slot_bytes && opts.expert_slots.is_none();

    let mut ordered_candidates: Vec<(usize, usize)> = Vec::new();
    let mut warmed = 0usize;
    let slots = if use_packed_vram {
        if let Some(prof) = opts.expert_profile {
            let parsed = engine_core::profile::parse_expert_profile(Path::new(prof), first_moe)?;
            ordered_candidates = parsed.ranked;
        } else {
            ordered_candidates = interleaved_expert_order(first_moe, num_layers, num_experts);
        }
        append_missing_experts(&mut ordered_candidates, first_moe, num_layers, num_experts);
        let n = cuda.init_and_warm_expert_tier_packed(
            slot_bytes,
            reserve_bytes,
            &ordered_candidates,
            &|l, e| {
                let b = cuda.weight_blob(&format!("blk.{l}.experts.{e}.blob"))?;
                Ok((b.as_ptr(), b.len()))
            },
        )?;
        warmed = n;
        tracing::info!(
            slots = n,
            min_blob,
            max_blob = slot_bytes,
            "expert tier tightly packed (256B aligned) and warmed on GPU0/GPU1"
        );
        n
    } else {
        let slots = cuda.init_expert_tier(slot_bytes, opts.expert_slots, reserve_bytes)?;
        tracing::info!(
            slots,
            gib = (slots * slot_bytes) as f64 / 1073741824.0,
            "expert tier on the GPU"
        );
        if slots > 0 {
            if let Some(prof) = opts.expert_profile {
                let parsed =
                    engine_core::profile::parse_expert_profile(Path::new(prof), first_moe)?;
                ordered_candidates = parsed.ranked;
                warmed = cuda.warm_expert_tier_pairs(&ordered_candidates, &|l, e| {
                    let b = cuda.weight_blob(&format!("blk.{l}.experts.{e}.blob"))?;
                    Ok((b.as_ptr(), b.len()))
                })?;
                tracing::info!(warmed, "expert tier warmed from the routing profile");
            } else if !opts.experts_staged {
                ordered_candidates = interleaved_expert_order(first_moe, num_layers, num_experts);
                warmed = cuda.warm_expert_tier_pairs(&ordered_candidates, &|l, e| {
                    let b = cuda.weight_blob(&format!("blk.{l}.experts.{e}.blob"))?;
                    Ok((b.as_ptr(), b.len()))
                })?;
                tracing::info!(warmed, "expert tier pre-warmed for exclusive RAM placement");
            }
            if total_routed_experts > 0
                && slots >= total_routed_experts
                && warmed < total_routed_experts
            {
                let pairs = pack.routed_expert_pairs();
                let extra = cuda.warm_expert_tier_pairs(&pairs, &|l, e| {
                    let b = cuda.weight_blob(&format!("blk.{l}.experts.{e}.blob"))?;
                    Ok((b.as_ptr(), b.len()))
                })?;
                warmed += extra;
                tracing::info!(
                    warmed,
                    extra,
                    "expert tier auto-warmed to 100% GPU residency"
                );
            }
        }
        slots
    };
    let _ = slots;

    if total_routed_experts > 0 && warmed >= total_routed_experts {
        models::dfly2::set_gpu_resident_cost_hint(true);
        engine.set_all_experts_gpu_resident(true);
        tracing::info!(
            warmed,
            "all routed experts resident in GPU VRAM; full-VRAM speculative draft policy active"
        );
        if !opts.experts_staged {
            let freed = pack.release_experts_page_cache();
            if freed > 0 {
                tracing::info!(
                    gib = freed as f64 / 1073741824.0,
                    "released mmap experts page cache after full GPU warm"
                );
            }
        }
    }

    if !opts.experts_staged && !opts.no_stage_experts && num_experts > 0 {
        init_basalt_ram_cache(
            cuda,
            pack,
            opts,
            first_moe,
            num_layers,
            num_experts,
            slot_bytes,
            ordered_candidates,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn init_basalt_ram_cache(
    cuda: &Arc<CudaBackend>,
    pack: &basalt::Pack,
    opts: &TierSetupOpts<'_>,
    first_moe: usize,
    num_layers: usize,
    num_experts: usize,
    slot_bytes: usize,
    mut ordered_candidates: Vec<(usize, usize)>,
) -> anyhow::Result<()> {
    // Drop any stale file page cache (experts + prior-run engram) before
    // allocating the exclusive Tier-2 anonymous arena across NUMA sockets.
    pack.advise_experts_dontneed();
    if opts.ple_direct {
        pack.advise_engram_dontneed();
    }
    if !opts.stage_engram {
        pack.advise_engram_dontneed();
    }
    if ordered_candidates.is_empty() {
        ordered_candidates =
            load_ordered_candidates(opts.expert_profile, first_moe, num_layers, num_experts)?;
    } else {
        append_missing_experts(&mut ordered_candidates, first_moe, num_layers, num_experts);
    }

    let vram_homes = cuda.resident_experts();
    let total_experts = num_layers.saturating_sub(first_moe) * num_experts;
    let non_vram = total_experts.saturating_sub(vram_homes.len());
    let engram_bytes = pack.engram_or_ple_bytes();
    let engram_reserve = if engram_bytes > 0 && !opts.stage_engram {
        if opts.ple_direct {
            (512usize << 20).min(engram_bytes as usize)
        } else {
            ((engram_bytes / 6) as usize)
                .clamp(8 << 30, 24 << 30)
                .min(engram_bytes as usize)
        }
    } else {
        0
    };
    let total_reserve = opts
        .ram_reserve_mib
        .saturating_mul(1048576)
        .saturating_add(engram_reserve);
    let ram_budget = host_cache::mem_available_bytes().saturating_sub(total_reserve);

    // Estimate tight byte total for ALL experts. When 100% of experts fit inside
    // `ram_budget`, keep all of them in the immutable dual-NUMA `StaticWarmArena`
    // so dynamic Tier-1 VRAM promotion can evict initial VRAM homes with ZERO
    // cold SSD reads forever. Otherwise use exclusive placement + dynamic LRU spill.
    let mut all_tight_bytes = 0usize;
    let backing_file = std::fs::File::open(pack.file.path()).ok().map(Arc::new);
    let mut sources_to_reg = Vec::with_capacity(total_experts);
    for l in first_moe..num_layers {
        for e in 0..num_experts {
            if let Ok(b) = cuda.weight_blob(&format!("blk.{l}.experts.{e}.blob")) {
                all_tight_bytes += b.len().div_ceil(4096) * 4096;
                let hint = backing_file.as_ref().and_then(|f| {
                    pack.expert_file_range(l, e)
                        .map(|(offset, len)| FileRangeHint {
                            file: Arc::clone(f),
                            offset,
                            len,
                        })
                });
                sources_to_reg.push((
                    l,
                    e,
                    ExpertBackingSource::Contiguous {
                        data: b,
                        file_hint: hint,
                    },
                ));
            }
        }
    }

    let auto_pin = opts.ple_direct
        && std::env::var_os("LK_NO_AUTO_PIN").is_none()
        && all_tight_bytes > 0
        && all_tight_bytes.saturating_add(20 << 30) <= ram_budget;
    let want_pin_layout = opts.pin_experts || opts.bg_pin_experts || auto_pin;
    let pin_headroom = if opts.pin_experts || opts.bg_pin_experts {
        48 << 30
    } else if auto_pin {
        20 << 30
    } else {
        16 << 30
    };
    let all_experts_fit_tight = all_tight_bytes.saturating_add(pin_headroom) <= ram_budget;
    let empty_skip = HashSet::new();
    let (dyn_slots, tight_budget, skip_set) = if all_experts_fit_tight {
        (0usize, ram_budget, &empty_skip)
    } else {
        let max_dyn_half = (ram_budget / 2) / slot_bytes.max(1);
        let want_dyn = (ram_budget / 10 / slot_bytes.max(1))
            .clamp(32, 128)
            .min(max_dyn_half);
        let dyn_bytes = want_dyn.saturating_mul(slot_bytes);
        (want_dyn, ram_budget.saturating_sub(dyn_bytes), &vram_homes)
    };

    let cache = Arc::new(HostExpertCache::new(slot_bytes, dyn_slots)?);
    for (l, e, src) in sources_to_reg {
        cache.register(l, e, src);
    }
    let t_ram = std::time::Instant::now();
    tracing::info!(
        candidates = ordered_candidates.len(),
        skip_vram = skip_set.len(),
        tight_budget_gib = tight_budget as f64 / 1073741824.0,
        "starting StaticWarmArena sequential pread warm"
    );
    let (warmed_ram, arena_bytes) = cache.warm_exclusive_tight_opts(
        &ordered_candidates,
        skip_set,
        tight_budget,
        want_pin_layout,
    )?;
    let warm_secs = t_ram.elapsed().as_secs_f64();
    tracing::info!(
        ram_warmed = warmed_ram,
        ram_gib = arena_bytes as f64 / 1073741824.0,
        secs = warm_secs,
        gb_s = (arena_bytes as f64 / 1e9) / warm_secs.max(1e-6),
        "StaticWarmArena sequential pread warm completed"
    );
    pack.advise_experts_dontneed();
    if opts.ple_direct {
        pack.advise_engram_dontneed();
    }
    if arena_bytes >= (1 << 30) && want_pin_layout && std::env::var_os("LK_NO_PIN_ARENA").is_none()
    {
        if let Some((ptr, len, chunk_used)) = cache.static_arena_pin_plan() {
            if opts.bg_pin_experts && !opts.pin_experts {
                if let Err(e) =
                    cuda.register_host_memory_async_with_plan(ptr, len, Some(chunk_used))
                {
                    tracing::warn!(error = %e, "background pinning of StaticWarmArena skipped");
                } else {
                    tracing::info!(
                        gib = len as f64 / 1073741824.0,
                        "background progressive cudaHostRegister started for StaticWarmArena"
                    );
                }
            } else {
                let planned_bytes: usize = chunk_used.iter().sum();
                let t_pin = std::time::Instant::now();
                match cuda.register_host_memory_sync(ptr, len, Some(&chunk_used)) {
                    Ok(()) => {
                        let pinned_bytes = cuda.pinned_host_bytes();
                        tracing::info!(
                            pinned_gib = pinned_bytes as f64 / 1073741824.0,
                            planned_gib = planned_bytes as f64 / 1073741824.0,
                            virtual_gib = len as f64 / 1073741824.0,
                            secs = t_pin.elapsed().as_secs_f64(),
                            auto_pin,
                            "synchronous cudaHostRegisterPortable completed for StaticWarmArena"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "synchronous pinning of StaticWarmArena failed");
                    }
                }
            }
        }
    }
    cuda.init_host_expert_cache(cache);
    let ssd_cold = if all_experts_fit_tight {
        total_experts.saturating_sub(warmed_ram)
    } else {
        non_vram.saturating_sub(warmed_ram)
    };
    tracing::info!(
        vram_homes = vram_homes.len(),
        dyn_ram_slots = dyn_slots,
        ram_warmed = warmed_ram,
        ram_gib = arena_bytes as f64 / 1073741824.0,
        ssd_cold_experts = ssd_cold,
        secs = t_ram.elapsed().as_secs_f64(),
        "exclusive VRAM/RAM + 3-tier SSD expert cache ready"
    );
    Ok(())
}

fn init_gguf_expert_tiers(
    cuda: &Arc<CudaBackend>,
    engine: &HighThroughputEngine,
    opts: &TierSetupOpts<'_>,
) -> anyhow::Result<()> {
    let Some(moe) = engine.model().as_moe() else {
        return Ok(());
    };
    let num_layers = engine.config().model.num_layers;
    let first_moe = moe.first_moe_layer();
    let num_experts = moe.num_experts();
    let slot_bytes = cuda.max_expert_slot_bytes(first_moe, num_layers, num_experts);
    if slot_bytes == 0 || num_experts == 0 {
        return Ok(());
    }

    let reserve_bytes = opts.vram_reserve_mib * 1048576;
    let (free, total) = cuda.memory_info()?;
    tracing::info!(
        free_gib = free as f64 / 1073741824.0,
        total_gib = total as f64 / 1073741824.0,
        slot_bytes,
        first_moe_layer = first_moe,
        "gpu memory before GGUF MoE expert tier"
    );
    if free < reserve_bytes {
        tracing::warn!(
            free_mib = free / 1048576,
            vram_reserve_mib = opts.vram_reserve_mib,
            "free GPU memory after KV cache is below --vram-reserve-mib; local expert tier will use 0 slots and runtime activations may OOM"
        );
    }

    let slots = cuda.init_expert_tier(slot_bytes, opts.expert_slots, reserve_bytes)?;
    tracing::info!(
        slots,
        slot_bytes,
        gib = (slots * slot_bytes) as f64 / 1073741824.0,
        "GGUF MoE expert tier on the GPU"
    );

    let ordered_candidates =
        load_ordered_candidates(opts.expert_profile, first_moe, num_layers, num_experts)?;
    let warmed_vram = if slots > 0 {
        let scratch = std::cell::RefCell::new(Vec::<u8>::with_capacity(slot_bytes));
        cuda.warm_expert_tier_pairs(&ordered_candidates, &|l, e| {
            let (g, u, d) = cuda.host_expert_tri_bytes(&format!("blk.{l}.experts.{e}"))?;
            let mut buf = scratch.borrow_mut();
            buf.clear();
            buf.extend_from_slice(&g);
            buf.extend_from_slice(&u);
            buf.extend_from_slice(&d);
            Ok((buf.as_ptr(), buf.len()))
        })?
    } else {
        0
    };

    let vram_homes = cuda.resident_experts();
    let total_experts = num_layers.saturating_sub(first_moe) * num_experts;
    let non_vram = total_experts.saturating_sub(vram_homes.len());
    let ram_slots = if opts.no_stage_experts {
        0
    } else {
        let ram_budget = host_cache::mem_available_bytes()
            .saturating_sub(opts.ram_reserve_mib.saturating_mul(1048576));
        HostExpertCache::plan_capacity(non_vram, slot_bytes, ram_budget)
    };
    let cache = Arc::new(HostExpertCache::new(slot_bytes, ram_slots)?);
    for l in first_moe..num_layers {
        for e in 0..num_experts {
            if let Ok((gate, up, down)) =
                cuda.host_expert_tri_bytes(&format!("blk.{l}.experts.{e}"))
            {
                cache.register(
                    l,
                    e,
                    ExpertBackingSource::ThreeTensors {
                        gate,
                        up,
                        down,
                        file_hints: Vec::new(),
                    },
                );
            }
        }
    }
    let warmed_ram = cache.warm_exclusive(&ordered_candidates, &vram_homes)?;
    cuda.init_host_expert_cache(cache);
    tracing::info!(
        warmed_vram,
        ram_slots,
        warmed_ram,
        ssd_cold_experts = non_vram.saturating_sub(warmed_ram),
        "GGUF MoE 3-tier expert cache ready"
    );
    Ok(())
}

fn load_ordered_candidates(
    expert_profile: Option<&str>,
    first_moe: usize,
    num_layers: usize,
    num_experts: usize,
) -> anyhow::Result<Vec<(usize, usize)>> {
    let mut order = if let Some(prof) = expert_profile {
        engine_core::profile::parse_expert_profile(Path::new(prof), first_moe)?.ranked
    } else {
        interleaved_expert_order(first_moe, num_layers, num_experts)
    };
    append_missing_experts(&mut order, first_moe, num_layers, num_experts);
    Ok(order)
}

fn interleaved_expert_order(
    first_moe: usize,
    num_layers: usize,
    num_experts: usize,
) -> Vec<(usize, usize)> {
    let n_layers = num_layers.saturating_sub(first_moe);
    let mut out = Vec::with_capacity(n_layers * num_experts);
    for e in 0..num_experts {
        for l in first_moe..num_layers {
            out.push((l, e));
        }
    }
    out
}

fn append_missing_experts(
    order: &mut Vec<(usize, usize)>,
    first_moe: usize,
    num_layers: usize,
    num_experts: usize,
) {
    let mut seen: HashSet<(usize, usize)> = order.iter().copied().collect();
    for e in 0..num_experts {
        for l in first_moe..num_layers {
            if seen.insert((l, e)) {
                order.push((l, e));
            }
        }
    }
}
