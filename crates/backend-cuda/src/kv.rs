//! KV cache layouts (FP32 / F16 / MlaInt8 / StdInt8), SWA ring snapshots, and sparse index pools.

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use crate::ffi;
use crate::memory::{bump_pool_drain_epoch, check, DeviceBuffer};
use engine_core::Result;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum KvStorage {
    /// Full FP32 rows (`row_len * 4` bytes).
    F32,
    /// FP16 rows (`row_len * 2` bytes).
    F16,
    /// Grouped-64 symmetric INT8 MLA rows: `[kv_lora i8 | (kv_lora/64) f32 | rope f16]`.
    MlaInt8 { kv_lora: usize, rope: usize },
    /// Block-128 power-of-two scaled FP8 E4M3 MLA rows:
    /// `[kv_lora e4m3 | (kv_lora/128) f32 scales | rope f16]` (656 B for 512+64),
    /// or unscaled `[kv_lora e4m3 | rope f16]` when `kv_lora` is not a multiple of 128.
    MlaFp8 { kv_lora: usize, rope: usize },
    /// Grouped-64 symmetric INT8 standard K/V rows: `[row_len i8 | (row_len/64) f32]`, 16B aligned.
    StdInt8,
    /// Native FP8 E4M3 standard K/V rows: `[row_len e4m3]`, 16B aligned.
    StdFp8,
    /// DeepSeek-V4.1 MXFP8 window rows: `(row_len / 32) * (1 E8M0 + 32 E4M3)` bytes, 16B aligned.
    Dsv41Mxfp8,
    /// DeepSeek-V4.1 compressed KV + indexer key rows: NVFP4 (`d_h`) + MXFP4 (`d_idx`), 16B aligned.
    Dsv41CompFp4 { d_h: usize, d_idx: usize },
}

impl KvStorage {
    pub(crate) fn row_bytes(self, row_len: usize) -> usize {
        match self {
            KvStorage::F32 => row_len * 4,
            KvStorage::F16 => row_len * 2,
            KvStorage::MlaInt8 { kv_lora, rope } => kv_lora + (kv_lora / 64) * 4 + rope * 2,
            KvStorage::MlaFp8 { kv_lora, rope } => {
                let n_groups = if kv_lora.is_multiple_of(128) {
                    kv_lora / 128
                } else {
                    0
                };
                kv_lora + n_groups * 4 + rope * 2
            }
            KvStorage::StdInt8 => (row_len + (row_len / 64) * 2).div_ceil(16) * 16,
            KvStorage::StdFp8 => row_len.div_ceil(16) * 16,
            KvStorage::Dsv41Mxfp8 => ((row_len / 32) * 33).div_ceil(16) * 16,
            KvStorage::Dsv41CompFp4 { d_h, d_idx } => {
                (d_h / 16).div_ceil(16) * 16
                    + (d_h / 2).div_ceil(16) * 16
                    + (d_idx / 32).div_ceil(16) * 16
                    + (d_idx / 2).div_ceil(16) * 16
            }
        }
    }

    pub(crate) fn row_floats(self, row_len: usize) -> usize {
        self.row_bytes(row_len).div_ceil(4)
    }

    pub(crate) fn mla_mode_id(self) -> i32 {
        match self {
            KvStorage::F32 => 0,
            KvStorage::F16 => 1,
            KvStorage::MlaInt8 { .. } => 2,
            KvStorage::MlaFp8 { .. } => 3,
            KvStorage::StdInt8
            | KvStorage::StdFp8
            | KvStorage::Dsv41Mxfp8
            | KvStorage::Dsv41CompFp4 { .. } => 0,
        }
    }
}

/// Per-sequence sliding-window ring pool for SWA layers (e.g. Hy4-flash's 30
/// SWA-512 layers). Grows lazily by sequence count so single-stream uses only
/// 1 sequence's ring (~1.6 MiB/layer) instead of a full 262k-token page pool.
pub(crate) struct SwaRingState {
    pub(crate) window: usize,
    pub(crate) ring_cap: usize,
    pub(crate) row_floats: usize,
    pub(crate) cap_seqs: usize,
    pub(crate) seq_to_slot: HashMap<u64, usize>,
    pub(crate) free_slots: Vec<usize>,
    pub(crate) buf: DeviceBuffer,
}

impl SwaRingState {
    pub(crate) fn new(window: usize, ring_cap: usize, row_floats: usize) -> Result<Self> {
        let cap_seqs = 1usize;
        let total = cap_seqs * ring_cap * row_floats;
        let buf = DeviceBuffer::zeroed(total)?;
        Ok(Self {
            window,
            ring_cap,
            row_floats,
            cap_seqs,
            seq_to_slot: HashMap::new(),
            free_slots: vec![0],
            buf,
        })
    }

    pub(crate) fn slot_for(&mut self, seq_id: u64) -> Result<usize> {
        if let Some(&idx) = self.seq_to_slot.get(&seq_id) {
            return Ok(idx);
        }
        if let Some(idx) = self.free_slots.pop() {
            self.seq_to_slot.insert(seq_id, idx);
            return Ok(idx);
        }
        // Grow pool by doubling capacity and copying live sequence rings on-stream.
        let old_cap = self.cap_seqs;
        let new_cap = (old_cap * 2).max(2);
        let old_floats = old_cap * self.ring_cap * self.row_floats;
        let new_floats = new_cap * self.ring_cap * self.row_floats;
        let new_buf = DeviceBuffer::zeroed(new_floats)?;
        check(
            unsafe { ffi::lk_copy_f32(self.buf.as_ptr(), new_buf.as_mut_ptr(), old_floats) },
            "swa ring grow copy",
        )?;
        self.buf = new_buf;
        self.cap_seqs = new_cap;
        bump_pool_drain_epoch();
        for s in (old_cap + 1..new_cap).rev() {
            self.free_slots.push(s);
        }
        self.seq_to_slot.insert(seq_id, old_cap);
        Ok(old_cap)
    }

    pub(crate) fn release(&mut self, seq_id: u64) {
        if let Some(idx) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(idx);
        }
    }
}

/// Per-stage DSpark FP16 sliding-window KV ring + per-slot `i32` position tags.
pub(crate) struct DsparkRingCuda {
    pub(crate) window: usize,
    pub(crate) ring_cap: usize,
    pub(crate) head_dim: usize,
    pub(crate) cap_seqs: usize,
    /// FP16 `[cap_seqs, ring_cap, head_dim]`
    pub(crate) buf: DeviceBuffer,
    /// `i32` `[cap_seqs, ring_cap]` (initialized to `-1` via `0xFF` bytes)
    pub(crate) slot_pos: DeviceBuffer,
    pub(crate) seq_to_slot: HashMap<u64, usize>,
    pub(crate) free_slots: Vec<usize>,
}

impl DsparkRingCuda {
    pub(crate) fn new(max_seqs: usize, window: usize, head_dim: usize) -> Result<Self> {
        let cap_seqs = max_seqs.max(8);
        let ring_cap = (window + 64).next_power_of_two();
        let buf_bytes = cap_seqs * ring_cap * head_dim * 2;
        let pos_bytes = cap_seqs * ring_cap * 4;
        let buf = DeviceBuffer::alloc_exact_bytes(buf_bytes.max(4))?;
        let slot_pos = DeviceBuffer::alloc_exact_bytes(pos_bytes.max(4))?;
        check(
            unsafe { ffi::lk_cuda_memset(buf.as_mut_ptr() as *mut c_void, 0, buf_bytes.max(4)) },
            "dspark ring zero buf",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_memset(slot_pos.as_mut_ptr() as *mut c_void, 0xFF, pos_bytes.max(4))
            },
            "dspark ring init pos -1",
        )?;
        Ok(Self {
            window,
            ring_cap,
            head_dim,
            cap_seqs,
            buf,
            slot_pos,
            seq_to_slot: HashMap::new(),
            free_slots: (0..cap_seqs).rev().collect(),
        })
    }

    pub(crate) fn clear_slot_pos(&self, slot: usize) -> Result<()> {
        let off_bytes = slot * self.ring_cap * 4;
        let len_bytes = self.ring_cap * 4;
        check(
            unsafe {
                ffi::lk_cuda_memset_async(
                    (self.slot_pos.as_mut_ptr() as *mut u8).add(off_bytes) as *mut c_void,
                    0xFF,
                    len_bytes,
                )
            },
            "dspark ring clear slot_pos",
        )
    }

    pub(crate) fn slot_for(&mut self, seq_id: u64) -> Result<usize> {
        if let Some(&idx) = self.seq_to_slot.get(&seq_id) {
            return Ok(idx);
        }
        if let Some(idx) = self.free_slots.pop() {
            self.clear_slot_pos(idx)?;
            self.seq_to_slot.insert(seq_id, idx);
            return Ok(idx);
        }
        let old_cap = self.cap_seqs;
        let new_cap = (old_cap * 2).max(2);
        let old_buf_bytes = old_cap * self.ring_cap * self.head_dim * 2;
        let new_buf_bytes = new_cap * self.ring_cap * self.head_dim * 2;
        let old_pos_bytes = old_cap * self.ring_cap * 4;
        let new_pos_bytes = new_cap * self.ring_cap * 4;

        let new_buf = DeviceBuffer::alloc_exact_bytes(new_buf_bytes)?;
        let new_pos = DeviceBuffer::alloc_exact_bytes(new_pos_bytes)?;
        check(
            unsafe {
                ffi::lk_cuda_memset_async(new_pos.as_mut_ptr() as *mut c_void, 0xFF, new_pos_bytes)
            },
            "dspark ring grow pos init",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2d_stream(
                    new_buf.as_mut_ptr() as *mut c_void,
                    self.buf.as_ptr() as *const c_void,
                    old_buf_bytes,
                )
            },
            "dspark ring grow buf copy",
        )?;
        check(
            unsafe {
                ffi::lk_cuda_memcpy_d2d_stream(
                    new_pos.as_mut_ptr() as *mut c_void,
                    self.slot_pos.as_ptr() as *const c_void,
                    old_pos_bytes,
                )
            },
            "dspark ring grow pos copy",
        )?;
        self.buf = new_buf;
        self.slot_pos = new_pos;
        self.cap_seqs = new_cap;
        bump_pool_drain_epoch();
        for s in (old_cap + 1..new_cap).rev() {
            self.free_slots.push(s);
        }
        self.seq_to_slot.insert(seq_id, old_cap);
        Ok(old_cap)
    }

    pub(crate) fn release(&mut self, seq_id: u64) {
        if let Some(idx) = self.seq_to_slot.remove(&seq_id) {
            let _ = self.clear_slot_pos(idx);
            self.free_slots.push(idx);
        }
    }
}

/// Per-stage DSpark snapshot entry: `(stage_prefix, saved_rows, head_dim, fp16_buf, pos_buf)`.
pub(crate) type DsparkSnapshotLayer = (String, usize, usize, DeviceBuffer, DeviceBuffer);

/// Tail-window snapshot of all SWA ring layers (and optional DSpark KV rings)
/// for one cached prompt prefix.
pub(crate) struct SwaSnapshot {
    pub(crate) prefix_key: u128,
    pub(crate) prefix_tokens: usize,
    /// Per SWA layer: `(layer_prefix, saved_rows, row_bytes, DeviceBuffer)` storing
    /// the tail `[prefix_tokens - saved_rows .. prefix_tokens)` rows in logical order.
    pub(crate) layers: Vec<(String, usize, usize, DeviceBuffer)>,
    /// Per DSpark stage ring snapshots.
    pub(crate) dspark_layers: Vec<DsparkSnapshotLayer>,
}

/// Per-sequence 16-row FP32 staging ring for DeepSeek-V4.1 `ratio == 2` pending even tokens.
pub(crate) struct Dsv41PendingLayer {
    pub(crate) num_blocks: usize,
    pub(crate) stage: Arc<Mutex<IdxStageState>>,
}

/// Per-sequence 16-row mod-16 FP32 staging pool for Hy4 incremental indexer
/// partial 4-token groups (16 KB per active sequence per sparse layer).
pub(crate) struct IdxStageState {
    pub(crate) row_floats: usize, // 2 * idx_dim
    pub(crate) cap_seqs: usize,
    pub(crate) seq_to_slot: HashMap<u64, usize>,
    pub(crate) free_slots: Vec<usize>,
    pub(crate) buf: DeviceBuffer,
}

pub(crate) const IDX_STAGE_ROWS: usize = 16;

impl IdxStageState {
    pub(crate) fn new(row_floats: usize) -> Result<Self> {
        let cap_seqs = 1usize;
        let buf = DeviceBuffer::zeroed(cap_seqs * IDX_STAGE_ROWS * row_floats)?;
        Ok(Self {
            row_floats,
            cap_seqs,
            seq_to_slot: HashMap::new(),
            free_slots: vec![0],
            buf,
        })
    }

    pub(crate) fn slot_for(&mut self, seq_id: u64) -> Result<usize> {
        if let Some(&idx) = self.seq_to_slot.get(&seq_id) {
            return Ok(idx);
        }
        if let Some(idx) = self.free_slots.pop() {
            self.seq_to_slot.insert(seq_id, idx);
            return Ok(idx);
        }
        let old_cap = self.cap_seqs;
        let new_cap = (old_cap * 2).max(2);
        let old_floats = old_cap * IDX_STAGE_ROWS * self.row_floats;
        let new_floats = new_cap * IDX_STAGE_ROWS * self.row_floats;
        let new_buf = DeviceBuffer::zeroed(new_floats)?;
        check(
            unsafe { ffi::lk_copy_f32(self.buf.as_ptr(), new_buf.as_mut_ptr(), old_floats) },
            "idx stage grow copy",
        )?;
        self.buf = new_buf;
        self.cap_seqs = new_cap;
        bump_pool_drain_epoch();
        for s in (old_cap + 1..new_cap).rev() {
            self.free_slots.push(s);
        }
        self.seq_to_slot.insert(seq_id, old_cap);
        Ok(old_cap)
    }

    pub(crate) fn release(&mut self, seq_id: u64) {
        if let Some(idx) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(idx);
        }
    }
}

/// Shared GPU-resident expanded sparse KV cell list (`[n_rows, max_sel]` + `[n_rows]`),
/// shared between `pending_mla_sel` and zero-sync DFly2 `SparseSelectionDevice` handles.
pub(crate) struct CudaSparseSel {
    pub(crate) d_sel: DeviceBuffer,
    pub(crate) d_nsel: DeviceBuffer,
    pub(crate) max_sel: usize,
    pub(crate) n_rows: usize,
}

/// GPU-resident expanded sparse cell selection staged by
/// `hy4_indexer_paged_select_device` and consumed once by `mla_attention`.
pub(crate) struct PendingMlaSel {
    pub(crate) sel: Arc<CudaSparseSel>,
}

/// Compact paged FP16 pooled-key cache for one Hy4 sparse indexer layer:
/// stores ONLY completed `kpool`-token pooled keys (`pools_per_block = block_size / kpool`
/// per KV block -> 16x smaller than raw FP32 [val|gate] cache = 192 MiB total at 262k).
pub(crate) struct Hy4IdxPoolLayer {
    pub(crate) num_blocks: usize,
    pub(crate) block_size: usize,
    pub(crate) kpool: usize,
    pub(crate) pools_per_block: usize,
    pub(crate) idx_dim: usize,
    /// Paged FP16 pooled keys `[num_blocks * pools_per_block * idx_dim / 2]` f32 words.
    pub(crate) pool_f16: DeviceBuffer,
    pub(crate) stage: Mutex<IdxStageState>,
}

/// Per-sequence mod-`block_size` FP32 raw-key + position staging ring for Qwen4 QSA layers.
pub(crate) struct QsaStageState {
    pub(crate) block_size: usize,
    pub(crate) idx_dim: usize,
    pub(crate) cap_seqs: usize,
    pub(crate) seq_to_slot: HashMap<u64, usize>,
    pub(crate) free_slots: Vec<usize>,
    pub(crate) raw_k: DeviceBuffer,
    pub(crate) raw_pos: DeviceBuffer,
}

impl QsaStageState {
    pub(crate) fn new(block_size: usize, idx_dim: usize) -> Result<Self> {
        let cap_seqs = 1usize;
        let raw_k = DeviceBuffer::zeroed(cap_seqs * block_size * idx_dim)?;
        let raw_pos = DeviceBuffer::zeroed(cap_seqs * block_size)?;
        Ok(Self {
            block_size,
            idx_dim,
            cap_seqs,
            seq_to_slot: HashMap::new(),
            free_slots: vec![0],
            raw_k,
            raw_pos,
        })
    }

    pub(crate) fn slot_for(&mut self, seq_id: u64) -> Result<usize> {
        if let Some(&idx) = self.seq_to_slot.get(&seq_id) {
            return Ok(idx);
        }
        if let Some(idx) = self.free_slots.pop() {
            self.seq_to_slot.insert(seq_id, idx);
            return Ok(idx);
        }
        let old_cap = self.cap_seqs;
        let new_cap = (old_cap * 2).max(2);
        let old_k = old_cap * self.block_size * self.idx_dim;
        let new_k = new_cap * self.block_size * self.idx_dim;
        let new_raw_k = DeviceBuffer::zeroed(new_k)?;
        check(
            unsafe { ffi::lk_copy_f32(self.raw_k.as_ptr(), new_raw_k.as_mut_ptr(), old_k) },
            "qsa stage k grow",
        )?;
        let old_p = old_cap * self.block_size;
        let new_p = new_cap * self.block_size;
        let new_raw_pos = DeviceBuffer::zeroed(new_p)?;
        check(
            unsafe { ffi::lk_copy_f32(self.raw_pos.as_ptr(), new_raw_pos.as_mut_ptr(), old_p) },
            "qsa stage pos grow",
        )?;
        self.raw_k = new_raw_k;
        self.raw_pos = new_raw_pos;
        self.cap_seqs = new_cap;
        bump_pool_drain_epoch();
        for s in (old_cap + 1..new_cap).rev() {
            self.free_slots.push(s);
        }
        self.seq_to_slot.insert(seq_id, old_cap);
        Ok(old_cap)
    }

    pub(crate) fn release(&mut self, seq_id: u64) {
        if let Some(idx) = self.seq_to_slot.remove(&seq_id) {
            self.free_slots.push(idx);
        }
    }
}

/// Paged FP32 pooled-key cache stride in 32-bit floats for Qwen4 QSA (`idx_dim` INT8s + 2B FP16 scale).
#[inline]
pub(crate) fn qsa_pool_stride_floats(idx_dim: usize) -> usize {
    (idx_dim + 2).div_ceil(4)
}

/// Paged FP32 pooled-key cache for one Qwen4 QSA layer: stores `block_size / kpool`
/// completed pooled keys per KV block (32 MiB/layer at 262,144 tokens, 320 MiB total).
pub(crate) struct QsaPoolLayer {
    pub(crate) num_blocks: usize,
    pub(crate) block_size: usize,
    pub(crate) kpool: usize,
    pub(crate) pools_per_block: usize,
    pub(crate) idx_dim: usize,
    pub(crate) pooled: DeviceBuffer,
    pub(crate) stage: Mutex<QsaStageState>,
}

/// Reusable GPU scratch buffers shared across all QSA/INT8 attention layers (pre-allocated
/// during Idle/Warming so CUDA graph capture performs zero allocations).
#[derive(Default)]
pub(crate) struct QsaScratch {
    pub(crate) scores: Option<DeviceBuffer>,
    pub(crate) sel_slots: Option<DeviceBuffer>,
    pub(crate) n_sel: Option<DeviceBuffer>,
    pub(crate) split_k: Option<DeviceBuffer>,
}

impl QsaScratch {
    pub(crate) fn ensure_buf(slot: &mut Option<DeviceBuffer>, need: usize) -> Result<*mut f32> {
        let realloc = slot.as_ref().is_none_or(|b| b.len < need);
        if realloc {
            *slot = Some(DeviceBuffer::alloc(need.max(1))?);
            bump_pool_drain_epoch();
        }
        Ok(slot.as_mut().unwrap().as_mut_ptr())
    }
}

pub(crate) struct CudaKvLayer {
    pub(crate) block_size: usize,
    pub(crate) num_blocks: usize,
    pub(crate) num_kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) storage: KvStorage,
    pub(crate) k: DeviceBuffer,
    /// Optional per-sequence ring buffer for sliding-window layers (`k` is a 1-float stub).
    pub(crate) ring: Option<Mutex<SwaRingState>>,
    /// Allocated lazily on first standard (non-MLA) attention use so MLA and
    /// indexer caches do not waste 50% of KV VRAM on an unused V buffer.
    pub(crate) v: Mutex<Option<DeviceBuffer>>,
}

impl CudaKvLayer {
    pub(crate) fn row_floats(&self) -> usize {
        self.storage.row_floats(self.num_kv_heads * self.head_dim)
    }

    pub(crate) fn ensure_v(&self) -> Result<*mut f32> {
        let mut guard = self.v.lock().expect("kv v");
        if guard.is_none() {
            let n = self.num_blocks * self.block_size * self.row_floats();
            let buf = DeviceBuffer::zeroed_exact_floats(n)?;
            *guard = Some(buf);
        }
        Ok(guard.as_mut().unwrap().as_mut_ptr())
    }

    pub(crate) fn v_ptr_opt(&self) -> *mut f32 {
        self.v
            .lock()
            .expect("kv v")
            .as_mut()
            .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr())
    }
}
